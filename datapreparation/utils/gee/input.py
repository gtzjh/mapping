# 用途：
#   使用 pandas 读取 Step6 本地 parquet 点位输入，并统一标准化为 id/year/lat/lon 四列。
# 流程：
#   1. 解析输入目录或单文件路径，只读取配置指定的 parquet 列。
#   2. 校验必需列存在，并把列名重命名为调度层统一使用的 id/year/lat/lon。
#   3. 做基础类型清洗、空值清洗、经纬度有效范围校验、年份筛选和 UTM 适用纬度筛选。
#   4. 读取完成后可按 id 去重，并记录丢弃数量。
# 参考文档：
#   1. step6_new.md
#   2. pandas.read_parquet / pandas.concat
# 输入目录与命名：
#   1. RunConfig.input_path 指向的单个 parquet，或目录下匹配 parquet_file_pattern 的 parquet 文件。
# 输出目录与命名：
#   1. 无落盘输出；返回内存中的 pandas DataFrame，列固定为 id/year/lat/lon。
# 用户可配置参数：
#   1. input_path, parquet_file_pattern
#   2. columns.index / year / latitude / longitude
#   3. year_list, utm_latitude_min, utm_latitude_max
#   4. dedup_on_id
# 重要说明：
#   1. 本模块只用 pandas，不依赖 DuckDB 或命令行参数。
#   2. 多文件输入按文件名排序逐个读取，并在每个文件读入后尽早执行坐标/年份过滤。
#   3. 经度必须在 [-180, 180]，纬度必须在 [-90, 90]；合法但超出 UTM 适用纬度的点会单独记录。

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]

from ._helpers import get_attr
from .config import ColumnConfig, RunConfig

LOGGER = logging.getLogger(__name__)
NORMALIZED_POINT_COLUMNS = ("id", "year", "lat", "lon")
VALID_LONGITUDE_MIN = -180.0
VALID_LONGITUDE_MAX = 180.0
VALID_LATITUDE_MIN = -90.0
VALID_LATITUDE_MAX = 90.0


def _column_name(columns: object, primary_name: str, legacy_name: str) -> str:
    column_name = get_attr(columns, primary_name, legacy_name)
    if not isinstance(column_name, str) or not column_name.strip():
        raise ValueError(f"列名必须是非空字符串: {primary_name}")
    return column_name.strip()


def make_empty_points_frame() -> pd.DataFrame:
    """Return the canonical empty Step6 points schema: id/year/lat/lon."""

    return pd.DataFrame(
        {
            "id": pd.Series(dtype="string"),
            "year": pd.Series(dtype="int64"),
            "lat": pd.Series(dtype="float64"),
            "lon": pd.Series(dtype="float64"),
        }
    )


def _input_files(config: RunConfig) -> list[Path]:
    input_path = config.input_path
    if input_path.is_file():
        input_files = [input_path]
    elif input_path.is_dir():
        parquet_file_pattern = config.parquet_file_pattern
        if not parquet_file_pattern.strip():
            raise ValueError("parquet_file_pattern 必须是非空字符串")
        input_files = sorted(input_path.glob(parquet_file_pattern))
    else:
        raise ValueError(f"输入路径不存在或不是 parquet/目录: {input_path}")

    LOGGER.debug(
        "phase=input_files_discovered input_path=%s file_count=%s pattern=%s",
        input_path,
        len(input_files),
        config.parquet_file_pattern,
    )
    if input_files:
        LOGGER.debug(
            "phase=input_files_list files=%s",
            ",".join(str(path) for path in input_files),
        )
    return input_files


def validate_required_columns(df: pd.DataFrame, columns: ColumnConfig) -> None:
    """校验输入 DataFrame 覆盖 Step6 需要的四个基础列。"""
    required_columns = (
        _column_name(columns, "index", "index_col"),
        _column_name(columns, "year", "year_col"),
        _column_name(columns, "latitude", "latitude_col"),
        _column_name(columns, "longitude", "longitude_col"),
    )
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        missing_text = ", ".join(missing_columns)
        raise ValueError(f"输入数据缺少必需列: {missing_text}")


def normalize_point_columns(df: pd.DataFrame, columns: ColumnConfig) -> pd.DataFrame:
    """重命名并清洗 Step6 点位输入列。"""
    validate_required_columns(df, columns)

    rename_map = {
        _column_name(columns, "index", "index_col"): "id",
        _column_name(columns, "year", "year_col"): "year",
        _column_name(columns, "latitude", "latitude_col"): "lat",
        _column_name(columns, "longitude", "longitude_col"): "lon",
    }
    normalized_df = df.loc[:, list(rename_map)].rename(columns=rename_map).copy()

    normalized_df["id"] = normalized_df["id"].astype("string").str.strip()
    normalized_df["year"] = pd.to_numeric(normalized_df["year"], errors="coerce")
    normalized_df["lat"] = pd.to_numeric(normalized_df["lat"], errors="coerce")
    normalized_df["lon"] = pd.to_numeric(normalized_df["lon"], errors="coerce")
    normalized_df = normalized_df.loc[normalized_df["id"].notna() & normalized_df["id"].ne("")]

    integer_year_mask = normalized_df["year"].notna() & normalized_df["year"].mod(1).eq(0)
    normalized_df = normalized_df.loc[integer_year_mask].copy()
    normalized_df["year"] = normalized_df["year"].astype("int64")
    normalized_df["lat"] = normalized_df["lat"].astype("float64")
    normalized_df["lon"] = normalized_df["lon"].astype("float64")
    normalized_df = normalized_df.dropna(subset=["lat", "lon"]).reset_index(drop=True)

    return normalized_df.loc[:, list(NORMALIZED_POINT_COLUMNS)]


def filter_years_and_utm_latitudes(df: pd.DataFrame, config: RunConfig) -> pd.DataFrame:
    """按配置年份列表和 UTM 适用纬度范围筛选点位。"""
    year_list = config.year_list
    utm_latitude_min = config.utm_latitude_min
    utm_latitude_max = config.utm_latitude_max
    if not year_list:
        raise ValueError("year_list 不能为空")
    if utm_latitude_min > utm_latitude_max:
        raise ValueError("utm_latitude_min 不能大于 utm_latitude_max")

    valid_lat_mask = df["lat"].between(VALID_LATITUDE_MIN, VALID_LATITUDE_MAX)
    valid_lon_mask = df["lon"].between(VALID_LONGITUDE_MIN, VALID_LONGITUDE_MAX)
    invalid_lat_rows = int((~valid_lat_mask).sum())
    invalid_lon_rows = int((~valid_lon_mask).sum())
    coordinate_valid_mask = valid_lat_mask & valid_lon_mask
    if invalid_lat_rows or invalid_lon_rows:
        LOGGER.info(
            "phase=input_coordinate_filter invalid_lat_rows=%s invalid_lon_rows=%s kept_rows=%s",
            invalid_lat_rows,
            invalid_lon_rows,
            int(coordinate_valid_mask.sum()),
        )

    coordinate_valid_df = df.loc[coordinate_valid_mask].copy()
    utm_mask = coordinate_valid_df["lat"].between(utm_latitude_min, utm_latitude_max)
    utm_rows_dropped = int((~utm_mask).sum())
    if utm_rows_dropped:
        LOGGER.info(
            "phase=input_utm_filter utm_rows_dropped=%s kept_rows=%s",
            utm_rows_dropped,
            int(utm_mask.sum()),
        )

    filtered_df = coordinate_valid_df.loc[
        coordinate_valid_df["year"].isin(year_list) & utm_mask
    ].reset_index(drop=True)
    return filtered_df


def read_input_points(config: RunConfig) -> pd.DataFrame:
    """用 pandas 读取 Step6 输入点位，并尽早完成年份与纬度过滤。"""
    input_files = _input_files(config)
    if not input_files:
        LOGGER.warning("phase=input_complete file_count=0 total_rows=0")
        return make_empty_points_frame()

    columns = config.columns
    selected_columns = [
        _column_name(columns, "index", "index_col"),
        _column_name(columns, "year", "year_col"),
        _column_name(columns, "latitude", "latitude_col"),
        _column_name(columns, "longitude", "longitude_col"),
    ]

    filtered_frames: list[pd.DataFrame] = []
    for input_file in input_files:
        try:
            raw_df = pd.read_parquet(input_file, columns=selected_columns)
        except Exception as exc:  # pragma: no cover - pandas backend message varies by version
            raise ValueError(f"读取 parquet 失败或缺少所需列: {input_file}") from exc

        normalized_df = normalize_point_columns(raw_df, columns)
        filtered_df = filter_years_and_utm_latitudes(normalized_df, config)
        filtered_frames.append(filtered_df)
        LOGGER.debug(
            "phase=input_file_loaded file=%s raw_rows=%s normalized_rows=%s filtered_rows=%s",
            input_file,
            len(raw_df),
            len(normalized_df),
            len(filtered_df),
        )

    if not filtered_frames:
        LOGGER.warning("phase=input_complete file_count=%s total_rows=0", len(input_files))
        return make_empty_points_frame()
    if len(filtered_frames) == 1:
        result = filtered_frames[0].reset_index(drop=True)
    else:
        result = pd.concat(filtered_frames, ignore_index=True)

    if bool(getattr(config, "dedup_on_id", True)):
        duplicate_mask = result.duplicated(subset=["id"], keep="first")
        duplicate_rows_dropped = int(duplicate_mask.sum())
        if duplicate_rows_dropped:
            LOGGER.info(
                "phase=input_deduplicated duplicate_rows_dropped=%s kept_rows=%s",
                duplicate_rows_dropped,
                int((~duplicate_mask).sum()),
            )
        result = result.loc[~duplicate_mask].reset_index(drop=True)

    LOGGER.debug(
        "phase=input_complete file_count=%s total_rows=%s year_count=%s",
        len(input_files),
        len(result),
        len(config.year_list),
    )
    return result
