# 用途：
#   校验并清洗 GEEcrawler 构造器传入的内存点位 DataFrame。
# 流程：
#   1. 校验 input_df 有命名 index，并校验用户指定的 latitude/longitude 两列存在。
#   2. 把命名 index 物化为普通点位属性列，再复制经纬度两列。
#   3. 清洗 index、latitude、longitude，并按坐标和 UTM 纬度过滤。
#   4. 校验清洗后的 index 唯一，返回仍保留原始列名的点位表。
# 参考文档：
#   1. docs/dev/datapreparation_step6.md
#   2. pandas DataFrame / Series 类型转换
# 输入目录与命名：
#   1. 不读取本地文件；输入只来自调用方已加载到内存的 pandas.DataFrame。
# 输出目录与命名：
#   1. 无落盘输出；返回供切块和 FeatureCollection 使用的内存 DataFrame。
# 用户可配置参数：
#   1. input_df.index.name
#   2. columns.latitude / columns.longitude
#   3. utm_latitude_min, utm_latitude_max
# 重要说明：
#   1. 本模块不读取 parquet、CSV、数据库或目录。
#   2. 字符串 "NA" 可能是有效国家代码；本模块只在 index 列按空值/空字符串过滤。

from __future__ import annotations

import logging
from typing import Protocol

import pandas as pd  # type: ignore[import-untyped]

from ._helpers import get_attr

LOGGER = logging.getLogger(__name__)
VALID_LONGITUDE_MIN = -180.0
VALID_LONGITUDE_MAX = 180.0
VALID_LATITUDE_MIN = -90.0
VALID_LATITUDE_MAX = 90.0


class _ColumnsLike(Protocol):
    @property
    def latitude(self) -> str: ...

    @property
    def longitude(self) -> str: ...


class _InputConfigLike(Protocol):
    @property
    def columns(self) -> _ColumnsLike: ...

    @property
    def utm_latitude_min(self) -> float: ...

    @property
    def utm_latitude_max(self) -> float: ...


def _column_name(columns: object, primary_name: str, legacy_name: str) -> str:
    column_name = get_attr(columns, primary_name, legacy_name)
    if not isinstance(column_name, str) or not column_name.strip():
        raise ValueError(f"列名必须是非空字符串: {primary_name}")
    return column_name.strip()


def _index_column_name(input_df: pd.DataFrame) -> str:
    index_name = input_df.index.name
    if not isinstance(index_name, str) or not index_name.strip():
        raise ValueError("input_df index must have a non-empty name")
    return index_name.strip()


def validate_required_columns(df: pd.DataFrame, columns: _ColumnsLike) -> None:
    """校验输入 DataFrame 覆盖 GEE 点位采样需要的命名 index 和经纬度列。"""

    _index_column_name(df)
    latitude_column = _column_name(columns, "latitude", "latitude_col")
    longitude_column = _column_name(columns, "longitude", "longitude_col")
    missing_columns = [
        column
        for column in (latitude_column, longitude_column)
        if column not in df.columns
    ]
    if missing_columns:
        missing_text = ", ".join(missing_columns)
        raise ValueError(f"输入数据缺少必需列: {missing_text}")


def copy_input_point_columns(
    input_df: pd.DataFrame, columns: _ColumnsLike
) -> pd.DataFrame:
    """Copy named index and coordinate columns, preserving output property names."""

    if not isinstance(input_df, pd.DataFrame):
        raise ValueError("input_df must be a pandas DataFrame")
    validate_required_columns(input_df, columns)
    index_column = _index_column_name(input_df)
    latitude_column = _column_name(columns, "latitude", "latitude_col")
    longitude_column = _column_name(columns, "longitude", "longitude_col")
    copied_df = input_df.loc[:, [latitude_column, longitude_column]].copy()
    if index_column in copied_df.columns:
        raise ValueError(
            f"input_df index name conflicts with an existing column: {index_column}"
        )
    copied_df.insert(
        0,
        index_column,
        input_df.index.to_series(index=input_df.index).to_numpy(),
    )
    return copied_df.set_index(index_column, drop=False)


def make_empty_points_frame(
    *, index_column: str, columns: _ColumnsLike
) -> pd.DataFrame:
    """Return an empty cleaned points frame using the configured property names."""

    latitude_column = _column_name(columns, "latitude", "latitude_col")
    longitude_column = _column_name(columns, "longitude", "longitude_col")
    return pd.DataFrame(
        {
            index_column: pd.Series(dtype="string"),
            latitude_column: pd.Series(dtype="float64"),
            longitude_column: pd.Series(dtype="float64"),
        }
    )


def clean_input_points(input_df: pd.DataFrame, config: _InputConfigLike) -> pd.DataFrame:
    """Clean and filter in-memory point data for chunking and GEE sampling."""

    # 读取列契约和运行期筛选边界。
    columns = config.columns
    utm_latitude_min = float(config.utm_latitude_min)
    utm_latitude_max = float(config.utm_latitude_max)
    if utm_latitude_min > utm_latitude_max:
        raise ValueError("utm_latitude_min 不能大于 utm_latitude_max")

    # 把命名 index 复制为普通属性列，再保留用户指定的经纬度列。
    cleaned_df = copy_input_point_columns(input_df, columns)
    index_column = str(cleaned_df.columns[0])
    latitude_column = _column_name(columns, "latitude", "latitude_col")
    longitude_column = _column_name(columns, "longitude", "longitude_col")
    cleaned_df[index_column] = cleaned_df[index_column].astype("string").str.strip()
    cleaned_df[latitude_column] = pd.to_numeric(
        cleaned_df[latitude_column], errors="coerce"
    )
    cleaned_df[longitude_column] = pd.to_numeric(
        cleaned_df[longitude_column], errors="coerce"
    )

    index_mask = cleaned_df[index_column].notna() & cleaned_df[index_column].ne("")
    cleaned_df = cleaned_df.loc[index_mask].copy()
    cleaned_df[latitude_column] = cleaned_df[latitude_column].astype("float64")
    cleaned_df[longitude_column] = cleaned_df[longitude_column].astype("float64")

    # 经纬度缺失或超出合法范围的行不进入 GEE 采样。
    coordinate_present_mask = (
        cleaned_df[latitude_column].notna() & cleaned_df[longitude_column].notna()
    )
    cleaned_df = cleaned_df.loc[coordinate_present_mask].copy()
    valid_lat_mask = cleaned_df[latitude_column].between(
        VALID_LATITUDE_MIN, VALID_LATITUDE_MAX
    )
    valid_lon_mask = cleaned_df[longitude_column].between(
        VALID_LONGITUDE_MIN, VALID_LONGITUDE_MAX
    )
    coordinate_valid_mask = valid_lat_mask & valid_lon_mask
    invalid_lat_rows = int((~valid_lat_mask).sum())
    invalid_lon_rows = int((~valid_lon_mask).sum())
    if invalid_lat_rows or invalid_lon_rows:
        LOGGER.info(
            "phase=input_coordinate_filter invalid_lat_rows=%s invalid_lon_rows=%s kept_rows=%s",
            invalid_lat_rows,
            invalid_lon_rows,
            int(coordinate_valid_mask.sum()),
        )

    coordinate_valid_df = cleaned_df.loc[coordinate_valid_mask].copy()
    utm_mask = coordinate_valid_df[latitude_column].between(
        utm_latitude_min, utm_latitude_max
    )
    utm_rows_dropped = int((~utm_mask).sum())
    if utm_rows_dropped:
        LOGGER.info(
            "phase=input_utm_filter utm_rows_dropped=%s kept_rows=%s",
            utm_rows_dropped,
            int(utm_mask.sum()),
        )

    filtered_df = coordinate_valid_df.loc[utm_mask].reset_index(drop=True)

    # 点位 ID 是 DataFrame index 契约，清洗后必须唯一，不能静默去重。
    duplicate_mask = filtered_df.duplicated(subset=[index_column], keep=False)
    if duplicate_mask.any():
        duplicate_count = int(duplicate_mask.sum())
        raise ValueError(
            "input_df index values must be unique after cleaning; "
            f"duplicate_rows={duplicate_count}"
        )

    LOGGER.debug(
        "phase=input_complete total_rows=%s",
        len(filtered_df),
    )
    if filtered_df.empty:
        return make_empty_points_frame(index_column=index_column, columns=columns)
    return filtered_df.loc[:, [index_column, latitude_column, longitude_column]]


__all__ = [
    "clean_input_points",
    "copy_input_point_columns",
    "make_empty_points_frame",
    "validate_required_columns",
]
