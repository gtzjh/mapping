"""Extract annual point embeddings and LULC classes from masked TIFFs.

用途：
  从 Step11 生成的 masked 65 波段 TIFF 中，为年度样点抽取 64 个 AEF 波段
  和 LULC 类别。
核心流程：
  1. 按 YEARS 读取年度点位：
     sync/step4_clean/global_<year>.parquet。
  2. 遍历 LargeImages/masked/<year>/**/*.tif；
     检查 65 波段、CRS 和有效几何元数据。
  3. 用栅格 WGS84 bbox 粗筛样点，再投影到栅格 CRS；
     按像元行列号筛选有效点。
  4. 对有效点读取最小包围 window，抽取 A00-A63 和 LULC，移除 nodata 行后
     原子发布 part parquet。
  5. 运行前清除旧年度输出和临时产物；无技术失败时合并、
     去重、归一化并原子发布有效年度 parquet。
  6. 单年失败后继续后续配置年份，全部处理完成后汇总并抛出失败年份。
参考文档：
  docs/superpowers/specs/2026-07-11-step12-reliable-output-design.md。
输入目录与命名：
  sync/step4_clean/global_<year>.parquet；
  LargeImages/masked/<year>/**/*.tif。
输出目录与命名：
  sync/step12_extract/global_<year>.parquet；
  sync/step12_extract/_tmp_<year>/parts/part_<index>.parquet。
可配置参数：
  YEARS、INPUT_DIR、MASKED_TIF_DIR、OUTPUT_DIR、LOG_FILE、字段常量、
  nodata、反量化缩放和 bbox 缓冲。
重要说明：
  不使用 dataset.sample()；忽略 masked 目录中的 *.tmp.tif；LULC 保留整数
  类别；缺少年样点或正式 masked TIFF 属于年度技术失败。
  单个 TIFF 正常无结果时记录稳定原因码并返回空表；
  栅格元数据、打开、坐标转换或读取等技术失败，
  抛出带路径和原因码的异常。
  任一抽取、part 写入、合并或清理失败均阻止年度发布；仍检查同年后续
  TIFF，并无条件清理 _tmp_<year> 和年度临时输出。
  全部 TIFF 正常无有效行或无可归一化行时返回 no_valid_rows，不写空年度
  parquet；part 和年度输出均同目录原子替换。
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rasterio
from rasterio.errors import RasterioError
from rasterio.errors import RasterioIOError
from rasterio.warp import transform as transform_coordinates
from rasterio.warp import transform_bounds
from rasterio.windows import Window

# 项目根目录；用于拼接默认同步目录。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 需要处理的年份；默认处理 2017-2024 年。
YEARS = (2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024)
# 年度样点输入目录，文件名为 global_<year>.parquet。
INPUT_DIR = PROJECT_ROOT / "sync" / "step4_clean"
# masked 65 波段 TIFF 根目录，年份位于该目录下一级。
MASKED_TIF_DIR = Path("LargeImages/masked")
# Step12 年度 parquet 输出目录。
OUTPUT_DIR = PROJECT_ROOT / "sync" / "step12_extract"
# Step12 日志文件路径；直接运行脚本时追加写入。
LOG_FILE = OUTPUT_DIR / "step12.log"

# 输入样点唯一标识字段。
ID_COLUMN = "id"
# 输入样点年份字段。
YEAR_COLUMN = "year"
# 输入样点纬度字段，坐标系为 WGS84。
LAT_COLUMN = "decimalLatitude"
# 输入样点经度字段，坐标系为 WGS84。
LON_COLUMN = "decimalLongitude"
# AEF 输出波段字段，来自 TIFF 第 1-64 波段。
BAND_COLUMNS = tuple(f"A{i:02d}" for i in range(64))
# LULC 输出字段，来自 TIFF 第 65 波段。
LULC_COLUMN = "LULC"
# 从 Step4 输入中读取的点位字段。
POINT_COLUMNS = (ID_COLUMN, YEAR_COLUMN, LAT_COLUMN, LON_COLUMN)
# Step12 固定输出字段顺序。
OUTPUT_COLUMNS = POINT_COLUMNS + BAND_COLUMNS + (LULC_COLUMN,)

# AEF 波段 nodata 值；任一 AEF 波段命中即删除整行。
AEF_NODATA = -128
# LULC 波段 nodata 值；命中即删除整行。
LULC_NODATA = -128
# AEF 原始整数值反量化缩放常数。
AEF_DEQUANTIZATION_SCALE = 127.5
# WGS84 bbox 粗筛缓冲（度）；最终仍以投影后像元筛选为准。
RASTER_WGS84_BOUNDS_BUFFER = 1e-9


LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
logging.basicConfig(
    level=logging.INFO,
    format=LOG_FORMAT,
    datefmt=LOG_DATE_FORMAT,
)
logger = logging.getLogger(__name__)


class RasterProcessingError(RuntimeError):
    """带栅格路径和处理阶段原因码的技术失败."""

    def __init__(self, raster_path: Path, reason: str, detail: str) -> None:
        """Store failure context and initialize its error message."""
        self.raster_path = raster_path
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason} raster={raster_path} detail={detail}")


class YearProcessingError(RuntimeError):
    """汇总单年度全部技术失败."""

    def __init__(
        self, year: int, failures: list[str] | tuple[str, ...]
    ) -> None:
        """Store failure context and initialize its error message."""
        self.year = year
        self.failures = tuple(failures)
        super().__init__(
            f"Step12 year={year} failed: {'; '.join(self.failures)}"
        )


def log_no_raster_rows(
    reason: str, raster_path: Path, year: int | None
) -> pd.DataFrame:
    """记录正常无结果原因并返回固定 schema 空表."""
    logger.warning(
        "%s year=%s raster=%s",
        reason,
        year if year is not None else "unknown",
        raster_path,
    )
    return empty_output_frame()


def configure_file_logging(log_file: Path) -> None:
    """为当前脚本添加一个追加写入的文件日志 handler."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    resolved_log_file = log_file.resolve()
    root_logger = logging.getLogger()
    for handler in root_logger.handlers:
        if not isinstance(handler, logging.FileHandler):
            continue
        if Path(handler.baseFilename).resolve() == resolved_log_file:
            return

    file_handler = logging.FileHandler(
        resolved_log_file, mode="a", encoding="utf-8"
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
    )
    root_logger.addHandler(file_handler)
    logger.info("Logging to file: %s", resolved_log_file)


def year_paths(year: int) -> dict[str, Path]:
    """返回指定年份的 Step12 输入、输出和临时路径."""
    tmp_dir = OUTPUT_DIR / f"_tmp_{year}"
    return {
        "input_path": INPUT_DIR / f"global_{year}.parquet",
        "output_path": OUTPUT_DIR / f"global_{year}.parquet",
        "tmp_dir": tmp_dir,
        "parts_dir": tmp_dir / "parts",
    }


def find_year_masked_tifs(year: int) -> list[Path]:
    """返回指定年份正式 masked TIFF，忽略并记录 Step11 临时 TIFF."""
    year_dir = MASKED_TIF_DIR / str(year)
    if not year_dir.is_dir():
        return []

    formal_paths: list[Path] = []
    for raster_path in sorted(year_dir.rglob("*.tif")):
        if raster_path.name.endswith(".tmp.tif"):
            logger.warning(
                "IGNORED_TEMP_TIF year=%s raster=%s", year, raster_path
            )
            continue
        formal_paths.append(raster_path)
    return formal_paths


def read_year_points(input_path: Path, year: int) -> pd.DataFrame:
    """读取指定年份样点，只保留点位字段."""
    schema_columns = set(pq.read_schema(input_path).names)
    missing_columns = set(POINT_COLUMNS) - schema_columns
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(
            f"Year point input for year={year} has missing columns: {missing}"
        )
    points = pd.read_parquet(input_path, columns=list(POINT_COLUMNS))
    return points.loc[:, POINT_COLUMNS].copy()


def coerce_output_schema(df: pd.DataFrame) -> pd.DataFrame:
    """按 Step12 最终 parquet 契约固定字段顺序和 pandas dtype."""
    result = df.loc[:, OUTPUT_COLUMNS].copy()
    result[ID_COLUMN] = result[ID_COLUMN].astype("string")
    result[YEAR_COLUMN] = result[YEAR_COLUMN].astype("int64")
    result[LAT_COLUMN] = result[LAT_COLUMN].astype("float64")
    result[LON_COLUMN] = result[LON_COLUMN].astype("float64")
    for band_column in BAND_COLUMNS:
        result[band_column] = result[band_column].astype("float64")
    result[LULC_COLUMN] = result[LULC_COLUMN].astype("Int16")
    return result


def empty_output_frame() -> pd.DataFrame:
    """返回符合 Step12 输出字段契约的空表."""
    return coerce_output_schema(pd.DataFrame(columns=OUTPUT_COLUMNS))


def drop_all_empty_band_rows(df: pd.DataFrame) -> pd.DataFrame:
    """移除所有 AEF 波段均缺失的记录，并保持输出字段顺序."""
    has_any_band_value = df.loc[:, BAND_COLUMNS].notna().any(axis=1)
    return df.loc[has_any_band_value, OUTPUT_COLUMNS].copy()


def prepare_aef_embeddings(df: pd.DataFrame) -> pd.DataFrame:
    """Dequantize and normalize AEF rows, retaining LULC classes."""
    if df.empty:
        return empty_output_frame()

    raw_values = df.loc[:, BAND_COLUMNS].astype("float64")
    dequantized_values = (
        (raw_values / AEF_DEQUANTIZATION_SCALE) ** 2
    ) * np.sign(raw_values)
    value_array = dequantized_values.to_numpy(dtype="float64")
    norms = np.linalg.norm(value_array, axis=1, keepdims=True)
    valid_norms = pd.Series(
        np.isfinite(norms[:, 0]) & (norms[:, 0] > 0),
        index=df.index,
    )
    valid_norm_array = valid_norms.to_numpy()

    normalized_values = pd.DataFrame(
        value_array[valid_norm_array] / norms[valid_norm_array],
        columns=BAND_COLUMNS,
        index=df.index[valid_norm_array],
    )
    result = pd.concat(
        [
            df.loc[valid_norms, POINT_COLUMNS].copy(),
            normalized_values,
            df.loc[valid_norms, [LULC_COLUMN]].copy(),
        ],
        axis=1,
    )
    return result.loc[:, OUTPUT_COLUMNS].reset_index(drop=True)


def temporary_part_path(part_path: Path) -> Path:
    """返回不会被 part glob 或 parquet dataset 读取的隐藏临时路径."""
    return part_path.with_name(f".{part_path.name}.tmp")


def temporary_output_path(output_path: Path) -> Path:
    """返回年度 parquet 的同目录临时发布路径."""
    return output_path.with_suffix(output_path.suffix + ".tmp")


def reset_year_run(year: int, tmp_dir: Path, output_path: Path) -> None:
    """在读取输入前删除旧正式输出和旧运行产物."""
    for path, reason in (
        (output_path, "RESET_REMOVED_OUTPUT"),
        (temporary_output_path(output_path), "RESET_REMOVED_TEMP_OUTPUT"),
    ):
        if path.exists():
            path.unlink()
            logger.info("%s year=%s path=%s", reason, year, path)
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
        logger.info("RESET_REMOVED_TMP_DIR year=%s path=%s", year, tmp_dir)


def cleanup_year_artifacts(
    year: int, tmp_dir: Path, output_path: Path
) -> None:
    """清理本次运行临时文件；无法清理时抛出错误."""
    failures: list[str] = []
    temporary_path = temporary_output_path(output_path)
    try:
        if temporary_path.exists():
            temporary_path.unlink()
            logger.info(
                "CLEANUP_REMOVED_TEMP_OUTPUT year=%s path=%s",
                year,
                temporary_path,
            )
    except OSError as exc:
        failures.append(f"temporary output {temporary_path}: {exc}")
    try:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
            logger.info(
                "CLEANUP_REMOVED_TMP_DIR year=%s path=%s", year, tmp_dir
            )
    except OSError as exc:
        failures.append(f"temporary directory {tmp_dir}: {exc}")
    if failures:
        raise OSError("; ".join(failures))
    logger.info("CLEANUP_COMPLETE year=%s", year)


def write_part(
    part_df: pd.DataFrame, parts_dir: Path, part_index: int
) -> Path:
    """原子写入单个栅格抽取 part."""
    part_path = parts_dir / f"part_{part_index:06d}.parquet"
    temporary_path = temporary_part_path(part_path)
    part_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path.unlink(missing_ok=True)
    try:
        part_df.loc[:, OUTPUT_COLUMNS].to_parquet(temporary_path, index=False)
        os.replace(temporary_path, part_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return part_path


def wgs84_candidate_mask(
    points: pd.DataFrame,
    lon_min: float,
    lat_min: float,
    lon_max: float,
    *,
    lat_max: float,
    buffer: float = RASTER_WGS84_BOUNDS_BUFFER,
) -> pd.Series:
    """返回 WGS84 bbox 粗筛结果."""
    lon_min -= buffer
    lon_max += buffer
    lat_min -= buffer
    lat_max += buffer

    latitudes = points[LAT_COLUMN]
    longitudes = points[LON_COLUMN]
    return (
        (latitudes >= lat_min)
        & (latitudes <= lat_max)
        & (longitudes >= lon_min)
        & (longitudes <= lon_max)
    )


def raster_geometry_is_valid(dataset: rasterio.io.DatasetReader) -> bool:
    """检查栅格几何元数据是否足以进行点位像元抽取."""
    bounds = dataset.bounds
    bounds_values = (bounds.left, bounds.right, bounds.bottom, bounds.top)
    if not all(np.isfinite(value) for value in bounds_values):
        return False

    x_min = min(bounds.left, bounds.right)
    x_max = max(bounds.left, bounds.right)
    y_min = min(bounds.bottom, bounds.top)
    y_max = max(bounds.bottom, bounds.top)
    if x_min >= x_max or y_min >= y_max:
        return False

    transform = dataset.transform
    determinant = (transform.a * transform.e) - (transform.b * transform.d)
    if not np.isfinite(determinant) or determinant == 0:
        return False

    return True


def raster_wgs84_bounds(
    dataset: rasterio.io.DatasetReader,
) -> tuple[float, float, float, float]:
    """返回栅格 WGS84 bbox：lon_min, lat_min, lon_max, lat_max."""
    bounds = dataset.bounds
    x_min = min(bounds.left, bounds.right)
    x_max = max(bounds.left, bounds.right)
    y_min = min(bounds.bottom, bounds.top)
    y_max = max(bounds.bottom, bounds.top)
    return transform_bounds(
        dataset.crs,
        "EPSG:4326",
        x_min,
        y_min,
        x_max,
        y_max,
        densify_pts=21,
    )


def checked_raster_wgs84_bounds(
    dataset: rasterio.io.DatasetReader,
) -> tuple[float, float, float, float]:
    """校验 masked TIFF 元数据并返回 WGS84 bbox."""
    raster_path = Path(dataset.name)
    if dataset.count != 65:
        raise RasterProcessingError(
            raster_path,
            "INVALID_RASTER_METADATA",
            f"expected 65 bands, found {dataset.count}",
        )
    if dataset.crs is None:
        raise RasterProcessingError(
            raster_path, "INVALID_RASTER_METADATA", "missing CRS"
        )
    if not raster_geometry_is_valid(dataset):
        raise RasterProcessingError(
            raster_path, "INVALID_RASTER_METADATA", "invalid geometry"
        )
    try:
        return raster_wgs84_bounds(dataset)
    except (RasterioError, ValueError, RuntimeError) as exc:
        raise RasterProcessingError(
            raster_path,
            "INVALID_RASTER_METADATA",
            f"bounds transform failed: {exc}",
        ) from exc


def _project_coordinates(
    dataset: rasterio.io.DatasetReader,
    candidate_points: pd.DataFrame,
    raster_path: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Project coordinates and preserve failure reasons."""
    try:
        xs, ys = transform_coordinates(
            "EPSG:4326",
            dataset.crs,
            candidate_points[LON_COLUMN].to_numpy(),
            candidate_points[LAT_COLUMN].to_numpy(),
        )
    except (RasterioError, ValueError, RuntimeError) as exc:
        raise RasterProcessingError(
            raster_path,
            "COORDINATE_TRANSFORM_FAILED",
            str(exc),
        ) from exc

    return np.asarray(xs), np.asarray(ys)


def _pixel_candidates(
    dataset: rasterio.io.DatasetReader,
    candidate_points: pd.DataFrame,
    raster_path: Path,
    year: int | None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Keep projected points with valid raster pixel indices."""
    xs_array, ys_array = _project_coordinates(
        dataset, candidate_points, raster_path
    )
    in_bounds = (
        (xs_array >= min(dataset.bounds.left, dataset.bounds.right))
        & (xs_array <= max(dataset.bounds.left, dataset.bounds.right))
        & (ys_array >= min(dataset.bounds.bottom, dataset.bounds.top))
        & (ys_array <= max(dataset.bounds.bottom, dataset.bounds.top))
    )
    if not in_bounds.any():
        return (
            log_no_raster_rows("NO_IN_BOUNDS_POINTS", raster_path, year),
            np.empty(0, dtype=int),
            np.empty(0, dtype=int),
        )
    candidate_points = candidate_points.loc[in_bounds].reset_index(drop=True)
    try:
        rows, cols = rasterio.transform.rowcol(
            dataset.transform,
            xs_array[in_bounds],
            ys_array[in_bounds],
            op=np.floor,
        )
    except (RasterioError, ValueError, RuntimeError) as exc:
        raise RasterProcessingError(
            raster_path,
            "COORDINATE_TRANSFORM_FAILED",
            f"pixel index conversion failed: {exc}",
        ) from exc

    rows = np.asarray(rows, dtype=int)
    cols = np.asarray(cols, dtype=int)
    valid_pixels = (
        (rows >= 0)
        & (rows < dataset.height)
        & (cols >= 0)
        & (cols < dataset.width)
    )
    if not valid_pixels.any():
        return (
            log_no_raster_rows("NO_VALID_PIXELS", raster_path, year),
            np.empty(0, dtype=int),
            np.empty(0, dtype=int),
        )
    return (
        candidate_points.loc[valid_pixels].reset_index(drop=True),
        rows[valid_pixels],
        cols[valid_pixels],
    )


def _extract_window_values(
    dataset: rasterio.io.DatasetReader,
    valid_rows: np.ndarray,
    valid_cols: np.ndarray,
    raster_path: Path,
) -> np.ndarray:
    """Read the minimal window covering selected pixels."""
    row_min, row_max = valid_rows.min(), valid_rows.max()
    col_min, col_max = valid_cols.min(), valid_cols.max()
    window = Window(
        col_off=col_min,
        row_off=row_min,
        width=col_max - col_min + 1,
        height=row_max - row_min + 1,
    )
    try:
        window_data = dataset.read(window=window)
    except (RasterioIOError, ValueError, RuntimeError) as exc:
        raise RasterProcessingError(
            raster_path, "RASTER_READ_FAILED", str(exc)
        ) from exc
    return window_data[:, valid_rows - row_min, valid_cols - col_min].T


def _format_extracted_values(
    candidate_points: pd.DataFrame,
    extracted_values: np.ndarray,
    *,
    raster_path: Path,
    year: int | None,
) -> pd.DataFrame:
    """Remove nodata rows and assemble the original output schema."""
    aef_values = extracted_values[:, : len(BAND_COLUMNS)]
    lulc_values = extracted_values[:, len(BAND_COLUMNS)]
    valid_data = ~(
        (aef_values == AEF_NODATA).any(axis=1) | (lulc_values == LULC_NODATA)
    )
    if not valid_data.any():
        return log_no_raster_rows("ALL_NODATA", raster_path, year)

    candidate_points = candidate_points.loc[valid_data].reset_index(drop=True)
    band_df = pd.DataFrame(aef_values[valid_data], columns=BAND_COLUMNS)
    lulc_df = pd.DataFrame({LULC_COLUMN: lulc_values[valid_data]})
    result = pd.concat(
        [
            candidate_points.loc[:, POINT_COLUMNS].reset_index(drop=True),
            band_df.reset_index(drop=True),
            lulc_df.reset_index(drop=True),
        ],
        axis=1,
    )
    return result.loc[:, OUTPUT_COLUMNS]


def extract_raster_points(
    raster_path: Path,
    points: pd.DataFrame,
    *,
    year: int | None = None,
) -> pd.DataFrame:
    """按样点抽取 AEF 和 LULC；正常无结果返回空表，技术失败抛异常."""
    try:
        dataset_context = rasterio.open(raster_path)
    except (RasterioIOError, ValueError, RuntimeError) as exc:
        raise RasterProcessingError(
            raster_path, "RASTER_OPEN_FAILED", str(exc)
        ) from exc

    with dataset_context as dataset:
        raster_bounds = checked_raster_wgs84_bounds(dataset)
        candidate_mask = wgs84_candidate_mask(
            points,
            lon_min=raster_bounds[0],
            lat_min=raster_bounds[1],
            lon_max=raster_bounds[2],
            lat_max=raster_bounds[3],
        )
        if not candidate_mask.any():
            return log_no_raster_rows("NO_BBOX_CANDIDATES", raster_path, year)

        candidate_points = points.loc[
            candidate_mask, POINT_COLUMNS
        ].reset_index(drop=True)
        candidate_points, valid_rows, valid_cols = _pixel_candidates(
            dataset, candidate_points, raster_path, year
        )
        if candidate_points.empty:
            return candidate_points
        extracted_values = _extract_window_values(
            dataset, valid_rows, valid_cols, raster_path
        )

    return _format_extracted_values(
        candidate_points, extracted_values, raster_path=raster_path, year=year
    )


def validate_year_output(output_path: Path) -> int:
    """校验年度临时 parquet 的字段顺序和正行数."""
    parquet_file = pq.ParquetFile(output_path)
    if tuple(parquet_file.schema_arrow.names) != OUTPUT_COLUMNS:
        raise ValueError(
            f"Unexpected Step12 output columns at {output_path}: "
            f"{parquet_file.schema_arrow.names}"
        )
    row_count = parquet_file.metadata.num_rows
    if row_count <= 0:
        raise ValueError(f"Step12 output must contain rows: {output_path}")
    return row_count


def finalize_year(
    tmp_dir: Path,
    parts_dir: Path,
    year: int,
    output_path: Path,
) -> dict[str, int | str]:
    """合并 parts；仅原子发布包含有效行的年度 parquet."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    part_paths = (
        sorted(parts_dir.glob("part_*.parquet")) if parts_dir.is_dir() else []
    )
    if not part_paths:
        logger.warning("NO_VALID_ROWS year=%s parts_dir=%s", year, parts_dir)
        shutil.rmtree(tmp_dir, ignore_errors=False)
        return {"status": "no_valid_rows", "part_rows": 0, "final_rows": 0}

    combined = pd.read_parquet(parts_dir).loc[:, OUTPUT_COLUMNS].copy()
    part_rows = len(combined)
    final = (
        drop_all_empty_band_rows(combined)
        .drop_duplicates(subset=ID_COLUMN, keep="first")
        .loc[:, OUTPUT_COLUMNS]
        .reset_index(drop=True)
    )
    pre_normalization_rows = len(final)
    final = prepare_aef_embeddings(final)
    invalid_norm_rows = pre_normalization_rows - len(final)
    if invalid_norm_rows:
        logger.warning(
            "DROPPED_NON_NORMALIZABLE_ROWS year=%s rows=%s",
            year,
            invalid_norm_rows,
        )
    if final.empty:
        logger.warning(
            "NO_NORMALIZABLE_ROWS year=%s part_rows=%s", year, part_rows
        )
        shutil.rmtree(tmp_dir, ignore_errors=False)
        return {
            "status": "no_valid_rows",
            "part_rows": part_rows,
            "final_rows": 0,
        }

    final = coerce_output_schema(final)
    temporary_path = temporary_output_path(output_path)
    temporary_path.unlink(missing_ok=True)
    try:
        final.to_parquet(temporary_path, index=False)
        final_rows = validate_year_output(temporary_path)
        shutil.rmtree(tmp_dir, ignore_errors=False)
        logger.info("CLEANUP_COMPLETE year=%s path=%s", year, tmp_dir)
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    logger.info(
        "Finalized Step12 year=%s from part_rows=%s to final_rows=%s at %s",
        year,
        part_rows,
        final_rows,
        output_path,
    )
    return {
        "status": "success",
        "part_rows": part_rows,
        "final_rows": final_rows,
    }


def _process_year_rasters(
    year: int, paths: dict[str, Path]
) -> dict[str, int | str]:
    """Extract and finalize a year, collecting every raster failure."""
    input_path = paths["input_path"]
    if not input_path.is_file():
        logger.error("INPUT_MISSING year=%s path=%s", year, input_path)
        raise YearProcessingError(year, [f"INPUT_MISSING path={input_path}"])

    raster_paths = find_year_masked_tifs(year)
    if not raster_paths:
        raster_dir = MASKED_TIF_DIR / str(year)
        logger.error("NO_MASKED_TIFS year=%s path=%s", year, raster_dir)
        raise YearProcessingError(year, [f"NO_MASKED_TIFS path={raster_dir}"])

    points = read_year_points(input_path, year)
    paths["parts_dir"].mkdir(parents=True, exist_ok=True)
    logger.info(
        "Starting Step12 year=%s with point_rows=%s raster_count=%s",
        year,
        len(points),
        len(raster_paths),
    )

    raster_failures: list[str] = []
    no_result_rasters = 0
    for raster_index, raster_path in enumerate(raster_paths):
        try:
            part_df = extract_raster_points(raster_path, points, year=year)
        except RasterProcessingError as exc:
            failure = f"{exc.reason} raster={raster_path}: {exc.detail}"
            raster_failures.append(failure)
            logger.error(
                "%s year=%s raster=%s stage=extract error=%s",
                exc.reason,
                year,
                raster_path,
                exc.detail,
            )
            continue
        except Exception as exc:
            failure = f"RASTER_PROCESSING_FAILED raster={raster_path}: {exc}"
            raster_failures.append(failure)
            logger.error(
                "RASTER_PROCESSING_FAILED year=%s raster=%s "
                "stage=extract error=%s",
                year,
                raster_path,
                exc,
                exc_info=True,
            )
            continue

        if part_df.empty:
            no_result_rasters += 1
            continue

        try:
            part_path = write_part(part_df, paths["parts_dir"], raster_index)
        except Exception as exc:
            failure = f"PART_WRITE_FAILED raster={raster_path}: {exc}"
            raster_failures.append(failure)
            logger.error(
                "PART_WRITE_FAILED year=%s raster=%s "
                "stage=part_write error=%s",
                year,
                raster_path,
                exc,
                exc_info=True,
            )
            continue

        logger.info(
            "Wrote Step12 part for year=%s raster=%s rows=%s path=%s",
            year,
            raster_path,
            len(part_df),
            part_path,
        )

    if raster_failures:
        raise YearProcessingError(year, raster_failures)

    try:
        finalize_result = finalize_year(
            paths["tmp_dir"], paths["parts_dir"], year, paths["output_path"]
        )
    except Exception as exc:
        logger.error(
            "FINALIZE_FAILED year=%s stage=finalize error=%s", year, exc
        )
        raise YearProcessingError(year, [f"FINALIZE_FAILED: {exc}"]) from exc

    return {
        "status": finalize_result["status"],
        "raster_count": len(raster_paths),
        "no_result_rasters": no_result_rasters,
        "part_rows": finalize_result["part_rows"],
        "final_rows": finalize_result["final_rows"],
    }


def process_year(year: int) -> dict[str, int | str]:
    """处理单年；技术失败不发布结果，正常无结果不写空 parquet."""
    paths = year_paths(year)
    tmp_dir = paths["tmp_dir"]
    output_path = paths["output_path"]
    result: dict[str, int | str] | None = None
    run_error: YearProcessingError | None = None

    try:
        try:
            reset_year_run(year, tmp_dir, output_path)
        except OSError as exc:
            logger.error(
                "CLEANUP_FAILED year=%s stage=reset error=%s", year, exc
            )
            raise YearProcessingError(
                year, [f"CLEANUP_FAILED stage=reset: {exc}"]
            ) from exc

        result = _process_year_rasters(year, paths)
    except YearProcessingError as exc:
        run_error = exc
    except Exception as exc:
        logger.error(
            "YEAR_PROCESSING_FAILED year=%s error=%s", year, exc, exc_info=True
        )
        run_error = YearProcessingError(
            year, [f"YEAR_PROCESSING_FAILED: {exc}"]
        )
    finally:
        try:
            cleanup_year_artifacts(year, tmp_dir, output_path)
        except OSError as exc:
            logger.error(
                "CLEANUP_FAILED year=%s stage=final error=%s", year, exc
            )
            cleanup_failure = f"CLEANUP_FAILED stage=final: {exc}"
            prior_failures = () if run_error is None else run_error.failures
            failures = [*prior_failures, cleanup_failure]
            try:
                output_path.unlink()
                logger.info(
                    "CLEANUP_REMOVED_OUTPUT year=%s path=%s", year, output_path
                )
            except FileNotFoundError:
                pass
            except OSError as output_exc:
                logger.error(
                    "OUTPUT_REMOVAL_FAILED year=%s path=%s error=%s",
                    year,
                    output_path,
                    output_exc,
                )
                failures.append(
                    f"OUTPUT_REMOVAL_FAILED path={output_path}: {output_exc}"
                )
            run_error = YearProcessingError(year, failures)

    if run_error is not None:
        raise run_error
    assert result is not None, (
        "successful Step12 year must produce a result summary"
    )
    return result


def main() -> None:
    """处理全部配置年份，并在末尾汇总技术失败."""
    configure_file_logging(LOG_FILE)
    logger.info(
        "Starting Step12 masked TIFF point extraction for years=%s", YEARS
    )
    successful_years: list[int] = []
    no_result_years: list[int] = []
    failed_years: dict[int, tuple[str, ...]] = {}

    for year in YEARS:
        try:
            result = process_year(year)
        except YearProcessingError as exc:
            failed_years[year] = exc.failures
            logger.error("YEAR_FAILED year=%s reasons=%s", year, exc.failures)
            continue
        if result["status"] == "no_valid_rows":
            no_result_years.append(year)
        else:
            successful_years.append(year)

    logger.info(
        "STEP12_SUMMARY successful_years=%s "
        "no_result_years=%s failed_years=%s",
        successful_years,
        no_result_years,
        sorted(failed_years),
    )
    if failed_years:
        failed_label = ", ".join(map(str, sorted(failed_years)))
        logger.error("STEP12_FAILED_YEARS years=%s", failed_label)
        raise RuntimeError(f"Step12 failed years: {failed_label}")


if __name__ == "__main__":
    main()
