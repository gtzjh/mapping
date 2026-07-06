"""
用途：
  为 Step11 从 AEF 年度 VRT 栅格提取样点特征提供入口、路径约定和日志配置。
核心流程：
  1. 按 YEARS 遍历需要处理的年份。
  2. 检查 Step4 年度样点和 AEF 年度 VRT 栅格；缺失时记录 warning 并跳过。
  3. 从 Step4 清洗结果读取年度样点；每张 AEF VRT 先改写为本地 TIFF 源的临时 VRT，再用 bounds 反算到 WGS84，经纬度粗筛候选点。
  4. 重投影候选点并抽取 raw int8 AEF 值到临时 part parquet。
  5. 合并年度临时 part，移除全波段缺失行，按 id 保留首条记录，反量化 AEF 波段后写出年度结果。
参考文档：
  docs/superpowers/specs/2026-07-05-step11-aef-extraction-design.md；
  docs/superpowers/specs/2026-07-06-step11-aef-bounds-prefilter-and-logging-design.md；
  docs/superpowers/specs/2026-07-06-step11-aef-local-vrt-dequantization-design.md；
  AEF README：https://source.coop/tge-labs/aef/README.md；
  AEF 年度栅格目录：/mnt/d/AEF/v1/annual。
输入目录与命名：
  sync/step4_clean/global_<year>.parquet；
  /mnt/d/AEF/v1/annual/<year>/**/*.vrt；
  同名本地 TIFF 作为临时 VRT 的 SourceDataset。
输出目录与命名：
  sync/step11_extract_from_AEF/global_<year>.parquet；
  sync/step11_extract_from_AEF/_tmp_<year>。
可配置参数：
  YEARS、INPUT_DIR、AEF_DIR、OUTPUT_DIR、LOG_FILE 及输入输出字段常量。
重要说明：
  1. 年度结果按 OUTPUT_COLUMNS 固定字段顺序写出；无 part 时写出显式字段类型的空 parquet。
  2. 栅格抽取只读取点所在像素，不做插值；AEF_NODATA 写为缺失。
  3. 临时 part 保存 raw int8 AEF 值；最终年度 parquet 只保存反量化后的浮点 AEF 值。
  4. 栅格抽取先用 WGS84 bbox 粗筛候选点，再用栅格 CRS bounds 和像元行列号做最终判断，避免全球点直接进入分区投影。
  5. 日志同时输出到 stderr 和 LOG_FILE；直接调用 process_year() 时也会初始化文件日志并及时 flush。
  6. 直接运行脚本不接收 CLI 参数。
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.warp import transform as transform_coordinates
from rasterio.warp import transform_bounds

# 项目根目录；用于拼接默认输入输出路径。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 需要处理的年份；默认先处理 2024 年数据。
YEARS = (2024,)
# Step4 清洗后的年度样点输入目录。
INPUT_DIR = PROJECT_ROOT / "sync" / "step4_clean"
# AEF 年度栅格根目录。
AEF_DIR = Path("/mnt/d/AEF/v1/annual")
# Step11 年度 parquet 输出目录。
OUTPUT_DIR = PROJECT_ROOT / "sync" / "step11_extract_from_AEF"
# Step11 日志文件路径；沿用 AEF 下载目录集中保存 AEF 相关日志。
LOG_FILE = PROJECT_ROOT / "sync" / "step10_AEF_download" / "step11_extract_from_AEF.log"

# 输入输出字段契约。
ID_COLUMN = "id"
YEAR_COLUMN = "year"
LAT_COLUMN = "decimalLatitude"
LON_COLUMN = "decimalLongitude"
POINT_COLUMNS = (ID_COLUMN, YEAR_COLUMN, LAT_COLUMN, LON_COLUMN)
BAND_COLUMNS = tuple(f"A{i:02d}" for i in range(64))
OUTPUT_COLUMNS = POINT_COLUMNS + BAND_COLUMNS

# AEF 栅格中的 nodata 值。
AEF_NODATA = -128
# AEF 原始整数波段值反量化使用的缩放常数。
AEF_DEQUANTIZATION_SCALE = 127.5
# WGS84 bbox 粗筛缓冲（度）；最终是否入栅格仍由栅格 CRS 判断。
RASTER_WGS84_BOUNDS_BUFFER = 1e-9

LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class YearFinalizeResult:
    part_rows: int
    final_rows: int


@dataclass(frozen=True)
class YearProcessResult:
    skipped: bool
    raster_count: int
    skipped_rasters: int
    part_rows: int
    final_rows: int


class FlushingFileHandler(logging.FileHandler):
    """File handler that flushes each Step11 log record promptly."""

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()


def setup_logging(logger: logging.Logger = LOGGER) -> None:
    """配置 Step11 日志，确保重复调用不会叠加 handler。"""
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(logging.INFO)
    logger.propagate = False

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    file_handler = FlushingFileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)


def ensure_logging_configured(logger: logging.Logger = LOGGER) -> None:
    """Ensure Step11 logging is available for direct function calls."""
    has_step11_file_handler = any(
        isinstance(handler, FlushingFileHandler) and Path(handler.baseFilename).resolve() == LOG_FILE.resolve()
        for handler in logger.handlers
    )
    has_stream_handler = any(
        isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler)
        for handler in logger.handlers
    )
    if not has_step11_file_handler or not has_stream_handler:
        setup_logging(logger)


def year_input_path(year: int) -> Path:
    """返回指定年份的 Step4 输入 parquet 路径。"""
    return INPUT_DIR / f"global_{year}.parquet"


def year_output_path(year: int) -> Path:
    """返回指定年份的 Step11 输出 parquet 路径。"""
    return OUTPUT_DIR / f"global_{year}.parquet"


def year_tmp_dir(year: int) -> Path:
    """返回指定年份的 Step11 临时目录。"""
    return OUTPUT_DIR / f"_tmp_{year}"


def year_tmp_vrt_dir(year: int) -> Path:
    """返回指定年份的 Step11 临时 VRT 目录。"""
    return year_tmp_dir(year) / "vrt"


def find_year_rasters(year: int) -> list[Path]:
    """返回指定年份 AEF VRT 栅格，按路径排序。"""
    year_dir = AEF_DIR / str(year)
    if not year_dir.is_dir():
        return []
    return sorted(year_dir.rglob("*.vrt"))


def local_tiff_for_vrt(vrt_path: Path) -> Path:
    """返回本地 VRT 对应的同名 TIFF 路径。"""
    return vrt_path.with_suffix(".tiff")


def write_local_source_vrt(vrt_path: Path, tmp_vrt_dir: Path) -> Path:
    """将 VRT 的源数据改写为同目录本地 TIFF，并写入临时 VRT 目录。"""
    local_tiff = local_tiff_for_vrt(vrt_path)
    tree = ET.parse(vrt_path)
    root = tree.getroot()
    source_nodes = root.findall(".//SourceDataset")
    if not source_nodes:
        raise ValueError(f"VRT has no SourceDataset nodes: {vrt_path}")

    for source_node in source_nodes:
        source_node.text = str(local_tiff)
        source_node.set("relativeToVRT", "0")

    try:
        relative_vrt_path = vrt_path.relative_to(AEF_DIR)
    except ValueError:
        relative_vrt_path = Path(vrt_path.name)
    rewritten_path = tmp_vrt_dir / relative_vrt_path
    rewritten_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(rewritten_path, encoding="utf-8", xml_declaration=False)
    return rewritten_path


def read_year_points(year: int) -> pd.DataFrame:
    """读取指定年份 Step4 样点，并保持输入字段顺序。"""
    input_path = year_input_path(year)
    schema_columns = set(pq.read_schema(input_path).names)
    missing_columns = set(POINT_COLUMNS) - schema_columns
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Step4 input for year={year} has missing columns: {missing}")
    points = pd.read_parquet(input_path, columns=list(POINT_COLUMNS))
    return points.loc[:, POINT_COLUMNS].copy()


def empty_output_frame() -> pd.DataFrame:
    """返回符合 Step11 输出字段契约的空表。"""
    columns = {
        ID_COLUMN: pd.Series(dtype="string"),
        YEAR_COLUMN: pd.Series(dtype="int64"),
        LAT_COLUMN: pd.Series(dtype="float64"),
        LON_COLUMN: pd.Series(dtype="float64"),
    }
    columns.update({band_column: pd.Series(dtype="float64") for band_column in BAND_COLUMNS})
    return pd.DataFrame(columns, columns=OUTPUT_COLUMNS)


def drop_all_empty_band_rows(df: pd.DataFrame) -> pd.DataFrame:
    """移除所有 AEF 波段均缺失的记录，并保持输出字段顺序。"""
    has_any_band_value = df.loc[:, BAND_COLUMNS].notna().any(axis=1)
    return df.loc[has_any_band_value, OUTPUT_COLUMNS].copy()


def dequantize_aef_band_values(df: pd.DataFrame) -> pd.DataFrame:
    """将 AEF 原始整数波段值反量化为最终年度输出浮点值。"""
    raw_values = df.loc[:, BAND_COLUMNS].astype("float64")
    dequantized_values = ((raw_values / AEF_DEQUANTIZATION_SCALE) ** 2) * np.sign(raw_values)
    result = pd.concat(
        [
            df.loc[:, POINT_COLUMNS].copy(),
            dequantized_values,
        ],
        axis=1,
    )
    return result.loc[:, OUTPUT_COLUMNS]


def read_part_files(tmp_dir: Path) -> list[pd.DataFrame]:
    """按文件名顺序读取年度临时 part parquet。"""
    return [pd.read_parquet(path) for path in sorted(tmp_dir.glob("part_*.parquet"))]


def write_part(part_df: pd.DataFrame, tmp_dir: Path, part_index: int) -> Path:
    """将单个栅格抽取结果写入年度临时 part parquet。"""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    part_path = tmp_dir / f"part_{part_index:06d}.parquet"
    part_df.loc[:, OUTPUT_COLUMNS].to_parquet(part_path, index=False)
    return part_path


def empty_extraction_frame() -> pd.DataFrame:
    """返回符合 Step11 输出字段契约的空抽取结果。"""
    return empty_output_frame()


def wgs84_candidate_mask(
    points: pd.DataFrame,
    lon_min: float,
    lat_min: float,
    lon_max: float,
    lat_max: float,
    buffer: float = RASTER_WGS84_BOUNDS_BUFFER,
) -> pd.Series:
    """Return a coarse WGS84 mask, including antimeridian-crossing bounds."""
    lon_min -= buffer
    lon_max += buffer
    lat_min -= buffer
    lat_max += buffer

    latitudes = points[LAT_COLUMN]
    longitudes = points[LON_COLUMN]
    lat_mask = (latitudes >= lat_min) & (latitudes <= lat_max)

    if lon_max - lon_min >= 360:
        return lat_mask

    if lon_min < -180 or lon_max > 180:
        lon_min = ((lon_min + 180) % 360) - 180
        lon_max = ((lon_max + 180) % 360) - 180

    if lon_min <= lon_max:
        lon_mask = (longitudes >= lon_min) & (longitudes <= lon_max)
    else:
        lon_mask = (longitudes >= lon_min) | (longitudes <= lon_max)
    return lat_mask & lon_mask


def raster_wgs84_bounds(dataset: rasterio.io.DatasetReader) -> tuple[float, float, float, float]:
    """Return raster bounds as a WGS84 bbox: lon_min, lat_min, lon_max, lat_max."""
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


def raster_geometry_is_valid(dataset: rasterio.io.DatasetReader) -> bool:
    """检查栅格几何元数据是否足以进行点位像元抽取。"""
    bounds = dataset.bounds
    bounds_values = (bounds.left, bounds.right, bounds.bottom, bounds.top)
    if not all(np.isfinite(value) for value in bounds_values):
        LOGGER.warning("Skipping %s: raster bounds contain non-finite values", dataset.name)
        return False

    x_min = min(bounds.left, bounds.right)
    x_max = max(bounds.left, bounds.right)
    y_min = min(bounds.bottom, bounds.top)
    y_max = max(bounds.bottom, bounds.top)
    if x_min >= x_max or y_min >= y_max:
        LOGGER.warning("Skipping %s: raster bounds are invalid: %s", dataset.name, bounds)
        return False

    transform = dataset.transform
    determinant = (transform.a * transform.e) - (transform.b * transform.d)
    if not np.isfinite(determinant) or determinant == 0:
        LOGGER.warning("Skipping %s: raster transform is invalid: %s", dataset.name, transform)
        return False

    return True


def extract_raster_points(raster_path: Path, points: pd.DataFrame) -> pd.DataFrame:
    """按样点从单个 AEF 栅格抽取波段值。"""
    try:
        with rasterio.open(raster_path) as dataset:
            if dataset.count != len(BAND_COLUMNS):
                LOGGER.warning(
                    "Skipping %s: expected 64 bands, found %s",
                    raster_path,
                    dataset.count,
                )
                return empty_extraction_frame()

            if dataset.crs is None:
                LOGGER.warning("Skipping %s: raster CRS is missing", raster_path)
                return empty_extraction_frame()

            if not raster_geometry_is_valid(dataset):
                return empty_extraction_frame()

            lon_min, lat_min, lon_max, lat_max = raster_wgs84_bounds(dataset)
            candidate_mask = wgs84_candidate_mask(points, lon_min, lat_min, lon_max, lat_max)
            if not candidate_mask.any():
                return empty_extraction_frame()

            candidate_points = points.loc[candidate_mask].reset_index(drop=True)
            xs, ys = transform_coordinates(
                "EPSG:4326",
                dataset.crs,
                candidate_points[LON_COLUMN].to_numpy(),
                candidate_points[LAT_COLUMN].to_numpy(),
            )
            xs_array = np.asarray(xs)
            ys_array = np.asarray(ys)
            bounds = dataset.bounds
            x_min = min(bounds.left, bounds.right)
            x_max = max(bounds.left, bounds.right)
            y_min = min(bounds.bottom, bounds.top)
            y_max = max(bounds.bottom, bounds.top)
            in_bounds = (
                (xs_array >= x_min)
                & (xs_array <= x_max)
                & (ys_array >= y_min)
                & (ys_array <= y_max)
            )

            if not in_bounds.any():
                return empty_extraction_frame()

            candidate_points = candidate_points.loc[in_bounds].reset_index(drop=True)
            candidate_xs = xs_array[in_bounds]
            candidate_ys = ys_array[in_bounds]
            rows, cols = rasterio.transform.rowcol(
                dataset.transform,
                candidate_xs,
                candidate_ys,
                op=np.floor,
            )
            row_array = np.asarray(rows, dtype=int)
            col_array = np.asarray(cols, dtype=int)
            valid_pixels = (
                (row_array >= 0)
                & (row_array < dataset.height)
                & (col_array >= 0)
                & (col_array < dataset.width)
            )

            if not valid_pixels.any():
                return empty_extraction_frame()

            candidate_points = candidate_points.loc[valid_pixels].reset_index(drop=True)
            candidate_xs = candidate_xs[valid_pixels]
            candidate_ys = candidate_ys[valid_pixels]
            band_values = np.asarray(
                list(dataset.sample(zip(candidate_xs, candidate_ys, strict=True))),
            )
    except (RasterioIOError, ValueError, RuntimeError) as exc:
        LOGGER.warning("Skipping %s: raster extraction failed: %s", raster_path, exc)
        return empty_extraction_frame()

    band_df = pd.DataFrame(band_values, columns=BAND_COLUMNS)
    band_df = band_df.mask(band_df == AEF_NODATA)
    result = pd.concat(
        [
            candidate_points.loc[:, POINT_COLUMNS].reset_index(drop=True),
            band_df.reset_index(drop=True),
        ],
        axis=1,
    )
    return drop_all_empty_band_rows(result)


def finalize_year(tmp_dir: Path, year: int, output_path: Path) -> YearFinalizeResult:
    """合并并清理指定年份的临时 part parquet，写出最终年度结果。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    parts = read_part_files(tmp_dir)

    if not parts:
        LOGGER.warning("No Step11 AEF part files found for year=%s in %s", year, tmp_dir)
        empty_output_frame().to_parquet(output_path, index=False)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return YearFinalizeResult(part_rows=0, final_rows=0)

    combined = pd.concat(parts, ignore_index=True)
    part_rows = len(combined)
    final = (
        drop_all_empty_band_rows(combined)
        .drop_duplicates(subset=ID_COLUMN, keep="first")
        .loc[:, OUTPUT_COLUMNS]
        .reset_index(drop=True)
    )
    final = dequantize_aef_band_values(final)
    final.to_parquet(output_path, index=False)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    LOGGER.info(
        "Finalized Step11 AEF year=%s from part_rows=%s to final_rows=%s at %s",
        year,
        part_rows,
        len(final),
        output_path,
    )
    return YearFinalizeResult(part_rows=part_rows, final_rows=len(final))


def process_year(year: int) -> YearProcessResult:
    """处理单个年份：查找栅格、写出 part，并合并为年度结果。"""
    ensure_logging_configured()
    tmp_dir = year_tmp_dir(year)
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    input_path = year_input_path(year)
    if not input_path.is_file():
        LOGGER.warning("Missing Step4 input for year=%s at %s; skipping", year, input_path)
        return YearProcessResult(
            skipped=True,
            raster_count=0,
            skipped_rasters=0,
            part_rows=0,
            final_rows=0,
        )

    rasters = find_year_rasters(year)
    if not rasters:
        LOGGER.warning("No AEF VRT files found for year=%s in %s; skipping", year, AEF_DIR / str(year))
        return YearProcessResult(
            skipped=True,
            raster_count=0,
            skipped_rasters=0,
            part_rows=0,
            final_rows=0,
        )

    tmp_dir.mkdir(parents=True)
    tmp_vrt_dir = year_tmp_vrt_dir(year)

    points = read_year_points(year)
    LOGGER.info(
        "Starting Step11 AEF year=%s with point_rows=%s raster_count=%s",
        year,
        len(points),
        len(rasters),
    )

    part_index = 0
    skipped_rasters = 0
    for raster_path in rasters:
        try:
            extraction_path = write_local_source_vrt(raster_path, tmp_vrt_dir)
            part_df = extract_raster_points(extraction_path, points)
        except Exception as exc:
            skipped_rasters += 1
            LOGGER.warning(
                "Skipping raster after extraction error: %s; error=%s",
                raster_path,
                exc,
            )
            continue

        if part_df.empty:
            skipped_rasters += 1
            LOGGER.warning("No Step11 AEF rows extracted for year=%s raster=%s", year, raster_path)
            continue

        part_path = write_part(part_df, tmp_dir, part_index)
        LOGGER.info(
            "Wrote Step11 AEF part for year=%s raster=%s rows=%s path=%s",
            year,
            raster_path,
            len(part_df),
            part_path,
        )
        part_index += 1

    finalize_result = finalize_year(tmp_dir, year, year_output_path(year))
    return YearProcessResult(
        skipped=False,
        raster_count=len(rasters),
        skipped_rasters=skipped_rasters,
        part_rows=finalize_result.part_rows,
        final_rows=finalize_result.final_rows,
    )


def main() -> None:
    """运行 Step11 AEF 抽取入口。"""
    setup_logging()
    LOGGER.info("Starting Step11 AEF extraction for years=%s", YEARS)
    for year in YEARS:
        process_year(year)


if __name__ == "__main__":
    main()
