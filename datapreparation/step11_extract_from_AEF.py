"""
用途：
  为 Step11 从 AEF 年度栅格提取样点特征提供入口、路径约定和日志配置。
核心流程：
  1. 按 YEARS 遍历需要处理的年份。
  2. 检查 Step4 年度样点和 AEF 年度 TIFF 栅格；缺失时记录 warning 并跳过。
  3. 从 Step4 清洗结果读取年度样点，按栅格顺序抽取 AEF 值到临时 part parquet。
  4. 合并年度临时 part，移除全波段缺失行，按 id 保留首条记录，写出年度结果。
参考文档：
  AEF 年度栅格目录：/mnt/d/AEF/v1/annual。
输入目录与命名：
  sync/step4_clean/global_<year>.parquet；
  /mnt/d/AEF/v1/annual/<year>/**/*.tiff。
输出目录与命名：
  sync/step11_extract_from_AEF/global_<year>.parquet；
  sync/step11_extract_from_AEF/_tmp_<year>。
可配置参数：
  YEARS、INPUT_DIR、AEF_DIR、OUTPUT_DIR、LOG_FILE 及输入输出字段常量。
重要说明：
  1. 年度结果按 OUTPUT_COLUMNS 固定字段顺序写出；无 part 时写出显式字段类型的空 parquet。
  2. 栅格抽取只读取点所在像素，不做插值；AEF_NODATA 写为缺失。
  3. 日志同时输出到 stderr 和 LOG_FILE；直接运行脚本不接收 CLI 参数。
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.warp import transform as transform_coordinates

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

    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)


def year_input_path(year: int) -> Path:
    """返回指定年份的 Step4 输入 parquet 路径。"""
    return INPUT_DIR / f"global_{year}.parquet"


def year_output_path(year: int) -> Path:
    """返回指定年份的 Step11 输出 parquet 路径。"""
    return OUTPUT_DIR / f"global_{year}.parquet"


def year_tmp_dir(year: int) -> Path:
    """返回指定年份的 Step11 临时目录。"""
    return OUTPUT_DIR / f"_tmp_{year}"


def find_year_rasters(year: int) -> list[Path]:
    """返回指定年份 AEF TIFF 栅格，按路径排序。"""
    year_dir = AEF_DIR / str(year)
    if not year_dir.is_dir():
        return []
    return sorted(year_dir.rglob("*.tiff"))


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

            xs, ys = transform_coordinates(
                "EPSG:4326",
                dataset.crs,
                points[LON_COLUMN].to_numpy(),
                points[LAT_COLUMN].to_numpy(),
            )
            xs_array = np.asarray(xs)
            ys_array = np.asarray(ys)
            bounds = dataset.bounds
            in_bounds = (
                (xs_array >= bounds.left)
                & (xs_array < bounds.right)
                & (ys_array > bounds.bottom)
                & (ys_array <= bounds.top)
            )

            if not in_bounds.any():
                return empty_extraction_frame()

            candidate_points = points.loc[in_bounds].reset_index(drop=True)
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
        LOGGER.warning("No AEF TIFF files found for year=%s in %s; skipping", year, AEF_DIR / str(year))
        return YearProcessResult(
            skipped=True,
            raster_count=0,
            skipped_rasters=0,
            part_rows=0,
            final_rows=0,
        )

    tmp_dir = year_tmp_dir(year)
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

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
            part_df = extract_raster_points(raster_path, points)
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
