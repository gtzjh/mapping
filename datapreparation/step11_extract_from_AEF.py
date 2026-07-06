"""
用途：
  从 AEF 年度 VRT 栅格中为年度样点抽取 64 个 AEF 波段特征。
核心流程：
  1. 按 YEARS 逐年处理；每个年份内按 MAX_RASTER_WORKERS 并行处理多个 AEF VRT 栅格。
  2. 清理年度临时目录，并检查年度样点和 AEF 年度 VRT；缺失时记录 warning 并跳过该年份。
  3. 读取年度样点；每张 AEF VRT 改写为指向同目录本地 TIFF 的临时 VRT，再用栅格 WGS84 bbox 粗筛候选点并写入临时 candidate parquet。
  4. 子进程读取单个栅格的 candidate parquet，将候选点重投影到栅格 CRS，按 bounds 和像元行列号再次过滤后，以最小包围窗口批量读取 raw AEF 波段值；任一波段为 AEF_NODATA 的像素整行移除，写入对应 part parquet 后退出。
  5. 合并年度 part，移除防御性空波段行，按 id 保留首条记录，将 AEF 波段反量化并 L2 归一化后写出年度结果并删除临时目录。
参考文档：
  AEF README：https://source.coop/tge-labs/aef/README.md；
  AEF 年度栅格目录：/mnt/d/AEF/v1/annual。
输入目录与命名：
  sync/step7_after_GEE/global_<year>.parquet；
  /mnt/d/AEF/v1/annual/<year>/**/*.vrt；
  同名本地 TIFF 作为临时 VRT 的 SourceDataset。
输出目录与命名：
  sync/step11_extract_from_AEF/global_<year>.parquet；
  sync/step11_extract_from_AEF/_tmp_<year>。
可配置参数：
  YEARS、MAX_RASTER_WORKERS、INPUT_DIR、AEF_DIR、OUTPUT_DIR、LOG_FILE、AEF_NODATA、AEF_DEQUANTIZATION_SCALE、RASTER_WGS84_BOUNDS_BUFFER 及输入输出字段常量。
重要说明：
  1. 年度结果按 OUTPUT_COLUMNS 固定字段顺序写出；没有有效 part 时写出显式字段类型的空 parquet。
  2. 栅格必须包含 64 个波段、CRS 和有效几何元数据；不满足条件或抽取失败的栅格会记录 warning 并返回空结果。
  3. 栅格抽取通过最小包围窗口一次读入覆盖区域，再按像元行列号索引点值，不做插值；任一 AEF_NODATA 会使整行 AEF 记录被移除，不输出部分缺失的 embedding。
  4. prepare_raster_extraction_task() 可在主进程中写出单栅格 candidate parquet；无候选点时不写 candidate 文件。
  5. 临时 part 保存完整 raw AEF 整数值；最终年度 parquet 只保存反量化且 L2 归一化后的浮点 AEF 值。
  6. run_raster_extraction_tasks() 可用 spawn 进程池执行任务；主进程负责清理 candidate parquet，进程池损坏时串行重试未完成任务。
  7. 反量化后无法得到有限正 L2 范数的记录会在最终合并阶段被移除并记录 warning。
  8. 模块导入时配置 stderr 日志；直接运行 main() 时额外向 LOG_FILE 追加文件日志，直接调用 process_year() 不会自动添加文件日志。
"""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
import logging
import multiprocessing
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
# 同一年内并行处理的 AEF 栅格数量；设为 1 或更小可回退为串行执行。
MAX_RASTER_WORKERS = 2
# 年度样点输入目录。
INPUT_DIR = PROJECT_ROOT / "sync" / "step7_after_GEE"
# AEF 年度栅格根目录。
AEF_DIR = Path("/mnt/d/AEF/v1/annual")
# Step11 年度 parquet 输出目录。
OUTPUT_DIR = PROJECT_ROOT / "sync" / "step11_extract_from_AEF"
# Step11 日志文件路径；直接运行脚本时追加写入。
LOG_FILE = PROJECT_ROOT / "sync" / "step11_extract_from_AEF" / "step11_extract_from_AEF.log"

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
logging.basicConfig(
    level=logging.INFO,
    format=LOG_FORMAT,
    datefmt=LOG_DATE_FORMAT,
    force=True,
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RasterExtractionTask:
    """单个 AEF 栅格抽取任务，供主进程和子进程通过 pickle 传递。"""

    raster_index: int
    raster_path: Path
    extraction_path: Path
    candidate_path: Path
    part_path: Path


@dataclass(frozen=True)
class RasterExtractionResult:
    """单个 AEF 栅格抽取任务的最小返回状态。"""

    raster_index: int
    raster_path: Path
    part_path: Path
    rows: int


def configure_file_logging(log_file: Path) -> None:
    """为当前脚本添加一个追加写入的文件日志 handler。"""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    resolved_log_file = log_file.resolve()
    root_logger = logging.getLogger()
    for handler in root_logger.handlers:
        if not isinstance(handler, logging.FileHandler):
            continue
        if Path(handler.baseFilename).resolve() == resolved_log_file:
            return

    file_handler = logging.FileHandler(resolved_log_file, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root_logger.addHandler(file_handler)
    logger.info("Logging to file: %s", resolved_log_file)


def year_paths(year: int) -> dict[str, Path]:
    """返回指定年份的 Step11 输入、输出和临时路径。"""
    tmp_dir = OUTPUT_DIR / f"_tmp_{year}"
    return {
        "input_path": INPUT_DIR / f"global_{year}.parquet",
        "output_path": OUTPUT_DIR / f"global_{year}.parquet",
        "tmp_dir": tmp_dir,
        "tmp_vrt_dir": tmp_dir / "vrt",
        "tmp_candidate_dir": tmp_dir / "candidates",
    }


def find_year_rasters(year: int) -> list[Path]:
    """返回指定年份 AEF VRT 栅格，按路径排序。"""
    year_dir = AEF_DIR / str(year)
    if not year_dir.is_dir():
        return []
    return sorted(year_dir.rglob("*.vrt"))


def write_local_source_vrt(vrt_path: Path, tmp_vrt_dir: Path) -> Path:
    """将 VRT 的源数据改写为同目录本地 TIFF，并写入临时 VRT 目录。"""
    local_tiff = vrt_path.with_suffix(".tiff")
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


def read_year_points(input_path: Path, year: int) -> pd.DataFrame:
    """读取指定年份样点，并保持输入字段顺序。"""
    schema_columns = set(pq.read_schema(input_path).names)
    missing_columns = set(POINT_COLUMNS) - schema_columns
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Year point input for year={year} has missing columns: {missing}")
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


def prepare_aef_embeddings(df: pd.DataFrame) -> pd.DataFrame:
    """将 AEF 原始整数波段值反量化并按行 L2 归一化为最终输出值。"""
    raw_values = df.loc[:, BAND_COLUMNS].astype("float64")
    dequantized_values = ((raw_values / AEF_DEQUANTIZATION_SCALE) ** 2) * np.sign(raw_values)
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
        ],
        axis=1,
    )
    return result.loc[:, OUTPUT_COLUMNS].reset_index(drop=True)


def read_part_files(tmp_dir: Path) -> list[pd.DataFrame]:
    """按文件名顺序读取年度临时 part parquet。"""
    return [pd.read_parquet(path) for path in sorted(tmp_dir.glob("part_*.parquet"))]


def write_part_file(part_df: pd.DataFrame, part_path: Path) -> Path:
    """将单个栅格抽取结果写入固定路径的临时 part parquet。"""
    part_path.parent.mkdir(parents=True, exist_ok=True)
    part_df.loc[:, OUTPUT_COLUMNS].to_parquet(part_path, index=False)
    return part_path


def write_part(part_df: pd.DataFrame, tmp_dir: Path, part_index: int) -> Path:
    """将单个栅格抽取结果写入年度临时 part parquet。"""
    return write_part_file(part_df, tmp_dir / f"part_{part_index:06d}.parquet")


def run_raster_extraction_task(task: RasterExtractionTask) -> RasterExtractionResult:
    """在当前进程中执行单个栅格任务，并在有结果时写出固定 part parquet。"""
    candidate_points = pd.read_parquet(task.candidate_path, columns=list(POINT_COLUMNS))
    part_df = extract_raster_points(task.extraction_path, candidate_points)
    if part_df.empty:
        return RasterExtractionResult(
            raster_index=task.raster_index,
            raster_path=task.raster_path,
            part_path=task.part_path,
            rows=0,
        )

    write_part_file(part_df, task.part_path)
    return RasterExtractionResult(
        raster_index=task.raster_index,
        raster_path=task.raster_path,
        part_path=task.part_path,
        rows=len(part_df),
    )


def run_raster_extraction_tasks_serial(
    tasks: list[RasterExtractionTask],
) -> Iterator[tuple[RasterExtractionTask, RasterExtractionResult | None, Exception | None]]:
    """串行执行栅格任务，并由调用方复用同一结果协议。"""
    for task in tasks:
        try:
            result = run_raster_extraction_task(task)
            yield task, result, None
        except Exception as exc:
            yield task, None, exc
        finally:
            task.candidate_path.unlink(missing_ok=True)


def run_raster_extraction_tasks(
    tasks: list[RasterExtractionTask],
) -> Iterator[tuple[RasterExtractionTask, RasterExtractionResult | None, Exception | None]]:
    """执行栅格任务，并由主进程清理每个 candidate parquet。"""
    if not tasks:
        return

    if MAX_RASTER_WORKERS <= 1:
        yield from run_raster_extraction_tasks_serial(tasks)
        return

    max_workers = min(MAX_RASTER_WORKERS, len(tasks))
    completed_indexes: set[int] = set()
    pool_broken = False
    futures = {}
    try:
        with ProcessPoolExecutor(
            max_workers=max_workers,
            max_tasks_per_child=1,
            mp_context=multiprocessing.get_context("spawn"),
        ) as executor:
            for task in tasks:
                futures[executor.submit(run_raster_extraction_task, task)] = task
            for future in as_completed(futures):
                task = futures[future]
                try:
                    result = future.result()
                except BrokenProcessPool as exc:
                    pool_broken = True
                    logger.warning(
                        "Step11 AEF process pool broke; retrying unfinished raster tasks "
                        "serially: %s",
                        exc,
                    )
                    break
                except Exception as exc:
                    completed_indexes.add(task.raster_index)
                    task.candidate_path.unlink(missing_ok=True)
                    yield task, None, exc
                else:
                    completed_indexes.add(task.raster_index)
                    task.candidate_path.unlink(missing_ok=True)
                    yield task, result, None
    except BrokenProcessPool as exc:
        pool_broken = True
        logger.warning(
            "Step11 AEF process pool broke; retrying unfinished raster tasks serially: %s",
            exc,
        )

    if pool_broken:
        for future, task in futures.items():
            if task.raster_index in completed_indexes or not future.done():
                continue
            try:
                result = future.result()
            except BrokenProcessPool:
                continue
            except Exception as exc:
                completed_indexes.add(task.raster_index)
                task.candidate_path.unlink(missing_ok=True)
                yield task, None, exc
            else:
                completed_indexes.add(task.raster_index)
                task.candidate_path.unlink(missing_ok=True)
                yield task, result, None

        fallback_tasks = [
            task
            for task in tasks
            if task.raster_index not in completed_indexes and task.candidate_path.exists()
        ]
        yield from run_raster_extraction_tasks_serial(fallback_tasks)


def wgs84_candidate_mask(
    points: pd.DataFrame,
    lon_min: float,
    lat_min: float,
    lon_max: float,
    lat_max: float,
    buffer: float = RASTER_WGS84_BOUNDS_BUFFER,
) -> pd.Series:
    """Return a coarse buffered WGS84 bbox mask for AEF rasters."""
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
        logger.warning("Skipping %s: raster bounds contain non-finite values", dataset.name)
        return False

    x_min = min(bounds.left, bounds.right)
    x_max = max(bounds.left, bounds.right)
    y_min = min(bounds.bottom, bounds.top)
    y_max = max(bounds.bottom, bounds.top)
    if x_min >= x_max or y_min >= y_max:
        logger.warning("Skipping %s: raster bounds are invalid: %s", dataset.name, bounds)
        return False

    transform = dataset.transform
    determinant = (transform.a * transform.e) - (transform.b * transform.d)
    if not np.isfinite(determinant) or determinant == 0:
        logger.warning("Skipping %s: raster transform is invalid: %s", dataset.name, transform)
        return False

    return True


def checked_raster_wgs84_bounds(
    dataset: rasterio.io.DatasetReader,
) -> tuple[float, float, float, float] | None:
    """检查 AEF 栅格元数据，并返回可用栅格的 WGS84 bbox。"""
    if dataset.count != len(BAND_COLUMNS):
        logger.warning(
            "Skipping %s: expected 64 bands, found %s",
            dataset.name,
            dataset.count,
        )
        return None

    if dataset.crs is None:
        logger.warning("Skipping %s: raster CRS is missing", dataset.name)
        return None

    if not raster_geometry_is_valid(dataset):
        return None

    return raster_wgs84_bounds(dataset)


def prefilter_raster_candidates(
    extraction_path: Path,
    points: pd.DataFrame,
) -> pd.DataFrame:
    """在主进程中用栅格 WGS84 bbox 粗筛候选点。"""
    try:
        with rasterio.open(extraction_path) as dataset:
            raster_bounds = checked_raster_wgs84_bounds(dataset)
            if raster_bounds is None:
                return points.iloc[0:0].loc[:, POINT_COLUMNS].copy()
    except (RasterioIOError, ValueError, RuntimeError) as exc:
        raise RuntimeError(f"raster candidate prefilter failed: {exc}") from exc

    lon_min, lat_min, lon_max, lat_max = raster_bounds
    candidate_mask = wgs84_candidate_mask(points, lon_min, lat_min, lon_max, lat_max)
    return points.loc[candidate_mask, POINT_COLUMNS].copy()


def prepare_raster_extraction_task(
    raster_path: Path,
    raster_index: int,
    points: pd.DataFrame,
    tmp_dir: Path,
    tmp_vrt_dir: Path,
    tmp_candidate_dir: Path,
) -> RasterExtractionTask | None:
    """准备单个栅格任务；无候选点时不写 candidate parquet。"""
    extraction_path = write_local_source_vrt(raster_path, tmp_vrt_dir)
    candidate_points = prefilter_raster_candidates(extraction_path, points)
    if candidate_points.empty:
        return None

    tmp_candidate_dir.mkdir(parents=True, exist_ok=True)
    candidate_path = tmp_candidate_dir / f"candidate_{raster_index:06d}.parquet"
    candidate_points.loc[:, POINT_COLUMNS].to_parquet(candidate_path, index=False)
    return RasterExtractionTask(
        raster_index=raster_index,
        raster_path=raster_path,
        extraction_path=extraction_path,
        candidate_path=candidate_path,
        part_path=tmp_dir / f"part_{raster_index:06d}.parquet",
    )


def extract_raster_points(raster_path: Path, points: pd.DataFrame) -> pd.DataFrame:
    """按样点从单个 AEF 栅格抽取波段值。"""
    try:
        with rasterio.open(raster_path) as dataset:
            raster_bounds = checked_raster_wgs84_bounds(dataset)
            if raster_bounds is None:
                return empty_output_frame()

            lon_min, lat_min, lon_max, lat_max = raster_bounds
            candidate_mask = wgs84_candidate_mask(points, lon_min, lat_min, lon_max, lat_max)
            if not candidate_mask.any():
                return empty_output_frame()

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
            x_min, x_max = sorted((bounds.left, bounds.right))
            y_min, y_max = sorted((bounds.bottom, bounds.top))
            in_bounds = (
                (xs_array >= x_min)
                & (xs_array <= x_max)
                & (ys_array >= y_min)
                & (ys_array <= y_max)
            )

            if not in_bounds.any():
                return empty_output_frame()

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
                return empty_output_frame()

            candidate_points = candidate_points.loc[valid_pixels].reset_index(drop=True)
            valid_rows = row_array[valid_pixels]
            valid_cols = col_array[valid_pixels]
            row_min, row_max = valid_rows.min(), valid_rows.max()
            col_min, col_max = valid_cols.min(), valid_cols.max()
            window = rasterio.windows.Window(
                col_off=col_min,
                row_off=row_min,
                width=col_max - col_min + 1,
                height=row_max - row_min + 1,
            )
            window_data = dataset.read(window=window)
            band_values = window_data[:, valid_rows - row_min, valid_cols - col_min].T
    except (RasterioIOError, ValueError, RuntimeError) as exc:
        logger.warning("Skipping %s: raster extraction failed: %s", raster_path, exc)
        return empty_output_frame()

    valid_embedding_mask = ~(band_values == AEF_NODATA).any(axis=1)
    if not valid_embedding_mask.any():
        return empty_output_frame()

    candidate_points = candidate_points.loc[valid_embedding_mask].reset_index(drop=True)
    band_values = band_values[valid_embedding_mask]
    band_df = pd.DataFrame(band_values, columns=BAND_COLUMNS)
    result = pd.concat(
        [
            candidate_points.loc[:, POINT_COLUMNS].reset_index(drop=True),
            band_df.reset_index(drop=True),
        ],
        axis=1,
    )
    return result.loc[:, OUTPUT_COLUMNS]


def finalize_year(tmp_dir: Path, year: int, output_path: Path) -> dict[str, int]:
    """合并并清理指定年份的临时 part parquet，写出最终年度结果。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    parts = read_part_files(tmp_dir)

    if not parts:
        logger.warning("No Step11 AEF part files found for year=%s in %s", year, tmp_dir)
        empty_output_frame().to_parquet(output_path, index=False)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return {"part_rows": 0, "final_rows": 0}

    combined = pd.concat(parts, ignore_index=True)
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
            "Dropped %s Step11 AEF rows with non-normalizable embeddings for year=%s",
            invalid_norm_rows,
            year,
        )
    final.to_parquet(output_path, index=False)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    logger.info(
        "Finalized Step11 AEF year=%s from part_rows=%s to final_rows=%s at %s",
        year,
        part_rows,
        len(final),
        output_path,
    )
    return {"part_rows": part_rows, "final_rows": len(final)}


def process_year(year: int) -> dict[str, int | bool]:
    """处理单个年份：查找栅格、写出 part，并合并为年度结果。"""
    paths = year_paths(year)
    tmp_dir = paths["tmp_dir"]
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    input_path = paths["input_path"]
    if not input_path.is_file():
        logger.warning("Missing yearly point input for year=%s at %s; skipping", year, input_path)
        return {
            "skipped": True,
            "raster_count": 0,
            "skipped_rasters": 0,
            "part_rows": 0,
            "final_rows": 0,
        }

    rasters = find_year_rasters(year)
    if not rasters:
        logger.warning("No AEF VRT files found for year=%s in %s; skipping", year, AEF_DIR / str(year))
        return {
            "skipped": True,
            "raster_count": 0,
            "skipped_rasters": 0,
            "part_rows": 0,
            "final_rows": 0,
        }

    tmp_dir.mkdir(parents=True)
    tmp_vrt_dir = paths["tmp_vrt_dir"]
    tmp_candidate_dir = paths["tmp_candidate_dir"]

    points = read_year_points(input_path, year)
    logger.info(
        "Starting Step11 AEF year=%s with point_rows=%s raster_count=%s",
        year,
        len(points),
        len(rasters),
    )

    tasks: list[RasterExtractionTask] = []
    skipped_rasters = 0
    for raster_index, raster_path in enumerate(rasters):
        try:
            task = prepare_raster_extraction_task(
                raster_path=raster_path,
                raster_index=raster_index,
                points=points,
                tmp_dir=tmp_dir,
                tmp_vrt_dir=tmp_vrt_dir,
                tmp_candidate_dir=tmp_candidate_dir,
            )
        except Exception as exc:
            skipped_rasters += 1
            logger.warning(
                "Skipping raster during task preparation: %s; error=%s",
                raster_path,
                exc,
            )
            continue

        if task is None:
            skipped_rasters += 1
            logger.warning(
                "No Step11 AEF candidate rows for year=%s raster=%s",
                year,
                raster_path,
            )
            continue

        tasks.append(task)

    for task, result, error in run_raster_extraction_tasks(tasks):
        if error is not None:
            skipped_rasters += 1
            logger.warning(
                "Skipping raster after extraction error: %s; error=%s",
                task.raster_path,
                error,
            )
            continue

        if result is None or result.rows == 0:
            skipped_rasters += 1
            logger.warning(
                "No Step11 AEF rows extracted for year=%s raster=%s",
                year,
                task.raster_path,
            )
            continue

        logger.info(
            "Wrote Step11 AEF part for year=%s raster=%s rows=%s path=%s",
            year,
            task.raster_path,
            result.rows,
            result.part_path,
        )

    finalize_result = finalize_year(tmp_dir, year, paths["output_path"])
    return {
        "skipped": False,
        "raster_count": len(rasters),
        "skipped_rasters": skipped_rasters,
        "part_rows": finalize_result["part_rows"],
        "final_rows": finalize_result["final_rows"],
    }


def main() -> None:
    """运行 Step11 AEF 抽取入口。"""
    configure_file_logging(LOG_FILE)
    logger.info("Starting Step11 AEF extraction for years=%s", YEARS)
    for year in YEARS:
        process_year(year)


if __name__ == "__main__":
    main()
