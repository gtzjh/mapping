"""
用途：
  将年度 LULC 分类栅格对齐到 AEF 年度 VRT 栅格，并输出包含 64 个 AEF 波段与 1 个 LULC 波段的 GeoTIFF。
核心流程：
  1. 按 YEARS 逐年处理；每年按路径排序查找 AEF VRT 与 LULC GeoTIFF。
  2. 按固定 CPU 预算创建 tile 线程池，并在所有年份复用同一并行计划。
  3. 每个 AEF VRT 改写为指向同目录本地 TIFF 的临时 VRT，并以该 VRT 的 CRS、transform、宽高作为输出网格。
  4. 先缓存年度 LULC WGS84 bbox，再用 AEF WGS84 bbox 筛选候选 LULC。
  5. 通过 nearest-neighbor 将 LULC 对齐到 AEF 网格。
  6. 按固定窗口先用 LULC 2/11 预筛选，仅对存在最终保留像元的窗口写出 AEF 与 LULC，其余读出为 -128。
参考文档：
  AEF README：https://source.coop/tge-labs/aef/README.md；
  LULC STAC：https://api.impactobservatory.com/stac-aws/collections/io-10m-annual-lulc；
  设计文档：docs/superpowers/specs/2026-07-08-step11-lulc-aef-alignment-design.md。
输入目录与命名：
  LargeImages/AEF/v1/annual/<year>/**/*.vrt；
  LargeImages/LULC/*_<year>.tif。
输出目录与命名：
  LargeImages/masked/<year>/<zone>/<aef_stem>.tif；
  LargeImages/masked/_tmp_v2_<year>/vrt 为 v2 临时改写 VRT 目录。
可配置参数：
  YEARS、AEF_DIR、LULC_DIR、OUTPUT_DIR、LOG_FILE、TMP_DIR_TEMPLATE；
  MAX_CPU_CORES（默认 12）、MAX_CONCURRENT_TILES（默认 3）；
  OUTPUT_BLOCK_SIZE（默认 1024）、AEF_NODATA、LULC_SOURCE_NODATA、OUTPUT_NODATA、OUTPUT_DTYPE；
  LULC_RETAINED_CLASSES、OUTPUT_COMPRESSION（默认 zstd）、OUTPUT_PREDICTOR、OUTPUT_ZLEVEL、OUTPUT_ZSTD_LEVEL（默认 3）。
重要说明：
  1. 默认相对路径要求从项目根目录运行。
  2. 本模块独立于旧的 step11_extract_from_AEF_LULC.py；相似工具函数在本文件内复刻。
  3. 输出为实体 65 波段 GeoTIFF；不存在保留 LULC 2/11 像元的 AEF tile 不输出。
  4. 本模块不构建内部 GeoTIFF overviews，也不生成外部 .ovr 金字塔文件。
  5. v1 与 v2 共用正式输出目录，不得同时处理同一年份。
"""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial
import logging
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import rasterio
import rasterio.windows
from rasterio.enums import Resampling
from rasterio.errors import RasterioError, RasterioIOError
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds


# 项目根目录；用于拼接默认输出路径。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 需要处理的年份；默认处理 2021、2022、2023 年。
YEARS = (
    # 2017, 2018, 2019, 2020,
    # 2021,
    2022,
    2023,
    # 2024
)
# AEF 年度 VRT 根目录，格式为 <year>/**/*.vrt。
AEF_DIR = Path("LargeImages/AEF/v1/annual")
# LULC GeoTIFF 根目录，格式为 *_<year>.tif。
LULC_DIR = Path("LargeImages/LULC")
# 65 波段 GeoTIFF 输出目录。
OUTPUT_DIR = Path("LargeImages/masked")
# 直接运行脚本时追加写入的日志文件。
LOG_FILE = OUTPUT_DIR / "step11_build_images_v2.log"
# 年度临时目录命名模板。
TMP_DIR_TEMPLATE = "_tmp_v2_{year}"
# 应用级最大 CPU 核心预算；默认 12。
MAX_CPU_CORES = 16
# 同时处理的最大 AEF tile 数；默认 3。
MAX_CONCURRENT_TILES = 8
# 输出与处理窗口边长，单位为像元；默认匹配 AEF 源 GeoTIFF 1024 像元块。
OUTPUT_BLOCK_SIZE = 1024
# AEF 栅格 nodata 值。
AEF_NODATA = -128
# LULC 源栅格 nodata 值。
LULC_SOURCE_NODATA = 0
# 输出所有波段统一 nodata 值。
OUTPUT_NODATA = -128
# 输出 GeoTIFF 数据类型。
OUTPUT_DTYPE = "int8"
# 输出 LULC 波段名称。
LULC_BAND_NAME = "LULC"
# 固定保留的 LULC 类别；2=tree，11=rangeland。
LULC_RETAINED_CLASSES = (2, 11)
# 输出 GeoTIFF 压缩方式；默认 zstd，支持 GDAL GTiff 可用压缩方式。
OUTPUT_COMPRESSION = "zstd"
# 输出 GeoTIFF predictor；默认 2 保持当前水平差分行为。
OUTPUT_PREDICTOR = 2
# DEFLATE 压缩等级；None 表示使用 GDAL 默认值。
OUTPUT_ZLEVEL = None
# ZSTD 压缩等级；默认 3 兼顾速度与体积。
OUTPUT_ZSTD_LEVEL = 3
LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
logger = logging.getLogger(__name__)

RasterBounds = tuple[float, float, float, float]
LulcBoundsIndex = dict[Path, RasterBounds]
_UNSET = object()


@dataclass(frozen=True)
class TileProcessResult:
    """单个 AEF tile 的处理结果。"""

    aef_vrt_path: Path
    output_path: Path
    written: bool
    reason: str


@dataclass(frozen=True)
class ConcurrencyPlan:
    """Step11 v2 在整个运行期间复用的不可变并行计划。"""

    requested_cpu_cores: int
    requested_tile_workers: int
    available_cpu_cores: int
    cpu_budget: int
    tile_workers: int
    gdal_compression_threads: int


def detect_available_cpu_cores() -> int:
    """返回当前进程实际可用的 CPU 核心数，优先尊重 Linux affinity。"""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError, NotImplementedError):
        return os.cpu_count() or 1


def _validate_positive_integer(value: object, name: str) -> int:
    """验证用户并行配置为正整数，且显式拒绝 bool。"""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def resolve_concurrency_plan(
    max_cpu_cores: object = _UNSET,
    max_concurrent_tiles: object = _UNSET,
) -> ConcurrencyPlan:
    """根据用户配置与进程可用 CPU 解析固定并行计划。"""
    requested_cpu_cores = _validate_positive_integer(
        MAX_CPU_CORES if max_cpu_cores is _UNSET else max_cpu_cores,
        "MAX_CPU_CORES",
    )
    requested_tile_workers = _validate_positive_integer(
        MAX_CONCURRENT_TILES
        if max_concurrent_tiles is _UNSET
        else max_concurrent_tiles,
        "MAX_CONCURRENT_TILES",
    )
    available_cpu_cores = detect_available_cpu_cores()
    cpu_budget = min(requested_cpu_cores, available_cpu_cores)
    tile_workers = min(requested_tile_workers, cpu_budget)
    gdal_compression_threads = max(1, cpu_budget - tile_workers)

    if cpu_budget < requested_cpu_cores:
        logger.warning(
            "Clamping MAX_CPU_CORES from %s to available CPU cores=%s",
            requested_cpu_cores,
            available_cpu_cores,
        )
    if tile_workers < requested_tile_workers:
        logger.warning(
            "Clamping MAX_CONCURRENT_TILES from %s to tile_workers=%s",
            requested_tile_workers,
            tile_workers,
        )

    return ConcurrencyPlan(
        requested_cpu_cores=requested_cpu_cores,
        requested_tile_workers=requested_tile_workers,
        available_cpu_cores=available_cpu_cores,
        cpu_budget=cpu_budget,
        tile_workers=tile_workers,
        gdal_compression_threads=gdal_compression_threads,
    )


def configure_file_logging(log_file: Path) -> None:
    """为当前脚本添加一个追加写入的文件日志 handler。"""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    resolved_log_file = log_file.resolve()
    root_logger = logging.getLogger()
    for handler in root_logger.handlers:
        if isinstance(handler, logging.FileHandler) and (
            Path(handler.baseFilename).resolve() == resolved_log_file
        ):
            return

    file_handler = logging.FileHandler(resolved_log_file, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root_logger.addHandler(file_handler)


def year_paths(year: int) -> dict[str, Path]:
    """返回指定年份的输出和临时路径。"""
    tmp_dir = OUTPUT_DIR / TMP_DIR_TEMPLATE.format(year=year)
    return {
        "output_year_dir": OUTPUT_DIR / str(year),
        "tmp_dir": tmp_dir,
        "tmp_vrt_dir": tmp_dir / "vrt",
    }


def find_year_aef_vrts(year: int) -> list[Path]:
    """返回指定年份 AEF VRT，按路径排序。"""
    year_dir = AEF_DIR / str(year)
    if not year_dir.is_dir():
        return []
    return sorted(year_dir.rglob("*.vrt"))


def find_year_lulc_rasters(year: int) -> list[Path]:
    """返回指定年份 LULC GeoTIFF，按路径排序。"""
    if not LULC_DIR.is_dir():
        return []
    return sorted(LULC_DIR.glob(f"*_{year}.tif"))


def output_path_for_aef_vrt(vrt_path: Path, year: int) -> Path:
    """返回单个 AEF VRT 对应的 Step11 输出 GeoTIFF 路径。"""
    year_dir = AEF_DIR / str(year)
    try:
        relative_path = vrt_path.relative_to(year_dir)
    except ValueError:
        relative_path = Path(vrt_path.name)
    return OUTPUT_DIR / str(year) / relative_path.with_suffix(".tif")


def write_local_source_vrt(vrt_path: Path, tmp_vrt_dir: Path) -> Path:
    """将 AEF VRT 的 SourceDataset 改写为同目录本地 TIFF。"""
    local_tiff = vrt_path.with_suffix(".tiff")
    tree = ET.parse(vrt_path)
    root = tree.getroot()
    source_nodes = root.findall(".//SourceDataset") + root.findall(".//SourceFilename")
    if not source_nodes:
        raise ValueError(
            f"VRT has no SourceDataset or SourceFilename nodes: {vrt_path}"
        )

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


def raster_geometry_is_valid(dataset: rasterio.io.DatasetReader) -> bool:
    """检查栅格 bounds 和 transform 是否足以进行对齐。"""
    bounds = dataset.bounds
    bounds_values = (bounds.left, bounds.right, bounds.bottom, bounds.top)
    if not all(np.isfinite(value) for value in bounds_values):
        logger.warning(
            "Skipping %s: raster bounds contain non-finite values", dataset.name
        )
        return False

    x_min, x_max = sorted((bounds.left, bounds.right))
    y_min, y_max = sorted((bounds.bottom, bounds.top))
    if x_min >= x_max or y_min >= y_max:
        logger.warning(
            "Skipping %s: raster bounds are invalid: %s", dataset.name, bounds
        )
        return False

    transform = dataset.transform
    determinant = (transform.a * transform.e) - (transform.b * transform.d)
    if not np.isfinite(determinant) or determinant == 0:
        logger.warning(
            "Skipping %s: raster transform is invalid: %s", dataset.name, transform
        )
        return False

    return True


def checked_aef_dataset(dataset: rasterio.io.DatasetReader) -> bool:
    """检查 AEF 栅格是否满足 64 波段、CRS 和几何元数据要求。"""
    if dataset.count != 64:
        logger.warning(
            "Skipping %s: expected 64 bands, found %s", dataset.name, dataset.count
        )
        return False
    if dataset.crs is None:
        logger.warning("Skipping %s: raster CRS is missing", dataset.name)
        return False
    return raster_geometry_is_valid(dataset)


def raster_wgs84_bounds(dataset: rasterio.io.DatasetReader) -> RasterBounds:
    """返回栅格 WGS84 bbox，顺序为 lon_min、lat_min、lon_max、lat_max。"""
    bounds = dataset.bounds
    x_min, x_max = sorted((bounds.left, bounds.right))
    y_min, y_max = sorted((bounds.bottom, bounds.top))
    return transform_bounds(
        dataset.crs,
        "EPSG:4326",
        x_min,
        y_min,
        x_max,
        y_max,
        densify_pts=21,
    )


def bboxes_intersect(left: RasterBounds, right: RasterBounds) -> bool:
    """判断两个 WGS84 bbox 是否相交或接触。"""
    left_min_lon, left_min_lat, left_max_lon, left_max_lat = left
    right_min_lon, right_min_lat, right_max_lon, right_max_lat = right
    return not (
        left_max_lon < right_min_lon
        or right_max_lon < left_min_lon
        or left_max_lat < right_min_lat
        or right_max_lat < left_min_lat
    )


def raster_path_wgs84_bounds(path: Path) -> RasterBounds:
    """打开栅格并返回 WGS84 bbox。"""
    with rasterio.open(path) as dataset:
        if dataset.crs is None:
            raise ValueError(f"Raster CRS is missing: {path}")
        if not raster_geometry_is_valid(dataset):
            raise ValueError(f"Raster geometry is invalid: {path}")
        return raster_wgs84_bounds(dataset)


def build_lulc_bounds_index(lulc_paths: list[Path]) -> LulcBoundsIndex:
    """为年度 LULC 栅格预先缓存 WGS84 bbox，避免每个 AEF tile 重复打开。"""
    bounds_index: LulcBoundsIndex = {}
    for lulc_path in sorted(lulc_paths):
        try:
            bounds_index[lulc_path] = raster_path_wgs84_bounds(lulc_path)
        except (RasterioIOError, ValueError, RuntimeError) as exc:
            logger.warning("Skipping LULC candidate %s: %s", lulc_path, exc)
    return bounds_index


def find_lulc_candidates(
    aef_dataset: rasterio.io.DatasetReader,
    lulc_paths: list[Path],
    lulc_bounds_index: LulcBoundsIndex | None = None,
) -> list[Path]:
    """按 WGS84 bbox 相交关系筛选单个 AEF tile 的 LULC 候选。"""
    aef_bounds = raster_wgs84_bounds(aef_dataset)
    bounds_index = (
        build_lulc_bounds_index(lulc_paths)
        if lulc_bounds_index is None
        else lulc_bounds_index
    )
    candidates = []
    for lulc_path in sorted(lulc_paths):
        lulc_bounds = bounds_index.get(lulc_path)
        if lulc_bounds is None:
            continue
        if bboxes_intersect(aef_bounds, lulc_bounds):
            candidates.append(lulc_path)
    return candidates


def destination_windows(
    *,
    width: int,
    height: int,
    block_size: int = OUTPUT_BLOCK_SIZE,
) -> Iterator[rasterio.windows.Window]:
    """按固定输出块大小生成覆盖完整目标栅格的窗口。"""
    for row_off in range(0, height, block_size):
        window_height = min(block_size, height - row_off)
        for col_off in range(0, width, block_size):
            window_width = min(block_size, width - col_off)
            yield rasterio.windows.Window(
                col_off=col_off,
                row_off=row_off,
                width=window_width,
                height=window_height,
            )


def build_output_profile(
    aef_dataset: rasterio.io.DatasetReader,
    gdal_compression_threads: int,
) -> dict[str, object]:
    """基于 AEF VRT 元数据构造 65 波段输出 GeoTIFF profile。"""
    profile = aef_dataset.profile.copy()
    profile.update(
        driver="GTiff",
        count=65,
        dtype=OUTPUT_DTYPE,
        nodata=OUTPUT_NODATA,
        width=aef_dataset.width,
        height=aef_dataset.height,
        crs=aef_dataset.crs,
        transform=aef_dataset.transform,
        tiled=True,
        blockxsize=OUTPUT_BLOCK_SIZE,
        blockysize=OUTPUT_BLOCK_SIZE,
        compress=OUTPUT_COMPRESSION,
        predictor=OUTPUT_PREDICTOR,
        BIGTIFF="IF_SAFER",
    )
    if OUTPUT_COMPRESSION.lower() == "deflate" and OUTPUT_ZLEVEL is not None:
        profile["zlevel"] = OUTPUT_ZLEVEL
    if OUTPUT_COMPRESSION.lower() == "zstd" and OUTPUT_ZSTD_LEVEL is not None:
        profile["zstd_level"] = OUTPUT_ZSTD_LEVEL
    profile["num_threads"] = _validate_positive_integer(
        gdal_compression_threads,
        "gdal_compression_threads",
    )
    return profile


def set_output_band_descriptions(
    output: rasterio.io.DatasetWriter,
    aef_dataset: rasterio.io.DatasetReader,
) -> None:
    """设置输出前 64 个 AEF 波段名称和第 65 个 LULC 波段名称。"""
    aef_description_tuple = tuple(
        description if description else f"A{band_index:02d}"
        for band_index, description in enumerate(aef_dataset.descriptions[:64])
    )
    output.descriptions = aef_description_tuple + (LULC_BAND_NAME,)


@contextmanager
def open_lulc_vrts(
    lulc_paths: list[Path],
    aef_dataset: rasterio.io.DatasetReader,
) -> Iterator[list[WarpedVRT]]:
    """将 LULC 栅格作为对齐到 AEF 网格的 WarpedVRT 打开。"""
    with ExitStack() as stack:
        vrts = []
        for lulc_path in sorted(lulc_paths):
            source = stack.enter_context(rasterio.open(lulc_path))
            vrt = stack.enter_context(
                WarpedVRT(
                    source,
                    crs=aef_dataset.crs,
                    transform=aef_dataset.transform,
                    width=aef_dataset.width,
                    height=aef_dataset.height,
                    resampling=Resampling.nearest,
                    src_nodata=LULC_SOURCE_NODATA,
                    nodata=OUTPUT_NODATA,
                    dtype="int16",
                )
            )
            vrts.append(vrt)
        yield vrts


def read_lulc_mosaic(
    lulc_vrts: list[WarpedVRT],
    window: rasterio.windows.Window,
) -> np.ndarray:
    """读取一个目标窗口的 LULC mosaic；后者有效像元覆盖前者。"""
    shape = (int(window.height), int(window.width))
    mosaic = np.full(shape, OUTPUT_NODATA, dtype=np.int16)
    for vrt in lulc_vrts:
        # 列表索引保留波段维度，避免 Rasterio 单波段读取在 NumPy 2.5 下修改 ndarray.shape。
        candidate = vrt.read(
            [1],
            window=window,
            out_dtype="int16",
            fill_value=OUTPUT_NODATA,
        )[0]
        valid = candidate != OUTPUT_NODATA
        mosaic = np.where(valid, candidate, mosaic)
    return mosaic


def validate_lulc_class_range(lulc_window: np.ndarray) -> None:
    """检查最终会写出的 LULC 类别值是否位于 int8 有效类别范围。"""
    valid = lulc_window != OUTPUT_NODATA
    invalid_values = valid & ((lulc_window < 1) | (lulc_window > 127))
    if invalid_values.any():
        invalid_unique = sorted(map(int, np.unique(lulc_window[invalid_values])))
        raise ValueError(
            "LULC values outside valid int8 LULC class range [1, 127]: "
            f"{invalid_unique}"
        )


def remove_existing_output(output_path: Path) -> None:
    """删除旧 final 和同目录临时输出，避免重跑残留。"""
    output_path.unlink(missing_ok=True)
    temporary_output_path(output_path).unlink(missing_ok=True)
    output_path.with_suffix(output_path.suffix + ".tmp").unlink(missing_ok=True)


def temporary_output_path(output_path: Path) -> Path:
    """返回与 final 同目录的临时 GeoTIFF 路径。"""
    return output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")


def retained_lulc_mask(lulc_window: np.ndarray) -> np.ndarray:
    """返回 LULC 保留类别对应的布尔掩膜。"""
    retained = np.zeros(lulc_window.shape, dtype=bool)
    for retained_class in LULC_RETAINED_CLASSES:
        retained |= lulc_window == retained_class
    return retained


def final_keep_mask(aef_window: np.ndarray, retained_lulc: np.ndarray) -> np.ndarray:
    """合并 LULC 保留类别掩膜与 AEF 64 波段有效性。"""
    aef_valid = (aef_window != AEF_NODATA).all(axis=0)
    return retained_lulc & aef_valid


def mask_output_window(
    aef_window: np.ndarray,
    lulc_window: np.ndarray,
    keep: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """按最终保留掩膜同步掩膜 AEF 与 LULC 输出窗口。"""
    masked_aef = np.where(keep, aef_window, OUTPUT_NODATA)
    masked_lulc = np.where(keep, lulc_window, OUTPUT_NODATA)
    return masked_aef, masked_lulc


def mask_output_with_retained_lulc_classes(
    aef_window: np.ndarray,
    lulc_window: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """仅保留 LULC 指定类别覆盖的像元，并同步掩膜 AEF 与 LULC。"""
    retained_lulc = retained_lulc_mask(lulc_window)
    keep = final_keep_mask(aef_window, retained_lulc)
    return mask_output_window(aef_window, lulc_window, keep)


def process_output_window(
    aef_dataset: rasterio.io.DatasetReader,
    lulc_vrts: list[WarpedVRT],
    output: rasterio.io.DatasetWriter,
    window: rasterio.windows.Window,
) -> bool:
    """处理单个输出窗口；仅在存在最终保留像元时读取 AEF 并写出。"""
    lulc_window = read_lulc_mosaic(lulc_vrts, window)
    retained_lulc = retained_lulc_mask(lulc_window)
    if not retained_lulc.any():
        return False

    aef_window = aef_dataset.read(window=window)
    keep = final_keep_mask(aef_window, retained_lulc)
    if not keep.any():
        return False

    masked_aef_window, masked_lulc_window = mask_output_window(
        aef_window,
        lulc_window,
        keep,
    )
    validate_lulc_class_range(masked_lulc_window)
    output.write(
        masked_aef_window.astype(OUTPUT_DTYPE, copy=False),
        indexes=list(range(1, 65)),
        window=window,
    )
    output.write(
        masked_lulc_window.astype(OUTPUT_DTYPE, copy=False),
        indexes=65,
        window=window,
    )
    return True


def cleanup_failed_tile_outputs(output_path: Path, tmp_output_path: Path) -> None:
    """尽量清理失败 tile 的 final 和临时输出，不让清理异常中断年度流程。"""
    for path in (tmp_output_path, output_path):
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Could not remove failed tile output %s: %s", path, exc)


def process_aef_tile(
    aef_vrt_path: Path,
    year: int,
    lulc_paths: list[Path],
    tmp_vrt_dir: Path,
    lulc_bounds_index: LulcBoundsIndex | None = None,
    *,
    gdal_compression_threads: int = 1,
) -> TileProcessResult:
    """处理单个 AEF VRT，并在有有效 LULC 时输出 65 波段 GeoTIFF。"""
    output_path = output_path_for_aef_vrt(aef_vrt_path, year)
    tmp_output_path = temporary_output_path(output_path)

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        remove_existing_output(output_path)
        rewritten_vrt_path = write_local_source_vrt(aef_vrt_path, tmp_vrt_dir)
        with rasterio.open(rewritten_vrt_path) as aef_dataset:
            if not checked_aef_dataset(aef_dataset):
                return TileProcessResult(
                    aef_vrt_path, output_path, False, "invalid AEF metadata"
                )

            candidates = find_lulc_candidates(
                aef_dataset, lulc_paths, lulc_bounds_index
            )
            logger.info(
                "LULC candidate count for AEF tile %s: candidate_count=%s",
                aef_vrt_path,
                len(candidates),
            )
            if not candidates:
                logger.warning("No LULC candidates for AEF tile: %s", aef_vrt_path)
                return TileProcessResult(
                    aef_vrt_path, output_path, False, "no LULC candidates"
                )

            profile = build_output_profile(aef_dataset, gdal_compression_threads)
            has_valid_lulc = False
            with (
                open_lulc_vrts(candidates, aef_dataset) as lulc_vrts,
                rasterio.open(tmp_output_path, "w", **profile) as output,
            ):
                set_output_band_descriptions(output, aef_dataset)
                for window in destination_windows(
                    width=aef_dataset.width, height=aef_dataset.height
                ):
                    if process_output_window(aef_dataset, lulc_vrts, output, window):
                        has_valid_lulc = True
            if not has_valid_lulc:
                tmp_output_path.unlink(missing_ok=True)
                logger.warning(
                    "No retained LULC values after alignment for AEF tile: %s",
                    aef_vrt_path,
                )
                return TileProcessResult(
                    aef_vrt_path, output_path, False, "no retained LULC values"
                )

            os.replace(tmp_output_path, output_path)
            logger.info("Wrote Step11 LULC-AEF tile: %s", output_path)
            return TileProcessResult(aef_vrt_path, output_path, True, "written")
    except (RasterioError, ValueError, RuntimeError, OSError) as exc:
        cleanup_failed_tile_outputs(output_path, tmp_output_path)
        logger.warning("Skipping AEF tile %s: %s", aef_vrt_path, exc)
        return TileProcessResult(aef_vrt_path, output_path, False, str(exc))


def validate_global_inputs() -> None:
    """检查全局输入目录是否存在。"""
    if not AEF_DIR.is_dir():
        raise FileNotFoundError(f"AEF_DIR does not exist: {AEF_DIR}")
    if not LULC_DIR.is_dir():
        raise FileNotFoundError(f"LULC_DIR does not exist: {LULC_DIR}")


def process_year(
    year: int,
    concurrency_plan: ConcurrencyPlan | None = None,
) -> dict[str, int]:
    """处理单个年份所有 AEF tile。"""
    plan = (
        concurrency_plan if concurrency_plan is not None else resolve_concurrency_plan()
    )
    paths = year_paths(year)
    tmp_dir = paths["tmp_dir"]
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    paths["tmp_vrt_dir"].mkdir(parents=True, exist_ok=True)

    try:
        aef_vrts = find_year_aef_vrts(year)
        lulc_rasters = find_year_lulc_rasters(year)
        logger.info(
            "Starting Step11 v2 extract year=%s aef_tiles=%s lulc_rasters=%s "
            "requested_cpu_cores=%s available_cpu_cores=%s cpu_budget=%s "
            "tile_workers=%s gdal_compression_threads=%s",
            year,
            len(aef_vrts),
            len(lulc_rasters),
            plan.requested_cpu_cores,
            plan.available_cpu_cores,
            plan.cpu_budget,
            plan.tile_workers,
            plan.gdal_compression_threads,
        )

        if not aef_vrts:
            logger.warning(
                "No AEF VRT files found for year=%s in %s", year, AEF_DIR / str(year)
            )
        if not lulc_rasters:
            logger.warning(
                "No LULC raster files found for year=%s in %s", year, LULC_DIR
            )
        lulc_bounds_index = build_lulc_bounds_index(lulc_rasters)

        process_tile = partial(
            process_aef_tile,
            year=year,
            lulc_paths=lulc_rasters,
            tmp_vrt_dir=paths["tmp_vrt_dir"],
            lulc_bounds_index=lulc_bounds_index,
            gdal_compression_threads=plan.gdal_compression_threads,
        )
        with ThreadPoolExecutor(max_workers=plan.tile_workers) as executor:
            results = list(executor.map(process_tile, aef_vrts))
        written = sum(result.written for result in results)
        skipped = len(results) - written
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    logger.info(
        "Finished Step11 v2 extract year=%s aef_tiles=%s written=%s skipped=%s",
        year,
        len(aef_vrts),
        written,
        skipped,
    )
    return {
        "aef_tiles": len(aef_vrts),
        "lulc_rasters": len(lulc_rasters),
        "written": written,
        "skipped": skipped,
    }


def main() -> None:
    """运行 Step11 LULC-AEF 影像对齐入口。"""
    configure_file_logging(LOG_FILE)
    validate_global_inputs()
    concurrency_plan = resolve_concurrency_plan()
    logger.info("Starting Step11 LULC-AEF extraction for years=%s", YEARS)
    for year in YEARS:
        process_year(year, concurrency_plan)


if __name__ == "__main__":
    main()
