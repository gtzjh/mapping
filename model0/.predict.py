"""
- 用已训练的二分类模型，对配置年份和分区的影像进行分块预测。
- 输入为 INPUT_ROOT 下按年份和分区存放的 65 波段 GeoTIFF。
- 校验模型后并行处理影像，筛选目标类别像元、归一化特征并预测。
- 输出至 OUTPUT_ROOT 下的模型对应目录，为含二值结果和正类概率的双波段 GeoTIFF。
- 预测成功或发生普通异常后，从项目根目录运行 keepcpualive.sh 80 持续占用 CPU；启动前清理继承的线程限制。
- MODEL_GROUP 决定目标 LULC 类别；使用前须确认模型训练域与之匹配。
- 不同输入年份的相同后续路径会映射到同一输出文件，须核对 YEARS 和覆盖设置。
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from numbers import Real
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import pandas as pd
import rasterio
from autogluon.tabular import TabularPredictor
from rasterio.windows import Window

# ---------------------------------------------------------------------------
# 用户可调配置；集中在此处，实现时不得散落到函数内部。
# ---------------------------------------------------------------------------
MODE: Literal["cpu", "gpu"] = (
    "cpu"  # 目标模型训练时使用的资源模式，仅用于定位模型目录。
)
TARGET_LEVEL: Literal["species", "genus"] = "genus"  # 目标分类层级，用于数据集 tags。
MODEL_GROUP: Literal["tree", "shrub_herb"] = (
    "tree"  # 模型组，决定目标 LULC 类别 2 或 11。
)
TARGET_TAXON = "Fagus"  # 目标分类群名称，必须与模型的 positive_class 一致。
SEED = 42  # 训练时使用的随机种子，用于定位模型目录。
MODEL_YEARS: tuple[int, ...] = (2024,)  # 训练模型使用的单年或连续年份范围。
YEARS: tuple[int, ...] = (2024,)  # 待处理影像年份，对应 LargeImages/masked/<year>/。
UTM_ZONES: tuple[str, ...] | None = (
    "29N",
    "30N",
    "31N",
    "32N",
    "34N",
    "35N",
    "36N",
    "37N",
    # "33N",
)  # 输入UTM区；None处理全部分区，可选多个区。
INPUT_ROOT = Path("LargeImages/masked")  # masked 65 波段 TIFF 根目录。
READ_WINDOW_SIZE = (
    1024  # 读取 Window 边长（像元）；1024 为原生 block，8192 为整张 tile。
)
PREDICTION_BATCH_SIZE = (
    1_048_576  # 每批送入模型的最大候选像元行数；1024x1024 即每个 Window 一批。
)
TILE_WORKERS = 20  # 并行处理 tile 的 spawn 进程数；为 1 时也使用单个 spawn worker。
THREADS_PER_WORKER = 5  # 每个 worker 的推理线程数；
GDAL_CACHEMAX_MB = (
    1024  # 每个进程的 GDAL 块缓存上限（MB），默认 10240；内存不足时调小。
)
PERSIST_MAX_MEMORY = 0.4  # AutoGluon 驻留模型估算内存占可用内存的比例阈值。
OVERWRITE_EXISTING = False  # True 时无条件重新生成并原子替换已有输出。
OUTPUT_ROOT = Path("LargeImages/predictions")  # 预测输出根目录。
MODEL_ROOT = Path("sync/predictors")  # 已训练二分类模型根目录。
LOG_LEVEL = logging.INFO  # 日志级别；默认 INFO。
KEEPALIVE_CORES = 80  # 预测结束后 keepcpualive.sh 持续占用的 CPU 核数，默认 80。

# ---------------------------------------------------------------------------
# 固定契约常量；需与训练侧（Step12、main_binary.py）保持一致，不随意修改。
# ---------------------------------------------------------------------------
AEF_BAND_COUNT = 64  # AEF 特征波段数量。
AEF_BAND_NAMES: tuple[str, ...] = tuple(
    f"A{i:02d}" for i in range(AEF_BAND_COUNT)
)  # A00-A63。
LULC_BAND_NAME = "LULC"  # 第 65 波段名称。
SOURCE_NODATA = -128  # 输入 TIFF 的 AEF/LULC 波段统一 nodata。
OUTPUT_DTYPE = "int16"  # 输出双波段 GeoTIFF 的存储类型。
OUTPUT_NODATA = -32768  # 输出双波段 GeoTIFF 统一 nodata。
PROBABILITY_SCALE_FACTOR = 10000  # 概率编码倍率，编码整数除以此值还原概率。
AEF_DEQUANTIZATION_SCALE = 127.5  # Step12 反量化缩放常数。
MODEL_GROUP_TARGET_LULC = {
    "tree": 2,
    "shrub_herb": 11,
}  # 模型组到目标 LULC 类别的映射。
OUTPUT_BLOCK_SIZE = 1024  # 输出 GeoTIFF 的 tile block 大小。
THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
)  # 由父进程设置、spawn worker 继承的线程数环境变量。

logger = logging.getLogger(__name__)  # configure_logging() 负责挂载 handler。


# ---------------------------------------------------------------------------
# 配置解析与日志
# ---------------------------------------------------------------------------
def format_year_range(years: object) -> str:
    """校验模型年份，并生成单年或连续年份范围名称。"""

    if (
        not isinstance(years, tuple)
        or not years
        or any(type(year) is not int or year <= 0 for year in years)
    ):
        raise ValueError(
            "Invalid MODEL_YEARS: expected a non-empty tuple of positive integers."
        )

    unique_years = sorted(set(years))
    if any(
        current != previous + 1
        for previous, current in zip(unique_years, unique_years[1:])
    ):
        raise ValueError("Invalid MODEL_YEARS: years must form a continuous range.")

    first_year, last_year = unique_years[0], unique_years[-1]
    if first_year == last_year:
        return f"{first_year:04d}"
    return f"{first_year:04d}-{last_year:04d}"


# ---------------------------------------------------------------------------
# 异常与结果类型：全局失败使用内置异常立即停止；单 tile 失败用 TileFailure 记录后继续。
# ---------------------------------------------------------------------------
class TileFailure(RuntimeError):
    """单个 tile 处理失败；携带路径和原因，由 pipeline 循环捕获、记录后继续下一个 tile。"""

    def __init__(self, tile_path: Path, message: str) -> None:
        self.tile_path = Path(tile_path)
        self._message = message
        super().__init__(f"{self.tile_path}: {message}")

    def __reduce__(self):
        """- 使单幅影像异常可以在多进程间序列化传递。"""
        return (TileFailure, (self.tile_path, self._message))


@dataclass(frozen=True)
class TileOutcome:
    """单个 tile 的处理结果，用于日志汇总；不携带像素数据。"""

    tile_path: Path
    skip_reason: str | None  # 为 None 表示已发布正式输出；否则记录跳过原因。
    elapsed: float = 0.0  # tile 处理耗时（秒），由 process_tile_in_worker 填写。

    @property
    def written(self) -> bool:
        return self.skip_reason is None


def validate_config() -> None:
    """校验模块配置；配置无效时抛出 ValueError。"""
    format_year_range(MODEL_YEARS)
    checks = (
        (MODE in ("cpu", "gpu"), "MODE"),
        (TARGET_LEVEL in ("species", "genus"), "TARGET_LEVEL"),
        (MODEL_GROUP in tuple(MODEL_GROUP_TARGET_LULC), "MODEL_GROUP"),
        (
            isinstance(TARGET_TAXON, str)
            and bool(TARGET_TAXON.strip())
            and TARGET_TAXON not in (".", "..")
            and "/" not in TARGET_TAXON
            and "\\" not in TARGET_TAXON,
            "TARGET_TAXON",
        ),
        (
            isinstance(YEARS, tuple)
            and bool(YEARS)
            and all(type(year) is int and year > 0 for year in YEARS),
            "YEARS",
        ),
        (
            type(READ_WINDOW_SIZE) is int and READ_WINDOW_SIZE > 0,
            "READ_WINDOW_SIZE",
        ),
        (
            type(PREDICTION_BATCH_SIZE) is int and PREDICTION_BATCH_SIZE > 0,
            "PREDICTION_BATCH_SIZE",
        ),
        (
            type(TILE_WORKERS) is int and TILE_WORKERS > 0,
            "TILE_WORKERS",
        ),
        (
            type(THREADS_PER_WORKER) is int and THREADS_PER_WORKER > 0,
            "THREADS_PER_WORKER",
        ),
        (type(GDAL_CACHEMAX_MB) is int and GDAL_CACHEMAX_MB > 0, "GDAL_CACHEMAX_MB"),
        (
            isinstance(PERSIST_MAX_MEMORY, Real)
            and not isinstance(PERSIST_MAX_MEMORY, bool)
            and np.isfinite(PERSIST_MAX_MEMORY)
            and 0 < PERSIST_MAX_MEMORY <= 1,
            "PERSIST_MAX_MEMORY",
        ),
    )
    for valid, name in checks:
        if not valid:
            raise ValueError(f"Invalid {name}")


def configure_logging(log_path: Path) -> None:
    """将日志同时写入终端和指定文件，并向文件追加内容。"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter("%(asctime)s %(process)d %(levelname)s %(message)s")
    for handler in (
        logging.FileHandler(log_path, mode="a", encoding="utf-8"),
        logging.StreamHandler(),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(LOG_LEVEL)
    logger.propagate = False


# ---------------------------------------------------------------------------
# 模型与输出路径解析
# ---------------------------------------------------------------------------
def output_group_dir_name(
    mode: str, taxon: str, seed: int, model_years: tuple[int, ...]
) -> str:
    """按模型身份生成与训练端一致的目录名称。"""

    year_prefix = format_year_range(model_years)
    return f"{year_prefix}-{taxon.replace(' ', '_')}-{mode}-seed_{seed}"


def relative_output_path(
    tile_path: Path, input_root: Path, output_root: Path, group_dir_name: str
) -> Path:
    """移除输入路径的首层年份，将剩余目录层级接到模型输出目录下。"""
    relative_parts = tile_path.relative_to(input_root).parts
    return output_root / group_dir_name / Path(*relative_parts[1:])


# ---------------------------------------------------------------------------
# 模型加载与契约校验
# ---------------------------------------------------------------------------
def load_predictor(model_dir: Path) -> TabularPredictor:
    """从指定目录加载已训练的预测模型。"""
    return TabularPredictor.load(str(model_dir))


def validate_model_contract(predictor: TabularPredictor, target_taxon: str) -> float:
    """校验二分类模型的特征、类别和阈值是否符合推理要求。"""
    if predictor.problem_type != "binary":
        raise ValueError("problem_type must be binary")
    if tuple(predictor.features()) != AEF_BAND_NAMES:
        raise ValueError("features must be ordered A00 through A63")
    labels = list(predictor.class_labels)
    if len(labels) != 2 or set(labels) != {"background", target_taxon}:
        raise ValueError("class_labels must contain background and target taxon")
    if predictor.positive_class != target_taxon:
        raise ValueError("positive_class differs from target taxon")
    threshold = getattr(predictor, "_decision_threshold", None)
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, Real)
        or not np.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError(
            "explicit saved _decision_threshold must be finite and in [0, 1]"
        )
    return float(threshold)


# ---------------------------------------------------------------------------
# 输入发现
# ---------------------------------------------------------------------------
def discover_input_tiles(
    input_root: Path,
    years: Sequence[int],
    utm_zones: tuple[str, ...] | None = None,
) -> list[Path]:
    """按年份查找影像，可按分区筛选，并忽略临时文件。"""
    selected_zones = set(utm_zones) if utm_zones is not None else None
    tiles = []
    for year in sorted(set(years)):
        year_root = input_root / str(year)
        for path in sorted(year_root.rglob("*.tif")):
            if path.name.endswith(".tmp.tif"):
                continue
            relative_parts = path.relative_to(year_root).parts
            if selected_zones is not None and (
                not relative_parts or relative_parts[0] not in selected_zones
            ):
                continue
            tiles.append(path)
    return tiles


# ---------------------------------------------------------------------------
# Worker 进程管理
# ---------------------------------------------------------------------------
_WORKER_PREDICTOR: TabularPredictor | None = None


def init_worker(model_dir: Path, log_path: Path) -> None:
    """初始化子进程的线程、日志和预测模型，并尝试驻留模型。"""
    global _WORKER_PREDICTOR

    import torch

    torch.set_num_threads(THREADS_PER_WORKER)
    configure_logging(log_path)
    _WORKER_PREDICTOR = load_predictor(model_dir)
    _WORKER_PREDICTOR.persist(
        models="best",
        with_ancestors=True,
        max_memory=PERSIST_MAX_MEMORY,
    )
    resident_models = _WORKER_PREDICTOR.model_names(persisted=True)
    if not resident_models:
        logger.warning(
            "No models are resident in memory after persist(); continuing with disk loading."
        )


def process_tile_in_worker(
    tile_path: Path,
    target_lulc: int,
    decision_threshold: float,
    output_path: Path,
    dataset_tags: dict[str, str],
    overwrite_existing: bool,
) -> TileOutcome:
    """在子进程中处理一幅影像，并记录处理耗时。"""
    if _WORKER_PREDICTOR is None:
        raise RuntimeError("Worker not initialized: _WORKER_PREDICTOR is None")
    started = time.perf_counter()
    outcome = process_tile(
        tile_path,
        _WORKER_PREDICTOR,
        target_lulc,
        decision_threshold,
        output_path,
        dataset_tags,
        overwrite_existing,
    )
    return replace(outcome, elapsed=time.perf_counter() - started)


# ---------------------------------------------------------------------------
# 源栅格结构校验（tile 级，失败仅影响当前 tile）
# ---------------------------------------------------------------------------
def validate_source_metadata(dataset: rasterio.io.DatasetReader) -> None:
    """校验输入影像的波段结构、缺失值和空间元数据。"""
    if dataset.count != AEF_BAND_COUNT + 1 or any(
        dtype != "int8" for dtype in dataset.dtypes
    ):
        raise ValueError("source metadata: source must contain 65 int8 bands")
    if any(value != SOURCE_NODATA for value in dataset.nodatavals):
        raise ValueError("source metadata: source nodata must be -128 for every band")
    if dataset.descriptions != (*AEF_BAND_NAMES, LULC_BAND_NAME):
        raise ValueError(
            "source metadata: source band descriptions do not match A00-A63/LULC"
        )
    transform = dataset.transform
    bounds = dataset.bounds
    determinant = transform.a * transform.e - transform.b * transform.d
    if (
        dataset.crs is None
        or dataset.width <= 0
        or dataset.height <= 0
        or not np.isfinite(tuple(transform)).all()
        or determinant == 0
        or bounds.left >= bounds.right
        or bounds.bottom >= bounds.top
    ):
        raise ValueError(
            "source metadata: invalid CRS, dimensions, transform or bounds"
        )
    if len(set(dataset.block_shapes)) != 1:
        raise ValueError("source metadata: source bands must share block layout")


def validate_lulc_window_values(lulc_window: np.ndarray) -> None:
    """校验窗口中的 LULC 值是否只含允许的类别和缺失值。"""
    allowed = (SOURCE_NODATA, *MODEL_GROUP_TARGET_LULC.values())
    invalid = np.unique(lulc_window[~np.isin(lulc_window, allowed)])
    if invalid.size:
        raise ValueError(f"invalid LULC values: {invalid.tolist()}")


# ---------------------------------------------------------------------------
# 像元级纯函数：反量化、归一化、掩膜、预测
# 这些函数不访问文件或全局状态，便于单独编写数值测试。
# ---------------------------------------------------------------------------
def dequantize_aef(raw_rows: np.ndarray) -> np.ndarray:
    """按训练阶段的规则对 AEF 特征反量化。"""
    raw = np.asarray(raw_rows, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        return np.sign(raw) * (raw / AEF_DEQUANTIZATION_SCALE) ** 2


def l2_normalize_rows(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """对范数有限且非零的行原地进行 L2 归一化，并标记有效行。"""
    with np.errstate(over="ignore", invalid="ignore"):
        norms = np.linalg.norm(values, axis=1)
    valid = np.isfinite(norms) & (norms > 0)
    values[valid] /= norms[valid, None]
    return values, valid


def candidate_pixel_mask(
    aef_window: np.ndarray, lulc_window: np.ndarray, target_lulc: int
) -> np.ndarray:
    """筛选目标 LULC 类别且所有 AEF 特征均非缺失的像元。"""
    return np.all(aef_window != SOURCE_NODATA, axis=0) & (lulc_window == target_lulc)


def predict_positive_probability(
    predictor: TabularPredictor, features: np.ndarray
) -> np.ndarray:
    """调用模型预测正类概率，并校验概率范围。"""
    data = pd.DataFrame(features, columns=AEF_BAND_NAMES)
    result = predictor.predict_proba(data, as_multiclass=True)
    probabilities = result[predictor.positive_class].to_numpy(dtype=np.float64)
    if (
        not np.isfinite(probabilities).all()
        or ((probabilities < 0) | (probabilities > 1)).any()
    ):
        raise ValueError(
            "prediction: positive probabilities must be finite and in [0, 1]"
        )
    return probabilities


# ---------------------------------------------------------------------------
# Window 级编排：把上面的纯函数组合起来处理一个 Window
# ---------------------------------------------------------------------------
def process_window(
    predictor: TabularPredictor,
    aef_window: np.ndarray,
    lulc_window: np.ndarray,
    target_lulc: int,
    decision_threshold: float,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """对窗口内的目标像元分批预测，生成二值结果和概率图。"""
    validate_lulc_window_values(lulc_window)
    binary = np.full(lulc_window.shape, OUTPUT_NODATA, dtype=np.int16)
    probability = np.full(lulc_window.shape, OUTPUT_NODATA, dtype=np.int16)
    indices = np.flatnonzero(candidate_pixel_mask(aef_window, lulc_window, target_lulc))
    raw = aef_window.reshape(AEF_BAND_COUNT, -1)
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        features, valid = l2_normalize_rows(dequantize_aef(raw[:, batch_indices].T))
        if not valid.any():
            continue
        scores = predict_positive_probability(predictor, features[valid])
        positions = batch_indices[valid]
        # - 仅当概率严格高于阈值时判为正类。
        binary.ravel()[positions] = (scores > decision_threshold).astype(np.int16)
        probability.ravel()[positions] = np.rint(
            scores * PROBABILITY_SCALE_FACTOR
        ).astype(np.int16)
    return binary, probability


# ---------------------------------------------------------------------------
# 输出 profile 与 tags
# ---------------------------------------------------------------------------
def build_output_profile(source_profile: dict) -> dict:
    """根据输入影像的空间信息构造双波段输出配置。"""
    return {
        "driver": "GTiff",
        "crs": source_profile["crs"],
        "transform": source_profile["transform"],
        "width": source_profile["width"],
        "height": source_profile["height"],
        "count": 2,
        "dtype": OUTPUT_DTYPE,
        "nodata": OUTPUT_NODATA,
        "tiled": True,
        "blockxsize": OUTPUT_BLOCK_SIZE,
        "blockysize": OUTPUT_BLOCK_SIZE,
        "compress": "zstd",
        "predictor": 2,
        "BIGTIFF": "IF_SAFER",
    }


def build_dataset_tags(
    *,
    target_taxon: str,
    target_level: str,
    model_group: str,
    seed: int,
    positive_class: str,
    decision_threshold: float,
    model_dir: Path,
) -> dict[str, str]:
    """生成记录模型和预测目标的影像标签。"""
    return {
        "target_taxon": target_taxon,
        "target_level": target_level,
        "model_group": model_group,
        "seed": str(seed),
        "positive_class": positive_class,
        "decision_threshold": str(decision_threshold),
        "model_dir": Path(os.path.relpath(model_dir)).as_posix(),
    }


# ---------------------------------------------------------------------------
# 单 tile 编排：串联结构校验、逐 Window 处理、原子发布
# ---------------------------------------------------------------------------
def read_windows(width: int, height: int) -> list[Window]:
    """按行优先顺序切分读取窗口，并截断边缘窗口。"""
    return [
        Window(
            col_off,
            row_off,
            min(READ_WINDOW_SIZE, width - col_off),
            min(READ_WINDOW_SIZE, height - row_off),
        )
        for row_off in range(0, height, READ_WINDOW_SIZE)
        for col_off in range(0, width, READ_WINDOW_SIZE)
    ]


def process_tile(
    tile_path: Path,
    predictor: TabularPredictor,
    target_lulc: int,
    decision_threshold: float,
    output_path: Path,
    dataset_tags: dict[str, str],
    overwrite_existing: bool,
) -> TileOutcome:
    """校验并逐窗口处理单幅影像；未启用覆盖时跳过已有输出。
    - 使用同目录临时文件原子发布结果；覆盖模式下，无有效预测像元时删除旧输出。
    - 将处理错误包装为含影像路径的 TileFailure。
    """
    if not overwrite_existing and output_path.exists():
        return TileOutcome(tile_path, "output already exists")

    tmp_path = output_path.with_name(f"{output_path.stem}.tmp.tif")
    try:
        with rasterio.open(tile_path) as source:
            validate_source_metadata(source)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            has_predictions = False
            with rasterio.open(
                tmp_path, "w", **build_output_profile(source.profile)
            ) as output:
                output.descriptions = ("binary_prediction", "positive_probability")
                output.scales = (1, 1 / PROBABILITY_SCALE_FACTOR)
                output.offsets = (0, 0)
                output.update_tags(
                    **dataset_tags,
                    source_tile_path=tile_path.relative_to(INPUT_ROOT).as_posix(),
                    probability_scale_factor=str(PROBABILITY_SCALE_FACTOR),
                    probability_valid_range=f"0 {PROBABILITY_SCALE_FACTOR}",
                )
                for window in read_windows(source.width, source.height):
                    values = source.read(window=window)
                    binary, probability = process_window(
                        predictor,
                        values[:AEF_BAND_COUNT],
                        values[AEF_BAND_COUNT],
                        target_lulc,
                        decision_threshold,
                        PREDICTION_BATCH_SIZE,
                    )
                    has_predictions |= bool((probability != OUTPUT_NODATA).any())
                    del values  # - 释放源数据后再写出，以降低内存峰值。
                    output.write(binary, 1, window=window)
                    output.write(probability, 2, window=window)
        if not has_predictions:
            if overwrite_existing:
                output_path.unlink(missing_ok=True)
            return TileOutcome(tile_path, "no valid target pixels")
        os.replace(tmp_path, output_path)
        return TileOutcome(tile_path, None)
    except Exception as exc:
        raise TileFailure(tile_path, str(exc)) from exc
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                logger.exception(f"Could not remove temporary tile {tmp_path}")


# ---------------------------------------------------------------------------
# 顶层流程与入口
# ---------------------------------------------------------------------------
def pipeline() -> None:
    """校验配置和模型，发现输入影像，并行预测并汇总处理结果。"""
    validate_config()
    group = output_group_dir_name(MODE, TARGET_TAXON, SEED, MODEL_YEARS)
    log_path = OUTPUT_ROOT / f"{group}.log"
    configure_logging(log_path)
    model_dir = MODEL_ROOT / group
    predictor = load_predictor(model_dir)
    threshold = validate_model_contract(predictor, TARGET_TAXON)
    positive_class = predictor.positive_class
    del predictor  # - 主进程仅校验模型，不驻留模型。

    target_lulc = MODEL_GROUP_TARGET_LULC[MODEL_GROUP]
    dataset_tags = build_dataset_tags(
        target_taxon=TARGET_TAXON,
        target_level=TARGET_LEVEL,
        model_group=MODEL_GROUP,
        seed=SEED,
        positive_class=positive_class,
        decision_threshold=threshold,
        model_dir=model_dir,
    )
    tiles = discover_input_tiles(INPUT_ROOT, YEARS, UTM_ZONES)

    for name in THREAD_ENV_VARS:
        os.environ[name] = str(THREADS_PER_WORKER)
    os.environ["GDAL_CACHEMAX"] = str(GDAL_CACHEMAX_MB)

    failures = []
    written = skipped = 0
    with ProcessPoolExecutor(
        max_workers=TILE_WORKERS,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=init_worker,
        initargs=(model_dir, log_path),
    ) as executor:
        future_to_tile = {
            executor.submit(
                process_tile_in_worker,
                tile,
                target_lulc,
                threshold,
                relative_output_path(tile, INPUT_ROOT, OUTPUT_ROOT, group),
                dataset_tags,
                OVERWRITE_EXISTING,
            ): tile
            for tile in tiles
        }

        for future in as_completed(future_to_tile):
            tile = future_to_tile[future]
            try:
                outcome = future.result()
                written += int(outcome.written)
                skipped += int(not outcome.written)
                logger.info(
                    f"{tile.resolve()}: "
                    f"{'written' if outcome.written else outcome.skip_reason} "
                    f"({outcome.elapsed:.1f}s)"
                )
            except TileFailure as exc:
                failures.append(exc)
                logger.exception(f"Tile failed {tile.resolve()}: {exc}")
            # - 进程池故障直接作为全局错误抛出。

    logger.info(
        f"Prediction summary: written={written} skipped={skipped} "
        f"failed={len(failures)}"
    )
    if failures:
        failure_details = "\n".join(map(str, failures))
        raise RuntimeError(f"{len(failures)} tile(s) failed:\n{failure_details}")


def main() -> None:
    """记录预测结果；成功或普通异常后，以独立环境启动保活脚本。"""
    try:
        pipeline()
    except Exception:
        logger.exception("Prediction failed")
    else:
        logger.info("Prediction completed successfully")

    run_env = os.environ.copy()
    for name in (*THREAD_ENV_VARS, "OMP_THREAD_LIMIT"):
        run_env.pop(name, None)

    repo_root = Path(__file__).resolve().parent.parent
    subprocess.run(
        ["bash", "./keepcpualive.sh", str(KEEPALIVE_CORES)],
        check=True,
        cwd=repo_root,
        env=run_env,
    )


if __name__ == "__main__":
    main()
