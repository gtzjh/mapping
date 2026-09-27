"""使用已训练的 AutoGluon 二分类模型对大幅 GeoTIFF 进行分块推理。

用途
----
每次运行使用由 MODEL_YEARS、TARGET_TAXON、MODE、SEED 定位的一个二分类模型，处理配置年份下的
全部输入 tile；不支持多分类、模型自动发现、多个 taxon 合并、seed 集成或命令行参数。
tree 模型只预测 ``LULC=2`` 的像元；shrub/herb 共用 ``shrub_herb`` 模型组，只预测
``LULC=11`` 的像元。MODEL_GROUP 仅决定目标 LULC 并写入 tags，不参与模型路径定位；
代码不校验模型训练域，需由使用者确保模型与目标域匹配。

核心流程
--------
1. 主进程：校验配置 -> 解析输出目录身份并配置同名日志 -> 加载模型并校验模型契约（problem_type、特征顺序、类别、
   positive_class、decision_threshold）后释放模型 -> 发现输入 tile。主进程不驻留模型。
2. 按年份和 UTM_ZONES 筛选输入 tile，分配到 TILE_WORKERS 个 spawn 进程（为 1 时也使用
   单个 spawn worker）；每个 worker 在 init_worker 中设置线程数、配置日志、加载并驻留模型。
   每个 tile：打开并校验源栅格结构，按边长 ``READ_WINDOW_SIZE`` 的 Window
   按行优先顺序读取（当前边长 1024，边缘自动截断，不按源栅格原生 block 划分）。
   候选像元须满足目标 LULC 且 64 个 AEF 波段均非 nodata；复刻 Step12 的反量化
   与 L2 归一化，仅对范数有限且大于零的像元预测；
   分批调用 ``predict_proba``，每批最多处理 ``PREDICTION_BATCH_SIZE`` 个候选像元，
   写回二值结果与概率到同目录临时文件。
3. tile 内无有效预测像元则跳过、不发布输出；覆盖模式下同时删除已有正式输出。
   否则原子发布。
4. 正常走完 tile 循环后汇总 written/skipped/failed 计数，若有 tile 失败则抛出异常；
   模型初始化或进程池等全局异常直接向上抛出，不保证输出最终汇总。

输入
----
``INPUT_ROOT/<year>/<zone>/**/*.tif``：65 波段 ``int8`` GeoTIFF；zone 由 UTM_ZONES
筛选，前 64 个波段为 ``A00``-``A63`` AEF 特征，第 65 波段为 ``LULC``，
波段描述须与这些名称一致，统一 nodata=-128。

输出
----
``OUTPUT_ROOT/<model_years>-<taxon>-<mode>-seed_<seed>/<zone>/<原有子目录>/<stem>.tif``：
移除输入路径中的年份层，保留其后全部目录层级；不同输入年份若具有相同的后续相对路径，
会映射到同一个输出文件。双波段 ``int16`` GeoTIFF，Band 1 为二值预测：正类概率严格大于模型保存的
decision_threshold 时为 1，等于或小于阈值时为 0；Band 2 为正类概率编码
``np.rint(p * 10000)``。读取方须先按 ``nodata=-32768`` 排除无效像元，再用
``p = raw / 10000`` 还原概率；输出附带精简 dataset tags。

注意事项
--------
1. 内存受模型、窗口大小、预测批量、进程数和 GDAL 块缓存共同影响，各 worker 独立加载模型。
   内存不足可减小 READ_WINDOW_SIZE、PREDICTION_BATCH_SIZE、TILE_WORKERS 或 GDAL_CACHEMAX_MB；
   具体峰值需在目标环境实测。
2. 不同模型组不得跨训练域预测：tree 只认 ``LULC=2``，shrub_herb 只认 ``LULC=11``。
3. 第 65 波段只允许 -128（nodata）、2、11；仅当前模型组对应类别参与预测，
   另一类别跳过，出现其他值则当前 tile 失败。
4. 输出仅先写入同目录临时文件，关闭后才用 ``os.replace`` 原子发布；发布前
   处理失败会尝试清理临时文件并保留旧正式输出；覆盖模式下无有效预测像元时，
   则主动删除旧正式输出。
5. ``OVERWRITE_EXISTING=False`` 时只检查输出是否已存在，不比对空间元数据或模型
   身份；配置、模型加载或模型契约错误属于全局失败，单个 tile 失败仅记录后继续。
6. ``LOG_LEVEL`` 默认为 ``logging.INFO``；pipeline、模型加载与契约校验、输入发现的
   START/END 以 INFO 级别记录，END 仅表示函数退出，不代表成功。每个 tile 另记一条结果
   （written 或跳过原因）及耗时。日志默认同时写入终端和
   ``OUTPUT_ROOT/<model_years>-<taxon>-<mode>-seed_<seed>.log``，位于同名结果目录旁，
   主进程与 worker 共用并追加写入；日志行含进程 PID，可能交错输出。
7. ``PERSIST_MAX_MEMORY`` 是 AutoGluon 判断模型能否驻留时使用的可用内存比例估算阈值，
   默认 0.4；persist 在每个 worker 进程内执行，之后查询实际驻留模型并记录名称，
   无模型驻留时记录警告并继续从磁盘加载；persist 调用异常会导致进程池失败，
   作为全局错误向上抛出。
8. 线程与缓存配置：THREAD_ENV_VARS 与 GDAL_CACHEMAX 环境变量由主进程设置，spawn worker
   继承；worker 内显式调用 torch.set_num_threads。当前 TILE_WORKERS=32、
   THREADS_PER_WORKER=6、GDAL_CACHEMAX_MB=10240，以云服务器实测为准。
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from functools import wraps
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
   "29N", "30N", "31N", "32N", "34N", "35N", "36N", "37N",
   # "33N",
)  # 输入UTM区；None处理全部分区，可选多个区。
INPUT_ROOT = Path("LargeImages/masked")  # masked 65 波段 TIFF 根目录。
READ_WINDOW_SIZE = (
    1024  # 读取 Window 边长（像元）；1024 为原生 block，8192 为整张 tile。
)
PREDICTION_BATCH_SIZE = (
    1_048_576  # 每批送入模型的最大候选像元行数；1024x1024 即每个 Window 一批。
)
TILE_WORKERS = 32  # 并行处理 tile 的 spawn 进程数；为 1 时也使用单个 spawn worker。
THREADS_PER_WORKER = 6  # 每个 worker 的推理线程数；
GDAL_CACHEMAX_MB = 10240  # 每个进程的 GDAL 块缓存上限（MB），默认 10240；内存不足时调小。
PERSIST_MAX_MEMORY = 0.4  # AutoGluon 驻留模型估算内存占可用内存的比例阈值。
OVERWRITE_EXISTING = False  # True 时无条件重新生成并原子替换已有输出。
OUTPUT_ROOT = Path("LargeImages/predictions")  # 预测输出根目录。
MODEL_ROOT = Path("sync/predictors")  # 已训练二分类模型根目录。
LOG_LEVEL = logging.INFO  # 日志级别；默认记录函数起止。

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


def log_function(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        logger.info("START %s", func.__name__)
        try:
            return func(*args, **kwargs)
        finally:
            logger.info("END %s", func.__name__)

    return wrapper


# ---------------------------------------------------------------------------
# 配置解析与日志
# ---------------------------------------------------------------------------
def format_year_range(years: object) -> str:
    """校验 MODEL_YEARS 并返回单年或连续年份范围名称。"""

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
        """支持 pickle 序列化，用于多进程传递异常。"""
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
    """校验本模块配置项的取值范围，非法时抛出 ValueError。

    需要校验：MODE 属于 {"cpu","gpu"}；TARGET_LEVEL 属于 {"species","genus"}；
    MODEL_GROUP 属于 MODEL_GROUP_TARGET_LULC 的键；TARGET_TAXON 为非空且可安全作为
    目录名的字符串；YEARS 为非空的正整数元组；READ_WINDOW_SIZE、PREDICTION_BATCH_SIZE、
    TILE_WORKERS、THREADS_PER_WORKER、GDAL_CACHEMAX_MB 均为正整数；
    PERSIST_MAX_MEMORY 为 (0, 1] 内的数值；MODEL_YEARS 经 format_year_range 校验为
    非空、连续的正整数元组。
    """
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
    """配置追加式文件日志（写入 log_path）并同时输出到终端。

    需在 validate_config() 成功之后、加载模型之前调用；log_path 所在目录须已存在
    或由本函数负责创建。
    """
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
    """构造预测影像目录名，与二分类训练端的模型目录名（MODEL_ROOT 下）相同。"""

    year_prefix = format_year_range(model_years)
    return f"{year_prefix}-{taxon.replace(' ', '_')}-{mode}-seed_{seed}"


def relative_output_path(
    tile_path: Path, input_root: Path, output_root: Path, group_dir_name: str
) -> Path:
    """由源 tile 相对 input_root 的路径（<year>/<zone>/<stem>.tif）计算输出路径。

    模型年份即待预测年份，移除源路径首层年份，保留其余目录层级。
    返回 ``output_root/group_dir_name/<zone>/<stem>.tif``；不创建目录、
    不检查是否已存在。
    """
    relative_parts = tile_path.relative_to(input_root).parts
    return output_root / group_dir_name / Path(*relative_parts[1:])


# ---------------------------------------------------------------------------
# 模型加载与契约校验
# ---------------------------------------------------------------------------
@log_function
def load_predictor(model_dir: Path) -> TabularPredictor:
    """调用 TabularPredictor.load 加载模型；不做设备检测或 GPU 专属配置。

    仅信任本项目训练产出的模型目录；不捕获 AutoGluon 版本不匹配等异常，
    直接向上抛出以构成全局失败。
    """
    return TabularPredictor.load(str(model_dir))


@log_function
def validate_model_contract(predictor: TabularPredictor, target_taxon: str) -> float:
    """校验已加载模型是否满足推理前置契约，返回训练时保存的 decision_threshold。

    需要校验：problem_type == "binary"；原始特征严格按顺序等于 AEF_BAND_NAMES；
    类别严格由 {"background", target_taxon} 组成；positive_class == target_taxon；
    模型内部存在显式保存的 _decision_threshold，且为 [0, 1] 内的有限数值。
    任一不满足抛出 ValueError，属于全局失败，在创建任何输出前抛出。
    """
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
@log_function
def discover_input_tiles(
    input_root: Path,
    years: Sequence[int],
    utm_zones: tuple[str, ...] | None = None,
) -> list[Path]:
    """按年份递归查找 TIFF，可选按年份目录下的首层UTM区目录筛选。

    忽略 ``*.tmp.tif``；None 表示不筛选UTM区。返回顺序按年份、再按路径排序。
    """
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
    """Worker 进程初始化：设置线程数、配置日志、加载并驻留模型。

    在 ProcessPoolExecutor 的每个 spawn 子进程中调用一次，设置全局 _WORKER_PREDICTOR。
    流程：torch.set_num_threads(THREADS_PER_WORKER) -> configure_logging(log_path) ->
    load_predictor(model_dir) -> persist(models="best", with_ancestors=True,
    max_memory=PERSIST_MAX_MEMORY) -> 查询 model_names(persisted=True)：非空时 INFO
    记录驻留模型名称，为空时 WARNING 并继续从磁盘加载。persist 异常直接向上抛出。
    """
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
    if resident_models:
        logger.info(
            "Models resident in memory after persist(): %s", ", ".join(resident_models)
        )
    else:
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
    """在 worker 进程中处理单个 tile，使用全局驻留预测器，并记录整个 tile 的耗时。

    _WORKER_PREDICTOR 为 None 时抛出 RuntimeError（未初始化，属于全局错误）；否则用
    time.perf_counter 计时调用 process_tile，返回 elapsed 已填写的 TileOutcome
    （dataclasses.replace）。TileFailure 原样向上抛出。
    """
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
    """校验源栅格的波段数、dtype、nodata、band description、CRS/transform/bounds。

    要求：65 个 int8 波段，统一 nodata SOURCE_NODATA；前 64 个 band description
    严格等于 AEF_BAND_NAMES，第 65 个等于 LULC_BAND_NAME；CRS、transform、
    width、height、bounds 均存在且有效。不满足时抛出 ValueError（消息以
    "source metadata: " 开头），由 process_tile 统一附加 tile 路径。
    """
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
    """校验某个 Window 内第 65 波段（LULC）的取值只包含允许的类别。

    允许值为 {SOURCE_NODATA} 和 MODEL_GROUP_TARGET_LULC 中的全部类别（2、11）；
    出现其他值时抛出 ValueError，由 process_tile 捕获并附加真实 tile 路径。
    """
    allowed = (SOURCE_NODATA, *MODEL_GROUP_TARGET_LULC.values())
    invalid = np.unique(lulc_window[~np.isin(lulc_window, allowed)])
    if invalid.size:
        raise ValueError(f"invalid LULC values: {invalid.tolist()}")


# ---------------------------------------------------------------------------
# 像元级纯函数：反量化、归一化、掩膜、预测
# 这些函数不访问文件或全局状态，便于单独编写数值测试。
# ---------------------------------------------------------------------------
def dequantize_aef(raw_rows: np.ndarray) -> np.ndarray:
    """复现 Step12 的反量化公式：``sign(raw) * (raw / 127.5) ** 2``。

    raw_rows 形状为 (n, 64)，dtype 可为 int8 或可转换的数值类型；返回同形状的
    float64 数组。必须与 ``datapreparation/step12_extract.py`` 中的实现数值等价，
    由自动测试验证，不直接复用或修改该模块。
    """
    raw = np.asarray(raw_rows, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        return np.sign(raw) * (raw / AEF_DEQUANTIZATION_SCALE) ** 2


def l2_normalize_rows(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """对反量化后的 float64 向量按行做原地 L2 归一化，不复制输入。

    values 须为 float64 的 (n, 64) 数组（dequantize_aef 的新建输出），会被原地修改。
    返回 (values, valid_mask)：第一个元素即传入的同一数组，有效行已除以范数，无效行
    保持原值，由调用方结合 valid_mask 丢弃；valid_mask 形状为 (n,)，标记该行范数
    是否有限且大于 0。
    """
    with np.errstate(over="ignore", invalid="ignore"):
        norms = np.linalg.norm(values, axis=1)
    valid = np.isfinite(norms) & (norms > 0)
    values[valid] /= norms[valid, None]
    return values, valid


def candidate_pixel_mask(
    aef_window: np.ndarray, lulc_window: np.ndarray, target_lulc: int
) -> np.ndarray:
    """计算某个 Window 内同时满足「64 个 AEF 波段均非 nodata」和「LULC==target_lulc」
    的候选像元掩膜。

    aef_window 形状为 (64, height, width)，lulc_window 形状为 (height, width)；
    返回形状为 (height, width) 的布尔数组。不做 L2 范数校验，范数校验发生在
    ``process_window`` 中调用 ``l2_normalize_rows`` 时。
    """
    return np.all(aef_window != SOURCE_NODATA, axis=0) & (lulc_window == target_lulc)


def predict_positive_probability(
    predictor: TabularPredictor, features: np.ndarray
) -> np.ndarray:
    """对一批特征调用 predict_proba，返回正类概率。

    以 AEF_BAND_NAMES 为列名和顺序构造 DataFrame 后调用
    ``predictor.predict_proba(data, as_multiclass=True)``，取 positive_class 列转为
    float64，返回形状 (n,)。仅校验概率为 [0, 1] 内的有限值，不满足时抛出 ValueError
    （消息以 "prediction: " 开头）；类别与列名已由 validate_model_contract 保证，
    不再校验返回格式，AutoGluon 自身的异常原样抛出，由 process_tile 统一附加 tile 路径。
    """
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
    """处理单个 Window，返回该 Window 对应的 (binary, probability) 两个二维数组。

    先调用 validate_lulc_window_values 与 candidate_pixel_mask 得到候选像元，再按
    batch_size 分批调用 dequantize_aef / l2_normalize_rows /
    predict_positive_probability，并把结果按候选像元的原二维位置写回；非候选像元和
    零范数像元保持 OUTPUT_NODATA；非有限或越界概率导致 ValueError。
    二值化内联：``scores > decision_threshold``（严格大于，概率恰好等于阈值判为 0），
    结果为 int16 的 0/1；概率按 ``np.rint(scores * PROBABILITY_SCALE_FACTOR)`` 编码。
    返回数组形状均与 lulc_window 相同、dtype 为 int16。batch_size 只来自已校验的
    PREDICTION_BATCH_SIZE，不再重复校验。
    """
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
        # 严格大于阈值才判为正类：概率恰好等于阈值时判为 0。
        binary.ravel()[positions] = (scores > decision_threshold).astype(np.int16)
        probability.ravel()[positions] = np.rint(
            scores * PROBABILITY_SCALE_FACTOR
        ).astype(np.int16)
    return binary, probability


# ---------------------------------------------------------------------------
# 输出 profile 与 tags
# ---------------------------------------------------------------------------
def build_output_profile(source_profile: dict) -> dict:
    """由源栅格 profile 构造输出 GeoTIFF 的 rasterio profile。

    继承 CRS、transform、width、height；固定为 2 波段 int16、nodata
    OUTPUT_NODATA、``OUTPUT_BLOCK_SIZE`` tiled、压缩 ZSTD、predictor=2、
    BIGTIFF=IF_SAFER。
    """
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
    """构造输出 GeoTIFF 的精简运行级 dataset tags（不含模型指纹、不含 schema 版本号）。

    tile 级的 source_tile_path 由 process_tile 写 tags 时补充。
    """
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
    """按行优先顺序把 tile 切分为边长 READ_WINDOW_SIZE 的读取 Window，边缘自动截断。"""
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
    """处理单个输入 tile，返回处理结果（elapsed 保持默认值）；任何步骤失败均抛出 TileFailure。

    流程：
    1. 在 try 之前：若 overwrite_existing=False 且 output_path 已存在，直接返回
       "output already exists" 跳过结果，不触碰任何文件。
    2. 打开源栅格 -> validate_source_metadata -> 创建输出目录 -> 以
       build_output_profile 打开同目录临时文件 ``<stem>.tmp.tif``，设置
       descriptions=("binary_prediction", "positive_probability")、
       scales=(1, 1/PROBABILITY_SCALE_FACTOR)、offsets=(0, 0)，写入 dataset_tags 与
       source_tile_path（tile_path 相对 INPUT_ROOT 的 posix 路径）、
       probability_scale_factor、probability_valid_range 标签。
    3. 逐 read_windows 读取、调用 process_window（batch_size=PREDICTION_BATCH_SIZE），
       释放源数据后写入两个波段；has_predictions 以 ``(probability != OUTPUT_NODATA).any()``
       累积。不记录逐 Window 日志。
    4. 无有效预测像元：覆盖模式下删除旧正式输出，返回 "no valid target pixels"；
       否则 ``os.replace`` 原子发布，返回已写入结果。
    5. finally 是唯一清理临时文件的地方（存在则删除，删除失败只记录 exception 日志）。

    本函数是唯一把异常（validate_source_metadata、validate_lulc_window_values、
    predict_positive_probability 等抛出的异常）包装为 TileFailure(tile_path, str(exc))
    的地方，异常消息中路径只出现一次。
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
                    del values  # 释放源数据后再写出，降低整 tile 模式的内存峰值。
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
                logger.exception("Could not remove temporary tile %s", tmp_path)


# ---------------------------------------------------------------------------
# 顶层流程与入口
# ---------------------------------------------------------------------------
@log_function
def pipeline() -> None:
    """本次运行的顶层预测流程（仅 spawn 并行模式；TILE_WORKERS=1 时使用单个 worker）。

    流程：validate_config -> 解析输出目录身份 group 并确定同名日志路径 ->
    configure_logging -> model_dir = MODEL_ROOT / group -> load_predictor ->
    validate_model_contract 取得阈值与 positive_class 后 ``del predictor``（主进程不驻留）->
    target_lulc = MODEL_GROUP_TARGET_LULC[MODEL_GROUP] -> build_dataset_tags ->
    discover_input_tiles -> 设置 THREAD_ENV_VARS 为 THREADS_PER_WORKER、GDAL_CACHEMAX 为
    GDAL_CACHEMAX_MB ->
    创建 ProcessPoolExecutor(max_workers=TILE_WORKERS, spawn, initializer=init_worker,
    initargs=(model_dir, log_path))，每个 tile 提交 process_tile_in_worker
    （输出路径由 relative_output_path 计算）-> as_completed 收集：成功时计数并 INFO
    记录 ``"<tile.resolve()>: written|<skip_reason> (<elapsed>s)"``，TileFailure 时
    记录 exception 并加入失败列表；BrokenProcessPool 等其他异常不捕获，作为全局失败抛出。
    最后 INFO 汇总 written/skipped/failed，若有失败则抛出 RuntimeError。
    """
    validate_config()
    group = output_group_dir_name(MODE, TARGET_TAXON, SEED, MODEL_YEARS)
    log_path = OUTPUT_ROOT / f"{group}.log"
    configure_logging(log_path)
    model_dir = MODEL_ROOT / group
    predictor = load_predictor(model_dir)
    threshold = validate_model_contract(predictor, TARGET_TAXON)
    positive_class = predictor.positive_class
    del predictor  # 主进程不驻留模型，仅用于契约校验。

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
                    "%s: %s (%.1fs)",
                    tile.resolve(),
                    "written" if outcome.written else outcome.skip_reason,
                    outcome.elapsed,
                )
            except TileFailure as exc:
                failures.append(exc)
                logger.exception("Tile failed %s: %s", tile.resolve(), exc)
            # BrokenProcessPool（worker 被 OOM kill 或初始化失败）不捕获，作为全局失败抛出。

    logger.info(
        "Prediction summary: written=%d skipped=%d failed=%d",
        written,
        skipped,
        len(failures),
    )
    if failures:
        raise RuntimeError(
            f"{len(failures)} tile(s) failed:\n" + "\n".join(map(str, failures))
        )


def main() -> None:
    """模块直接运行的入口：预测完成后退出，失败时记录日志并抛出异常。"""
    try:
        pipeline()
    except Exception:
        logger.exception("Prediction failed")
        raise
    else:
        logger.info("Prediction completed successfully")


if __name__ == "__main__":
    main()
