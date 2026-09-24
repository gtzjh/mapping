"""使用已训练的 AutoGluon 二分类模型对大幅 GeoTIFF 进行分块推理。

当前状态：已实现分块推理与合成数据测试。相对于早期草稿，
本版本刻意去掉了与"事后指纹比对/全量元数据续跑比对/全 nodata 占位文件"相关的过度设计，
只保留预测前置校验、窗口顺序处理、原子写和单 tile 失败隔离这些必要的正确性与健壮性保证。

目标与边界
----------
1. 每次运行只加载一个明确的 taxon/seed/``MODEL_GROUP`` 二分类模型，处理配置年份下的全部
   输入 tile；不支持多分类、模型自动发现、多个 taxon 合并、seed 集成或命令行参数。
2. tile、Window 和预测批次均顺序处理，不构造全图 DataFrame，不维护全局 row/col 映射，
   也不并发加载或调用模型——8192x8192 的 tile 若反量化后一次性读入 float64 会占用约 34GB
   内存，顺序按 Window 处理是硬约束，不是可选的性能优化。
3. tree 模型只预测 ``LULC=2`` 的像元；shrub/herb 共用 ``shrub_herb`` 模型组，只预测
   ``LULC=11`` 的像元。不同模型组不得跨训练域预测。
4. "兼容 CPU 和 GPU"仅指：本模块根据 ``MODE`` 从 ``sync/predictors/`` 定位训练模型，
   并正确加载和调用 ``predict_proba``；
   不做设备检测或 GPU 专属推理加速逻辑（AutoGluon 的加载和推理本身与训练模式无关）。

默认配置
--------
实现时将以下用户可调值集中定义为模块级大写常量：

* ``MODE = "cpu"``（仅用于定位模型目录，不影响推理设备选择）
* ``TARGET_LEVEL = "genus"``
* ``MODEL_GROUP = "tree"``（只能是 ``tree`` 或 ``shrub_herb``，分别解析为目标 LULC 类别
  2 或 11）
* ``TARGET_TAXON = "Fagus"``
* ``SEED = 42``
* ``MODEL_YEARS = (2024,)``（训练模型使用的年份）
* ``YEARS = (2024,)``（待预测影像年份）
* ``INPUT_ROOT = Path("LargeImages/masked")``
* ``PREDICTION_BATCH_SIZE = 100_000``
* ``OVERWRITE_EXISTING = False``
* ``OUTPUT_ROOT = Path("LargeImages/predictions")``
* ``MODEL_ROOT = Path("sync/predictors")``

模型目录按训练端约定构造为：

``sync/predictors/<model_years>-<taxon>-<mode>-seed_<seed>``

模型目录名中的训练年份使用单年或连续年份范围，taxon 按训练端规则将空格替换为下划线；模型类别标签保留原名。

预测影像输出目录与模型目录使用相同名称，影像年份和区块仍分层，以避免不同 zone 下同名
tile 相互覆盖：

``LargeImages/predictions/<model_years>-<taxon>-<mode>-seed_<seed>/``
``<image_year>/<zone>/<source_stem>.tif``

启动和模型校验
--------------
1. 先校验所有配置，再在当前输出根目录配置追加式 ``predict.log``；日志同时输出到终端。
2. 对可信的本项目模型调用 ``TabularPredictor.load``，保留 AutoGluon 默认的 Python 和
   AutoGluon 严格版本匹配；不得加载来源不可信的 pickle 模型。
3. **不**计算或记录模型目录的 SHA-256 指纹，也不做任何事后指纹比对——模型身份仅由
   配置的训练年份、mode、taxon 和 seed 决定，加载路径本身已经唯一确定模型。
4. 模型必须满足以下契约，否则在创建预测栅格前立即失败（这是预测前的前置校验，
   目的是尽早报错，不是事后比对）：

   * ``problem_type`` 为 ``binary``；
   * 原始特征严格按顺序等于 ``A00`` 至 ``A63``；
   * 类别严格由 ``background`` 和 ``TARGET_TAXON`` 组成；
   * ``positive_class == TARGET_TAXON``；
   * 模型内部存在显式保存的 ``_decision_threshold``，不允许隐式回退到 0.5；
   * decision threshold 是 ``[0, 1]`` 内的有限数值。

输入发现和栅格校验
------------------
1. 对每个配置年份排序递归查找 ``LargeImages/masked/<year>/**/*.tif``，忽略
   ``*.tmp.tif``；相同输入和配置必须得到稳定的处理顺序。
2. 每个输入必须包含 65 个 ``int8`` 波段，统一 nodata 为 ``-128``。前 64 个 band
   description 必须严格为 ``A00`` 至 ``A63``，第 65 个必须为 ``LULC``。
3. CRS、transform、width、height 和栅格边界必须存在且有效。所有波段必须共用可按
   band 1 的原生 block window 遍历的栅格结构（已用真实 tile 验证：8192x8192、
   block 1024x1024）。
4. 第 65 波段在读取过程中只允许出现 ``-128``、``2`` 和 ``11``；发现其他值时将当前
   tile 记为失败，不得静默预测。

单个 tile 的处理流程
--------------------
1. 根据源栅格相对于 ``INPUT_ROOT`` 的路径确定唯一输出路径和同目录临时路径。
2. 使用 Rasterio 的原生 block window 顺序读取同一 Window 的全部 65 个波段；当前
   数据通常为 ``1024 x 1024`` block，边缘 Window 使用实际宽高。
3. 有效像元必须同时满足：

   * 64 个 AEF 特征均不等于 ``-128``；
   * LULC 等于当前 ``MODEL_GROUP`` 对应的目标类别；
   * 反量化后 64 维向量的 L2 norm 有限且大于 0。

4. 只提取当前 Window 的有效像元索引，并按最多 100,000 行分批处理。每个批次必须
   完整复现 Step12 的训练特征预处理（在本模块内用私有纯函数复刻公式，不修改
   Step12，也不新增共享预处理模块；用自动测试证明数值一致）：

   ``dequantized = sign(raw) * (raw / 127.5) ** 2``

   ``features = dequantized / l2_norm(dequantized)``

5. 为当前批次构造列名和顺序严格为 ``A00`` 至 ``A63`` 的 DataFrame。零范数或非有限
   行不传给模型，并在两个输出波段中保持 nodata。
6. 调用 ``predictor.predict_proba(data, as_multiclass=True)``。返回值必须是索引对齐、
   概率列与模型类别一致的 DataFrame；正类概率必须为 ``[0, 1]`` 内有限值。
7. Band 2 保存未经阈值变换的正类概率；Band 1 使用训练阶段相同的严格规则
   ``positive_probability > decision_threshold`` 生成 0/1 二值结果。等于阈值时必须
   判为 0。
8. 将每个批次结果按 Window 内原有效像元索引恢复到二维输出缓冲区，并使用同一 Window
   写出。非目标 LULC、源 nodata 和零范数保持 nodata；非法概率导致当前 tile 失败。
9. 若整个 tile 内没有目标域有效像元，直接跳过、不发布任何输出文件（只记录跳过原因到
   日志），不再像早期草稿那样发布全 nodata 占位文件区分"已处理但无结果"和"尚未处理"。

输出 GeoTIFF 契约
-----------------
1. 每个有目标域有效像元的输入 tile 对应一个双波段 ``float32`` GeoTIFF：

   * Band 1：``binary_prediction``，有效值为 ``0.0`` 或 ``1.0``；
   * Band 2：``positive_probability``，保存原始正类概率；
   * 两个波段的 nodata 均为 ``-128.0``。

2. 继承源栅格的 CRS、transform、width、height 和覆盖范围；输出使用 ``1024 x 1024``
   tiled、ZSTD、浮点 predictor 3 和 ``BIGTIFF=IF_SAFER``。
3. dataset tags 精简为必要字段：target taxon、target level、model group、seed、
   positive class、decision threshold、模型目录相对路径、源 TIFF 相对路径。不记录
   模型 SHA-256，不记录输出 schema 版本号。
4. 仅向同目录临时 TIFF 写入。关闭文件后重新校验一次输出结构（波段数、dtype、
   nodata、description），通过后用 ``os.replace`` 原子发布；失败时清理临时文件，
   不破坏已有正式输出。

续跑、覆盖和失败策略
--------------------
1. ``OVERWRITE_EXISTING=False`` 时，只检查输出文件是否已存在：存在即跳过，不做任何
   空间元数据、波段契约、tags 或模型身份的比对。若已有输出损坏或与当前配置不一致，
   由用户手动删除后重跑，本模块不负责事后校验历史输出。
2. ``OVERWRITE_EXISTING=True`` 时无条件重新生成并原子替换正式输出；若完整处理后
   确认没有有效目标像元，则移除旧正式输出，避免保留过期预测。
3. 配置、模型加载或模型契约错误属于全局失败，立即停止，不产生任何输出。单个 tile 的
   打开、校验、读取、预测或写入失败时，记录完整路径和原因、清理临时文件并继续处理
   后续 tile；全部 tile 处理后汇总失败列表并以失败状态结束。
4. ``pipeline()`` 只负责预测流程。直接运行模块时，``main()`` 无论预测成功或失败都在
   记录最终状态后执行 ``bash ./run.sh 80``，与 ``main_binary.py``/``main_multiclass.py``
   保持一致；该脚本人工停止后再返回原预测状态。

实现步骤
--------
1. 在本模块中实现配置解析、日志、模型加载与契约校验、栅格发现与校验、输出路径与
   profile、批次预处理、Window 推理、原子发布、tile 编排和入口函数。
2. 不修改 Step12，也不新增共享预处理模块；在本模块使用私有纯函数复现公式，并用自动
   测试证明其与 Step12 的数值结果一致。
3. 新增 ``tests/test_model0_predict.py``，不修改空间切分代码或运行空间切分测试。

本地验证计划（简化到核心正确性）
--------------------------------
使用 fake predictor 和临时合成的 65 波段 GeoTIFF 覆盖：

1. Step12 反量化和逐行 L2 归一化的数值等价性；
2. AEF nodata、目标 LULC、零范数和非有限值掩膜是否正确排除；
3. 概率等于阈值时输出 0，以及概率和二维位置的正确恢复；
4. 输出双波段的 dtype、nodata、description 是否符合契约；
5. 单 tile 失败不影响后续 tile 处理，且最终失败汇总包含该 tile。

不再测试模型指纹比对、全量历史输出元数据比对、全 nodata 占位文件相关行为——这些机制
已从计划中移除。

从项目根目录运行以下针对性检查，不做 mypy、py_compile 或本地空间切分测试：

``conda run -n mapping ruff format model0/predict.py tests/test_model0_predict.py``

``conda run -n mapping ruff check model0/predict.py tests/test_model0_predict.py``

``conda run -n mapping pytest -q tests/test_model0_predict.py``

云端真实模型验收
----------------
1. 用户手动同步模型后，先加载真实 Fagus/seed 42 模型并只处理一个真实 tile。
2. 对抽样有效像元独立执行 Step12 标准化并直接调用 predictor；输出概率应在
   ``float32`` 精度内一致，二值结果应与保存阈值的严格比较完全一致。
3. 单 tile 的数值、空间元数据、nodata、tags 和临时文件均通过检查后，才从项目根目录
   直接运行 ``python model0/predict.py`` 处理 2024 年全部 tile。
"""

from __future__ import annotations

import logging
import os
import subprocess
from numbers import Real
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Literal, Sequence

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
INPUT_ROOT = Path("LargeImages/masked")  # masked 65 波段 TIFF 根目录。
PREDICTION_BATCH_SIZE = 100_000  # 单个 Window 内每批送入模型的最大候选像元行数。
OVERWRITE_EXISTING = False  # True 时无条件重新生成并原子替换已有输出。
OUTPUT_ROOT = Path("LargeImages/predictions")  # 预测输出根目录。
MODEL_ROOT = Path("sync/predictors")  # 已训练二分类模型根目录。

# ---------------------------------------------------------------------------
# 固定契约常量；需与训练侧（Step12、main_binary.py）保持一致，不随意修改。
# ---------------------------------------------------------------------------
AEF_BAND_COUNT = 64  # AEF 特征波段数量。
AEF_BAND_NAMES: tuple[str, ...] = tuple(
    f"A{i:02d}" for i in range(AEF_BAND_COUNT)
)  # A00-A63。
LULC_BAND_NAME = "LULC"  # 第 65 波段名称。
SOURCE_NODATA = -128  # 输入 TIFF 的 AEF/LULC 波段统一 nodata。
OUTPUT_NODATA = -128.0  # 输出双波段 GeoTIFF 统一 nodata。
AEF_DEQUANTIZATION_SCALE = 127.5  # Step12 反量化缩放常数。
MODEL_GROUP_TARGET_LULC = {
    "tree": 2,
    "shrub_herb": 11,
}  # 模型组到目标 LULC 类别的映射。
OUTPUT_BLOCK_SIZE = 1024  # 输出 GeoTIFF 的 tile block 大小。

logger = logging.getLogger(__name__)  # configure_logging() 负责挂载 handler。


# ---------------------------------------------------------------------------
# 异常类型：区分“全局失败（立即停止）”和“单 tile 失败（记录后继续）”。
# ---------------------------------------------------------------------------
class ConfigError(ValueError):
    """模块级配置非法；属于全局失败，在启动阶段直接抛出并停止。"""


def format_year_range(years: object) -> str:
    """校验 MODEL_YEARS 并返回单年或连续年份范围名称。"""

    if (
        not isinstance(years, tuple)
        or not years
        or any(type(year) is not int or year <= 0 for year in years)
    ):
        raise ConfigError(
            "Invalid MODEL_YEARS: expected a non-empty tuple of positive integers."
        )

    unique_years = sorted(set(years))
    if any(
        current != previous + 1
        for previous, current in zip(unique_years, unique_years[1:])
    ):
        raise ConfigError("Invalid MODEL_YEARS: years must form a continuous range.")

    first_year, last_year = unique_years[0], unique_years[-1]
    if first_year == last_year:
        return f"{first_year:04d}"
    return f"{first_year:04d}-{last_year:04d}"


class ModelContractError(RuntimeError):
    """已加载模型不满足推理前置契约；属于全局失败，在创建任何输出前抛出。"""


class TileFailure(RuntimeError):
    """单个 tile 处理失败；携带路径和原因，由 pipeline 循环捕获、记录后继续下一个 tile。"""

    def __init__(self, tile_path: Path, reason: str, detail: str) -> None:
        self.tile_path = Path(tile_path)
        self.reason = reason
        self.detail = detail
        super().__init__(f"{self.tile_path}: {reason}: {detail}")


class PipelineFailure(RuntimeError):
    """汇总本次运行全部单 tile 失败；在 pipeline() 末尾抛出，表示以失败状态结束。"""

    def __init__(self, failures: Sequence[TileFailure]) -> None:
        self.failures = tuple(failures)
        super().__init__(
            f"{len(self.failures)} tile(s) failed:\n"
            + "\n".join(map(str, self.failures))
        )


@dataclass(frozen=True)
class TileOutcome:
    """单个 tile 的处理结果，用于日志汇总；不携带像素数据。"""

    tile_path: Path
    output_path: Path
    written: bool  # True 表示已发布正式输出；False 表示跳过（已存在或无目标像元）。
    skip_reason: str | None  # written=False 时记录跳过原因，否则为 None。


# ---------------------------------------------------------------------------
# 配置解析与日志
# ---------------------------------------------------------------------------
def validate_config() -> None:
    """校验本模块全部大写常量的取值和类型，非法时抛出 ConfigError。

    需要校验：MODE 属于 {"cpu","gpu"}；TARGET_LEVEL 属于 {"species","genus"}；
    MODEL_GROUP 属于 MODEL_GROUP_TARGET_LULC 的键；TARGET_TAXON 为非空字符串；
    SEED 为 int；MODEL_YEARS 为非空、连续的正整数元组；YEARS 为非空的正整数元组；
    INPUT_ROOT/OUTPUT_ROOT/MODEL_ROOT 为 Path；
    PREDICTION_BATCH_SIZE 为正整数；OVERWRITE_EXISTING 为 bool。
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
        (type(SEED) is int, "SEED"),
        (
            isinstance(YEARS, tuple)
            and bool(YEARS)
            and all(type(year) is int and year > 0 for year in YEARS),
            "YEARS",
        ),
        (isinstance(INPUT_ROOT, Path), "INPUT_ROOT"),
        (isinstance(OUTPUT_ROOT, Path), "OUTPUT_ROOT"),
        (isinstance(MODEL_ROOT, Path), "MODEL_ROOT"),
        (
            type(PREDICTION_BATCH_SIZE) is int and PREDICTION_BATCH_SIZE > 0,
            "PREDICTION_BATCH_SIZE",
        ),
        (type(OVERWRITE_EXISTING) is bool, "OVERWRITE_EXISTING"),
    )
    for valid, name in checks:
        if not valid:
            raise ConfigError(f"Invalid {name}")


def configure_logging(log_path: Path) -> None:
    """配置追加式文件日志（写入 log_path）并同时输出到终端。

    需在 validate_config() 成功之后、加载模型之前调用；log_path 所在目录须已存在
    或由本函数负责创建。
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (
        logging.FileHandler(log_path, mode="a", encoding="utf-8"),
        logging.StreamHandler(),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


# ---------------------------------------------------------------------------
# 模型与输出路径解析
# ---------------------------------------------------------------------------
def target_lulc_for_model_group(model_group: str) -> int:
    """将 MODEL_GROUP（"tree"/"shrub_herb"）解析为对应的目标 LULC 类别（2/11）。"""
    try:
        return MODEL_GROUP_TARGET_LULC[model_group]
    except (KeyError, TypeError) as exc:
        raise ConfigError(f"Invalid model group: {model_group!r}") from exc


def model_dir_for_config(
    mode: str, taxon: str, seed: int, model_years: tuple[int, ...]
) -> Path:
    """按二分类训练端规则构造模型目录。"""

    year_prefix = format_year_range(model_years)
    model_name = f"{year_prefix}-{taxon.replace(' ', '_')}-{mode}-seed_{seed}"
    return MODEL_ROOT / model_name


def output_group_dir_name(
    mode: str, taxon: str, seed: int, model_years: tuple[int, ...]
) -> str:
    """构造与模型目录相同的预测影像目录名。"""

    year_prefix = format_year_range(model_years)
    return f"{year_prefix}-{taxon.replace(' ', '_')}-{mode}-seed_{seed}"


def relative_output_path(
    tile_path: Path, input_root: Path, output_root: Path, group_dir_name: str
) -> Path:
    """由源 tile 相对 input_root 的路径（<year>/<zone>/<stem>.tif）计算输出路径。

    返回 ``output_root/group_dir_name/<year>/<zone>/<stem>.tif``；不创建目录、
    不检查是否已存在。
    """
    return output_root / group_dir_name / tile_path.relative_to(input_root)


# ---------------------------------------------------------------------------
# 模型加载与契约校验
# ---------------------------------------------------------------------------
def load_predictor(model_dir: Path) -> TabularPredictor:
    """调用 TabularPredictor.load 加载模型；不做设备检测或 GPU 专属配置。

    仅信任本项目训练产出的模型目录；不捕获 AutoGluon 版本不匹配等异常，
    直接向上抛出以构成全局失败。
    """
    return TabularPredictor.load(str(model_dir))


def validate_model_contract(predictor: TabularPredictor, target_taxon: str) -> float:
    """校验已加载模型是否满足推理前置契约，返回训练时保存的 decision_threshold。

    需要校验：problem_type == "binary"；原始特征严格按顺序等于 AEF_BAND_NAMES；
    类别严格由 {"background", target_taxon} 组成；positive_class == target_taxon；
    模型内部存在显式保存的 _decision_threshold，且为 [0, 1] 内的有限数值。
    任一不满足抛出 ModelContractError。
    """
    try:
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
    except Exception as exc:
        raise ModelContractError(str(exc)) from exc


# ---------------------------------------------------------------------------
# 输入发现
# ---------------------------------------------------------------------------
def discover_input_tiles(input_root: Path, years: Sequence[int]) -> list[Path]:
    """按年份排序递归查找 ``input_root/<year>/**/*.tif``，忽略 ``*.tmp.tif``。

    对相同输入和配置必须返回稳定顺序（按年份、再按路径排序）。
    """
    return [
        path
        for year in sorted(set(years))
        for path in sorted((input_root / str(year)).rglob("*.tif"))
        if not path.name.endswith(".tmp.tif")
    ]


# ---------------------------------------------------------------------------
# 源栅格结构校验（tile 级，失败仅影响当前 tile）
# ---------------------------------------------------------------------------
def validate_source_metadata(dataset: rasterio.io.DatasetReader) -> None:
    """校验源栅格的波段数、dtype、nodata、band description、CRS/transform/bounds。

    要求：65 个 int8 波段，统一 nodata SOURCE_NODATA；前 64 个 band description
    严格等于 AEF_BAND_NAMES，第 65 个等于 LULC_BAND_NAME；CRS、transform、
    width、height、bounds 均存在且有效。不满足时抛出 TileFailure。
    """
    try:
        if dataset.count != AEF_BAND_COUNT + 1 or any(
            dtype != "int8" for dtype in dataset.dtypes
        ):
            raise ValueError("source must contain 65 int8 bands")
        if any(value != SOURCE_NODATA for value in dataset.nodatavals):
            raise ValueError("source nodata must be -128 for every band")
        if dataset.descriptions != (*AEF_BAND_NAMES, LULC_BAND_NAME):
            raise ValueError("source band descriptions do not match A00-A63/LULC")
        transform = dataset.transform
        bounds = dataset.bounds
        if (
            dataset.crs is None
            or dataset.width <= 0
            or dataset.height <= 0
            or not np.isfinite(tuple(transform)).all()
            or not np.isfinite(transform.a * transform.e - transform.b * transform.d)
            or transform.a * transform.e - transform.b * transform.d == 0
            or not np.isfinite(tuple(bounds)).all()
            or bounds.left >= bounds.right
            or bounds.bottom >= bounds.top
        ):
            raise ValueError("invalid CRS, dimensions, transform or bounds")
        if len(set(dataset.block_shapes)) != 1:
            raise ValueError("source bands must share block layout")
    except Exception as exc:
        raise TileFailure(Path(dataset.name), "source metadata", str(exc)) from exc


def validate_lulc_window_values(lulc_window: np.ndarray) -> None:
    """校验某个 Window 内第 65 波段（LULC）的取值只包含允许的类别。

    允许值为 {SOURCE_NODATA} 和 MODEL_GROUP_TARGET_LULC 中的全部类别（2、11）；
    出现其他值时抛出 TileFailure，将当前 tile 记为失败，不得静默预测。
    """
    allowed = (SOURCE_NODATA, *MODEL_GROUP_TARGET_LULC.values())
    invalid = np.unique(lulc_window[~np.isin(lulc_window, allowed)])
    if invalid.size:
        raise TileFailure(Path("<window>"), "invalid LULC", str(invalid.tolist()))


# ---------------------------------------------------------------------------
# 像元级纯函数：反量化、归一化、掩膜、预测、二值化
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
    """对反量化后的向量按行做 L2 归一化。

    返回 (normalized, valid_mask)：normalized 形状与 values 相同（无效行保持
    原始未归一化值，由调用方结合 valid_mask 丢弃）；valid_mask 形状为 (n,)，
    标记该行范数是否有限且大于 0。
    """
    normalized = np.array(values, dtype=np.float64, copy=True)
    with np.errstate(over="ignore", invalid="ignore"):
        norms = np.linalg.norm(normalized, axis=1)
    valid = np.isfinite(norms) & (norms > 0)
    normalized[valid] /= norms[valid, None]
    return normalized, valid


def candidate_pixel_mask(
    aef_window: np.ndarray, lulc_window: np.ndarray, target_lulc: int
) -> np.ndarray:
    """计算某个 Window 内同时满足「64 个 AEF 波段均非 nodata」和「LULC==target_lulc」
    的候选像元掩膜。

    aef_window 形状为 (64, height, width)，lulc_window 形状为 (height, width)；
    返回形状为 (height, width) 的布尔数组。不做 L2 范数校验，范数校验发生在
    ``prepare_feature_batch`` 中。
    """
    return np.all(aef_window != SOURCE_NODATA, axis=0) & (lulc_window == target_lulc)


def prepare_feature_batch(raw_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """将一批候选像元的原始 AEF 整数值转换为模型输入特征。

    组合 dequantize_aef 与 l2_normalize_rows；返回 (features, valid_mask)：
    features 形状为 (n, 64) 的 float64 归一化向量（无效行的值不使用），
    valid_mask 形状为 (n,)，标记该行是否可以送入模型（范数有限且大于 0）。
    """
    return l2_normalize_rows(dequantize_aef(raw_rows))


def predict_positive_probability(
    predictor: TabularPredictor, features: np.ndarray
) -> np.ndarray:
    """对一批特征调用 predict_proba，返回正类概率。

    需要以 AEF_BAND_NAMES 为列名和顺序构造 DataFrame 后调用
    ``predictor.predict_proba(data, as_multiclass=True)``；返回值形状为 (n,)，
    每个概率必须是 [0, 1] 内的有限值，否则抛出 TileFailure。
    """
    try:
        data = pd.DataFrame(features, columns=AEF_BAND_NAMES)
        result = predictor.predict_proba(data, as_multiclass=True)
        if not isinstance(result, pd.DataFrame) or not result.index.equals(data.index):
            raise ValueError("probabilities must be a DataFrame with matching index")
        if (
            not result.columns.is_unique
            or len(result.columns) != len(predictor.class_labels)
            or set(result.columns) != set(predictor.class_labels)
        ):
            raise ValueError("probability columns must match class_labels")
        scores = result[predictor.positive_class]
        if not pd.api.types.is_numeric_dtype(
            scores.dtype
        ) or pd.api.types.is_complex_dtype(scores.dtype):
            raise ValueError("positive probabilities must be real numeric values")
        probabilities = scores.to_numpy(dtype=np.float64)
        if (
            not np.isfinite(probabilities).all()
            or ((probabilities < 0) | (probabilities > 1)).any()
        ):
            raise ValueError("positive probabilities must be finite and in [0, 1]")
        return probabilities
    except Exception as exc:
        raise TileFailure(Path("<window>"), "prediction", str(exc)) from exc


def binarize_probability(
    probability: np.ndarray, decision_threshold: float
) -> np.ndarray:
    """按训练阶段的严格规则将正类概率二值化。

    规则为 ``probability > decision_threshold``；概率恰好等于阈值时必须判为 0。
    返回形状与 probability 相同的 float64 数组（取值 0.0 或 1.0）。
    """
    return (probability > decision_threshold).astype(np.float64)


# ---------------------------------------------------------------------------
# Window 级编排：把上面的纯函数组合起来处理一个 Window
# ---------------------------------------------------------------------------
def iter_block_windows(dataset: rasterio.io.DatasetReader) -> Iterator[Window]:
    """按 band 1 的原生 block 布局顺序遍历整个栅格的 Window（含边缘不规则块）。"""
    for _, window in dataset.block_windows(1):
        yield window


def process_window(
    predictor: TabularPredictor,
    aef_window: np.ndarray,
    lulc_window: np.ndarray,
    target_lulc: int,
    decision_threshold: float,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """处理单个 Window，返回该 Window 对应的 (binary, probability) 两个二维数组。

    先调用 candidate_pixel_mask 得到候选像元，再按 batch_size 分批调用
    prepare_feature_batch / predict_positive_probability / binarize_probability，
    并把结果按候选像元的原二维位置写回；非候选像元和零范数像元
    保持 OUTPUT_NODATA；非有限或越界概率导致 TileFailure。返回数组形状均与 lulc_window 相同、dtype 为 float32。
    """
    validate_lulc_window_values(lulc_window)
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    binary = np.full(lulc_window.shape, OUTPUT_NODATA, dtype=np.float32)
    probability = np.full_like(binary, OUTPUT_NODATA)
    indices = np.flatnonzero(candidate_pixel_mask(aef_window, lulc_window, target_lulc))
    raw = aef_window.reshape(AEF_BAND_COUNT, -1)
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        features, valid = prepare_feature_batch(raw[:, batch_indices].T)
        if not valid.any():
            continue
        scores = predict_positive_probability(predictor, features[valid])
        positions = batch_indices[valid]
        probability.ravel()[positions] = scores
        binary.ravel()[positions] = binarize_probability(scores, decision_threshold)
    return binary, probability


# ---------------------------------------------------------------------------
# 输出 profile、tags 与原子发布
# ---------------------------------------------------------------------------
def build_output_profile(source_profile: dict) -> dict:
    """由源栅格 profile 构造输出 GeoTIFF 的 rasterio profile。

    继承 CRS、transform、width、height；固定为 2 波段 float32、nodata
    OUTPUT_NODATA、``OUTPUT_BLOCK_SIZE`` tiled、压缩 zstd、predictor=3、
    BIGTIFF=IF_SAFER。
    """
    return {
        "driver": "GTiff",
        "crs": source_profile["crs"],
        "transform": source_profile["transform"],
        "width": source_profile["width"],
        "height": source_profile["height"],
        "count": 2,
        "dtype": "float32",
        "nodata": OUTPUT_NODATA,
        "tiled": True,
        "blockxsize": OUTPUT_BLOCK_SIZE,
        "blockysize": OUTPUT_BLOCK_SIZE,
        "compress": "zstd",
        "predictor": 3,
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
    source_tile_path: Path,
) -> dict[str, str]:
    """构造输出 GeoTIFF 的精简 dataset tags（不含模型指纹、不含 schema 版本号）。"""
    return {
        "target_taxon": target_taxon,
        "target_level": target_level,
        "model_group": model_group,
        "seed": str(seed),
        "positive_class": positive_class,
        "decision_threshold": str(decision_threshold),
        "model_dir": Path(os.path.relpath(model_dir)).as_posix(),
        "source_tile_path": source_tile_path.relative_to(INPUT_ROOT).as_posix(),
    }


def verify_output_structure(output_path: Path) -> None:
    """重新打开输出 GeoTIFF，校验波段数、dtype、nodata、band description 是否符合契约。

    仅在临时文件写完、关闭后、原子替换之前调用；不满足时抛出 TileFailure，
    由调用方负责清理临时文件。
    """
    try:
        with rasterio.open(output_path) as dataset:
            if (
                dataset.count != 2
                or dataset.dtypes != ("float32", "float32")
                or dataset.nodatavals != (OUTPUT_NODATA, OUTPUT_NODATA)
                or dataset.descriptions != ("binary_prediction", "positive_probability")
            ):
                raise ValueError("output bands do not satisfy the GeoTIFF contract")
    except Exception as exc:
        raise TileFailure(output_path, "output structure", str(exc)) from exc


def atomic_publish(tmp_path: Path, output_path: Path) -> None:
    """将写完并通过校验的临时文件原子替换为正式输出（os.replace）。"""
    os.replace(tmp_path, output_path)


# ---------------------------------------------------------------------------
# 单 tile 编排：串联结构校验、逐 Window 处理、原子发布
# ---------------------------------------------------------------------------
def process_tile(
    tile_path: Path,
    predictor: TabularPredictor,
    target_lulc: int,
    decision_threshold: float,
    output_path: Path,
    dataset_tags: dict[str, str],
    overwrite_existing: bool,
) -> TileOutcome:
    """处理单个输入 tile，返回处理结果；任何步骤失败均抛出 TileFailure。

    流程：若 overwrite_existing=False 且 output_path 已存在则直接返回跳过结果；
    否则打开并校验源栅格结构，逐 Window 调用 process_window（期间校验 LULC 取值
    合法性），把结果写入同目录临时文件；若整个 tile 没有任何有效预测像元，清理临时
    文件并返回跳过结果，不发布任何输出（覆盖模式同时移除旧正式输出）；否则关闭临时文件、调用
    verify_output_structure 校验、调用 atomic_publish 发布，返回已写入结果。
    """
    tmp_path = output_path.with_name(f"{output_path.stem}.tmp.tif")
    cleanup_tmp = False
    try:
        if not overwrite_existing and output_path.exists():
            return TileOutcome(tile_path, output_path, False, "output already exists")
        cleanup_tmp = True
        with rasterio.open(tile_path) as source:
            validate_source_metadata(source)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            has_predictions = False
            with rasterio.open(
                tmp_path, "w", **build_output_profile(source.profile)
            ) as output:
                output.descriptions = ("binary_prediction", "positive_probability")
                output.update_tags(**dataset_tags)
                for window in iter_block_windows(source):
                    values = source.read(window=window)
                    binary, probability = process_window(
                        predictor,
                        values[:AEF_BAND_COUNT],
                        values[AEF_BAND_COUNT],
                        target_lulc,
                        decision_threshold,
                        PREDICTION_BATCH_SIZE,
                    )
                    has_predictions |= bool(np.any(probability != OUTPUT_NODATA))
                    output.write(binary, 1, window=window)
                    output.write(probability, 2, window=window)
        if not has_predictions:
            tmp_path.unlink()
            if overwrite_existing:
                output_path.unlink(missing_ok=True)
            return TileOutcome(tile_path, output_path, False, "no valid target pixels")
        verify_output_structure(tmp_path)
        atomic_publish(tmp_path, output_path)
        return TileOutcome(tile_path, output_path, True, None)
    except TileFailure as exc:
        raise TileFailure(tile_path, exc.reason, exc.detail) from exc
    except Exception as exc:
        raise TileFailure(tile_path, "tile processing", str(exc)) from exc
    finally:
        if cleanup_tmp and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                logger.exception("Could not remove temporary tile %s", tmp_path)


# ---------------------------------------------------------------------------
# 顶层流程与入口
# ---------------------------------------------------------------------------
def pipeline() -> None:
    """本次运行的顶层预测流程；只负责预测，不处理保活脚本。

    流程：validate_config -> configure_logging -> 解析模型目录与输出目录身份 ->
    load_predictor -> validate_model_contract -> discover_input_tiles ->
    逐 tile 调用 process_tile，捕获 TileFailure 记录后继续；全部 tile 处理完成后，
    若存在任何 TileFailure，汇总并抛出 PipelineFailure；否则正常返回。
    """
    validate_config()
    configure_logging(OUTPUT_ROOT / "predict.log")
    model_dir = model_dir_for_config(MODE, TARGET_TAXON, SEED, MODEL_YEARS)
    group = output_group_dir_name(MODE, TARGET_TAXON, SEED, MODEL_YEARS)
    predictor = load_predictor(model_dir)
    threshold = validate_model_contract(predictor, TARGET_TAXON)
    failures = []
    written = skipped = 0
    target_lulc = target_lulc_for_model_group(MODEL_GROUP)
    for tile in discover_input_tiles(INPUT_ROOT, YEARS):
        output = relative_output_path(tile, INPUT_ROOT, OUTPUT_ROOT, group)
        tags = build_dataset_tags(
            target_taxon=TARGET_TAXON,
            target_level=TARGET_LEVEL,
            model_group=MODEL_GROUP,
            seed=SEED,
            positive_class=predictor.positive_class,
            decision_threshold=threshold,
            model_dir=model_dir,
            source_tile_path=tile,
        )
        try:
            outcome = process_tile(
                tile,
                predictor,
                target_lulc,
                threshold,
                output,
                tags,
                OVERWRITE_EXISTING,
            )
            written += int(outcome.written)
            skipped += int(not outcome.written)
            logger.info(
                "%s: %s",
                tile.resolve(),
                "written" if outcome.written else outcome.skip_reason,
            )
        except TileFailure as exc:
            failures.append(exc)
            logger.exception("Tile failed %s: %s", tile.resolve(), exc)
    logger.info(
        "Prediction summary: written=%d skipped=%d failed=%d",
        written,
        skipped,
        len(failures),
    )
    if failures:
        raise PipelineFailure(failures)


def run_keepalive_script(minutes: int) -> None:
    """执行 ``bash ./run.sh <minutes>``，防止云服务器在预测结束后长期空转。

    与 main_binary.py/main_multiclass.py 的约定一致：无论 pipeline() 成功或
    失败都要调用；该脚本人工停止后才会返回。
    """
    repo_root = Path(__file__).resolve().parent.parent
    subprocess.run(["bash", "./run.sh", str(minutes)], check=True, cwd=repo_root)


def main() -> None:
    """模块直接运行的入口：调用 pipeline()，无论成败都执行 run_keepalive_script(80)，
    并在保活脚本返回后保持原有的预测成功/失败状态（不吞掉 pipeline() 的异常）。
    """
    try:
        pipeline()
    except BaseException:
        logger.exception("Prediction failed")
        raise
    else:
        logger.info("Prediction completed successfully")
    finally:
        try:
            run_keepalive_script(80)
        except BaseException:
            logger.exception(
                "Keepalive stopped or failed; preserving prediction status"
            )


if __name__ == "__main__":
    main()
