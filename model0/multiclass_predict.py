"""单 GPU 多分类影像推理入口。

1. 适用范围：仅适用于 GPU 模式训练的多分类模型，有候选影像时要求 CUDA 可用。
   允许集成内 CPU 子模型，不保证所有计算均在 GPU 上执行。
2. 核心流程：读取 65 波段影像，筛选 LULC 后反量化、L2 归一化，
   串行分批推理，输出全部类别概率和末尾类别编码波段。
3. 配置：输入、输出、模型路径及处理范围在下方设置；MODEL_DIR 必须填写训练目录。
   从模型目录内 supported_years.json 读取实际训练年份，自动扫描输入根目录下的
   年份目录；按年份集合匹配，只选择 TIFF 文件，其他年份和非规范年份路径记录后跳过，
   不读取 TIFF 年份标签。
   年份文件缺失、不可读或无效时终止，不从评估 CSV 回退；无候选影像时不检查 CUDA 或加载模型。
   模型目录不记录模型组，MODEL_GROUP 须人工核对与训练时一致，程序不校验。
4. 输出位置：OUTPUT_ROOT/训练时间戳/输入年份/UTM 分区；
   日志位于训练时间戳目录下的 log 文件。
5. 波段编码：概率按模型类别顺序乘 10000 存为 int16；最后一波段根据量化前
   概率的 argmax 编码，background=0，其余从 1 起；统一 NoData=-32768。
6. 类别映射：编码按各模型自身 class_labels 生成，不同模型间同一编码可能
   对应不同类别，须以输出元数据中的映射为准。
7. 数据校验：读取窗口时检查 LULC 仅含 2、11 或 NoData，非法值视为源影像失败。
8. 异常处理：影像校验或读写失败记录后继续；模型或概率契约错误立即终止。
9. 文件发布：临时文件完整关闭后原子发布，默认跳过已有输出。
10. 结束行为：不运行 keepcpualive.sh。
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator, Sequence
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from autogluon.tabular import TabularPredictor
from rasterio.windows import Window

# 用户可调配置：运行前填写模型训练时间戳，并核对模型组。
MODEL_DIR = Path("sync/predictors/REPLACE_WITH_TRAINING_TIMESTAMP/autogluon")
INPUT_ROOT = Path("LargeImages/masked")  # 按年份和 UTM 分区存放的输入根目录。
OUTPUT_ROOT = Path("LargeImages/predictions")  # 输出按训练时间戳、输入年份隔离。
UTM_ZONES = (
    "29N",
    "30N",
    "31N",
    "32N",
    "34N",
    "35N",
    "36N",
    "37N",
)  # None 表示全部分区。
TARGET_LEVEL = "genus"  # 分类层级 species/genus，写入元数据。
MODEL_GROUP = "tree"  # tree 对应 LULC=2；shrub_herb 对应 LULC=11。
READ_WINDOW_SIZE = 1024  # 正方形读取窗口边长，单位：像元。
PREDICTION_BATCH_SIZE = 4096  # 每次模型调用的最大像元数。
GDAL_CACHEMAX_MB = 1024  # GDAL 块缓存，单位：MB，运行时换算为字节。
PERSIST_MAX_MEMORY = 0.4  # 模型驻留占可用内存的比例上限。
OVERWRITE_EXISTING = False  # 默认跳过已存在输出；True 时原子替换。
LOG_LEVEL = logging.INFO  # 终端与 UTF-8 文件日志级别。

AEF_BAND_COUNT = 64
AEF_BAND_NAMES = tuple(f"A{i:02d}" for i in range(AEF_BAND_COUNT))
LULC_BAND_NAME = "LULC"
SOURCE_NODATA = -128
OUTPUT_DTYPE = "int16"
OUTPUT_NODATA = -32768
PROBABILITY_SCALE_FACTOR = 10000
PROBABILITY_SUM_ATOL = 1e-5
AEF_DEQUANTIZATION_SCALE = 127.5
MODEL_GROUP_TARGET_LULC = {"tree": 2, "shrub_herb": 11}
OUTPUT_BLOCK_SIZE = 1024
RUN_TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S_%f"
SUPPORTED_YEARS_FILENAME = "supported_years.json"  # 模型目录内必需的预测年份列表。
logger = logging.getLogger(__name__)


# 1. 启动检查、日志和模型类别准备。
def validate_startup() -> str:
    """检查必要配置、模型目录和时间戳，返回训练时间戳。

    只检查影响运行的配置：路径约定、处理范围、正数窗口/批量/缓存、
    驻留比例和模型组取值；不校验 MODEL_GROUP 与实际训练组是否一致。
    配置错误使用 ValueError；CUDA 检查延后到发现候选影像之后。
    """
    if MODEL_DIR.name != "autogluon":
        raise ValueError("MODEL_DIR must end in autogluon")
    run_timestamp = MODEL_DIR.parent.name
    try:
        parsed = datetime.strptime(run_timestamp, RUN_TIMESTAMP_FORMAT)
    except ValueError as exc:
        raise ValueError("MODEL_DIR must contain a valid training timestamp") from exc
    if parsed.strftime(RUN_TIMESTAMP_FORMAT) != run_timestamp:
        raise ValueError("Training timestamp does not match RUN_TIMESTAMP_FORMAT")
    if not MODEL_DIR.is_dir():
        raise ValueError(f"Model directory does not exist: {MODEL_DIR}")
    if not INPUT_ROOT.is_dir():
        raise ValueError(f"Input directory does not exist: {INPUT_ROOT}")
    if UTM_ZONES is not None and (
        not UTM_ZONES
        or any(not isinstance(zone, str) or not zone for zone in UTM_ZONES)
    ):
        raise ValueError("UTM_ZONES must be None or contain nonempty zone names")
    if TARGET_LEVEL not in ("species", "genus"):
        raise ValueError("TARGET_LEVEL must be species or genus")
    if MODEL_GROUP not in MODEL_GROUP_TARGET_LULC:
        raise ValueError(f"Unknown MODEL_GROUP: {MODEL_GROUP}")
    for name, value in (
        ("READ_WINDOW_SIZE", READ_WINDOW_SIZE),
        ("PREDICTION_BATCH_SIZE", PREDICTION_BATCH_SIZE),
        ("GDAL_CACHEMAX_MB", GDAL_CACHEMAX_MB),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if not np.isfinite(PERSIST_MAX_MEMORY) or not 0 < PERSIST_MAX_MEMORY <= 1:
        raise ValueError("PERSIST_MAX_MEMORY must be in (0, 1]")
    return run_timestamp


def validate_cuda() -> str:
    """仅在有候选影像时检查 CUDA，返回 GPU 名称；不可用时抛出 RuntimeError。"""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; GPU inference is required")
    return torch.cuda.get_device_name()


def load_supported_years(model_dir: Path) -> tuple[int, ...]:
    """读取模型目录内的年份 JSON，返回排序去重的正整数元组。

    要求非空 JSON 列表，且元素必须是正整数，不能是布尔值。
    文件读取错误保留 OSError；JSON、编码和内容错误用包含路径的 ValueError。
    不读取评估 CSV，不修改旧模型文件。
    """
    metadata_path = model_dir / SUPPORTED_YEARS_FILENAME
    try:
        years = json.loads(metadata_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"Invalid supported years JSON: {metadata_path}") from exc
    if (
        not isinstance(years, list)
        or not years
        or any(type(year) is not int or year <= 0 for year in years)
    ):
        raise ValueError(
            f"Supported years must be a nonempty list of positive integers: {metadata_path}"
        )
    return tuple(sorted(set(years)))


def configure_logging(log_path: Path) -> None:
    """配置本模块终端和 UTF-8 文件日志，不修改其他模块 handler。"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(LOG_LEVEL)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (
        logging.StreamHandler(),
        logging.FileHandler(log_path, encoding="utf-8"),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)


def validate_model(predictor: TabularPredictor) -> dict[str, int]:
    """检查 multiclass、A00-A63 和类别编码容量，返回有序的 标签→编码 字典。

    字典插入顺序就是 class_labels 顺序；background=0，其余依序从1起。
    后续函数共用此字典，不再单独包装标签和编码对象或重复校验。
    """
    if predictor.problem_type != "multiclass":
        raise ValueError("problem_type must be multiclass")
    if tuple(predictor.features()) != AEF_BAND_NAMES:
        raise ValueError("features must be ordered A00 through A63")
    labels = list(predictor.class_labels)
    if len(labels) < 2 or any(
        not isinstance(label, str) or not label for label in labels
    ):
        raise ValueError(
            "class_labels must contain at least two nonempty string labels"
        )
    if len(set(labels)) != len(labels):
        raise ValueError("class_labels must be unique")
    if len(labels) - int("background" in labels) > np.iinfo(np.int16).max:
        raise ValueError("Class codes exceed int16 capacity")
    class_codes = {}
    next_code = 1
    for label in labels:
        class_codes[label] = 0 if label == "background" else next_code
        if label != "background":
            next_code += 1
    return class_codes


# 2. 输出元数据、输入发现和输出路径。
def build_dataset_tags(
    class_codes: dict[str, int], model_dir: Path, target_level: str, model_group: str
) -> dict[str, str]:
    """JSON class_mapping 为 [{label,code,probability_band}]，另记模型及判类规则。"""
    return {
        "class_mapping": json.dumps(
            [
                {"label": label, "code": code, "probability_band": band}
                for band, (label, code) in enumerate(class_codes.items(), 1)
            ],
            ensure_ascii=False,
        ),
        "model_dir": model_dir.as_posix(),
        "target_level": target_level,
        "model_group": model_group,
        "classification_rule": "argmax before probability quantization; first model class wins exact ties",
        "probability_scale_factor": str(PROBABILITY_SCALE_FACTOR),
        "probability_valid_range": f"0 {PROBABILITY_SCALE_FACTOR}",
    }


def discover_input_tiles(
    input_root: Path,
    supported_years: Sequence[int],
    utm_zones: tuple[str, ...] | None = None,
) -> list[Path]:
    """自动扫描首层规范正整数年份目录，仅发现模型支持年份的 TIFF 文件。

    目录名必须等于对应正整数的 str 值，排除前导零、符号和非 ASCII 数字。
    记录发现年份和跳过原因；根目录 TIFF、非年份目录和不支持年份不进入预测。
    支持年份按整数排序，年内文件按路径排序；排除目录及 .tmp.tif，保留 UTM 筛选。
    """
    supported = set(supported_years)
    selected_zones = set(utm_zones) if utm_zones is not None else None
    year_roots = []
    for child in sorted(input_root.iterdir()):
        if not child.is_dir():
            if child.suffix.lower() == ".tif":
                logger.info(f"Skip root TIFF without a year directory: {child}")
            continue
        name = child.name
        if not name.isascii() or not name.isdecimal():
            logger.info(f"Skip non-year directory: {child}")
            continue
        year = int(name)
        if year <= 0 or name != str(year):
            logger.info(f"Skip non-canonical year directory: {child}")
            continue
        year_roots.append((year, child))
    year_roots.sort()
    logger.info(f"Found input years: {[year for year, _ in year_roots]}")

    tiles = []
    for year, year_root in year_roots:
        if year not in supported:
            logger.info(f"Skip unsupported year directory: {year_root}")
            continue
        for path in sorted(year_root.rglob("*.tif")):
            if not path.is_file() or path.name.endswith(".tmp.tif"):
                continue
            parts = path.relative_to(year_root).parts
            if selected_zones is not None and parts[0] not in selected_zones:
                continue
            tiles.append(path)
    return tiles


def relative_output_path(
    tile_path: Path, input_root: Path, output_root: Path, run_timestamp: str
) -> Path:
    """保留输入年份和完整相对路径，放到训练时间戳目录下。"""
    return output_root / run_timestamp / tile_path.relative_to(input_root)


# 3. 单幅影像入口及其依次调用的辅助函数。
def process_tile(
    tile_path: Path,
    predictor: TabularPredictor,
    target_lulc: int,
    class_codes: dict[str, int],
    output_path: Path,
    dataset_tags: dict[str, str],
    overwrite_existing: bool,
) -> tuple[str, str | None]:
    """返回 (状态,原因)，状态为 written/skipped/failed；成功原因为 None。

    仅在源校验和读写操作所在的局部 try 块捕获影像错误，记录 traceback
    并返回 failed；process_window 必须位于这些捕获块之外，推理异常直传。
    不用异常类型区分业务阶段，不在整幅处理外层捕获所有异常。
    波段描述为 probability_<label> 和 predicted_class；概率 scale=0.0001。
    概率波段 tags 含 class_label、class_code，文件标签含 source_tile_path。
    临时 TIFF 成功后原子发布；空结果跳过，覆盖模式删除旧空结果对应文件。
    finally 清理临时文件；失败保留已有正式输出，清理错误不得遮盖原异常。
    """
    if not overwrite_existing and output_path.exists():
        return "skipped", "output already exists"
    tmp_path = output_path.with_name(f"{output_path.stem}.tmp.tif")
    source = output = None
    has_predictions = False
    try:
        try:
            source = rasterio.open(tile_path)
            validate_source(source)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output = rasterio.open(
                tmp_path, "w", **build_output_profile(source.profile, len(class_codes))
            )
            output.descriptions = (
                *(f"probability_{label}" for label in class_codes),
                "predicted_class",
            )
            output.scales = (1 / PROBABILITY_SCALE_FACTOR,) * len(class_codes) + (1,)
            output.offsets = (0,) * (len(class_codes) + 1)
            output.update_tags(
                **dataset_tags,
                source_tile_path=tile_path.relative_to(INPUT_ROOT).as_posix(),
            )
            for band, (label, code) in enumerate(class_codes.items(), 1):
                output.update_tags(band, class_label=label, class_code=str(code))
        except Exception as exc:
            logger.exception(f"Could not initialize tile {tile_path}")
            return "failed", str(exc)

        for window in read_windows(source.width, source.height):
            try:
                values = source.read(window=window)
                lulc = values[AEF_BAND_COUNT]
                allowed = (SOURCE_NODATA, *MODEL_GROUP_TARGET_LULC.values())
                invalid = np.unique(lulc[~np.isin(lulc, allowed)])
                if invalid.size:
                    raise ValueError(f"invalid LULC values: {invalid.tolist()}")
            except Exception as exc:
                logger.exception(f"Could not read tile {tile_path}")
                return "failed", str(exc)
            # 模型异常必须原样传播，不能进入影像读写的捕获范围。
            result = process_window(
                predictor,
                values[:AEF_BAND_COUNT],
                values[AEF_BAND_COUNT],
                target_lulc,
                class_codes,
                PREDICTION_BATCH_SIZE,
            )
            has_predictions |= bool((result[-1] != OUTPUT_NODATA).any())
            del values
            try:
                output.write(result, window=window)
            except Exception as exc:
                logger.exception(f"Could not write tile {tile_path}")
                return "failed", str(exc)

        try:
            # 完成关闭也属于写入成功条件，关闭失败时不得发布临时文件。
            output.close()
            output = None
            source.close()
            source = None
            if not has_predictions:
                tmp_path.unlink(missing_ok=True)
                if overwrite_existing:
                    output_path.unlink(missing_ok=True)
                return "skipped", "no valid target pixels"
            tmp_path.replace(output_path)
        except Exception as exc:
            logger.exception(f"Could not finalize tile {tile_path}")
            return "failed", str(exc)
        return "written", None
    finally:
        # 清理失败只记录，避免覆盖模型原始异常或此前的读写失败原因。
        for dataset in (output, source):
            if dataset is not None:
                try:
                    dataset.close()
                except Exception:
                    logger.exception(f"Could not close tile resource for {tile_path}")
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            logger.exception(f"Could not remove temporary tile {tmp_path}")


def validate_source(dataset: rasterio.io.DatasetReader) -> None:
    """一次检查源影像波段、dtype、NoData、波段名和必要空间信息。

    LULC 取值在 process_tile 读取各窗口时检查，仅允许目标类别集合和 NoData。
    """
    if dataset.count != AEF_BAND_COUNT + 1 or any(
        dtype != "int8" for dtype in dataset.dtypes
    ):
        raise ValueError("source must contain 65 int8 bands")
    if any(value != SOURCE_NODATA for value in dataset.nodatavals):
        raise ValueError("source nodata must be -128 for every band")
    if dataset.descriptions != (*AEF_BAND_NAMES, LULC_BAND_NAME):
        raise ValueError("source band descriptions must be A00-A63/LULC")
    transform = dataset.transform
    bounds = dataset.bounds
    if (
        dataset.crs is None
        or dataset.width <= 0
        or dataset.height <= 0
        or not np.isfinite(tuple(transform)).all()
        or transform.a * transform.e - transform.b * transform.d == 0
        or bounds.left >= bounds.right
        or bounds.bottom >= bounds.top
    ):
        raise ValueError("invalid source CRS, dimensions, transform or bounds")
    if len(set(dataset.block_shapes)) != 1:
        raise ValueError("source bands must share block layout")


def build_output_profile(source_profile: dict, class_count: int) -> dict:
    """保留源空间信息，沿用原推理模块的分块/ZSTD 设置，count=class_count+1。"""
    return {
        "driver": "GTiff",
        "crs": source_profile["crs"],
        "transform": source_profile["transform"],
        "width": source_profile["width"],
        "height": source_profile["height"],
        "count": class_count + 1,
        "dtype": OUTPUT_DTYPE,
        "nodata": OUTPUT_NODATA,
        "tiled": True,
        "blockxsize": OUTPUT_BLOCK_SIZE,
        "blockysize": OUTPUT_BLOCK_SIZE,
        "compress": "zstd",
        "predictor": 2,
        "BIGTIFF": "IF_SAFER",
    }


def read_windows(width: int, height: int) -> Iterator[Window]:
    """按 READ_WINDOW_SIZE 惰性遍历并截断边界窗口。"""
    for row in range(0, height, READ_WINDOW_SIZE):
        for col in range(0, width, READ_WINDOW_SIZE):
            yield Window(
                col,
                row,
                min(READ_WINDOW_SIZE, width - col),
                min(READ_WINDOW_SIZE, height - row),
            )


# 4. 窗口处理：准备特征、预测、校验概率。
def process_window(
    predictor: TabularPredictor,
    aef_window: np.ndarray,
    lulc_window: np.ndarray,
    target_lulc: int,
    class_codes: dict[str, int],
    batch_size: int,
) -> np.ndarray:
    """准备特征并分批预测，返回 (K+1,H,W) int16 数组。

    每批构造 A00-A63 DataFrame，调用 predict_proba 后交给 validate_probabilities 校验。
    按字典顺序写概率；原始概率 argmax 后映射编码，最后再量化概率。
    不捕获推理异常，未参与预测的像元全部波段填 NoData。
    """
    result = np.full(
        (len(class_codes) + 1, *lulc_window.shape), OUTPUT_NODATA, dtype=OUTPUT_DTYPE
    )
    positions, features = prepare_features(aef_window, lulc_window, target_lulc)
    flat_result = result.reshape(len(class_codes) + 1, -1)
    codes = np.asarray(list(class_codes.values()), dtype=OUTPUT_DTYPE)
    for start in range(0, len(positions), batch_size):
        selected = positions[start : start + batch_size]
        data = pd.DataFrame(
            features[start : start + batch_size], columns=AEF_BAND_NAMES
        )
        prediction = predictor.predict_proba(data, as_multiclass=True)
        probabilities = validate_probabilities(prediction, data.index, class_codes)
        flat_result[-1, selected] = codes[np.argmax(probabilities, axis=1)]
        flat_result[:-1, selected] = (
            np.rint(probabilities * PROBABILITY_SCALE_FACTOR).astype(OUTPUT_DTYPE).T
        )
    return result


def prepare_features(
    aef_window: np.ndarray, lulc_window: np.ndarray, target_lulc: int
) -> tuple[np.ndarray, np.ndarray]:
    """返回有效像元的一维位置和对应的归一化 float64 特征。

    仅保留目标 LULC、全部 AEF 非 NoData、范数有限且非零的像元；
    按 Step12 公式反量化并进行 L2 归一化。
    """
    mask = (lulc_window == target_lulc) & np.all(aef_window != SOURCE_NODATA, axis=0)
    positions = np.flatnonzero(mask)
    raw = aef_window.reshape(AEF_BAND_COUNT, -1)[:, positions].T.astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        features = np.sign(raw) * (raw / AEF_DEQUANTIZATION_SCALE) ** 2
        norms = np.linalg.norm(features, axis=1)
    valid = np.isfinite(norms) & (norms > 0)
    features = features[valid]
    features /= norms[valid, None]
    return positions[valid], features


def validate_probabilities(
    result: pd.DataFrame, index: pd.Index, class_codes: dict[str, int]
) -> np.ndarray:
    """检查概率行列对应关系、有限值、[0,1]及行和，返回 float64 数组。

    绝对容差使用 PROBABILITY_SUM_ATOL，rtol=0；不裁剪或重新归一化。
    失败使用内置 ValueError，直接终止任务，不包装为影像错误。
    """
    if not isinstance(result, pd.DataFrame):
        # 概率契约失败统一使用 ValueError，调用方不依赖第三方返回类型。
        raise ValueError("predict_proba must return a DataFrame")  # noqa: TRY004
    if result.shape != (len(index), len(class_codes)) or not result.index.equals(index):
        raise ValueError("Probability rows or index differ from prediction input")
    if list(result.columns) != list(class_codes):
        raise ValueError("Probability columns must match class_labels in model order")
    probabilities = result.to_numpy(dtype=np.float64)
    if (
        not np.isfinite(probabilities).all()
        or ((probabilities < 0) | (probabilities > 1)).any()
    ):
        raise ValueError("Probabilities must be finite and in [0, 1]")
    if not np.allclose(probabilities.sum(axis=1), 1, atol=PROBABILITY_SUM_ATOL, rtol=0):
        raise ValueError("Probability row sums must equal 1")
    return probabilities


# 5. 顶层编排与程序入口。
def pipeline() -> None:
    """配置校验→日志→年份读取/输入发现→CUDA→模型校验/驻留→串行影像循环。

    日志为 OUTPUT_ROOT/时间戳/log；rasterio.Env 缓存参数由 MB 换算字节。
    模型加载与 persist 各一次；输出映射使用 validate_model 返回的字典。
    统计 written/skipped/failed，影像失败最终汇总为 RuntimeError；
    推理异常记录当前影像及此前失败明细后原样抛出，立即终止。无影像警告正常退出。
    记录最佳模型、GPU、映射、范围和各影像耗时，不限制线程数。
    """
    run_timestamp = validate_startup()
    configure_logging(OUTPUT_ROOT / run_timestamp / "log")
    supported_years = load_supported_years(MODEL_DIR)
    logger.info(
        f"Range: supported_years={supported_years} UTM={UTM_ZONES} group={MODEL_GROUP}"
    )
    tiles = discover_input_tiles(INPUT_ROOT, supported_years, UTM_ZONES)
    if not tiles:
        logger.warning("No input tiles found for supported years")
        return
    gpu_name = validate_cuda()
    logger.info(f"Model: {MODEL_DIR}; GPU: {gpu_name}")
    predictor = TabularPredictor.load(str(MODEL_DIR))
    class_codes = validate_model(predictor)
    predictor.persist(models="best", with_ancestors=True, max_memory=PERSIST_MAX_MEMORY)
    resident_models = predictor.model_names(persisted=True)
    if not resident_models:
        logger.warning(
            "No models are resident in memory after persist(); continuing with disk loading."
        )
    logger.info(f"Best model: {predictor.model_best}; class mapping: {class_codes}")
    dataset_tags = build_dataset_tags(class_codes, MODEL_DIR, TARGET_LEVEL, MODEL_GROUP)
    counts = {"written": 0, "skipped": 0, "failed": 0}
    failures = []
    with rasterio.Env(GDAL_CACHEMAX=GDAL_CACHEMAX_MB * 1024 * 1024):
        for tile in tiles:
            started = time.perf_counter()
            try:
                status, reason = process_tile(
                    tile,
                    predictor,
                    MODEL_GROUP_TARGET_LULC[MODEL_GROUP],
                    class_codes,
                    relative_output_path(tile, INPUT_ROOT, OUTPUT_ROOT, run_timestamp),
                    dataset_tags,
                    OVERWRITE_EXISTING,
                )
            except Exception:
                failure_details = "\n".join(failures) or "[]"
                logger.exception(
                    f"Fatal inference error for tile {tile}; "
                    f"accumulated image failures: {failure_details}; counts: {counts}"
                )
                raise
            counts[status] += 1
            logger.info(
                f"{tile}: {status} ({reason or 'success'}), "
                f"{time.perf_counter() - started:.1f}s"
            )
            if status == "failed":
                failures.append(f"{tile}: {reason}")
    logger.info(f"Prediction summary: {counts}")
    if failures:
        details = "\n".join(failures)
        raise RuntimeError(f"{len(failures)} tile(s) failed:\n{details}")


def main() -> None:
    """记录成功或失败；失败重新抛出，不运行外部脚本。"""
    try:
        pipeline()
    except Exception:
        logger.exception("Prediction failed")
        raise
    logger.info("Prediction completed successfully")


if __name__ == "__main__":
    main()
