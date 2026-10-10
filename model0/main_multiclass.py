"""独立运行 model0 多分类模型组的训练与评估。

1. 流程：按 ``YEAR`` 和 ``MODEL_GROUPS`` 清洗、空间切分、联合训练并逐年评估；
   年份无需连续，任务按顺序去重；``MODE`` 选择 CPU/GPU，随机种子为 42。
2. 标签：按 ``TARGET_LEVEL`` 应用 ``exclude_taxon.yaml`` 和 ``target_taxon.yaml``；
   目标各自一类，其余为 ``background``。
3. 输出：每轮独立保存至 ``sync/predictors/YYYYMMDD_HHMMSS_ffffff/``（北京时间）；
   ``log`` 记录配置和过程，``autogluon/`` 保存模型，评估 CSV 放根目录，重名不覆盖。
4. 评估：训练/测试集输出整体、逐年及逐类别指标和预测；OA 为准确率，其余汇总指标
   对全部类别宏平均；空年份指标留空，年份不作为特征。
5. 异常：失败保留日志并继续后续任务；最终执行 ``bash ./run.sh 80``。
"""

from __future__ import annotations

import logging
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from data_clean import Cleaner
from data_loader import load_multiclass_dataset
from models import run_autogluon
from multiclass_evaluator import MulticlassEvaluator
from taxon_config import load_exclude_taxon, load_target_taxon

RANDOM_STATE = 42  # 数据切分和模型训练统一使用的随机种子。
TARGET_LEVEL: Literal["species", "genus"] = "genus"  # 多分类任务使用的分类学目标层级。

# 数据清洗
# 年份任务序列：每项为单年正整数或非空正整数元组，按顺序独立训练，年份无需连续。
YEAR = (
    (2020, 2021, 2022, 2023, 2024),
    (2022, 2023, 2024),
    2024,
)
# 地理范围，经纬度单位为度。
BOUNDING_BOX: dict[str, float | None] = {
    "lon_min": -10.000,
    "lon_max": 40.000,
    "lat_min": 35.0000,
    "lat_max": 70.000,
}
MAX_COORDINATE_UNCERTAINTY_IN_METERS = 10  # 可接受的最大坐标不确定性，单位为米。
MINIMUM_CLASS_RECORDS = 3  # 数据清洗时每个类别所需的最少记录数。
STRICT_LIFEFORM_FILTER = True  # 是否应用物种生活型与土地覆盖一致性筛选。

# 数据加载
Y_NAME = "label"  # AutoGluon 使用的标签列。
SPATIAL_GRID_SIZE = 10_000  # 投影空间网格的边长，单位为米。
SPATIAL_CRS = 3035  # 空间切分使用的 EPSG 代码。
SPATIAL_BUFFER_DISTANCE = 100  # 验证集和测试集网格周围的排除缓冲距离，单位为米。
TRAIN_FOLD_COUNT = 10  # Bagging 使用的空间分组数量。
TRAIN_GROUP_COL = "_spatial_fold"  # 仅用于训练的空间分组列。

# 训练
MODE = "gpu"  # 运行模式；可设为 "cpu" 或 "gpu"。
MODE_TRAINING_CONFIGS = {  # 各运行模式的 AutoGluon 训练资源与预设。
    "gpu": {
        "presets": "extreme_quality",
        "num_cpus": 16,
        "num_gpus": 1,
        "memory_limit": 128,
    },
    "cpu": {
        "presets": "best_quality_v150",
        "num_cpus": 100,
        "num_gpus": 0,
        "memory_limit": 300,
    },
}
if MODE not in MODE_TRAINING_CONFIGS:
    raise ValueError("MODE must be either 'cpu' or 'gpu'.")
MODE_TRAINING_CONFIG = MODE_TRAINING_CONFIGS[MODE]  # 当前运行模式解析后的训练配置。

# 模型、评估产物和完整运行日志的根目录。
MODEL_ROOT = Path("sync/predictors")
RUN_TIMEZONE = timezone(timedelta(hours=8))  # 每轮目录和日志统一使用北京时间。
RUN_TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S_%f"  # 每轮开始时间，精确到微秒。
RUN_LOG_FILENAME = "log"  # 每轮日志文件名，不带扩展名。
AUTOGLUON_DIRECTORY = "autogluon"  # 本轮预测器和配套文件的子目录。

EVAL_METRIC = "f1_macro"  # AutoGluon 模型选择指标。
TIME_LIMIT = None  # 单次 AutoGluon fit 的近似总时长上限，单位为秒。

# 分组
MODEL_GROUPS = (  # 模型组名称及 Cleaner 对应的生活型筛选条件。
    ("tree", "tree"),
    # ("shrub_herb", ("shrub", "herb")),
)


def _group_target_taxa(
    lifeform: str | tuple[str, ...],
    target_taxa_by_lifeform: dict[str, tuple[str, ...]],
) -> tuple[str, ...]:
    """按模型组生活型合并 target_taxon.yaml 中的目标清单，保持顺序并去重。

    ``"tree"`` 读取 ``tree`` 键；``("shrub", "herb")`` 依次读取 ``shrub`` 和 ``herb``；
    缺失的键视为空清单。
    """
    lifeforms = (lifeform,) if isinstance(lifeform, str) else lifeform
    merged = ()
    for key in lifeforms:
        merged += target_taxa_by_lifeform.get(key, ())
    return tuple(dict.fromkeys(merged))


logger = logging.getLogger(__name__)


def _log_formatter() -> logging.Formatter:
    """使用标准 Formatter 的 converter 接口统一北京时间，无需自定义类。"""
    formatter = logging.Formatter("{asctime} {levelname} {message}", style="{")
    formatter.converter = lambda timestamp: datetime.fromtimestamp(
        timestamp, RUN_TIMEZONE
    ).timetuple()
    return formatter


def pipeline(years: tuple[int, ...]) -> None:
    """对年份任务清洗、训练并评估配置的多分类模型组。"""
    for group_name, lifeform in MODEL_GROUPS:
        root_logger = logging.getLogger()
        autogluon_logger = logging.getLogger("autogluon")
        handler = None
        try:
            run_dir = MODEL_ROOT / datetime.now(RUN_TIMEZONE).strftime(
                RUN_TIMESTAMP_FORMAT
            )
            run_dir.mkdir(parents=True, exist_ok=False)
            handler = logging.FileHandler(run_dir / RUN_LOG_FILENAME, encoding="utf-8")
            handler.setFormatter(_log_formatter())
            root_logger.addHandler(handler)
            # AutoGluon keeps its own console handler and normally stops propagation.
            if not autogluon_logger.propagate:
                autogluon_logger.addHandler(handler)
            logger.info(
                f"Starting multiclass model: years={years}, group={group_name}, lifeform={lifeform}, "
                f"level={TARGET_LEVEL}, seed={RANDOM_STATE}, mode={MODE}"
            )
            target_taxa = _group_target_taxa(lifeform, load_target_taxon(TARGET_LEVEL))
            exclude_taxa = load_exclude_taxon(TARGET_LEVEL)
            run_config = {
                "bounding_box": BOUNDING_BOX,
                "max_coordinate_uncertainty_in_meters": MAX_COORDINATE_UNCERTAINTY_IN_METERS,
                "minimum_records": MINIMUM_CLASS_RECORDS,
                "strict_lifeform_filter": STRICT_LIFEFORM_FILTER,
                "target_taxa": target_taxa,
                "exclude_taxa": exclude_taxa,
                "spatial_grid_size": SPATIAL_GRID_SIZE,
                "spatial_crs": SPATIAL_CRS,
                "spatial_buffer_distance": SPATIAL_BUFFER_DISTANCE,
                "train_fold_count": TRAIN_FOLD_COUNT,
                "train_group_col": TRAIN_GROUP_COL,
                "training": MODE_TRAINING_CONFIG,
                "time_limit": TIME_LIMIT,
                "output": run_dir,
            }
            predictor_kwargs = {
                "label": Y_NAME,
                "eval_metric": EVAL_METRIC,
                "sample_weight": "balance_weight",
                "path": run_dir / AUTOGLUON_DIRECTORY,
                "groups": TRAIN_GROUP_COL,
            }
            logger.info(
                f"Run configuration: {run_config}, predictor: {predictor_kwargs}"
            )
            cleaner = Cleaner(target_level=TARGET_LEVEL)
            cleaned_dataset = cleaner.clean(
                year=years,
                bounding_box=BOUNDING_BOX,
                lifeform=lifeform,
                exclude_taxa=exclude_taxa,
                max_coordinate_uncertainty_in_meters=MAX_COORDINATE_UNCERTAINTY_IN_METERS,
                minimum_records=MINIMUM_CLASS_RECORDS,
                strict_lifeform_filter=STRICT_LIFEFORM_FILTER,
            )

            dataset_bundle = load_multiclass_dataset(
                dataset=cleaned_dataset,
                target_level=TARGET_LEVEL,
                target_taxa=target_taxa,
                spatial_grid_size=SPATIAL_GRID_SIZE,
                spatial_crs=SPATIAL_CRS,
                spatial_buffer_distance=SPATIAL_BUFFER_DISTANCE,
                train_fold_count=TRAIN_FOLD_COUNT,
                train_group_col=TRAIN_GROUP_COL,
                random_state=RANDOM_STATE,
            )
            train_data = dataset_bundle["train"]
            test_data = dataset_bundle["test"]

            fit_kwargs = {
                "train_data": train_data,
                **MODE_TRAINING_CONFIG,
                "time_limit": TIME_LIMIT,
            }
            predictor = run_autogluon(
                predictor_kwargs,
                fit_kwargs,
                mode=MODE,
                random_state=RANDOM_STATE,
            )
            evaluator = MulticlassEvaluator(predictor=predictor)
            evaluation_datasets = {
                "train": train_data,
                "test": test_data,
            }
            for split_name, split_data in evaluation_datasets.items():
                evaluator.evaluate(
                    split_name=split_name,
                    data=split_data,
                    y_name=Y_NAME,
                    year_values=cleaned_dataset.loc[split_data.index, "year"],
                    evaluation_years=years,
                    metrics_csv_path=run_dir / f"{split_name}_metrics.csv",
                    prediction_csv_path=run_dir / f"{split_name}_predictions.csv",
                    per_class_csv_path=run_dir / f"{split_name}_per_class_metrics.csv",
                    confusion_matrix_csv_path=run_dir
                    / f"{split_name}_confusion_matrix.csv",
                    top_confusion_pairs_csv_path=run_dir
                    / f"{split_name}_top_confusion_pairs.csv",
                )

            predictor.save_space()

            logger.info(
                f"Run completed: years={years}, group={group_name}, seed={RANDOM_STATE}, output={run_dir}"
            )
        except Exception:
            logger.exception(
                f"Run failed: years={years}, group={group_name}, seed={RANDOM_STATE}"
            )
        finally:
            if handler is not None:
                root_logger.removeHandler(handler)
                autogluon_logger.removeHandler(handler)
                handler.close()


def main() -> None:
    """运行处理流程，并在结束后保持主机实例运行。"""

    # 先校验全部年份任务，再按配置顺序去重执行。
    try:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(_log_formatter())
        logging.basicConfig(
            level=logging.INFO,
            handlers=[console_handler],
            force=True,
        )
        normalized = []
        for year in YEAR:
            years = (year,) if type(year) is int else year
            if (
                not isinstance(years, tuple)
                or not years
                or any(type(value) is not int or value <= 0 for value in years)
            ):
                raise ValueError(
                    "Each YEAR task must be a positive integer or a non-empty tuple of positive integers."
                )
            normalized.append(years)
        tasks = tuple(dict.fromkeys(normalized))
        for years in tasks:
            pipeline(years)
    finally:
        # 实验结束以后，就要启动脚本确保实例在运行，以免被关停
        repo_root = Path(__file__).resolve().parent.parent
        subprocess.run(["bash", "./run.sh", "80"], check=True, cwd=repo_root)


if __name__ == "__main__":
    main()
