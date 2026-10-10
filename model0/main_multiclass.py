"""独立运行 model0 多分类模型组的训练与评估。

按 ``YEAR`` 配置的单年或连续多年任务依次独立运行；每个任务内，``MODEL_GROUPS`` 中的
各模型组分别进行数据清洗、空间切分、按运行模式训练和评估。
清洗时按 ``TARGET_LEVEL`` 剔除 ``model0/exclude_taxon.yaml`` 中列出的分类；标签按
``model0/target_taxon.yaml`` 中该组生活型的目标清单生成，目标各自一类，其余合并为 ``background``。
所有随机过程统一使用种子 42；通过 ``MODE`` 选择 CPU 或 GPU 训练资源。模型和评估产物
写入 ``sync/predictors/<年份范围>-<model_group>-<mode>-seed_<seed>/``，整次运行的日志追加写入
``sync/predictors/<全部任务年份范围>-multiclass-<mode>.log``。
训练集和测试集各输出整体及逐年指标表、逐类别指标表，以及带原始 id 和年份的预测表；
整体及逐年汇总表中，OA 为准确率，AP、recall、precision 和 F1 均按模型全部类别
（含 background）等权宏平均；逐类别表保留各类别的指标。
逐年评估覆盖当前任务的全部年份，空年份保留行且指标留空；年份仅作评估元数据，不作为特征。
注意：任务按配置顺序去重执行；某任务或模型组失败后继续后续运行，
全部任务结束后运行 ``bash ./run.sh 80``。
"""

from __future__ import annotations

import logging
import shutil
import subprocess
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
# 年份任务序列：每项为单年整数或连续年份元组，按顺序独立训练；全部任务年份并集须连续。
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


def _format_year_range(years: object) -> str:
    """校验年份元组并返回单年或连续年份范围名称。"""

    if (
        not isinstance(years, tuple)
        or not years
        or any(type(year) is not int or year <= 0 for year in years)
    ):
        raise ValueError("YEAR must be a non-empty tuple of positive integers.")

    unique_years = sorted(set(years))
    if any(
        current != previous + 1
        for previous, current in zip(unique_years, unique_years[1:])
    ):
        raise ValueError("YEAR must contain a continuous range of years.")

    first_year, last_year = unique_years[0], unique_years[-1]
    if first_year == last_year:
        return f"{first_year:04d}"
    return f"{first_year:04d}-{last_year:04d}"


logger = logging.getLogger(__name__)


def pipeline(year: int | tuple[int, ...]) -> None:
    """对单年或连续多年任务清洗、训练并评估两个多分类模型组。"""
    # 将单年任务转为元组，复用 _format_year_range 校验及生成输出名称。
    years = (year,) if type(year) is int else year
    year_name = _format_year_range(years)
    target_taxa_by_lifeform = load_target_taxon(TARGET_LEVEL)
    for group_name, lifeform in MODEL_GROUPS:
        target_taxa = _group_target_taxa(lifeform, target_taxa_by_lifeform)
        cleaner = Cleaner(target_level=TARGET_LEVEL)
        cleaned_dataset = cleaner.clean(
            year=years,
            bounding_box=BOUNDING_BOX,
            lifeform=lifeform,
            exclude_taxa=load_exclude_taxon(TARGET_LEVEL),
            max_coordinate_uncertainty_in_meters=MAX_COORDINATE_UNCERTAINTY_IN_METERS,
            minimum_records=MINIMUM_CLASS_RECORDS,
            strict_lifeform_filter=STRICT_LIFEFORM_FILTER,
        )

        run_name = f"{year_name}-{group_name}-{MODE}-seed_{RANDOM_STATE}"
        model_dir = MODEL_ROOT / run_name

        try:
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

            if TRAIN_GROUP_COL not in train_data.columns:
                raise ValueError(
                    f"Training data must contain group column {TRAIN_GROUP_COL!r}."
                )
            train_columns = [
                column
                for column in train_data.columns
                if column not in {Y_NAME, TRAIN_GROUP_COL}
            ]
            train_data_for_fit = train_data[
                [*train_columns, TRAIN_GROUP_COL, Y_NAME]
            ].copy()

            logger.info(f"Resetting outputs for {run_name}")

            # 清空并重建本次运行的模型目录，避免旧模型和结果与新产物混杂。
            if model_dir.is_symlink() or model_dir.is_file():
                model_dir.unlink()
            elif model_dir.exists():
                shutil.rmtree(model_dir)
            model_dir.mkdir(parents=True, exist_ok=True)

            logger.info(
                f"Starting multiclass model: year={year_name}, group={group_name}, level={TARGET_LEVEL}, seed={RANDOM_STATE}, mode={MODE}"
            )
            predictor_kwargs = {
                "label": Y_NAME,
                "eval_metric": EVAL_METRIC,
                "sample_weight": "balance_weight",
                "weight_evaluation": False,
                "path": model_dir,
                "positive_class": None,
                "groups": TRAIN_GROUP_COL,
            }
            fit_kwargs = {
                "train_data": train_data_for_fit,
                **MODE_TRAINING_CONFIG,
                "time_limit": TIME_LIMIT,
            }
            predictor = run_autogluon(
                predictor_kwargs,
                fit_kwargs,
                mode=MODE,
                random_state=RANDOM_STATE,
                # prue=True,  # CatBoost feature pruning is disabled.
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
                    evaluation_years=tuple(sorted(set(years))),
                    metrics_csv_path=model_dir / f"{split_name}_metrics.csv",
                    prediction_csv_path=model_dir / f"{split_name}_predictions.csv",
                    per_class_csv_path=model_dir
                    / f"{split_name}_per_class_metrics.csv",
                    confusion_matrix_csv_path=model_dir
                    / f"{split_name}_confusion_matrix.csv",
                    top_confusion_pairs_csv_path=model_dir
                    / f"{split_name}_top_confusion_pairs.csv",
                )

            predictor.save_space()

        except Exception:
            logger.exception(
                f"Run failed: year={year_name}, group={group_name}, seed={RANDOM_STATE}"
            )


def main() -> None:
    """运行处理流程，并在结束后保持主机实例运行。"""

    # YEAR 外层为任务序列；校验每个任务后汇总年份命名日志，按配置顺序去重执行。
    try:
        MODEL_ROOT.mkdir(parents=True, exist_ok=True)
        if not isinstance(YEAR, tuple) or not YEAR:
            raise ValueError("YEAR must be a non-empty tuple of year tasks.")
        all_years = []
        for year in YEAR:
            years = (year,) if type(year) is int else year
            _format_year_range(years)
            all_years.extend(years)
        log_path = (
            MODEL_ROOT / f"{_format_year_range(tuple(all_years))}-multiclass-{MODE}.log"
        )
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s",
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(log_path, mode="a", encoding="utf-8"),
            ],
            force=True,  # 依赖模块导入时已挂载 handler，需要替换
        )
        # 某任务失败只记录，继续下一任务。
        for year in dict.fromkeys(YEAR):
            try:
                pipeline(year)
            except Exception:
                logger.exception(f"Annual multiclass pipeline failed: year={year}")
    finally:
        # 实验结束以后，就要启动脚本确保实例在运行，以免被关停
        repo_root = Path(__file__).resolve().parent.parent
        subprocess.run(["bash", "./run.sh", "80"], check=True, cwd=repo_root)


if __name__ == "__main__":
    main()
