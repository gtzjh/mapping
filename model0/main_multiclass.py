"""独立运行两个 model0 多分类模型组的训练与评估。

乔木模型和灌木/草本组合模型分别进行数据清洗、空间切分、CatBoost 代理特征剪枝、GPU 训练和评估。
所有随机过程统一使用种子 42，结果写入 ``results/<target_level>/``。
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Literal

from data_clean import Cleaner
from data_loader import load_multiclass_dataset
from models import run_autogluon
from multiclass_evaluator import MulticlassEvaluator


MODE = "gpu"  # 运行模式

ROOT_DIR = Path(f"results/multiclass/{MODE}")          # 多分类实验的输出根目录。
ROOT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42                                      # 数据切分和模型训练统一使用的随机种子。
TARGET_LEVEL: Literal["species", "genus"] = "genus"    # 多分类任务使用的分类学目标层级。

YEAR = (2024,)                                         # 数据清洗年份；设为 None 时不按年份筛选。
BOUNDING_BOX: dict[str, float | None] = {              # 地理范围，经纬度单位为度。
    "lon_min": -10.000,
    "lon_max": 40.000,
    "lat_min": 35.0000,
    "lat_max": 70.000,
}
MAX_COORDINATE_UNCERTAINTY_IN_METERS = 10              # 可接受的最大坐标不确定性，单位为米。
MINIMUM_CLASS_RECORDS = 3                              # 数据清洗时每个类别所需的最少记录数。
STRICT_LIFEFORM_FILTER = True                          # 是否应用物种生活型与土地覆盖一致性筛选。

Y_NAME = "label"                                       # AutoGluon 使用的标签列。
SPATIAL_GRID_SIZE = 10_000                             # 投影空间网格的边长，单位为米。
SPATIAL_CRS = 3035                                     # 空间切分使用的 EPSG 代码。
SPATIAL_BUFFER_DISTANCE = 100                          # 验证集和测试集网格周围的排除缓冲距离，单位为米。
TRAIN_FOLD_COUNT = 10                                  # Bagging 使用的空间分组数量。
TRAIN_GROUP_COL = "_spatial_fold"                      # 仅用于训练的空间分组列。

EVAL_METRIC = "f1_macro"                               # AutoGluon 模型选择指标。
PRESETS = "extreme_quality"                            # AutoGluon 训练预设。
TIME_LIMIT = None                                      # 每个模型的最长训练时间，单位为秒。
NUM_CPUS = 16                                          # 每次模型拟合可用的 CPU 数量。
NUM_GPUS = 1                                           # 每次模型拟合可用的 GPU 数量。
MEM_LIMIT = 128                                        # AutoGluon 可用的内存上限，单位为 GB。

MODEL_GROUPS = (                                       # 模型组名称及 Cleaner 对应的生活型筛选条件。
    ("tree", "tree"),
    ("shrub_herb", ("shrub", "herb")),
)


_log_file = ROOT_DIR / "log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(_log_file, encoding="utf-8"),
        logging.StreamHandler(),
    ],
    force=True,
)
logger = logging.getLogger(__name__)


'''
def exclude_taxa(
    target_level: Literal["species", "genus"],
) -> tuple[str, ...] | None:
    """从 YAML 加载指定目标层级需要剔除的分类群。"""

    import yaml  # type: ignore[import-untyped]

    config_path = Path(__file__).with_name("exclude_taxon.yaml")
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(f"Exclude taxon config must be a mapping: {config_path}")

    taxa = config.get(target_level)
    if taxa is None:
        return None
    if not isinstance(taxa, list):
        raise ValueError(f"{target_level} in {config_path} must be a list of strings.")

    normalized_taxa: list[str] = []
    for taxon in taxa:
        if not isinstance(taxon, str) or not (normalized_taxon := taxon.strip()):
            raise ValueError(
                f"{target_level} in {config_path} must contain non-empty strings."
            )
        if normalized_taxon not in normalized_taxa:
            normalized_taxa.append(normalized_taxon)
    return tuple(normalized_taxa) or None
'''


def pipeline() -> None:
    """清洗、训练并评估两个多分类模型组。"""
    for group_name, lifeform in MODEL_GROUPS:
        cleaner = Cleaner(target_level=TARGET_LEVEL)
        cleaned_dataset = cleaner.clean(
            year=YEAR,
            bounding_box=BOUNDING_BOX,
            lifeform=lifeform,
            # exclude_taxa=exclude_taxa(TARGET_LEVEL),
            max_coordinate_uncertainty_in_meters=MAX_COORDINATE_UNCERTAINTY_IN_METERS,
            minimum_records=MINIMUM_CLASS_RECORDS,
            strict_lifeform_filter=STRICT_LIFEFORM_FILTER,
        )

        try:
            results_dir = ROOT_DIR / TARGET_LEVEL / group_name
            results_dir.mkdir(parents=True, exist_ok=False)
            dataset_bundle = load_multiclass_dataset(
                dataset=cleaned_dataset,
                target_level=TARGET_LEVEL,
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
            predictor_kwargs = {
                "label": Y_NAME,
                "eval_metric": EVAL_METRIC,
                "sample_weight": "balance_weight",
                "weight_evaluation": False,
                "path": results_dir / "autogluon",
                "positive_class": None,
                "groups": TRAIN_GROUP_COL,
            }
            fit_kwargs = {
                "train_data": train_data_for_fit,
                "presets": PRESETS,
                "num_cpus": NUM_CPUS,
                "num_gpus": NUM_GPUS,
                "memory_limit": MEM_LIMIT,
                "time_limit": TIME_LIMIT,
            }
            predictor = run_autogluon(
                predictor_kwargs,
                fit_kwargs,
                mode=MODE,
                random_state=RANDOM_STATE,
                prue=True,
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
                    prediction_csv_path=results_dir / f"{split_name}_predictions.csv",
                    per_class_csv_path=results_dir
                    / f"{split_name}_per_class_metrics.csv",
                    confusion_matrix_csv_path=results_dir
                    / f"{split_name}_confusion_matrix.csv",
                    top_confusion_pairs_csv_path=results_dir
                    / f"{split_name}_top_confusion_pairs.csv",
                )

        except Exception as exc:
            logger.exception(
                "多分类流程失败：group=%s，seed=%s；将继续处理下一个模型组。错误：%s: %s",
                group_name,
                RANDOM_STATE,
                type(exc).__name__,
                exc,
            )
        else:
            try:
                predictor.save_space()
            except Exception as exc:
                logger.exception(
                    "Predictor 清理失败：group=%s，seed=%s；"
                    "保留已完成的结果并继续处理下一个模型组。错误：%s: %s",
                    group_name,
                    RANDOM_STATE,
                    type(exc).__name__,
                    exc,
                )


def main() -> None:
    """运行处理流程，并在结束后保持主机实例运行。"""

    try:
        pipeline()
    except Exception as exc:
        logger.exception("主流程失败：%s: %s", type(exc).__name__, exc)

    repo_root = Path(__file__).resolve().parent.parent
    subprocess.run(["bash", "./run.sh", "80"], check=True, cwd=repo_root)


if __name__ == "__main__":
    main()
