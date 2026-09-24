"""运行 model0 的数据清洗、空间划分、训练与评估流程。

核心流程：从 ``target_taxon.yaml`` 读取目标分类群，按 tree 和 shrub/herb
两组清洗数据，再逐分类群、逐随机种子训练并汇总评估指标。
参考实现：``data_clean2.py`` 中的直接运行 demo。
输入：``sync/step4_clean/``、``sync/step9_tag_ecoregion/``、``sync/step12_extract/`` 中按年份
命名的 parquet 文件，以及 ``model0/target_taxon.yaml``。
输出：``sync/predictors/<year>-<taxon>-<mode>-seed_<seed>/`` 下的模型，
``results/<year>-<taxon>-<mode>-seed_<seed>/`` 下的预测、图表和单模型日志，以及
``results/<year>-binary-<mode>.log`` 完整运行日志。
可调参数：下方大写常量用于配置清洗、空间划分、训练和阈值优化；``MODE`` 选择 CPU 或 GPU 训练资源。
注意：shrub 与 herb 共用一次清洗结果，目标分类群合并时保持顺序并去重。
"""

import logging
import shutil
import subprocess
from pathlib import Path
from typing import Literal
import yaml

import pandas as pd

from data_clean import Cleaner
from data_loader import load_dataset
from evaluator import Evaluator
from models import run_autogluon
from taxon_config import load_target_taxon


RANDOM_STATES = (42,)  # repeated spatial holdout 使用的随机种子。
TARGET_LEVEL: Literal["species", "genus"] = "genus"  # 目标分类级别

# 数据清洗
YEAR = (2024,)  # 年份筛选；必须配置为连续、非空的正整数年份元组。


BOUNDING_BOX: dict[str, float | None] = {  # 经纬度边界框筛选，None 表示不限制该方向
    "lon_min": -10.000,
    "lon_max": 40.000,
    "lat_min": 35.0000,
    "lat_max": 70.000,
}
MAX_COORDINATE_UNCERTAINTY_IN_METERS = 10  # 最大坐标不确定度（米）
MINIMUM_RECORDS = 3  # 每个类别所需的最少记录数
MINIMUM_TARGET_RECORDS = 200  # 启动单个目标分类群训练所需的最少正样本数
# 是否用物种lifeform与地类对照
# 注意这可能导致50%以上的样本被丢掉
STRICT_LIFEFORM_FILTER = True

# 数据清洗2
# NEGATIVE_SAMPLE_RATIO = None     # 不进行负样本下采样
# EXCLUDE_TARGET_GENUS = False     # 是否保留目标物种同属的全部背景记录

# 数据加载
Y_NAME = "label"  # 标签列名
YEAR_COLUMN = "year"  # 评估日志使用的年份元数据列，不作为模型特征
SPATIAL_GRID_SIZE = 10_000  # 空间划分投影网格边长（单位：米）
SPATIAL_CRS = 3035  # 空间划分投影坐标系
SPATIAL_BUFFER_DISTANCE = 100  # 验证/测试 split 缓冲距离（单位：米）
VALIDATION_SIZE = 0.25  # 初始训练侧划为验证集的比例
TRAIN_FOLD_COUNT = 10  # 训练集空间分组数量
TRAIN_GROUP_COL = "_spatial_fold"  # 训练集空间 fold 分组列

# 模型训练
MODE = "cpu"  # 运行模式；可设为 "cpu" 或 "gpu"。
# 模型、评估产物和完整运行日志的根目录。
MODEL_ROOT = Path("sync/predictors")
RESULTS_ROOT = Path("results")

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
        "memory_limit": 200,
    },
}
if MODE not in MODE_TRAINING_CONFIGS:
    raise ValueError("MODE must be either 'cpu' or 'gpu'.")
MODE_TRAINING_CONFIG = MODE_TRAINING_CONFIGS[MODE]  # 当前运行模式解析后的训练配置。

EVAL_METRIC = "average_precision"
TIME_LIMIT = None

# 二分类任务阈值筛选
THRESHOLD_OPTIMIZED_METRIC = "f1"  # 用来做阈值调优的指标


# 完整运行日志追加写入；单模型日志在每次开始训练前重新创建。
# 年份校验必须先于结果目录、日志文件创建。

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
YEAR_PREFIX = _format_year_range(YEAR)
RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
_log_file = RESULTS_ROOT / f"{YEAR_PREFIX}-binary-{MODE}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(_log_file, mode="a", encoding="utf-8"),
        logging.StreamHandler(),
    ],
    force=True,
)
logger = logging.getLogger(__name__)


def output_name(target_taxon: str, seed: int) -> str:
    """构造二分类模型和结果目录名。"""

    return f"{YEAR_PREFIX}-{target_taxon.replace(' ', '_')}-{MODE}-seed_{seed}"


def reset_run_directories(model_dir: Path, results_dir: Path) -> logging.FileHandler:
    """清空本次模型的精确输出目录并挂载单模型日志。"""

    for output_dir in (model_dir, results_dir):
        if output_dir.is_symlink() or output_dir.is_file():
            output_dir.unlink()
        elif output_dir.exists():
            shutil.rmtree(output_dir)

    model_dir.parent.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(results_dir / "log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(handler)
    return handler


def close_run_log_handler(handler: logging.FileHandler) -> None:
    """关闭并移除当前模型的日志处理器。"""

    root_logger = logging.getLogger()
    root_logger.removeHandler(handler)
    handler.close()


def exclude_taxa(
    target_level: Literal["species", "genus"],
) -> tuple[str, ...] | None:
    """从 YAML 加载指定目标层级需要剔除的分类群。"""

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


def log_metrics_summary(
    *,
    seed_metrics: list[dict[str, float]] | tuple[dict[str, float], ...],
) -> None:
    """Log mean and standard deviation for repeated spatial holdout metrics."""

    if not isinstance(seed_metrics, (list, tuple)):
        raise TypeError("seed_metrics must be a list or tuple of metric dictionaries.")
    for metric_row in seed_metrics:
        if not isinstance(metric_row, dict):
            raise TypeError("seed_metrics entries must be metric dictionaries.")
        if not all(
            isinstance(metric_name, str) and isinstance(metric_value, float)
            for metric_name, metric_value in metric_row.items()
        ):
            raise TypeError(
                "Metric names and values must be str and float, respectively."
            )

    metric_names = tuple(
        dict.fromkeys(
            metric_name for metric_row in seed_metrics for metric_name in metric_row
        )
    )
    summary_lines = ["Metrics summary:"]
    for metric_name in metric_names:
        values = pd.Series(
            [
                metric_row[metric_name]
                for metric_row in seed_metrics
                if metric_name in metric_row
            ],
            dtype="float64",
        )
        mean = values.mean()
        std = values.std()
        std_text = f"{std:.2f}" if pd.notna(std) else "N/A"
        summary_lines.append(f"  {metric_name}: {mean:.2f} ± {std_text}")
    logger.info("\n".join(summary_lines))


def pipeline() -> None:
    target_taxa_by_lifeform = load_target_taxon(TARGET_LEVEL)
    target_groups = (
        ("tree", target_taxa_by_lifeform.get("tree", ())),
        (
            ("shrub", "herb"),
            tuple(
                dict.fromkeys(
                    target_taxa_by_lifeform.get("shrub", ())
                    + target_taxa_by_lifeform.get("herb", ())
                )
            ),
        ),
    )

    for lifeform, target_taxa in target_groups:
        if not target_taxa:
            logger.info(f"Skipping empty target group: lifeform={lifeform}")
            continue

        # 数据清洗
        cleaner = Cleaner(target_level=TARGET_LEVEL)
        cleaned_dataset = cleaner.clean(
            year=YEAR,
            bounding_box=BOUNDING_BOX,
            lifeform=lifeform,
            exclude_taxa=exclude_taxa(TARGET_LEVEL),
            max_coordinate_uncertainty_in_meters=MAX_COORDINATE_UNCERTAINTY_IN_METERS,
            minimum_records=MINIMUM_RECORDS,
            strict_lifeform_filter=STRICT_LIFEFORM_FILTER,
        )

        logger.info(
            "\n".join(
                (
                    "Cleaning config:",
                    f"  Target level:      {TARGET_LEVEL}",
                    f"  Lifeform:          {lifeform}",
                    f"  Year:              {YEAR}",
                    f"  Boundary:          {BOUNDING_BOX}",
                    f"  Max uncertainty:   {MAX_COORDINATE_UNCERTAINTY_IN_METERS}m",
                    f"  Minimum records:   {MINIMUM_RECORDS}",
                    # f"  Negative ratios:   {NEGATIVE_SAMPLE_RATIO}",
                )
            )
        )

        # 逐物种迭代
        for i in target_taxa:
            """
            # 对负样本下采样
            cleaned_dataset = cleaner.sparse(
                target_taxon=i,
                negative_sample_ratio=NEGATIVE_SAMPLE_RATIO,
                exclude_target_genus=EXCLUDE_TARGET_GENUS,
            )
            """

            # 正样本过少时不执行负样本抽样和后续模型训练。
            target_record_count = int((cleaned_dataset[TARGET_LEVEL] == i).sum())
            if target_record_count < MINIMUM_TARGET_RECORDS:
                logger.warning(
                    f"\nSkipping {i} ({TARGET_LEVEL}): {target_record_count} \
                        is less than {MINIMUM_TARGET_RECORDS}\n\n"
                )
                continue

            seed_metrics: list[dict[str, float]] = []

            # 做不同随机种子的分析
            for seed in RANDOM_STATES:
                model_group = (
                    "_".join(lifeform) if isinstance(lifeform, tuple) else lifeform
                )
                run_name = output_name(i, seed)
                model_dir = MODEL_ROOT / run_name
                results_dir = RESULTS_ROOT / run_name
                current_seed_metric: dict[str, float] = {}
                run_log_handler: logging.FileHandler | None = None

                try:
                    # 数据划分
                    dataset_bundle = load_dataset(
                        dataset=cleaned_dataset,
                        target_level=TARGET_LEVEL,
                        target_taxon=i,
                        spatial_grid_size=SPATIAL_GRID_SIZE,
                        spatial_crs=SPATIAL_CRS,
                        spatial_buffer_distance=SPATIAL_BUFFER_DISTANCE,
                        validation_size=VALIDATION_SIZE,
                        train_fold_count=TRAIN_FOLD_COUNT,
                        train_group_col=TRAIN_GROUP_COL,
                        random_state=seed,
                    )
                    train_data = dataset_bundle["train"]
                    val_data = dataset_bundle["val"]
                    test_data = dataset_bundle["test"]

                    logger.info(
                        "\n".join(
                            (
                                "Load config:",
                                f"  Target:           {TARGET_LEVEL}: {i}",
                                f"  Spatial grid:     {SPATIAL_GRID_SIZE}m / EPSG:{SPATIAL_CRS}",
                                f"  Split buffer:     {SPATIAL_BUFFER_DISTANCE}m",
                                f"  Validation size:  {VALIDATION_SIZE}",
                                f"  Train folds:      {TRAIN_FOLD_COUNT}",
                                "Training config:",
                                f"  AutoGluon:        eval_metric: {EVAL_METRIC} / presets: "
                                f"{MODE_TRAINING_CONFIG['presets']}",
                                f"  Time limit:       {TIME_LIMIT}s",
                                f"  CPUs:             {MODE_TRAINING_CONFIG['num_cpus']}",
                                f"  Threshold_metric: {THRESHOLD_OPTIMIZED_METRIC}",
                            )
                        )
                    )

                    # 使用训练集空间 fold 分组训练；验证集仅用于后续阈值校准。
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
                    logger.info("Resetting outputs for %s", run_name)
                    run_log_handler = reset_run_directories(model_dir, results_dir)
                    logger.info(
                        "Starting binary model: target=%s, level=%s, group=%s, seed=%s, mode=%s",
                        i,
                        TARGET_LEVEL,
                        model_group,
                        seed,
                        MODE,
                    )
                    predictor_kwargs = {
                        "label": Y_NAME,
                        "eval_metric": EVAL_METRIC,
                        "sample_weight": "balance_weight",
                        "weight_evaluation": False,
                        "path": model_dir,
                        "positive_class": i,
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
                        random_state=seed,
                        # prue=True,  # CatBoost feature pruning is disabled.
                    )

                    # 使用完整验证集通过 AutoGluon 筛选正类决策阈值
                    decision_threshold = float(
                        predictor.calibrate_decision_threshold(
                            data=val_data,
                            metric=THRESHOLD_OPTIMIZED_METRIC,
                            subsample_size=None,
                            verbose=False,
                        )
                    )
                    predictor.set_decision_threshold(decision_threshold)
                    predictor.save()
                    logger.info(
                        f"Selected decision threshold: {THRESHOLD_OPTIMIZED_METRIC}: "
                        f"{decision_threshold:.6f}"
                    )

                    # 使用筛选后的阈值评估
                    evaluator = Evaluator(
                        predictor=predictor,
                        positive_class=i,
                    )
                    evaluation_datasets = {
                        "train": train_data,
                        "val": val_data,
                        "test": test_data,
                    }
                    for split_name, split_data in evaluation_datasets.items():
                        if split_name not in {"train", "val"} and split_data.empty:
                            logger.warning(
                                f"Skipping empty evaluation split: {split_name}"
                            )
                            continue

                        evaluation_kwargs: dict[str, object] = {
                            "split_name": split_name,
                            "data": split_data,
                            "y_name": Y_NAME,
                            "decision_threshold": decision_threshold,
                            "year_values": cleaned_dataset.loc[
                                split_data.index, YEAR_COLUMN
                            ],
                            "prediction_csv_path": results_dir
                            / f"{split_name}_predictions.csv",
                            "pr_curve_path": results_dir / f"{split_name}_pr_curve.jpg",
                        }

                        result = evaluator.evaluate(**evaluation_kwargs)
                        # Evaluator also returns split metadata and output paths.
                        current_seed_metric.update(
                            {
                                f"{split_name}_{metric_name}": float(metric_value)
                                for metric_name, metric_value in result.items()
                                if type(metric_value) in (int, float)
                            }
                        )

                    seed_metrics.append(current_seed_metric)

                except Exception as exc:
                    logger.exception(
                        f"Pipeline failed for {TARGET_LEVEL}: {i}; "
                        f"skipping to next run. Error: {type(exc).__name__}: {exc}"
                    )
                    continue
                else:
                    # 清理失败向外抛出，由 main() 入口层记录。
                    try:
                        predictor.save_space()
                    except Exception:
                        logger.exception("Predictor cleanup failed for %s", run_name)
                        raise
                finally:
                    if run_log_handler is not None:
                        close_run_log_handler(run_log_handler)

            # 记录汇总结果
            if len(seed_metrics) > 1:
                log_metrics_summary(seed_metrics=seed_metrics)

            logger.info(
                f"----------------------------------------- Finished {str(i)} -----------------------------------------\n\n"
            )


def main() -> None:
    try:
        pipeline()
    except Exception as exc:
        logger.exception(f"main failed: {type(exc).__name__}: {exc}")

    # 实验结束以后，就要启动脚本确保实例在运行，以免被关停
    repo_root = Path(__file__).resolve().parent.parent
    subprocess.run(["bash", "./run.sh", "80"], check=True, cwd=repo_root)


if __name__ == "__main__":
    main()
