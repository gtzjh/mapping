import logging
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import pandas as pd

from data_clean import data_clean
from data_loader import load_dataset
from evaluator import Evaluator  # noqa: F401
from models import run_autogluon  # noqa: F401
from taxon_config import load_target_species_by_lifeform, load_target_taxon


# 本轮训练的结果目录
ROOT_DIR = Path("results/")
ROOT_DIR.mkdir(parents=True, exist_ok=True)

# Public variables
RANDOM_STATES = (42,)                 # repeated spatial holdout 使用的随机种子。
TARGET_LEVEL: Literal["species", "genus", "family"] = "species"  # 目标分类级别："species" / "genus" / "family"

# For data_clean
DATASET_PATH = Path("sync/step7_after_GEE/")  # 训练数据目录，需包含 parquet 文件
YEAR = (2024,)                               # 年份筛选，None 表示不限制
CONTINENT = ("Europe",)                      # 大洲筛选，None 表示不限制
NEGATIVE_SAMPLE_RATIO = 3                   # 不同属负样本被下采样到正样本的多少倍
BOUNDING_BOX: dict[str, float | None] = {    # 经纬度边界框筛选，None 表示不限制该方向
    "lon_min": -10.000,
    "lon_max": 50.000,
    "lat_min": 35.0000,
    "lat_max": 70.000,
}

# For data_loader
Y_NAME = "label"                             # 标签列名
SPATIAL_GRID_SIZE = 10_000                   # 空间划分投影网格边长（单位：米）
SPATIAL_CRS = 3035                           # 空间划分投影坐标系
SPATIAL_BUFFER_DISTANCE = 500                # 验证/测试 split 缓冲距离（单位：米）
VALIDATION_SIZE = 0.25                       # 初始训练侧划为验证集的比例
TRAIN_FOLD_COUNT = 10                        # AutoGluon 空间分组 bagging fold 数量
TRAIN_GROUP_COL = "_spatial_fold"            # 训练集空间 fold 分组列

# For model training
PROBLEM_TYPE = "binary"                      # AutoGluon 训练任务类型
EVAL_METRIC = "average_precision"            # AutoGluon 调参与模型选择指标
PRESETS = "best_quality_v150"                # AutoGluon 训练预设
TIME_LIMIT = 3600 * 24                       # AutoGluon 最大训练时间（秒）
NUM_CPUS = 100                               # AutoGluon 可使用的 CPU 数量

# For threshold
THRESHOLD_OPTIMIZED_METRIC = "f1"            # 用来做阈值调优的指标


# 创建日志
_log_file = ROOT_DIR / "log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(_log_file, encoding="utf-8"), logging.StreamHandler()],
    force=True,
)
logger = logging.getLogger(__name__)


def write_metrics_summary(
    *,
    taxon: str,
    seed_metrics: list[dict[str, object]],
    failed_seeds: Sequence[int],
    output_path: Path,
) -> None:
    """Write one wide summary row for a taxon's repeated spatial holdout runs."""

    _SUMMARY_METRICS = ("f1", "precision", "recall", "average_precision")
    summary_splits = tuple(
        dict.fromkeys(str(metric_row["split"]) for metric_row in seed_metrics)
    )

    successful_seeds = {int(metric_row["seed"]) for metric_row in seed_metrics}
    summary_row: dict[str, object] = {
        "taxon": taxon,
        "n_success": len(successful_seeds),
        "n_failed": len(failed_seeds),
        "failed_seeds": ",".join(str(seed) for seed in failed_seeds)
        if failed_seeds
        else None,
    }
    for split in summary_splits:
        split_rows = [
            metric_row for metric_row in seed_metrics if metric_row["split"] == split
        ]
        for metric in _SUMMARY_METRICS:
            values = pd.Series(
                [float(metric_row[metric]) for metric_row in split_rows],
                dtype="float64",
            )
            summary_row[f"{split}_{metric}_mean"] = values.mean()
            summary_row[f"{split}_{metric}_std"] = values.std()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summary_row]).to_csv(output_path, index=False)


def iter_target_groups() -> tuple[tuple[str | None, tuple[str, ...]], ...]:
    """Return target taxa grouped by lifeform for species, or one flat group otherwise."""

    if TARGET_LEVEL == "species":
        return tuple(load_target_species_by_lifeform().items())
    return ((None, load_target_taxon(TARGET_LEVEL)),)


def pipeline() -> None:
    # 加载要处理的分类群，并按 lifeform 共享清洗后的数据。
    for lifeform, target_taxa in iter_target_groups():
        if not target_taxa:
            logger.info(f"Skipping empty target group: lifeform={lifeform}")
            continue

        cleaned_dataset = data_clean(
            dataset_path=DATASET_PATH,
            year=YEAR,
            continent=CONTINENT,
            bounding_box=BOUNDING_BOX,
            target_level=TARGET_LEVEL,
            target_taxon=target_taxa,
            lifeform=lifeform,
            negative_sample_ratio=NEGATIVE_SAMPLE_RATIO,
        )

        for i in target_taxa:
            if lifeform is None:
                taxon_results_dir = ROOT_DIR / str(i.replace(" ", "_"))
            else:
                taxon_results_dir = ROOT_DIR / str(lifeform) / str(i.replace(" ", "_"))
            seed_metrics: list[dict[str, object]] = []  # noqa: F841
            failed_seeds: list[int] = []

            for seed in RANDOM_STATES:
                results_dir = taxon_results_dir / f"seed_{seed}"
                results_dir.mkdir(parents=True, exist_ok=True)
                current_seed_metrics: list[dict[str, object]] = []  # noqa: F841

                try:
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
                    train_data = dataset_bundle["train"]  # noqa: F841
                    val_data = dataset_bundle["val"]  # noqa: F841
                    test_datasets = dataset_bundle["test"]

                    # 先检查测试集有多少条正样本。如果少于50条就跳过
                    test_positive_counts = {
                        split_name: int((split_data[Y_NAME] == i).sum())
                        for split_name, split_data in test_datasets.items()
                    }
                    low_positive_splits = {
                        split_name: count
                        for split_name, count in test_positive_counts.items()
                        if count < 50
                    }
                    if low_positive_splits:
                        logger.warning(
                            f"Skipping {TARGET_LEVEL}: {i}, lifeform {lifeform}, seed {seed}; "
                            f"test positive counts below 50: {low_positive_splits}"
                        )
                        continue

                    logger.info(
                        "\n".join(
                            (
                                "Training config:",
                                f"  Target:           {TARGET_LEVEL}: {i}",
                                f"  Lifeform:         {lifeform}",
                                f"  Year:             {YEAR}",
                                f"  Continent:        {CONTINENT}",
                                f"  Boundary:         {BOUNDING_BOX}",
                                f"  Spatial grid:     {SPATIAL_GRID_SIZE}m / EPSG:{SPATIAL_CRS}",
                                f"  Split buffer:     {SPATIAL_BUFFER_DISTANCE}m",
                                f"  Validation size:  {VALIDATION_SIZE}",
                                f"  Train folds:      {TRAIN_FOLD_COUNT}",
                                f"  Negative_ratio:   {NEGATIVE_SAMPLE_RATIO}",
                                f"  Random_state:     {seed}",
                                f"  AutoGluon:        problem_type: {PROBLEM_TYPE} / eval_metric: {EVAL_METRIC} / presets: {PRESETS}",
                                f"  Time limit:       {TIME_LIMIT}s",
                                f"  CPUs:             {NUM_CPUS}",
                                f"  Threshold_metric: {THRESHOLD_OPTIMIZED_METRIC}",
                            )
                        )
                    )

                    '''
                    # 使用训练集空间 fold 分组训练；验证集仅用于后续阈值校准。
                    predictor = run_autogluon(
                        train_data=train_data,
                        results_dir=results_dir,
                        y_name=Y_NAME,
                        group=TRAIN_GROUP_COL,
                        positive_class=i,
                        problem_type=PROBLEM_TYPE,
                        eval_metric=EVAL_METRIC,
                        presets=PRESETS,
                        time_limit=TIME_LIMIT,
                        num_cpus=NUM_CPUS,
                        num_bag_folds=TRAIN_FOLD_COUNT,
                        random_state=seed,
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
                        **test_datasets,
                    }
                    for split_name, split_data in evaluation_datasets.items():
                        if split_name not in {"train", "val"} and split_data.empty:
                            logger.warning(
                                f"Skipping empty evaluation split: {split_name}"
                            )
                            continue

                        result = evaluator.evaluate(
                            split_name=split_name,
                            data=split_data,
                            y_name=Y_NAME,
                            decision_threshold=decision_threshold,
                            prediction_csv_path=results_dir / f"{split_name}_predictions.csv",
                            pr_curve_path=results_dir / f"{split_name}_pr_curve.jpg",
                            confusion_matrix_path=results_dir / f"{split_name}_confusion_matrix.jpg",
                        )
                        current_seed_metrics.append(
                            {
                                "seed": seed,
                                "split": split_name,
                                "f1": result.f1,
                                "precision": result.precision,
                                "recall": result.recall,
                                "average_precision": result.average_precision,
                            }
                        )

                    seed_metrics.extend(current_seed_metrics)
                    '''

                except Exception as exc:
                    failed_seeds.append(seed)
                    logger.exception(
                        f"Pipeline failed for {TARGET_LEVEL}: {i}, seed {seed}; "
                        f"skipping to next seed. Error: {type(exc).__name__}: {exc}"
                    )
                    continue

                # 清除多余的文件释放空间；清理失败向外抛出，由 main() 入口层记录。
                # predictor.save_space()

            '''
            # 写入汇总结果
            write_metrics_summary(
                taxon=i,
                seed_metrics=seed_metrics,
                failed_seeds=failed_seeds,
                output_path=taxon_results_dir / "metrics_summary.csv",
            )
            '''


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
