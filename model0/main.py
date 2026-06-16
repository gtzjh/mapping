import logging
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import pandas as pd

from data_loader import load_dataset
from evaluator import Evaluator
from models import run_autogluon
from taxon_config import load_target_taxon


# 本轮训练的结果目录
ROOT_DIR = Path("Results/")
ROOT_DIR.mkdir(parents=True, exist_ok=True)

# 目标分类级别："species" / "genus" / "family"
TARGET_LEVEL: Literal["species", "genus", "family"] = "species"
DATASET_PATH = Path("sync/GBIF_after_GEE/")  # 训练数据目录，需包含 parquet 文件
YEAR = (2024,)                               # 年份筛选，None 表示不限制
CONTINENT = ("Europe",)                      # 大洲筛选，None 表示不限制
Y_NAME = "label"                             # 标签列名
SPATIAL_GRID_SIZE = 10_000                   # 空间划分投影网格边长（单位：米）
SPATIAL_CRS = 3035                           # 空间划分投影坐标系
SPATIAL_BUFFER_DISTANCE = 1_000              # 验证/测试 split 缓冲距离（单位：米）
VALIDATION_SIZE = 0.125                      # 初始训练侧划为验证集的比例
TRAIN_FOLD_COUNT = 5                         # AutoGluon 空间分组 bagging fold 数量
TRAIN_GROUP_COL = "_spatial_fold"            # 训练集空间 fold 分组列
BOUNDING_BOX: dict[str, float | None] = {    # 经纬度边界框筛选，None 表示不限制该方向
    "lon_min": -10.000,
    "lon_max": 50.000,
    "lat_min": 35.0000,
    "lat_max": 70.000,
}
NAGATIVE_SAMPLE_RATIO = 10                   # 不同科负样本被下采样到正样本的多少倍

PROBLEM_TYPE = "binary"                      # AutoGluon 训练任务类型
EVAL_METRIC = "average_precision"            # AutoGluon 调参与模型选择指标
PRESETS = "best_quality_v150"                # AutoGluon 训练预设
TIME_LIMIT = 3600 * 24                       # AutoGluon 最大训练时间（秒）
NUM_CPUS = 100                               # AutoGluon 可使用的 CPU 数量

THRESHOLD_OPTIMIZED_METRIC = "f1"            # 用来做阈值调优的指标
RANDOM_STATES = (42,)                        # repeated spatial holdout 使用的随机种子。
SUMMARY_METRICS = ("f1", "precision", "recall", "average_precision")
SUMMARY_SPLITS = ("train", "validation", "test")

# 创建日志
_log_file = ROOT_DIR / "log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(_log_file, encoding="utf-8"), logging.StreamHandler()],
    force=True,
)
logger = logging.getLogger(__name__)


def _seed_results_dir(taxon_results_dir: Path, seed: int) -> Path:
    """Return the per-seed output directory without zero-padding."""
    return taxon_results_dir / f"seed_{seed}"


def _failed_seeds_value(failed_seeds: Sequence[int]) -> str | None:
    """Return a compact CSV cell value for failed seed IDs."""
    if not failed_seeds:
        return None
    return ",".join(str(seed) for seed in failed_seeds)


def _write_metrics_summary(
    *,
    taxon: str,
    seed_metrics: list[dict[str, object]],
    failed_seeds: Sequence[int],
    output_path: Path,
) -> None:
    """Write one wide summary row for a taxon's repeated spatial holdout runs."""
    successful_seeds = {int(metric_row["seed"]) for metric_row in seed_metrics}
    summary_row: dict[str, object] = {
        "taxon": taxon,
        "n_success": len(successful_seeds),
        "n_failed": len(failed_seeds),
        "failed_seeds": _failed_seeds_value(failed_seeds),
    }
    for split in SUMMARY_SPLITS:
        split_rows = [
            metric_row for metric_row in seed_metrics if metric_row["split"] == split
        ]
        for metric in SUMMARY_METRICS:
            values = pd.Series(
                [float(metric_row[metric]) for metric_row in split_rows],
                dtype="float64",
            )
            summary_row[f"{split}_{metric}_mean"] = values.mean()
            summary_row[f"{split}_{metric}_std"] = values.std()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summary_row]).to_csv(output_path, index=False)


def pipeline() -> None:
    for i in load_target_taxon(TARGET_LEVEL):
        logger.info(f"============================================ Start: {str(i)} ============================================")
        taxon_results_dir = ROOT_DIR / str(i.replace(" ", "_"))
        seed_metrics: list[dict[str, object]] = []
        failed_seeds: list[int] = []

        for seed in RANDOM_STATES:
            results_dir = _seed_results_dir(taxon_results_dir, seed)
            results_dir.mkdir(parents=True, exist_ok=True)
            current_seed_metrics: list[dict[str, object]] = []

            try:
                (
                    train_data,
                    val_data,
                    test_data,
                ) = load_dataset(
                    dataset_path=DATASET_PATH,
                    year=YEAR,
                    continent=CONTINENT,
                    bounding_box=BOUNDING_BOX,
                    target_level=TARGET_LEVEL,
                    target_taxon=i,
                    spatial_grid_size=SPATIAL_GRID_SIZE,
                    spatial_crs=SPATIAL_CRS,
                    spatial_buffer_distance=SPATIAL_BUFFER_DISTANCE,
                    validation_size=VALIDATION_SIZE,
                    train_fold_count=TRAIN_FOLD_COUNT,
                    train_group_col=TRAIN_GROUP_COL,
                    random_state=seed,
                    negative_sample_ratio=NAGATIVE_SAMPLE_RATIO,
                )
                logger.info(
                    "\n".join(
                        (
                            "Training config:",
                            f"  Target:           {TARGET_LEVEL}: {i}",
                            f"  Year:             {YEAR}",
                            f"  Continent:        {CONTINENT}",
                            f"  Boundary:         {BOUNDING_BOX}",
                            f"  Spatial grid:     {SPATIAL_GRID_SIZE}m / EPSG:{SPATIAL_CRS}",
                            f"  Split buffer:     {SPATIAL_BUFFER_DISTANCE}m",
                            f"  Validation size:  {VALIDATION_SIZE}",
                            f"  Train folds:      {TRAIN_FOLD_COUNT}",
                            f"  Negative_ratio:   {NAGATIVE_SAMPLE_RATIO}",
                            f"  Random_state:     {seed}",
                            f"  AutoGluon:        problem_type: {PROBLEM_TYPE} / eval_metric: {EVAL_METRIC} / presets: {PRESETS}",
                            f"  Time limit:       {TIME_LIMIT}s",
                            f"  CPUs:             {NUM_CPUS}",
                            f"  Threshold_metric: {THRESHOLD_OPTIMIZED_METRIC}",
                        )
                    )
                )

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
                evaluation_splits = (
                    ("Train", train_data, "train"),
                    ("Validation", val_data, "validation"),
                    ("Test", test_data, "test"),
                )
                for split_name, split_data, file_stem in evaluation_splits:
                    result = evaluator.evaluate_split(
                        split_name=split_name,
                        data=split_data,
                        y_name=Y_NAME,
                        decision_threshold=decision_threshold,
                        prediction_csv_path=results_dir / f"{file_stem}_predictions.csv",
                        pr_curve_path=results_dir / f"{file_stem}_pr_curve.jpg",
                        confusion_matrix_path=results_dir / f"{file_stem}_confusion_matrix.jpg",
                        precision_at_k_values=(1, 3, 5),
                    )
                    current_seed_metrics.append(
                        {
                            "seed": seed,
                            "split": file_stem,
                            "f1": result.f1,
                            "precision": result.precision,
                            "recall": result.recall,
                            "average_precision": result.average_precision,
                        }
                    )

                seed_metrics.extend(current_seed_metrics)
            except Exception as exc:
                failed_seeds.append(seed)
                logger.exception(
                    f"Pipeline failed for {TARGET_LEVEL}: {i}, seed {seed}; "
                    f"skipping to next seed. Error: {type(exc).__name__}: {exc}"
                )
                continue

            # 清除多余的文件释放空间；清理失败不影响已完成评估的汇总结果。
            try:
                predictor.save_space()
            except Exception as exc:
                logger.exception(
                    f"Predictor cleanup failed for {TARGET_LEVEL}: {i}, seed {seed}; "
                    f"keeping evaluated metrics. Error: {type(exc).__name__}: {exc}"
                )

        _write_metrics_summary(
            taxon=i,
            seed_metrics=seed_metrics,
            failed_seeds=failed_seeds,
            output_path=taxon_results_dir / "metrics_summary.csv",
        )
        logger.info(
            f"============================================ Finished: {str(i)} ============================================\n\n\n"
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
