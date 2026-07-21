"""Run two independent multiclass model0 training and evaluation groups.

The tree model and the combined shrub/herb model are cleaned, spatially split,
trained, and summarized independently. Each random seed writes to its own
directory under ``results_multiclass/species``.
"""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import pandas as pd

from data_clean import Cleaner
from data_loader import load_multiclass_dataset
from models import run_autogluon
from multiclass_evaluator import MulticlassEvaluator


# Multiclass experiment output root.
ROOT_DIR = Path("results_multiclass")

# Repeated spatial holdout seeds.
RANDOM_STATES = (42,)
# Taxonomic label column used as the multiclass target.
TARGET_LEVEL: Literal["species", "genus"] = "species"

# Cleaning years; None disables year filtering.
YEAR = (2024,)
# Geographic bounds in longitude/latitude degrees.
BOUNDING_BOX: dict[str, float | None] = {
    "lon_min": -10.000,
    "lon_max": 40.000,
    "lat_min": 35.0000,
    "lat_max": 70.000,
}
# Maximum accepted coordinate uncertainty in metres.
MAX_COORDINATE_UNCERTAINTY_IN_METERS = 10
# Minimum records required for a class during cleaning.
MINIMUM_CLASS_RECORDS = 200
# Apply the species-lifeform and land-cover consistency filter.
STRICT_LIFEFORM_FILTER = True

# AutoGluon label column.
Y_NAME = "label"
# Projected spatial grid side length in metres.
SPATIAL_GRID_SIZE = 10_000
# EPSG code used for spatial splitting.
SPATIAL_CRS = 3035
# Exclusion buffer around validation/test grids in metres.
SPATIAL_BUFFER_DISTANCE = 100
# Fraction of the initial training side assigned to validation.
VALIDATION_SIZE = 0.25
# Number of spatial groups used for bagging.
TRAIN_FOLD_COUNT = 10
# Training-only spatial group column.
TRAIN_GROUP_COL = "_spatial_fold"
# Minimum distinct spatial grids required for every retained class.
MINIMUM_CLASS_GRIDS = 10

# AutoGluon task type.
PROBLEM_TYPE = "multiclass"
# AutoGluon model-selection metric.
EVAL_METRIC = "f1_macro"
# AutoGluon training preset.
PRESETS = "best_quality_v150"
# Maximum training time per model in seconds.
TIME_LIMIT = 3600 * 0.5
# CPUs available to each model fit.
NUM_CPUS = 100

# Model name, Cleaner lifeform filter.
MODEL_GROUPS = (
    ("tree", "tree"),
    ("shrub_herb", ("shrub", "herb")),
)

# Evaluator splits and numeric result fields written to summaries.
EVALUATION_SPLITS = ("train", "val", "test_full")
EVALUATION_METRICS = (
    "sample_count",
    "class_count",
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "weighted_f1",
    "macro_precision",
    "macro_recall",
    "log_loss",
    "top_3_accuracy",
    "top_5_accuracy",
)


ROOT_DIR.mkdir(parents=True, exist_ok=True)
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


def write_metrics_summary(
    *,
    group_name: str,
    seed_metrics: list[dict[str, object]],
    successful_seeds: Sequence[int],
    failed_seeds: Sequence[int],
    output_path: Path,
) -> None:
    """Write one repeated-holdout metric summary for a model group."""

    summary_row: dict[str, object] = {
        "group": group_name,
        "n_success": len(successful_seeds),
        "n_failed": len(failed_seeds),
        "failed_seeds": ",".join(str(seed) for seed in failed_seeds)
        if failed_seeds
        else None,
    }
    for split in EVALUATION_SPLITS:
        split_rows = [row for row in seed_metrics if row["split_name"] == split]
        for metric_name in EVALUATION_METRICS:
            values = pd.Series(
                [float(row[metric_name]) for row in split_rows],
                dtype="float64",
            )
            summary_row[f"{split}_{metric_name}_mean"] = values.mean()
            summary_row[f"{split}_{metric_name}_std"] = values.std()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summary_row]).to_csv(output_path, index=False)


def write_class_distribution(
    *,
    input_data: pd.DataFrame,
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    test_data: pd.DataFrame,
    output_path: Path,
) -> None:
    """Write per-class input and split counts plus training fold coverage."""

    count_sources = {
        "input_count": input_data[TARGET_LEVEL],
        "train_count": train_data[Y_NAME],
        "val_count": val_data[Y_NAME],
        "test_full_count": test_data[Y_NAME],
    }
    class_labels = sorted(
        {
            label
            for labels in count_sources.values()
            for label in labels.dropna().unique()
        }
    )
    distribution = pd.DataFrame({"class_label": class_labels})
    for column_name, labels in count_sources.items():
        counts = labels.value_counts()
        distribution[column_name] = distribution["class_label"].map(counts).fillna(0)

    fold_counts = train_data.groupby(Y_NAME, observed=True)[TRAIN_GROUP_COL].nunique()
    distribution["train_fold_count"] = (
        distribution["class_label"].map(fold_counts).fillna(0)
    )
    count_columns = [*count_sources, "train_fold_count"]
    distribution[count_columns] = distribution[count_columns].astype("int64")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    distribution.to_csv(output_path, index=False)


def pipeline() -> None:
    """Clean, train, and evaluate the two multiclass model groups."""

    if len(set(RANDOM_STATES)) != len(RANDOM_STATES):
        raise ValueError("RANDOM_STATES must not contain duplicate seeds.")

    target_root = ROOT_DIR / TARGET_LEVEL
    for group_name, lifeform in MODEL_GROUPS:
        group_results_dir = target_root / group_name
        cleaner = Cleaner(target_level=TARGET_LEVEL)
        cleaned_dataset = cleaner.clean(
            year=YEAR,
            bounding_box=BOUNDING_BOX,
            lifeform=lifeform,
            max_coordinate_uncertainty_in_meters=MAX_COORDINATE_UNCERTAINTY_IN_METERS,
            minimum_records=MINIMUM_CLASS_RECORDS,
            strict_lifeform_filter=STRICT_LIFEFORM_FILTER,
        )

        seed_metrics: list[dict[str, object]] = []
        successful_seeds: list[int] = []
        failed_seeds: list[int] = []
        if cleaned_dataset.empty:
            logger.warning(
                "Skipping empty cleaned multiclass dataset: target_level=%s, group=%s",
                TARGET_LEVEL,
                group_name,
            )
        else:
            for seed in RANDOM_STATES:
                results_dir = group_results_dir / f"seed_{seed}"
                current_seed_metrics: list[dict[str, object]] = []

                try:
                    results_dir.mkdir(parents=True, exist_ok=False)
                    dataset_bundle = load_multiclass_dataset(
                        dataset=cleaned_dataset,
                        target_level=TARGET_LEVEL,
                        minimum_class_grid_count=MINIMUM_CLASS_GRIDS,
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
                    test_data = dataset_bundle["test"]["test_full"]
                    write_class_distribution(
                        input_data=cleaned_dataset,
                        train_data=train_data,
                        val_data=val_data,
                        test_data=test_data,
                        output_path=results_dir / "class_distribution.csv",
                    )

                    predictor = run_autogluon(
                        train_data=train_data,
                        results_dir=results_dir,
                        y_name=Y_NAME,
                        group=TRAIN_GROUP_COL,
                        positive_class=None,
                        problem_type=PROBLEM_TYPE,
                        eval_metric=EVAL_METRIC,
                        presets=PRESETS,
                        time_limit=TIME_LIMIT,
                        num_cpus=NUM_CPUS,
                        num_bag_folds=TRAIN_FOLD_COUNT,
                        random_state=seed,
                    )
                    evaluator = MulticlassEvaluator(predictor=predictor)
                    evaluation_datasets = {
                        "train": train_data,
                        "val": val_data,
                        "test_full": test_data,
                    }
                    for split_name, split_data in evaluation_datasets.items():
                        result = evaluator.evaluate(
                            split_name=split_name,
                            data=split_data,
                            y_name=Y_NAME,
                            prediction_csv_path=results_dir
                            / f"{split_name}_predictions.csv",
                            per_class_csv_path=results_dir
                            / f"{split_name}_per_class_metrics.csv",
                            confusion_matrix_csv_path=results_dir
                            / f"{split_name}_confusion_matrix.csv",
                            top_confusion_pairs_csv_path=results_dir
                            / f"{split_name}_top_confusion_pairs.csv",
                        )
                        current_seed_metrics.append(
                            {
                                "seed": seed,
                                "split_name": str(result["split_name"]),
                                **{
                                    metric_name: result[metric_name]
                                    for metric_name in EVALUATION_METRICS
                                },
                            }
                        )

                    pd.DataFrame(current_seed_metrics).to_csv(
                        results_dir / "metrics.csv", index=False
                    )
                except Exception as exc:
                    failed_seeds.append(seed)
                    logger.exception(
                        "Multiclass pipeline failed for group=%s, seed=%s; "
                        "skipping to next seed. Error: %s: %s",
                        group_name,
                        seed,
                        type(exc).__name__,
                        exc,
                    )
                    continue

                seed_metrics.extend(current_seed_metrics)
                successful_seeds.append(seed)
                try:
                    predictor.save_space()
                except Exception as exc:
                    logger.exception(
                        "Predictor cleanup failed for group=%s, seed=%s; "
                        "keeping completed seed results. Error: %s: %s",
                        group_name,
                        seed,
                        type(exc).__name__,
                        exc,
                    )

        write_metrics_summary(
            group_name=group_name,
            seed_metrics=seed_metrics,
            successful_seeds=successful_seeds,
            failed_seeds=failed_seeds,
            output_path=group_results_dir / "metrics_summary.csv",
        )
        logger.info("Finished multiclass model group: %s", group_name)


def main() -> None:
    """Run the pipeline and keep the host instance alive afterwards."""

    try:
        pipeline()
    except Exception as exc:
        logger.exception("main failed: %s: %s", type(exc).__name__, exc)

    repo_root = Path(__file__).resolve().parent.parent
    subprocess.run(["bash", "./run.sh", "80"], check=True, cwd=repo_root)


if __name__ == "__main__":
    main()
