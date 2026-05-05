import logging
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import pandas as pd
from autogluon.tabular import TabularPredictor
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

logger = logging.getLogger(__name__)


if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler()],
    )


def log_classification_evaluation(
    y_true: pd.Series,
    y_pred: pd.Series,
    split_name: str,
    predicted_probabilities: pd.DataFrame | None = None,
    class_labels: Sequence[str] | None = None,
    confusion_matrix_figure_path: Path | None = None,
) -> None:
    """Log classification metrics and optionally save probability and confusion outputs.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        split_name: Dataset name used in the log title.
        predicted_probabilities: Per-sample probabilities for each class.
        class_labels: Label order used by the confusion matrix and plot.
        confusion_matrix_figure_path: Output path for the confusion matrix image.
    """
    logger.info("=== %s Classification Report ===", split_name)
    logger.info("\n%s", classification_report(y_true, y_pred, zero_division=0))

    if predicted_probabilities is not None:
        logger.info("=== %s Class Probabilities Preview ===", split_name)
        probability_table = predicted_probabilities.copy()
        probability_table.insert(0, "y_pred", y_pred.reset_index(drop=True))
        probability_table.insert(0, "y_true", y_true.reset_index(drop=True))
        logger.info("\n%s", probability_table.head().to_string(index=False))

    if confusion_matrix_figure_path is None:
        return

    logger.info("=== %s Confusion Matrix ===", split_name)
    evaluation_labels = class_labels if class_labels is not None else sorted(y_true.unique())
    evaluated_confusion_matrix = confusion_matrix(y_true, y_pred, labels=evaluation_labels)
    logger.info("\n%s", evaluated_confusion_matrix)

    confusion_matrix_display = ConfusionMatrixDisplay(
        confusion_matrix=evaluated_confusion_matrix,
        display_labels=evaluation_labels,
    )
    figure, axis = plt.subplots(figsize=(10, 8))
    confusion_matrix_display.plot(ax=axis, cmap="Blues", xticks_rotation=45, colorbar=False)
    figure.tight_layout()
    figure.savefig(confusion_matrix_figure_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    logger.info("Saved %s confusion matrix figure to %s", split_name.lower(), confusion_matrix_figure_path)


def run_autogluon(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    results_dir: Path,
    y_name: str = "label",
) -> dict:
    """Train a multiclass model using AutoGluon."""
    x_list = [column for column in train_data.columns if column != y_name]

    results_dir = Path(results_dir) / "autogluon"
    results_dir.mkdir(parents=True, exist_ok=True)

    try:
        data_train = train_data[[*x_list, y_name]].copy()
        data_test = test_data[[*x_list, y_name]].copy()
        data_train.to_csv(results_dir / "train.csv", encoding="utf-8")
        data_test.to_csv(results_dir / "test.csv", encoding="utf-8")

        logger.info(
            "Training AutoGluon model with %d train samples, %d test samples, %d features",
            len(data_train),
            len(data_test),
            len(x_list),
        )
        predictor = TabularPredictor(
            label=y_name,
            problem_type="multiclass",
            eval_metric="f1_macro",
            sample_weight="balance_weight",
            weight_evaluation=False,
            path=str(results_dir),
            verbosity=1,
        ).fit(
            data_train,
            presets="best_quality",
            num_cpus=80,
            time_limit=3600 * 12,
            keep_only_best=True,
            save_bag_folds=True,
            num_bag_folds=10,
            refit_full=True,  # 不记得是否会导致没有得到集成模型
            dynamic_stacking=True,
            ag_args_ensemble={"fold_fitting_strategy": "sequential_local"},
            excluded_model_types=['FASTAI', 'AG_AUTOMM'],
            hyperparameter_tune_kwargs="auto",
        )

        y_pred_train = predictor.predict(data_train)
        y_true_train = data_train[y_name]
        y_pred_proba_train = predictor.predict_proba(data_train)
        y_pred_test = predictor.predict(data_test)
        y_true_test = data_test[y_name]
        y_pred_proba_test = predictor.predict_proba(data_test)

        test_confusion_matrix_figure_path = results_dir / "test_confusion_matrix.png"
        log_classification_evaluation(
            y_true_test,
            y_pred_test,
            split_name="Test",
            predicted_probabilities=y_pred_proba_test,
            class_labels=predictor.class_labels,
            confusion_matrix_figure_path=test_confusion_matrix_figure_path,
        )
        log_classification_evaluation(
            y_true_train,
            y_pred_train,
            split_name="Train",
            predicted_probabilities=y_pred_proba_train,
            class_labels=predictor.class_labels,
        )

        predictor.delete_models(models_to_keep="best", dry_run=False)
        predictor.save_space()

        logger.info("\n==================AutoGluon training completed successfully==================\n\n\n")
        return {}

    except Exception as exc:
        logger.exception("run_autogluon failed: %s: %s", type(exc).__name__, exc)
        raise
