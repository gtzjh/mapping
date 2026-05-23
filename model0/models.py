from __future__ import annotations

import logging
from collections.abc import Hashable, Sequence
from pathlib import Path
from typing import Any, Protocol, cast

import matplotlib.pyplot as plt
import pandas as pd
from autogluon.tabular import TabularPredictor  # type: ignore[import-not-found]
from sklearn.metrics import (  # type: ignore[import-untyped]
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
)


logger = logging.getLogger(__name__)
BACKGROUND_LABEL = "background"
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler()],
    )


class ProbabilityPredictor(Protocol):
    """Minimal predictor interface needed for PR curve probabilities."""

    def predict_proba(
        self,
        data: pd.DataFrame,
        *,
        as_multiclass: bool,
    ) -> Any: ...


def log_classification_evaluation(
    y_true: pd.Series,
    y_pred: pd.Series,
    split_name: str,
    class_labels: Sequence[str] | None = None,
    confusion_matrix_figure_path: Path | None = None,
) -> None:
    """Log classification metrics and optionally save the confusion matrix figure.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        split_name: Dataset name used in the log title.
        class_labels: Label order used by the confusion matrix and plot.
        confusion_matrix_figure_path: Output path for the confusion matrix image.
    """
    logger.info(f"=== {split_name} Classification Report ===")
    logger.info(f"\n{classification_report(y_true, y_pred, zero_division=0)}")

    if confusion_matrix_figure_path is None:
        return

    evaluation_labels = (
        class_labels if class_labels is not None else sorted(y_true.unique())
    )
    evaluated_confusion_matrix = confusion_matrix(
        y_true, y_pred, labels=evaluation_labels
    )

    confusion_matrix_display = ConfusionMatrixDisplay(
        confusion_matrix=evaluated_confusion_matrix,
        display_labels=evaluation_labels,
    )
    figure, axis = plt.subplots(figsize=(8, 8))
    confusion_matrix_display.plot(
        ax=axis, cmap="Blues", xticks_rotation=45, colorbar=False
    )
    figure.tight_layout()
    figure.savefig(confusion_matrix_figure_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    logger.info(
        f"Saved {split_name.lower()} confusion matrix figure to {confusion_matrix_figure_path}"
    )


def should_skip_test_evaluation(
    data_test: pd.DataFrame,
    *,
    split_name: str,
    y_name: str,
    background_label: str = BACKGROUND_LABEL,
) -> bool:
    """Return whether a test split should be skipped before prediction."""
    if y_name not in data_test.columns:
        raise ValueError(f"{split_name} is missing label column: {y_name}")

    if data_test.empty:
        logger.warning(f"Skipping {split_name}: test data is empty.")
        return True

    positive_count = int((data_test[y_name] != background_label).sum())
    if positive_count == 0:
        logger.warning(f"Skipping {split_name}: no target positive samples.")
        return True

    return False


def _get_pr_positive_label(
    predictor: object,
    requested_positive_class: Hashable | None,
) -> Hashable:
    """Return the original positive label used for PR curve probabilities."""
    if requested_positive_class is not None:
        return requested_positive_class

    predictor_positive_class = getattr(predictor, "positive_class", None)
    if isinstance(predictor_positive_class, Hashable):
        return predictor_positive_class

    class_labels = getattr(predictor, "class_labels", None)
    if not isinstance(class_labels, Sequence) or isinstance(class_labels, str):
        raise ValueError("Cannot determine positive class for PR curve output.")

    for class_label in class_labels:
        if class_label != BACKGROUND_LABEL and isinstance(class_label, Hashable):
            return class_label

    raise ValueError("Cannot determine positive class for PR curve output.")


def _plot_precision_recall_curve_for_label(
    *,
    axis: plt.Axes,
    y_true: pd.Series,
    probability_data: pd.DataFrame,
    target_label: Hashable,
    display_name: str,
    split_name: str,
) -> bool:
    """Plot one PR curve and return whether it was drawn."""
    if target_label not in probability_data.columns:
        logger.warning(
            f"Skipping {split_name} {display_name} PR curve: "
            f"probability column {target_label!r} is missing."
        )
        return False

    y_binary = y_true.eq(cast(Any, target_label))
    if not y_binary.any():
        logger.warning(
            f"Skipping {split_name} {display_name} PR curve: "
            f"no true samples for label {target_label!r}."
        )
        return False

    precision, recall, _ = precision_recall_curve(
        y_binary,
        probability_data[target_label],
    )
    axis.plot(
        recall,
        precision,
        linewidth=2,
        label=display_name,
    )
    return True


def save_precision_recall_curve(
    *,
    predictor: ProbabilityPredictor,
    data: pd.DataFrame,
    y_name: str,
    split_name: str,
    positive_class: Hashable,
    figure_path: Path,
    background_label: str = BACKGROUND_LABEL,
) -> None:
    """Save positive and background precision-recall curves in one figure."""
    probability_data = predictor.predict_proba(data, as_multiclass=True)
    if not isinstance(probability_data, pd.DataFrame):
        probability_data = pd.DataFrame(probability_data, index=data.index)

    y_true = data[y_name]
    figure, axis = plt.subplots(figsize=(8, 6))
    curve_drawn = False

    curve_drawn |= _plot_precision_recall_curve_for_label(
        axis=axis,
        y_true=y_true,
        probability_data=probability_data,
        target_label=positive_class,
        display_name=f"Positive ({positive_class})",
        split_name=split_name,
    )
    curve_drawn |= _plot_precision_recall_curve_for_label(
        axis=axis,
        y_true=y_true,
        probability_data=probability_data,
        target_label=background_label,
        display_name=f"Negative ({background_label})",
        split_name=split_name,
    )

    if not curve_drawn:
        plt.close(figure)
        logger.warning(f"Skipping {split_name} PR curve: no curves were drawable.")
        return

    axis.set_title(f"{split_name} Precision-Recall Curve")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.05)
    axis.grid(True, alpha=0.3)
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(figure_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    logger.info(f"Saved {split_name.lower()} PR curve figure to {figure_path}")


def run_autogluon(
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    test_data: pd.DataFrame,
    results_dir: Path,
    y_name: str = "label",
    positive_class: Hashable | None = None,
) -> dict:
    """Train and evaluate a binary model using AutoGluon.

    Args:
        train_data: Training data with features and the label column.
        val_data: Validation data passed to AutoGluon as tuning data.
        test_data: Test data evaluated after training.
        results_dir: Directory where AutoGluon outputs and figures are written.
        y_name: Label column name.
        positive_class: Label value AutoGluon should treat as the positive class.
            When ``None``, AutoGluon uses its default binary positive class.
    """
    x_list = [column for column in train_data.columns if column != y_name]

    results_dir = Path(results_dir) / "autogluon"
    results_dir.mkdir(parents=True, exist_ok=True)

    try:
        data_train = train_data[[*x_list, y_name]].copy()
        data_val = val_data[[*x_list, y_name]].copy()
        test_sample_count = len(test_data)

        logger.info(
            f"Training AutoGluon model with {len(data_train)} train samples, "
            f"{len(data_val)} validation samples, "
            f"{test_sample_count} total test samples, and {len(x_list)} features"
        )
        predictor = TabularPredictor(
            label=y_name,
            problem_type="binary",
            eval_metric="f1",  # 将会按照 positive_class 或 AutoGluon 默认正类计算 F1
            sample_weight="balance_weight",
            weight_evaluation=False,
            path=str(results_dir),
            verbosity=1,
            positive_class=positive_class,
        ).fit(
            data_train,
            tuning_data=data_val,
            presets="best_v150",  # 默认为 medium_quality
            num_cpus=100,
            time_limit=3600 * 24,
            keep_only_best=True,
            # save_bag_folds=True,
            # num_bag_folds=10,
            # refit_full=True,
            # dynamic_stacking=True,
            use_bag_holdout=True,
            ag_args_ensemble={"fold_fitting_strategy": "sequential_local"},
            excluded_model_types=[
                # 'FASTAI',
                "AG_AUTOMM",
                # 'XGB'
            ],
            hyperparameter_tune_kwargs="auto",
        )
        logger.info(f"AutoGluon class labels: {predictor.class_labels}")
        logger.info(f"AutoGluon positive class: {predictor.positive_class}")
        pr_positive_class = _get_pr_positive_label(predictor, positive_class)

        # 训练结果
        y_pred_train = predictor.predict(data_train)
        y_true_train = data_train[y_name]
        # 验证结果
        y_pred_val = predictor.predict(data_val)
        y_true_val = data_val[y_name]

        # 训练集结果
        log_classification_evaluation(
            y_true_train,
            y_pred_train,
            split_name="Train",
            class_labels=predictor.class_labels,
        )
        save_precision_recall_curve(
            predictor=predictor,
            data=data_train,
            y_name=y_name,
            split_name="Train",
            positive_class=pr_positive_class,
            figure_path=results_dir / "train_pr_curve.jpg",
        )
        # 验证集结果
        log_classification_evaluation(
            y_true_val,
            y_pred_val,
            split_name="Validation",
            class_labels=predictor.class_labels,
        )
        save_precision_recall_curve(
            predictor=predictor,
            data=data_val,
            y_name=y_name,
            split_name="Validation",
            positive_class=pr_positive_class,
            figure_path=results_dir / "validation_pr_curve.jpg",
        )
        # 测试集结果
        split_name = "Test"
        if y_name not in test_data.columns:
            raise ValueError(f"{split_name} is missing label column: {y_name}")
        if test_data.empty:
            logger.warning(f"Skipping {split_name}: test data is empty.")
        else:
            data_test = test_data[[*x_list, y_name]].copy()
            if not should_skip_test_evaluation(
                data_test,
                split_name=split_name,
                y_name=y_name,
            ):
                y_pred_test = predictor.predict(data_test)
                y_true_test = data_test[y_name]
                test_confusion_matrix_figure_path = (
                    results_dir / "test_confusion_matrix.jpg"
                )
                log_classification_evaluation(
                    y_true_test,
                    y_pred_test,
                    split_name=split_name,
                    class_labels=predictor.class_labels,
                    confusion_matrix_figure_path=test_confusion_matrix_figure_path,
                )
            save_precision_recall_curve(
                predictor=predictor,
                data=data_test,
                y_name=y_name,
                split_name=split_name,
                positive_class=pr_positive_class,
                figure_path=results_dir / "test_pr_curve.jpg",
            )

        # 清理空间
        predictor.delete_models(models_to_keep="best", dry_run=False)
        predictor.save_space()

        logger.info(
            "==================AutoGluon training completed successfully==================\n\n"
        )
        return {}

    except Exception as exc:
        logger.exception(f"run_autogluon failed: {type(exc).__name__}: {exc}")
        raise
