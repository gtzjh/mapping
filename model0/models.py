from __future__ import annotations

import logging
from collections.abc import Hashable, Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from autogluon.core.metrics import make_scorer  # type: ignore[import-not-found]
from autogluon.tabular import TabularPredictor  # type: ignore[import-not-found]
from sklearn.metrics import (  # type: ignore[import-untyped]
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    fbeta_score,
)


logger = logging.getLogger(__name__)
BACKGROUND_LABEL = "background"
DECISION_THRESHOLD_METRIC_NAME = "f2"
DECISION_THRESHOLD_F_BETA = 2.0
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler()],
    )


def _make_f2_decision_threshold_scorer(positive_class: Hashable) -> object:
    """Build the AutoGluon scorer used for positive-class F2 threshold tuning."""
    return make_scorer(
        name=DECISION_THRESHOLD_METRIC_NAME,
        score_func=fbeta_score,
        optimum=1,
        greater_is_better=True,
        needs_class=True,
        beta=DECISION_THRESHOLD_F_BETA,
        pos_label=positive_class,
        zero_division=0,
    )


def _get_decision_threshold_positive_label(predictor: object) -> Hashable:
    """Return the positive label in AutoGluon's threshold-calibration label space."""
    positive_class = getattr(predictor, "positive_class")
    internal_label_map = getattr(predictor, "class_labels_internal_map", None)

    if not isinstance(internal_label_map, Mapping):
        if not isinstance(positive_class, Hashable):
            raise ValueError("AutoGluon positive_class is not hashable.")
        return positive_class

    if positive_class not in internal_label_map:
        raise ValueError(
            f"AutoGluon positive_class {positive_class!r} is missing from "
            "class_labels_internal_map."
        )

    internal_positive_label = internal_label_map[positive_class]
    if not isinstance(internal_positive_label, Hashable):
        raise ValueError(
            "AutoGluon internal positive class label is not hashable: "
            f"{internal_positive_label!r}"
        )
    return internal_positive_label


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


def run_autogluon(
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    test_data: Mapping[str, pd.DataFrame],
    results_dir: Path,
    y_name: str = "label",
    positive_class: Hashable | None = None,
) -> dict:
    """Train and evaluate a binary model using AutoGluon.

    Args:
        train_data: Training data with features and the label column.
        val_data: Validation data passed to AutoGluon as tuning data.
        test_data: Named test splits evaluated after training.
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
        test_sample_count = sum(
            len(raw_test_data) for raw_test_data in test_data.values()
        )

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

        # 使用 F2 调整置信度阈值，让阈值选择比 F1 更重视正类召回。
        threshold_positive_label = _get_decision_threshold_positive_label(predictor)
        logger.info(
            f"AutoGluon threshold calibration positive label: {threshold_positive_label}"
        )
        threshold_metric = _make_f2_decision_threshold_scorer(
            positive_class=threshold_positive_label
        )
        _optimal_threshold = predictor.calibrate_decision_threshold(
            metric=threshold_metric
        )
        logger.info(f"AutoGluon 找到的最佳 F2 置信度阈值是: {_optimal_threshold}")
        predictor.set_decision_threshold(_optimal_threshold)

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
        # 验证集结果
        log_classification_evaluation(
            y_true_val,
            y_pred_val,
            split_name="Validation",
            class_labels=predictor.class_labels,
        )
        # 测试集结果
        for test_key, raw_test_data in test_data.items():
            split_name = f"Test {test_key}"
            if should_skip_test_evaluation(
                raw_test_data,
                split_name=split_name,
                y_name=y_name,
            ):
                continue

            data_test = raw_test_data[[*x_list, y_name]].copy()
            y_pred_test = predictor.predict(data_test)
            y_true_test = data_test[y_name]
            test_confusion_matrix_figure_path = (
                results_dir / f"test_{test_key}_confusion_matrix.jpg"
            )
            log_classification_evaluation(
                y_true_test,
                y_pred_test,
                split_name=split_name,
                class_labels=predictor.class_labels,
                confusion_matrix_figure_path=test_confusion_matrix_figure_path,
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
