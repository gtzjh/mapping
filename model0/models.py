from __future__ import annotations

import logging
from collections.abc import Hashable, Sequence
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import pandas as pd
from autogluon.tabular import TabularPredictor  # type: ignore[import-not-found]
from sklearn.metrics import (  # type: ignore[import-untyped]
    classification_report,
    precision_recall_curve,
)


logger = logging.getLogger(__name__)
BACKGROUND_LABEL = "background"
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler()],
    )


def log_classification_evaluation(
    y_true: pd.Series,
    y_pred: pd.Series | None,
    split_name: str,
    *,
    predictor: Any | None = None,
    data: pd.DataFrame | None = None,
    y_name: str | None = None,
    positive_class: Hashable | None = None,
    pr_curve_figure_path: Path | None = None,
    background_label: str = BACKGROUND_LABEL,
) -> None:
    """Log classification metrics and optionally save a PR curve figure.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels. When ``None``, only optional PR output is saved.
        split_name: Dataset name used in the log title.
        predictor: Predictor used to output class probabilities for PR curves.
        data: Dataset passed to the predictor for PR curve probabilities.
        y_name: Label column name in ``data``.
        positive_class: Positive class label plotted in the PR curve.
        pr_curve_figure_path: Output path for the PR curve image.
        background_label: Background label plotted as the negative PR curve.
    """
    # 记录分类报告；测试集跳过预测时只输出可选 PR 图。
    if y_pred is not None:
        logger.info(f"=== {split_name} Classification Report ===")
        logger.info(f"\n{classification_report(y_true, y_pred, zero_division=0)}")

    if pr_curve_figure_path is None:
        return

    # PR 图需要模型概率、标签列和正类标签共同确定。
    if predictor is None or data is None or y_name is None or positive_class is None:
        raise ValueError(
            "PR curve output requires predictor, data, y_name, and positive_class."
        )

    _save_precision_recall_curve(
        predictor=predictor,
        data=data,
        y_name=y_name,
        split_name=split_name,
        positive_class=positive_class,
        figure_path=pr_curve_figure_path,
        background_label=background_label,
    )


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


def _save_precision_recall_curve(
    *,
    predictor: Any,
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


def _prepare_evaluation_data(
    split_data: pd.DataFrame,
    x_list: Sequence[Hashable],
    y_name: str,
    split_name: str,
) -> pd.DataFrame | None:
    """Return copied model columns for a non-empty evaluation split."""
    if y_name not in split_data.columns:
        raise ValueError(f"{split_name} is missing label column: {y_name}")

    if split_data.empty:
        logger.warning(f"Skipping {split_name}: evaluation data is empty.")
        return None

    return split_data[[*x_list, y_name]].copy()


def run_autogluon(
    train_data: pd.DataFrame,
    val_sparse_data: pd.DataFrame,
    val_data: pd.DataFrame,
    test_sparse_data: pd.DataFrame,
    test_data: pd.DataFrame,
    results_dir: Path,
    y_name: str = "label",
    positive_class: Hashable | None = None,
) -> None:
    """Train and evaluate a binary model using AutoGluon.

    Args:
        train_data: Training data with features and the label column.
        val_sparse_data: Sparse validation data passed to AutoGluon as tuning data.
        val_data: Validation data evaluated after training.
        test_sparse_data: Sparse test data evaluated after training.
        test_data: Test data evaluated after training.
        results_dir: Directory where AutoGluon outputs and figures are written.
        y_name: Label column name.
        positive_class: Label value AutoGluon should treat as the positive class.
            When ``None``, AutoGluon uses its default binary positive class.
    """
    if y_name not in train_data.columns:
        raise ValueError(f"Train is missing label column: {y_name}")

    x_list = [column for column in train_data.columns if column != y_name]

    results_dir = results_dir / "autogluon"
    results_dir.mkdir(parents=True, exist_ok=True)

    try:
        data_train = train_data[[*x_list, y_name]].copy()
        data_val_sparse = val_sparse_data[[*x_list, y_name]].copy()
        if data_val_sparse.empty:
            raise ValueError(
                "Validation Sparse is empty and cannot be used as tuning data."
            )
        test_sample_count = len(test_data)

        logger.info(
            f"Training AutoGluon model with {len(data_train)} train samples, "
            f"{len(data_val_sparse)} sparse validation samples, "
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
            tuning_data=data_val_sparse,
            presets="high_quality_v150",  # 默认为 medium_quality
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
                "AG_AUTOMM",
            ],
            hyperparameter_tune_kwargs="auto",
        )
        logger.info(f"AutoGluon class labels: {predictor.class_labels}")
        logger.info(f"AutoGluon positive class: {predictor.positive_class}")
        pr_positive_class = _get_pr_positive_label(predictor, positive_class)

        # 各数据集结果
        evaluation_splits = [
            ("Train", data_train, "train_pr_curve.jpg"),
            (
                "Validation Sparse",
                data_val_sparse,
                "validation_sparse_pr_curve.jpg",
            ),
            ("Validation", val_data, "validation_pr_curve.jpg"),
            ("Test Sparse", test_sparse_data, "test_sparse_pr_curve.jpg"),
            ("Test", test_data, "test_pr_curve.jpg"),
        ]
        for split_name, split_data, pr_curve_file_name in evaluation_splits:
            data_evaluation: pd.DataFrame | None
            if split_name in {"Train", "Validation Sparse"}:
                data_evaluation = split_data
            else:
                data_evaluation = _prepare_evaluation_data(
                    split_data, x_list, y_name, split_name
                )

            if data_evaluation is None:
                continue

            y_pred = predictor.predict(data_evaluation)
            log_classification_evaluation(
                data_evaluation[y_name],
                y_pred,
                split_name=split_name,
                predictor=predictor,
                data=data_evaluation,
                y_name=y_name,
                positive_class=pr_positive_class,
                pr_curve_figure_path=results_dir / pr_curve_file_name,
            )

        # 清理空间
        predictor.delete_models(models_to_keep="best", dry_run=False)
        predictor.save_space()

    except Exception as exc:
        logger.exception(f"run_autogluon failed: {type(exc).__name__}: {exc}")
        raise
