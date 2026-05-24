"""Evaluate fitted binary predictors with a shared positive-class threshold.

The public entrypoint is :class:`Evaluator`. It selects a positive-class
probability threshold from one validation-like split, then applies that same
threshold to each requested split while saving per-sample predictions and
diagnostic plots.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Hashable, Sequence
from functools import partial
from pathlib import Path
from typing import Any, Self, cast

import matplotlib.pyplot as plt
import pandas as pd
from imblearn.metrics import classification_report_imbalanced  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field, InstanceOf, model_validator
from sklearn.metrics import (  # type: ignore[import-untyped]
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)


logger = logging.getLogger(__name__)


class _EvaluatorConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, strict=True)

    predictor: Any
    positive_class: Hashable
    background_label: Hashable = "background"

    @model_validator(mode="after")
    def _validate_predictor_contract(self) -> Self:
        if not callable(getattr(self.predictor, "predict_proba", None)):
            raise ValueError("predictor must provide a callable predict_proba method.")
        return self


class _SelectThresholdConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, strict=True)

    data: InstanceOf[pd.DataFrame]
    y_name: str = Field(pattern=r"\S")
    metric: Callable[..., float]

    @model_validator(mode="after")
    def _validate_data_contract(self) -> Self:
        if self.data.empty:
            raise ValueError("data must not be empty.")
        if self.y_name not in self.data.columns:
            raise ValueError(f"data is missing label column: {self.y_name}")
        return self


class _ThresholdSelectionResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    threshold: float = Field(ge=0, le=1)
    metric_name: str
    metric_value: float
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1: float = Field(ge=0, le=1)


class _EvaluateSplitConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, strict=True)

    split_name: str = Field(pattern=r"\S")
    data: InstanceOf[pd.DataFrame]
    y_name: str = Field(pattern=r"\S")
    threshold_result: InstanceOf[_ThresholdSelectionResult]
    prediction_csv_path: Path
    pr_curve_path: Path
    confusion_matrix_path: Path
    precision_at_k_values: tuple[int, ...]

    @model_validator(mode="after")
    def _validate_split_contract(self) -> Self:
        if self.data.empty:
            raise ValueError("data must not be empty.")
        if self.y_name not in self.data.columns:
            raise ValueError(f"data is missing label column: {self.y_name}")
        if any(k <= 0 for k in self.precision_at_k_values):
            raise ValueError("precision_at_k_values must contain positive integers.")
        if len(set(self.precision_at_k_values)) != len(self.precision_at_k_values):
            raise ValueError("precision_at_k_values must not contain duplicates.")
        return self


class _SplitEvaluationResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    split_name: str
    sample_count: int = Field(ge=0)
    positive_count: int = Field(ge=0)
    average_precision: float
    pr_baseline: float = Field(ge=0, le=1)
    precision_at_k: dict[int, float]
    prediction_csv_path: Path
    pr_curve_path: Path
    confusion_matrix_path: Path


class Evaluator:
    """Evaluate a fitted predictor with one selected positive-class threshold.

    Args:
        predictor: Fitted predictor with a callable ``predict_proba`` method.
            The method must accept ``as_multiclass=True`` and return a
            probability table or table-like object indexed like the input data.
        positive_class: Hashable label to evaluate as the positive class.
        background_label: Hashable label to use for background predictions.
            Defaults to ``"background"``.

    Raises:
        pydantic.ValidationError: If constructor arguments do not satisfy the
            evaluator contract.

    Examples:
        >>> import pandas as pd
        >>> from sklearn.metrics import f1_score
        >>> class DemoPredictor:
        ...     def __init__(self, probabilities):
        ...         self.probabilities = probabilities
        ...     def predict_proba(self, data, *, as_multiclass):
        ...         return self.probabilities.loc[data.index]
        >>> data = pd.DataFrame({"label": ["target", "background", "target"]})
        >>> probabilities = pd.DataFrame(
        ...     {
        ...         "background": [0.1, 0.8, 0.4],
        ...         "target": [0.9, 0.2, 0.6],
        ...     }
        ... )
        >>> evaluator = Evaluator(
        ...     predictor=DemoPredictor(probabilities),
        ...     positive_class="target",
        ... )
        >>> result = evaluator.select_threshold(
        ...     data=data,
        ...     y_name="label",
        ...     metric=f1_score,
        ... )
        >>> result.threshold
        0.6
    """

    def __init__(
        self,
        *,
        predictor: Any,
        positive_class: Hashable,
        background_label: Hashable = "background",
    ) -> None:
        config = _EvaluatorConfig.model_validate(
            {
                "predictor": predictor,
                "positive_class": positive_class,
                "background_label": background_label,
            }
        )
        self.predictor = config.predictor
        self.positive_class = config.positive_class
        self.background_label = config.background_label

    def select_threshold(
        self,
        *,
        data: pd.DataFrame,
        y_name: str,
        metric: Callable[..., float],
    ) -> _ThresholdSelectionResult:
        """Select a positive-class threshold from one validation-like split.

        Args:
            data: Non-empty evaluation data containing the label column.
            y_name: Name of the label column in ``data``.
            metric: Sklearn-style metric callable used to rank threshold
                candidates. It must accept ``zero_division=0``.

        Returns:
            A private threshold-selection result containing the selected
            threshold, metric name/value, precision, recall, and F1 score.

        Raises:
            pydantic.ValidationError: If input arguments fail validation.
            ValueError: If ``data`` has no positive labels, the predictor output
                lacks the positive-class probability column, or no threshold
                candidate can be selected.

        Examples:
            >>> import pandas as pd
            >>> from sklearn.metrics import f1_score
            >>> class DemoPredictor:
            ...     def __init__(self, probabilities):
            ...         self.probabilities = probabilities
            ...     def predict_proba(self, data, *, as_multiclass):
            ...         return self.probabilities.loc[data.index]
            >>> data = pd.DataFrame(
            ...     {"label": ["target", "background", "target"]}
            ... )
            >>> probabilities = pd.DataFrame({"target": [0.9, 0.2, 0.6]})
            >>> evaluator = Evaluator(
            ...     predictor=DemoPredictor(probabilities),
            ...     positive_class="target",
            ... )
            >>> result = evaluator.select_threshold(
            ...     data=data,
            ...     y_name="label",
            ...     metric=f1_score,
            ... )
            >>> (result.threshold, result.metric_name, result.metric_value)
            (0.6, 'f1_score', 1.0)
        """
        config = _SelectThresholdConfig.model_validate(
            {"data": data, "y_name": y_name, "metric": metric}
        )
        probability_data = self._predict_proba(config.data)
        positive_scores = self._positive_scores(probability_data)
        y_true_binary = config.data[config.y_name].eq(cast(Any, self.positive_class))
        if not y_true_binary.any():
            raise ValueError("data must contain at least one positive label.")

        _precision, _recall, thresholds = precision_recall_curve(
            y_true_binary,
            positive_scores,
        )
        best: tuple[float, float, float, float, float, float] | None = None
        for threshold in thresholds:
            # Rank thresholds by metric, then precision, then the threshold value.
            y_pred_binary = positive_scores >= threshold
            metric_value = float(
                config.metric(y_true_binary, y_pred_binary, zero_division=0)
            )
            precision = float(
                precision_score(y_true_binary, y_pred_binary, zero_division=0)
            )
            recall = float(recall_score(y_true_binary, y_pred_binary, zero_division=0))
            selected_f1 = float(f1_score(y_true_binary, y_pred_binary, zero_division=0))
            candidate = (
                metric_value,
                precision,
                float(threshold),
                recall,
                selected_f1,
                float(threshold),
            )
            if best is None or candidate[:3] > best[:3]:
                best = candidate

        if best is None:
            raise ValueError("cannot select threshold without threshold candidates.")

        metric_value, precision, threshold, recall, selected_f1, _ = best
        return _ThresholdSelectionResult(
            threshold=threshold,
            metric_name=_metric_name(config.metric),
            metric_value=metric_value,
            precision=precision,
            recall=recall,
            f1=selected_f1,
        )

    def evaluate_split(
        self,
        *,
        split_name: str,
        data: pd.DataFrame,
        y_name: str,
        threshold_result: _ThresholdSelectionResult,
        prediction_csv_path: Path,
        pr_curve_path: Path,
        confusion_matrix_path: Path,
        precision_at_k_values: Sequence[int],
    ) -> _SplitEvaluationResult:
        """Evaluate one split and save prediction CSV, PR curve, and matrix.

        Args:
            split_name: Non-empty name used in logs and plot titles.
            data: Non-empty split data containing the label column.
            y_name: Name of the label column in ``data``.
            threshold_result: Result returned by :meth:`select_threshold`.
            prediction_csv_path: Output path for per-sample predictions.
            pr_curve_path: Output path for the positive-class PR curve image.
            confusion_matrix_path: Output path for the confusion matrix image.
            precision_at_k_values: Positive rank cutoffs for precision@k. Values
                must be unique.

        Returns:
            A private split-evaluation result with sample counts, metrics,
            precision@k values, and output paths.

        Raises:
            pydantic.ValidationError: If input arguments fail validation.
            ValueError: If the predictor output lacks the positive-class
                probability column.

        Examples:
            >>> import tempfile
            >>> from pathlib import Path
            >>> import pandas as pd
            >>> from sklearn.metrics import f1_score
            >>> class DemoPredictor:
            ...     def __init__(self, probabilities):
            ...         self.probabilities = probabilities
            ...     def predict_proba(self, data, *, as_multiclass):
            ...         return self.probabilities.loc[data.index]
            >>> data = pd.DataFrame(
            ...     {"label": ["target", "background", "target"]}
            ... )
            >>> probabilities = pd.DataFrame(
            ...     {
            ...         "background": [0.1, 0.8, 0.4],
            ...         "target": [0.9, 0.2, 0.6],
            ...     }
            ... )
            >>> evaluator = Evaluator(
            ...     predictor=DemoPredictor(probabilities),
            ...     positive_class="target",
            ... )
            >>> threshold = evaluator.select_threshold(
            ...     data=data,
            ...     y_name="label",
            ...     metric=f1_score,
            ... )
            >>> with tempfile.TemporaryDirectory() as directory:
            ...     output_dir = Path(directory)
            ...     result = evaluator.evaluate_split(
            ...         split_name="Validation",
            ...         data=data,
            ...         y_name="label",
            ...         threshold_result=threshold,
            ...         prediction_csv_path=output_dir / "predictions.csv",
            ...         pr_curve_path=output_dir / "pr_curve.jpg",
            ...         confusion_matrix_path=output_dir / "confusion_matrix.jpg",
            ...         precision_at_k_values=(1, 2),
            ...     )
            ...     result.sample_count, result.positive_count
            ...     result.prediction_csv_path.exists()
            (3, 2)
            True
        """
        config = _EvaluateSplitConfig.model_validate(
            {
                "split_name": split_name,
                "data": data,
                "y_name": y_name,
                "threshold_result": threshold_result,
                "prediction_csv_path": prediction_csv_path,
                "pr_curve_path": pr_curve_path,
                "confusion_matrix_path": confusion_matrix_path,
                "precision_at_k_values": precision_at_k_values,
            }
        )
        probability_data = self._predict_proba(config.data)
        positive_scores = self._positive_scores(probability_data)
        y_true = config.data[config.y_name]
        y_true_binary = y_true.eq(cast(Any, self.positive_class))
        y_pred_binary = positive_scores >= config.threshold_result.threshold

        # Collapse all non-positive predictions to the configured background label.
        y_pred = pd.Series(
            [
                self.positive_class if is_positive else self.background_label
                for is_positive in y_pred_binary
            ],
            index=config.data.index,
            name="predicted_label",
        )

        background_probability = (
            probability_data[self.background_label]
            if self.background_label in probability_data.columns
            else pd.Series(pd.NA, index=config.data.index)
        )

        # Keep the CSV contract small and positive-class oriented.
        prediction_data = pd.DataFrame(
            {
                "label": y_true,
                "predicted_label": y_pred,
                "positive_probability": positive_scores,
                "background_probability": background_probability,
                "prediction_threshold": config.threshold_result.threshold,
                "TP": y_true_binary & y_pred_binary,
                "FP": ~y_true_binary & y_pred_binary,
                "FN": y_true_binary & ~y_pred_binary,
                "TN": ~y_true_binary & ~y_pred_binary,
            }
        )
        config.prediction_csv_path.parent.mkdir(parents=True, exist_ok=True)
        prediction_data.to_csv(config.prediction_csv_path, index=False)

        average_precision = float(
            average_precision_score(y_true_binary, positive_scores)
        )
        pr_baseline = float(y_true_binary.mean())
        precision_at_k = _precision_at_k(
            y_true_binary=y_true_binary,
            positive_scores=positive_scores,
            precision_at_k_values=config.precision_at_k_values,
        )
        report = classification_report_imbalanced(
            y_true_binary,
            y_pred_binary,
            labels=[False, True],
            target_names=[str(self.background_label), str(self.positive_class)],
            zero_division=0,
        )

        # Log aggregate metrics only; per-sample outputs stay in the CSV.
        logger.info(f"=== {config.split_name} Evaluation ===")
        logger.info(f"Selected threshold: {config.threshold_result.threshold:.6f}")
        logger.info(
            f"Threshold metric: {config.threshold_result.metric_name}="
            f"{config.threshold_result.metric_value:.6f}"
        )
        logger.info(f"Samples: {len(config.data)}")
        logger.info(f"Positive samples: {int(y_true_binary.sum())}")
        logger.info(f"Average precision: {average_precision:.6f}")
        logger.info(f"PR baseline: {pr_baseline:.6f}")
        for k, value in precision_at_k.items():
            logger.info(f"precision@{k}: {value:.6f}")
        logger.info(f"\n{report}")
        logger.info(f"Saved predictions to {config.prediction_csv_path}")
        logger.info(f"Saved PR curve to {config.pr_curve_path}")
        logger.info(f"Saved confusion matrix to {config.confusion_matrix_path}")

        self._save_positive_pr_curve(
            y_true_binary=y_true_binary,
            positive_scores=positive_scores,
            threshold_result=config.threshold_result,
            output_path=config.pr_curve_path,
            split_name=config.split_name,
        )
        self._save_confusion_matrix(
            y_true_binary=y_true_binary,
            y_pred_binary=y_pred_binary,
            output_path=config.confusion_matrix_path,
            split_name=config.split_name,
        )
        return _SplitEvaluationResult(
            split_name=config.split_name,
            sample_count=len(config.data),
            positive_count=int(y_true_binary.sum()),
            average_precision=average_precision,
            pr_baseline=pr_baseline,
            precision_at_k=precision_at_k,
            prediction_csv_path=config.prediction_csv_path,
            pr_curve_path=config.pr_curve_path,
            confusion_matrix_path=config.confusion_matrix_path,
        )

    def _predict_proba(self, data: pd.DataFrame) -> pd.DataFrame:
        """Return predictor probabilities as a DataFrame indexed like data."""
        probability_data = self.predictor.predict_proba(data, as_multiclass=True)
        if not isinstance(probability_data, pd.DataFrame):
            probability_data = pd.DataFrame(probability_data, index=data.index)
        return probability_data

    def _positive_scores(self, probability_data: pd.DataFrame) -> pd.Series:
        """Return the configured positive-class probability series."""
        if self.positive_class not in probability_data.columns:
            raise ValueError(f"probability column {self.positive_class!r} is missing.")
        return probability_data[self.positive_class]

    def _save_positive_pr_curve(
        self,
        *,
        y_true_binary: pd.Series,
        positive_scores: pd.Series,
        threshold_result: _ThresholdSelectionResult,
        output_path: Path,
        split_name: str,
    ) -> None:
        """Save the positive-class PR curve with the selected-threshold point."""
        precision, recall, _thresholds = precision_recall_curve(
            y_true_binary,
            positive_scores,
        )
        average_precision = float(
            average_precision_score(y_true_binary, positive_scores)
        )
        pr_baseline = float(y_true_binary.mean())
        selected_predictions = positive_scores >= threshold_result.threshold
        selected_precision = float(
            precision_score(y_true_binary, selected_predictions, zero_division=0)
        )
        selected_recall = float(
            recall_score(y_true_binary, selected_predictions, zero_division=0)
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure, axis = plt.subplots(figsize=(6, 6))
        axis.plot(
            recall,
            precision,
            linewidth=2,
            label=f"Positive AP={average_precision:.3f}",
        )
        axis.axhline(
            pr_baseline,
            color="gray",
            linestyle="--",
            linewidth=1,
            label=f"Baseline={pr_baseline:.3f}",
        )
        axis.scatter(
            [selected_recall],
            [selected_precision],
            color="red",
            zorder=3,
            label=f"Threshold={threshold_result.threshold:.3f}",
        )
        axis.set_title(f"{split_name} Positive Precision-Recall")
        axis.set_xlabel("Recall")
        axis.set_ylabel("Precision")
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)
        axis.set_aspect("equal", adjustable="box")
        axis.grid(True, alpha=0.3)
        axis.legend(loc="best")
        figure.tight_layout()
        figure.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(figure)

    def _save_confusion_matrix(
        self,
        *,
        y_true_binary: pd.Series,
        y_pred_binary: pd.Series,
        output_path: Path,
        split_name: str,
    ) -> None:
        """Save a binary confusion matrix for background and positive labels."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        matrix = confusion_matrix(y_true_binary, y_pred_binary, labels=[False, True])
        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=[str(self.background_label), str(self.positive_class)],
        )
        figure, axis = plt.subplots(figsize=(6, 6))
        display.plot(ax=axis, colorbar=False)
        axis.set_title(f"{split_name} Confusion Matrix")
        figure.tight_layout()
        figure.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(figure)


def _metric_name(metric: Callable[..., float]) -> str:
    """Return a readable name for a metric callable."""
    if isinstance(metric, partial):
        return getattr(metric.func, "__name__", metric.func.__class__.__name__)
    return getattr(metric, "__name__", metric.__class__.__name__)


def _precision_at_k(
    *,
    y_true_binary: pd.Series,
    positive_scores: pd.Series,
    precision_at_k_values: Sequence[int],
) -> dict[int, float]:
    """Compute positive-label precision at each requested rank cutoff."""
    ranked_truth = y_true_binary.loc[positive_scores.sort_values(ascending=False).index]
    return {
        k: float(ranked_truth.iloc[: min(k, len(ranked_truth))].sum())
        / min(k, len(ranked_truth))
        for k in precision_at_k_values
    }
