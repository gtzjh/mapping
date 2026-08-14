"""Evaluate fitted binary predictors with a supplied decision threshold.

The public entrypoint is :class:`Evaluator`. It applies a caller-supplied
positive-class decision threshold to requested splits while saving per-sample
predictions and diagnostic plots.
"""

from __future__ import annotations

import logging
from collections.abc import Hashable
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)


logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluate a fitted predictor with caller-supplied decision thresholds.

    Args:
        predictor: Fitted predictor with a callable ``predict_proba`` method.
            The method must accept ``as_multiclass=True`` and return a
            probability table or table-like object indexed like the input data.
        positive_class: Hashable label to evaluate as the positive class.
        background_label: Hashable label to use for background predictions.
            Defaults to ``"background"``.

    Raises:
        TypeError: If either class label is not hashable.
        ValueError: If ``predictor`` does not provide callable
            ``predict_proba``.
    """

    def __init__(
        self,
        *,
        predictor: Any,
        positive_class: Hashable,
        background_label: Hashable = "background",
    ) -> None:
        if not callable(getattr(predictor, "predict_proba", None)):
            raise ValueError("predictor must provide a callable predict_proba method.")
        for name, label in (
            ("positive_class", positive_class),
            ("background_label", background_label),
        ):
            try:
                hash(label)
            except TypeError as exc:
                raise TypeError(f"{name} must be hashable.") from exc

        self.predictor = predictor
        self.positive_class = positive_class
        self.background_label = background_label

    def evaluate(
        self,
        *,
        split_name: str,
        data: pd.DataFrame,
        y_name: str,
        decision_threshold: float,
        prediction_csv_path: Path,
        pr_curve_path: Path,
        year_values: pd.Series | None = None,
    ) -> dict[str, Any]:
        """Evaluate one split and save predictions and a PR curve.

        Args:
            split_name: Non-empty name used in logs and plot titles.
            data: Non-empty split data containing the label column.
            y_name: Name of the label column in ``data``.
            decision_threshold: Strict float threshold in ``[0.0, 1.0]``.
                Predictions use AutoGluon's positive-class rule:
                ``positive_probability > decision_threshold``.
            prediction_csv_path: Output path for per-sample predictions.
            pr_curve_path: Output path for the positive-class PR curve image.
            year_values: Optional year metadata aligned exactly to ``data``. When
                supplied, the log includes the same metrics for each year after
                the aggregate metrics. If any value is missing, yearly metrics
                are skipped. These values are not model features.

        Returns:
            A dictionary with sample counts, metrics, and output paths.

        Raises:
            TypeError: If an input has an invalid type.
            ValueError: If an input has an invalid value, the output paths
                resolve to the same location, true labels are missing, or the
                predictor output is invalid.
        """
        if not isinstance(split_name, str):
            raise TypeError("split_name must be a string.")
        if not split_name.strip():
            raise ValueError("split_name must contain non-whitespace characters.")
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame.")
        if not isinstance(y_name, str):
            raise TypeError("y_name must be a string.")
        if not y_name.strip():
            raise ValueError("y_name must contain non-whitespace characters.")
        if type(decision_threshold) is not float:
            raise TypeError("decision_threshold must be a float.")
        if not 0.0 <= decision_threshold <= 1.0:
            raise ValueError("decision_threshold must be between 0.0 and 1.0.")
        for name, path in (
            ("prediction_csv_path", prediction_csv_path),
            ("pr_curve_path", pr_curve_path),
        ):
            if not isinstance(path, Path):
                raise TypeError(f"{name} must be a pathlib.Path.")
        if prediction_csv_path.resolve() == pr_curve_path.resolve():
            raise ValueError(
                "prediction_csv_path and pr_curve_path must resolve to distinct "
                "locations."
            )
        if data.empty:
            raise ValueError("data must not be empty.")
        if y_name not in data.columns:
            raise ValueError(f"data is missing label column: {y_name}")
        y_true = data[y_name]
        if y_true.isna().any():
            raise ValueError("true labels must not contain missing values.")
        if year_values is not None:
            if not isinstance(year_values, pd.Series):
                raise TypeError("year_values must be a pandas Series or None.")
            if not year_values.index.equals(data.index):
                raise ValueError("year_values index must exactly match data index.")

        probability_data = self._predict_proba(data)
        positive_scores = self._positive_scores(probability_data)
        y_true_binary = y_true.eq(cast(Any, self.positive_class))
        y_pred_binary = positive_scores > decision_threshold
        # Collapse all non-positive predictions to the configured background label.
        y_pred = pd.Series(
            [
                self.positive_class if is_positive else self.background_label
                for is_positive in y_pred_binary
            ],
            index=data.index,
            name="predicted_label",
        )

        background_probability = (
            probability_data[self.background_label]
            if self.background_label in probability_data.columns
            else pd.Series(pd.NA, index=data.index)
        )

        # Keep the CSV contract small and positive-class oriented.
        prediction_data = pd.DataFrame(
            {
                "label": y_true,
                "predicted_label": y_pred,
                "positive_probability": positive_scores,
                "background_probability": background_probability,
                "decision_threshold": decision_threshold,
                "TP": y_true_binary & y_pred_binary,
                "FP": ~y_true_binary & y_pred_binary,
                "FN": y_true_binary & ~y_pred_binary,
                "TN": ~y_true_binary & ~y_pred_binary,
            }
        )
        prediction_csv_path.parent.mkdir(parents=True, exist_ok=True)
        prediction_data.to_csv(prediction_csv_path, index=False)

        groups: list[tuple[str, pd.Series]] = [
            ("Overall", pd.Series(True, index=data.index))
        ]
        if year_values is not None and not year_values.isna().any():
            unique_years = year_values.unique().tolist()
            try:
                unique_years.sort()
            except TypeError:
                unique_years.sort(key=str)

            for year in unique_years:
                groups.append((f"Year {year}", year_values.eq(year)))

        overall_metrics: dict[str, float] | None = None
        log_blocks: list[str] = []
        for group_name, group_mask in groups:
            current_y_true = y_true_binary.loc[group_mask]
            current_y_pred = y_pred_binary.loc[group_mask]
            current_scores = positive_scores.loc[group_mask]
            average_precision = (
                float(average_precision_score(current_y_true, current_scores))
                if current_y_true.any()
                else 0.0
            )
            metrics = {
                "average_precision": average_precision,
                "precision": float(
                    precision_score(current_y_true, current_y_pred, zero_division=0)
                ),
                "recall": float(
                    recall_score(current_y_true, current_y_pred, zero_division=0)
                ),
                "f1": float(f1_score(current_y_true, current_y_pred, zero_division=0)),
                "accuracy": float(accuracy_score(current_y_true, current_y_pred)),
                "pr_baseline": float(current_y_true.mean()),
            }
            if group_name == "Overall":
                overall_metrics = metrics
            log_blocks.append(
                f"=== {split_name} Evaluation: {group_name} ===\n"
                f"Samples: {len(current_y_true)}\n"
                f"Positive samples: {int(current_y_true.sum())}\n"
                f"AP: {metrics['average_precision']:.6f}\n"
                f"Pre: {metrics['precision']:.6f}\n"
                f"Recall: {metrics['recall']:.6f}\n"
                f"F1: {metrics['f1']:.6f}\n"
                f"Accuracy: {metrics['accuracy']:.6f}"
            )

        logger.info("\n\n".join(log_blocks))

        self._save_positive_pr_curve(
            y_true_binary=y_true_binary,
            positive_scores=positive_scores,
            decision_threshold=decision_threshold,
            output_path=pr_curve_path,
            split_name=split_name,
        )
        return {
            "split_name": split_name,
            "sample_count": len(data),
            "positive_count": int(y_true_binary.sum()),
            **cast(dict[str, float], overall_metrics),
            "prediction_csv_path": prediction_csv_path,
            "pr_curve_path": pr_curve_path,
        }

    def _predict_proba(self, data: pd.DataFrame) -> pd.DataFrame:
        """Return predictor probabilities as a DataFrame indexed like data."""
        probability_data = self.predictor.predict_proba(data, as_multiclass=True)
        if not isinstance(probability_data, pd.DataFrame):
            probability_data = pd.DataFrame(probability_data, index=data.index)
        elif not probability_data.index.equals(data.index):
            raise ValueError(
                "probability DataFrame index must exactly match data index."
            )
        return probability_data

    def _positive_scores(self, probability_data: pd.DataFrame) -> pd.Series:
        """Return the configured positive-class probability series."""
        if self.positive_class not in probability_data.columns:
            raise ValueError(f"probability column {self.positive_class!r} is missing.")
        positive_scores = probability_data[self.positive_class]
        if not isinstance(positive_scores, pd.Series):
            raise ValueError(
                f"probability column {self.positive_class!r} must be unique."
            )
        if positive_scores.isna().any():
            raise ValueError(
                "positive-class probabilities must not contain missing values."
            )
        if not pd.api.types.is_numeric_dtype(positive_scores.dtype):
            raise TypeError("positive-class probabilities must be numeric.")

        probability_values = positive_scores.to_numpy(dtype=float)
        if not np.isfinite(probability_values).all():
            raise ValueError("positive-class probabilities must be finite.")
        if ((probability_values < 0.0) | (probability_values > 1.0)).any():
            raise ValueError(
                "positive-class probabilities must be between 0.0 and 1.0."
            )
        return positive_scores

    def _save_positive_pr_curve(
        self,
        *,
        y_true_binary: pd.Series,
        positive_scores: pd.Series,
        decision_threshold: float,
        output_path: Path,
        split_name: str,
    ) -> None:
        """Save the positive-class PR curve with the decision-threshold point."""
        precision, recall, _thresholds = precision_recall_curve(
            y_true_binary,
            positive_scores,
        )
        average_precision = float(
            average_precision_score(y_true_binary, positive_scores)
        )
        pr_baseline = float(y_true_binary.mean())
        selected_predictions = positive_scores > decision_threshold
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
            label=f"Threshold={decision_threshold:.3f}",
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
