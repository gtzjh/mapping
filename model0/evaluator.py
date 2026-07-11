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
import pandas as pd
from imblearn.metrics import classification_report_imbalanced
from sklearn.metrics import (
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
        actual_species: pd.Series | None = None,
        confusion_table_path: Path | None = None,
    ) -> dict[str, Any]:
        """Evaluate one split and optionally save species error tables.

        Args:
            split_name: Non-empty name used in logs and plot titles.
            data: Non-empty split data containing the label column.
            y_name: Name of the label column in ``data``.
            decision_threshold: Strict float threshold in ``[0.0, 1.0]``.
                Predictions use AutoGluon's positive-class rule:
                ``positive_probability > decision_threshold``.
            prediction_csv_path: Output path for per-sample predictions.
            pr_curve_path: Output path for the positive-class PR curve image.
            actual_species: Optional real species labels, indexed exactly like
                ``data``. Used only to group test errors.
            confusion_table_path: Optional output directory containing taxon error
                tables.

        Returns:
            A dictionary with sample counts, metrics, and output paths.

        Raises:
            TypeError: If an input has an invalid type.
            ValueError: If an input has an invalid value or the predictor
                output lacks the positive-class probability column.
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
        if (actual_species is None) != (confusion_table_path is None):
            raise ValueError(
                "actual_species and confusion_table_path must be provided together."
            )
        if actual_species is not None and not isinstance(actual_species, pd.Series):
            raise TypeError("actual_species must be a pandas Series.")
        if confusion_table_path is not None and not isinstance(
            confusion_table_path, Path
        ):
            raise TypeError("confusion_table_path must be a pathlib.Path.")
        if data.empty:
            raise ValueError("data must not be empty.")
        if y_name not in data.columns:
            raise ValueError(f"data is missing label column: {y_name}")
        if actual_species is not None and not actual_species.index.equals(data.index):
            raise ValueError("actual_species index must exactly match data.index.")

        probability_data = self._predict_proba(data)
        positive_scores = self._positive_scores(probability_data)
        y_true = data[y_name]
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

        average_precision = float(
            average_precision_score(y_true_binary, positive_scores)
        )
        pr_baseline = float(y_true_binary.mean())
        precision = float(
            precision_score(y_true_binary, y_pred_binary, zero_division=0)
        )
        recall = float(recall_score(y_true_binary, y_pred_binary, zero_division=0))
        f1 = float(f1_score(y_true_binary, y_pred_binary, zero_division=0))
        report = classification_report_imbalanced(
            y_true_binary,
            y_pred_binary,
            labels=[False, True],
            target_names=[str(self.background_label), str(self.positive_class)],
            zero_division=0,
        )

        confusion_table_log = ""
        if actual_species is not None and confusion_table_path is not None:
            confused_taxa_path = confusion_table_path / "confused_taxa.csv"
            missed_taxa_path = confusion_table_path / "missed_taxa.csv"
            self._save_confused_species_table(
                actual_species=actual_species,
                y_true_binary=y_true_binary,
                y_pred_binary=y_pred_binary,
                output_path=confused_taxa_path,
            )
            self._save_missed_species_table(
                actual_species=actual_species,
                y_true_binary=y_true_binary,
                y_pred_binary=y_pred_binary,
                output_path=missed_taxa_path,
            )
            confusion_table_log = (
                f"\nSaved confused taxa to {confused_taxa_path}"
                f"\nSaved missed taxa to {missed_taxa_path}"
            )

        # Log aggregate metrics only; per-sample outputs stay in the CSV.
        logger.info(
            f"=== {split_name} Evaluation ===\n"
            f"Decision threshold: {decision_threshold:.6f}\n"
            f"Samples: {len(data)}\n"
            f"Positive samples: {int(y_true_binary.sum())}\n"
            f"Average precision: {average_precision:.6f}\n"
            f"PR baseline: {pr_baseline:.6f}\n"
            f"Precision: {precision:.6f}\n"
            f"Recall: {recall:.6f}\n"
            f"F1: {f1:.6f}\n\n"
            f"{report}\n"
            f"Saved predictions to {prediction_csv_path}\n"
            f"Saved PR curve to {pr_curve_path}"
            f"{confusion_table_log}"
        )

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
            "average_precision": average_precision,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "pr_baseline": pr_baseline,
            "prediction_csv_path": prediction_csv_path,
            "pr_curve_path": pr_curve_path,
            "confusion_table_path": confusion_table_path,
        }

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

    def _save_confused_species_table(
        self,
        *,
        actual_species: pd.Series,
        y_true_binary: pd.Series,
        y_pred_binary: pd.Series,
        output_path: Path,
    ) -> None:
        """Save false positives grouped by the records' real species."""
        columns = [
            "actual_species",
            "sample_count",
            "confused_count",
            "confusion_rate",
        ]
        non_target = ~y_true_binary
        rows = pd.DataFrame(
            {
                "actual_species": actual_species[non_target],
                "is_confused": y_pred_binary[non_target],
            }
        )
        if rows.empty:
            confused_taxa = pd.DataFrame(columns=columns)
        else:
            confused_taxa = (
                rows.groupby(
                    "actual_species",
                    dropna=False,
                    sort=False,
                    observed=True,
                )["is_confused"]
                .agg(sample_count="size", confused_count="sum")
                .reset_index()
            )
            confused_taxa = confused_taxa.loc[
                confused_taxa["confused_count"] > 0
            ].copy()
            confused_taxa["confusion_rate"] = (
                confused_taxa["confused_count"] / confused_taxa["sample_count"]
            )
            confused_taxa = confused_taxa[columns].sort_values(
                ["confusion_rate", "confused_count"],
                ascending=False,
                kind="stable",
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        confused_taxa.to_csv(output_path, index=False)

    def _save_missed_species_table(
        self,
        *,
        actual_species: pd.Series,
        y_true_binary: pd.Series,
        y_pred_binary: pd.Series,
        output_path: Path,
    ) -> None:
        """Save false negatives grouped by the records' real species."""
        columns = [
            "actual_species",
            "sample_count",
            "missed_count",
            "miss_rate",
        ]
        rows = pd.DataFrame(
            {
                "actual_species": actual_species[y_true_binary],
                "is_missed": ~y_pred_binary[y_true_binary],
            }
        )
        if rows.empty:
            missed_taxa = pd.DataFrame(columns=columns)
        else:
            missed_taxa = (
                rows.groupby(
                    "actual_species",
                    dropna=False,
                    sort=False,
                    observed=True,
                )["is_missed"]
                .agg(sample_count="size", missed_count="sum")
                .reset_index()
            )
            missed_taxa = missed_taxa.loc[missed_taxa["missed_count"] > 0].copy()
            missed_taxa["miss_rate"] = (
                missed_taxa["missed_count"] / missed_taxa["sample_count"]
            )
            missed_taxa = missed_taxa[columns].sort_values(
                ["miss_rate", "missed_count"],
                ascending=False,
                kind="stable",
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        missed_taxa.to_csv(output_path, index=False)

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
