"""Evaluate fitted multiclass predictors and save compact diagnostics."""

from __future__ import annotations

import logging
from collections.abc import Hashable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)


logger = logging.getLogger(__name__)


class MulticlassEvaluator:
    """Evaluate a fitted predictor using its multiclass probabilities.

    Args:
        predictor: Fitted predictor with a callable ``predict_proba`` method and
            an ordered ``class_labels`` sequence.

    Raises:
        TypeError: If ``class_labels`` is not a valid sequence of hashable labels.
        ValueError: If the predictor interface or class labels are invalid.
    """

    def __init__(self, *, predictor: Any) -> None:
        if not callable(getattr(predictor, "predict_proba", None)):
            raise ValueError("predictor must provide a callable predict_proba method.")

        class_labels = getattr(predictor, "class_labels", None)
        if not isinstance(class_labels, Sequence) or isinstance(
            class_labels, (str, bytes)
        ):
            raise TypeError("predictor.class_labels must be an ordered sequence.")
        if len(class_labels) < 2:
            raise ValueError(
                "predictor.class_labels must contain at least two classes."
            )

        validated_labels: list[Hashable] = []
        for label in class_labels:
            try:
                hash(label)
            except TypeError as exc:
                raise TypeError(
                    "predictor.class_labels must contain hashable labels."
                ) from exc
            missing_label = pd.isna(label)
            if label is pd.NA or (
                isinstance(missing_label, (bool, np.bool_)) and missing_label
            ):
                raise ValueError(
                    "predictor.class_labels must not contain missing labels."
                )
            validated_labels.append(label)
        if len(set(validated_labels)) != len(validated_labels):
            raise ValueError("predictor.class_labels must not contain duplicates.")

        self.predictor = predictor
        self.class_labels = tuple(validated_labels)

    def evaluate(
        self,
        *,
        split_name: str,
        data: pd.DataFrame,
        y_name: str,
        prediction_csv_path: Path,
        per_class_csv_path: Path,
        confusion_matrix_csv_path: Path,
        top_confusion_pairs_csv_path: Path,
    ) -> dict[str, Any]:
        """Evaluate one split and save compact prediction diagnostics.

        Top-3 and top-5 accuracy use all available classes when the predictor
        has fewer than three or five classes, respectively.
        """
        self._validate_inputs(
            split_name=split_name,
            data=data,
            y_name=y_name,
            output_paths={
                "prediction_csv_path": prediction_csv_path,
                "per_class_csv_path": per_class_csv_path,
                "confusion_matrix_csv_path": confusion_matrix_csv_path,
                "top_confusion_pairs_csv_path": top_confusion_pairs_csv_path,
            },
        )

        y_true = data[y_name]
        self._validate_true_labels(y_true)
        probability_data = self._predict_probabilities(data)
        probability_values = probability_data.to_numpy(dtype=float)
        ranked_indices = np.argsort(-probability_values, axis=1, kind="stable")
        predicted_indices = ranked_indices[:, 0]
        predicted_labels = np.asarray(self.class_labels, dtype=object)[
            predicted_indices
        ]
        predicted_probabilities = probability_values[
            np.arange(len(data)), predicted_indices
        ]

        y_true_values = y_true.to_numpy()
        accuracy = float(accuracy_score(y_true_values, predicted_labels))
        observed_labels = [
            label for label in self.class_labels if label in set(y_true_values)
        ]
        balanced_accuracy = float(
            recall_score(
                y_true_values,
                predicted_labels,
                labels=observed_labels,
                average="macro",
                zero_division=0,
            )
        )
        macro_f1 = float(
            f1_score(
                y_true_values,
                predicted_labels,
                labels=self.class_labels,
                average="macro",
                zero_division=0,
            )
        )
        weighted_f1 = float(
            f1_score(
                y_true_values,
                predicted_labels,
                labels=self.class_labels,
                average="weighted",
                zero_division=0,
            )
        )
        macro_precision = float(
            precision_score(
                y_true_values,
                predicted_labels,
                labels=self.class_labels,
                average="macro",
                zero_division=0,
            )
        )
        macro_recall = float(
            recall_score(
                y_true_values,
                predicted_labels,
                labels=self.class_labels,
                average="macro",
                zero_division=0,
            )
        )
        label_indices = {label: index for index, label in enumerate(self.class_labels)}
        y_true_indices = np.asarray([label_indices[label] for label in y_true_values])
        multiclass_log_loss = float(
            log_loss(
                y_true_indices,
                probability_values,
                labels=range(len(self.class_labels)),
            )
        )
        top_3_accuracy = self._top_k_accuracy(
            y_true_values, ranked_indices, requested_k=3
        )
        top_5_accuracy = self._top_k_accuracy(
            y_true_values, ranked_indices, requested_k=5
        )

        prediction_data = self._prediction_data(
            y_true=y_true,
            predicted_labels=predicted_labels,
            predicted_probabilities=predicted_probabilities,
            probability_values=probability_values,
            ranked_indices=ranked_indices,
        )
        per_class_data = self._per_class_data(y_true_values, predicted_labels)
        confusion_data, top_confusion_pairs = self._confusion_data(
            y_true_values, predicted_labels
        )

        outputs = (
            (prediction_csv_path, prediction_data, False),
            (per_class_csv_path, per_class_data, False),
            (confusion_matrix_csv_path, confusion_data, True),
            (top_confusion_pairs_csv_path, top_confusion_pairs, False),
        )
        for output_path, output_data, include_index in outputs:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_data.to_csv(output_path, index=include_index)

        result = {
            "split_name": split_name,
            "sample_count": len(data),
            "class_count": len(self.class_labels),
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "log_loss": multiclass_log_loss,
            "top_3_accuracy": top_3_accuracy,
            "top_5_accuracy": top_5_accuracy,
            "prediction_csv_path": prediction_csv_path,
            "per_class_csv_path": per_class_csv_path,
            "confusion_matrix_csv_path": confusion_matrix_csv_path,
            "top_confusion_pairs_csv_path": top_confusion_pairs_csv_path,
        }
        logger.info(
            "Evaluated %s: samples=%d, classes=%d, accuracy=%.6f, "
            "balanced_accuracy=%.6f, macro_f1=%.6f, log_loss=%.6f",
            split_name,
            len(data),
            len(self.class_labels),
            accuracy,
            balanced_accuracy,
            macro_f1,
            multiclass_log_loss,
        )
        return result

    def _validate_inputs(
        self,
        *,
        split_name: str,
        data: pd.DataFrame,
        y_name: str,
        output_paths: dict[str, Path],
    ) -> None:
        for name, value in (("split_name", split_name), ("y_name", y_name)):
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a string.")
            if not value.strip():
                raise ValueError(f"{name} must contain non-whitespace characters.")
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame.")
        for name, output_path in output_paths.items():
            if not isinstance(output_path, Path):
                raise TypeError(f"{name} must be a pathlib.Path.")
        if len(set(output_paths.values())) != len(output_paths):
            raise ValueError("output paths must be distinct.")
        if data.empty:
            raise ValueError("data must not be empty.")
        if y_name not in data.columns:
            raise ValueError(f"data is missing label column: {y_name}")
        if not data.index.is_unique:
            raise ValueError("data index must be unique.")

    def _validate_true_labels(self, y_true: pd.Series) -> None:
        if y_true.isna().any():
            raise ValueError("true labels must not contain missing values.")
        known_labels = set(self.class_labels)
        unknown_labels = [
            label for label in pd.unique(y_true) if label not in known_labels
        ]
        if unknown_labels:
            raise ValueError(
                f"true labels contain classes unknown to the predictor: {unknown_labels!r}"
            )

    def _predict_probabilities(self, data: pd.DataFrame) -> pd.DataFrame:
        probability_data = self.predictor.predict_proba(data, as_multiclass=True)
        if not isinstance(probability_data, pd.DataFrame):
            raise TypeError("predictor.predict_proba must return a pandas DataFrame.")
        if not probability_data.index.equals(data.index):
            raise ValueError(
                "probability DataFrame index must exactly match data index."
            )
        if probability_data.columns.tolist() != list(self.class_labels):
            raise ValueError(
                "probability columns must exactly match predictor.class_labels order."
            )
        try:
            probability_values = probability_data.to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise TypeError("probability values must be numeric.") from exc
        if not np.isfinite(probability_values).all():
            raise ValueError("probability values must be finite.")
        if ((probability_values < 0.0) | (probability_values > 1.0)).any():
            raise ValueError("probability values must be between 0.0 and 1.0.")
        if not np.allclose(probability_values.sum(axis=1), 1.0, rtol=1e-7, atol=1e-8):
            raise ValueError("each probability row must sum to 1.0.")
        return probability_data

    def _top_k_accuracy(
        self,
        y_true: np.ndarray,
        ranked_indices: np.ndarray,
        *,
        requested_k: int,
    ) -> float:
        effective_k = min(requested_k, len(self.class_labels))
        ranked_labels = np.asarray(self.class_labels, dtype=object)[
            ranked_indices[:, :effective_k]
        ]
        return float(np.mean((ranked_labels == y_true[:, None]).any(axis=1)))

    def _prediction_data(
        self,
        *,
        y_true: pd.Series,
        predicted_labels: np.ndarray,
        predicted_probabilities: np.ndarray,
        probability_values: np.ndarray,
        ranked_indices: np.ndarray,
    ) -> pd.DataFrame:
        prediction_data = pd.DataFrame(
            {
                "true_label": y_true.to_numpy(),
                "predicted_label": predicted_labels,
                "predicted_probability": predicted_probabilities,
                "is_correct": y_true.to_numpy() == predicted_labels,
            }
        )
        class_labels = np.asarray(self.class_labels, dtype=object)
        for rank in range(1, 6):
            label_column = f"rank_{rank}_label"
            probability_column = f"rank_{rank}_probability"
            if rank <= len(self.class_labels):
                rank_indices = ranked_indices[:, rank - 1]
                prediction_data[label_column] = class_labels[rank_indices]
                prediction_data[probability_column] = probability_values[
                    np.arange(len(y_true)), rank_indices
                ]
            else:
                prediction_data[label_column] = pd.NA
                prediction_data[probability_column] = pd.Series(
                    pd.NA, index=prediction_data.index, dtype="Float64"
                )
        return prediction_data

    def _per_class_data(
        self, y_true: np.ndarray, predicted_labels: np.ndarray
    ) -> pd.DataFrame:
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true,
            predicted_labels,
            labels=self.class_labels,
            zero_division=0,
        )
        return pd.DataFrame(
            {
                "class_label": self.class_labels,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support.astype(int),
            }
        )

    def _confusion_data(
        self, y_true: np.ndarray, predicted_labels: np.ndarray
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        matrix = confusion_matrix(y_true, predicted_labels, labels=self.class_labels)
        confusion_data = pd.DataFrame(
            matrix,
            index=pd.Index(self.class_labels, name="true_label"),
            columns=pd.Index(self.class_labels, name="predicted_label"),
        )
        pairs = [
            {
                "true_label": true_label,
                "predicted_label": predicted_label,
                "count": int(matrix[true_index, predicted_index]),
            }
            for true_index, true_label in enumerate(self.class_labels)
            for predicted_index, predicted_label in enumerate(self.class_labels)
            if true_index != predicted_index and matrix[true_index, predicted_index] > 0
        ]
        top_confusion_pairs = pd.DataFrame(
            pairs, columns=["true_label", "predicted_label", "count"]
        )
        if not top_confusion_pairs.empty:
            top_confusion_pairs = top_confusion_pairs.sort_values(
                by="count", ascending=False, kind="stable", ignore_index=True
            )
        return confusion_data, top_confusion_pairs
