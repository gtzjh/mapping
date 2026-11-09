"""Evaluate multiclass predictions overall and by year.

1. 对传入的训练集或测试集预测一次，取最大概率类别，
   分别统计总体及各年份结果。
2. 汇总指标：support、OA，以及宏平均 AP、recall、precision、F1。
3. 类别指标：support、AP、recall、precision、F1。
   AP 使用类别概率，按一类对其余类别计算。
4. 宏平均包含全部模型类别（含 background）；缺失类别指标记 0。
5. 空年度保留记录，support 为 0，其余指标留空；年份仅用于分组。
6. 保存 5 个 CSV：汇总指标表、类别指标表、预测明细，
   整体混淆矩阵、误分类组合。
   预测明细含 ID、年份、是否正确及前 5 名类别和概率；
   类别不足 5 个时补 NA。误分类组合保留全部非零非对角组合，
   按数量降序，不截断。
7. 返回结果中的 balanced_accuracy 仅对 support > 0 的类别
   取 recall 平均，口径不同于宏平均 recall，且不写入 CSV。
"""

from __future__ import annotations

from collections.abc import Sequence
import logging
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.metrics import average_precision_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_recall_fscore_support

logger = logging.getLogger(__name__)

PROBABILITY_SUM_RTOL = 1e-5  # Allow ordinary float32 softmax rounding.
PROBABILITY_SUM_ATOL = 1e-8


class MulticlassEvaluator:
    """Evaluate a fitted predictor using its multiclass probabilities.

    Args:
        predictor: Fitted predictor with ``predict_proba`` and an
            ordered ``class_labels`` sequence.

    Raises:
        ValueError: If ``class_labels`` has fewer than two classes or
            contains duplicates. Unhashable labels naturally raise
            ``TypeError`` when building the underlying set.
    """

    def __init__(self, *, predictor: Any) -> None:
        """Store the predictor and its validated class order."""
        class_labels = tuple(predictor.class_labels)
        if len(class_labels) < 2 or len(set(class_labels)) != len(
            class_labels
        ):
            raise ValueError(
                "predictor.class_labels must contain at least two "
                "unique classes."
            )
        self.predictor = predictor
        self.class_labels = class_labels

    def _validate(
        self,
        *,
        data: pd.DataFrame,
        y_name: str,
        year_values: pd.Series,
        evaluation_years: Sequence[int],
        output_paths: Sequence[Path],
    ) -> tuple[int, ...]:
        """Validate metadata and return sorted unique years."""
        if (
            data.empty
            or not data.index.is_unique
            or len(set(output_paths)) != len(output_paths)
        ):
            raise ValueError(
                "data must be nonempty with a unique index, and output paths "
                "must be distinct."
            )
        if not data[y_name].isin(self.class_labels).all():
            raise ValueError(
                "true labels must be known predictor classes and not missing."
            )
        configured = set(evaluation_years or ())
        invalid_configured_years = not configured or any(
            isinstance(year, (bool, np.bool_))
            or not isinstance(year, Integral)
            or year <= 0
            for year in configured
        )
        if (
            invalid_configured_years
            or not isinstance(year_values, pd.Series)
            or not year_values.index.equals(data.index)
            or not pd.api.types.is_integer_dtype(year_values)
            or not set(year_values).issubset(configured)
        ):
            raise ValueError(
                "year_values must be integer years aligned with data and "
                "covered by positive integer evaluation_years."
            )
        return tuple(sorted(int(year) for year in configured))

    def evaluate(  # pylint: disable=too-many-arguments
        self,
        *,
        split_name: str,
        data: pd.DataFrame,
        y_name: str,
        year_values: pd.Series,
        evaluation_years: Sequence[int],
        metrics_csv_path: Path,
        prediction_csv_path: Path,
        per_class_csv_path: Path,
        confusion_matrix_csv_path: Path,
        top_confusion_pairs_csv_path: Path,
    ) -> dict[str, Any]:
        """Evaluate overall and annual groups with one prediction.

        Year metadata must align exactly with data and stays outside
        features.
        Configured years include empty years; CSV macro metrics use all
        classes.

        Returns:
            Summary metrics and the five CSV output paths.
        """
        output_paths = (
            metrics_csv_path,
            prediction_csv_path,
            per_class_csv_path,
            confusion_matrix_csv_path,
            top_confusion_pairs_csv_path,
        )
        normalized_years = self._validate(
            data=data,
            y_name=y_name,
            year_values=year_values,
            evaluation_years=evaluation_years,
            output_paths=output_paths,
        )
        tables = self._evaluation_tables(
            data, y_name, year_values, normalized_years
        )
        self._write_reports(tables, output_paths)
        return self._evaluation_result(
            split_name, len(data), tables, output_paths
        )

    def _evaluation_tables(
        self,
        data: pd.DataFrame,
        y_name: str,
        year_values: pd.Series,
        evaluation_years: tuple[int, ...],
    ) -> dict[str, pd.DataFrame]:
        """Build five reports from one probability prediction."""
        y_true = data[y_name]
        probability_values = self._predict_probabilities(data)
        ranked_indices = np.argsort(-probability_values, axis=1, kind="stable")
        predicted_labels = np.asarray(self.class_labels, dtype=object)[
            ranked_indices[:, 0]
        ]
        y_true_values = y_true.to_numpy()
        metrics_data, per_class_data = self._grouped_reports(
            y_true=y_true_values,
            predicted_labels=predicted_labels,
            probability_values=probability_values,
            year_values=year_values,
            evaluation_years=evaluation_years,
        )
        prediction_data = self._prediction_data(
            y_true=y_true,
            predicted_labels=predicted_labels,
            predicted_probabilities=probability_values[
                np.arange(len(data)), ranked_indices[:, 0]
            ],
            probability_values=probability_values,
            ranked_indices=ranked_indices,
        )
        prediction_data.insert(0, "year", year_values.to_numpy())
        prediction_data.insert(0, "id", data.index.to_numpy())
        confusion_data, top_confusion_pairs = self._confusion_data(
            y_true_values, predicted_labels
        )
        return {
            "metrics": metrics_data,
            "predictions": prediction_data,
            "per_class": per_class_data,
            "confusion": confusion_data,
            "top_confusion_pairs": top_confusion_pairs,
        }

    @staticmethod
    def _write_reports(
        tables: dict[str, pd.DataFrame], output_paths: Sequence[Path]
    ) -> None:
        """Write reports in order with their original CSV indexes."""
        for output_path, name in zip(output_paths, tables):
            output_path.parent.mkdir(parents=True, exist_ok=True)
            tables[name].to_csv(output_path, index=name == "confusion")

    def _evaluation_result(
        self,
        split_name: str,
        sample_count: int,
        tables: dict[str, pd.DataFrame],
        output_paths: Sequence[Path],
    ) -> dict[str, Any]:
        """Log group metrics and return the summary and paths."""
        overall = tables["metrics"].iloc[0]
        overall_classes = tables["per_class"][
            tables["per_class"]["scope"] == "overall"
        ]
        balanced_accuracy = float(
            overall_classes.loc[
                overall_classes["support"] > 0, "recall"
            ].mean()
        )
        result = {
            "split_name": split_name,
            "sample_count": sample_count,
            "class_count": len(self.class_labels),
            "accuracy": float(overall["OA"]),
            "balanced_accuracy": balanced_accuracy,
            "macro_f1": float(overall["F1"]),
            "macro_precision": float(overall["precision"]),
            "macro_recall": float(overall["recall"]),
            "macro_ap": float(overall["AP"]),
            "metrics_csv_path": output_paths[0],
            "prediction_csv_path": output_paths[1],
            "per_class_csv_path": output_paths[2],
            "confusion_matrix_csv_path": output_paths[3],
            "top_confusion_pairs_csv_path": output_paths[4],
        }
        for row in tables["metrics"].itertuples(index=False):
            if row.scope == "year" and row.support == 0:
                logger.warning(
                    "Evaluation %s has no samples for year=%s; "
                    "metrics are missing.",
                    split_name,
                    row.year,
                )
            logger.info(
                "Evaluated %s: scope=%s, year=%s, support=%d, OA=%.6f, "
                "macro_AP=%.6f, macro_recall=%.6f, "
                "macro_precision=%.6f, macro_F1=%.6f",
                split_name,
                row.scope,
                row.year,
                row.support,
                row.OA,
                row.AP,
                row.recall,
                row.precision,
                row.F1,
            )
        return result

    def _group_metrics(
        self,
        *,
        y_true: np.ndarray,
        predicted_labels: np.ndarray,
        probability_values: np.ndarray,
    ) -> tuple[dict[str, Any], pd.DataFrame]:
        """Compute group and per-class metrics in model order.

        Nonempty groups use all classes, zero undefined metrics, and
        one-vs-rest AP. Empty groups have support zero and all other
        metrics missing.

        Returns:
            The summary dictionary and per-class table.
        """
        if len(y_true) == 0:
            support = np.zeros(len(self.class_labels), dtype=int)
            precision = recall = f1 = average_precision = np.full(
                len(self.class_labels), np.nan
            )
            accuracy = np.nan
        else:
            precision, recall, f1, support = precision_recall_fscore_support(
                y_true,
                predicted_labels,
                labels=self.class_labels,
                zero_division=0,
            )
            average_precision = np.asarray(
                [
                    float(
                        average_precision_score(
                            y_true == label, probability_values[:, class_index]
                        )
                    )
                    if support[class_index] > 0
                    else 0.0
                    for class_index, label in enumerate(self.class_labels)
                ]
            )
            accuracy = float(accuracy_score(y_true, predicted_labels))
        per_class = pd.DataFrame(
            {
                "class_label": self.class_labels,
                "support": support.astype(int),
                "AP": average_precision,
                "recall": recall,
                "precision": precision,
                "F1": f1,
            }
        )
        summary = {
            "support": len(y_true),
            "OA": accuracy,
            "AP": float(average_precision.mean()),
            "recall": float(recall.mean()),
            "precision": float(precision.mean()),
            "F1": float(f1.mean()),
        }
        return summary, per_class

    def _grouped_reports(
        self,
        *,
        y_true: np.ndarray,
        predicted_labels: np.ndarray,
        probability_values: np.ndarray,
        year_values: pd.Series,
        evaluation_years: tuple[int, ...],
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Assemble overall and annual metric tables.

        Summary columns: scope, year, support, OA, AP, recall,
        precision, F1.
        Class columns: scope, year, class_label, support, AP, recall,
        precision, F1.

        Returns:
            Overall and annual summary and per-class tables.
        """
        summary_rows = []
        class_frames = []
        groups = [("overall", "", np.ones(len(y_true), dtype=bool))]
        groups.extend(
            ("year", year, year_values.to_numpy() == year)
            for year in evaluation_years
        )
        for scope, year, mask in groups:
            summary, per_class = self._group_metrics(
                y_true=y_true[mask],
                predicted_labels=predicted_labels[mask],
                probability_values=probability_values[mask],
            )
            summary_rows.append({"scope": scope, "year": year, **summary})
            per_class.insert(0, "year", year)
            per_class.insert(0, "scope", scope)
            class_frames.append(per_class)
        return pd.DataFrame(summary_rows), pd.concat(
            class_frames, ignore_index=True
        )

    def _predict_probabilities(self, data: pd.DataFrame) -> np.ndarray:
        probability_data = self.predictor.predict_proba(
            data, as_multiclass=True
        )
        if not probability_data.index.equals(data.index) or (
            probability_data.columns.tolist() != list(self.class_labels)
        ):
            raise ValueError(
                "probability index and columns must exactly match data index "
                "and predictor.class_labels order."
            )
        probability_values = probability_data.to_numpy(dtype=float)
        if not (
            (probability_values >= 0.0) & (probability_values <= 1.0)
        ).all():
            raise ValueError(
                "probability values must be finite and between 0.0 and 1.0."
            )
        probability_sums = probability_values.sum(axis=1)
        if not np.allclose(
            probability_sums,
            1.0,
            rtol=PROBABILITY_SUM_RTOL,
            atol=PROBABILITY_SUM_ATOL,
        ):
            maximum_deviation = float(np.max(np.abs(probability_sums - 1.0)))
            logger.warning(
                "Probability rows do not sum to 1.0 within floating-point "
                "tolerance (rtol=%g, atol=%g); maximum deviation=%g. "
                "Continuing evaluation.",
                PROBABILITY_SUM_RTOL,
                PROBABILITY_SUM_ATOL,
                maximum_deviation,
            )
        return probability_values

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

    def _confusion_data(
        self, y_true: np.ndarray, predicted_labels: np.ndarray
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        matrix = confusion_matrix(
            y_true, predicted_labels, labels=self.class_labels
        )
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
            for predicted_index, predicted_label in enumerate(
                self.class_labels
            )
            if true_index != predicted_index
            and matrix[true_index, predicted_index] > 0
        ]
        top_confusion_pairs = pd.DataFrame(
            pairs, columns=["true_label", "predicted_label", "count"]
        )
        if not top_confusion_pairs.empty:
            top_confusion_pairs = top_confusion_pairs.sort_values(
                by="count", ascending=False, kind="stable", ignore_index=True
            )
        return confusion_data, top_confusion_pairs
