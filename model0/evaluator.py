"""Evaluate model probabilities overall and by year.

1. 仅用测试集的 64 个特征预测一次, 取最大概率类别,
   分别统计总体及各年份结果。
2. 汇总指标包括 support、OA 以及宏平均 AP、recall、precision、F1。
3. 类别指标包括 support、AP、recall、precision、F1。
   AP 使用类别概率, 按一类对其余类别计算。
4. 宏平均包含全部模型类别 (含 background)。缺失类别指标记 0。
5. 空年度保留记录, support 为 0, 其余指标留空。年份仅用于分组。
6. 保存 8 个 CSV, 分别是汇总指标表、类别指标表、预测明细、
   目标及科属种四张混淆矩阵和误分类组合。
   预测明细含 ID、年份、是否正确、前 5 名类别和概率及各层级真值和预测。
   预测的层级只由教师训练行解释, 下级与不明确的上级记为未解析。
   类别不足 5 个时补 NA。误分类组合保留全部非零非对角组合,
   按数量降序排列。
7. 返回结果中的 balanced_accuracy 仅对 support > 0 的类别
   取 recall 平均, 口径不同于宏平均 recall, 且不写入 CSV。
"""

from __future__ import annotations

import logging
from pathlib import Path
from time import perf_counter
from typing import Any

from autogluon.tabular import TabularPredictor
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.metrics import average_precision_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_recall_fscore_support
import torch

from model0.data_loader import FEATURE_COLUMNS

logger = logging.getLogger(__name__)

PROBABILITY_SUM_RTOL = 1e-5  # Allow ordinary float32 softmax rounding.
PROBABILITY_SUM_ATOL = 1e-8
MIN_CLASS_COUNT = 2
RANKS = ("family", "genus", "species")
UNRESOLVED = "未解析"
BACKGROUND = "background"


def synchronize_cuda() -> None:
    """Synchronize available CUDA work around measured predictions."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def evaluate(
    *,
    predictor: TabularPredictor,
    data: pd.DataFrame,
    context: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Evaluate overall and annual groups with one prediction.

    Args:
        predictor: Fitted predictor with an ordered ``class_labels``
            sequence. Its ``predict_proba`` method must return a pandas
            DataFrame.
        data: Evaluation rows including the true-label column.
        context: Split, label column, years and ID-indexed teacher
            and test taxonomy tables.
        output_dir: Directory for the eight CSV reports.

    Returns:
        Metrics, prediction timing and eight CSV output paths.

    Raises:
        ValueError: If classes, row identifiers, target labels,
            teacher ranks or probabilities are inconsistent.
    """
    class_labels = tuple(predictor.class_labels)
    if len(class_labels) < MIN_CLASS_COUNT or len(set(class_labels)) != len(
        class_labels
    ):
        msg = (
            "predictor.class_labels must contain at least two unique classes."
        )
        raise ValueError(msg)
    normalized_years = tuple(
        sorted({int(year) for year in context["evaluation_years"]})
    )
    y_true = data[context["y_name"]]
    teacher = context["teacher_taxonomy"]
    truth = context["test_taxonomy"]
    years = context["year_values"]
    for ids in (teacher.index, data.index):
        if not ids.is_unique or ids.hasnans or "" in ids:
            msg = "Teacher and test IDs must be unique and nonempty."
            raise ValueError(msg)
    for metadata in (truth, years):
        if (
            not metadata.index.is_unique
            or len(metadata) != len(data)
            or not data.index.isin(metadata.index).all()
        ):
            msg = "Evaluation metadata IDs must uniquely match test IDs."
            raise ValueError(msg)
    if not truth.loc[data.index, "target"].eq(y_true).fillna(False).all():
        msg = "Test taxonomy target differs from the evaluation target."
        raise ValueError(msg)
    if missing := set(y_true.unique()).difference(class_labels):
        msg = f"Model is missing test targets: {sorted(missing)}"
        raise ValueError(msg)
    lookup = _taxonomy_lookup(teacher)
    probability_values, prediction_seconds = _predict_probabilities(
        predictor=predictor,
        data=data.loc[:, list(FEATURE_COLUMNS)],
        class_labels=class_labels,
    )
    tables = _evaluation_tables(
        y_true=y_true,
        probability_values=probability_values,
        class_labels=class_labels,
        year_values=years.loc[data.index],
        evaluation_years=normalized_years,
    )
    tables.update(_rank_reports(tables["predictions"], truth, lookup))
    output_paths = _write_reports(tables, output_dir, context["split_name"])
    result = _evaluation_result(
        split_name=context["split_name"],
        sample_count=len(data),
        tables=tables,
        output_paths=output_paths,
        class_labels=class_labels,
    )
    result["prediction_seconds"] = prediction_seconds
    result["rows_per_second"] = (
        len(data) / prediction_seconds if prediction_seconds else None
    )
    return result


def _taxonomy_lookup(teacher: pd.DataFrame) -> pd.DataFrame:
    """Resolve each target using only its teacher rows."""
    groups = teacher.groupby("target", sort=False, observed=True)
    lineages = {
        target: _target_lineage(target, group) for target, group in groups
    }
    return pd.DataFrame.from_dict(lineages, orient="index").rename_axis(
        "target"
    )


def _target_lineage(target: str, group: pd.DataFrame) -> dict[str, str]:
    """Stop at the coarsest matching rank."""
    if target == BACKGROUND:
        return dict.fromkeys(RANKS, BACKGROUND)
    lineage = dict.fromkeys(RANKS, UNRESOLVED)
    for rank in RANKS:
        names = group[rank]
        first = names.iloc[0]
        if (
            pd.isna(first)
            or not first.strip()
            or not names.eq(first).fillna(False).all()
        ):
            logger.warning("Unresolved %s for teacher target %s", rank, target)
            continue
        lineage[rank] = first
        if first == target:
            return lineage
    msg = f"No common taxonomic rank for teacher target {target!r}."
    raise ValueError(msg)


def _rank_reports(
    predictions: pd.DataFrame, truth: pd.DataFrame, lookup: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Compare original test ranks to ranks of the top prediction."""
    rows = truth.loc[predictions["id"]]
    winners = lookup.loc[predictions["predicted_label"]]
    details = predictions.copy()
    reports = {"predictions": details}
    for rank in RANKS:
        actual = (
            rows[rank].astype("string").replace(r"^\s*$", pd.NA, regex=True)
        )
        actual = actual.fillna(UNRESOLVED).mask(
            rows["target"].eq(BACKGROUND), BACKGROUND
        )
        predicted = winners[rank]
        details[f"true_{rank}"] = actual.to_numpy()
        details[f"predicted_{rank}"] = predicted.to_numpy()
        names = set(actual) | set(predicted)
        labels = [
            *sorted(names - {UNRESOLVED, BACKGROUND}),
            UNRESOLVED,
            BACKGROUND,
        ]
        reports[rank] = pd.DataFrame(
            confusion_matrix(actual, predicted, labels=labels),
            index=pd.Index(labels, name=f"true_{rank}"),
            columns=pd.Index(labels, name=f"predicted_{rank}"),
        )
    return reports


def _evaluation_tables(
    *,
    y_true: pd.Series,
    probability_values: np.ndarray,
    class_labels: tuple[Any, ...],
    year_values: pd.Series,
    evaluation_years: tuple[int, ...],
) -> dict[str, pd.DataFrame]:
    """Build five reports from one probability prediction."""
    ranked_indices = np.argsort(-probability_values, axis=1, kind="stable")
    predicted_labels = np.asarray(class_labels, dtype=object)[
        ranked_indices[:, 0]
    ]
    y_true_values = y_true.to_numpy()
    metrics_data, per_class_data = _grouped_reports(
        y_true=y_true_values,
        predicted_labels=predicted_labels,
        probability_values=probability_values,
        year_values=year_values,
        evaluation_years=evaluation_years,
        class_labels=class_labels,
    )
    prediction_data = _prediction_data(
        y_true=y_true,
        predicted_labels=predicted_labels,
        predicted_probabilities=probability_values[
            np.arange(len(y_true)), ranked_indices[:, 0]
        ],
        probability_values=probability_values,
        ranked_indices=ranked_indices,
        class_labels=class_labels,
    )
    prediction_data.insert(0, "year", year_values.to_numpy())
    prediction_data.insert(0, "id", y_true.index.to_numpy())
    confusion_data, top_confusion_pairs = _confusion_data(
        y_true=y_true_values,
        predicted_labels=predicted_labels,
        class_labels=class_labels,
    )
    return {
        "metrics": metrics_data,
        "predictions": prediction_data,
        "per_class": per_class_data,
        "confusion": confusion_data,
        "top_confusion_pairs": top_confusion_pairs,
    }


def _write_reports(
    tables: dict[str, pd.DataFrame], output_dir: Path, split_name: str
) -> dict[str, Path]:
    """Write the reports, retaining row labels on confusion matrices."""
    output_dir.mkdir(parents=True, exist_ok=True)
    names = {
        "metrics": "metrics",
        "predictions": "predictions",
        "per_class": "per_class_metrics",
        "confusion": "confusion_matrix",
        "top_confusion_pairs": "top_confusion_pairs",
        **{rank: f"confusion_matrix_{rank}" for rank in RANKS},
    }
    paths = {}
    for key, name in names.items():
        paths[key] = output_dir / f"{split_name}_{name}.csv"
        tables[key].to_csv(paths[key], index=key in {"confusion", *RANKS})
    return paths


def _evaluation_result(
    *,
    split_name: str,
    sample_count: int,
    tables: dict[str, pd.DataFrame],
    output_paths: dict[str, Path],
    class_labels: tuple[Any, ...],
) -> dict[str, Any]:
    """Log group metrics and return the summary and paths."""
    overall = tables["metrics"].iloc[0]
    overall_classes = tables["per_class"][
        tables["per_class"]["scope"] == "overall"
    ]
    balanced_accuracy = float(
        overall_classes.loc[overall_classes["support"] > 0, "recall"].mean()
    )
    result = {
        "split_name": split_name,
        "sample_count": sample_count,
        "class_count": len(class_labels),
        "accuracy": float(overall["OA"]),
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": float(overall["F1"]),
        "macro_precision": float(overall["precision"]),
        "macro_recall": float(overall["recall"]),
        "macro_ap": float(overall["AP"]),
        "metrics_csv_path": output_paths["metrics"],
        "prediction_csv_path": output_paths["predictions"],
        "per_class_csv_path": output_paths["per_class"],
        "confusion_matrix_csv_path": output_paths["confusion"],
        "top_confusion_pairs_csv_path": output_paths["top_confusion_pairs"],
        **{
            f"{rank}_confusion_matrix_csv_path": output_paths[rank]
            for rank in RANKS
        },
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
    *,
    y_true: np.ndarray,
    predicted_labels: np.ndarray,
    probability_values: np.ndarray,
    class_labels: tuple[Any, ...],
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compute group and per-class metrics in model order.

    Nonempty groups use all classes, zero undefined metrics, and
    one-vs-rest AP. Empty groups have support zero and all other
    metrics missing.

    Returns:
        The summary dictionary and per-class table.
    """
    if len(y_true) == 0:
        support = np.zeros(len(class_labels), dtype=int)
        precision = recall = f1 = average_precision = np.full(
            len(class_labels), np.nan
        )
        accuracy = np.nan
    else:
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true,
            predicted_labels,
            labels=class_labels,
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
                for class_index, label in enumerate(class_labels)
            ]
        )
        accuracy = float(accuracy_score(y_true, predicted_labels))
    per_class = pd.DataFrame(
        {
            "class_label": class_labels,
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
    *,
    y_true: np.ndarray,
    predicted_labels: np.ndarray,
    probability_values: np.ndarray,
    year_values: pd.Series,
    evaluation_years: tuple[int, ...],
    class_labels: tuple[Any, ...],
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
    groups: list[tuple[str, str | int, np.ndarray]] = [
        ("overall", "", np.ones(len(y_true), dtype=bool))
    ]
    groups.extend(
        ("year", year, year_values.to_numpy() == year)
        for year in evaluation_years
    )
    for scope, year, mask in groups:
        summary, per_class = _group_metrics(
            y_true=y_true[mask],
            predicted_labels=predicted_labels[mask],
            probability_values=probability_values[mask],
            class_labels=class_labels,
        )
        summary_rows.append({"scope": scope, "year": year, **summary})
        per_class.insert(0, "year", year)
        per_class.insert(0, "scope", scope)
        class_frames.append(per_class)
    return pd.DataFrame(summary_rows), pd.concat(
        class_frames, ignore_index=True
    )


def _predict_probabilities(
    *,
    predictor: TabularPredictor,
    data: pd.DataFrame,
    class_labels: tuple[Any, ...],
) -> tuple[np.ndarray, float]:
    synchronize_cuda()
    started = perf_counter()
    probability_data = predictor.predict_proba(data, as_multiclass=True)
    synchronize_cuda()
    prediction_seconds = perf_counter() - started
    if not isinstance(probability_data, pd.DataFrame):
        msg = "predictor.predict_proba must return a pandas DataFrame."
        raise TypeError(msg)
    if not probability_data.index.equals(data.index) or (
        probability_data.columns.tolist() != list(class_labels)
    ):
        msg = (
            "probability index and columns must exactly match data index "
            "and predictor.class_labels order."
        )
        raise ValueError(msg)
    probability_values = probability_data.to_numpy(dtype=float)
    if not ((probability_values >= 0.0) & (probability_values <= 1.0)).all():
        msg = "probability values must be finite and between 0.0 and 1.0."
        raise ValueError(msg)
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
    return probability_values, prediction_seconds


def _prediction_data(
    *,
    y_true: pd.Series,
    predicted_labels: np.ndarray,
    predicted_probabilities: np.ndarray,
    probability_values: np.ndarray,
    ranked_indices: np.ndarray,
    class_labels: tuple[Any, ...],
) -> pd.DataFrame:
    true_labels = y_true.to_numpy()
    row_indices = np.arange(len(y_true))
    prediction_data = pd.DataFrame(
        {
            "true_label": true_labels,
            "predicted_label": predicted_labels,
            "predicted_probability": predicted_probabilities,
            "is_correct": true_labels == predicted_labels,
        }
    )
    label_values = np.asarray(class_labels, dtype=object)
    for rank in range(1, 6):
        label_column = f"rank_{rank}_label"
        probability_column = f"rank_{rank}_probability"
        if rank <= len(class_labels):
            rank_indices = ranked_indices[:, rank - 1]
            prediction_data[label_column] = label_values[rank_indices]
            prediction_data[probability_column] = probability_values[
                row_indices, rank_indices
            ]
        else:
            prediction_data[label_column] = pd.NA
            prediction_data[probability_column] = pd.Series(
                pd.NA, index=prediction_data.index, dtype="Float64"
            )
    return prediction_data


def _confusion_data(
    *,
    y_true: np.ndarray,
    predicted_labels: np.ndarray,
    class_labels: tuple[Any, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    matrix = confusion_matrix(y_true, predicted_labels, labels=class_labels)
    confusion_data = pd.DataFrame(
        matrix,
        index=pd.Index(class_labels, name="true_label"),
        columns=pd.Index(class_labels, name="predicted_label"),
    )
    pairs = [
        {
            "true_label": true_label,
            "predicted_label": predicted_label,
            "count": int(matrix[true_index, predicted_index]),
        }
        for true_index, true_label in enumerate(class_labels)
        for predicted_index, predicted_label in enumerate(class_labels)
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
