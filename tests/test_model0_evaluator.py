from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from model0 import evaluator as evaluator_module
from model0.evaluator import evaluate


class FakePredictor:
    def __init__(
        self,
        probability_data: pd.DataFrame,
        class_labels: list[str] | None = None,
    ) -> None:
        """Store fixed probabilities without fitting a model."""
        self.probability_data = probability_data
        self.class_labels = class_labels or probability_data.columns.tolist()
        self.calls: list[tuple[pd.DataFrame, bool]] = []

    def predict_proba(
        self, data: pd.DataFrame, *, as_multiclass: bool
    ) -> pd.DataFrame:
        self.calls.append((data, as_multiclass))
        return self.probability_data


def _data(
    labels: list[str], *, index: list[int] | None = None
) -> pd.DataFrame:
    return pd.DataFrame(
        {"feature": range(len(labels)), "label": labels}, index=index
    )


def _evaluate(
    predictor: FakePredictor,
    data: pd.DataFrame,
    tmp_path: Path,
    **overrides: Any,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "split_name": "test",
        "data": data,
        "y_name": "label",
        "year_values": pd.Series(2020, index=data.index),
        "evaluation_years": (2020,),
        **overrides,
    }
    values = kwargs.pop("data")
    return evaluate(
        predictor=predictor,
        data=values,
        context=kwargs,
        output_dir=tmp_path / "nested",
    )


@pytest.mark.parametrize("class_labels", [["a"], ["a", "a"]])
def test_evaluate_rejects_too_few_unique_classes(
    class_labels: list[str], tmp_path: Path
) -> None:
    predictor = FakePredictor(
        pd.DataFrame(columns=class_labels), class_labels=class_labels
    )

    with pytest.raises(ValueError, match="at least two unique classes"):
        _evaluate(predictor, _data(["a"]), tmp_path)


def test_evaluate_computes_metrics_with_argmax(tmp_path: Path) -> None:
    classes = ["a", "b", "c", "d", "e", "f"]
    probabilities = pd.DataFrame(
        [
            [0.40, 0.30, 0.10, 0.08, 0.07, 0.05],
            [0.30, 0.35, 0.20, 0.05, 0.05, 0.05],
            [0.30, 0.25, 0.20, 0.10, 0.10, 0.05],
            [0.05, 0.10, 0.15, 0.20, 0.24, 0.26],
        ],
        columns=classes,
    )
    data = _data(["a", "c", "f", "f"])
    predictor = FakePredictor(probabilities)

    result = _evaluate(predictor, data, tmp_path)

    assert predictor.calls == [(data, True)]
    assert result["accuracy"] == pytest.approx(0.5)
    assert result["balanced_accuracy"] == pytest.approx(0.5)
    assert result["macro_f1"] == pytest.approx(2 / 9)
    assert result["macro_precision"] == pytest.approx(0.25)
    assert result["macro_recall"] == pytest.approx(0.25)


def test_evaluate_saves_compact_predictions_and_all_artifacts(
    tmp_path: Path,
) -> None:
    probabilities = pd.DataFrame(
        [[0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.5, 0.2, 0.3]],
        columns=["a", "b", "c"],
    )
    data = _data(["a", "c", "c"])

    result = _evaluate(FakePredictor(probabilities), data, tmp_path)

    assert set(result) == {
        "split_name",
        "sample_count",
        "class_count",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "macro_precision",
        "macro_recall",
        "macro_ap",
        "prediction_seconds",
        "rows_per_second",
        "metrics_csv_path",
        "prediction_csv_path",
        "per_class_csv_path",
        "confusion_matrix_csv_path",
        "top_confusion_pairs_csv_path",
    }
    prediction_data = pd.read_csv(result["prediction_csv_path"])
    assert prediction_data.columns.tolist() == [
        "id",
        "year",
        "true_label",
        "predicted_label",
        "predicted_probability",
        "is_correct",
        *[
            column
            for rank in range(1, 6)
            for column in (f"rank_{rank}_label", f"rank_{rank}_probability")
        ],
    ]
    assert prediction_data["predicted_label"].tolist() == ["a", "b", "a"]
    assert prediction_data["predicted_probability"].tolist() == pytest.approx(
        [0.6, 0.7, 0.5]
    )
    assert prediction_data["is_correct"].tolist() == [True, False, False]
    assert prediction_data["rank_4_label"].isna().all()
    assert "a" not in prediction_data.columns

    per_class_data = pd.read_csv(result["per_class_csv_path"])
    assert per_class_data.columns.tolist() == [
        "scope",
        "year",
        "class_label",
        "support",
        "AP",
        "recall",
        "precision",
        "F1",
    ]
    assert per_class_data["support"].tolist() == [1, 0, 2, 1, 0, 2]

    confusion_data = pd.read_csv(
        result["confusion_matrix_csv_path"], index_col=0
    )
    assert confusion_data.to_numpy().tolist() == [
        [1, 0, 0],
        [0, 0, 0],
        [1, 1, 0],
    ]
    confusion_pairs = pd.read_csv(result["top_confusion_pairs_csv_path"])
    assert confusion_pairs.to_dict("records") == [
        {"true_label": "c", "predicted_label": "a", "count": 1},
        {"true_label": "c", "predicted_label": "b", "count": 1},
    ]


def test_argmax_tie_uses_predictor_class_order(tmp_path: Path) -> None:
    probabilities = pd.DataFrame([[0.5, 0.5]], columns=["b", "a"])

    _evaluate(FakePredictor(probabilities), _data(["b"]), tmp_path)

    prediction_data = pd.read_csv(tmp_path / "nested" / "test_predictions.csv")
    assert prediction_data.loc[0, "predicted_label"] == "b"


@pytest.mark.parametrize(
    ("probabilities", "message"),
    [
        (pd.DataFrame([[0.5, np.nan]], columns=["a", "b"]), "must be finite"),
        (
            pd.DataFrame([[1.1, -0.1]], columns=["a", "b"]),
            "between 0.0 and 1.0",
        ),
    ],
)
def test_evaluate_rejects_invalid_probability_values(
    tmp_path: Path, probabilities: pd.DataFrame, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _evaluate(FakePredictor(probabilities), _data(["a"]), tmp_path)


def test_evaluate_accepts_float32_probability_rounding(tmp_path: Path) -> None:
    probabilities = pd.DataFrame(
        np.array([[0.4, 0.3, 0.3000002]], dtype=np.float32),
        columns=["a", "b", "c"],
    )

    result = _evaluate(FakePredictor(probabilities), _data(["a"]), tmp_path)

    assert result["accuracy"] == 1.0


def test_evaluate_warns_and_continues_for_unnormalized_probabilities(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    probabilities = pd.DataFrame([[0.4, 0.4]], columns=["a", "b"])

    with caplog.at_level(logging.WARNING):
        result = _evaluate(
            FakePredictor(probabilities), _data(["a"]), tmp_path
        )

    assert result["accuracy"] == 1.0
    assert "Probability rows do not sum to 1.0" in caplog.text
    assert "Continuing evaluation" in caplog.text


def test_evaluate_requires_probability_columns_in_class_order(
    tmp_path: Path,
) -> None:
    probabilities = pd.DataFrame([[0.5, 0.5]], columns=["b", "a"])
    predictor = FakePredictor(probabilities, class_labels=["a", "b"])

    with pytest.raises(ValueError, match="exactly match.*order"):
        _evaluate(predictor, _data(["a"]), tmp_path)


def test_evaluate_requires_probability_index_alignment(tmp_path: Path) -> None:
    probabilities = pd.DataFrame(
        [[0.5, 0.5], [0.6, 0.4]], columns=["a", "b"], index=[11, 10]
    )
    data = _data(["a", "b"], index=[10, 11])

    with pytest.raises(
        ValueError, match="index and columns must exactly match"
    ):
        _evaluate(FakePredictor(probabilities), data, tmp_path)


def test_yearly_reports_use_probability_ap_and_all_model_classes(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # AP for a is (1/1 + 2/3)/2 = 5/6; b is 1/2; background is 1.
    # The absent class contributes zero, giving macro AP = 7/12.
    classes = ["background", "b", "a", "absent"]
    index = [91, 12, 77, 30]
    data = _data(["a", "b", "background", "a"], index=index)
    years = pd.Series([2020, 2020, 2022, 2022], index=index)
    probabilities = pd.DataFrame(
        [
            [0.1, 0.1, 0.8, 0.0],
            [0.1, 0.3, 0.6, 0.0],
            [0.7, 0.2, 0.1, 0.0],
            [0.1, 0.7, 0.2, 0.0],
        ],
        columns=classes,
        index=index,
    )
    predictor = FakePredictor(probabilities)

    with caplog.at_level(logging.INFO):
        result = _evaluate(
            predictor,
            data,
            tmp_path,
            year_values=years,
            evaluation_years=[2022, 2020, 2021, 2022],
        )

    assert len(predictor.calls) == 1
    assert predictor.calls[0][0] is data
    assert "year" not in data.columns
    assert result["macro_ap"] == pytest.approx(7 / 12)
    assert result["accuracy"] == pytest.approx(0.5)
    assert result["balanced_accuracy"] == pytest.approx(0.5)
    for name in ("macro_precision", "macro_recall", "macro_f1"):
        assert result[name] == pytest.approx(0.375)

    summary = pd.read_csv(result["metrics_csv_path"])
    assert summary.columns.tolist() == [
        "scope",
        "year",
        "support",
        "OA",
        "AP",
        "recall",
        "precision",
        "F1",
    ]
    assert summary["scope"].tolist() == ["overall", "year", "year", "year"]
    assert pd.isna(summary.loc[0, "year"])
    assert summary.loc[1:, "year"].tolist() == [2020, 2021, 2022]
    assert summary["support"].tolist() == [4, 2, 0, 2]
    assert summary.loc[1:, "support"].sum() == summary.loc[0, "support"]
    assert summary.loc[
        0, ["OA", "AP", "recall", "precision", "F1"]
    ].tolist() == pytest.approx([0.5, 7 / 12, 0.375, 0.375, 0.375])
    assert summary.loc[
        1, ["OA", "AP", "recall", "precision", "F1"]
    ].tolist() == pytest.approx([0.5, 0.5, 0.25, 0.125, 1 / 6])
    assert (
        summary.loc[2, ["OA", "AP", "recall", "precision", "F1"]].isna().all()
    )
    assert summary.loc[
        3, ["OA", "AP", "recall", "precision", "F1"]
    ].tolist() == pytest.approx([0.5, 0.5, 0.25, 0.25, 0.25])

    assert_yearly_class_reports(result, classes)
    predictions = pd.read_csv(result["prediction_csv_path"])
    assert predictions["id"].tolist() == index
    assert predictions["year"].tolist() == years.tolist()
    assert predictions["true_label"].tolist() == data["label"].tolist()
    assert "2021" in caplog.text
    assert any(record.levelno == logging.WARNING for record in caplog.records)
    for value in ("0.500000", "0.583333", "0.375000", "0.125000", "0.166667"):
        assert value in caplog.text
    for metric in ("OA", "AP", "recall", "precision", "F1"):
        assert metric in caplog.text


def assert_yearly_class_reports(result, classes):
    per_class = pd.read_csv(result["per_class_csv_path"])
    assert per_class["class_label"].tolist() == classes * 4
    overall = per_class.loc[per_class["scope"] == "overall"]
    assert overall["year"].isna().all()
    assert overall["support"].tolist() == [1, 1, 2, 0]
    assert overall["AP"].tolist() == pytest.approx([1, 0.5, 5 / 6, 0])
    assert overall["precision"].tolist() == pytest.approx([1, 0, 0.5, 0])
    assert overall["recall"].tolist() == pytest.approx([1, 0, 0.5, 0])
    assert overall["F1"].tolist() == pytest.approx([1, 0, 0.5, 0])
    empty_year = per_class.loc[per_class["year"] == 2021]
    assert empty_year["support"].tolist() == [0] * 4
    assert empty_year[["AP", "recall", "precision", "F1"]].isna().all().all()
    for year in (2020, 2022):
        assert per_class.loc[per_class["year"] == year, "support"].sum() == 2


def test_single_year_report_matches_overall_with_unobserved_classes(
    tmp_path: Path,
) -> None:
    data = _data(["background", "background"], index=[8, 2])
    probabilities = pd.DataFrame(
        [[0.8, 0.2], [0.7, 0.3]], columns=["background", "a"], index=data.index
    )
    result = _evaluate(FakePredictor(probabilities), data, tmp_path)
    summary = pd.read_csv(result["metrics_csv_path"])
    assert len(summary) == 2
    assert summary["support"].tolist() == [2, 2]
    assert summary.loc[
        :, ["OA", "AP", "recall", "precision", "F1"]
    ].to_numpy().tolist() == [[1, 0.5, 0.5, 0.5, 0.5], [1, 0.5, 0.5, 0.5, 0.5]]
    assert result["balanced_accuracy"] == 1
    assert result["macro_recall"] == 0.5


def test_all_wrong_predictions_zero_hard_metrics_but_nonzero_probability_ap(
    tmp_path: Path,
) -> None:
    data = _data(["a", "b"])
    probabilities = pd.DataFrame([[0.1, 0.9], [0.9, 0.1]], columns=["a", "b"])
    result = _evaluate(FakePredictor(probabilities), data, tmp_path)

    assert result["accuracy"] == 0
    assert result["balanced_accuracy"] == 0
    assert result["macro_ap"] == 0.5
    for metric in ("macro_precision", "macro_recall", "macro_f1"):
        assert result[metric] == 0
    per_class = pd.read_csv(result["per_class_csv_path"])
    assert (per_class[["precision", "recall", "F1"]] == 0).all().all()
    assert per_class["AP"].tolist() == [0.5] * 4


def test_generated_report_paths_are_distinct(tmp_path):
    predictor = FakePredictor(pd.DataFrame([[0.6, 0.4]], columns=["a", "b"]))
    result = _evaluate(predictor, _data(["a"]), tmp_path)
    paths = [
        value for key, value in result.items() if key.endswith("_csv_path")
    ]
    assert len(paths) == len(set(paths)) == 5
    assert all(Path(path).name.startswith("test_") for path in paths)


def test_prediction_timing_excludes_metric_and_file_work(
    monkeypatch, tmp_path
):
    events = []
    clock = iter([10.0, 12.0])

    def tick():
        events.append("clock")
        return next(clock)

    def synchronize():
        events.append("sync")

    probabilities = pd.DataFrame([[0.6, 0.4], [0.2, 0.8]], columns=["a", "b"])
    predictor = FakePredictor(probabilities)

    def predict(data, *, as_multiclass):
        assert len(data) == 2 and as_multiclass
        events.append("predict")
        return probabilities

    predictor.predict_proba = predict
    monkeypatch.setattr(evaluator_module, "perf_counter", tick)
    monkeypatch.setattr(evaluator_module, "synchronize_cuda", synchronize)
    result = _evaluate(predictor, _data(["a", "b"]), tmp_path)
    assert events == ["sync", "clock", "predict", "sync", "clock"]
    assert result["prediction_seconds"] == 2.0
    assert result["rows_per_second"] == 1.0


def test_synchronization_is_safe_on_cpu(monkeypatch):
    cuda = Mock()
    cuda.is_available.return_value = False
    monkeypatch.setattr(evaluator_module, "torch", Mock(cuda=cuda))
    evaluator_module.synchronize_cuda()
    cuda.synchronize.assert_not_called()
    cuda.is_available.return_value = True
    evaluator_module.synchronize_cuda()
    cuda.synchronize.assert_called_once_with()


def test_repeated_calls_use_current_predictor_classes_without_shared_state(
    tmp_path,
):
    predictor = FakePredictor(pd.DataFrame([[0.5, 0.5]], columns=["a", "b"]))
    first = _evaluate(predictor, _data(["a"]), tmp_path / "first")
    predictor.class_labels = ["b", "a"]
    predictor.probability_data = pd.DataFrame(
        [[0.5, 0.5]], columns=predictor.class_labels
    )
    second = _evaluate(predictor, _data(["b"]), tmp_path / "second")
    other = FakePredictor(
        pd.DataFrame([[0.2, 0.2, 0.6]], columns=["x", "y", "z"])
    )
    third = _evaluate(other, _data(["z"]), tmp_path / "third")

    for result, classes, predicted in (
        (first, ["a", "b"], "a"),
        (second, ["b", "a"], "b"),
        (third, ["x", "y", "z"], "z"),
    ):
        assert result["class_count"] == len(classes)
        assert result["accuracy"] == 1.0
        per_class = pd.read_csv(result["per_class_csv_path"])
        assert per_class["class_label"].tolist() == classes * 2
        predictions = pd.read_csv(result["prediction_csv_path"])
        assert predictions["predicted_label"].tolist() == [predicted]
    assert len(predictor.calls) == 2
    assert len(other.calls) == 1


def test_zero_prediction_time_has_no_rows_per_second(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluator_module, "perf_counter", lambda: 10.0)
    monkeypatch.setattr(evaluator_module, "synchronize_cuda", Mock())
    predictor = FakePredictor(pd.DataFrame([[0.6, 0.4]], columns=["a", "b"]))

    result = _evaluate(predictor, _data(["a"]), tmp_path)

    assert result["prediction_seconds"] == 0.0
    assert result["rows_per_second"] is None
