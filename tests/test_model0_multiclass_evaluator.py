from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss

from model0.multiclass_evaluator import MulticlassEvaluator


class FakePredictor:
    def __init__(
        self, probability_data: pd.DataFrame, class_labels: list[str] | None = None
    ) -> None:
        self.probability_data = probability_data
        self.class_labels = class_labels or probability_data.columns.tolist()
        self.calls: list[tuple[pd.DataFrame, bool]] = []

    def predict_proba(self, data: pd.DataFrame, *, as_multiclass: bool) -> pd.DataFrame:
        self.calls.append((data, as_multiclass))
        return self.probability_data


def _data(labels: list[str], *, index: list[int] | None = None) -> pd.DataFrame:
    return pd.DataFrame({"feature": range(len(labels)), "label": labels}, index=index)


def _paths(tmp_path: Path) -> dict[str, Path]:
    return {
        "prediction_csv_path": tmp_path / "nested" / "predictions.csv",
        "per_class_csv_path": tmp_path / "per_class.csv",
        "confusion_matrix_csv_path": tmp_path / "confusion.csv",
        "top_confusion_pairs_csv_path": tmp_path / "confusion_pairs.csv",
    }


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
        **_paths(tmp_path),
        **overrides,
    }
    return MulticlassEvaluator(predictor=predictor).evaluate(**kwargs)


def test_evaluate_computes_metrics_with_argmax_and_top_k(tmp_path: Path) -> None:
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
    assert result["weighted_f1"] == pytest.approx(0.5)
    assert result["macro_precision"] == pytest.approx(0.25)
    assert result["macro_recall"] == pytest.approx(0.25)
    assert result["log_loss"] == pytest.approx(
        log_loss(data["label"], probabilities, labels=classes)
    )
    assert result["top_3_accuracy"] == pytest.approx(0.75)
    assert result["top_5_accuracy"] == pytest.approx(0.75)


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
        "weighted_f1",
        "macro_precision",
        "macro_recall",
        "log_loss",
        "top_3_accuracy",
        "top_5_accuracy",
        "prediction_csv_path",
        "per_class_csv_path",
        "confusion_matrix_csv_path",
        "top_confusion_pairs_csv_path",
    }
    prediction_data = pd.read_csv(result["prediction_csv_path"])
    assert prediction_data.columns.tolist() == [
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
        "class_label",
        "precision",
        "recall",
        "f1",
        "support",
    ]
    assert per_class_data["support"].tolist() == [1, 0, 2]

    confusion_data = pd.read_csv(result["confusion_matrix_csv_path"], index_col=0)
    assert confusion_data.to_numpy().tolist() == [[1, 0, 0], [0, 0, 0], [1, 1, 0]]
    confusion_pairs = pd.read_csv(result["top_confusion_pairs_csv_path"])
    assert confusion_pairs.to_dict("records") == [
        {"true_label": "c", "predicted_label": "a", "count": 1},
        {"true_label": "c", "predicted_label": "b", "count": 1},
    ]


def test_top_k_uses_all_available_classes_when_fewer_than_five(
    tmp_path: Path,
) -> None:
    probabilities = pd.DataFrame(
        [[0.6, 0.3, 0.1], [0.5, 0.3, 0.2]], columns=["a", "b", "c"]
    )

    result = _evaluate(FakePredictor(probabilities), _data(["c", "c"]), tmp_path)

    assert result["top_3_accuracy"] == 1.0
    assert result["top_5_accuracy"] == 1.0


def test_argmax_tie_uses_predictor_class_order(tmp_path: Path) -> None:
    probabilities = pd.DataFrame([[0.5, 0.5]], columns=["b", "a"])

    _evaluate(FakePredictor(probabilities), _data(["b"]), tmp_path)

    prediction_data = pd.read_csv(tmp_path / "nested" / "predictions.csv")
    assert prediction_data.loc[0, "predicted_label"] == "b"


@pytest.mark.parametrize(
    ("overrides", "exception_type", "message"),
    [
        ({"split_name": " "}, ValueError, "split_name must contain"),
        ({"y_name": 1}, TypeError, "y_name must be a string"),
        ({"prediction_csv_path": "predictions.csv"}, TypeError, "pathlib.Path"),
    ],
)
def test_evaluate_rejects_invalid_names_and_paths(
    tmp_path: Path,
    overrides: dict[str, object],
    exception_type: type[Exception],
    message: str,
) -> None:
    predictor = FakePredictor(pd.DataFrame([[0.5, 0.5]], columns=["a", "b"]))

    with pytest.raises(exception_type, match=message):
        _evaluate(predictor, _data(["a"]), tmp_path, **overrides)


def test_evaluate_rejects_unknown_and_missing_true_labels(tmp_path: Path) -> None:
    probabilities = pd.DataFrame([[0.5, 0.5]], columns=["a", "b"])

    with pytest.raises(ValueError, match="unknown to the predictor"):
        _evaluate(FakePredictor(probabilities), _data(["c"]), tmp_path)

    missing_data = _data(["a"])
    missing_data.loc[0, "label"] = np.nan
    with pytest.raises(ValueError, match="must not contain missing"):
        _evaluate(FakePredictor(probabilities), missing_data, tmp_path)


@pytest.mark.parametrize(
    ("probabilities", "message"),
    [
        (pd.DataFrame([[0.5, np.nan]], columns=["a", "b"]), "must be finite"),
        (pd.DataFrame([[1.1, -0.1]], columns=["a", "b"]), "between 0.0 and 1.0"),
        (pd.DataFrame([[0.4, 0.4]], columns=["a", "b"]), "sum to 1.0"),
    ],
)
def test_evaluate_rejects_invalid_probability_values(
    tmp_path: Path, probabilities: pd.DataFrame, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _evaluate(FakePredictor(probabilities), _data(["a"]), tmp_path)


def test_evaluate_requires_probability_columns_in_class_order(tmp_path: Path) -> None:
    probabilities = pd.DataFrame([[0.5, 0.5]], columns=["b", "a"])
    predictor = FakePredictor(probabilities, class_labels=["a", "b"])

    with pytest.raises(ValueError, match="exactly match.*order"):
        _evaluate(predictor, _data(["a"]), tmp_path)


def test_evaluate_requires_probability_index_alignment(tmp_path: Path) -> None:
    probabilities = pd.DataFrame(
        [[0.5, 0.5], [0.6, 0.4]], columns=["a", "b"], index=[11, 10]
    )
    data = _data(["a", "b"], index=[10, 11])

    with pytest.raises(ValueError, match="index must exactly match"):
        _evaluate(FakePredictor(probabilities), data, tmp_path)
