from __future__ import annotations

from collections.abc import Hashable
from functools import partial
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest
import matplotlib.pyplot as plt
from pydantic import ValidationError
from sklearn.metrics import f1_score

from model0.evaluator import Evaluator


class FakePredictor:
    def __init__(self, probability_data: pd.DataFrame) -> None:
        self.probability_data = probability_data
        self.call_count = 0

    def predict_proba(
        self,
        data: pd.DataFrame,
        *,
        as_multiclass: bool,
    ) -> pd.DataFrame:
        self.call_count += 1
        assert as_multiclass is True
        return self.probability_data.loc[data.index]


def _dataset(labels: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"feature": range(len(labels)), "label": labels})


def _probabilities(
    positive_scores: list[float],
    *,
    include_background: bool = True,
    positive_class: str = "target",
) -> pd.DataFrame:
    data: dict[Hashable, list[float]] = {positive_class: positive_scores}
    if include_background:
        data = {"background": [1.0 - score for score in positive_scores], **data}
    return pd.DataFrame(data)


def _evaluator(
    probabilities: pd.DataFrame,
    *,
    positive_class: str = "target",
) -> Evaluator:
    return Evaluator(
        predictor=FakePredictor(probabilities),
        positive_class=positive_class,
    )


def _threshold_result(evaluator: Evaluator, data: pd.DataFrame) -> Any:
    return evaluator.select_threshold(data=data, y_name="label", metric=f1_score)


def test_evaluator_accepts_predictor_with_predict_proba() -> None:
    evaluator = _evaluator(_probabilities([0.8, 0.2]))

    assert evaluator is not None


def test_evaluator_rejects_predictor_without_predict_proba() -> None:
    with pytest.raises(ValidationError):
        Evaluator(predictor=object(), positive_class="target")


def test_evaluator_rejects_unhashable_positive_class() -> None:
    with pytest.raises(ValidationError):
        Evaluator(
            predictor=FakePredictor(_probabilities([0.8])),
            positive_class=["target"],
        )


def test_select_threshold_rejects_non_dataframe_data() -> None:
    evaluator = _evaluator(_probabilities([0.8]))

    with pytest.raises(ValidationError):
        evaluator.select_threshold(
            data=cast(Any, {"label": ["target"]}),
            y_name="label",
            metric=f1_score,
        )


def test_select_threshold_rejects_empty_data() -> None:
    evaluator = _evaluator(_probabilities([]))

    with pytest.raises(ValidationError):
        evaluator.select_threshold(
            data=pd.DataFrame({"label": []}),
            y_name="label",
            metric=f1_score,
        )


def test_select_threshold_rejects_missing_label_column() -> None:
    evaluator = _evaluator(_probabilities([0.8]))

    with pytest.raises(ValidationError):
        evaluator.select_threshold(
            data=pd.DataFrame({"feature": [1]}),
            y_name="label",
            metric=f1_score,
        )


def test_select_threshold_rejects_non_callable_metric() -> None:
    evaluator = _evaluator(_probabilities([0.8]))

    with pytest.raises(ValidationError):
        evaluator.select_threshold(
            data=_dataset(["target"]),
            y_name="label",
            metric=cast(Any, "f1"),
        )


def test_select_threshold_rejects_data_without_positive_labels() -> None:
    evaluator = _evaluator(_probabilities([0.2, 0.1]))

    with pytest.raises(ValueError, match="positive"):
        evaluator.select_threshold(
            data=_dataset(["background", "background"]),
            y_name="label",
            metric=f1_score,
        )


def test_select_threshold_rejects_missing_positive_probability_column() -> None:
    evaluator = _evaluator(pd.DataFrame({"background": [0.2, 0.8]}))

    with pytest.raises(ValueError, match="probability column"):
        evaluator.select_threshold(
            data=_dataset(["target", "background"]),
            y_name="label",
            metric=f1_score,
        )


def test_select_threshold_uses_metric_callable() -> None:
    evaluator = _evaluator(_probabilities([0.9, 0.2]))
    calls: list[tuple[list[bool], list[bool], int]] = []

    def metric(
        y_true: pd.Series,
        y_pred: pd.Series,
        *,
        zero_division: int,
    ) -> float:
        calls.append((y_true.tolist(), y_pred.tolist(), zero_division))
        return 1.0

    evaluator.select_threshold(
        data=_dataset(["target", "background"]),
        y_name="label",
        metric=metric,
    )

    assert calls
    assert calls[0][0] == [True, False]
    assert all(isinstance(value, bool) for value in calls[0][1])
    assert {call[2] for call in calls} == {0}


def test_select_threshold_selects_best_f1_threshold() -> None:
    data = _dataset(["target", "background", "target", "background"])
    evaluator = _evaluator(_probabilities([0.9, 0.8, 0.7, 0.1]))

    result = evaluator.select_threshold(data=data, y_name="label", metric=f1_score)

    assert result.threshold == pytest.approx(0.7)
    assert result.precision == pytest.approx(2 / 3)
    assert result.recall == pytest.approx(1.0)
    assert result.f1 == pytest.approx(0.8)
    assert result.metric_name == "f1_score"


def test_select_threshold_tie_breaks_by_precision_then_threshold() -> None:
    data = _dataset(["target", "target"])
    evaluator = _evaluator(_probabilities([0.2, 0.4]))

    result = evaluator.select_threshold(
        data=data,
        y_name="label",
        metric=lambda *_args, **_kwargs: 1.0,
    )

    assert result.threshold == pytest.approx(0.4)
    assert result.precision == pytest.approx(1.0)


def test_select_threshold_infers_metric_name_from_partial() -> None:
    data = _dataset(["target", "background"])
    evaluator = _evaluator(_probabilities([0.8, 0.2]))

    result = evaluator.select_threshold(
        data=data,
        y_name="label",
        metric=partial(f1_score),
    )

    assert result.metric_name == "f1_score"


def test_evaluate_split_rejects_empty_data() -> None:
    data = _dataset(["target"])
    evaluator = _evaluator(_probabilities([0.8]))
    threshold_result = _threshold_result(evaluator, data)

    with pytest.raises(ValidationError):
        evaluator.evaluate_split(
            split_name="Test",
            data=pd.DataFrame({"label": []}),
            y_name="label",
            threshold_result=threshold_result,
            prediction_csv_path=Path("predictions.csv"),
            pr_curve_path=Path("pr.jpg"),
            confusion_matrix_path=Path("matrix.jpg"),
            precision_at_k_values=(1,),
        )


def test_evaluate_split_rejects_missing_label_column() -> None:
    data = _dataset(["target"])
    evaluator = _evaluator(_probabilities([0.8]))
    threshold_result = _threshold_result(evaluator, data)

    with pytest.raises(ValidationError):
        evaluator.evaluate_split(
            split_name="Test",
            data=pd.DataFrame({"feature": [1]}),
            y_name="label",
            threshold_result=threshold_result,
            prediction_csv_path=Path("predictions.csv"),
            pr_curve_path=Path("pr.jpg"),
            confusion_matrix_path=Path("matrix.jpg"),
            precision_at_k_values=(1,),
        )


def test_evaluate_split_rejects_invalid_threshold_result() -> None:
    evaluator = _evaluator(_probabilities([0.8]))

    with pytest.raises(ValidationError):
        evaluator.evaluate_split(
            split_name="Test",
            data=_dataset(["target"]),
            y_name="label",
            threshold_result=cast(Any, {"threshold": 0.5}),
            prediction_csv_path=Path("predictions.csv"),
            pr_curve_path=Path("pr.jpg"),
            confusion_matrix_path=Path("matrix.jpg"),
            precision_at_k_values=(1,),
        )


def test_evaluate_split_rejects_non_positive_k() -> None:
    data = _dataset(["target"])
    evaluator = _evaluator(_probabilities([0.8]))
    threshold_result = _threshold_result(evaluator, data)

    with pytest.raises(ValidationError):
        evaluator.evaluate_split(
            split_name="Test",
            data=data,
            y_name="label",
            threshold_result=threshold_result,
            prediction_csv_path=Path("predictions.csv"),
            pr_curve_path=Path("pr.jpg"),
            confusion_matrix_path=Path("matrix.jpg"),
            precision_at_k_values=(0, 1),
        )


def test_evaluate_split_rejects_duplicate_k_values() -> None:
    data = _dataset(["target"])
    evaluator = _evaluator(_probabilities([0.8]))
    threshold_result = _threshold_result(evaluator, data)

    with pytest.raises(ValidationError):
        evaluator.evaluate_split(
            split_name="Test",
            data=data,
            y_name="label",
            threshold_result=threshold_result,
            prediction_csv_path=Path("predictions.csv"),
            pr_curve_path=Path("pr.jpg"),
            confusion_matrix_path=Path("matrix.jpg"),
            precision_at_k_values=(1, 1),
        )


def test_evaluate_split_rejects_non_iterable_k_values_with_validation_error() -> None:
    data = _dataset(["target"])
    evaluator = _evaluator(_probabilities([0.8]))
    threshold_result = _threshold_result(evaluator, data)

    with pytest.raises(ValidationError):
        evaluator.evaluate_split(
            split_name="Test",
            data=data,
            y_name="label",
            threshold_result=threshold_result,
            prediction_csv_path=Path("predictions.csv"),
            pr_curve_path=Path("pr.jpg"),
            confusion_matrix_path=Path("matrix.jpg"),
            precision_at_k_values=cast(Any, 1),
        )


def test_evaluate_split_saves_prediction_csv(tmp_path: Path) -> None:
    data = _dataset(["target", "background"])
    evaluator = _evaluator(_probabilities([0.8, 0.2]))
    threshold_result = _threshold_result(evaluator, data)
    prediction_csv_path = tmp_path / "nested" / "predictions.csv"

    evaluator.evaluate_split(
        split_name="Test",
        data=data,
        y_name="label",
        threshold_result=threshold_result,
        prediction_csv_path=prediction_csv_path,
        pr_curve_path=tmp_path / "pr.jpg",
        confusion_matrix_path=tmp_path / "matrix.jpg",
        precision_at_k_values=(1,),
    )

    prediction_data = pd.read_csv(prediction_csv_path)
    assert prediction_data.columns.tolist() == [
        "label",
        "predicted_label",
        "positive_probability",
        "background_probability",
        "prediction_threshold",
        "TP",
        "FP",
        "FN",
        "TN",
    ]


def test_evaluate_split_uses_selected_threshold_for_predictions(
    tmp_path: Path,
) -> None:
    data = _dataset(["target", "background", "target"])
    evaluator = _evaluator(_probabilities([0.6, 0.5, 0.49]))
    threshold_result = _threshold_result(evaluator, data)

    evaluator.evaluate_split(
        split_name="Test",
        data=data,
        y_name="label",
        threshold_result=threshold_result.model_copy(update={"threshold": 0.5}),
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "pr.jpg",
        confusion_matrix_path=tmp_path / "matrix.jpg",
        precision_at_k_values=(1,),
    )

    prediction_data = pd.read_csv(tmp_path / "predictions.csv")
    assert prediction_data["predicted_label"].tolist() == [
        "target",
        "target",
        "background",
    ]


def test_evaluate_split_marks_binary_outcomes(tmp_path: Path) -> None:
    data = _dataset(["target", "background", "target", "background"])
    evaluator = _evaluator(_probabilities([0.9, 0.8, 0.4, 0.1]))
    threshold_result = _threshold_result(evaluator, data).model_copy(
        update={"threshold": 0.5}
    )

    evaluator.evaluate_split(
        split_name="Test",
        data=data,
        y_name="label",
        threshold_result=threshold_result,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "pr.jpg",
        confusion_matrix_path=tmp_path / "matrix.jpg",
        precision_at_k_values=(1,),
    )

    prediction_data = pd.read_csv(tmp_path / "predictions.csv")
    assert prediction_data["TP"].tolist() == [True, False, False, False]
    assert prediction_data["FP"].tolist() == [False, True, False, False]
    assert prediction_data["FN"].tolist() == [False, False, True, False]
    assert prediction_data["TN"].tolist() == [False, False, False, True]


def test_evaluate_split_writes_positive_and_background_probabilities(
    tmp_path: Path,
) -> None:
    data = _dataset(["target", "background"])
    evaluator = _evaluator(_probabilities([0.75, 0.25]))
    threshold_result = _threshold_result(evaluator, data)

    evaluator.evaluate_split(
        split_name="Test",
        data=data,
        y_name="label",
        threshold_result=threshold_result,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "pr.jpg",
        confusion_matrix_path=tmp_path / "matrix.jpg",
        precision_at_k_values=(1,),
    )

    prediction_data = pd.read_csv(tmp_path / "predictions.csv")
    assert prediction_data["positive_probability"].tolist() == [0.75, 0.25]
    assert prediction_data["background_probability"].tolist() == [0.25, 0.75]


def test_evaluate_split_allows_missing_background_probability_column(
    tmp_path: Path,
) -> None:
    data = _dataset(["target", "background"])
    evaluator = _evaluator(_probabilities([0.75, 0.25], include_background=False))
    threshold_result = _threshold_result(evaluator, data)

    evaluator.evaluate_split(
        split_name="Test",
        data=data,
        y_name="label",
        threshold_result=threshold_result,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "pr.jpg",
        confusion_matrix_path=tmp_path / "matrix.jpg",
        precision_at_k_values=(1,),
    )

    prediction_data = pd.read_csv(tmp_path / "predictions.csv")
    assert prediction_data["background_probability"].isna().all()


def test_evaluate_split_saves_pr_curve_and_confusion_matrix(tmp_path: Path) -> None:
    data = _dataset(["target", "background"])
    evaluator = _evaluator(_probabilities([0.8, 0.2]))
    threshold_result = _threshold_result(evaluator, data)

    evaluator.evaluate_split(
        split_name="Test",
        data=data,
        y_name="label",
        threshold_result=threshold_result,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "nested" / "pr.jpg",
        confusion_matrix_path=tmp_path / "nested" / "matrix.jpg",
        precision_at_k_values=(1,),
    )

    assert (tmp_path / "nested" / "pr.jpg").is_file()
    assert (tmp_path / "nested" / "matrix.jpg").is_file()


def test_pr_curve_marker_uses_actual_selected_threshold_predictions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _dataset(["target", "background", "target"])
    evaluator = _evaluator(_probabilities([0.9, 0.8, 0.1]))
    threshold_result = _threshold_result(evaluator, data).model_copy(
        update={"threshold": 0.84}
    )
    scatter_coordinates: list[tuple[list[float], list[float]]] = []

    original_subplots = plt.subplots

    def capturing_subplots(*args: Any, **kwargs: Any) -> Any:
        figure, axis = original_subplots(*args, **kwargs)
        original_scatter = axis.scatter

        def capturing_scatter(x_values: Any, y_values: Any, *args: Any, **kwargs: Any) -> Any:
            scatter_coordinates.append((list(x_values), list(y_values)))
            return original_scatter(x_values, y_values, *args, **kwargs)

        axis.scatter = capturing_scatter
        return figure, axis

    monkeypatch.setattr(plt, "subplots", capturing_subplots)

    evaluator.evaluate_split(
        split_name="Test",
        data=data,
        y_name="label",
        threshold_result=threshold_result,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "pr.jpg",
        confusion_matrix_path=tmp_path / "matrix.jpg",
        precision_at_k_values=(1,),
    )

    assert scatter_coordinates == [([0.5], [1.0])]


def test_evaluate_split_returns_result_paths_and_metrics(tmp_path: Path) -> None:
    data = _dataset(["target", "background", "target"])
    evaluator = _evaluator(_probabilities([0.9, 0.8, 0.7]))
    threshold_result = _threshold_result(evaluator, data).model_copy(
        update={"threshold": 0.75}
    )

    result = evaluator.evaluate_split(
        split_name="Test",
        data=data,
        y_name="label",
        threshold_result=threshold_result,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "pr.jpg",
        confusion_matrix_path=tmp_path / "matrix.jpg",
        precision_at_k_values=(1, 3, 5),
    )

    assert result.split_name == "Test"
    assert result.sample_count == 3
    assert result.positive_count == 2
    assert result.average_precision == pytest.approx(5 / 6)
    assert result.pr_baseline == pytest.approx(2 / 3)
    assert result.precision_at_k == {1: 1.0, 3: 2 / 3, 5: 2 / 3}
    assert result.prediction_csv_path == tmp_path / "predictions.csv"
    assert result.pr_curve_path == tmp_path / "pr.jpg"
    assert result.confusion_matrix_path == tmp_path / "matrix.jpg"


def test_evaluate_split_logs_imbalanced_report_and_metrics(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    data = _dataset(["target", "background", "target", "background"])
    evaluator = _evaluator(_probabilities([0.9, 0.8, 0.7, 0.1]))
    threshold_result = _threshold_result(evaluator, data)

    with caplog.at_level("INFO", logger="model0.evaluator"):
        evaluator.evaluate_split(
            split_name="Test",
            data=data,
            y_name="label",
            threshold_result=threshold_result,
            prediction_csv_path=tmp_path / "predictions.csv",
            pr_curve_path=tmp_path / "pr.jpg",
            confusion_matrix_path=tmp_path / "matrix.jpg",
            precision_at_k_values=(1, 3, 5, 10),
        )

    log_text = caplog.text
    assert "=== Test Evaluation ===" in log_text
    assert "Average precision:" in log_text
    assert "PR baseline:" in log_text
    assert "precision@1:" in log_text
    assert "precision@3:" in log_text
    assert "precision@5:" in log_text
    assert "precision@10:" in log_text
    assert "avg / total" in log_text


def test_evaluate_split_precision_at_k_uses_probability_ranking(
    tmp_path: Path,
) -> None:
    data = _dataset(["background", "target", "background", "target", "target"])
    evaluator = _evaluator(_probabilities([0.95, 0.9, 0.85, 0.2, 0.1]))
    threshold_result = _threshold_result(evaluator, data).model_copy(
        update={"threshold": 0.5}
    )

    result = evaluator.evaluate_split(
        split_name="Test",
        data=data,
        y_name="label",
        threshold_result=threshold_result,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "pr.jpg",
        confusion_matrix_path=tmp_path / "matrix.jpg",
        precision_at_k_values=(1, 3, 5, 10),
    )

    assert result.precision_at_k == {1: 0.0, 3: 1 / 3, 5: 3 / 5, 10: 3 / 5}


def test_evaluate_split_precision_at_k_clamps_k_to_sample_count(
    tmp_path: Path,
) -> None:
    data = _dataset(["target", "background"])
    evaluator = _evaluator(_probabilities([0.9, 0.8]))
    threshold_result = _threshold_result(evaluator, data)

    result = evaluator.evaluate_split(
        split_name="Test",
        data=data,
        y_name="label",
        threshold_result=threshold_result,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "pr.jpg",
        confusion_matrix_path=tmp_path / "matrix.jpg",
        precision_at_k_values=(10,),
    )

    assert result.precision_at_k == {10: 0.5}
