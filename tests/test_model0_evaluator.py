from __future__ import annotations

from collections.abc import Hashable
import inspect
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from model0.evaluator import Evaluator


class FakePredictor:
    def __init__(self, probability_data: pd.DataFrame) -> None:
        self.probability_data = probability_data
        self.call_count = 0
        self.last_data: pd.DataFrame | None = None

    def predict_proba(
        self,
        data: pd.DataFrame,
        *,
        as_multiclass: bool,
    ) -> pd.DataFrame:
        self.call_count += 1
        self.last_data = data
        assert as_multiclass is True
        return self.probability_data.loc[data.index]


class UnalignedFakePredictor(FakePredictor):
    def predict_proba(
        self,
        data: pd.DataFrame,
        *,
        as_multiclass: bool,
    ) -> pd.DataFrame:
        self.call_count += 1
        self.last_data = data
        assert as_multiclass is True
        return self.probability_data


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


def _evaluate_kwargs() -> dict[str, Any]:
    return {
        "split_name": "Test",
        "data": _dataset(["target"]),
        "y_name": "label",
        "decision_threshold": 0.5,
        "prediction_csv_path": Path("predictions.csv"),
        "pr_curve_path": Path("pr.jpg"),
    }


def test_evaluator_accepts_predictor_with_predict_proba() -> None:
    evaluator = _evaluator(_probabilities([0.8, 0.2]))

    assert evaluator is not None


def test_evaluator_rejects_predictor_without_predict_proba() -> None:
    with pytest.raises(ValueError, match="callable predict_proba"):
        Evaluator(predictor=object(), positive_class="target")


def test_evaluator_rejects_unhashable_positive_class() -> None:
    with pytest.raises(TypeError, match="positive_class must be hashable"):
        Evaluator(
            predictor=FakePredictor(_probabilities([0.8])),
            positive_class=["target"],
        )


def test_evaluator_rejects_unhashable_background_label() -> None:
    with pytest.raises(TypeError, match="background_label must be hashable"):
        Evaluator(
            predictor=FakePredictor(_probabilities([0.8])),
            positive_class="target",
            background_label=["background"],
        )


@pytest.mark.parametrize(
    ("argument_name", "invalid_value", "exception_type", "message"),
    [
        ("split_name", 1, TypeError, "split_name must be a string"),
        (
            "split_name",
            " \t",
            ValueError,
            "split_name must contain non-whitespace characters",
        ),
        ("y_name", 1, TypeError, "y_name must be a string"),
        (
            "y_name",
            " \t",
            ValueError,
            "y_name must contain non-whitespace characters",
        ),
    ],
)
def test_evaluate_rejects_invalid_names(
    argument_name: str,
    invalid_value: object,
    exception_type: type[Exception],
    message: str,
) -> None:
    evaluator = _evaluator(_probabilities([0.8]))
    evaluate_kwargs = _evaluate_kwargs()
    evaluate_kwargs[argument_name] = invalid_value

    with pytest.raises(exception_type, match=message):
        evaluator.evaluate(**evaluate_kwargs)


def test_evaluate_rejects_non_dataframe_data() -> None:
    evaluator = _evaluator(_probabilities([0.8]))
    evaluate_kwargs = _evaluate_kwargs()
    evaluate_kwargs["data"] = {"label": ["target"]}

    with pytest.raises(TypeError, match="data must be a pandas DataFrame"):
        evaluator.evaluate(**evaluate_kwargs)


def test_evaluate_has_no_species_table_arguments() -> None:
    parameters = inspect.signature(Evaluator.evaluate).parameters

    assert "actual_species" not in parameters
    assert "confusion_table_path" not in parameters


@pytest.mark.parametrize(
    "argument_name",
    ["prediction_csv_path", "pr_curve_path"],
)
def test_evaluate_rejects_non_path_outputs(argument_name: str) -> None:
    evaluator = _evaluator(_probabilities([0.8]))
    evaluate_kwargs = _evaluate_kwargs()
    evaluate_kwargs[argument_name] = "output.file"

    with pytest.raises(TypeError, match=rf"{argument_name} must be a pathlib\.Path"):
        evaluator.evaluate(**evaluate_kwargs)


def test_evaluate_rejects_output_paths_resolving_to_same_location(
    tmp_path: Path,
) -> None:
    predictor = FakePredictor(_probabilities([0.8]))
    evaluator = Evaluator(predictor=predictor, positive_class="target")
    evaluate_kwargs = _evaluate_kwargs()
    evaluate_kwargs["prediction_csv_path"] = tmp_path / "nested" / ".." / "same.jpg"
    evaluate_kwargs["pr_curve_path"] = tmp_path / "same.jpg"

    with pytest.raises(ValueError, match="must resolve to distinct locations"):
        evaluator.evaluate(**evaluate_kwargs)

    assert predictor.call_count == 0
    assert not (tmp_path / "same.jpg").exists()


def test_evaluate_rejects_empty_data() -> None:
    evaluator = _evaluator(_probabilities([0.8]))

    with pytest.raises(ValueError, match="data must not be empty"):
        evaluator.evaluate(
            split_name="Test",
            data=pd.DataFrame({"label": []}),
            y_name="label",
            decision_threshold=0.5,
            prediction_csv_path=Path("predictions.csv"),
            pr_curve_path=Path("pr.jpg"),
        )


def test_evaluate_rejects_missing_label_column() -> None:
    evaluator = _evaluator(_probabilities([0.8]))

    with pytest.raises(ValueError, match="data is missing label column: label"):
        evaluator.evaluate(
            split_name="Test",
            data=pd.DataFrame({"feature": [1]}),
            y_name="label",
            decision_threshold=0.5,
            prediction_csv_path=Path("predictions.csv"),
            pr_curve_path=Path("pr.jpg"),
        )


def test_evaluate_rejects_missing_true_labels_before_prediction(
    tmp_path: Path,
) -> None:
    predictor = FakePredictor(_probabilities([0.8, 0.2]))
    evaluator = Evaluator(predictor=predictor, positive_class="target")

    with pytest.raises(ValueError, match="true labels must not contain missing"):
        evaluator.evaluate(
            split_name="Test",
            data=pd.DataFrame({"feature": [0, 1], "label": ["target", None]}),
            y_name="label",
            decision_threshold=0.5,
            prediction_csv_path=tmp_path / "predictions.csv",
            pr_curve_path=tmp_path / "pr.jpg",
        )

    assert predictor.call_count == 0
    assert not any(tmp_path.iterdir())


def test_evaluate_rejects_non_series_year_values() -> None:
    evaluator = _evaluator(_probabilities([0.8]))
    evaluate_kwargs = _evaluate_kwargs()
    evaluate_kwargs["year_values"] = [2024]

    with pytest.raises(TypeError, match="year_values must be a pandas Series"):
        evaluator.evaluate(**evaluate_kwargs)


def test_evaluate_rejects_misaligned_year_values() -> None:
    evaluator = _evaluator(_probabilities([0.8]))
    evaluate_kwargs = _evaluate_kwargs()
    evaluate_kwargs["year_values"] = pd.Series([2024], index=[99])

    with pytest.raises(ValueError, match="year_values index must exactly match"):
        evaluator.evaluate(**evaluate_kwargs)


def test_evaluate_silently_skips_yearly_metrics_for_missing_year_values(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    data = _dataset(["target", "background"])
    evaluator = _evaluator(_probabilities([0.8, 0.2]))

    with caplog.at_level("INFO", logger="model0.evaluator"):
        result = evaluator.evaluate(
            split_name="Test",
            data=data,
            y_name="label",
            decision_threshold=0.5,
            prediction_csv_path=tmp_path / "predictions.csv",
            pr_curve_path=tmp_path / "pr.jpg",
            year_values=pd.Series([2024, pd.NA], index=data.index),
        )

    assert result["accuracy"] == 1.0
    assert "=== Test Evaluation: Overall ===" in caplog.text
    assert "=== Test Evaluation: Year" not in caplog.text


def test_evaluate_rejects_integer_decision_threshold() -> None:
    evaluator = _evaluator(_probabilities([0.8]))

    with pytest.raises(TypeError, match="decision_threshold must be a float"):
        evaluator.evaluate(
            split_name="Test",
            data=_dataset(["target"]),
            y_name="label",
            decision_threshold=cast(Any, 1),
            prediction_csv_path=Path("predictions.csv"),
            pr_curve_path=Path("pr.jpg"),
        )


def test_evaluate_rejects_out_of_range_decision_threshold() -> None:
    evaluator = _evaluator(_probabilities([0.8]))

    with pytest.raises(ValueError, match="decision_threshold must be between"):
        evaluator.evaluate(
            split_name="Test",
            data=_dataset(["target"]),
            y_name="label",
            decision_threshold=1.1,
            prediction_csv_path=Path("predictions.csv"),
            pr_curve_path=Path("pr.jpg"),
        )


def test_evaluate_rejects_misaligned_probability_index(tmp_path: Path) -> None:
    data = _dataset(["target", "background"])
    data.index = pd.Index([10, 11])
    probabilities = _probabilities([0.9, 0.1])
    probabilities.index = pd.Index([11, 10])
    predictor = UnalignedFakePredictor(probabilities)
    evaluator = Evaluator(predictor=predictor, positive_class="target")

    with pytest.raises(ValueError, match="index must exactly match data index"):
        evaluator.evaluate(
            split_name="Test",
            data=data,
            y_name="label",
            decision_threshold=0.5,
            prediction_csv_path=tmp_path / "predictions.csv",
            pr_curve_path=tmp_path / "pr.jpg",
        )

    assert predictor.call_count == 1
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("positive_scores", "exception_type", "message"),
    [
        (["0.8", "0.2"], TypeError, "must be numeric"),
        ([0.8, pd.NA], ValueError, "must not contain missing values"),
        ([0.8, float("inf")], ValueError, "must be finite"),
        ([-0.1, 0.8], ValueError, "must be between 0.0 and 1.0"),
        ([0.8, 1.1], ValueError, "must be between 0.0 and 1.0"),
    ],
)
def test_evaluate_rejects_invalid_positive_probabilities(
    tmp_path: Path,
    positive_scores: list[object],
    exception_type: type[Exception],
    message: str,
) -> None:
    predictor = FakePredictor(pd.DataFrame({"target": positive_scores}))
    evaluator = Evaluator(predictor=predictor, positive_class="target")

    with pytest.raises(exception_type, match=message):
        evaluator.evaluate(
            split_name="Test",
            data=_dataset(["target", "background"]),
            y_name="label",
            decision_threshold=0.5,
            prediction_csv_path=tmp_path / "predictions.csv",
            pr_curve_path=tmp_path / "pr.jpg",
        )

    assert predictor.call_count == 1
    assert not any(tmp_path.iterdir())


def test_evaluate_rejects_duplicate_positive_probability_columns(
    tmp_path: Path,
) -> None:
    probabilities = pd.DataFrame(
        [[0.2, 0.8, 0.7]],
        columns=["background", "target", "target"],
    )
    predictor = FakePredictor(probabilities)
    evaluator = Evaluator(predictor=predictor, positive_class="target")

    with pytest.raises(ValueError, match="probability column 'target' must be unique"):
        evaluator.evaluate(
            split_name="Test",
            data=_dataset(["target"]),
            y_name="label",
            decision_threshold=0.5,
            prediction_csv_path=tmp_path / "predictions.csv",
            pr_curve_path=tmp_path / "pr.jpg",
        )

    assert predictor.call_count == 1
    assert not any(tmp_path.iterdir())


def test_evaluate_saves_prediction_csv(tmp_path: Path) -> None:
    data = _dataset(["target", "background"])
    evaluator = _evaluator(_probabilities([0.8, 0.2]))
    prediction_csv_path = tmp_path / "nested" / "predictions.csv"

    evaluator.evaluate(
        split_name="Test",
        data=data,
        y_name="label",
        decision_threshold=0.5,
        prediction_csv_path=prediction_csv_path,
        pr_curve_path=tmp_path / "pr.jpg",
    )

    prediction_data = pd.read_csv(prediction_csv_path)
    assert prediction_data.columns.tolist() == [
        "label",
        "predicted_label",
        "positive_probability",
        "background_probability",
        "decision_threshold",
        "TP",
        "FP",
        "FN",
        "TN",
    ]


def test_evaluate_uses_autogluon_decision_threshold_semantics(
    tmp_path: Path,
) -> None:
    data = _dataset(["target", "background", "target"])
    evaluator = _evaluator(_probabilities([0.6, 0.5, 0.49]))

    evaluator.evaluate(
        split_name="Test",
        data=data,
        y_name="label",
        decision_threshold=0.5,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "pr.jpg",
    )

    prediction_data = pd.read_csv(tmp_path / "predictions.csv")
    assert prediction_data["predicted_label"].tolist() == [
        "target",
        "background",
        "background",
    ]


def test_evaluate_marks_binary_outcomes(tmp_path: Path) -> None:
    data = _dataset(["target", "background", "target", "background"])
    evaluator = _evaluator(_probabilities([0.9, 0.8, 0.4, 0.1]))

    evaluator.evaluate(
        split_name="Test",
        data=data,
        y_name="label",
        decision_threshold=0.5,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "pr.jpg",
    )

    prediction_data = pd.read_csv(tmp_path / "predictions.csv")
    assert prediction_data["TP"].tolist() == [True, False, False, False]
    assert prediction_data["FP"].tolist() == [False, True, False, False]
    assert prediction_data["FN"].tolist() == [False, False, True, False]
    assert prediction_data["TN"].tolist() == [False, False, False, True]


def test_evaluate_writes_positive_and_background_probabilities(
    tmp_path: Path,
) -> None:
    data = _dataset(["target", "background"])
    evaluator = _evaluator(_probabilities([0.75, 0.25]))

    evaluator.evaluate(
        split_name="Test",
        data=data,
        y_name="label",
        decision_threshold=0.5,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "pr.jpg",
    )

    prediction_data = pd.read_csv(tmp_path / "predictions.csv")
    assert prediction_data["positive_probability"].tolist() == [0.75, 0.25]
    assert prediction_data["background_probability"].tolist() == [0.25, 0.75]


def test_evaluate_allows_missing_background_probability_column(
    tmp_path: Path,
) -> None:
    data = _dataset(["target", "background"])
    evaluator = _evaluator(_probabilities([0.75, 0.25], include_background=False))

    evaluator.evaluate(
        split_name="Test",
        data=data,
        y_name="label",
        decision_threshold=0.5,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "pr.jpg",
    )

    prediction_data = pd.read_csv(tmp_path / "predictions.csv")
    assert prediction_data["background_probability"].isna().all()


def test_evaluate_saves_pr_curve(tmp_path: Path) -> None:
    data = _dataset(["target", "background"])
    evaluator = _evaluator(_probabilities([0.8, 0.2]))

    evaluator.evaluate(
        split_name="Test",
        data=data,
        y_name="label",
        decision_threshold=0.5,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "nested" / "pr.jpg",
    )

    assert (tmp_path / "nested" / "pr.jpg").is_file()


def test_pr_curve_marker_uses_actual_selected_threshold_predictions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _dataset(["target", "background", "target"])
    evaluator = _evaluator(_probabilities([0.9, 0.8, 0.1]))
    scatter_coordinates: list[tuple[list[float], list[float]]] = []

    original_subplots = plt.subplots

    def capturing_subplots(*args: Any, **kwargs: Any) -> Any:
        figure, axis = original_subplots(*args, **kwargs)
        original_scatter = axis.scatter

        def capturing_scatter(
            x_values: Any, y_values: Any, *args: Any, **kwargs: Any
        ) -> Any:
            scatter_coordinates.append((list(x_values), list(y_values)))
            return original_scatter(x_values, y_values, *args, **kwargs)

        axis.scatter = capturing_scatter
        return figure, axis

    monkeypatch.setattr(plt, "subplots", capturing_subplots)

    evaluator.evaluate(
        split_name="Test",
        data=data,
        y_name="label",
        decision_threshold=0.84,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "pr.jpg",
    )

    assert scatter_coordinates == [([0.5], [1.0])]


def test_evaluate_returns_result_paths_and_metrics(tmp_path: Path) -> None:
    data = _dataset(["target", "background", "target"])
    evaluator = _evaluator(_probabilities([0.9, 0.8, 0.7]))

    result = evaluator.evaluate(
        split_name="Test",
        data=data,
        y_name="label",
        decision_threshold=0.75,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "pr.jpg",
    )

    assert set(result) == {
        "split_name",
        "sample_count",
        "positive_count",
        "average_precision",
        "precision",
        "recall",
        "f1",
        "accuracy",
        "pr_baseline",
        "prediction_csv_path",
        "pr_curve_path",
    }
    assert result["split_name"] == "Test"
    assert result["sample_count"] == 3
    assert result["positive_count"] == 2
    assert result["average_precision"] == pytest.approx(5 / 6)
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx(0.5)
    assert result["accuracy"] == pytest.approx(1 / 3)
    assert result["pr_baseline"] == pytest.approx(2 / 3)
    assert result["prediction_csv_path"] == tmp_path / "predictions.csv"
    assert result["pr_curve_path"] == tmp_path / "pr.jpg"


def test_evaluate_logs_only_the_requested_overall_metrics(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    data = _dataset(["target", "background", "target", "background"])
    evaluator = _evaluator(_probabilities([0.9, 0.8, 0.7, 0.1]))

    with caplog.at_level("INFO", logger="model0.evaluator"):
        evaluator.evaluate(
            split_name="Test",
            data=data,
            y_name="label",
            decision_threshold=0.5,
            prediction_csv_path=tmp_path / "predictions.csv",
            pr_curve_path=tmp_path / "pr.jpg",
        )

    records = [
        record
        for record in caplog.records
        if record.name == "model0.evaluator" and record.levelname == "INFO"
    ]
    assert len(records) == 1
    log_text = records[0].getMessage()
    assert log_text == (
        "=== Test Evaluation: Overall ===\n"
        "Samples: 4\n"
        "Positive samples: 2\n"
        "AP: 0.833333\n"
        "Pre: 0.666667\n"
        "Recall: 1.000000\n"
        "F1: 0.800000\n"
        "Accuracy: 0.750000"
    )
    for removed_content in (
        "Decision threshold:",
        "PR baseline:",
        "Average precision:",
        "Precision:",
        "avg / total",
        "Saved predictions to",
        "Saved PR curve to",
    ):
        assert removed_content not in log_text


def test_evaluate_logs_overall_and_single_year_with_identical_metrics(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    data = _dataset(["target", "background", "target", "background"])
    evaluator = _evaluator(_probabilities([0.9, 0.8, 0.7, 0.1]))

    with caplog.at_level("INFO", logger="model0.evaluator"):
        evaluator.evaluate(
            split_name="Test",
            data=data,
            y_name="label",
            decision_threshold=0.5,
            prediction_csv_path=tmp_path / "predictions.csv",
            pr_curve_path=tmp_path / "pr.jpg",
            year_values=pd.Series([2024, 2024, 2024, 2024], index=data.index),
        )

    log_text = caplog.records[-1].getMessage()
    overall_block, year_block = log_text.split("\n\n")
    assert year_block == overall_block.replace("Overall", "Year 2024")
    assert cast(FakePredictor, evaluator.predictor).call_count == 1


def test_evaluate_logs_sorted_year_metrics_from_each_years_rows(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    data = _dataset(["target", "background", "target", "background"])
    evaluator = _evaluator(_probabilities([0.9, 0.8, 0.7, 0.1]))

    with caplog.at_level("INFO", logger="model0.evaluator"):
        evaluator.evaluate(
            split_name="Any split",
            data=data,
            y_name="label",
            decision_threshold=0.5,
            prediction_csv_path=tmp_path / "predictions.csv",
            pr_curve_path=tmp_path / "pr.jpg",
            year_values=pd.Series([2024, 2023, 2024, 2023], index=data.index),
        )

    log_text = caplog.records[-1].getMessage()
    overall_block, year_2023_block, year_2024_block = log_text.split("\n\n")
    assert overall_block.startswith("=== Any split Evaluation: Overall ===")
    assert year_2023_block == (
        "=== Any split Evaluation: Year 2023 ===\n"
        "Samples: 2\n"
        "Positive samples: 0\n"
        "AP: 0.000000\n"
        "Pre: 0.000000\n"
        "Recall: 0.000000\n"
        "F1: 0.000000\n"
        "Accuracy: 0.500000"
    )
    assert year_2024_block == (
        "=== Any split Evaluation: Year 2024 ===\n"
        "Samples: 2\n"
        "Positive samples: 2\n"
        "AP: 1.000000\n"
        "Pre: 1.000000\n"
        "Recall: 1.000000\n"
        "F1: 1.000000\n"
        "Accuracy: 1.000000"
    )
    assert set(tmp_path.iterdir()) == {
        tmp_path / "predictions.csv",
        tmp_path / "pr.jpg",
    }


def test_evaluate_uses_fixed_report_keys_for_reserved_positive_class_name(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    data = _dataset(["avg_pre", "background"])
    evaluator = _evaluator(
        _probabilities([0.9, 0.1], positive_class="avg_pre"),
        positive_class="avg_pre",
    )

    with caplog.at_level("INFO", logger="model0.evaluator"):
        result = evaluator.evaluate(
            split_name="Test",
            data=data,
            y_name="label",
            decision_threshold=0.5,
            prediction_csv_path=tmp_path / "predictions.csv",
            pr_curve_path=tmp_path / "pr.jpg",
        )

    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1"] == 1.0
    assert "Pre: 1.000000" in caplog.records[-1].getMessage()


def test_evaluate_returns_overall_metrics_when_years_are_supplied(
    tmp_path: Path,
) -> None:
    data = _dataset(["target", "background", "target", "background"])
    evaluator = _evaluator(_probabilities([0.9, 0.8, 0.7, 0.1]))

    result = evaluator.evaluate(
        split_name="Test",
        data=data,
        y_name="label",
        decision_threshold=0.5,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "pr.jpg",
        year_values=pd.Series([2024, 2023, 2024, 2023], index=data.index),
    )

    assert result["average_precision"] == pytest.approx(5 / 6)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == 1.0
    assert result["f1"] == pytest.approx(0.8)
    assert result["accuracy"] == pytest.approx(0.75)
    assert result["pr_baseline"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("year_values", "expected_years"),
    [
        ([2024, 2024, 2024, 2024], [2024]),
        ([2024, 2023, 2024, 2023], [2023, 2024]),
    ],
)
def test_evaluate_logs_aggregate_then_metrics_for_each_year(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    year_values: list[int],
    expected_years: list[int],
) -> None:
    data = _dataset(["target", "background", "target", "background"])
    evaluator = _evaluator(_probabilities([0.9, 0.8, 0.7, 0.1]))

    with caplog.at_level("INFO", logger="model0.evaluator"):
        evaluator.evaluate(
            split_name="Any split",
            data=data,
            y_name="label",
            decision_threshold=0.5,
            prediction_csv_path=tmp_path / "predictions.csv",
            pr_curve_path=tmp_path / "pr.jpg",
            year_values=pd.Series(year_values, index=data.index),
        )

    log_text = caplog.records[-1].getMessage()
    assert [
        int(line.removeprefix("=== Any split Evaluation: Year ").removesuffix(" ==="))
        for line in log_text.splitlines()
        if line.startswith("=== Any split Evaluation: Year ")
    ] == expected_years
    assert cast(FakePredictor, evaluator.predictor).call_count == 1
