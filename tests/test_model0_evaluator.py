from __future__ import annotations

from collections.abc import Hashable
from pathlib import Path
from typing import Any, cast
import warnings

import pandas as pd
import pytest
import matplotlib.pyplot as plt
from sklearn.exceptions import UndefinedMetricWarning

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


@pytest.mark.parametrize(
    ("extra_kwargs", "exception_type", "message"),
    [
        ({"true_taxon": pd.Series(["other"])}, ValueError, "must be provided together"),
        (
            {"confusion_table_path": Path("confusion.csv")},
            ValueError,
            "must be provided together",
        ),
        (
            {"true_taxon": ["other"], "confusion_table_path": Path("confusion.csv")},
            TypeError,
            "true_taxon must be a pandas Series",
        ),
        (
            {
                "true_taxon": pd.Series(["other"]),
                "confusion_table_path": "confusion.csv",
            },
            TypeError,
            "confusion_table_path must be a pathlib.Path",
        ),
    ],
)
def test_evaluate_validates_confusion_table_arguments(
    extra_kwargs: dict[str, object],
    exception_type: type[Exception],
    message: str,
) -> None:
    evaluator = _evaluator(_probabilities([0.8]))

    with pytest.raises(exception_type, match=message):
        evaluator.evaluate(**_evaluate_kwargs(), **extra_kwargs)


def test_evaluate_rejects_misaligned_true_taxon_index() -> None:
    data = _dataset(["background", "background"])
    true_taxon = pd.Series(["species a", "species b"], index=[1, 0])
    evaluator = _evaluator(_probabilities([0.8, 0.2]))

    with pytest.raises(ValueError, match="index must exactly match data.index"):
        evaluator.evaluate(
            split_name="test_full",
            data=data,
            y_name="label",
            decision_threshold=0.5,
            prediction_csv_path=Path("predictions.csv"),
            pr_curve_path=Path("pr.jpg"),
            true_taxon=true_taxon,
            confusion_table_path=Path("confusion.csv"),
        )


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


def test_evaluate_writes_confused_and_missed_taxa_tables(tmp_path: Path) -> None:
    data = _dataset(
        ["target", "target", "background", "background", "background", "background"]
    )
    true_taxon = pd.Series(
        ["target", "target", "species a", "species a", "species b", "species b"]
    )
    predictor = FakePredictor(_probabilities([0.9, 0.5, 0.8, 0.2, 0.7, 0.1]))
    evaluator = Evaluator(predictor=predictor, positive_class="target")
    confusion_table_path = tmp_path / "test_full"

    result = evaluator.evaluate(
        split_name="test_full",
        data=data,
        y_name="label",
        decision_threshold=0.5,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "pr.jpg",
        true_taxon=true_taxon,
        confusion_table_path=confusion_table_path,
    )

    confused_taxa = pd.read_csv(confusion_table_path / "confused_taxa.csv")
    assert confused_taxa.columns.tolist() == [
        "actual_taxon",
        "sample_count",
        "confused_count",
        "confusion_rate",
    ]
    assert confused_taxa["actual_taxon"].tolist() == ["species a", "species b"]
    assert confused_taxa["sample_count"].tolist() == [2, 2]
    assert confused_taxa["confused_count"].tolist() == [1, 1]
    assert confused_taxa["confusion_rate"].tolist() == pytest.approx([0.5, 0.5])

    missed_taxa = pd.read_csv(confusion_table_path / "missed_taxa.csv")
    assert missed_taxa.to_dict(orient="records") == [
        {
            "actual_taxon": "target",
            "sample_count": 2,
            "missed_count": 1,
            "miss_rate": 0.5,
        }
    ]
    assert result["confusion_table_path"] == confusion_table_path
    assert predictor.last_data is data


def test_evaluate_writes_empty_confused_taxa_table(tmp_path: Path) -> None:
    data = _dataset(["target", "target"])
    evaluator = _evaluator(_probabilities([0.9, 0.8]))
    confusion_table_path = tmp_path / "test_full"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        evaluator.evaluate(
            split_name="test_full",
            data=data,
            y_name="label",
            decision_threshold=0.5,
            prediction_csv_path=tmp_path / "predictions.csv",
            pr_curve_path=tmp_path / "pr.jpg",
            true_taxon=pd.Series(["target", "target"]),
            confusion_table_path=confusion_table_path,
        )

    confused_taxa = pd.read_csv(confusion_table_path / "confused_taxa.csv")
    assert confused_taxa.empty
    assert confused_taxa.columns.tolist() == [
        "actual_taxon",
        "sample_count",
        "confused_count",
        "confusion_rate",
    ]
    missed_taxa = pd.read_csv(confusion_table_path / "missed_taxa.csv")
    assert missed_taxa.to_dict(orient="records") == [
        {
            "actual_taxon": "target",
            "sample_count": 2,
            "missed_count": 0,
            "miss_rate": 0.0,
        }
    ]


def test_evaluate_omits_unobserved_categorical_taxa_from_confusion_table(
    tmp_path: Path,
) -> None:
    data = _dataset(["target", "background", "background", "background"])
    true_taxon = pd.Series(
        pd.Categorical(
            ["target", "species a", "species a", pd.NA],
            categories=["target", "species a", "species unused"],
        )
    )
    evaluator = _evaluator(_probabilities([0.9, 0.8, 0.2, 0.9]))
    confusion_table_path = tmp_path / "test_full"

    evaluator.evaluate(
        split_name="test_full",
        data=data,
        y_name="label",
        decision_threshold=0.5,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "pr.jpg",
        true_taxon=true_taxon,
        confusion_table_path=confusion_table_path,
    )

    confused_taxa = pd.read_csv(confusion_table_path / "confused_taxa.csv")
    assert len(confused_taxa) == 2
    assert confused_taxa["actual_taxon"].isna().tolist() == [True, False]
    assert confused_taxa["actual_taxon"].iloc[1] == "species a"
    assert confused_taxa["sample_count"].tolist() == [1, 2]
    assert confused_taxa["confused_count"].tolist() == [1, 1]
    assert confused_taxa["confusion_rate"].tolist() == pytest.approx([1.0, 0.5])


def test_evaluate_sorts_equal_rates_by_confused_count_descending(
    tmp_path: Path,
) -> None:
    data = _dataset(
        [
            "target",
            "background",
            "background",
            "background",
            "background",
            "background",
            "background",
        ]
    )
    true_taxon = pd.Series(
        [
            "target",
            "species b",
            "species b",
            "species a",
            "species a",
            "species a",
            "species a",
        ]
    )
    evaluator = _evaluator(_probabilities([0.9, 0.8, 0.2, 0.9, 0.8, 0.2, 0.1]))
    confusion_table_path = tmp_path / "test_full"

    evaluator.evaluate(
        split_name="test_full",
        data=data,
        y_name="label",
        decision_threshold=0.5,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "pr.jpg",
        true_taxon=true_taxon,
        confusion_table_path=confusion_table_path,
    )

    confused_taxa = pd.read_csv(confusion_table_path / "confused_taxa.csv")
    assert confused_taxa["actual_taxon"].tolist() == ["species a", "species b"]
    assert confused_taxa["confused_count"].tolist() == [2, 1]
    assert confused_taxa["confusion_rate"].tolist() == pytest.approx([0.5, 0.5])


def test_evaluate_retains_missing_actual_taxon_group(tmp_path: Path) -> None:
    data = _dataset(["target", "background", "background"])
    true_taxon = pd.Series(["target", pd.NA, pd.NA], dtype="string")
    evaluator = _evaluator(_probabilities([0.9, 0.8, 0.2]))
    confusion_table_path = tmp_path / "test_full"

    evaluator.evaluate(
        split_name="test_full",
        data=data,
        y_name="label",
        decision_threshold=0.5,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "pr.jpg",
        true_taxon=true_taxon,
        confusion_table_path=confusion_table_path,
    )

    confused_taxa = pd.read_csv(confusion_table_path / "confused_taxa.csv")
    assert len(confused_taxa) == 1
    assert confused_taxa["actual_taxon"].isna().tolist() == [True]
    assert confused_taxa["sample_count"].tolist() == [2]
    assert confused_taxa["confused_count"].tolist() == [1]
    assert confused_taxa["confusion_rate"].tolist() == pytest.approx([0.5])


def test_evaluate_rejects_taxon_tables_without_target_samples(tmp_path: Path) -> None:
    data = _dataset(["background", "background"])
    evaluator = _evaluator(_probabilities([0.8, 0.2]))
    confusion_table_path = tmp_path / "test_full"

    with pytest.raises(ValueError, match="true_taxon must contain the positive class"):
        evaluator.evaluate(
            split_name="test_full",
            data=data,
            y_name="label",
            decision_threshold=0.5,
            prediction_csv_path=tmp_path / "predictions.csv",
            pr_curve_path=tmp_path / "pr.jpg",
            true_taxon=pd.Series(["species a", "species b"]),
            confusion_table_path=confusion_table_path,
        )

    assert not confusion_table_path.exists()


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
        "pr_baseline",
        "prediction_csv_path",
        "pr_curve_path",
        "confusion_table_path",
    }
    assert result["split_name"] == "Test"
    assert result["sample_count"] == 3
    assert result["positive_count"] == 2
    assert result["average_precision"] == pytest.approx(5 / 6)
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx(0.5)
    assert result["pr_baseline"] == pytest.approx(2 / 3)
    assert result["prediction_csv_path"] == tmp_path / "predictions.csv"
    assert result["pr_curve_path"] == tmp_path / "pr.jpg"
    assert result["confusion_table_path"] is None


def test_evaluate_logs_imbalanced_report_and_metrics(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    data = _dataset(["target", "background", "target", "background"])
    evaluator = _evaluator(_probabilities([0.9, 0.8, 0.7, 0.1]))
    confusion_table_path = tmp_path / "test_full"
    true_taxon = pd.Series(["target", "species a", "target", "species b"])

    with caplog.at_level("INFO", logger="model0.evaluator"):
        evaluator.evaluate(
            split_name="Test",
            data=data,
            y_name="label",
            decision_threshold=0.5,
            prediction_csv_path=tmp_path / "predictions.csv",
            pr_curve_path=tmp_path / "pr.jpg",
            true_taxon=true_taxon,
            confusion_table_path=confusion_table_path,
        )

    records = [
        record
        for record in caplog.records
        if record.name == "model0.evaluator" and record.levelname == "INFO"
    ]
    assert len(records) == 1
    log_text = records[0].getMessage()
    assert "=== Test Evaluation ===" in log_text
    assert "Decision threshold:" in log_text
    assert "Samples:" in log_text
    assert "Positive samples:" in log_text
    assert "Average precision:" in log_text
    assert "PR baseline:" in log_text
    assert "Precision:" in log_text
    assert "Recall:" in log_text
    assert "F1:" in log_text
    assert "avg / total" in log_text
    assert f"Saved predictions to {tmp_path / 'predictions.csv'}" in log_text
    assert f"Saved PR curve to {tmp_path / 'pr.jpg'}" in log_text
    assert (
        f"Saved confused taxa to {confusion_table_path / 'confused_taxa.csv'}"
        in log_text
    )
    assert (
        f"Saved missed taxa to {confusion_table_path / 'missed_taxa.csv'}" in log_text
    )
