"""Test metrics, reports, and validation in model evaluation."""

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
    """Return fixed probabilities and record each prediction call."""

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
        """Return the configured probabilities for this batch."""
        self.calls.append((data, as_multiclass))
        return self.probability_data


def _data(
    labels: list[str], *, index: list[int] | list[str] | None = None
) -> pd.DataFrame:
    features = {f"A{i:02d}": range(len(labels)) for i in range(64)}
    return pd.DataFrame({**features, "target": labels}, index=index)


def _check(condition: bool, message: str) -> None:
    if not condition:
        pytest.fail(message)


def _evaluate(
    predictor: FakePredictor,
    data: pd.DataFrame,
    tmp_path: Path,
    *,
    year_values: pd.Series | None = None,
    evaluation_years: tuple[int, ...] | list[int] = (2020,),
    teacher_taxonomy: pd.DataFrame | None = None,
    test_taxonomy: pd.DataFrame | None = None,
) -> dict[str, Any]:
    if year_values is None:
        year_values = pd.Series(2020, index=data.index)
    if teacher_taxonomy is None:
        teacher_taxonomy = pd.DataFrame(
            {
                "target": predictor.class_labels,
                "family": predictor.class_labels,
            }
        ).assign(genus=None, species=None)
    if test_taxonomy is None:
        test_taxonomy = data[["target"]].assign(
            family=data["target"], genus=None, species=None
        )
    context: dict[str, Any] = {
        "split_name": "test",
        "y_name": "target",
        "year_values": year_values,
        "evaluation_years": evaluation_years,
        "teacher_taxonomy": teacher_taxonomy,
        "test_taxonomy": test_taxonomy,
    }
    return evaluate(
        predictor=predictor,
        data=data,
        context=context,
        output_dir=tmp_path / "nested",
    )


def _check_matrix(
    path: Path, labels: list[str], pairs: list[tuple[str, str]]
) -> None:
    matrix = pd.read_csv(path, index_col=0)
    expected = pd.DataFrame(0, index=labels, columns=labels)
    for actual, predicted in pairs:
        expected.loc[actual, predicted] = 1
    pd.testing.assert_frame_equal(matrix, expected, check_names=False)
    _check(matrix.to_numpy().sum() == 4, "Count every row once")


def test_rank_counts(tmp_path: Path) -> None:
    """Expand true taxa in rank matrices from a single prediction."""
    species = "Plantago lanceolata"
    classes = ["Poaceae", "Artemisia", species, "background"]
    ids = ["0001", "0002", "0003", "0004"]
    truth = pd.DataFrame(
        {
            "target": classes,
            "family": [
                "Poaceae",
                "Asteraceae",
                "Plantaginaceae",
                "Asteraceae",
            ],
            "genus": ["Poa", "Artemisia", "Plantago", "Taraxacum"],
            "species": [
                "Poa annua",
                "Artemisia vulgaris",
                species,
                "Taraxacum officinale",
            ],
        },
        index=ids,
    )
    teacher = truth.set_axis(["t1", "t2", "t3", "t4"]).iloc[::-1]
    teacher.loc["t5"] = ["Artemisia", "Asteraceae", "Artemisia", "Artemisia"]
    predictor = FakePredictor(
        pd.DataFrame(
            [
                [0.7, 0.1, 0.1, 0.1],
                [0.1, 0.1, 0.1, 0.7],
                [0.1, 0.1, 0.7, 0.1],
                [0.1, 0.7, 0.1, 0.1],
            ],
            columns=classes,
            index=ids,
        )
    )
    result = _evaluate(
        predictor,
        _data(classes, index=ids),
        tmp_path,
        year_values=pd.Series([2020, 2021, 2020, 2021], index=ids).iloc[::-1],
        evaluation_years=(2020, 2021),
        teacher_taxonomy=teacher,
        test_taxonomy=truth.iloc[::-1],
    )
    output_dir = tmp_path / "nested"
    _check(len(predictor.calls) == 1, "Predict only once")
    _check(len(list(output_dir.glob("*.csv"))) == 8, "Write eight reports")
    _check(
        predictor.calls[0][0].columns.tolist()
        == [f"A{i:02d}" for i in range(64)],
        "Predict with ordered features only",
    )
    details = pd.read_csv(result["prediction_csv_path"], dtype={"id": str})
    _check(details["id"].tolist() == ids, "Keep leading zeros")
    _check(details["year"].tolist() == [2020, 2021, 2020, 2021], "Align years")
    _check_matrix(
        result["confusion_matrix_csv_path"],
        classes,
        [
            ("Poaceae", "Poaceae"),
            ("Artemisia", "background"),
            (species, species),
            ("background", "Artemisia"),
        ],
    )
    predicted_ranks = {
        "family": ["Poaceae", "background", "Plantaginaceae", "Asteraceae"],
        "genus": ["未解析", "background", "Plantago", "Artemisia"],
        "species": ["未解析", "background", species, "未解析"],
    }
    for rank, predicted_rank in predicted_ranks.items():
        matrix_path = result[f"{rank}_confusion_matrix_csv_path"]
        _check(
            matrix_path == output_dir / f"test_confusion_matrix_{rank}.csv",
            rank,
        )
        row_labels = ["true_label", f"true_{rank}"]
        matrix = pd.read_csv(matrix_path, index_col=row_labels)
        expected = pd.DataFrame(
            [[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]],
            index=pd.MultiIndex.from_arrays(
                [classes, truth[rank]], names=row_labels
            ),
            columns=classes,
        )
        pd.testing.assert_frame_equal(
            matrix.sort_index(), expected.sort_index()
        )
        _check(matrix.to_numpy().sum() == 4, "Count every sample once")
        _check(
            details[f"true_{rank}"].tolist() == truth[rank].tolist(),
            "Keep original ranks for target and background",
        )
        _check(
            details[f"predicted_{rank}"].tolist() == predicted_rank,
            "Keep the predicted lineage",
        )
    _check(
        result["macro_f1"] == pytest.approx(0.5),
        "Score the original model classes",
    )


def test_rank_counts_missing_background_taxa(tmp_path: Path) -> None:
    """Count unresolved taxa and retain unused model columns."""
    classes = ["Urtica", "Poaceae", "background"]
    labels = ["background", "background"]
    truth = pd.DataFrame(
        {
            "target": labels,
            "family": [None, " "],
            "genus": ["", None],
            "species": [" ", ""],
        }
    )
    predictor = FakePredictor(
        pd.DataFrame([[0.8, 0.1, 0.1], [0.1, 0.1, 0.8]], columns=classes)
    )
    result = _evaluate(predictor, _data(labels), tmp_path, test_taxonomy=truth)
    details = pd.read_csv(result["prediction_csv_path"])
    for rank in ("family", "genus", "species"):
        row_labels = ["true_label", f"true_{rank}"]
        matrix = pd.read_csv(
            result[f"{rank}_confusion_matrix_csv_path"], index_col=row_labels
        )
        expected = pd.DataFrame(
            [[1, 0, 1]],
            index=pd.MultiIndex.from_tuples(
                [("background", "未解析")], names=row_labels
            ),
            columns=classes,
        )
        pd.testing.assert_frame_equal(matrix, expected)
        _check(
            details[f"true_{rank}"].tolist() == ["未解析", "未解析"],
            "Keep unresolved background ranks",
        )


def test_top1_and_lineage(tmp_path: Path) -> None:
    """Map the winner using only the teacher lineage."""
    classes = ["Alnus", "Betula", "Fagus"]
    teacher = pd.DataFrame(
        {
            "target": classes,
            "family": ["Betulaceae", "Betulaceae", "Fagaceae"],
            "genus": classes,
            "species": ["Alnus incana", "Betula nana", "Fagus sylvatica"],
        }
    )
    predictor = FakePredictor(
        pd.DataFrame([[0.30, 0.30, 0.40]], columns=classes)
    )
    for genus in ("Fagus", "changed"):
        truth = pd.DataFrame(
            {
                "target": ["Fagus"],
                "family": ["Other"],
                "genus": [genus],
                "species": [None],
            }
        )
        result = _evaluate(
            predictor,
            _data(["Fagus"]),
            tmp_path / genus,
            teacher_taxonomy=teacher,
            test_taxonomy=truth,
        )
        row = pd.read_csv(result["prediction_csv_path"]).iloc[0]
        _check(
            row.get("predicted_family") == "Fagaceae",
            "0.40 wins over 0.30 + 0.30",
        )
        _check(row["true_genus"] == genus, "Use the test genus for truth")
        _check(row["predicted_genus"] == "Fagus", "Keep the teacher genus")
        _check(
            row["true_species"] == row["predicted_species"] == "未解析",
            "Keep missing truth and unknown descendants unresolved",
        )


@pytest.mark.parametrize("other_family", ["Other", None, " "])
def test_unresolved_teacher_ancestor(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, other_family: str | None
) -> None:
    """Warn on ambiguous or missing ancestors, never infer species."""
    teacher = pd.DataFrame(
        {
            "target": ["Alnus", "Alnus", "Artemisia"],
            "family": ["Betulaceae", other_family, "Asteraceae"],
            "genus": ["Alnus", "Alnus", "Artemisia"],
            "species": ["Alnus incana", "Alnus incana", "Artemisia"],
        },
        index=["t1", "t2", "t3"],
    )
    predictor = FakePredictor(
        pd.DataFrame([[0.6, 0.4], [0.4, 0.6]], columns=["Alnus", "Artemisia"])
    )
    with caplog.at_level(logging.WARNING):
        result = _evaluate(
            predictor,
            _data(["Alnus", "Artemisia"]),
            tmp_path,
            teacher_taxonomy=teacher,
            test_taxonomy=teacher.iloc[[0, 2]].reset_index(drop=True),
        )
    _check(
        "Alnus" in caplog.text and "family" in caplog.text,
        "Warn with the target and unresolved rank",
    )
    predictions = pd.read_csv(result["prediction_csv_path"])
    _check(
        predictions["predicted_family"].tolist() == ["未解析", "Asteraceae"],
        "Only complete and unique ancestors can be reported",
    )
    _check(
        predictions["predicted_species"].tolist() == ["未解析", "未解析"],
        "Identical genus and species names still resolve to genus",
    )


def test_invalid_teacher_target(tmp_path: Path) -> None:
    """Reject a target without a rank common to all teacher rows."""
    teacher = pd.DataFrame(
        {
            "target": ["a", "a", "b"],
            "family": ["a", None, "b"],
            "genus": [None, "a", None],
            "species": [None, None, None],
        },
        index=["t1", "t2", "t3"],
    )
    predictor = FakePredictor(pd.DataFrame([[0.6, 0.4]], columns=["a", "b"]))
    with pytest.raises(ValueError, match=r"\ba\b"):
        _evaluate(predictor, _data(["a"]), tmp_path, teacher_taxonomy=teacher)


@pytest.mark.parametrize(
    "error",
    ["missing", "duplicate", "target", "year_missing", "year_duplicate"],
)
def test_inconsistent_metadata(tmp_path: Path, error: str) -> None:
    """Reject incorrect metadata before predicting any probabilities."""
    data = _data(["a", "b"], index=["001", "002"])
    truth = data[["target"]].assign(
        family=["a", "b"], genus=None, species=None
    )
    years = pd.Series(2020, index=data.index)
    if error == "target":
        truth.loc["001", "target"] = "b"
    else:
        ids = ["001", "001" if error.endswith("duplicate") else "003"]
        if error.startswith("year"):
            years.index = ids
        else:
            truth.index = ids
    predictor = FakePredictor(
        pd.DataFrame(
            [[0.6, 0.4], [0.4, 0.6]],
            columns=["a", "b"],
            index=data.index,
        )
    )
    with pytest.raises(ValueError, match=r"target|ID"):
        _evaluate(
            predictor, data, tmp_path, year_values=years, test_taxonomy=truth
        )
    _check(not predictor.calls, "Validate row identity before prediction")


@pytest.mark.parametrize("class_labels", [["a"], ["a", "a"]])
def test_evaluate_rejects_too_few_unique_classes(
    class_labels: list[str], tmp_path: Path
) -> None:
    """Require at least two distinct classes before prediction."""
    predictor = FakePredictor(
        pd.DataFrame(columns=class_labels), class_labels=class_labels
    )

    with pytest.raises(ValueError, match="at least two unique classes"):
        _evaluate(predictor, _data(["a"]), tmp_path)


@pytest.mark.parametrize("second_id", ["t1", "", None])
def test_invalid_teacher_ids(tmp_path: Path, second_id: str | None) -> None:
    """Reject duplicate or missing teacher IDs."""
    teacher = pd.DataFrame(
        {"target": ["a", "b"], "family": ["a", "b"]},
        index=["t1", second_id],
    ).assign(genus=None, species=None)
    predictor = FakePredictor(pd.DataFrame([[0.6, 0.4]], columns=["a", "b"]))
    with pytest.raises(ValueError, match="ID"):
        _evaluate(predictor, _data(["a"]), tmp_path, teacher_taxonomy=teacher)
    _check(not predictor.calls, "Validate teacher IDs before prediction")


def test_missing_model_label_in_truth(tmp_path: Path) -> None:
    """Reject models missing a test label before counting."""
    predictor = FakePredictor(
        pd.DataFrame(
            [[0.8, 0.2], [0.2, 0.8]], columns=["Poaceae", "background"]
        )
    )
    with pytest.raises(ValueError, match="Artemisia"):
        _evaluate(predictor, _data(["Poaceae", "Artemisia"]), tmp_path)
    _check(not predictor.calls, "Reject missing labels before prediction")


def test_evaluate_computes_metrics_with_argmax(tmp_path: Path) -> None:
    """Compute metrics from the class with the highest probability."""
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

    _check(
        len(predictor.calls) == 1 and predictor.calls[0][1],
        "Predict exactly once with multiclass probabilities",
    )
    _check(
        result["accuracy"] == pytest.approx(0.5),
        "Match the expected overall accuracy",
    )
    _check(
        result["balanced_accuracy"] == pytest.approx(0.5),
        "Match the expected balanced accuracy",
    )
    _check(
        result["macro_f1"] == pytest.approx(2 / 9),
        "Match the expected macro F1",
    )
    _check(
        result["macro_precision"] == pytest.approx(0.25),
        "Match the expected macro precision",
    )
    _check(
        result["macro_recall"] == pytest.approx(0.25),
        "Match the expected macro recall",
    )


def test_evaluate_saves_compact_predictions_and_all_artifacts(
    tmp_path: Path,
) -> None:
    """Write compact prediction details and each evaluation report."""
    probabilities = pd.DataFrame(
        [[0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.5, 0.2, 0.3]],
        columns=["a", "b", "c"],
    )
    data = _data(["a", "c", "c"])

    result = _evaluate(FakePredictor(probabilities), data, tmp_path)

    _check(
        set(result)
        == {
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
            "family_confusion_matrix_csv_path",
            "genus_confusion_matrix_csv_path",
            "species_confusion_matrix_csv_path",
            "top_confusion_pairs_csv_path",
        },
        "Return the expected metrics and report paths",
    )
    prediction_data = pd.read_csv(result["prediction_csv_path"])
    _check(
        prediction_data.columns.tolist()
        == [
            "id",
            "year",
            "true_label",
            "predicted_label",
            "predicted_probability",
            "is_correct",
            *[
                column
                for rank in range(1, 6)
                for column in (
                    f"rank_{rank}_label",
                    f"rank_{rank}_probability",
                )
            ],
            "true_family",
            "predicted_family",
            "true_genus",
            "predicted_genus",
            "true_species",
            "predicted_species",
        ],
        "Write the expected prediction report columns",
    )
    _check(
        prediction_data["predicted_label"].tolist() == ["a", "b", "a"],
        "Record the predicted class for each row",
    )
    _check(
        prediction_data["predicted_probability"].tolist()
        == pytest.approx([0.6, 0.7, 0.5]),
        "Record the probability of each predicted class",
    )
    _check(
        prediction_data["is_correct"].tolist() == [True, False, False],
        "Record row-level prediction correctness",
    )
    _check(
        prediction_data["rank_4_label"].isna().all(),
        "Leave unavailable ranked labels empty",
    )
    _check(
        "a" not in prediction_data.columns,
        "Exclude raw class probability columns",
    )

    per_class_data = pd.read_csv(result["per_class_csv_path"])
    _check(
        per_class_data.columns.tolist()
        == [
            "scope",
            "year",
            "class_label",
            "support",
            "AP",
            "recall",
            "precision",
            "F1",
        ],
        "Write the expected class report columns",
    )
    _check(
        per_class_data["support"].tolist() == [1, 0, 2, 1, 0, 2],
        "Report class support for both scopes",
    )

    confusion_data = pd.read_csv(
        result["confusion_matrix_csv_path"], index_col=0
    )
    _check(
        confusion_data.to_numpy().tolist()
        == [
            [1, 0, 0],
            [0, 0, 0],
            [1, 1, 0],
        ],
        "Match the expected confusion matrix",
    )
    confusion_pairs = pd.read_csv(result["top_confusion_pairs_csv_path"])
    _check(
        confusion_pairs.to_dict("records")
        == [
            {"true_label": "c", "predicted_label": "a", "count": 1},
            {"true_label": "c", "predicted_label": "b", "count": 1},
        ],
        "List the two observed confusion pairs",
    )


def test_argmax_tie_uses_predictor_class_order(tmp_path: Path) -> None:
    """Break probability ties by the predictor's class order."""
    probabilities = pd.DataFrame([[0.5, 0.5]], columns=["b", "a"])

    _evaluate(FakePredictor(probabilities), _data(["b"]), tmp_path)

    prediction_data = pd.read_csv(tmp_path / "nested" / "test_predictions.csv")
    _check(
        prediction_data.loc[0, "predicted_label"] == "b",
        "Break probability ties in predictor class order",
    )


@pytest.mark.parametrize(
    "probabilities",
    [pd.Series([0.6]), np.array([[0.6, 0.4]])],
    ids=["series", "array"],
)
def test_evaluate_requires_probability_dataframe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    probabilities: pd.Series | np.ndarray,
) -> None:
    """Require a DataFrame before checking probability alignment."""
    predictor = FakePredictor(pd.DataFrame(columns=["a", "b"]))
    monkeypatch.setattr(
        predictor, "predict_proba", Mock(return_value=probabilities)
    )

    with pytest.raises(
        TypeError,
        match=r"predictor\.predict_proba must return a pandas DataFrame\.",
    ):
        _evaluate(predictor, _data(["a"]), tmp_path)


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
    """Reject nonfinite or out-of-range probability values."""
    with pytest.raises(ValueError, match=message):
        _evaluate(FakePredictor(probabilities), _data(["a"]), tmp_path)


def test_evaluate_accepts_float32_probability_rounding(tmp_path: Path) -> None:
    """Allow small row-sum deviations from float32 rounding."""
    probabilities = pd.DataFrame(
        np.array([[0.4, 0.3, 0.3000002]], dtype=np.float32),
        columns=["a", "b", "c"],
    )

    result = _evaluate(FakePredictor(probabilities), _data(["a"]), tmp_path)

    _check(
        result["accuracy"] == pytest.approx(1.0, rel=0, abs=0),
        "Retain the correct prediction after float32 rounding",
    )


def test_evaluate_warns_and_continues_for_unnormalized_probabilities(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Warn about nonunit row sums and still compute metrics."""
    probabilities = pd.DataFrame([[0.4, 0.4]], columns=["a", "b"])

    with caplog.at_level(logging.WARNING):
        result = _evaluate(
            FakePredictor(probabilities), _data(["a"]), tmp_path
        )

    _check(
        result["accuracy"] == pytest.approx(1.0, rel=0, abs=0),
        "Retain the correct prediction despite a nonunit row sum",
    )
    _check(
        "Probability rows do not sum to 1.0" in caplog.text,
        "Log the probability row-sum warning",
    )
    _check(
        "Continuing evaluation" in caplog.text,
        "Log that evaluation continued",
    )


def test_evaluate_requires_probability_columns_in_class_order(
    tmp_path: Path,
) -> None:
    """Require probability columns in the predictor's class order."""
    probabilities = pd.DataFrame([[0.5, 0.5]], columns=["b", "a"])
    predictor = FakePredictor(probabilities, class_labels=["a", "b"])

    with pytest.raises(ValueError, match=r"exactly match.*order"):
        _evaluate(predictor, _data(["a"]), tmp_path)


def test_evaluate_requires_probability_index_alignment(tmp_path: Path) -> None:
    """Require the probability index to match input row order."""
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
    """Include absent classes and handle years with no observations."""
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

    _check(
        len(predictor.calls) == 1,
        "Use one prediction for the overall and yearly reports",
    )
    pd.testing.assert_frame_equal(
        predictor.calls[0][0], data.drop(columns="target")
    )
    _check(
        "year" not in data.columns,
        "Keep the source frame free of added year values",
    )
    _check(
        result["macro_ap"] == pytest.approx(7 / 12),
        "Include the absent class in macro average precision",
    )
    _check(
        result["accuracy"] == pytest.approx(0.5),
        "Match the fixture's overall accuracy",
    )
    _check(
        result["balanced_accuracy"] == pytest.approx(0.5),
        "Match the fixture's balanced accuracy",
    )
    for name in ("macro_precision", "macro_recall", "macro_f1"):
        _check(
            result[name] == pytest.approx(0.375),
            "Match each hard-classification macro metric",
        )

    summary = pd.read_csv(result["metrics_csv_path"])
    _check(
        summary.columns.tolist()
        == [
            "scope",
            "year",
            "support",
            "OA",
            "AP",
            "recall",
            "precision",
            "F1",
        ],
        "Write the expected summary report columns",
    )
    _check(
        summary["scope"].tolist() == ["overall", "year", "year", "year"],
        "Write overall and annual report scopes",
    )
    _check(
        pd.isna(summary.loc[0, "year"]),
        "Leave the overall summary year empty",
    )
    _check(
        summary.loc[1:, "year"].tolist() == [2020, 2021, 2022],
        "Report sorted unique years including the empty year",
    )
    _check(
        summary["support"].tolist() == [4, 2, 0, 2],
        "Preserve the sample count of each scope",
    )
    _check(
        summary.loc[1:, "support"].sum() == summary.loc[0, "support"],
        "Reconcile the yearly sample counts with the overall count",
    )
    _check(
        summary.loc[0, ["OA", "AP", "recall", "precision", "F1"]].tolist()
        == pytest.approx([0.5, 7 / 12, 0.375, 0.375, 0.375]),
        "Match the overall summary metrics",
    )
    _check(
        summary.loc[1, ["OA", "AP", "recall", "precision", "F1"]].tolist()
        == pytest.approx([0.5, 0.5, 0.25, 0.125, 1 / 6]),
        "Match the 2020 summary metrics",
    )
    _check(
        summary.loc[2, ["OA", "AP", "recall", "precision", "F1"]].isna().all(),
        "Leave metrics empty in the year without samples",
    )
    _check(
        summary.loc[3, ["OA", "AP", "recall", "precision", "F1"]].tolist()
        == pytest.approx([0.5, 0.5, 0.25, 0.25, 0.25]),
        "Match the 2022 summary metrics",
    )

    assert_yearly_class_reports(result, classes)
    predictions = pd.read_csv(result["prediction_csv_path"])
    _check(
        predictions["id"].tolist() == index,
        "Keep the row IDs in input order",
    )
    _check(
        predictions["year"].tolist() == years.tolist(),
        "Keep the year values aligned with the input rows",
    )
    _check(
        predictions["true_label"].tolist() == data["target"].tolist(),
        "Keep the true labels aligned with the input rows",
    )
    _check(
        "2021" in caplog.text,
        "Mention the empty year in the evaluation log",
    )
    _check(
        any(record.levelno == logging.WARNING for record in caplog.records),
        "Log a warning for the year without samples",
    )
    for value in ("0.500000", "0.583333", "0.375000", "0.125000", "0.166667"):
        _check(
            value in caplog.text,
            "Include each formatted metric value in the log",
        )
    for metric in ("OA", "AP", "recall", "precision", "F1"):
        _check(
            metric in caplog.text,
            "Include each requested metric name in the log",
        )


def assert_yearly_class_reports(
    result: dict[str, Any], classes: list[str]
) -> None:
    """Verify class support and metrics across all report scopes."""
    per_class = pd.read_csv(result["per_class_csv_path"])
    _check(
        per_class["class_label"].tolist() == classes * 4,
        "Keep the full class order in all report scopes",
    )
    overall = per_class.loc[per_class["scope"] == "overall"]
    _check(
        overall["year"].isna().all(),
        "Leave the overall class-report years empty",
    )
    _check(
        overall["support"].tolist() == [1, 1, 2, 0],
        "Match the overall support of every class",
    )
    _check(
        overall["AP"].tolist() == pytest.approx([1, 0.5, 5 / 6, 0]),
        "Match the overall AP of every class",
    )
    _check(
        overall["precision"].tolist() == pytest.approx([1, 0, 0.5, 0]),
        "Match the overall precision of every class",
    )
    _check(
        overall["recall"].tolist() == pytest.approx([1, 0, 0.5, 0]),
        "Match the overall recall of every class",
    )
    _check(
        overall["F1"].tolist() == pytest.approx([1, 0, 0.5, 0]),
        "Match the overall F1 of every class",
    )
    empty_year = per_class.loc[per_class["year"] == 2021]
    _check(
        empty_year["support"].tolist() == [0] * 4,
        "Set class support to zero in the empty year",
    )
    _check(
        empty_year[["AP", "recall", "precision", "F1"]].isna().all().all(),
        "Leave class metrics empty in the empty year",
    )
    for year in (2020, 2022):
        _check(
            per_class.loc[per_class["year"] == year, "support"].sum() == 2,
            "Match the class support total in each observed year",
        )


def test_single_year_report_matches_overall_with_unobserved_classes(
    tmp_path: Path,
) -> None:
    """Match yearly and overall metrics for a single year."""
    data = _data(["background", "background"], index=[8, 2])
    probabilities = pd.DataFrame(
        [[0.8, 0.2], [0.7, 0.3]], columns=["background", "a"], index=data.index
    )
    result = _evaluate(FakePredictor(probabilities), data, tmp_path)
    summary = pd.read_csv(result["metrics_csv_path"])
    _check(len(summary) == 2, "Write one overall row and one yearly row")
    _check(
        summary["support"].tolist() == [2, 2],
        "Report the same support for both scopes",
    )
    _check(
        summary.loc[:, ["OA", "AP", "recall", "precision", "F1"]]
        .to_numpy()
        .tolist()
        == [[1, 0.5, 0.5, 0.5, 0.5], [1, 0.5, 0.5, 0.5, 0.5]],
        "Match summary metrics across the two scopes",
    )
    _check(
        result["balanced_accuracy"] == 1,
        "Count only observed classes in balanced accuracy",
    )
    _check(
        result["macro_recall"] == pytest.approx(0.5, rel=0, abs=0),
        "Include the absent class in macro recall",
    )


def test_all_wrong_predictions_zero_hard_metrics_but_nonzero_probability_ap(
    tmp_path: Path,
) -> None:
    """Distinguish probability-based AP from predicted-label metrics."""
    data = _data(["a", "b"])
    probabilities = pd.DataFrame([[0.1, 0.9], [0.9, 0.1]], columns=["a", "b"])
    result = _evaluate(FakePredictor(probabilities), data, tmp_path)

    _check(
        result["accuracy"] == 0,
        "Report zero accuracy when every predicted label is wrong",
    )
    _check(
        result["balanced_accuracy"] == 0,
        "Report zero balanced accuracy for all wrong labels",
    )
    _check(
        result["macro_ap"] == pytest.approx(0.5, rel=0, abs=0),
        "Compute nonzero AP from the class probabilities",
    )
    for metric in ("macro_precision", "macro_recall", "macro_f1"):
        _check(
            result[metric] == 0,
            "Report zero for each hard-classification macro metric",
        )
    per_class = pd.read_csv(result["per_class_csv_path"])
    _check(
        (per_class[["precision", "recall", "F1"]] == 0).all().all(),
        "Report zero hard metrics for every class and scope",
    )
    _check(
        per_class["AP"].tolist() == [0.5] * 4,
        "Report class AP in both scopes",
    )


def test_generated_report_paths_are_distinct(tmp_path: Path) -> None:
    """Return a unique path for every report."""
    predictor = FakePredictor(pd.DataFrame([[0.6, 0.4]], columns=["a", "b"]))
    result = _evaluate(predictor, _data(["a"]), tmp_path)
    paths = [
        value for key, value in result.items() if key.endswith("_csv_path")
    ]
    _check(
        len(paths) == len(set(paths)) == 8,
        "Return a unique output path for each report",
    )
    _check(
        all(Path(path).name.startswith("test_") for path in paths),
        "Prefix each report name with its split name",
    )


def test_prediction_timing_excludes_metric_and_file_work(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Time synchronized prediction separately from report writing."""
    events = []
    clock = iter([10.0, 12.0])

    def tick() -> float:
        events.append("clock")
        return next(clock)

    def synchronize() -> None:
        events.append("sync")

    probabilities = pd.DataFrame([[0.6, 0.4], [0.2, 0.8]], columns=["a", "b"])
    predictor = FakePredictor(probabilities)

    def predict(data: pd.DataFrame, *, as_multiclass: bool) -> pd.DataFrame:
        _check(len(data) == 2, "Time the full prediction batch")
        _check(as_multiclass, "Request one probability per class")
        events.append("predict")
        return probabilities

    monkeypatch.setattr(predictor, "predict_proba", predict)
    monkeypatch.setattr(evaluator_module, "perf_counter", tick)
    monkeypatch.setattr(evaluator_module, "synchronize_cuda", synchronize)
    result = _evaluate(predictor, _data(["a", "b"]), tmp_path)
    _check(
        events == ["sync", "clock", "predict", "sync", "clock"],
        "Time prediction between the two synchronization calls",
    )
    _check(
        result["prediction_seconds"] == pytest.approx(2.0, rel=0, abs=0),
        "Report the elapsed prediction time",
    )
    _check(
        result["rows_per_second"] == pytest.approx(1.0, rel=0, abs=0),
        "Compute throughput from the measured prediction time",
    )


def test_synchronization_is_safe_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Synchronize CUDA only when a CUDA device is available."""
    cuda = Mock()
    cuda.is_available.return_value = False
    monkeypatch.setattr(evaluator_module, "torch", Mock(cuda=cuda))
    evaluator_module.synchronize_cuda()
    cuda.synchronize.assert_not_called()
    cuda.is_available.return_value = True
    evaluator_module.synchronize_cuda()
    cuda.synchronize.assert_called_once_with()


def test_repeated_calls_use_current_predictor_classes_without_shared_state(
    tmp_path: Path,
) -> None:
    """Read the current class order for each evaluation."""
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
        _check(
            result["class_count"] == len(classes),
            "Read the predictor's current class count",
        )
        _check(
            result["accuracy"] == pytest.approx(1.0, rel=0, abs=0),
            "Compute accurate predictions in each independent call",
        )
        per_class = pd.read_csv(result["per_class_csv_path"])
        _check(
            per_class["class_label"].tolist() == classes * 2,
            "Use the current class order in both report scopes",
        )
        predictions = pd.read_csv(result["prediction_csv_path"])
        _check(
            predictions["predicted_label"].tolist() == [predicted],
            "Use the current class order to determine the prediction",
        )
    _check(
        len(predictor.calls) == 2,
        "Call the reused predictor once for each evaluation",
    )
    _check(len(other.calls) == 1, "Call the other predictor once")


def test_zero_prediction_time_has_no_rows_per_second(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Return no throughput estimate for a zero-duration prediction."""
    monkeypatch.setattr(evaluator_module, "perf_counter", lambda: 10.0)
    monkeypatch.setattr(evaluator_module, "synchronize_cuda", Mock())
    predictor = FakePredictor(pd.DataFrame([[0.6, 0.4]], columns=["a", "b"]))

    result = _evaluate(predictor, _data(["a"]), tmp_path)

    _check(
        result["prediction_seconds"] == pytest.approx(0.0, rel=0, abs=0),
        "Report the measured zero-duration prediction time",
    )
    _check(
        result["rows_per_second"] is None,
        "Leave throughput unset when prediction takes zero time",
    )
