from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from typing import Any, ClassVar, cast

import pandas as pd
import pytest


class FakeTabularPredictor:
    init_kwargs: ClassVar[list[dict[str, object]]] = []
    fit_kwargs: ClassVar[list[dict[str, object]]] = []
    last_instance: ClassVar[FakeTabularPredictor | None] = None

    def __init__(self, **kwargs: object) -> None:
        self.init_kwargs.append(kwargs)
        FakeTabularPredictor.last_instance = self
        self.class_labels = ["background", "target"]
        self.class_labels_internal_map = {"background": 0, "target": 1}
        self.positive_class = kwargs.get("positive_class")
        self.decision_threshold = 0.5
        self.calibrate_decision_threshold_calls = 0
        self.set_decision_threshold_calls = 0
        self.predict_call_count = 0
        self.predict_proba_call_count = 0

    def fit(self, *_args: object, **kwargs: object) -> FakeTabularPredictor:
        self.fit_kwargs.append(kwargs)
        return self

    def calibrate_decision_threshold(self, *, metric: object) -> float:
        self.calibrate_decision_threshold_calls += 1
        return 0.42

    def set_decision_threshold(self, threshold: float) -> None:
        self.set_decision_threshold_calls += 1
        self.decision_threshold = threshold

    def predict(self, data: pd.DataFrame) -> pd.Series:
        self.predict_call_count += 1
        return pd.Series(["target"] * len(data), index=data.index, name="label")

    def predict_proba(
        self,
        data: pd.DataFrame,
        *,
        as_multiclass: bool,
    ) -> pd.DataFrame:
        self.predict_proba_call_count += 1
        assert as_multiclass is True
        return pd.DataFrame(
            {
                "background": [0.8, 0.2][: len(data)],
                "target": [0.2, 0.8][: len(data)],
            },
            index=data.index,
        )

    def delete_models(self, *, models_to_keep: str, dry_run: bool) -> None:
        self.models_to_keep = models_to_keep
        self.dry_run = dry_run

    def save_space(self) -> None:
        self.space_saved = True


def _load_models_module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    FakeTabularPredictor.init_kwargs.clear()
    FakeTabularPredictor.fit_kwargs.clear()
    FakeTabularPredictor.last_instance = None
    autogluon_module = types.ModuleType("autogluon")
    tabular_module = types.ModuleType("autogluon.tabular")
    setattr(tabular_module, "TabularPredictor", FakeTabularPredictor)
    monkeypatch.setitem(sys.modules, "autogluon", autogluon_module)
    monkeypatch.setitem(sys.modules, "autogluon.tabular", tabular_module)
    sys.modules.pop("model0.models", None)
    return importlib.import_module("model0.models")


def test_run_autogluon_forwards_positive_class_to_tabular_predictor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))
    dataset = pd.DataFrame(
        {
            "feature": [0, 1],
            "label": ["target", "background"],
        }
    )

    models.run_autogluon(
        train_data=dataset,
        val_sparse_data=dataset,
        val_data=dataset,
        test_sparse_data=dataset,
        test_data=dataset,
        results_dir=tmp_path,
        positive_class="target",
    )

    assert FakeTabularPredictor.init_kwargs[-1]["positive_class"] == "target"


def test_run_autogluon_uses_default_threshold_and_saves_pr_curves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))
    dataset = pd.DataFrame(
        {
            "feature": [0, 1],
            "label": ["target", "background"],
        }
    )
    val_sparse_data = pd.DataFrame(
        {
            "feature": [91, 92],
            "label": ["background", "target"],
        }
    )

    models.run_autogluon(
        train_data=dataset,
        val_sparse_data=val_sparse_data,
        val_data=dataset,
        test_sparse_data=dataset,
        test_data=dataset,
        results_dir=tmp_path,
        positive_class="target",
    )

    predictor = FakeTabularPredictor.last_instance
    assert predictor is not None
    assert predictor.calibrate_decision_threshold_calls == 0
    assert predictor.set_decision_threshold_calls == 0
    assert predictor.decision_threshold == 0.5
    assert predictor.predict_call_count == 5
    assert predictor.predict_proba_call_count == 5
    tuning_data = FakeTabularPredictor.fit_kwargs[-1]["tuning_data"]
    assert isinstance(tuning_data, pd.DataFrame)
    assert tuning_data["feature"].tolist() == [91, 92]
    assert (tmp_path / "autogluon" / "train_pr_curve.jpg").is_file()
    assert (tmp_path / "autogluon" / "validation_sparse_pr_curve.jpg").is_file()
    assert (tmp_path / "autogluon" / "validation_pr_curve.jpg").is_file()
    assert (tmp_path / "autogluon" / "test_sparse_pr_curve.jpg").is_file()
    assert (tmp_path / "autogluon" / "test_pr_curve.jpg").is_file()


def test_run_autogluon_saves_test_pr_curve_when_test_has_only_background(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))
    train_val_data = pd.DataFrame(
        {
            "feature": [0, 1],
            "label": ["target", "background"],
        }
    )
    test_data = pd.DataFrame(
        {
            "feature": [2, 3],
            "label": ["background", "background"],
        }
    )

    models.run_autogluon(
        train_data=train_val_data,
        val_sparse_data=train_val_data,
        val_data=train_val_data,
        test_sparse_data=test_data,
        test_data=test_data,
        results_dir=tmp_path,
        positive_class="target",
    )

    predictor = FakeTabularPredictor.last_instance
    assert predictor is not None
    assert predictor.predict_proba_call_count == 5
    assert (tmp_path / "autogluon" / "test_sparse_pr_curve.jpg").is_file()
    assert (tmp_path / "autogluon" / "test_pr_curve.jpg").is_file()
    assert not (tmp_path / "autogluon" / "test_confusion_matrix.jpg").exists()


def test_run_autogluon_rejects_empty_sparse_validation_before_fit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))
    dataset = pd.DataFrame(
        {
            "feature": [0, 1],
            "label": ["target", "background"],
        }
    )
    empty_val_sparse_data = pd.DataFrame({"feature": [], "label": []})

    with pytest.raises(
        ValueError,
        match="Validation Sparse is empty and cannot be used as tuning data.",
    ):
        models.run_autogluon(
            train_data=dataset,
            val_sparse_data=empty_val_sparse_data,
            val_data=dataset,
            test_sparse_data=dataset,
            test_data=dataset,
            results_dir=tmp_path,
            positive_class="target",
        )

    assert FakeTabularPredictor.fit_kwargs == []


def test_log_classification_evaluation_uses_positive_probability_column_for_pr_curve(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))
    dataset = pd.DataFrame(
        {
            "feature": [0, 1],
            "label": ["target", "background"],
        }
    )
    probability_scores: list[list[float]] = []

    def fake_precision_recall_curve(
        _y_true: pd.Series,
        y_score: pd.Series,
    ) -> tuple[list[float], list[float], list[float]]:
        probability_scores.append(y_score.tolist())
        return [1.0, 0.5], [0.0, 1.0], [0.5]

    monkeypatch.setattr(models, "precision_recall_curve", fake_precision_recall_curve)

    models.log_classification_evaluation(
        dataset["label"],
        pd.Series(["target", "background"], index=dataset.index),
        split_name="Test",
        predictor=FakeTabularPredictor(positive_class="target"),
        data=dataset,
        y_name="label",
        positive_class="target",
        pr_curve_figure_path=tmp_path / "test_pr_curve.jpg",
    )

    assert probability_scores == [[0.2, 0.8], [0.8, 0.2]]
