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

    def leaderboard(self) -> pd.DataFrame:
        return pd.DataFrame({"model": ["fake"], "score_val": [1.0]})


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

    predictor = models.run_autogluon(
        train_data=dataset,
        val_data=dataset,
        results_dir=tmp_path,
        positive_class="target",
    )

    assert predictor is FakeTabularPredictor.last_instance
    assert FakeTabularPredictor.init_kwargs[-1]["positive_class"] == "target"


def test_run_autogluon_trains_only_and_keeps_validation_as_tuning_data(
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
    val_data = pd.DataFrame(
        {
            "feature": [91, 92],
            "label": ["background", "target"],
        }
    )

    predictor = models.run_autogluon(
        train_data=dataset,
        val_data=val_data,
        results_dir=tmp_path,
        positive_class="target",
    )

    assert predictor is not None
    assert predictor.calibrate_decision_threshold_calls == 0
    assert predictor.set_decision_threshold_calls == 0
    assert predictor.decision_threshold == 0.5
    assert predictor.predict_call_count == 0
    assert predictor.predict_proba_call_count == 0
    tuning_data = FakeTabularPredictor.fit_kwargs[-1]["tuning_data"]
    assert isinstance(tuning_data, pd.DataFrame)
    assert tuning_data["feature"].tolist() == [91, 92]
    assert "learner_kwargs" not in FakeTabularPredictor.init_kwargs[-1]
    assert FakeTabularPredictor.fit_kwargs[-1]["ag_args_ensemble"] == {
        "fold_fitting_strategy": "sequential_local",
        "vary_seed_across_folds": True,
    }
    assert FakeTabularPredictor.init_kwargs[-1]["path"] == tmp_path / "autogluon"


def test_run_autogluon_rejects_random_state_argument(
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

    with pytest.raises(TypeError):
        models.run_autogluon(
            train_data=dataset,
            val_data=dataset,
            results_dir=tmp_path,
            random_state=123,
        )


def test_run_autogluon_is_keyword_only(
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

    with pytest.raises(TypeError):
        models.run_autogluon(dataset, dataset, tmp_path)


def test_run_autogluon_rejects_removed_evaluation_arguments(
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

    with pytest.raises(TypeError):
        models.run_autogluon(
            train_data=dataset,
            val_data=dataset,
            test_data=dataset,
            results_dir=tmp_path,
        )


def test_run_autogluon_rejects_empty_validation_before_fit(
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
    empty_val_data = pd.DataFrame({"feature": [], "label": []})

    with pytest.raises(
        ValueError,
        match="Validation .* is empty and cannot be used as tuning data.",
    ):
        models.run_autogluon(
            train_data=dataset,
            val_data=empty_val_data,
            results_dir=tmp_path,
            positive_class="target",
        )

    assert FakeTabularPredictor.fit_kwargs == []
