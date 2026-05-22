from __future__ import annotations

import importlib
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, cast

import pandas as pd
import pytest


class FakeTabularPredictor:
    init_kwargs: ClassVar[list[dict[str, object]]] = []
    last_instance: ClassVar[FakeTabularPredictor | None] = None

    def __init__(self, **kwargs: object) -> None:
        self.init_kwargs.append(kwargs)
        FakeTabularPredictor.last_instance = self
        self.class_labels = ["background", "target"]
        self.class_labels_internal_map = {"background": 0, "target": 1}
        self.positive_class = kwargs.get("positive_class")
        self.decision_threshold = 0.5
        self.calibrated_metric: object | None = None

    def fit(self, *_args: object, **_kwargs: object) -> FakeTabularPredictor:
        return self

    def calibrate_decision_threshold(self, *, metric: object) -> float:
        self.calibrated_metric = metric
        if isinstance(metric, FakeScorer):
            metric.score_func(
                pd.Series([0, 1]),
                pd.Series([0, 1]),
                **metric.kwargs,
            )
        return 0.42

    def set_decision_threshold(self, threshold: float) -> None:
        self.decision_threshold = threshold

    def predict(self, data: pd.DataFrame) -> pd.Series:
        return pd.Series(["target"] * len(data), index=data.index, name="label")

    def delete_models(self, *, models_to_keep: str, dry_run: bool) -> None:
        self.models_to_keep = models_to_keep
        self.dry_run = dry_run

    def save_space(self) -> None:
        self.space_saved = True


class FakeScorer:
    def __init__(
        self,
        *,
        name: str,
        score_func: Callable[..., object],
        optimum: float,
        greater_is_better: bool,
        needs_class: bool,
        **kwargs: object,
    ) -> None:
        self.name = name
        self.score_func = score_func
        self.optimum = optimum
        self.greater_is_better = greater_is_better
        self.needs_class = needs_class
        self.kwargs = kwargs


def fake_make_scorer(
    *,
    name: str,
    score_func: Callable[..., object],
    optimum: float,
    greater_is_better: bool,
    needs_class: bool,
    **kwargs: object,
) -> FakeScorer:
    return FakeScorer(
        name=name,
        score_func=score_func,
        optimum=optimum,
        greater_is_better=greater_is_better,
        needs_class=needs_class,
        **kwargs,
    )


def _load_models_module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    autogluon_module = types.ModuleType("autogluon")
    core_module = types.ModuleType("autogluon.core")
    metrics_module = types.ModuleType("autogluon.core.metrics")
    tabular_module = types.ModuleType("autogluon.tabular")
    setattr(metrics_module, "make_scorer", fake_make_scorer)
    setattr(tabular_module, "TabularPredictor", FakeTabularPredictor)
    monkeypatch.setitem(sys.modules, "autogluon", autogluon_module)
    monkeypatch.setitem(sys.modules, "autogluon.core", core_module)
    monkeypatch.setitem(sys.modules, "autogluon.core.metrics", metrics_module)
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
        val_data=dataset,
        test_data={},
        results_dir=tmp_path,
        positive_class="target",
    )

    assert FakeTabularPredictor.init_kwargs[-1]["positive_class"] == "target"


def test_run_autogluon_calibrates_decision_threshold_with_f2_scorer(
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
        val_data=dataset,
        test_data={},
        results_dir=tmp_path,
        positive_class="target",
    )

    assert FakeTabularPredictor.last_instance is not None
    calibrated_metric = FakeTabularPredictor.last_instance.calibrated_metric
    assert isinstance(calibrated_metric, FakeScorer)
    assert calibrated_metric.name == "f2"
    assert calibrated_metric.optimum == 1
    assert calibrated_metric.greater_is_better is True
    assert calibrated_metric.needs_class is True
    assert calibrated_metric.kwargs["beta"] == 2.0
    assert calibrated_metric.kwargs["pos_label"] == 1
    assert calibrated_metric.kwargs["zero_division"] == 0
