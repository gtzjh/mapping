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

    def __init__(self, **kwargs: object) -> None:
        self.init_kwargs.append(kwargs)
        self.class_labels = ["background", "target"]
        self.positive_class = kwargs.get("positive_class")
        self.decision_threshold = 0.5

    def fit(self, *_args: object, **_kwargs: object) -> FakeTabularPredictor:
        return self

    def calibrate_decision_threshold(self, *, metric: str) -> float:
        self.calibrated_metric = metric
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


def _load_models_module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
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
        val_data=dataset,
        test_data={},
        results_dir=tmp_path,
        positive_class="target",
    )

    assert FakeTabularPredictor.init_kwargs[-1]["positive_class"] == "target"
