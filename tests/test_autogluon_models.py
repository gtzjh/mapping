from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from typing import Any, ClassVar, cast

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class FakeTabularPredictor:
    init_kwargs: ClassVar[list[dict[str, object]]] = []
    fit_kwargs: ClassVar[list[dict[str, object]]] = []
    last_instance: ClassVar[FakeTabularPredictor | None] = None

    def __init__(self, **kwargs: object) -> None:
        self.init_kwargs.append(kwargs)
        FakeTabularPredictor.last_instance = self
        self.problem_type = "binary"
        self.class_labels = ["target", "background"]
        self.positive_class = kwargs.get("positive_class")

    def fit(self, **kwargs: object) -> FakeTabularPredictor:
        self.fit_kwargs.append(kwargs)
        return self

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


def test_run_autogluon_applies_default_fit_kwargs_and_allows_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))
    train_data = pd.DataFrame({"feature": [1], "label": ["target"]})
    predictor_kwargs = {
        "label": "label",
        "path": "results/autogluon",
        "positive_class": "target",
    }
    fit_kwargs = {
        "train_data": train_data,
        "presets": "best_quality",
        "keep_only_best": True,
    }

    predictor = models.run_autogluon(predictor_kwargs, fit_kwargs)

    assert predictor is FakeTabularPredictor.last_instance
    assert FakeTabularPredictor.init_kwargs == [predictor_kwargs]
    assert FakeTabularPredictor.fit_kwargs == [
        {
            **models.DEFAULT_FIT_KWARGS,
            **fit_kwargs,
        }
    ]


@pytest.mark.parametrize("bad_predictor_kwargs", [None, [], "kwargs"])
def test_run_autogluon_requires_predictor_dict(
    bad_predictor_kwargs: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))

    with pytest.raises(TypeError, match="predictor_kwargs must be a dict"):
        models.run_autogluon(bad_predictor_kwargs, {})


@pytest.mark.parametrize("bad_fit_kwargs", [None, [], "kwargs"])
def test_run_autogluon_requires_fit_dict(
    bad_fit_kwargs: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))

    with pytest.raises(TypeError, match="fit_kwargs must be a dict"):
        models.run_autogluon({}, bad_fit_kwargs)
