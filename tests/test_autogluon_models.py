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
    fit_extra_kwargs: ClassVar[list[dict[str, object]]] = []
    refit_full_kwargs: ClassVar[list[dict[str, object]]] = []
    last_instance: ClassVar[FakeTabularPredictor | None] = None

    def __init__(self, **kwargs: object) -> None:
        self.init_kwargs.append(kwargs)
        FakeTabularPredictor.last_instance = self
        self.problem_type = "binary"
        self.class_labels = ["target", "background"]
        self.positive_class = kwargs.get("positive_class")
        self.model_names_to_return = ["BaseModel"]
        self.fit_extra_raises = False

    def fit(self, **kwargs: object) -> FakeTabularPredictor:
        self.fit_kwargs.append(kwargs)
        return self

    def fit_extra(self, **kwargs: object) -> FakeTabularPredictor:
        self.fit_extra_kwargs.append(kwargs)
        if self.fit_extra_raises:
            raise RuntimeError("planned fit_extra failure")
        self.model_names_to_return.append("RealTabPFN-v2.5")
        return self

    def refit_full(self, **kwargs: object) -> dict[str, str]:
        self.refit_full_kwargs.append(kwargs)
        return {"BaseModel": "BaseModel_FULL"}

    def model_names(self) -> list[str]:
        return self.model_names_to_return

    def leaderboard(self) -> pd.DataFrame:
        return pd.DataFrame({"model": ["fake"], "score_val": [1.0]})


class FakeCatBoostModel:
    pass


def _load_models_module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    FakeTabularPredictor.init_kwargs.clear()
    FakeTabularPredictor.fit_kwargs.clear()
    FakeTabularPredictor.fit_extra_kwargs.clear()
    FakeTabularPredictor.refit_full_kwargs.clear()
    FakeTabularPredictor.last_instance = None
    autogluon_module = types.ModuleType("autogluon")
    tabular_module = types.ModuleType("autogluon.tabular")
    models_module = types.ModuleType("autogluon.tabular.models")
    catboost_module = types.ModuleType("autogluon.tabular.models.catboost")
    catboost_model_module = types.ModuleType(
        "autogluon.tabular.models.catboost.catboost_model"
    )
    setattr(tabular_module, "TabularPredictor", FakeTabularPredictor)
    setattr(catboost_model_module, "CatBoostModel", FakeCatBoostModel)
    monkeypatch.setitem(sys.modules, "autogluon", autogluon_module)
    monkeypatch.setitem(sys.modules, "autogluon.tabular", tabular_module)
    monkeypatch.setitem(sys.modules, "autogluon.tabular.models", models_module)
    monkeypatch.setitem(
        sys.modules, "autogluon.tabular.models.catboost", catboost_module
    )
    monkeypatch.setitem(
        sys.modules,
        "autogluon.tabular.models.catboost.catboost_model",
        catboost_model_module,
    )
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

    predictor = models.run_autogluon(
        predictor_kwargs, fit_kwargs, mode="cpu", random_state=42
    )

    assert predictor is FakeTabularPredictor.last_instance
    assert FakeTabularPredictor.init_kwargs == [
        {
            **models.DEFAULT_PREDICTOR_KWARGS,
            **predictor_kwargs,
            "learner_kwargs": {"random_state": 42},
        }
    ]
    assert FakeTabularPredictor.fit_kwargs == [
        {
            **{
                **models.DEFAULT_FIT_KWARGS,
                "num_gpus": 0,
                "feature_prune_kwargs": None,
                "ag_args_ensemble": {
                    "fold_fitting_strategy": "sequential_local",
                    "model_random_seed": 42,
                    "vary_seed_across_folds": True,
                },
            },
            **fit_kwargs,
        }
    ]


def test_run_autogluon_disables_feature_pruning_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))

    models.run_autogluon({}, {"feature_prune_kwargs": {}}, mode="cpu", random_state=42)

    assert FakeTabularPredictor.fit_kwargs[0]["feature_prune_kwargs"] is None


def test_run_autogluon_enables_catboost_feature_pruning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))

    models.run_autogluon(
        {},
        {"time_limit": 3_600, "feature_prune_kwargs": {}},
        mode="cpu",
        random_state=42,
        prue=True,
    )

    assert FakeTabularPredictor.fit_kwargs[0]["feature_prune_kwargs"] == {
        "proxy_model_class": FakeCatBoostModel,
        "feature_prune_time_limit": 7_200,
        "n_fi_subsample": 10_000,
        "prune_ratio": 0.05,
        "stopping_round": 5,
        "max_fits": 8,
        "force_prune": False,
        "raise_exception": True,
    }


def test_run_autogluon_omits_prune_time_limit_without_total_time_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))

    models.run_autogluon(
        {}, {"time_limit": None}, mode="cpu", random_state=42, prue=True
    )

    assert (
        "feature_prune_time_limit"
        not in FakeTabularPredictor.fit_kwargs[0]["feature_prune_kwargs"]
    )


@pytest.mark.parametrize("prue", [None, 0, 1, "true"])
def test_run_autogluon_requires_bool_prue(
    prue: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))

    with pytest.raises(TypeError, match="prue must be a bool"):
        models.run_autogluon({}, {}, mode="cpu", random_state=42, prue=prue)


@pytest.mark.parametrize("bad_predictor_kwargs", [None, [], "kwargs"])
def test_run_autogluon_requires_predictor_dict(
    bad_predictor_kwargs: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))

    with pytest.raises(TypeError, match="predictor_kwargs must be a dict"):
        models.run_autogluon(bad_predictor_kwargs, {}, mode="cpu", random_state=42)


@pytest.mark.parametrize("bad_fit_kwargs", [None, [], "kwargs"])
def test_run_autogluon_requires_fit_dict(
    bad_fit_kwargs: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))

    with pytest.raises(TypeError, match="fit_kwargs must be a dict"):
        models.run_autogluon({}, bad_fit_kwargs, mode="cpu", random_state=42)


@pytest.mark.parametrize("mode", ["CPU", "cuda", ""])
def test_run_autogluon_rejects_invalid_mode(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))

    with pytest.raises(ValueError, match="mode must be either"):
        models.run_autogluon({}, {}, mode=mode, random_state=42)


def test_gpu_mode_requires_positive_gpu_count(monkeypatch: pytest.MonkeyPatch) -> None:
    models = cast(Any, _load_models_module(monkeypatch))

    with pytest.raises(ValueError, match="requires num_gpus"):
        models.run_autogluon({}, {"num_gpus": 0}, mode="gpu", random_state=42)


def test_gpu_mode_fits_realtabpfn_then_refits_best(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))
    train_data = pd.DataFrame(
        {"feature": [1, 2, 3], "_spatial_fold": [0, 1, 0], "label": [0, 1, 0]}
    )
    fit_kwargs = {
        "train_data": train_data,
        "num_cpus": 4,
        "num_gpus": 1,
        "memory_limit": 8,
        "time_limit": 60,
    }

    models.run_autogluon(
        {"label": "label", "groups": "_spatial_fold"},
        fit_kwargs,
        mode="gpu",
        random_state=42,
    )

    assert FakeTabularPredictor.fit_kwargs[0]["refit_full"] is False
    assert FakeTabularPredictor.fit_kwargs[0]["set_best_to_refit_full"] is False
    assert FakeTabularPredictor.fit_kwargs[0]["excluded_model_types"] == [
        "AG_AUTOMM",
        "GBM",
        "GBM_PREP",
    ]
    assert FakeTabularPredictor.fit_extra_kwargs == [
        {
            "hyperparameters": {"REALTABPFN-V2.5": [{}]},
            "time_limit": 60,
            "num_cpus": 4,
            "num_gpus": 1,
            "memory_limit": 8,
            "fit_strategy": "sequential",
            "fit_weighted_ensemble": True,
            "fit_full_last_level_weighted_ensemble": True,
            "ag_args_ensemble": {
                "fold_fitting_strategy": "sequential_local",
                "model_random_seed": 42,
                "vary_seed_across_folds": True,
            },
        }
    ]
    assert FakeTabularPredictor.refit_full_kwargs == [
        {
            "model": "best",
            "set_best_to_refit_full": True,
            "num_cpus": 4,
            "num_gpus": 1,
            "fit_strategy": "sequential",
        }
    ]


@pytest.mark.parametrize(
    ("train_data", "problem_type"),
    [
        (pd.DataFrame({"feature": [1] * 100_001, "label": [0] * 100_001}), "binary"),
        (pd.DataFrame({"feature": [1] * 11, "label": list(range(11))}), "multiclass"),
        (
            pd.DataFrame(
                {
                    **{f"feature_{index}": [index] for index in range(2_001)},
                    "label": [0],
                }
            ),
            "binary",
        ),
        (pd.DataFrame({"feature": [1], "label": [1]}), "regression"),
    ],
)
def test_gpu_mode_skips_ineligible_realtabpfn_and_still_refits(
    train_data: pd.DataFrame,
    problem_type: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))
    original_fit = FakeTabularPredictor.fit

    def fit_with_problem_type(
        self: FakeTabularPredictor, **kwargs: object
    ) -> FakeTabularPredictor:
        self.problem_type = problem_type
        return original_fit(self, **kwargs)

    monkeypatch.setattr(FakeTabularPredictor, "fit", fit_with_problem_type)

    models.run_autogluon(
        {"label": "label"},
        {"train_data": train_data, "num_gpus": 1},
        mode="gpu",
        random_state=42,
    )

    assert FakeTabularPredictor.fit_extra_kwargs == []
    assert len(FakeTabularPredictor.refit_full_kwargs) == 1


def test_gpu_mode_refits_when_realtabpfn_extra_fit_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))
    original_init = FakeTabularPredictor.__init__

    def init_with_extra_failure(self: FakeTabularPredictor, **kwargs: object) -> None:
        original_init(self, **kwargs)
        self.fit_extra_raises = True

    monkeypatch.setattr(FakeTabularPredictor, "__init__", init_with_extra_failure)
    models.run_autogluon(
        {"label": "label"},
        {
            "train_data": pd.DataFrame({"feature": [1, 2], "label": [0, 1]}),
            "num_gpus": 1,
        },
        mode="gpu",
        random_state=42,
    )

    assert len(FakeTabularPredictor.fit_extra_kwargs) == 1
    assert len(FakeTabularPredictor.refit_full_kwargs) == 1
