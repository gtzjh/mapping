from __future__ import annotations

import importlib
import logging
import sys
import types
from copy import deepcopy
from pathlib import Path
from typing import ClassVar

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PORTFOLIO_NAMES = (
    "noncommercial_2026_08_05",
    "zeroshot_2025_12_18_gpu",
    "zeroshot_2025_12_18_cpu",
)
EXPECTED_COUNTS = {
    "TABPFN-3": 1,
    "TABICL": 1,
    "TABDPT-TURBO": 1,
    "REALMLP": 2,
    "TABM": 6,
    "NN_TORCH": 11,
    "FASTAI": 10,
    "FT_TRANSFORMER": 1,
}
EXCLUDED_FAMILIES = (
    "CAT",
    "GBM",
    "GBM_PREP",
    "XGB",
    "MITRA",
    "NORI",
    "AG_AUTOMM",
    "TABPFN",
    "TABDPT",
)
EXPECTED_FIT_OPTIONS = {
    "presets": "noncommercial",
    "num_bag_sets": 1,
    "num_stack_levels": 0,
    "dynamic_stacking": False,
    "fit_weighted_ensemble": True,
    "hyperparameter_tune_kwargs": None,
    "fit_strategy": "sequential",
    "callbacks": [],
}


def _official_candidate(index=0, **parameters):
    return {
        "ag_args": {"name_suffix": f"_official{index}", "priority": 99},
        "ag_args_fit": {"max_memory_usage_ratio": 0.8, "num_gpus": 99},
        "ag_args_ensemble": {"max_sets": 1, "refit_folds": True},
        "ag.min_rows": 10_000,
        "ag.max_rows": 80_000,
        "ag.max_features": 2_000,
        "ag.max_classes": 100,
        "nested_settings": {"values": [index]},
        **parameters,
    }


def _official_portfolios():
    excluded = {name: [{"excluded_sentinel": name}] for name in EXCLUDED_FAMILIES}
    return {
        PORTFOLIO_NAMES[0]: {
            **deepcopy(excluded),
            "TABPFN-3": [_official_candidate(n_estimators=8)],
            "TABICL": [_official_candidate(n_estimators=8, norm_methods="none")],
            "TABDPT-TURBO": [_official_candidate(n_ensembles=8, clip_sigma=8)],
            "REALMLP": [_official_candidate(hidden_sizes="rectangular", lr=0.02)],
        },
        PORTFOLIO_NAMES[1]: {
            **deepcopy(excluded),
            "TABM": [_official_candidate(i, n_blocks=i + 2) for i in range(5)],
        },
        PORTFOLIO_NAMES[2]: {
            **deepcopy(excluded),
            "NN_TORCH": [
                _official_candidate(i, learning_rate=0.001 * (i + 1)) for i in range(11)
            ],
            "FASTAI": [_official_candidate(i, layers=[100 + i, 50]) for i in range(10)],
        },
    }


class FakeTabularPredictor:
    init_kwargs: ClassVar[list[dict[str, object]]] = []
    fit_kwargs: ClassVar[list[dict[str, object]]] = []
    events: ClassVar[list[str]] = []
    last_instance: ClassVar[FakeTabularPredictor | None] = None

    def __init__(self, **kwargs: object) -> None:
        self.init_kwargs.append(kwargs)
        FakeTabularPredictor.last_instance = self
        self.model_best = "BaseModel"

    def fit(self, **kwargs: object) -> FakeTabularPredictor:
        self.fit_kwargs.append(kwargs)
        self.events.append("fit")
        return self

    def fit_extra(self, **kwargs: object) -> None:
        pytest.fail("The fixed portfolio must use one fit call")

    def refit_full(self, **kwargs: object) -> None:
        pytest.fail("The selected fitted model must not be refitted")

    def model_failures(self) -> pd.DataFrame:
        return pd.DataFrame(
            {"model": ["SkippedCandidate"], "exc_type": ["RecordedError"]}
        )

    def leaderboard(self) -> pd.DataFrame:
        return pd.DataFrame({"model": ["BaseModel"], "score_val": [1.0]})


def _load_models_module(monkeypatch: pytest.MonkeyPatch):
    for calls in (
        FakeTabularPredictor.init_kwargs,
        FakeTabularPredictor.fit_kwargs,
        FakeTabularPredictor.events,
    ):
        calls.clear()
    FakeTabularPredictor.last_instance = None
    upstream = _official_portfolios()
    requested_configs = []

    def get_config(name):
        requested_configs.append(name)
        # Return shared objects to expose any mutation of official parameters.
        return upstream[name]

    modules = {
        name: types.ModuleType(name)
        for name in (
            "autogluon",
            "autogluon.tabular",
            "autogluon.tabular.configs",
            "autogluon.tabular.configs.hyperparameter_configs",
        )
    }
    modules["autogluon.tabular"].TabularPredictor = FakeTabularPredictor
    modules[
        "autogluon.tabular.configs.hyperparameter_configs"
    ].get_hyperparameter_config = get_config
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "model0.models", raising=False)
    return importlib.import_module("model0.models"), upstream, requested_configs


def _expected_candidates(upstream):
    foundation = upstream[PORTFOLIO_NAMES[0]]
    result = {}
    for family in ("TABPFN-3", "TABICL", "TABDPT-TURBO"):
        result[family] = deepcopy(foundation[family])
    result["REALMLP"] = [{}] + deepcopy(foundation["REALMLP"])
    result["TABM"] = [{}] + deepcopy(upstream[PORTFOLIO_NAMES[1]]["TABM"])
    for family in ("NN_TORCH", "FASTAI"):
        result[family] = deepcopy(upstream[PORTFOLIO_NAMES[2]][family])
    result["FT_TRANSFORMER"] = [{}]
    return result


@pytest.mark.parametrize("num_gpus", [0, 0.5, 1, 4])
def test_fixed_portfolio_preserves_official_parameters(monkeypatch, num_gpus):
    models, upstream, requested_configs = _load_models_module(monkeypatch)
    portfolio = models._build_hyperparameters(num_gpus)
    assert requested_configs == list(PORTFOLIO_NAMES)
    assert {
        family: len(candidates) for family, candidates in portfolio.items()
    } == EXPECTED_COUNTS
    assert sum(map(len, portfolio.values())) == 33
    assert set(portfolio).isdisjoint(EXCLUDED_FAMILIES)
    expected = _expected_candidates(upstream)
    priorities = []
    for family, candidates in portfolio.items():
        names = []
        for index, (candidate, baseline) in enumerate(
            zip(candidates, expected[family], strict=True), 1
        ):
            baseline.pop("ag.min_rows", None)
            if family == "TABICL":
                baseline["ag.max_rows"] = 500_000
            actual = deepcopy(candidate)
            ag_args = actual.pop("ag_args")
            original_args = baseline.pop("ag_args", {})
            suffix = ag_args.pop("name_suffix")
            names.append(suffix)
            assert suffix == f"{original_args.pop('name_suffix', '')}_c{index:02d}"
            priorities.append(ag_args.pop("priority"))
            original_args.pop("priority", None)
            assert ag_args == original_args
            baseline.setdefault("ag_args_fit", {})["num_gpus"] = min(
                num_gpus, models.MODEL_NUM_GPUS
            )
            assert actual == baseline
        assert len(set(names)) == len(names)
    assert len(set(priorities)) == 33
    assert priorities == sorted(priorities, reverse=True)
    assert upstream == _official_portfolios()


def test_portfolio_candidates_calls_and_constants_are_isolated(monkeypatch):
    models, upstream, requested_configs = _load_models_module(monkeypatch)
    constants = {
        name: deepcopy(getattr(models, name))
        for name in ("FOUNDATION_MODELS", "FIT_OPTIONS")
    }
    first = models._build_hyperparameters(1)
    second = models._build_hyperparameters(1)
    assert first == second
    first["TABPFN-3"][0]["nested_settings"]["values"].append("changed")
    first["TABPFN-3"][0]["ag_args_fit"]["max_memory_usage_ratio"] = -1
    first["REALMLP"][1]["nested_settings"]["values"].append("changed")
    first["REALMLP"][0]["ag_args_fit"]["num_gpus"] = -1
    first["FASTAI"][0]["layers"].append(-1)
    first["FT_TRANSFORMER"][0]["ag_args_fit"]["num_gpus"] = -1
    assert first["REALMLP"][1]["ag_args_fit"]["num_gpus"] == 1
    assert first["FASTAI"][1]["layers"] == [101, 50]
    assert second == models._build_hyperparameters(1)
    assert upstream == _official_portfolios()
    assert all(getattr(models, name) == value for name, value in constants.items())
    assert requested_configs == list(PORTFOLIO_NAMES) * 3


@pytest.mark.parametrize(
    "folds,time_limit,seed,memory_limit", [(8, None, 42, None), (3, 3600, 37, 64)]
)
def test_fixed_strategy_preserves_caller_inputs_and_selected_model(
    monkeypatch, folds, time_limit, seed, memory_limit
):
    models, _, _ = _load_models_module(monkeypatch)
    data = pd.DataFrame({"feature": [1, 2], "label": [0, 1], "spatial_group": [10, 20]})
    predictor_kwargs = {
        "label": "label",
        "groups": "spatial_group",
        "eval_metric": "f1_macro",
        "path": "mock_output",
    }
    fit_kwargs = {
        "num_bag_folds": folds,
        "time_limit": time_limit,
        "num_cpus": 12,
        "num_gpus": 4,
        "refit_full": True,
        "set_best_to_refit_full": True,
        "num_stack_levels": 3,
        "dynamic_stacking": True,
        "callbacks": ["caller_callback"],
    }
    if memory_limit is not None:
        fit_kwargs["memory_limit"] = memory_limit
    predictor = models.run_autogluon(
        data, predictor_kwargs, fit_kwargs, random_state=seed
    )
    assert FakeTabularPredictor.events == ["fit"]
    assert len(FakeTabularPredictor.fit_kwargs) == 1
    actual = FakeTabularPredictor.fit_kwargs[0]
    for key, value in EXPECTED_FIT_OPTIONS.items():
        assert actual[key] == value, key
    for key, value in {
        "num_bag_folds": folds,
        "time_limit": time_limit,
        "num_cpus": 12,
        "num_gpus": 4,
    }.items():
        assert actual[key] == value
    if memory_limit is not None:
        assert actual["memory_limit"] == memory_limit
    assert actual["refit_full"] is False
    assert actual["set_best_to_refit_full"] is False
    assert actual["ag_args_ensemble"] == {
        "fold_fitting_strategy": "sequential_local",
        "model_random_seed": seed,
        "vary_seed_across_folds": True,
    }
    assert FakeTabularPredictor.init_kwargs == [
        {
            "label": "label",
            "groups": "spatial_group",
            "eval_metric": "f1_macro",
            "path": "mock_output",
            "verbosity": 3,
            "learner_kwargs": {"random_state": seed},
        }
    ]
    assert {
        family: len(candidates)
        for family, candidates in actual["hyperparameters"].items()
    } == EXPECTED_COUNTS
    assert all(
        candidate["ag_args_fit"]["num_gpus"] == 1
        for candidates in actual["hyperparameters"].values()
        for candidate in candidates
    )
    assert predictor is FakeTabularPredictor.last_instance
    assert predictor.model_best == "BaseModel"
    assert actual["train_data"] is data
    assert "train_data" not in predictor_kwargs
    assert "train_data" not in fit_kwargs


def test_fit_defaults_and_mutable_options_are_isolated(monkeypatch):
    models, _, _ = _load_models_module(monkeypatch)
    models.run_autogluon(
        object(),
        {},
        {"num_bag_folds": 3, "num_cpus": 12, "num_gpus": 1},
        random_state=42,
    )
    first = FakeTabularPredictor.fit_kwargs[0]
    assert first["time_limit"] is None
    first["callbacks"].append("changed")
    assert models.FIT_OPTIONS == EXPECTED_FIT_OPTIONS
    models.run_autogluon(
        object(),
        {},
        {"num_bag_folds": 3, "num_cpus": 12, "num_gpus": 1},
        random_state=37,
    )
    assert FakeTabularPredictor.fit_kwargs[1]["callbacks"] == []


def test_logs_counts_configuration_and_outcomes_without_training_data(
    monkeypatch, caplog
):
    models, _, _ = _load_models_module(monkeypatch)
    data = pd.DataFrame({"private_feature_column": ["DATA_VALUE_NOT_FOR_LOG"]})
    times = iter((100.0, 101.234))
    monkeypatch.setattr(models, "perf_counter", lambda: next(times))
    with caplog.at_level(logging.INFO, logger="model0.models"):
        models.run_autogluon(
            data,
            {},
            {"num_bag_folds": 8, "time_limit": None, "num_cpus": 12, "num_gpus": 1},
            random_state=42,
        )
    assert "DATA_VALUE_NOT_FOR_LOG" not in caplog.text
    assert "private_feature_column" not in caplog.text
    for expected in (
        *EXPECTED_COUNTS,
        "33",
        "SkippedCandidate",
        "RecordedError",
        "BaseModel",
        "score_val",
        *EXPECTED_FIT_OPTIONS,
        "sequential_local",
        "model_random_seed",
        "vary_seed_across_folds",
        "num_bag_folds",
        "time_limit",
        "num_cpus",
        "num_gpus",
        "verbosity",
        "learner_kwargs",
    ):
        assert expected in caplog.text
    records = [record for record in caplog.records if record.name == "model0.models"]
    assert records
    assert all(isinstance(record.msg, str) and record.args for record in records)
    messages = [line for record in records for line in record.getMessage().splitlines()]
    assert "Fit time: 1.23 seconds" in messages
    assert "Refit time:" not in caplog.text
    assert "BaseModel_FULL" not in caplog.text
