"""Check the four-family, nine-candidate teacher strategy."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
import logging
from pathlib import Path
import sys
import types
from unittest.mock import Mock

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PORTFOLIO_NAMES = (
    "noncommercial_2026_08_05",
    "zeroshot_2025_12_18_gpu",
)
EXPECTED_COUNTS = {
    "TABPFN-3": 1,
    "TABICL": 1,
    "TABDPT-TURBO": 1,
    "TABM": 6,
}
EXPECTED_TOTAL_CANDIDATES = 9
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
    "REALMLP",
    "NN_TORCH",
    "FASTAI",
    "FT_TRANSFORMER",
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
    """Provide source portfolios and excluded-family sentinels."""
    excluded = {
        name: [{"excluded_sentinel": name}] for name in EXCLUDED_FAMILIES
    }
    return {
        PORTFOLIO_NAMES[0]: {
            **deepcopy(excluded),
            "TABPFN-3": [_official_candidate(n_estimators=8)],
            "TABICL": [
                _official_candidate(n_estimators=8, norm_methods="none")
            ],
            "TABDPT-TURBO": [_official_candidate(n_ensembles=8, clip_sigma=8)],
        },
        PORTFOLIO_NAMES[1]: {
            **deepcopy(excluded),
            "TABM": [_official_candidate(i, n_blocks=i + 2) for i in range(5)],
        },
    }


PREDICTOR_STATE = types.SimpleNamespace(
    init_kwargs=[], fit_kwargs=[], events=[], last_instance=None
)


def fake_predictor(**kwargs):
    PREDICTOR_STATE.init_kwargs.append(kwargs)
    instance = types.SimpleNamespace(
        model_best="BaseModel",
        leaderboard=Mock(
            return_value=pd.DataFrame(
                {"model": ["BaseModel"], "score_val": [1.0]}
            )
        ),
        model_failures=Mock(
            return_value=pd.DataFrame(
                {"model": ["SkippedCandidate"], "exc_type": ["RecordedError"]}
            )
        ),
    )

    def fit(**options):
        PREDICTOR_STATE.fit_kwargs.append(options)
        PREDICTOR_STATE.events.append("fit")
        return instance

    instance.fit = fit
    PREDICTOR_STATE.last_instance = instance
    return instance


def _load_models_module(monkeypatch: pytest.MonkeyPatch):
    for calls in (
        PREDICTOR_STATE.init_kwargs,
        PREDICTOR_STATE.fit_kwargs,
        PREDICTOR_STATE.events,
    ):
        calls.clear()
    PREDICTOR_STATE.last_instance = None
    upstream = _official_portfolios()
    requested_configs = []

    def get_config(name):
        requested_configs.append(name)
        # Expose accidental mutations of shared official parameters.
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
    modules["autogluon.tabular"].TabularPredictor = fake_predictor
    modules[
        "autogluon.tabular.configs.hyperparameter_configs"
    ].get_hyperparameter_config = get_config
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location(
        "model0.models", PROJECT_ROOT / "model0" / "models.py"
    )
    models_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(models_module)
    return models_module, upstream, requested_configs


def _expected_candidates(upstream):
    """Expect the foundation families and six TabM candidates."""
    foundation = upstream[PORTFOLIO_NAMES[0]]
    result = {}
    for family in ("TABPFN-3", "TABICL", "TABDPT-TURBO"):
        result[family] = deepcopy(foundation[family])
    result["TABM"] = [{}] + deepcopy(upstream[PORTFOLIO_NAMES[1]]["TABM"])
    return result


@pytest.mark.parametrize("num_gpus", [0, 0.5, 1, 4])
def test_fixed_portfolio_preserves_official_parameters(monkeypatch, num_gpus):
    models, upstream, requested_configs = _load_models_module(monkeypatch)
    portfolio = models.build_hyperparameters(num_gpus)
    assert requested_configs == list(PORTFOLIO_NAMES)
    assert {
        family: len(candidates) for family, candidates in portfolio.items()
    } == EXPECTED_COUNTS
    assert sum(map(len, portfolio.values())) == EXPECTED_TOTAL_CANDIDATES
    assert set(portfolio).isdisjoint(EXCLUDED_FAMILIES)
    expected = _expected_candidates(upstream)
    priorities = []
    for family, candidates in portfolio.items():
        names = []
        for index, (candidate, baseline) in enumerate(
            zip(candidates, expected[family], strict=True), 1
        ):
            identity = assert_candidate(
                candidate,
                baseline,
                {"family": family, "index": index, "num_gpus": num_gpus},
            )
            priorities.append(identity[0])
            names.append(identity[1])
        assert len(set(names)) == len(names)
    assert len(set(priorities)) == EXPECTED_TOTAL_CANDIDATES
    assert priorities == sorted(priorities, reverse=True)
    assert upstream == _official_portfolios()


def assert_candidate(candidate, baseline, settings):
    baseline.pop("ag.min_rows", None)
    if settings["family"] == "TABICL":
        baseline["ag.max_rows"] = 500_000
    elif settings["family"] == "TABPFN-3":
        baseline["inference_config/ENABLE_GPU_PREPROCESSING"] = False
    actual = deepcopy(candidate)
    ag_args = actual.pop("ag_args")
    original_args = baseline.pop("ag_args", {})
    suffix = ag_args.pop("name_suffix")
    assert suffix == (
        f"{original_args.pop('name_suffix', '')}_c{settings['index']:02d}"
    )
    priority = ag_args.pop("priority")
    original_args.pop("priority", None)
    assert ag_args == original_args
    baseline.setdefault("ag_args_fit", {})["num_gpus"] = min(
        settings["num_gpus"], 1
    )
    assert actual == baseline
    return priority, suffix


def test_portfolio_candidates_calls_and_constants_are_isolated(monkeypatch):
    """Check separate calls and candidates do not share state."""
    models, upstream, requested_configs = _load_models_module(monkeypatch)
    constants = {
        name: deepcopy(getattr(models, name))
        for name in ("FOUNDATION_MODELS", "FIT_OPTIONS")
    }
    first = models.build_hyperparameters(1)
    second = models.build_hyperparameters(1)
    assert first == second
    first["TABPFN-3"][0]["nested_settings"]["values"].append("changed")
    first["TABPFN-3"][0]["ag_args_fit"]["max_memory_usage_ratio"] = -1
    first["TABM"][1]["nested_settings"]["values"].append("changed")
    first["TABM"][0]["ag_args_fit"]["num_gpus"] = -1
    assert first["TABM"][1]["ag_args_fit"]["num_gpus"] == 1
    assert first["TABM"][2]["nested_settings"]["values"] == [1]
    assert second == models.build_hyperparameters(1)
    assert upstream == _official_portfolios()
    assert all(
        getattr(models, name) == value for name, value in constants.items()
    )
    assert requested_configs == list(PORTFOLIO_NAMES) * 3


@pytest.mark.parametrize(
    "settings",
    [(8, None, 42, None), (3, 3600, 37, 64)],
)
def test_fixed_strategy_preserves_caller_inputs_and_selected_model(
    monkeypatch, settings
):
    folds, time_limit, seed, memory_limit = settings
    models, _, _ = _load_models_module(monkeypatch)
    data = pd.DataFrame(
        {"feature": [1, 2], "label": [0, 1], "spatial_group": [10, 20]}
    )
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
    assert PREDICTOR_STATE.events == ["fit"]
    assert len(PREDICTOR_STATE.fit_kwargs) == 1
    actual = PREDICTOR_STATE.fit_kwargs[0]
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
    assert PREDICTOR_STATE.init_kwargs == [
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
    assert predictor is PREDICTOR_STATE.last_instance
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
    first = PREDICTOR_STATE.fit_kwargs[0]
    assert first["time_limit"] is None
    first["callbacks"].append("changed")
    assert models.FIT_OPTIONS == EXPECTED_FIT_OPTIONS
    models.run_autogluon(
        object(),
        {},
        {"num_bag_folds": 3, "num_cpus": 12, "num_gpus": 1},
        random_state=37,
    )
    assert PREDICTOR_STATE.fit_kwargs[1]["callbacks"] == []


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
            {
                "num_bag_folds": 8,
                "time_limit": None,
                "num_cpus": 12,
                "num_gpus": 1,
            },
            random_state=42,
        )
    assert "DATA_VALUE_NOT_FOR_LOG" not in caplog.text
    assert "private_feature_column" not in caplog.text
    for expected in (
        *EXPECTED_COUNTS,
        "Model families: 4;",
        "total candidates: 9",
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
    records = [
        record for record in caplog.records if record.name == "model0.models"
    ]
    assert records
    assert all(
        isinstance(record.msg, str) and record.args for record in records
    )
    messages = [
        line for record in records for line in record.getMessage().splitlines()
    ]
    assert "Fit time: 1.23 seconds" in messages
    assert "Refit time:" not in caplog.text
    assert "BaseModel_FULL" not in caplog.text
