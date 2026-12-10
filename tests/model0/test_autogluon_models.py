"""Check the four-family, nine-candidate teacher strategy."""

# Semgrep requires assertions that also run under Python -O.
# ruff: file-ignore[pytest-unittest-assertion]

from __future__ import annotations

from copy import deepcopy
import importlib.util
import logging
from pathlib import Path
import sys
import types
from typing import Any
from unittest import TestCase
from unittest.mock import Mock

import pandas as pd
import pytest

CHECK = TestCase()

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
EXPECTED_FIT_OPTIONS = dict(  # ruff: ignore[unnecessary-collection-call]
    presets="noncommercial",
    num_bag_sets=1,
    num_stack_levels=0,
    dynamic_stacking=False,
    fit_weighted_ensemble=True,
    hyperparameter_tune_kwargs=None,
    fit_strategy="sequential",
    callbacks=[],
)


def _official_candidate(
    index: int = 0, *, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Build a source candidate with model-specific settings."""
    return {
        "ag_args": {"name_suffix": f"_official{index}", "priority": 99},
        "ag_args_fit": {"max_memory_usage_ratio": 0.8, "num_gpus": 99},
        "ag_args_ensemble": {"max_sets": 1, "refit_folds": True},
        "ag.min_rows": 10_000,
        "ag.max_rows": 80_000,
        "ag.max_features": 2_000,
        "ag.max_classes": 100,
        "nested_settings": {"values": [index]},
        **(extra or {}),
    }


def _official_portfolios() -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Provide source portfolios and excluded-family sentinels."""
    excluded = {
        name: [{"excluded_sentinel": name}] for name in EXCLUDED_FAMILIES
    }
    return {
        PORTFOLIO_NAMES[0]: {
            **deepcopy(excluded),
            "TABPFN-3": [_official_candidate(extra={"n_estimators": 8})],
            "TABICL": [
                _official_candidate(
                    extra={"n_estimators": 8, "norm_methods": "none"}
                )
            ],
            "TABDPT-TURBO": [
                _official_candidate(extra={"n_ensembles": 8, "clip_sigma": 8})
            ],
        },
        PORTFOLIO_NAMES[1]: {
            **deepcopy(excluded),
            "TABM": [
                _official_candidate(i, extra={"n_blocks": i + 2})
                for i in range(5)
            ],
        },
    }


def _fake_predictor() -> types.SimpleNamespace:
    """Provide a predictor that records calls without training."""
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

    instance.fit = Mock(return_value=instance)
    return instance


def _load_models_module(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[
    types.ModuleType, dict[str, dict[str, list[dict[str, Any]]]], list[str]
]:
    upstream = _official_portfolios()
    requested_configs: list[str] = []

    def get_config(name: str) -> dict[str, list[dict[str, Any]]]:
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
    modules["autogluon.tabular"].__dict__["TabularPredictor"] = Mock(
        return_value=_fake_predictor()
    )
    modules["autogluon.tabular.configs.hyperparameter_configs"].__dict__[
        "get_hyperparameter_config"
    ] = get_config
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location(
        "model0.models", PROJECT_ROOT / "model0" / "models.py"
    )
    if spec is None or spec.loader is None:
        pytest.fail("Unable to load model0/models.py")
    models_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(models_module)
    return models_module, upstream, requested_configs


def _expected_candidates(
    upstream: dict[str, dict[str, list[dict[str, Any]]]],
) -> dict[str, list[dict[str, Any]]]:
    """Expect the foundation families and six TabM candidates."""
    foundation = upstream[PORTFOLIO_NAMES[0]]
    result = {}
    for family in ("TABPFN-3", "TABICL", "TABDPT-TURBO"):
        result[family] = deepcopy(foundation[family])
    result["TABM"] = [{}, *deepcopy(upstream[PORTFOLIO_NAMES[1]]["TABM"])]
    return result


@pytest.mark.parametrize("num_gpus", [0, 0.5, 1, 4])
def test_fixed_portfolio_preserves_official_parameters(
    monkeypatch: pytest.MonkeyPatch, num_gpus: float
) -> None:
    """Check official settings, candidate names and priorities."""
    models, upstream, requested_configs = _load_models_module(monkeypatch)
    portfolio = models.build_hyperparameters(num_gpus)
    CHECK.assertEqual(requested_configs, list(PORTFOLIO_NAMES))
    CHECK.assertEqual(
        {family: len(candidates) for family, candidates in portfolio.items()},
        EXPECTED_COUNTS,
    )
    CHECK.assertEqual(
        sum(map(len, portfolio.values())), EXPECTED_TOTAL_CANDIDATES
    )
    CHECK.assertTrue(set(portfolio).isdisjoint(EXCLUDED_FAMILIES))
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
        CHECK.assertEqual(len(set(names)), len(names))
    CHECK.assertEqual(len(set(priorities)), EXPECTED_TOTAL_CANDIDATES)
    CHECK.assertEqual(priorities, sorted(priorities, reverse=True))
    CHECK.assertEqual(upstream, _official_portfolios())


def assert_candidate(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    settings: dict[str, Any],
) -> tuple[int, str]:
    """Check official settings and return the candidate's identity."""
    baseline.pop("ag.min_rows", None)
    if settings["family"] == "TABICL":
        baseline["ag.max_rows"] = 500_000
    elif settings["family"] == "TABPFN-3":
        baseline["inference_config/ENABLE_GPU_PREPROCESSING"] = False
    actual = deepcopy(candidate)
    ag_args = actual.pop("ag_args")
    original_args = baseline.pop("ag_args", {})
    suffix = ag_args.pop("name_suffix")
    CHECK.assertEqual(
        suffix,
        f"{original_args.pop('name_suffix', '')}_c{settings['index']:02d}",
    )
    priority = ag_args.pop("priority")
    original_args.pop("priority", None)
    CHECK.assertEqual(ag_args, original_args)
    baseline.setdefault("ag_args_fit", {})["num_gpus"] = min(
        settings["num_gpus"], 1
    )
    CHECK.assertEqual(actual, baseline)
    return priority, suffix


def test_portfolio_candidates_calls_and_constants_are_isolated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check separate calls and candidates do not share state."""
    models, upstream, requested_configs = _load_models_module(monkeypatch)
    constants = {
        name: deepcopy(getattr(models, name))
        for name in ("FOUNDATION_MODELS", "FIT_OPTIONS")
    }
    first = models.build_hyperparameters(1)
    second = models.build_hyperparameters(1)
    CHECK.assertEqual(first, second)
    first["TABPFN-3"][0]["nested_settings"]["values"].append("changed")
    first["TABPFN-3"][0]["ag_args_fit"]["max_memory_usage_ratio"] = -1
    first["TABM"][1]["nested_settings"]["values"].append("changed")
    first["TABM"][0]["ag_args_fit"]["num_gpus"] = -1
    CHECK.assertEqual(first["TABM"][1]["ag_args_fit"]["num_gpus"], 1)
    CHECK.assertEqual(first["TABM"][2]["nested_settings"]["values"], [1])
    CHECK.assertEqual(second, models.build_hyperparameters(1))
    CHECK.assertEqual(upstream, _official_portfolios())
    CHECK.assertTrue(
        all(
            getattr(models, name) == value for name, value in constants.items()
        )
    )
    CHECK.assertEqual(requested_configs, list(PORTFOLIO_NAMES) * 3)


@pytest.mark.parametrize(
    "settings",
    [(8, None, 42, None), (3, 3600, 37, 64)],
)
def test_parallel_strategy_preserves_caller_inputs_and_selected_model(
    monkeypatch: pytest.MonkeyPatch,
    settings: tuple[int, int | None, int, int | None],
) -> None:
    """Check parallel fit options and the selected predictor."""
    folds, time_limit, seed, memory_limit = settings
    models, _, _ = _load_models_module(monkeypatch)
    monkeypatch.setitem(sys.modules, "ray", None)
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
    predictor.fit.assert_called_once()
    actual = predictor.fit.call_args.kwargs
    for key, value in EXPECTED_FIT_OPTIONS.items():
        CHECK.assertEqual(actual[key], value, key)
    for key, value in {
        "num_bag_folds": folds,
        "time_limit": time_limit,
        "num_cpus": 12,
        "num_gpus": 4,
    }.items():
        CHECK.assertEqual(actual[key], value)
    if memory_limit is not None:
        CHECK.assertEqual(actual["memory_limit"], memory_limit)
    CHECK.assertIs(actual["refit_full"], False)
    CHECK.assertIs(actual["set_best_to_refit_full"], False)
    CHECK.assertEqual(
        actual["ag_args_ensemble"],
        {
            "fold_fitting_strategy": "parallel_local",
            "model_random_seed": seed,
            "vary_seed_across_folds": True,
        },
    )
    models.TabularPredictor.assert_called_once_with(
        label="label",
        groups="spatial_group",
        eval_metric="f1_macro",
        path="mock_output",
        verbosity=3,
        learner_kwargs={"random_state": seed},
    )
    CHECK.assertEqual(
        {
            family: len(candidates)
            for family, candidates in actual["hyperparameters"].items()
        },
        EXPECTED_COUNTS,
    )
    parallel_resources: dict[str, int | float] = {
        "num_gpus": 1,
        "num_cpus": 12 // min(folds, 4),
    }
    for family, candidates in actual["hyperparameters"].items():
        for index, candidate in enumerate(candidates):
            _assert_parallel_resources(
                candidate["ag_args_fit"],
                parallel_resources,
                is_default_tabm=(family, index) == ("TABM", 0),
            )
    CHECK.assertIs(predictor, models.TabularPredictor.return_value)
    CHECK.assertEqual(predictor.model_best, "BaseModel")
    CHECK.assertIs(actual["train_data"], data)
    CHECK.assertNotIn("train_data", predictor_kwargs)
    CHECK.assertNotIn("train_data", fit_kwargs)


def _assert_parallel_resources(
    actual: dict[str, Any],
    resources: dict[str, int | float],
    *,
    is_default_tabm: bool,
) -> None:
    """Check parallel budgets and the candidate memory setting."""
    expected = resources.copy()
    if not is_default_tabm:
        expected["max_memory_usage_ratio"] = 0.8
    CHECK.assertEqual(actual, expected)


@pytest.mark.parametrize(
    ("gpus", "folds", "strategy", "per_fold_cpus"),
    [
        (0, 10, "sequential_local", None),
        (1, 10, "sequential_local", None),
        (1.5, 10, "sequential_local", None),
        (4, 1, "sequential_local", None),
        (4, 10, "parallel_local", 19),
    ],
)
def test_fold_strategy_and_cpu_budget(
    monkeypatch: pytest.MonkeyPatch,
    gpus: float,
    folds: int,
    strategy: str,
    per_fold_cpus: int | None,
) -> None:
    """Select the fold strategy and CPU budget from usable GPU slots."""
    models, _, _ = _load_models_module(monkeypatch)
    monkeypatch.setitem(sys.modules, "ray", None)
    predictor = models.run_autogluon(
        object(),
        {},
        {"num_gpus": gpus, "num_cpus": 77, "num_bag_folds": folds},
        random_state=42,
    )
    fit = predictor.fit.call_args.kwargs
    CHECK.assertEqual(
        fit["ag_args_ensemble"]["fold_fitting_strategy"], strategy
    )
    for candidates in fit["hyperparameters"].values():
        for candidate in candidates:
            _assert_fold_resources(
                candidate["ag_args_fit"], gpus, per_fold_cpus
            )


def _assert_fold_resources(
    resources: dict[str, Any], gpus: float, per_fold_cpus: int | None
) -> None:
    """Check a fold's GPU cap and its optional CPU allocation."""
    CHECK.assertEqual(resources["num_gpus"], min(gpus, 1))
    if per_fold_cpus is None:
        CHECK.assertNotIn("num_cpus", resources)
    else:
        CHECK.assertEqual(resources["num_cpus"], per_fold_cpus)


def test_one_gpu_slot_uses_sequential_memory_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reserve 80 percent of memory for a 1.5-GPU budget."""
    models, _, _ = _load_models_module(monkeypatch)
    monkeypatch.setattr(models, "_detect_memory_bytes", lambda: 100 * 1024**3)
    resolved = models.resolve_fit_resources(
        {
            "num_cpus": 8,
            "num_gpus": 1.5,
            "memory_limit": -1,
            "num_bag_folds": 10,
        }
    )
    CHECK.assertEqual(resolved["memory_limit"], 80)


@pytest.mark.parametrize(
    ("quotas", "gpus", "expected_cpus", "expected_memory"),
    [
        (
            {
                "CGROUP_CPU_MAX": "7700000 100000",
                "CGROUP_MEMORY_MAX": "750545534976",
            },
            4,
            77,
            454.35,
        ),
        (
            {
                "CGROUP_CPU_MAX": "max 100000",
                "CGROUP_MEMORY_MAX": "max",
                "CGROUP_MEMORY_LIMIT": str(1 << 60),
            },
            1,
            80,
            819.2,
        ),
        (
            {
                "CGROUP_CPU_QUOTA": "50000",
                "CGROUP_CPU_PERIOD": "100000",
                "CGROUP_MEMORY_LIMIT": str(10 * 1024**3),
            },
            0,
            1,
            8.0,
        ),
    ],
)
def test_resolve_automatic_resources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    quotas: dict[str, str],
    gpus: int,
    expected_cpus: int,
    expected_memory: float,
) -> None:
    """Resolve automatic budgets against host and cgroup limits."""
    models, _, _ = _load_models_module(monkeypatch)
    monkeypatch.setattr(models.os, "cpu_count", lambda: 96)
    monkeypatch.setattr(
        models.os,
        "sched_getaffinity",
        lambda pid: set(range(80)),
        raising=False,
    )
    monkeypatch.setattr(
        models.psutil,
        "virtual_memory",
        lambda: types.SimpleNamespace(total=1024**4),
    )
    cuda = types.SimpleNamespace(
        is_available=lambda: gpus > 0, device_count=Mock(return_value=gpus)
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    for name in (
        "CGROUP_CPU_MAX",
        "CGROUP_CPU_QUOTA",
        "CGROUP_CPU_PERIOD",
        "CGROUP_MEMORY_MAX",
        "CGROUP_MEMORY_LIMIT",
    ):
        path = tmp_path / name
        monkeypatch.setattr(models, name, path)
        if name in quotas:
            path.write_text(quotas[name], encoding="utf-8")
    options = {
        "num_cpus": -1,
        "num_gpus": -1,
        "memory_limit": -1,
        "num_bag_folds": 10,
        "callbacks": [],
    }
    resources = models.resolve_fit_resources(options)
    CHECK.assertEqual(
        resources,
        {
            **options,
            "num_cpus": expected_cpus,
            "num_gpus": gpus,
            "memory_limit": expected_memory,
        },
    )
    CHECK.assertTrue(
        options["num_cpus"]
        == options["num_gpus"]
        == options["memory_limit"]
        == -1
    )
    CHECK.assertIsNot(resources["callbacks"], options["callbacks"])
    if not gpus:
        cuda.device_count.assert_not_called()
    cuda.device_count.reset_mock()
    CHECK.assertEqual(models.resolve_fit_resources(resources), resources)
    cuda.device_count.assert_not_called()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("num_cpus", 0),
        ("num_cpus", -2),
        ("num_cpus", True),
        ("num_gpus", -2),
        ("num_gpus", False),
        ("num_gpus", float("inf")),
        ("num_gpus", float("-inf")),
        ("num_gpus", float("nan")),
        ("memory_limit", 0),
        ("memory_limit", -2),
        ("memory_limit", True),
        ("memory_limit", float("inf")),
        ("memory_limit", float("-inf")),
        ("memory_limit", float("nan")),
    ],
)
def test_reject_invalid_fit_resources(
    monkeypatch: pytest.MonkeyPatch, name: str, value: object
) -> None:
    """Reject invalid numerical budgets and boolean requests."""
    models, _, _ = _load_models_module(monkeypatch)
    options = {"num_cpus": 4, "num_gpus": 0, "memory_limit": 32, name: value}
    with pytest.raises(ValueError, match=name):
        models.resolve_fit_resources(options)


def test_reject_non_integer_cpu_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a fractional CPU count as the wrong input type."""
    models, _, _ = _load_models_module(monkeypatch)
    with pytest.raises(TypeError, match="num_cpus"):
        models.resolve_fit_resources({"num_cpus": 1.5, "num_gpus": 0})


@pytest.mark.parametrize("already_initialized", [False, True])
@pytest.mark.parametrize("fit_fails", [False, True])
def test_parallel_fit_shuts_down_only_its_own_ray(
    monkeypatch: pytest.MonkeyPatch,
    *,
    already_initialized: bool,
    fit_fails: bool,
) -> None:
    """Clean up Ray instances started by fit on success and failure."""
    models, _, _ = _load_models_module(monkeypatch)
    predictor = _fake_predictor()
    ray = types.SimpleNamespace(
        is_initialized=Mock(
            side_effect=lambda: already_initialized or predictor.fit.called
        ),
        shutdown=Mock(),
    )
    monkeypatch.setitem(sys.modules, "ray", ray)
    if fit_fails:
        predictor.fit.side_effect = RuntimeError("fit failed")
    monkeypatch.setattr(
        models, "TabularPredictor", Mock(return_value=predictor)
    )
    predictor_options: dict[str, object] = {}
    args = (
        object(),
        predictor_options,
        {"num_cpus": 8, "num_gpus": 4, "num_bag_folds": 4},
    )
    if fit_fails:
        with pytest.raises(RuntimeError, match="fit failed"):
            models.run_autogluon(*args, random_state=42)
    else:
        CHECK.assertIs(models.run_autogluon(*args, random_state=42), predictor)
    if already_initialized:
        ray.shutdown.assert_not_called()
    else:
        ray.shutdown.assert_called_once_with()


def test_fit_defaults_and_mutable_options_are_isolated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep defaults and mutable fit options isolated between calls."""
    models, _, _ = _load_models_module(monkeypatch)
    predictor = models.run_autogluon(
        object(),
        {},
        {"num_bag_folds": 3, "num_cpus": 12, "num_gpus": 1},
        random_state=42,
    )
    first = predictor.fit.call_args.kwargs
    CHECK.assertIsNone(first["time_limit"])
    first["callbacks"].append("changed")
    CHECK.assertEqual(models.FIT_OPTIONS, EXPECTED_FIT_OPTIONS)
    models.run_autogluon(
        object(),
        {},
        {"num_bag_folds": 3, "num_cpus": 12, "num_gpus": 1},
        random_state=37,
    )
    CHECK.assertEqual(predictor.fit.call_args_list[1].kwargs["callbacks"], [])


def test_logs_counts_configuration_and_outcomes_without_training_data(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Log fit metadata and outcomes without training values."""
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
    CHECK.assertNotIn("DATA_VALUE_NOT_FOR_LOG", caplog.text)
    CHECK.assertNotIn("private_feature_column", caplog.text)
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
        CHECK.assertIn(expected, caplog.text)
    records = [
        record for record in caplog.records if record.name == "model0.models"
    ]
    CHECK.assertTrue(records)
    CHECK.assertTrue(
        all(isinstance(record.msg, str) and record.args for record in records)
    )
    messages = [
        line for record in records for line in record.getMessage().splitlines()
    ]
    CHECK.assertIn("Fit time: 1.23 seconds", messages)
    CHECK.assertNotIn("Refit time:", caplog.text)
    CHECK.assertNotIn("BaseModel_FULL", caplog.text)
