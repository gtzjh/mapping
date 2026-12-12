"""Check AutoGluon teacher candidates and fit options."""

# Semgrep requires assertions that also run under Python -O.
# ruff: file-ignore[pytest-unittest-assertion]

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import importlib
import importlib.util
from itertools import chain
from itertools import pairwise
from itertools import repeat
import logging
from pathlib import Path
import sys
import types
from typing import Any
from unittest import TestCase
from unittest.mock import Mock

from autogluon.common.utils.cv_splitter import CVSplitter
from autogluon.core.models.ensemble.bagged_ensemble_model import (
    BaggedEnsembleModel,
)
from autogluon.tabular import TabularPredictor
from autogluon.tabular.trainer.model_presets.presets import get_preset_models
import numpy as np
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
EXPECTED_FIXED_COUNTS = {
    "TABPFN-3": 3,
    "TABICL": 2,
    "TABDPT-TURBO": 2,
    "TABM": 10,
    "NN_TORCH": 4,
}
EXPECTED_COUNTS = {
    "TABPFN-3": 7,
    "TABICL": 6,
    "TABDPT-TURBO": 6,
    "TABM": 22,
    "NN_TORCH": 18,
}
EXPECTED_TOTAL_CANDIDATES = 59
EXPECTED_L2 = [
    "WeightedEnsemble_L2",
    "LightGBM_STACK_BAG_L2",
    "NeuralNetTorch_STACK_BAG_L2",
]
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
    "FASTAI",
    "FT_TRANSFORMER",
)
EXPECTED_FIT_OPTIONS = dict(  # ruff: ignore[unnecessary-collection-call]
    presets="noncommercial",
    num_bag_sets=1,
    num_stack_levels=0,
    dynamic_stacking=False,
    fit_weighted_ensemble=True,
    aux_kwargs={
        "child_hyperparameters": {"ensemble_size": 80},
        "ag_args_ensemble": {
            "max_base_models": 0,
            "max_base_models_per_type": 0,
        },
    },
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
                _official_candidate(i, extra={"n_blocks": i + 2, "amp": False})
                for i in range(5)
            ],
        },
    }


def _fake_predictor() -> types.SimpleNamespace:
    """Provide a predictor that records calls without training."""
    instance = types.SimpleNamespace(
        model_best="BaseModel",
        set_model_best=Mock(),
        model_names=Mock(return_value=[]),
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


def _mock_cuda(
    monkeypatch: pytest.MonkeyPatch,
    *,
    available: bool = True,
    count: int = 4,
) -> types.SimpleNamespace:
    """Simulate CUDA availability and record device enumeration."""
    cuda = types.SimpleNamespace(
        is_available=Mock(return_value=available),
        device_count=Mock(return_value=count),
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    return cuda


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
    _mock_cuda(monkeypatch)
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


def _assert_fixed_foundation_candidates(
    portfolio: dict[str, list[dict[str, Any]]],
) -> None:
    """Check the specified foundation-model settings."""
    pfn, icl, dpt = (
        portfolio["TABPFN-3"],
        portfolio["TABICL"],
        portfolio["TABDPT-TURBO"],
    )
    for candidate, checkpoint in zip(
        pfn[1:],
        (
            "tabpfn-v3-classifier-v3_20260417_multiclass.ckpt",
            "tabpfn-v3-classifier-v3_20260506_ood.ckpt",
        ),
        strict=True,
    ):
        _assert_model_settings(
            candidate,
            {
                "zip_model_path": {
                    "binary": checkpoint,
                    "multiclass": checkpoint,
                },
                "n_estimators": 32,
                "balance_probabilities": False,
                "softmax_temperature": 0.9,
                "average_before_softmax": False,
                "inference_config/ENABLE_GPU_PREPROCESSING": False,
            },
        )
    _assert_model_settings(
        icl[1],
        {
            "ag.max_rows": 500_000,
            "n_estimators": 32,
            "feat_shuffle_method": "latin",
            "norm_methods": ["none", "power", "quantile_rtdl"],
            "outlier_threshold": 4.0,
            "average_logits": True,
            "softmax_temperature": 0.9,
        },
    )
    CHECK.assertEqual(
        [candidate["ag.max_rows"] for candidate in dpt], [500_000, 500_000]
    )
    common_dpt = {
        "normalizer": "standard",
        "temperature": 1.0,
        "clip_sigma": 8,
    }
    _assert_model_settings(
        dpt[1],
        {
            **common_dpt,
            "context_reduction": "subsample",
            "context_size": None,
            "n_ensembles": 32,
            "batch_size": None,
        },
    )


def _assert_fixed_neural_candidates(
    portfolio: dict[str, list[dict[str, Any]]],
) -> None:
    """Check the specified TabM and Torch settings."""
    tabm_keys = (
        "arch_type",
        "tabm_k",
        "n_blocks",
        "d_block",
        "num_emb_n_bins",
        "d_embedding",
        "lr",
        "dropout",
        "weight_decay",
    )
    tabm_rows = (
        ("tabm", 32, 4, 1024, 16, 16, 0.001, 0.1, 0.0003),
        ("tabm", 64, 5, 1536, 16, 24, 0.0008, 0.15, 0.0003),
        ("tabm-mini", 64, 5, 1536, 8, 24, 0.0008, 0.1, 0.0003),
        ("tabm", 32, 6, 2048, 8, 32, 0.001, 0.1, 0.001),
    )
    for candidate, row in zip(portfolio["TABM"][6:], tabm_rows, strict=True):
        _assert_model_settings(
            candidate,
            {
                **dict(zip(tabm_keys, row, strict=True)),
                "num_emb_type": "pwl",
                "batch_size": "auto",
                "share_training_batches": False,
                "gradient_clipping_norm": 1.0,
                "patience": 16,
                "allow_amp": False,
            },
        )
    torch_keys = (
        "num_layers",
        "hidden_size",
        "activation",
        "learning_rate",
        "dropout_prob",
        "weight_decay",
        "batch_size",
        "proc.skew_threshold",
    )
    torch_rows = (
        (4, 512, "relu", 0.001, 0.1, 0.0001, 512, 100.0),
        (5, 1024, "elu", 0.0005, 0.15, 0.0001, 1024, 100.0),
        (6, 1024, "relu", 0.0003, 0.2, 0.001, 512, 0.99),
    )
    for candidate, torch_row in zip(
        portfolio["NN_TORCH"][1:], torch_rows, strict=True
    ):
        expected = dict(zip(torch_keys, torch_row, strict=True))
        _assert_model_settings(
            candidate,
            {
                **expected,
                "use_batchnorm": True,
                "optimizer": "adamw",
                "max_batch_size": expected["batch_size"],
            },
        )


def _assert_model_settings(
    candidate: dict[str, Any], expected: dict[str, Any]
) -> None:
    """Compare model settings without framework metadata."""
    CHECK.assertEqual({key: candidate[key] for key in expected}, expected)


def test_fixed_teacher_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check every fixed anchor and isolate nested source settings."""
    models, upstream, _ = _load_models_module(monkeypatch)
    before = deepcopy(upstream)
    # pylint: disable-next=protected-access
    build_fixed_candidates = models._build_fixed_candidates
    portfolio = build_fixed_candidates()
    CHECK.assertEqual(tuple(portfolio), tuple(EXPECTED_FIXED_COUNTS))
    CHECK.assertEqual(
        {family: len(candidates) for family, candidates in portfolio.items()},
        EXPECTED_FIXED_COUNTS,
    )
    _assert_fixed_foundation_candidates(portfolio)
    _assert_fixed_neural_candidates(portfolio)
    for candidate in portfolio["TABM"][1:6]:
        CHECK.assertNotIn("amp", candidate)
        CHECK.assertIs(candidate["allow_amp"], False)
    independent = build_fixed_candidates()
    CHECK.assertEqual(portfolio, independent)
    portfolio["TABM"][1]["nested_settings"]["values"].append("changed")
    portfolio["TABPFN-3"][1]["zip_model_path"]["multiclass"] = "changed"
    portfolio["TABICL"][1]["norm_methods"].append("changed")
    CHECK.assertNotEqual(portfolio, independent)
    CHECK.assertEqual(build_fixed_candidates(), independent)
    CHECK.assertEqual(upstream, before)


def test_fixed_candidates_resolve_in_autogluon(tmp_path: Path) -> None:
    """Check registered template classes and their wrapper settings."""
    teacher_models = importlib.import_module("model0.models")
    full_portfolio = teacher_models.build_hyperparameters(1, random_state=42)
    portfolio = {
        family: candidates[: EXPECTED_FIXED_COUNTS[family]]
        for family, candidates in full_portfolio.items()
    }
    templates, _ = get_preset_models(
        path=str(tmp_path),
        problem_type="multiclass",
        eval_metric="f1_macro",
        hyperparameters=portfolio,
    )
    CHECK.assertEqual(
        [model.ag_key for model in templates],
        [
            family
            for family, count in EXPECTED_FIXED_COUNTS.items()
            for _ in range(count)
        ],
    )
    CHECK.assertEqual(
        len({model.name for model in templates}),
        sum(EXPECTED_FIXED_COUNTS.values()),
    )
    by_family = {
        family: [model for model in templates if model.ag_key == family]
        for family in EXPECTED_FIXED_COUNTS
    }
    pfn = by_family["TABPFN-3"]
    for model in pfn:
        settings = model.get_hyperparameters_init()
        CHECK.assertIs(
            settings["inference_config/ENABLE_GPU_PREPROCESSING"], False
        )
    for model, checkpoint in zip(
        pfn[1:],
        (
            "tabpfn-v3-classifier-v3_20260417_multiclass.ckpt",
            "tabpfn-v3-classifier-v3_20260506_ood.ckpt",
        ),
        strict=True,
    ):
        CHECK.assertEqual(
            model.get_hyperparameters_init()["zip_model_path"],
            {"binary": checkpoint, "multiclass": checkpoint},
        )
    icl = by_family["TABICL"][1]
    icl_settings = icl.get_hyperparameters_init()
    CHECK.assertEqual(
        icl.get_checkpoint_version(icl_settings),
        "tabicl-classifier-v2-20260212.ckpt",
    )
    CHECK.assertEqual(
        icl_settings["norm_methods"], ["none", "power", "quantile_rtdl"]
    )
    dpt_settings = by_family["TABDPT-TURBO"][1].get_hyperparameters_init()
    _assert_model_settings(
        dpt_settings,
        {"context_size": None, "batch_size": None, "n_ensembles": 32},
    )
    for model in by_family["TABM"][1:]:
        CHECK.assertIs(model.get_hyperparameters_init()["allow_amp"], False)
    for model, batch_size in zip(
        by_family["NN_TORCH"][1:], (512, 1024, 512), strict=True
    ):
        _assert_model_settings(
            model.get_hyperparameters_init(),
            {"batch_size": batch_size, "max_batch_size": batch_size},
        )


@pytest.mark.parametrize("num_gpus", [0, 0.5, 1, 4])
def test_fixed_portfolio_preserves_official_parameters(
    monkeypatch: pytest.MonkeyPatch, num_gpus: float
) -> None:
    """Check official settings, candidate names and priorities."""
    models, upstream, requested_configs = _load_models_module(monkeypatch)
    portfolio = models.build_hyperparameters(num_gpus, random_state=42)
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
    priorities: list[int] = []
    for family, candidates in portfolio.items():
        names = [
            candidate["ag_args"]["name_suffix"] for candidate in candidates
        ]
        priorities.extend(
            candidate["ag_args"]["priority"] for candidate in candidates
        )
        CHECK.assertEqual(len(set(names)), len(names))
        for index, baseline in enumerate(expected.get(family, ()), 1):
            assert_candidate(
                candidates[index - 1],
                baseline,
                {"family": family, "index": index, "num_gpus": num_gpus},
            )
    CHECK.assertEqual(len(set(priorities)), EXPECTED_TOTAL_CANDIDATES)
    CHECK.assertEqual(priorities, sorted(priorities, reverse=True))
    CHECK.assertEqual(upstream, _official_portfolios())


def assert_candidate(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    settings: dict[str, Any],
) -> None:
    """Check official settings and preserved candidate names."""
    baseline.pop("ag.min_rows", None)
    if settings["family"] in {"TABICL", "TABDPT-TURBO"}:
        baseline["ag.max_rows"] = 500_000
    elif settings["family"] == "TABPFN-3":
        baseline["inference_config/ENABLE_GPU_PREPROCESSING"] = False
    if "amp" in baseline:
        baseline["allow_amp"] = baseline.pop("amp")
    actual = deepcopy(candidate)
    ag_args = actual.pop("ag_args")
    original_args = baseline.pop("ag_args", {})
    suffix = ag_args.pop("name_suffix")
    CHECK.assertEqual(
        suffix,
        f"{original_args.pop('name_suffix', '')}_c{settings['index']:02d}",
    )
    ag_args.pop("priority")
    original_args.pop("priority", None)
    CHECK.assertEqual(ag_args, original_args)
    baseline.setdefault("ag_args_fit", {})["num_gpus"] = min(
        settings["num_gpus"], 1
    )
    CHECK.assertEqual(actual, baseline)


def test_portfolio_candidates_calls_and_constants_are_isolated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check separate calls and candidates do not share state."""
    models, upstream, requested_configs = _load_models_module(monkeypatch)
    constants = {
        name: deepcopy(getattr(models, name))
        for name in ("FOUNDATION_MODELS", "FIT_OPTIONS")
    }
    first = models.build_hyperparameters(1, random_state=42)
    second = models.build_hyperparameters(1, random_state=42)
    CHECK.assertEqual(first, second)
    first["TABPFN-3"][0]["nested_settings"]["values"].append("changed")
    first["TABPFN-3"][0]["ag_args_fit"]["max_memory_usage_ratio"] = -1
    first["TABM"][1]["nested_settings"]["values"].append("changed")
    first["TABM"][0]["ag_args_fit"]["num_gpus"] = -1
    CHECK.assertEqual(first["TABM"][1]["ag_args_fit"]["num_gpus"], 1)
    CHECK.assertEqual(first["TABM"][2]["nested_settings"]["values"], [1])
    CHECK.assertEqual(second, models.build_hyperparameters(1, random_state=42))
    CHECK.assertEqual(upstream, _official_portfolios())
    CHECK.assertTrue(
        all(
            getattr(models, name) == value for name, value in constants.items()
        )
    )
    CHECK.assertEqual(requested_configs, list(PORTFOLIO_NAMES) * 3)


def test_teacher_sampling_is_reproducible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check seeded parameters, resources and global RNG state."""
    models, upstream, _ = _load_models_module(monkeypatch)
    before = deepcopy(upstream)
    rng_before = np.random.get_state()  # ruff: ignore[numpy-legacy-random]
    limits = {"num_cpus": 20, "num_bag_folds": 10}
    single = models.build_hyperparameters(1, random_state=42, **limits)
    CHECK.assertEqual(
        single, models.build_hyperparameters(1, random_state=42, **limits)
    )
    multi = models.build_hyperparameters(4, random_state=42, **limits)
    other = models.build_hyperparameters(1, random_state=43, **limits)
    for family, count in EXPECTED_FIXED_COUNTS.items():
        CHECK.assertEqual(single[family][:count], other[family][:count])
        CHECK.assertNotEqual(single[family][count:], other[family][count:])

    for candidates in multi.values():
        for candidate in candidates:
            CHECK.assertEqual(candidate["ag_args_fit"].pop("num_cpus"), 5)
    CHECK.assertEqual(single, multi)
    CHECK.assertEqual(upstream, before)
    rng_after = np.random.get_state()  # ruff: ignore[numpy-legacy-random]
    np.testing.assert_array_equal(rng_before[1], rng_after[1])
    CHECK.assertEqual(rng_before[0], rng_after[0])
    CHECK.assertEqual(rng_before[2:], rng_after[2:])


@pytest.mark.parametrize("seed", [42, 43, 72])
def test_teacher_pool_layout_and_search_coverage(
    monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    """Check all five search spaces and the full priority sequence."""
    models, _, _ = _load_models_module(monkeypatch)
    portfolio = models.build_hyperparameters(1, random_state=seed)
    CHECK.assertNotIn(
        "retrieval",
        [item.get("context_reduction") for item in portfolio["TABDPT-TURBO"]],
    )
    CHECK.assertEqual(tuple(portfolio), tuple(EXPECTED_COUNTS))
    CHECK.assertEqual(
        {family: len(candidates) for family, candidates in portfolio.items()},
        EXPECTED_COUNTS,
    )
    priorities = [
        candidate["ag_args"]["priority"]
        for candidates in portfolio.values()
        for candidate in candidates
    ]
    CHECK.assertEqual(
        priorities, list(range(EXPECTED_TOTAL_CANDIDATES, 0, -1))
    )
    # pylint: disable-next=protected-access
    key = models._candidate_key
    CHECK.assertEqual(
        len(
            {
                (family, key(family, candidate))
                for family, candidates in portfolio.items()
                for candidate in candidates
            }
        ),
        EXPECTED_TOTAL_CANDIDATES,
    )
    random = {
        family: candidates[EXPECTED_FIXED_COUNTS[family] :]
        for family, candidates in portfolio.items()
    }
    _assert_random_tabm(random["TABM"])
    _assert_random_nn_torch(random["NN_TORCH"])
    _assert_random_foundation(random)


def _assert_random_tabm(candidates: list[dict[str, Any]]) -> None:
    """Check balanced architectures and TabM search bounds."""
    CHECK.assertEqual(
        Counter((c["tabm_k"], c["arch_type"]) for c in candidates),
        {(k, arch): 2 for k in (16, 32, 64) for arch in ("tabm", "tabm-mini")},
    )
    capacity = {
        16: (range(512, 1025, 128), range(2, 5), 0.003),
        32: (range(768, 1537, 128), range(3, 6), 0.003),
        64: (range(1024, 2049, 128), range(4, 7), 0.0015),
    }
    for candidate in candidates:
        widths, depths, max_lr = capacity[candidate["tabm_k"]]
        CHECK.assertIn(candidate["d_block"], widths)
        CHECK.assertIn(candidate["n_blocks"], depths)
        CHECK.assertLessEqual(0.0003, candidate["lr"])
        CHECK.assertLessEqual(candidate["lr"], max_lr)
        CHECK.assertIn(candidate["num_emb_n_bins"], range(2, 129))
        CHECK.assertIn(candidate["d_embedding"], (8, 16, 24, 32))
        dropout = candidate["dropout"]
        decay = candidate["weight_decay"]
        CHECK.assertTrue(dropout == 0 or 0.05 <= dropout <= 0.45)
        CHECK.assertTrue(decay == 0 or 0.0001 <= decay <= 0.1)
        _assert_model_settings(
            candidate,
            {
                "num_emb_type": "pwl",
                "gradient_clipping_norm": 1.0,
                "allow_amp": False,
                "patience": 16,
                "batch_size": "auto",
            },
        )


def _assert_random_nn_torch(candidates: list[dict[str, Any]]) -> None:
    """Check quadrant balance and explicit NN_TORCH bounds."""
    quadrants = Counter(
        (item["activation"], item["use_batchnorm"]) for item in candidates
    )
    CHECK.assertEqual(
        set(quadrants),
        {(act, bn) for act in ("relu", "elu") for bn in (False, True)},
    )
    CHECK.assertEqual(sorted(quadrants.values()), [3, 3, 4, 4])
    for candidate in candidates:
        CHECK.assertIn(candidate["num_layers"], range(2, 7))
        CHECK.assertIn(
            candidate["hidden_size"], (256, 384, 512, 768, 1024, 1536)
        )
        CHECK.assertIn(candidate["optimizer"], ("adam", "adamw"))
        CHECK.assertIn(candidate["proc.skew_threshold"], (0.5, 0.99, 100.0))
        CHECK.assertIn(candidate["batch_size"], (256, 512, 1024))
        CHECK.assertEqual(candidate["batch_size"], candidate["max_batch_size"])
        CHECK.assertLessEqual(0.0001, candidate["learning_rate"])
        CHECK.assertLessEqual(candidate["learning_rate"], 0.01)
        dropout = candidate["dropout_prob"]
        decay = candidate["weight_decay"]
        CHECK.assertTrue(dropout == 0 or 0.05 <= dropout <= 0.5)
        CHECK.assertTrue(decay == 0 or 0.000001 <= decay <= 0.01)


def _assert_random_foundation(
    candidates: dict[str, list[dict[str, Any]]],
) -> None:
    """Check checkpoints, averaging quotas and context strategies."""
    pfn = candidates["TABPFN-3"]
    checkpoints = Counter(c["zip_model_path"]["multiclass"] for c in pfn)
    CHECK.assertEqual(
        set(checkpoints),
        {
            "tabpfn-v3-classifier-v3_default.ckpt",
            "tabpfn-v3-classifier-v3_20260417_multiclass.ckpt",
            "tabpfn-v3-classifier-v3_20260506_ood.ckpt",
        },
    )
    CHECK.assertEqual(sorted(checkpoints.values()), [1, 1, 2])
    for candidate in pfn:
        mapping = candidate["zip_model_path"]
        CHECK.assertEqual(mapping["binary"], mapping["multiclass"])
        CHECK.assertIs(
            candidate["inference_config/ENABLE_GPU_PREPROCESSING"], False
        )
        CHECK.assertIn(candidate["softmax_temperature"], (0.75, 0.9, 1.0))
    for key in ("balance_probabilities", "average_before_softmax"):
        CHECK.assertEqual(Counter(c[key] for c in pfn), {False: 2, True: 2})
    CHECK.assertEqual(Counter(c["n_estimators"] for c in pfn), {16: 2, 32: 2})
    icl = candidates["TABICL"]
    CHECK.assertEqual(
        Counter(c["average_logits"] for c in icl), {False: 2, True: 2}
    )
    for candidate in icl:
        CHECK.assertIn(candidate["n_estimators"], (16, 32, 48))
        CHECK.assertIn(candidate["outlier_threshold"], (4.0, 6.0, 8.0))
        CHECK.assertIn(candidate["softmax_temperature"], (0.8, 0.9, 1.0))
        CHECK.assertIn(
            candidate["norm_methods"],
            (
                ["none", "power"],
                ["none", "power", "quantile_rtdl"],
                ["none", "power", "robust"],
                "quantile_rtdl",
                "power",
                "none",
            ),
        )
    _assert_random_tabdpt(candidates["TABDPT-TURBO"])


def _assert_random_tabdpt(candidates: list[dict[str, Any]]) -> None:
    """Check finite contexts alternate their reduction methods."""
    finite_modes = []
    for candidate in candidates:
        context = candidate["context_size"]
        mode = candidate["context_reduction"]
        CHECK.assertIn(context, (4096, 8192, 16384, 32768, None))
        CHECK.assertIn(candidate["n_ensembles"], (16, 32, 64))
        CHECK.assertIn(
            candidate["normalizer"], ("standard", "robust", "power")
        )
        CHECK.assertLessEqual(0.7, candidate["temperature"])
        CHECK.assertLess(candidate["temperature"], 1.0)
        CHECK.assertEqual(candidate["clip_sigma"], 8)
        CHECK.assertIsNone(candidate["batch_size"])
        if context is None:
            CHECK.assertEqual(mode, "subsample")
        else:
            CHECK.assertIn(mode, ("subsample", "subsample-balanced"))
            finite_modes.append(mode)
    for first, second in pairwise(finite_modes):
        CHECK.assertNotEqual(first, second)


def test_random_candidate_collision_is_redrawn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject an anchor and an earlier draw while preserving quotas."""
    models, _, _ = _load_models_module(monkeypatch)
    # pylint: disable=protected-access
    draw = models._draw_teacher_candidate
    anchor = models._build_fixed_candidates()["TABPFN-3"][1]
    baseline = models.build_hyperparameters(1, random_state=42)
    attempts: list[dict[str, Any]] = []

    def draw_with_repetition(
        family: str, rng: np.random.Generator, stratum: dict[str, Any]
    ) -> dict[str, Any]:
        if family != "TABPFN-3":
            return draw(family, rng, stratum)
        attempt = len(attempts)
        if attempt == 0:
            candidate = deepcopy(anchor)
        elif attempt == 2:
            candidate = deepcopy(attempts[1])
        else:
            candidate = draw(family, rng, stratum)
            candidate["softmax_temperature"] = 0.91 + attempt / 100
        if attempt in {0, 2}:
            mapping = candidate["zip_model_path"]
            candidate["zip_model_path"] = dict(reversed(mapping.items()))
            candidate["ag_args"] = {"name_suffix": "_collision"}
            candidate["ag_args_fit"] = {"num_cpus": 99, "num_gpus": 2}
        attempts.append(deepcopy(candidate))
        return candidate

    monkeypatch.setattr(
        models, "_draw_teacher_candidate", draw_with_repetition
    )
    portfolio = models.build_hyperparameters(1, random_state=42)
    CHECK.assertEqual(len(attempts), 6)
    CHECK.assertEqual(
        [c["softmax_temperature"] for c in portfolio["TABPFN-3"][3:]],
        [attempts[index]["softmax_temperature"] for index in (1, 3, 4, 5)],
    )
    baseline.pop("TABPFN-3")
    portfolio.pop("TABPFN-3")
    CHECK.assertEqual(baseline, portfolio)


@pytest.mark.parametrize(
    ("family", "first", "second"),
    [
        (
            "TABDPT-TURBO",
            {"context_size": None, "context_reduction": "subsample"},
            {"context_size": None, "context_reduction": "subsample-balanced"},
        ),
        (
            "TABICL",
            {"norm_methods": None},
            {"norm_methods": ["none", "power"]},
        ),
        ("TABICL", {"norm_methods": "none"}, {"norm_methods": ["none"]}),
    ],
)
def test_random_candidate_collision_is_redrawn_effective_aliases(
    monkeypatch: pytest.MonkeyPatch,
    family: str,
    first: dict[str, Any],
    second: dict[str, Any],
) -> None:
    """Recognize native aliases and retain non-resource fit options."""
    models, _, _ = _load_models_module(monkeypatch)
    # pylint: disable-next=protected-access
    key = models._candidate_key
    CHECK.assertEqual(key(family, first), key(family, second))
    different = {**second, "ag_args_fit": {"max_classes": 50}}
    CHECK.assertNotEqual(key(family, first), key(family, different))


def test_teacher_pool_template_order(tmp_path: Path) -> None:
    """Check real template order and stable per-family identities."""
    models = importlib.import_module("model0.models")
    portfolio = models.build_hyperparameters(
        4, random_state=42, num_cpus=20, num_bag_folds=10
    )
    templates, _ = get_preset_models(
        path=str(tmp_path),
        problem_type="multiclass",
        eval_metric="f1_macro",
        hyperparameters=portfolio,
    )
    CHECK.assertEqual(
        [template.ag_key for template in templates],
        [
            family
            for family, count in EXPECTED_COUNTS.items()
            for _ in range(count)
        ],
    )
    CHECK.assertEqual(
        len({model.name for model in templates}), EXPECTED_TOTAL_CANDIDATES
    )
    for family, candidates in portfolio.items():
        names = [c["ag_args"]["name_suffix"] for c in candidates]
        fixed = EXPECTED_FIXED_COUNTS[family]
        CHECK.assertTrue(all("_random" not in name for name in names[:fixed]))
        CHECK.assertTrue(all("_random" in name for name in names[fixed:]))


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
                has_official_memory_limit=(
                    (
                        family in {"TABPFN-3", "TABICL", "TABDPT-TURBO"}
                        and index == 0
                    )
                    or (family == "TABM" and 1 <= index <= 5)
                ),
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
    has_official_memory_limit: bool,
) -> None:
    """Check parallel budgets and the candidate memory setting."""
    expected = resources.copy()
    if has_official_memory_limit:
        expected["max_memory_usage_ratio"] = 0.8
    CHECK.assertEqual(actual, expected)


@pytest.mark.parametrize(
    ("gpus", "folds", "strategy", "per_fold_cpus"),
    [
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


@pytest.mark.parametrize(
    ("num_gpus", "available", "count"),
    [(0, True, 4), (0.5, True, 4), (1, False, 0), (-1, True, 0)],
)
def test_teacher_fit_requires_cuda(
    monkeypatch: pytest.MonkeyPatch,
    num_gpus: float,
    *,
    available: bool,
    count: int,
) -> None:
    """Reject unusable GPU budgets before constructing the predictor."""
    models, _, _ = _load_models_module(monkeypatch)
    _mock_cuda(monkeypatch, available=available, count=count)
    ray = Mock(return_value=None)
    monkeypatch.setattr(models, "_get_uninitialized_ray", ray)
    with pytest.raises(RuntimeError, match="CUDA"):
        models.run_autogluon(
            object(), {}, {"num_cpus": 12, "num_gpus": num_gpus}, 42
        )
    models.TabularPredictor.assert_not_called()
    models.TabularPredictor.return_value.fit.assert_not_called()
    ray.assert_not_called()


def test_teacher_entry_probes_gpu_count_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reuse the resolved GPU budget for fit and refit."""
    models, _, _ = _load_models_module(monkeypatch)
    cuda = _mock_cuda(monkeypatch)
    monkeypatch.setitem(sys.modules, "ray", None)
    candidates = [{"original_model": "BaseModel"}]
    fitted = Mock(return_value=candidates)
    refitted = {"refit_map": {"BaseModel": "BaseModel_FULL"}, "records": []}
    refit = Mock(return_value=refitted)
    selected = Mock(
        return_value={
            "teacher_model": "BaseModel_FULL",
            "winner_original": "BaseModel",
            "records": [],
            "teacher_candidates": [],
        }
    )
    monkeypatch.setattr(models, "_fitted_teacher_records", fitted)
    monkeypatch.setattr(models, "select_teachers", selected)
    monkeypatch.setattr(models, "refit_teachers", refit)
    options = {"num_cpus": 12, "num_gpus": -1, "num_bag_folds": 10}
    selection_data = pd.DataFrame({"label": ["a"]})
    result = models.train_teachers(
        object(), {}, options, 42, selection_data=selection_data
    )
    predictor = result["predictor"]
    cuda.device_count.assert_called_once_with()
    CHECK.assertEqual(predictor.fit.call_args.kwargs["num_gpus"], 4)
    refit.assert_called_once_with(
        predictor, candidates, {**options, "num_gpus": 4}
    )
    selected.assert_called_once_with(predictor, refitted, selection_data)
    predictor.set_model_best.assert_called_once_with(
        "BaseModel_FULL", save_trainer=True
    )
    CHECK.assertEqual(options["num_gpus"], -1)


@pytest.mark.parametrize(("num_gpus", "seed"), [(1, 42), (4, 43)])
def test_teacher_fit_passes_ensemble_and_seed(
    monkeypatch: pytest.MonkeyPatch, num_gpus: int, seed: int
) -> None:
    """Send the seed and ensemble limit to their consumers."""
    models, _, _ = _load_models_module(monkeypatch)
    monkeypatch.setitem(sys.modules, "ray", None)
    build = Mock(wraps=models.build_hyperparameters)
    monkeypatch.setattr(models, "build_hyperparameters", build)
    data = pd.DataFrame(
        {"feature": range(10), "label": [0, 1] * 5, "spatial_group": range(10)}
    )
    predictor = models.run_autogluon(
        data,
        {"label": "label", "groups": "spatial_group"},
        {"num_cpus": 12, "num_gpus": num_gpus, "num_bag_folds": 10},
        seed,
    )
    build.assert_called_once_with(
        num_gpus, random_state=seed, num_cpus=12, num_bag_folds=10
    )
    fit = predictor.fit.call_args.kwargs
    CHECK.assertIs(fit["train_data"], data)
    CHECK.assertEqual(
        models.TabularPredictor.call_args.kwargs["groups"], "spatial_group"
    )
    CHECK.assertEqual(fit["ag_args_ensemble"]["model_random_seed"], seed)
    ensemble = fit["aux_kwargs"]["child_hyperparameters"]
    CHECK.assertEqual(ensemble["ensemble_size"], 80)
    for key, value in EXPECTED_FIT_OPTIONS.items():
        CHECK.assertEqual(fit[key], value, key)
    for candidates in fit["hyperparameters"].values():
        for candidate in candidates:
            CHECK.assertEqual(candidate["ag_args_fit"]["num_gpus"], 1)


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
    first["aux_kwargs"]["child_hyperparameters"]["ensemble_size"] = 1
    CHECK.assertEqual(models.FIT_OPTIONS, EXPECTED_FIT_OPTIONS)
    models.run_autogluon(
        object(),
        {},
        {"num_bag_folds": 3, "num_cpus": 12, "num_gpus": 1},
        random_state=37,
    )
    second = predictor.fit.call_args_list[1].kwargs
    CHECK.assertEqual(second["callbacks"], [])
    CHECK.assertEqual(second["aux_kwargs"], EXPECTED_FIT_OPTIONS["aux_kwargs"])


def test_teacher_framework_fit_records_partial_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Check partial failures and usable real AG models."""
    models = importlib.import_module("model0.models")

    data = pd.DataFrame(
        {
            "feature": [float(row) for row in range(24)],
            "label": [row % 3 for row in range(24)],
            "spatial_group": [0] * 12 + [1] * 12,
        }
    )
    rf_arguments: dict[str, dict[str, int | str]] = {
        "_ok2": {"max_depth": 2},
        "_ok4": {"max_depth": 4},
        "_broken": {"criterion": "invalid_for_test"},
        "_limited": {"ag.max_rows": 1},
    }
    portfolio = {
        "RF": [
            {"n_estimators": 8, "ag_args": {"name_suffix": suffix}, **options}
            for suffix, options in rf_arguments.items()
        ]
    }
    monkeypatch.setattr(models, "_require_teacher_gpu", Mock())
    build = Mock(return_value=portfolio)
    monkeypatch.setattr(models, "build_hyperparameters", build)
    ag_logger = logging.getLogger("autogluon")
    monkeypatch.setattr(ag_logger, "propagate", True)
    with caplog.at_level(logging.INFO, logger="autogluon"):
        predictor = models.run_autogluon(
            data,
            {
                "path": str(tmp_path),
                "label": "label",
                "eval_metric": "f1_macro",
                "groups": "spatial_group",
                "problem_type": "multiclass",
            },
            {"num_cpus": 1, "num_gpus": 0, "num_bag_folds": 2},
            42,
        )
    failures = predictor.model_failures().set_index("model")
    l1_failures = failures.loc[failures.index.str.endswith("_L1")]
    CHECK.assertEqual(list(l1_failures.index), ["RandomForest_broken_BAG_L1"])
    CHECK.assertIn("invalid_for_test", l1_failures.iloc[0]["exc_str"])
    CHECK.assertTrue(
        any(
            "Skipping RandomForest_limited_BAG_L1" in message
            and "ag.max_rows=1" in message
            for message in caplog.messages
        )
    )
    _assert_teacher_framework_predictions(predictor, data[["feature"]])


@pytest.fixture(name="stacking_predictor")
def _stacking_predictor(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[types.ModuleType, types.SimpleNamespace]:
    """Provide ordered L1 models with aligned OOF probabilities."""
    models, _, _ = _load_models_module(monkeypatch)
    monkeypatch.setitem(sys.modules, "ray", None)
    predictor = models.TabularPredictor.return_value
    labels = pd.Series([0, 1], index=[17, 21])
    predictor.load_data_internal = Mock(return_value=(None, labels))
    predictor.predict_proba_oof = Mock(
        return_value=pd.DataFrame([[0.3, 0.7], [0.2, 0.8]], index=labels.index)
    )
    predictor.leaderboard.return_value = pd.DataFrame(
        {
            "model": ["unusable", "base_b", "base_a", EXPECTED_L2[0]],
            "score_val": [1.0, 0.9, 0.8, 0.79],
            "can_infer": [False, True, True, True],
            "stack_level": [1, 1, 1, 2],
        }
    )
    predictor.model_best = EXPECTED_L2[0]

    def model_names(
        level: int, *, can_infer: bool = False, stack_name: str | None = None
    ) -> list[str]:
        if level == 2:
            return EXPECTED_L2[:1]
        if level != 1 or stack_name not in {None, "core"}:
            return []
        names = ["base_a", "base_b"]
        if not can_infer:
            names.append("unusable")
        return names

    predictor.model_names.side_effect = model_names
    predictor.fit_extra = Mock(return_value=predictor)
    predictor.model_info = Mock(
        return_value={"stacker_info": {"base_model_names": ["base_a"]}}
    )
    predictor.predict_proba = Mock()
    return models, predictor


def test_stacking_reuses_all_l1(
    stacking_predictor: tuple[types.ModuleType, types.SimpleNamespace],
) -> None:
    """Preserve resources and pass every usable L1 to both stackers."""
    models, predictor = stacking_predictor
    options = {
        "num_cpus": 8,
        "num_gpus": 4,
        "num_bag_folds": 3,
        "memory_limit": 24,
    }
    result = models.run_autogluon(
        "teacher.csv", {"groups": "spatial_group"}, options, 47
    )
    CHECK.assertIs(result, predictor)
    predictor.fit.assert_called_once()
    predictor.fit_extra.assert_called_once()
    fit = predictor.fit.call_args.kwargs
    extra = predictor.fit_extra.call_args.kwargs
    CHECK.assertEqual(fit["train_data"], "teacher.csv")
    CHECK.assertEqual(tuple(fit["hyperparameters"]), tuple(EXPECTED_COUNTS))
    CHECK.assertEqual(fit["aux_kwargs"], EXPECTED_FIT_OPTIONS["aux_kwargs"])
    CHECK.assertEqual(extra["base_model_names"], ["base_a", "base_b"])
    CHECK.assertEqual(extra["num_stack_levels"], 0)
    CHECK.assertFalse(extra["fit_weighted_ensemble"])
    CHECK.assertEqual(extra["fit_strategy"], "sequential")
    CHECK.assertEqual(
        extra["ag_args_ensemble"],
        {
            **fit["ag_args_ensemble"],
            "use_orig_features": False,
            "max_base_models": 0,
            "max_base_models_per_type": 0,
        },
    )
    CHECK.assertNotIn("train_data", extra)
    CHECK.assertNotIn("num_bag_folds", extra)
    for resource in ("num_cpus", "num_gpus", "memory_limit"):
        CHECK.assertEqual(extra[resource], fit[resource])
    CHECK.assertEqual(tuple(extra["hyperparameters"]), ("GBM", "NN_TORCH"))
    CHECK.assertEqual(extra["hyperparameters"]["GBM"]["ag.num_gpus"], 0)
    CHECK.assertEqual(extra["hyperparameters"]["NN_TORCH"]["ag.num_gpus"], 1)


@pytest.mark.parametrize(
    ("budget", "spent", "remaining"),
    [(20, 13, 7), (20, 20, 0), (None, 31, None)],
)
def test_stacking_budget(
    stacking_predictor: tuple[types.ModuleType, types.SimpleNamespace],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    budget: int | None,
    spent: int,
    remaining: int | None,
) -> None:
    """Use any leftover budget and log depletion."""
    models, predictor = stacking_predictor
    clock = Mock(side_effect=chain([100.0], repeat(100.0 + spent)))
    monkeypatch.setattr(models, "perf_counter", clock)
    with caplog.at_level(logging.INFO, logger="model0.models"):
        models.run_autogluon(
            "teacher.csv",
            {},
            {"time_limit": budget, "num_cpus": 2, "num_gpus": 1},
            42,
        )
    CHECK.assertEqual(predictor.fit.call_args.kwargs["time_limit"], budget)
    if remaining == 0:
        predictor.fit_extra.assert_not_called()
        CHECK.assertTrue(
            any("budget exhausted" in message for message in caplog.messages)
        )
    else:
        predictor.fit_extra.assert_called_once()
        CHECK.assertEqual(
            predictor.fit_extra.call_args.kwargs["time_limit"], remaining
        )


def test_stacking_preserves_weighted_after_failures(
    stacking_predictor: tuple[types.ModuleType, types.SimpleNamespace],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Keep the weighted model and log missing OOF or fit failures."""
    models, predictor = stacking_predictor
    oof = predictor.predict_proba_oof.return_value
    predictor.predict_proba_oof.side_effect = [
        oof,
        FileNotFoundError("OOF artifact missing"),
    ]
    predictor.model_failures.return_value = pd.DataFrame(
        {
            "model": EXPECTED_L2[1:],
            "exc_type": ["ValueError", "RuntimeError"],
            "exc_str": ["LightGBM fit error", "NeuralNetTorch fit error"],
        }
    )
    with caplog.at_level(logging.INFO, logger="model0.models"):
        result = models.run_autogluon(
            "teacher.csv", {}, {"num_cpus": 2, "num_gpus": 1}, 42
        )
    CHECK.assertIs(result, predictor)
    predictor.fit_extra.assert_called_once()
    CHECK.assertEqual(
        predictor.fit_extra.call_args.kwargs["base_model_names"], ["base_a"]
    )
    CHECK.assertEqual(result.model_best, EXPECTED_L2[0])
    CHECK.assertEqual(
        result.model_names(level=2, can_infer=True), EXPECTED_L2[:1]
    )
    result.set_model_best.assert_not_called()
    CHECK.assertIs(
        result.predict_proba(pd.DataFrame({"x": [2]}), model=EXPECTED_L2[0]),
        predictor.predict_proba.return_value,
    )
    for reason in (
        "base_b",
        "FileNotFoundError",
        "OOF artifact missing",
        "LightGBM fit error",
        "NeuralNetTorch fit error",
    ):
        CHECK.assertIn(reason, caplog.text)


def test_teacher_framework_stacking(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fit three L2 models on the same groups and refit them."""
    models = importlib.import_module("model0.models")
    data = pd.DataFrame(
        {
            "feature": [float(row % 15) for row in range(240)],
            "label": ["a", "b", "background"] * 80,
            "spatial_group": np.repeat([10, 20, 30, 40], 60),
        },
        index=range(501, 741),
    )
    training = data.iloc[:180]
    holdout = data.iloc[180:]
    portfolio = {
        "RF": [
            {
                "n_estimators": 8,
                "max_depth": depth,
                "ag_args": {"name_suffix": f"_depth{depth}"},
            }
            for depth in (2, 4)
        ]
    }
    monkeypatch.setattr(models, "_require_teacher_gpu", Mock())
    monkeypatch.setattr(
        models, "build_hyperparameters", Mock(return_value=portfolio)
    )
    # pylint: disable-next=protected-access
    original_splitter = BaggedEnsembleModel._get_cv_splitter
    splits: dict[str, tuple[int, list[int]]] = {}

    def track_splits(
        model: BaggedEnsembleModel,
        n_splits: int,
        n_repeats: int,
        groups: pd.Series | np.ndarray | None = None,
    ) -> CVSplitter:
        if groups is not None:
            splits[model.name] = (n_splits, list(groups))
        return original_splitter(model, n_splits, n_repeats, groups)

    monkeypatch.setattr(BaggedEnsembleModel, "_get_cv_splitter", track_splits)
    predictor = models.run_autogluon(
        training,
        {
            "path": str(tmp_path),
            "label": "label",
            "eval_metric": "f1_macro",
            "groups": "spatial_group",
            "problem_type": "multiclass",
        },
        {"num_cpus": 1, "num_gpus": 0, "num_bag_folds": 3},
        42,
    )
    _assert_stacked_teachers(predictor, splits, training, holdout)


def _assert_stacked_teachers(
    predictor: TabularPredictor,
    splits: dict[str, tuple[int, list[int]]],
    training: pd.DataFrame,
    holdout: pd.DataFrame,
) -> None:
    """Check fitted dependencies, OOF, and refit holdout inference."""
    base_names = ["RandomForest_depth2_BAG_L1", "RandomForest_depth4_BAG_L1"]
    CHECK.assertCountEqual(predictor.model_names(level=1), base_names)
    CHECK.assertCountEqual(predictor.model_names(level=2), EXPECTED_L2)
    CHECK.assertEqual(predictor.model_names(level=3), [])
    for name in (*base_names, *EXPECTED_L2[1:]):
        CHECK.assertEqual(
            splits[name], (3, training["spatial_group"].tolist())
        )
    for name in EXPECTED_L2[1:]:
        info = predictor.model_info(name)
        CHECK.assertEqual(info["stacker_info"]["base_model_names"], base_names)
    internal, _ = predictor.load_data_internal()
    CHECK.assertTrue(internal.index.equals(training.index))
    for name in (*base_names, *EXPECTED_L2):
        oof = predictor.predict_proba_oof(model=name, internal_oof=True)
        CHECK.assertEqual(list(oof.columns), predictor.class_labels)
        CHECK.assertTrue(oof.index.equals(internal.index))
        CHECK.assertTrue(np.isfinite(oof.to_numpy()).all())
    mapping = predictor.refit_full(
        model=EXPECTED_L2,
        set_best_to_refit_full=False,
        num_cpus=1,
        num_gpus=0,
        fit_strategy="sequential",
    )
    for name in EXPECTED_L2:
        CHECK.assertTrue(mapping[name].endswith("_FULL"))
        proba = predictor.predict_proba(
            holdout[["feature"]], model=mapping[name]
        )
        CHECK.assertEqual(list(proba.columns), predictor.class_labels)
        CHECK.assertTrue(proba.index.equals(holdout.index))
        CHECK.assertTrue(np.isfinite(proba.to_numpy()).all())


def _assert_teacher_framework_predictions(
    predictor: TabularPredictor, features: pd.DataFrame
) -> None:
    """Check predictions from both L1 models and the L2 ensemble."""
    ensemble = "WeightedEnsemble_L2"
    names = ("RandomForest_ok2_BAG_L1", "RandomForest_ok4_BAG_L1", ensemble)
    for model in names:
        CHECK.assertEqual(
            predictor.predict_proba(features, model=model).shape,
            (len(features), 3),
        )
    info = predictor.model_info(ensemble)["bagged_info"]
    CHECK.assertEqual(info["child_hyperparameters"]["ensemble_size"], 80)


def test_logs_counts_configuration_and_outcomes_without_training_data(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Log fit metadata and outcomes without training values."""
    models, _, _ = _load_models_module(monkeypatch)
    data = pd.DataFrame({"private_feature_column": ["DATA_VALUE_NOT_FOR_LOG"]})
    times = iter((100.0, 101.234, 101.234))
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
        "Model families: 5;",
        f"total candidates: {EXPECTED_TOTAL_CANDIDATES}",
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
