"""Check teacher selection, refit and read-only deployment export."""

# Semgrep requires assertions that also run under Python -O.
# ruff: file-ignore[pytest-unittest-assertion]

import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from types import SimpleNamespace
from typing import Any
from unittest import TestCase
from unittest.mock import call
from unittest.mock import Mock

import pandas as pd
import pytest

CHECK = TestCase()


@pytest.fixture(name="workflow_models")
def _workflow_models(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[ModuleType, Mock]:
    """Load the workflow with a stub AutoGluon constructor."""
    constructor = Mock()
    tabular = ModuleType("autogluon.tabular")
    tabular.__dict__["TabularPredictor"] = constructor
    configuration = ModuleType(
        "autogluon.tabular.configs.hyperparameter_configs"
    )
    configuration.__dict__["get_hyperparameter_config"] = Mock()
    monkeypatch.setitem(sys.modules, "autogluon.tabular", tabular)
    monkeypatch.setitem(
        sys.modules,
        "autogluon.tabular.configs.hyperparameter_configs",
        configuration,
    )
    path = Path(__file__).resolve().parents[2] / "model0" / "models.py"
    spec = importlib.util.spec_from_file_location("workflow_models", path)
    if spec is None or spec.loader is None:
        pytest.fail("Unable to load model0/models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, constructor


WEIGHTED = "WeightedEnsemble_L2"
FULL_MODELS = {
    "base_a": "base_a_FULL",
    "base_b": "base_b_refit_FULL",
    WEIGHTED: "WeightedEnsemble_L2_FULL",
}


def teacher_predictor(
    weights: dict[str, float] | None = None,
) -> SimpleNamespace:
    """Provide an L1 winner and a lower-scoring weighted ensemble."""
    weights = weights or {"base_b": 1.0}
    leaderboard = pd.DataFrame(
        {
            "model": ["base_a", "base_b", WEIGHTED, "failed_base"],
            "score_val": [0.97, 0.68, 0.75, 0.99],
            "stack_level": [1, 1, 2, 1],
            "can_infer": [True, True, True, False],
        }
    )

    def model_info(name: str) -> dict[str, Any]:
        if name in {WEIGHTED, FULL_MODELS[WEIGHTED]}:
            return {
                "model_type": "WeightedEnsembleModel",
                "bagged_info": {
                    "child_model_type": "GreedyWeightedEnsembleModel",
                    "num_child_models": 1,
                },
                "children_info": {"S1F1": {"model_weights": weights}},
                "stacker_info": {"base_model_names": list(weights)},
            }
        return {
            "bagged_info": {
                "child_model_type": "TabMModel",
                "num_child_models": 8,
            }
        }

    def parents(name: str) -> list[str]:
        if name == FULL_MODELS[WEIGHTED]:
            return [FULL_MODELS[n] for n in weights]
        return []

    return SimpleNamespace(
        model_best="base_a",
        leaderboard=Mock(return_value=leaderboard),
        model_names=Mock(return_value=list(FULL_MODELS.values())),
        model_info=model_info,
        _trainer=SimpleNamespace(get_base_model_names=parents),
        refit_full=Mock(return_value=FULL_MODELS.copy()),
        predict_proba_multi=Mock(),
        set_model_best=Mock(),
        model_failures=Mock(return_value=pd.DataFrame()),
    )


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        ({"base_b": 1.0}, {"base_b_refit_FULL": 1.0}),
        (
            {"base_a": 0.25, "base_b": 0.75},
            {"base_a_FULL": 0.25, "base_b_refit_FULL": 0.75},
        ),
    ],
)
def test_weighted_teacher_records_full_weights(
    workflow_models: tuple[ModuleType, Mock],
    monkeypatch: pytest.MonkeyPatch,
    weights: dict[str, float],
    expected: dict[str, float],
) -> None:
    """Keep weighted FULL even with only one member."""
    module, _ = workflow_models
    predictor = teacher_predictor(weights)
    monkeypatch.setattr(module, "run_autogluon", Mock(return_value=predictor))
    result = module.train_teachers(
        object(),
        {},
        {"num_cpus": 2, "num_gpus": 1},
        42,
    )
    CHECK.assertEqual(result["teacher_model"], FULL_MODELS[WEIGHTED])
    predictor.predict_proba_multi.assert_not_called()

    CHECK.assertEqual(result["winner_original"], WEIGHTED)
    best, ensemble = result["records"]
    CHECK.assertEqual(ensemble["model_weights"], expected)
    CHECK.assertEqual(best["role"], "teacher_l1")
    CHECK.assertEqual(best["model"], "base_a_FULL")
    CHECK.assertEqual(best["refit_action"], "copy_first_fold")
    CHECK.assertEqual(ensemble["role"], "teacher_l2")
    CHECK.assertEqual(ensemble["model"], FULL_MODELS[WEIGHTED])
    CHECK.assertCountEqual(ensemble["base_models"], expected.keys())
    predictor.set_model_best.assert_called_once_with(
        FULL_MODELS[WEIGHTED], save_trainer=True
    )


@pytest.mark.parametrize(
    "failure",
    ["missing", "unusable", "no_mapping", "refit_error", "unusable_full"],
)
def test_weighted_failure_never_falls_back_to_l1(
    workflow_models: tuple[ModuleType, Mock],
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """Reject an unavailable L2 even if the best L1 can infer."""
    module, _ = workflow_models
    predictor = teacher_predictor()
    leaderboard = predictor.leaderboard.return_value
    weighted = leaderboard["model"] == WEIGHTED
    if failure == "missing":
        predictor.leaderboard.return_value = leaderboard.loc[~weighted]
    elif failure == "unusable":
        leaderboard.loc[weighted, "can_infer"] = False
    elif failure == "no_mapping":
        del predictor.refit_full.return_value[WEIGHTED]
    elif failure == "refit_error":
        predictor.refit_full.side_effect = RuntimeError("Refit failed")
    else:
        predictor.model_names.return_value.remove(FULL_MODELS[WEIGHTED])
    monkeypatch.setattr(module, "run_autogluon", Mock(return_value=predictor))
    with pytest.raises(RuntimeError):
        module.train_teachers(object(), {}, {"num_cpus": 2, "num_gpus": 1}, 42)
    predictor.set_model_best.assert_not_called()


def test_refit_marks_a_failed_comparison_without_losing_teacher(
    workflow_models: tuple[ModuleType, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep a valid teacher when the L1 comparison loses its refit."""
    module, _ = workflow_models
    predictor = teacher_predictor()
    del predictor.refit_full.return_value["base_a"]
    monkeypatch.setattr(module, "run_autogluon", Mock(return_value=predictor))
    result = module.train_teachers(
        object(),
        {},
        {"num_cpus": 2, "num_gpus": 1},
        42,
    )
    CHECK.assertEqual(result["teacher_model"], FULL_MODELS[WEIGHTED])
    CHECK.assertEqual(result["records"][0]["status"], "failed")
    CHECK.assertTrue(result["records"][0]["error"])


def test_teacher_entry_shares_resolved_resources(
    workflow_models: tuple[ModuleType, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolve automatic resources once for fit and refit."""
    module, _ = workflow_models
    predictor = teacher_predictor()
    fit = Mock(return_value=predictor)
    resolve = Mock(wraps=module.resolve_fit_resources)
    cpu_count = Mock(return_value=77)
    cuda = SimpleNamespace(
        is_available=lambda: True, device_count=Mock(return_value=4)
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(module, "_detect_num_cpus", cpu_count)
    monkeypatch.setattr(module, "_detect_memory_bytes", lambda: 699 * 1024**3)
    monkeypatch.setattr(module, "resolve_fit_resources", resolve)
    monkeypatch.setattr(module, "run_autogluon", fit)
    options = {
        "num_bag_folds": 10,
        "num_cpus": -1,
        "num_gpus": -1,
        "memory_limit": -1,
    }

    module.train_teachers(object(), {}, options, 42)

    resolve.assert_called_once_with(options)
    cpu_count.assert_called_once_with()
    cuda.device_count.assert_called_once_with()
    resources = fit.call_args.args[2]
    CHECK.assertEqual(
        resources,
        {
            "num_bag_folds": 10,
            "num_cpus": 77,
            "num_gpus": 4,
            "memory_limit": 454.35,
        },
    )
    predictor.refit_full.assert_called_once_with(
        model=["base_a", WEIGHTED],
        set_best_to_refit_full=False,
        num_cpus=resources["num_cpus"],
        num_gpus=resources["num_gpus"],
        fit_strategy="sequential",
    )


@pytest.mark.parametrize(
    ("requested", "selected"),
    [("base_FULL", "base_FULL"), ("best", "original")],
)
def test_export_keeps_source_default_and_reloads_deployment(
    workflow_models: tuple[ModuleType, Mock],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    requested: str,
    selected: str,
) -> None:
    """Reload the pruned copy with the requested default model."""
    module, constructor = workflow_models
    predictor = SimpleNamespace(model_best="original", set_model_best=Mock())
    target = tmp_path / "deployment"
    copied = Mock(path=str(target), model_best="original")
    predictor.clone = Mock(return_value=copied)
    loaded = SimpleNamespace(model_best=selected)
    constructor.load.return_value = loaded
    clock = iter([10.0, 12.0])
    monkeypatch.setattr(module, "perf_counter", lambda: next(clock))
    result = module.export_model(predictor, requested, target)
    CHECK.assertIs(result["predictor"], loaded)
    CHECK.assertEqual(result["load_seconds"], pytest.approx(2.0))
    predictor.clone.assert_called_once_with(
        path=str(target), return_clone=True
    )
    CHECK.assertEqual(
        copied.method_calls,
        [
            call.set_model_best(selected, save_trainer=True),
            call.delete_models(models_to_keep=selected, dry_run=False),
            call.save_space(),
        ],
    )
    CHECK.assertEqual(predictor.model_best, "original")
    predictor.set_model_best.assert_not_called()
    constructor.load.assert_called_once_with(str(target))
