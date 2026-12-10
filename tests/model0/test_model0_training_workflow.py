"""Check teacher selection, refit and read-only deployment export."""

# Semgrep requires assertions that also run under Python -O.
# ruff: file-ignore[pytest-unittest-assertion]

from copy import deepcopy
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


def teacher_predictor(winner: str) -> SimpleNamespace:
    """Build a predictor with L1, L2 and failed leaderboard rows."""
    scores = [0.72, 0.68, 0.75 if winner == "ensemble" else 0.71, 0.99]
    leaderboard = pd.DataFrame(
        {
            "model": ["base_a", "base_b", "ensemble", "failed_base"],
            "score_val": scores,
            "stack_level": [1, 1, 2, 1],
            "can_infer": [True, True, True, False],
        }
    )
    return SimpleNamespace(
        model_best=winner,
        leaderboard=Mock(return_value=leaderboard),
        model_info=Mock(
            return_value={"model_type": "LGBModel", "num_samples": 50}
        ),
        refit_full=Mock(),
        set_model_best=Mock(),
        model_failures=Mock(return_value=pd.DataFrame()),
    )


@pytest.mark.parametrize(
    ("winner", "expected"),
    [("base_a", ["base_a"]), ("ensemble", ["base_a", "ensemble"])],
)
def test_selection_keeps_l1_only_or_ensemble_plus_best_l1(
    workflow_models: tuple[ModuleType, Mock], winner: str, expected: list[str]
) -> None:
    """Select the winner and its required L1 comparison."""
    module, _ = workflow_models
    predictor = teacher_predictor(winner)
    selection = module.select_teachers(predictor)
    CHECK.assertEqual(selection["winner"], winner)
    CHECK.assertEqual(
        [item["original_model"] for item in selection["selected"]], expected
    )
    CHECK.assertEqual(selection["selected"][0]["role"], "teacher_l1")
    CHECK.assertEqual(
        selection["selected"][0]["original_score_val"], pytest.approx(0.72)
    )
    if winner == "ensemble":
        CHECK.assertEqual(selection["selected"][1]["role"], "teacher_l2")
    predictor.leaderboard.assert_called_once_with()


def test_selection_uses_native_winner_on_ties(
    workflow_models: tuple[ModuleType, Mock],
) -> None:
    """Keep the predictor's winner when validation scores tie."""
    module, _ = workflow_models
    predictor = teacher_predictor("base_a")
    predictor.leaderboard.return_value.loc[2, "score_val"] = 0.72
    CHECK.assertEqual(module.select_teachers(predictor)["winner"], "base_a")


def test_refit_names_include_best_l1_even_when_not_in_ensemble(
    workflow_models: tuple[ModuleType, Mock],
) -> None:
    """Refit the best L1 alongside the ensemble winner."""
    module, _ = workflow_models
    predictor = teacher_predictor("ensemble")
    mapping = {
        "base_a": "base_a_refitted",
        "base_b": "base_b_refitted",
        "ensemble": "ensemble_refitted",
    }
    predictor.refit_full.return_value = mapping
    selection = module.select_teachers(predictor)
    before = deepcopy(selection)
    resources = {"num_cpus": 15, "num_gpus": 1, "time_limit": None}
    result = module.refit_teachers(predictor, selection, resources)
    arguments = predictor.refit_full.call_args.kwargs
    CHECK.assertEqual(arguments["model"], ["base_a", "ensemble"])
    CHECK.assertIs(arguments["set_best_to_refit_full"], False)
    CHECK.assertEqual(arguments["num_cpus"], 15)
    CHECK.assertEqual(arguments["num_gpus"], 1)
    CHECK.assertEqual(result["teacher_model"], "ensemble_refitted")
    CHECK.assertEqual(
        [row["model"] for row in result["records"]],
        [
            "base_a_refitted",
            "ensemble_refitted",
        ],
    )
    CHECK.assertTrue(
        all(row["status"] == "ready" for row in result["records"])
    )
    CHECK.assertEqual(result["refit_map"], mapping)
    CHECK.assertEqual(selection, before)


def test_refit_does_not_invent_full_name_when_native_mapping_is_missing(
    workflow_models: tuple[ModuleType, Mock],
) -> None:
    """Fail when the native refit omits the winner."""
    module, _ = workflow_models
    predictor = teacher_predictor("ensemble")
    predictor.refit_full.return_value = {"base_a": "base_a_FULL"}
    with pytest.raises(RuntimeError, match="ensemble"):
        module.refit_teachers(
            predictor,
            module.select_teachers(predictor),
            {"num_cpus": 2, "num_gpus": 0},
        )


def test_refit_marks_a_failed_comparison_without_losing_teacher(
    workflow_models: tuple[ModuleType, Mock],
) -> None:
    """Keep the teacher when refit omits the L1 comparison."""
    module, _ = workflow_models
    predictor = teacher_predictor("ensemble")
    predictor.refit_full.return_value = {"ensemble": "ensemble_FULL"}
    result = module.refit_teachers(
        predictor,
        module.select_teachers(predictor),
        {"num_cpus": 2, "num_gpus": 0},
    )
    CHECK.assertEqual(result["teacher_model"], "ensemble_FULL")
    CHECK.assertEqual(result["records"][0]["status"], "failed")
    CHECK.assertTrue(result["records"][0]["error"])


def test_teacher_entry_fits_refits_and_persists_selected_teacher(
    workflow_models: tuple[ModuleType, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fit, refit and persist the selected teacher in that order."""
    module, _ = workflow_models
    predictor = teacher_predictor("ensemble")
    events = []
    train_data = pd.DataFrame(
        {"A00": [0.1, 0.2], "label": ["a", "b"], "group": [0, 1]}
    )

    def fit(
        data: pd.DataFrame,
        predictor_kwargs: dict[str, Any],
        fit_kwargs: dict[str, Any],
        random_state: int,
    ) -> SimpleNamespace:
        events.append("fit")
        CHECK.assertIs(data, train_data)
        CHECK.assertEqual(predictor_kwargs["groups"], "group")
        CHECK.assertEqual(fit_kwargs["num_bag_folds"], 2)
        CHECK.assertEqual(random_state, 42)
        return predictor

    def refit(
        actual_predictor: SimpleNamespace,
        selection: dict[str, Any],
        resources: dict[str, Any],
    ) -> dict[str, Any]:
        events.append("refit")
        CHECK.assertIs(actual_predictor, predictor)
        CHECK.assertEqual(selection["winner"], "ensemble")
        CHECK.assertEqual(resources["num_gpus"], 1)
        return {
            "teacher_model": "ensemble_FULL",
            "refit_map": {"ensemble": "ensemble_FULL"},
            "records": [{"role": "teacher_l2", "status": "ready"}],
        }

    monkeypatch.setattr(module, "run_autogluon", fit)
    monkeypatch.setattr(module, "refit_teachers", refit)
    result = module.train_teachers(
        train_data,
        {"groups": "group"},
        {"num_bag_folds": 2, "num_cpus": 2, "num_gpus": 1},
        42,
    )
    CHECK.assertEqual(events, ["fit", "refit"])
    CHECK.assertIs(result["predictor"], predictor)
    CHECK.assertEqual(result["teacher_model"], "ensemble_FULL")
    CHECK.assertEqual(
        result["records"], [{"role": "teacher_l2", "status": "ready"}]
    )
    CHECK.assertEqual(result["refit_map"], {"ensemble": "ensemble_FULL"})
    CHECK.assertNotIn("complete", result)
    predictor.set_model_best.assert_called_once_with(
        "ensemble_FULL", save_trainer=True
    )


def test_teacher_entry_shares_resolved_resources(
    workflow_models: tuple[ModuleType, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolve automatic resources once for fit and refit."""
    module, _ = workflow_models
    predictor = teacher_predictor("base_a")
    predictor.refit_full.return_value = {"base_a": "base_a_FULL"}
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
        model=["base_a"],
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
