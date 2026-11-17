"""Check teacher selection, refit and read-only deployment export."""

from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from types import SimpleNamespace
from unittest.mock import call
from unittest.mock import Mock

import pandas as pd
import pytest


@pytest.fixture
def workflow_models(monkeypatch):
    constructor = Mock()
    tabular = ModuleType("autogluon.tabular")
    tabular.TabularPredictor = constructor
    configuration = ModuleType(
        "autogluon.tabular.configs.hyperparameter_configs"
    )
    configuration.get_hyperparameter_config = Mock()
    monkeypatch.setitem(sys.modules, "autogluon.tabular", tabular)
    monkeypatch.setitem(
        sys.modules,
        "autogluon.tabular.configs.hyperparameter_configs",
        configuration,
    )
    path = Path(__file__).resolve().parents[2] / "model0" / "models.py"
    spec = importlib.util.spec_from_file_location("workflow_models", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, constructor


def teacher_predictor(winner):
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
    workflow_models, winner, expected
):
    module, _ = workflow_models
    predictor = teacher_predictor(winner)
    selection = module.select_teachers(predictor)
    assert selection["winner"] == winner
    assert [item["original_model"] for item in selection["selected"]] == (
        expected
    )
    assert selection["selected"][0]["role"] == "teacher_l1"
    assert selection["selected"][0]["original_score_val"] == 0.72
    if winner == "ensemble":
        assert selection["selected"][1]["role"] == "teacher_l2"
    predictor.leaderboard.assert_called_once_with()


def test_selection_uses_native_winner_on_ties(workflow_models):
    module, _ = workflow_models
    predictor = teacher_predictor("base_a")
    predictor.leaderboard.return_value.loc[2, "score_val"] = 0.72
    assert module.select_teachers(predictor)["winner"] == "base_a"


def test_refit_names_include_best_l1_even_when_not_in_ensemble(
    workflow_models,
):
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
    assert arguments["model"] == ["base_a", "ensemble"]
    assert arguments["set_best_to_refit_full"] is False
    assert arguments["num_cpus"] == 15 and arguments["num_gpus"] == 1
    assert result["teacher_model"] == "ensemble_refitted"
    assert [row["model"] for row in result["records"]] == [
        "base_a_refitted",
        "ensemble_refitted",
    ]
    assert all(row["status"] == "ready" for row in result["records"])
    assert result["refit_map"] == mapping
    assert selection == before


def test_refit_does_not_invent_full_name_when_native_mapping_is_missing(
    workflow_models,
):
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
    workflow_models,
):
    module, _ = workflow_models
    predictor = teacher_predictor("ensemble")
    predictor.refit_full.return_value = {"ensemble": "ensemble_FULL"}
    result = module.refit_teachers(
        predictor,
        module.select_teachers(predictor),
        {"num_cpus": 2, "num_gpus": 0},
    )
    assert result["teacher_model"] == "ensemble_FULL"
    assert result["records"][0]["status"] == "failed"
    assert result["records"][0]["error"]


def test_teacher_entry_fits_refits_and_persists_selected_teacher(
    workflow_models, monkeypatch
):
    module, _ = workflow_models
    predictor = teacher_predictor("ensemble")
    events = []
    train_data = pd.DataFrame(
        {"A00": [0.1, 0.2], "label": ["a", "b"], "group": [0, 1]}
    )

    def fit(data, predictor_kwargs, fit_kwargs, random_state):
        events.append("fit")
        assert data is train_data
        assert predictor_kwargs["groups"] == "group"
        assert fit_kwargs["num_bag_folds"] == 2 and random_state == 42
        return predictor

    def refit(actual_predictor, selection, resources):
        events.append("refit")
        assert (
            actual_predictor is predictor and selection["winner"] == "ensemble"
        )
        assert resources["num_gpus"] == 1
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
    assert events == ["fit", "refit"]
    assert result["predictor"] is predictor
    assert result["teacher_model"] == "ensemble_FULL"
    assert result["records"] == [{"role": "teacher_l2", "status": "ready"}]
    assert result["refit_map"] == {"ensemble": "ensemble_FULL"}
    assert "complete" not in result
    predictor.set_model_best.assert_called_once_with(
        "ensemble_FULL", save_trainer=True
    )


@pytest.mark.parametrize(
    ("requested", "selected"),
    [("base_FULL", "base_FULL"), ("best", "original")],
)
def test_export_keeps_source_default_and_reloads_deployment(
    workflow_models, monkeypatch, tmp_path, *, requested, selected
):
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
    assert result["predictor"] is loaded
    assert result["load_seconds"] == 2.0
    predictor.clone.assert_called_once_with(
        path=str(target), return_clone=True
    )
    assert copied.method_calls == [
        call.set_model_best(selected, save_trainer=True),
        call.delete_models(models_to_keep=selected, dry_run=False),
        call.save_space(),
    ]
    assert predictor.model_best == "original"
    predictor.set_model_best.assert_not_called()
    constructor.load.assert_called_once_with(str(target))
