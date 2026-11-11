"""Freeze teacher/student contracts before implementation."""

from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from types import SimpleNamespace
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
    path = Path(__file__).resolve().parents[1] / "model0" / "models.py"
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


def student_predictor(*, missing_cat=False, failure=None):
    kinds = {
        "nn_student": "TabularNeuralNetTorchModel",
        "gbm_student": "LGBModel",
        "cat_student": "CatBoostModel",
        "student_ensemble": "WeightedEnsembleModel",
    }
    names = [
        name for name in kinds if not (missing_cat and name == "cat_student")
    ]
    return SimpleNamespace(
        model_best="teacher_FULL",
        distill=Mock(return_value=names, side_effect=failure),
        model_info=Mock(side_effect=lambda name: {"model_type": kinds[name]}),
        model_failures=Mock(
            return_value=pd.DataFrame(
                [{"model": "CatBoost_DSTL", "exc_str": "numpy ABI mismatch"}]
            )
        ),
        set_model_best=Mock(),
        refit_full=Mock(side_effect=AssertionError("Never refit a student")),
    )


def student_data():
    return {
        "train": pd.DataFrame({"A00": [0.1, 0.2], "label": ["a", "b"]}),
        "validation": pd.DataFrame({"A00": [0.3], "label": ["a"]}),
    }


@pytest.mark.parametrize("missing_cat", [False, True])
def test_distillation_uses_three_families_and_explicit_spatial_validation(
    workflow_models, missing_cat
):
    module, _ = workflow_models
    predictor = student_predictor(missing_cat=missing_cat)
    datasets = student_data()
    originals = {key: value.copy(deep=True) for key, value in datasets.items()}
    records = module.distill_students(
        predictor,
        datasets,
        {"num_cpus": 15, "num_gpus": 1, "time_limit": None},
        42,
    )
    options = predictor.distill.call_args.kwargs
    assert options["train_data"] is datasets["train"]
    assert options["tuning_data"] is datasets["validation"]
    assert options["teacher_preds"] == "soft"
    assert options["augment_method"] is None
    parameters = options["hyperparameters"]
    assert set(parameters) == {"NN_TORCH", "GBM", "CAT"}
    for family in parameters:
        assert parameters[family]["ag_args_fit"]["num_cpus"] == 15
        assert parameters[family]["ag_args_fit"]["num_gpus"] == (
            1 if family == "NN_TORCH" else 0
        )
    assert [row["role"] for row in records] == [
        "student_nn_torch",
        "student_gbm",
        "student_cat",
    ]
    assert records[-1]["status"] == ("failed" if missing_cat else "ready")
    assert all(row["model"] != "student_ensemble" for row in records)
    if missing_cat:
        assert "numpy ABI mismatch" in records[-1]["error"]
    predictor.refit_full.assert_not_called()
    predictor.set_model_best.assert_called_with(
        "teacher_FULL", save_trainer=True
    )
    for key, value in originals.items():
        pd.testing.assert_frame_equal(datasets[key], value)


def test_distillation_exception_returns_all_failed_records(workflow_models):
    module, _ = workflow_models
    predictor = student_predictor(
        failure=RuntimeError("native distill failed")
    )
    records = module.distill_students(
        predictor, student_data(), {"num_cpus": 2, "num_gpus": 0}, 7
    )
    assert len(records) == 3
    assert all(row["status"] == "failed" for row in records)
    assert all("native distill failed" in row["error"] for row in records)
    predictor.set_model_best.assert_called_with(
        "teacher_FULL", save_trainer=True
    )


def test_workflow_orders_fit_refit_and_distill_without_test_data(
    workflow_models, monkeypatch
):
    module, _ = workflow_models
    predictor = teacher_predictor("ensemble")
    events = []
    datasets = student_data()
    datasets["train"]["group"] = [0, 1]
    datasets["test"] = pd.DataFrame({"label": ["secret_test"]})

    def fit(data, predictor_kwargs, fit_kwargs, random_state):
        events.append("fit")
        assert data is datasets["train"]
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

    def distill(actual_predictor, student_datasets, resources, random_state):
        events.append("distill")
        assert actual_predictor is predictor
        assert set(student_datasets) == {"train", "validation"}
        assert "group" not in student_datasets["train"]
        assert student_datasets["validation"] is datasets["validation"]
        assert resources["num_gpus"] == 1 and random_state == 42
        return [{"role": "student_cat", "status": "failed", "error": "ABI"}]

    monkeypatch.setattr(module, "run_autogluon", fit)
    monkeypatch.setattr(module, "refit_teachers", refit)
    monkeypatch.setattr(module, "distill_students", distill)
    result = module.train_candidates(
        datasets,
        {"groups": "group"},
        {"num_bag_folds": 2, "num_cpus": 2, "num_gpus": 1},
        42,
    )
    assert events == ["fit", "refit", "distill"]
    assert result["predictor"] is predictor
    assert result["teacher_model"] == "ensemble_FULL"
    assert len(result["records"]) == 2 and result["complete"] is False


def test_export_pins_target_before_clone_and_reloads(
    workflow_models, monkeypatch, tmp_path
):
    module, constructor = workflow_models
    predictor = SimpleNamespace()
    events = []
    target = tmp_path / "deployment"
    loaded = SimpleNamespace(model_best="base_FULL")

    def set_best(name, *, save_trainer):
        events.append("set")
        assert name == "base_FULL" and save_trainer

    def clone(*, path, model):
        assert events == ["set"]
        events.append("clone")
        assert Path(path) == target and model == "base_FULL"
        return str(target)

    predictor.set_model_best = set_best
    predictor.clone_for_deployment = clone
    constructor.load.return_value = loaded
    clock = iter([10.0, 12.0])
    monkeypatch.setattr(module, "perf_counter", lambda: next(clock))
    result = module.export_model(predictor, "base_FULL", target)
    assert result["predictor"] is loaded
    assert result["load_seconds"] == 2.0
    assert events == ["set", "clone"]
    constructor.load.assert_called_once_with(str(target))
