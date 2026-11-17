"""Test student handoff and independent module dependencies."""

import ast
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

MODEL_ROOT = Path(__file__).resolve().parents[2] / "model0"


def assert_student_parameters(parameters, cpus, seed, nn_gpu):
    assert set(parameters) == {"NN_TORCH", "GBM", "CAT"}
    for family, seed_key in (
        ("NN_TORCH", "seed_value"),
        ("GBM", "seed"),
        ("CAT", "random_seed"),
    ):
        assert parameters[family][seed_key] == seed
        assert parameters[family]["ag_args_fit"]["num_cpus"] == cpus
        assert parameters[family]["ag_args_fit"]["num_gpus"] == (
            nn_gpu if family == "NN_TORCH" else 0
        )


@pytest.fixture
def distill_module(monkeypatch):
    constructor = Mock()
    tabular = ModuleType("autogluon.tabular")
    tabular.TabularPredictor = constructor
    monkeypatch.setitem(sys.modules, "autogluon.tabular", tabular)
    path = MODEL_ROOT / "distill.py"
    spec = importlib.util.spec_from_file_location("distill_contract", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, constructor


@pytest.fixture
def all_student_module(distill_module, monkeypatch):
    module, _ = distill_module
    monkeypatch.setattr(
        module,
        "STUDENT_HYPERPARAMETERS",
        {"NN_TORCH": {}, "GBM": {}, "CAT": {}},
    )
    return distill_module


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
    return (
        pd.DataFrame({"A00": [0.1, 0.2], "label": ["a", "b"]}),
        pd.DataFrame({"A00": [0.3], "label": ["a"]}),
    )


@pytest.mark.parametrize("missing_cat", [False, True])
def test_distillation_loads_directory_and_preserves_student_protocol(
    all_student_module, tmp_path, missing_cat
):
    module, constructor = all_student_module
    predictor = student_predictor(missing_cat=missing_cat)
    constructor.load.return_value = predictor
    train, validation = student_data()
    originals = [frame.copy(deep=True) for frame in (train, validation)]
    records = module.distill_students(tmp_path, train, validation)
    constructor.load.assert_called_once()
    assert Path(constructor.load.call_args.args[0]) == tmp_path.resolve()
    options = predictor.distill.call_args.kwargs
    assert options["train_data"] is train
    assert options["tuning_data"] is validation
    assert options["teacher_preds"] == "soft"
    assert options["augment_method"] is None
    assert options["time_limit"] is None
    parameters = options["hyperparameters"]
    assert_student_parameters(parameters, 15, 42, 1)
    assert [row["role"] for row in records] == [
        "student_nn_torch",
        "student_gbm",
        "student_cat",
    ]
    assert records[-1]["status"] == ("failed" if missing_cat else "ready")
    assert all(row["model"] != "student_ensemble" for row in records)
    assert all(row["source_dir"] == str(tmp_path.resolve()) for row in records)
    assert all(row["teacher_model"] == "teacher_FULL" for row in records)
    if missing_cat:
        assert "numpy ABI mismatch" in records[-1]["error"]
    predictor.refit_full.assert_not_called()
    predictor.set_model_best.assert_called_with(
        "teacher_FULL", save_trainer=True
    )
    for actual, original in zip((train, validation), originals, strict=True):
        pd.testing.assert_frame_equal(actual, original)


def test_default_student_family_is_only_nn_torch(distill_module, tmp_path):
    module, constructor = distill_module
    constructor.load.return_value = student_predictor()
    assert module.STUDENT_HYPERPARAMETERS == {"NN_TORCH": {}}
    records = module.distill_students(tmp_path, *student_data())
    options = constructor.load.return_value.distill.call_args.kwargs
    assert set(options["hyperparameters"]) == {"NN_TORCH"}
    assert [row["role"] for row in records] == ["student_nn_torch"]
    assert records[0]["status"] == "ready"


def test_student_configuration_is_independent_and_not_mutated(
    distill_module, monkeypatch, tmp_path
):
    module, constructor = distill_module
    constructor.load.return_value = student_predictor()
    monkeypatch.setattr(module, "NUM_CPUS", 3)
    monkeypatch.setattr(module, "NUM_GPUS", 9)
    monkeypatch.setattr(module, "RANDOM_STATE", 17)
    monkeypatch.setattr(module, "DISTILL_TIME_LIMIT", 12)
    original = deepcopy(module.STUDENT_HYPERPARAMETERS)
    module.distill_students(tmp_path, *student_data())
    options = constructor.load.return_value.distill.call_args.kwargs
    assert options["time_limit"] == 12
    assert options["hyperparameters"]["NN_TORCH"]["seed_value"] == 17
    for family, parameters in options["hyperparameters"].items():
        assert parameters["ag_args_fit"] == {
            "num_cpus": 3,
            "num_gpus": 1 if family == "NN_TORCH" else 0,
        }
    assert module.STUDENT_HYPERPARAMETERS == original


@pytest.mark.parametrize("failure_stage", ["load", "distill", "model_info"])
def test_overall_distillation_failure_propagates_and_restores_teacher(
    distill_module, tmp_path, failure_stage
):
    module, constructor = distill_module
    predictor = student_predictor()
    constructor.load.return_value = predictor
    failure = RuntimeError(f"planned {failure_stage} failure")
    if failure_stage == "load":
        constructor.load.side_effect = failure
    else:
        getattr(predictor, failure_stage).side_effect = failure
    with pytest.raises(RuntimeError, match=failure_stage):
        module.distill_students(tmp_path, *student_data())
    if failure_stage == "load":
        predictor.set_model_best.assert_not_called()
    else:
        predictor.set_model_best.assert_called_with(
            "teacher_FULL", save_trainer=True
        )


def imported_modules(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        name
        for node in ast.walk(tree)
        for name in (
            [alias.name for alias in node.names]
            if isinstance(node, ast.Import)
            else [node.module or ""]
            if isinstance(node, ast.ImportFrom)
            else []
        )
    ]


def test_distill_has_no_project_imports_and_train_is_only_consumer():
    project_modules = {path.stem for path in MODEL_ROOT.glob("*.py")}
    project_modules.update({"model0", "utils", "predictor"})
    assert not (
        {
            name.split(".")[0]
            for name in imported_modules(MODEL_ROOT / "distill.py")
        }
        & project_modules
    )
    project_root = MODEL_ROOT.parent
    production_files = list(project_root.glob("*.py"))
    for directory in ("model0", "predictor", "datapreparation"):
        production_files.extend(
            path
            for path in (project_root / directory).rglob("*.py")
            if ".archive" not in path.parts
        )
    consumers = {
        path.relative_to(project_root).as_posix()
        for path in production_files
        if any(
            name in {"distill", "model0.distill"}
            for name in imported_modules(path)
        )
    }
    assert consumers == {"model0/train.py"}
