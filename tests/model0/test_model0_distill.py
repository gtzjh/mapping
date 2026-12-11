"""Test student handoff and independent module dependencies."""

import ast
from copy import deepcopy
import importlib.util
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace
from typing import Any, get_type_hints
from unittest.mock import Mock

from autogluon.common.space import Categorical
from autogluon.common.space import Space
from autogluon.core.constants import MULTICLASS
from autogluon.core.constants import SOFTCLASS
from autogluon.tabular.models.catboost.hyperparameters import (
    searchspaces as cat_spaces,
)
from autogluon.tabular.models.lgb.hyperparameters import (
    searchspaces as gbm_spaces,
)
from autogluon.tabular.models.tabular_nn.hyperparameters import (
    searchspaces as nn_spaces,
)
import pandas as pd
import pytest

MODEL_ROOT = Path(__file__).resolve().parents[2] / "model0"
DistillFixture = tuple[ModuleType, Mock]
StudentParameters = dict[str, list[dict[str, Any]]]


def _check(condition: bool, message: str) -> None:
    if not condition:
        pytest.fail(message)


def _check_student_parameters(
    parameters: StudentParameters, cpus: int, seed: int, nn_gpu: int
) -> None:
    _check(set(parameters) == {"NN_TORCH", "GBM", "CAT"}, "Student families")
    for family, seed_key in (
        ("NN_TORCH", "seed_value"),
        ("GBM", "seed"),
        ("CAT", "random_seed"),
    ):
        for options in parameters[family]:
            _check(options[seed_key] == seed, f"Training seed for {family}")
            resources = {
                "num_cpus": cpus,
                "num_gpus": nn_gpu if family == "NN_TORCH" else 0,
            }
            _check(
                options["ag_args_fit"] == resources, f"Resources for {family}"
            )


@pytest.fixture(name="distill_module")
def _distill_module(monkeypatch: pytest.MonkeyPatch) -> DistillFixture:
    constructor = Mock()
    path = MODEL_ROOT / "distill.py"
    spec = importlib.util.spec_from_file_location("distill_contract", path)
    if spec is None or spec.loader is None:
        pytest.fail("Could not load model0/distill.py.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "TabularPredictor", constructor)
    return module, constructor


def student_predictor(*, missing_cat: bool = False) -> SimpleNamespace:
    """Build a predictor with a mix of candidate outcomes."""
    kinds = {
        "nn_student": "TabularNeuralNetTorchModel",
        "gbm_student": "LGBModel",
        "nn_best": "TabularNeuralNetTorchModel",
        "nn_tied": "TabularNeuralNetTorchModel",
        "nn_nan": "TabularNeuralNetTorchModel",
        "nn_cannot_infer": "TabularNeuralNetTorchModel",
        "cat_student": "CatBoostModel",
        "student_ensemble": "WeightedEnsembleModel",
        "teacher_FULL": "TabularNeuralNetTorchModel",
    }
    names = [
        name
        for name in kinds
        if name != "teacher_FULL"
        and not (missing_cat and name == "cat_student")
    ]
    leaderboard = pd.DataFrame(
        [
            ("teacher_FULL", 1.0, True),
            ("student_ensemble", 1.0, True),
            ("nn_cannot_infer", 0.9, False),
            ("nn_tied", 0.8, True),
            ("nn_best", 0.8, True),
            ("nn_student", 0.1, True),
            ("gbm_student", 0.0, True),
            ("cat_student", 0.4, True),
            ("nn_nan", float("nan"), True),
        ],
        columns=["model", "score_val", "can_infer"],
    )
    return SimpleNamespace(
        model_best="teacher_FULL",
        eval_metric=SimpleNamespace(name="f1_macro"),
        distill=Mock(return_value=names),
        leaderboard=Mock(return_value=leaderboard),
        model_info=Mock(side_effect=lambda name: {"model_type": kinds[name]}),
        model_failures=Mock(
            return_value=pd.DataFrame(
                [{"model": "CatBoost_DSTL", "exc_str": "numpy ABI mismatch"}]
            )
        ),
        set_model_best=Mock(),
        refit_full=Mock(side_effect=AssertionError("Never refit a student")),
    )


def student_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return separate training and validation frames."""
    return (
        pd.DataFrame({"A00": [0.1, 0.2], "label": ["a", "b"]}),
        pd.DataFrame({"A00": [0.3], "label": ["a"]}),
    )


@pytest.mark.parametrize("name", ["distill_students", "_student_parameters"])
def test_student_gpu_budget_is_annotated_as_integer(
    distill_module: DistillFixture, name: str
) -> None:
    """Declare whole GPU budgets in the student training functions."""
    module, _ = distill_module
    hints = get_type_hints(getattr(module, name))
    _check(hints.get("num_gpus") is int, f"{name} requires an int GPU budget")


@pytest.mark.parametrize("missing_cat", [False, True])
def test_distillation_loads_directory_and_preserves_student_protocol(
    distill_module: DistillFixture, tmp_path: Path, missing_cat: bool
) -> None:
    """Distill once and select students by validation."""
    module, constructor = distill_module
    predictor = student_predictor(missing_cat=missing_cat)
    constructor.load.return_value = predictor
    train, validation = student_data()
    originals = [frame.copy(deep=True) for frame in (train, validation)]
    records = module.distill_students(
        tmp_path, train, validation, num_cpus=15, num_gpus=1
    )
    constructor.load.assert_called_once()
    _check(
        Path(constructor.load.call_args.args[0]) == tmp_path.resolve(),
        "Load the supplied teacher directory",
    )
    predictor.distill.assert_called_once()
    predictor.leaderboard.assert_called_once_with(silent=True)
    options = predictor.distill.call_args.kwargs
    _check(options["train_data"] is train, "Pass the training frame")
    _check(options["tuning_data"] is validation, "Pass the validation frame")
    _check(options["teacher_preds"] == "soft", "Use soft teacher predictions")
    _check(options["augment_method"] is None, "Skip data augmentation")
    _check(options["time_limit"] is None, "Use the default time limit")
    parameters = options["hyperparameters"]
    _check_student_parameters(parameters, 15, 42, 1)
    _check(
        [row["role"] for row in records]
        == ["student_nn_torch", "student_gbm", "student_cat"],
        "Return one record per family in configuration order",
    )
    _check(
        records[-1]["status"] == ("failed" if missing_cat else "ready"),
        "Record whether CatBoost produced a candidate",
    )
    expected = [
        "nn_best",
        "gbm_student",
        None if missing_cat else "cat_student",
    ]
    _check([row["model"] for row in records] == expected, "Winning candidates")
    _check(
        all(row["source_dir"] == str(tmp_path.resolve()) for row in records),
        "Preserve the source directory on each record",
    )
    _check(
        all(row["teacher_model"] == "teacher_FULL" for row in records),
        "Preserve the teacher name on each record",
    )
    if missing_cat:
        _check(
            "numpy ABI mismatch" in records[-1]["error"],
            "Include the failure reason on the CatBoost record",
        )
    predictor.refit_full.assert_not_called()
    predictor.set_model_best.assert_called_with(
        "teacher_FULL", save_trainer=True
    )
    for actual, original in zip((train, validation), originals, strict=True):
        pd.testing.assert_frame_equal(actual, original)


def _submitted_parameters(
    distill_module: DistillFixture, directory: Path
) -> StudentParameters:
    module, constructor = distill_module
    predictor = student_predictor()
    constructor.load.return_value = predictor
    module.distill_students(
        directory, *student_data(), num_cpus=15, num_gpus=1
    )
    return predictor.distill.call_args.kwargs["hyperparameters"]


def _check_draw(candidate: dict[str, Any], space: dict[str, Space]) -> None:
    for key, value_space in space.items():
        value = candidate[key]
        if isinstance(value_space, Categorical):
            _check(value in value_space.data, f"Official categories for {key}")
        else:
            _check(
                value_space.lower <= value <= value_space.upper,
                f"Official range for {key}",
            )


def test_default_candidates_use_reproducible_autogluon_spaces(
    distill_module: DistillFixture, tmp_path: Path
) -> None:
    """Draw two reproducible candidates per built-in space."""
    parameters = _submitted_parameters(distill_module, tmp_path)
    _check(tuple(parameters) == ("NN_TORCH", "GBM", "CAT"), "Enabled families")
    _check(all(len(options) == 3 for options in parameters.values()), "Budget")
    _check(
        parameters == _submitted_parameters(distill_module, tmp_path),
        "Same seed reproduces all candidates",
    )

    spaces = {
        "NN_TORCH": nn_spaces.get_default_searchspace(MULTICLASS, "pytorch"),
        "GBM": gbm_spaces.get_default_searchspace(SOFTCLASS),
        "CAT": cat_spaces.get_default_searchspace(SOFTCLASS),
    }
    for family, options in parameters.items():
        _check(
            "learning_rate" not in options[0], f"Default baseline for {family}"
        )
        for number, candidate in enumerate(options[1:], start=1):
            _check(
                candidate["ag_args"]["name_suffix"] == f"_T{number:02d}",
                f"Candidate name for {family}",
            )
            _check_draw(candidate, spaces[family])


def test_single_candidate_budget_uses_fixed_values(
    distill_module: DistillFixture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Submit just the fixed baseline when budget is one."""
    module, _ = distill_module
    monkeypatch.setattr(module, "STUDENT_TRIALS_PER_FAMILY", 1, raising=False)
    seed_only = {"GBM": {"learning_rate": 0.123}}
    monkeypatch.setattr(module, "STUDENT_HYPERPARAMETERS", seed_only)
    expected = {
        "GBM": [
            {
                "learning_rate": 0.123,
                "seed": 42,
                "ag_args_fit": {"num_cpus": 15, "num_gpus": 0},
            }
        ]
    }
    _check(
        _submitted_parameters(distill_module, tmp_path) == expected,
        "One GBM with its fixed override and resources",
    )


def test_rejects_nonpositive_candidate_budget(
    distill_module: DistillFixture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reject a zero trial budget before training."""
    module, constructor = distill_module
    predictor = student_predictor()
    constructor.load.return_value = predictor
    monkeypatch.setattr(module, "STUDENT_TRIALS_PER_FAMILY", 0, raising=False)
    with pytest.raises(ValueError, match="STUDENT_TRIALS_PER_FAMILY"):
        module.distill_students(
            tmp_path, *student_data(), num_cpus=15, num_gpus=1
        )
    predictor.distill.assert_not_called()


def test_finite_search_space_keeps_available_candidates(
    distill_module: DistillFixture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Keep the baseline and draws after a finite space exhausts."""
    module, _ = distill_module
    monkeypatch.setattr(module, "STUDENT_TRIALS_PER_FAMILY", 4)
    monkeypatch.setattr(module, "STUDENT_HYPERPARAMETERS", {"GBM": {}})
    monkeypatch.setattr(
        module,
        "_student_searchspace",
        lambda _: {"num_leaves": Categorical(16, 32)},
    )
    candidates = _submitted_parameters(distill_module, tmp_path)["GBM"]
    _check(len(candidates) == 3, "One baseline and two unique draws")
    _check("num_leaves" not in candidates[0], "Unmodified baseline")
    _check(
        {candidate["num_leaves"] for candidate in candidates[1:]} == {16, 32},
        "All available categorical values",
    )


@pytest.mark.parametrize(("num_gpus", "expected_nn_gpus"), [(0, 0), (9, 1)])
def test_student_configuration_is_independent_and_not_mutated(
    distill_module: DistillFixture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    num_gpus: int,
    expected_nn_gpus: int,
) -> None:
    """Apply fixed overrides, seed and limits to each candidate copy."""
    module, constructor = distill_module
    constructor.load.return_value = student_predictor()
    monkeypatch.setattr(module, "RANDOM_STATE", 17)
    monkeypatch.setattr(module, "DISTILL_TIME_LIMIT", 12)
    module.STUDENT_HYPERPARAMETERS["NN_TORCH"]["learning_rate"] = 0.123
    original = deepcopy(module.STUDENT_HYPERPARAMETERS)
    module.distill_students(
        tmp_path, *student_data(), num_cpus=3, num_gpus=num_gpus
    )
    options = constructor.load.return_value.distill.call_args.kwargs
    _check(options["time_limit"] == 12, "Pass the configured time limit")
    parameters = options["hyperparameters"]
    _check_student_parameters(parameters, 3, 17, expected_nn_gpus)
    _check(
        [item["learning_rate"] for item in parameters["NN_TORCH"]]
        == [0.123] * 3,
        "Keep explicit learning rate overrides",
    )
    _check(
        original == module.STUDENT_HYPERPARAMETERS,
        "Preserve the original hyperparameter overrides",
    )


@pytest.mark.parametrize(
    "failure_stage", ["load", "distill", "leaderboard", "model_info"]
)
def test_overall_distillation_failure_propagates_and_restores_teacher(
    distill_module: DistillFixture, tmp_path: Path, failure_stage: str
) -> None:
    """Restore the teacher after distillation or selection errors."""
    module, constructor = distill_module
    predictor = student_predictor()
    constructor.load.return_value = predictor
    failure = RuntimeError(f"planned {failure_stage} failure")
    if failure_stage == "load":
        constructor.load.side_effect = failure
    else:
        getattr(predictor, failure_stage).side_effect = failure
    with pytest.raises(RuntimeError, match=failure_stage):
        module.distill_students(
            tmp_path, *student_data(), num_cpus=15, num_gpus=1
        )
    if failure_stage == "load":
        predictor.set_model_best.assert_not_called()
    else:
        predictor.set_model_best.assert_called_with(
            "teacher_FULL", save_trainer=True
        )


def imported_modules(path: Path) -> list[str]:
    """Read module names from imports in a Python source file."""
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


def test_distill_has_no_project_imports_and_train_is_only_consumer() -> None:
    """Check distillation imports and its sole consumer."""
    project_modules = {path.stem for path in MODEL_ROOT.glob("*.py")}
    project_modules.update({"model0", "utils", "predictor"})
    distill_imports = {
        name.split(".")[0]
        for name in imported_modules(MODEL_ROOT / "distill.py")
    }
    _check(
        not (distill_imports & project_modules),
        "Distillation imports no project modules",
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
    _check(consumers == {"model0/train.py"}, "Training is the sole consumer")
