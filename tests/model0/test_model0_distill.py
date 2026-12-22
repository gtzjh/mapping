"""Test student handoff and independent module dependencies."""

import ast
import importlib.util
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace
from typing import Any, get_type_hints
from unittest.mock import Mock

import pandas as pd
import pytest

MODEL_ROOT = Path(__file__).resolve().parents[2] / "model0"
DistillFixture = tuple[ModuleType, Mock]
StudentParameters = dict[str, dict[str, Any]]


def _check(condition: bool, message: str) -> None:
    if not condition:
        pytest.fail(message)


def _check_student_parameters(
    parameters: StudentParameters, cpus: int, seed: int, nn_gpu: int
) -> None:
    _check(
        parameters
        == {
            "NN_TORCH": {
                "seed_value": seed,
                "ag_args_fit": {"num_cpus": cpus, "num_gpus": nn_gpu},
            }
        },
        "Distill only the default NN with the supplied resource limits",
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


def student_predictor(*, missing_nn: bool = False) -> SimpleNamespace:
    """Return only the names created during distillation."""
    names = [] if missing_nn else ["nn_student"]
    leaderboard = pd.DataFrame(
        [("teacher_FULL", 1.0, True), ("nn_student", 0.7, True)],
        columns=["model", "score_val", "can_infer"],
    )
    return SimpleNamespace(
        model_best="teacher_FULL",
        eval_metric=SimpleNamespace(name="f1_macro"),
        distill=Mock(return_value=names),
        leaderboard=Mock(return_value=leaderboard),
        model_info=Mock(
            return_value={"model_type": "TabularNeuralNetTorchModel"}
        ),
        model_failures=Mock(
            return_value=pd.DataFrame(
                [
                    {
                        "model": "NeuralNetTorch_DSTL",
                        "exc_str": "planned NN failure",
                    }
                ]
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


@pytest.mark.parametrize("missing_nn", [False, True])
def test_distillation_loads_directory_and_preserves_student_protocol(
    distill_module: DistillFixture, tmp_path: Path, missing_nn: bool
) -> None:
    """Distill once and select students by validation."""
    module, constructor = distill_module
    predictor = student_predictor(missing_nn=missing_nn)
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
        [row["role"] for row in records] == ["student_nn_torch"],
        "Only the NN student is returned",
    )
    _check(
        records[0]["status"] == ("failed" if missing_nn else "ready"),
        "Record whether the NN student was trained",
    )
    _check(
        records[0]["model"] == (None if missing_nn else "nn_student"),
        "NN student",
    )
    _check(
        all(row["source_dir"] == str(tmp_path.resolve()) for row in records),
        "Preserve the source directory on each record",
    )
    _check(
        all(row["teacher_model"] == "teacher_FULL" for row in records),
        "Preserve the teacher name on each record",
    )
    if missing_nn:
        _check(
            "planned NN failure" in records[-1]["error"],
            "Include the failure reason on the NeuralNetTorch record",
        )
    predictor.refit_full.assert_not_called()
    predictor.set_model_best.assert_called_with(
        "teacher_FULL", save_trainer=True
    )
    for actual, original in zip((train, validation), originals, strict=True):
        pd.testing.assert_frame_equal(actual, original)


@pytest.mark.parametrize(("num_gpus", "expected_nn_gpus"), [(0, 0), (9, 1)])
def test_student_configuration_caps_gpu_budget(
    distill_module: DistillFixture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    num_gpus: int,
    expected_nn_gpus: int,
) -> None:
    """Apply seed and resource limits to the default NN."""
    module, constructor = distill_module
    constructor.load.return_value = student_predictor()
    monkeypatch.setattr(module, "RANDOM_STATE", 17)
    monkeypatch.setattr(module, "DISTILL_TIME_LIMIT", 12)
    module.distill_students(
        tmp_path, *student_data(), num_cpus=3, num_gpus=num_gpus
    )
    options = constructor.load.return_value.distill.call_args.kwargs
    _check(options["time_limit"] == 12, "Pass the configured time limit")
    parameters = options["hyperparameters"]
    _check_student_parameters(parameters, 3, 17, expected_nn_gpus)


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
