"""Check native CPU clone, distillation and read-only export."""

import hashlib
import importlib
import json
from pathlib import Path
from types import ModuleType
from typing import Any

from autogluon.tabular import TabularPredictor
import numpy as np
import pandas as pd
import pytest

GBM_PARAMETERS = {
    "num_boost_round": 12,
    "num_leaves": 7,
    "min_data_in_leaf": 5,
}


def native_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create disjoint train, validation, and test splits."""
    rng = np.random.default_rng(42)
    data = pd.DataFrame(
        rng.normal(size=(320, 4)), columns=[f"A{i:02d}" for i in range(4)]
    )
    scores = np.column_stack(
        [data["A00"], data["A01"], -data["A00"] - data["A01"]]
    )
    data["label"] = np.array(["a", "b", "c"])[scores.argmax(axis=1)]
    return data.iloc[:200].copy(), data.iloc[200:260].copy(), data.iloc[260:]


def snapshot(directory: Path) -> dict[str, tuple[str, int]]:
    """Record file hashes and modification times."""
    return {
        path.relative_to(directory).as_posix(): (
            hashlib.sha256(path.read_bytes()).hexdigest(),
            path.stat().st_mtime_ns,
        )
        for path in directory.rglob("*")
        if path.is_file()
    }


def fit_teacher(
    predictor_type: type[TabularPredictor],
    train_data: pd.DataFrame,
    directory: Path,
) -> tuple[TabularPredictor, str]:
    """Train a three-class teacher and make its refit the default."""
    predictor = predictor_type(
        label="label",
        problem_type="multiclass",
        path=str(directory),
        verbosity=0,
    ).fit(
        train_data=train_data,
        hyperparameters={"GBM": GBM_PARAMETERS.copy()},
        num_cpus=2,
        num_gpus=0,
        fit_weighted_ensemble=False,
        calibrate_decision_threshold=False,
    )
    original = predictor.model_best
    mapping = predictor.refit_full(model=original, num_cpus=2, num_gpus=0)
    predictor.set_model_best(mapping[original], save_trainer=True)
    (directory / "supported_years.json").write_text(
        json.dumps([2020, 2021]), encoding="utf-8"
    )
    return predictor, original


def configure_cpu_students(
    module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Limit the native test to two short CPU GBM trials."""
    monkeypatch.setattr(module, "NUM_CPUS", 2)
    monkeypatch.setattr(module, "NUM_GPUS", 0)
    monkeypatch.setattr(module, "STUDENT_TRIALS_PER_FAMILY", 2)
    monkeypatch.setattr(
        module, "STUDENT_HYPERPARAMETERS", {"GBM": GBM_PARAMETERS.copy()}
    )


def check_deployment(
    module: ModuleType,
    source: TabularPredictor,
    model_name: str,
    check_data: pd.DataFrame,
    *,
    output: Path,
) -> None:
    """Check default model isolation and export prediction parity."""
    default_before = source.model_best
    expected = source.predict_proba(check_data, model=model_name)
    package = module.export_model(source, model_name, output)
    np.testing.assert_equal(
        source.model_best, default_before, err_msg="Export changed the source"
    )
    deployed = package["predictor"]
    np.testing.assert_equal(
        deployed.model_best, model_name, err_msg="Wrong deployment default"
    )
    pd.testing.assert_frame_equal(
        expected,
        deployed.predict_proba(check_data),
        check_exact=False,
        rtol=1e-6,
        atol=1e-7,
    )
    reloaded = type(source).load(str(output))
    pd.testing.assert_frame_equal(
        expected,
        reloaded.predict_proba(check_data),
        check_exact=False,
        rtol=1e-6,
        atol=1e-7,
    )


def native_case(tmp_path: Path) -> dict[str, Any]:
    """Prepare a frozen teacher and its clone path."""
    tabular = importlib.import_module("autogluon.tabular")
    distill = importlib.import_module("model0.distill")
    models = importlib.import_module("model0.models")
    train, validation, test = native_data()
    teacher_dir = tmp_path / "autogluon"
    teacher, original_model = fit_teacher(
        tabular.TabularPredictor, train, teacher_dir
    )
    return {
        "api": tabular,
        "distill": distill,
        "models": models,
        "train": train,
        "validation": validation,
        "test": test,
        "teacher_dir": teacher_dir,
        "teacher": teacher,
        "original_model": original_model,
        "teacher_name": teacher.model_best,
        "frozen": snapshot(teacher_dir),
        "clone_dir": tmp_path / "distillation",
    }


def check_validation_winner(
    clone: TabularPredictor,
    teacher: TabularPredictor,
    validation: pd.DataFrame,
    winner: str,
) -> None:
    """Check student scores using the original validation metric."""
    existing = set(teacher.model_names())
    students = [
        model
        for model in clone.model_names()
        if model not in existing
        and clone.model_info(model)["model_type"] == "LGBModel"
    ]
    np.testing.assert_equal(
        len(students), 2, err_msg="Expected two GBM students"
    )
    leaderboard = clone.leaderboard(silent=True).set_index("model")
    np.testing.assert_equal(
        leaderboard.loc[students, "can_infer"].all(),
        True,
        err_msg="A candidate cannot infer",
    )
    scores = {
        model: clone.evaluate(validation, model=model, silent=True)[
            clone.eval_metric.name
        ]
        for model in students
    }
    np.testing.assert_equal(
        np.isfinite(list(scores.values())).all(),
        True,
        err_msg="A candidate has a non-finite validation score",
    )
    np.testing.assert_allclose(
        leaderboard.loc[students, "score_val"],
        list(scores.values()),
        rtol=1e-6,
        atol=1e-7,
    )
    np.testing.assert_equal(
        scores[winner], max(scores.values()), err_msg="Wrong validation winner"
    )


def test_native_cpu_clone_distill_reload_and_export_leave_teacher_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Deploy a distilled student and verify teacher isolation."""
    case = native_case(tmp_path)
    case["teacher"].clone(path=str(case["clone_dir"]))
    np.testing.assert_equal(
        snapshot(case["teacher_dir"]),
        case["frozen"],
        err_msg="Clone changed source",
    )
    configure_cpu_students(case["distill"], monkeypatch)
    records = case["distill"].distill_students(
        case["clone_dir"], case["train"], case["validation"]
    )
    np.testing.assert_equal(len(records), 1)
    np.testing.assert_equal(records[0]["status"], "ready")
    np.testing.assert_equal(
        records[0]["source_dir"],
        str(case["clone_dir"].resolve()),
        err_msg="Student did not record the clone as source",
    )
    np.testing.assert_equal(
        records[0]["teacher_model"],
        case["teacher_name"],
        err_msg="Student recorded the wrong teacher",
    )
    np.testing.assert_equal(
        snapshot(case["teacher_dir"]),
        case["frozen"],
        err_msg="Distillation changed the original teacher",
    )
    clone = case["api"].TabularPredictor.load(str(case["clone_dir"]))
    np.testing.assert_equal(
        clone.model_best, case["teacher_name"], err_msg="Wrong clone default"
    )
    if records[0]["model"] not in clone.model_names():
        pytest.fail("Student is missing from the reloaded clone")
    if records[0]["model"] in case["teacher"].model_names():
        pytest.fail("Student appears in the original teacher model list")
    check_validation_winner(
        clone, case["teacher"], case["validation"], records[0]["model"]
    )
    check_data = case["test"].drop(columns="label")
    check_deployment(
        case["models"],
        case["teacher"],
        case["original_model"],
        check_data,
        output=tmp_path / "teacher",
    )
    check_deployment(
        case["models"],
        clone,
        records[0]["model"],
        check_data,
        output=tmp_path / "student",
    )
    np.testing.assert_equal(
        snapshot(case["teacher_dir"]),
        case["frozen"],
        err_msg="Export changed source",
    )
    reloaded_teacher = case["api"].TabularPredictor.load(
        str(case["teacher_dir"])
    )
    np.testing.assert_equal(
        reloaded_teacher.model_best,
        case["teacher_name"],
        err_msg="Reloaded teacher has the wrong default",
    )


def refitted_pair_case(tmp_path: Path) -> dict[str, Any]:
    """Fit two distinct refits for testing a nondefault export."""
    tabular = importlib.import_module("autogluon.tabular")
    train, _, test = native_data()
    directory = tmp_path / "refitted-teachers"
    predictor = tabular.TabularPredictor(
        label="label",
        problem_type="multiclass",
        path=str(directory),
        verbosity=0,
    ).fit(
        train_data=train,
        hyperparameters={
            "GBM": [GBM_PARAMETERS.copy(), {**GBM_PARAMETERS, "num_leaves": 9}]
        },
        num_cpus=2,
        num_gpus=0,
        fit_weighted_ensemble=False,
        calibrate_decision_threshold=False,
    )
    mapping = predictor.refit_full(model="all", num_cpus=2, num_gpus=0)
    names = list(mapping.values())
    np.testing.assert_equal(
        len(names), 2, err_msg="Expected two teacher refits"
    )
    predictor.set_model_best(names[0], save_trainer=True)
    return {
        "source": predictor,
        "source_dir": directory,
        "target": names[1],
        "data": test.drop(columns="label"),
    }


def test_export_nondefault_refit_without_validation_prediction_time(
    tmp_path: Path,
) -> None:
    """Export a nondefault refit with missing validation metrics."""
    case = refitted_pair_case(tmp_path)
    models = importlib.import_module("model0.models")
    before = snapshot(case["source_dir"])
    if case["source"].model_best == case["target"]:
        pytest.fail("Export target should be a nondefault model")
    leaderboard = case["source"].leaderboard().set_index("model")
    np.testing.assert_equal(
        pd.isna(leaderboard.loc[case["target"], "score_val"]),
        True,
        err_msg="Target refit unexpectedly has a validation score",
    )
    np.testing.assert_equal(
        pd.isna(leaderboard.loc[case["target"], "pred_time_val"]),
        True,
        err_msg="Target refit unexpectedly has a validation prediction time",
    )
    output = tmp_path / "nondefault-deployment"
    package = models.export_model(case["source"], case["target"], output)
    np.testing.assert_equal(
        package["predictor"].model_best,
        case["target"],
        err_msg="Wrong deployment default for nondefault refit",
    )
    expected = case["source"].predict_proba(case["data"], model=case["target"])
    pd.testing.assert_frame_equal(
        expected,
        package["predictor"].predict_proba(case["data"]),
        check_exact=False,
        rtol=1e-6,
        atol=1e-7,
    )
    reloaded = type(case["source"]).load(str(output))
    pd.testing.assert_frame_equal(
        expected,
        reloaded.predict_proba(case["data"]),
        check_exact=False,
        rtol=1e-6,
        atol=1e-7,
    )
    np.testing.assert_equal(
        snapshot(case["source_dir"]),
        before,
        err_msg="Export changed source files",
    )
    if case["source"].model_best == case["target"]:
        pytest.fail(
            "Export changed the source default to the deployment target"
        )
