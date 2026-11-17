"""Check native CPU clone, distillation and read-only export."""

import hashlib
import importlib
import json

import numpy as np
import pandas as pd

GBM_PARAMETERS = {
    "num_boost_round": 12,
    "num_leaves": 7,
    "min_data_in_leaf": 5,
}


def native_data():
    rng = np.random.default_rng(42)
    data = pd.DataFrame(
        rng.normal(size=(320, 4)), columns=[f"A{i:02d}" for i in range(4)]
    )
    scores = np.column_stack(
        [data["A00"], data["A01"], -data["A00"] - data["A01"]]
    )
    data["label"] = np.array(["a", "b", "c"])[scores.argmax(axis=1)]
    return data.iloc[:200].copy(), data.iloc[200:260].copy(), data.iloc[260:]


def snapshot(directory):
    return {
        path.relative_to(directory).as_posix(): (
            hashlib.sha256(path.read_bytes()).hexdigest(),
            path.stat().st_mtime_ns,
        )
        for path in directory.rglob("*")
        if path.is_file()
    }


def fit_teacher(predictor_type, train_data, directory):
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


def configure_cpu_students(module, monkeypatch):
    monkeypatch.setattr(module, "NUM_CPUS", 2)
    monkeypatch.setattr(module, "NUM_GPUS", 0)
    monkeypatch.setattr(
        module, "STUDENT_HYPERPARAMETERS", {"GBM": GBM_PARAMETERS.copy()}
    )


def check_deployment(module, source, model_name, check_data, *, output):
    default_before = source.model_best
    expected = source.predict_proba(check_data, model=model_name)
    package = module.export_model(source, model_name, output)
    assert source.model_best == default_before
    deployed = package["predictor"]
    assert deployed.model_best == model_name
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


def native_case(tmp_path):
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


def test_native_cpu_clone_distill_reload_and_export_leave_teacher_unchanged(
    monkeypatch, tmp_path
):
    case = native_case(tmp_path)
    case["teacher"].clone(path=str(case["clone_dir"]))
    assert snapshot(case["teacher_dir"]) == case["frozen"]
    configure_cpu_students(case["distill"], monkeypatch)
    records = case["distill"].distill_students(
        case["clone_dir"], case["train"], case["validation"]
    )
    assert len(records) == 1 and records[0]["status"] == "ready"
    assert records[0]["source_dir"] == str(case["clone_dir"].resolve())
    assert records[0]["teacher_model"] == case["teacher_name"]
    assert snapshot(case["teacher_dir"]) == case["frozen"]
    clone = case["api"].TabularPredictor.load(str(case["clone_dir"]))
    assert clone.model_best == case["teacher_name"]
    assert records[0]["model"] in clone.model_names()
    assert records[0]["model"] not in case["teacher"].model_names()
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
    assert snapshot(case["teacher_dir"]) == case["frozen"]
    assert (
        case["api"].TabularPredictor.load(str(case["teacher_dir"])).model_best
        == case["teacher_name"]
    )


def refitted_pair_case(tmp_path):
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
    assert len(names) == 2
    predictor.set_model_best(names[0], save_trainer=True)
    return {
        "source": predictor,
        "source_dir": directory,
        "target": names[1],
        "data": test.drop(columns="label"),
    }


def test_export_nondefault_refit_without_validation_prediction_time(tmp_path):
    case = refitted_pair_case(tmp_path)
    models = importlib.import_module("model0.models")
    before = snapshot(case["source_dir"])
    assert case["source"].model_best != case["target"]
    leaderboard = case["source"].leaderboard().set_index("model")
    assert pd.isna(leaderboard.loc[case["target"], "score_val"])
    assert pd.isna(leaderboard.loc[case["target"], "pred_time_val"])
    output = tmp_path / "nondefault-deployment"
    package = models.export_model(case["source"], case["target"], output)
    assert package["predictor"].model_best == case["target"]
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
    assert snapshot(case["source_dir"]) == before
    assert case["source"].model_best != case["target"]
