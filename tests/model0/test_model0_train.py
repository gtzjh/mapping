"""Test the renamed training entry and frozen deployment contracts."""

from collections.abc import Iterator
from copy import deepcopy
from datetime import datetime
import hashlib
import importlib.util
import json
import logging
from pathlib import Path
import shutil
import sys
from types import ModuleType
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch

MAIN_PATH = Path(__file__).resolve().parents[2] / "model0" / "train.py"
CSV_NAMES = (
    "metrics",
    "predictions",
    "per_class_metrics",
    "confusion_matrix",
    "top_confusion_pairs",
)


def arguments(**overrides):
    values = {
        "RANDOM_STATE": "42",
        "TARGET_LEVEL": "genus",
        "EXCLUDE_TAXON": ["Excluded"],
        "TARGET_TAXON": ["a", "b"],
        "YEAR": "[[2020,2021]]",
        "MODEL_GROUPS": '["tree"]',
        "BOUNDING_BOX": '{"lon_min":-10,"lon_max":40}',
        "MAX_COORDINATE_UNCERTAINTY_IN_METERS": "10",
        "MINIMUM_CLASS_RECORDS": "3",
        "STRICT_LIFEFORM_FILTER": "true",
        "SPATIAL_GRID_SIZE": "10000",
        "SPATIAL_CRS": "3035",
        "SPATIAL_BUFFER_DISTANCE": "100",
        "TRAIN_FOLD_COUNT": "6",
        "NUM_CPUS": "15",
        "NUM_GPUS": "1",
        "MEMORY_LIMIT": "250",
        "TIME_LIMIT": "null",
        "EVAL_METRIC": "f1_macro",
        "MODEL_ROOT": "output/predictors",
    }
    return [
        token
        for key, value in (values | overrides).items()
        for token in (
            f"--{key.lower().replace('_', '-')}",
            *(value if isinstance(value, list) else [value]),
        )
    ]


@pytest.fixture(autouse=True)
def restore_loggers() -> Iterator[None]:
    targets = [logging.getLogger(), logging.getLogger("autogluon")]
    states = [
        (item.handlers[:], item.level, item.propagate) for item in targets
    ]
    for item in targets:
        item.handlers = []
    yield
    for item, (handlers, level, propagate) in zip(
        targets, states, strict=True
    ):
        for handler in item.handlers:
            if handler not in handlers:
                handler.close()
        item.handlers = handlers
        item.setLevel(level)
        item.propagate = propagate


@pytest.fixture
def train_module(monkeypatch):
    exports = {
        "model0.data_clean": {"clean_data": Mock()},
        "model0.data_loader": {"load_multiclass_dataset": Mock()},
        "model0.models": {
            "train_teachers": Mock(),
            "export_model": Mock(),
        },
        "model0.distill": {"distill_students": Mock()},
        "autogluon.tabular": {"TabularPredictor": Mock()},
        "model0.evaluator": {"evaluate": Mock()},
    }
    for name, members in exports.items():
        dependency = ModuleType(name)
        vars(dependency).update(members)
        monkeypatch.setitem(sys.modules, name, dependency)
    spec = importlib.util.spec_from_file_location("train_contract", MAIN_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def spatial_frames(group_column, fold_count=6):
    row_count = fold_count * 2
    train = pd.DataFrame(
        {
            "A00": np.arange(row_count, dtype=float),
            "label": ["a", "b"] * fold_count,
            group_column: np.repeat(np.arange(fold_count), 2),
        },
        index=np.arange(101, 101 + row_count),
    )
    test = pd.DataFrame(
        {"A00": [20.0, 21.0], "label": ["a", "b"]}, index=[201, 202]
    )
    return {"train": train, "test": test}


def test_parser_preserves_literal_values_and_does_not_mutate(train_module):
    supplied = arguments(
        YEAR="[[2024],[2020,2022,2020],[2024]]",
        MODEL_GROUPS='["tree",["shrub","herb"]]',
        TARGET_TAXON=["", " a ", "NA", "a", "a"],
        MODEL_ROOT="output with spaces",
    )
    before = supplied.copy()
    parsed = train_module.parse_args(supplied)
    assert parsed["YEAR"] == [[2024], [2020, 2022, 2020], [2024]]
    assert parsed["MODEL_GROUPS"] == ["tree", ["shrub", "herb"]]
    assert parsed["TARGET_TAXON"] == ["", " a ", "NA", "a", "a"]
    assert parsed["MODEL_ROOT"] == Path("output with spaces")
    assert parsed["TIME_LIMIT"] is None and parsed["TRAIN_FOLD_COUNT"] == 6
    assert len(parsed) == 20 and supplied == before


def test_parser_keeps_native_parsing_without_range_checks(train_module):
    parsed = train_module.parse_args(
        arguments(
            NUM_CPUS="0",
            NUM_GPUS="0",
            TRAIN_FOLD_COUNT="1",
            RANDOM_STATE="-1",
            SPATIAL_GRID_SIZE="-1",
            TIME_LIMIT="0.5",
            TARGET_LEVEL="arbitrary",
        )
    )
    assert parsed["NUM_CPUS"] == parsed["NUM_GPUS"] == 0
    assert parsed["TRAIN_FOLD_COUNT"] == 1 and parsed["RANDOM_STATE"] == -1
    assert parsed["SPATIAL_GRID_SIZE"] == -1 and parsed["TIME_LIMIT"] == 0.5


def test_parser_requires_every_flag_and_ignores_environment(
    train_module, monkeypatch
):
    supplied = arguments()
    starts = [i for i, token in enumerate(supplied) if token.startswith("--")]
    for start, stop in zip(starts, [*starts[1:], len(supplied)], strict=True):
        monkeypatch.setenv(
            f"MODEL0_{supplied[start][2:].upper().replace('-', '_')}", "999"
        )
        with pytest.raises(SystemExit) as caught:
            train_module.parse_args(supplied[:start] + supplied[stop:])
        assert caught.value.code == 2


@pytest.mark.parametrize(
    "suffix",
    [
        ["--unknown", "1"],
        ["--num-c", "1"],
        ["--num-cpus", "bad"],
        ["--year", "[bad-json"],
        ["--strict-lifeform-filter", "False"],
        ["--time-limit", "None"],
    ],
)
def test_parser_rejects_native_syntax_errors(train_module, suffix):
    with pytest.raises(SystemExit) as caught:
        train_module.parse_args(arguments() + suffix)
    assert caught.value.code == 2


def test_parser_last_flag_wins_and_can_read_argv(train_module, monkeypatch):
    supplied = arguments() + ["--year", "[[2024]]", "--target-taxon"]
    monkeypatch.setattr(sys, "argv", [str(MAIN_PATH), *supplied])
    parsed = train_module.parse_args()
    assert parsed["YEAR"] == [[2024]] and parsed["TARGET_TAXON"] == []


def test_main_preserves_task_order_and_duplicates(train_module, monkeypatch):
    config = train_module.parse_args(
        arguments(
            YEAR="[[2024],[2020,2022],[2024]]", MODEL_GROUPS='["tree","herb"]'
        )
    )
    calls = Mock()
    monkeypatch.setattr(train_module, "parse_args", Mock(return_value=config))
    monkeypatch.setattr(train_module, "run_logged_task", calls)
    train_module.main()
    expected = [
        (config, years, group)
        for years in config["YEAR"]
        for group in config["MODEL_GROUPS"]
    ]
    assert [call.args for call in calls.call_args_list] == expected


@pytest.mark.parametrize("fold_count", [6, 11])
def test_split_reserves_one_fold_without_touching_test(
    train_module, fold_count
):
    frames = spatial_frames(train_module.TRAIN_GROUP_COL, fold_count)
    original = {name: frame.copy(deep=True) for name, frame in frames.items()}
    split = train_module.split_teacher_data(
        frames, train_module.TRAIN_GROUP_COL
    )
    validation_ids = [99 + fold_count * 2, 100 + fold_count * 2]
    assert split["validation_fold"] == fold_count - 1
    assert split["train"][train_module.TRAIN_GROUP_COL].nunique() == (
        fold_count - 1
    )
    assert split["validation"].index.tolist() == validation_ids
    assert train_module.TRAIN_GROUP_COL not in split["validation"]
    pd.testing.assert_frame_equal(split["test"], frames["test"])
    assert not set(split["train"].index) & set(split["validation"].index)
    manifest = split["manifest"].set_index("id")
    assert manifest.index.is_unique and len(manifest) == fold_count * 2 + 2
    assert set(manifest.loc[validation_ids, "split"]) == {"student_validation"}
    assert set(manifest.loc[[201, 202], "split"]) == {"test"}
    assert set(manifest.loc[101 : validation_ids[0] - 1, "split"]) == {
        "teacher_train"
    }
    for name, frame in original.items():
        pd.testing.assert_frame_equal(frames[name], frame)


def test_split_reserves_highest_existing_id_without_reassigning(train_module):
    frames = spatial_frames(train_module.TRAIN_GROUP_COL)
    frames["train"][train_module.TRAIN_GROUP_COL] += 10
    split = train_module.split_teacher_data(
        frames, train_module.TRAIN_GROUP_COL
    )
    assert split["validation_fold"] == 15
    assert split["train"][train_module.TRAIN_GROUP_COL].unique().tolist() == (
        [10, 11, 12, 13, 14]
    )


def test_split_rejects_insufficient_class_coverage_after_holdout(train_module):
    frames = spatial_frames(train_module.TRAIN_GROUP_COL)
    frames["train"]["label"] = "a"
    frames["train"].loc[[101, 111], "label"] = "b"
    with pytest.raises(ValueError, match="fold|coverage"):
        train_module.split_teacher_data(frames, train_module.TRAIN_GROUP_COL)


def test_split_rejects_overlap_and_missing_training_classes(train_module):
    frames = spatial_frames(train_module.TRAIN_GROUP_COL)
    frames["test"].index = [101, 202]
    with pytest.raises(ValueError, match="overlap|disjoint"):
        train_module.split_teacher_data(frames, train_module.TRAIN_GROUP_COL)
    frames = spatial_frames(train_module.TRAIN_GROUP_COL)
    frames["train"].loc[[111, 112], "label"] = "unseen"
    with pytest.raises(ValueError, match="class|label|coverage"):
        train_module.split_teacher_data(frames, train_module.TRAIN_GROUP_COL)


def fake_probabilities(data, *, as_multiclass=True, model=None):
    assert as_multiclass
    assert model is None or isinstance(model, str)
    return pd.DataFrame(
        [[0.6, 0.4]] * len(data), columns=["a", "b"], index=data.index
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("outcome", ["success", "mismatch", "exception"])
def test_deployment_check_isolates_random_state(
    train_module, tmp_path, device, outcome
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    calls = []

    def predict(data, *, as_multiclass, model=None):
        assert as_multiclass and "label" not in data
        assert model is None or isinstance(model, str)
        values = torch.rand((len(data), 2), device=device).cpu().numpy()
        calls.append(values.copy())
        if len(calls) == 2:
            if outcome == "exception":
                raise RuntimeError("prediction failed")
            if outcome == "mismatch":
                values += 0.01
        return pd.DataFrame(values, index=data.index, columns=["a", "b"])

    _, _, predictor, _ = setup_run(train_module)
    predictor.predict_proba = predict
    original_export = train_module.export_model.side_effect

    def export(source, name, path):
        result = original_export(source, name, path)
        result["predictor"].predict_proba = predict
        return result

    train_module.export_model.side_effect = export
    cuda_before = torch.cuda.get_rng_state_all()
    cpu_before = torch.get_rng_state().clone()
    train_module.run_task(
        train_module.parse_args(arguments()), [2020, 2021], "tree", tmp_path
    )
    report = pd.read_csv(
        tmp_path / "model_comparison.csv", keep_default_na=False
    ).set_index("role")
    assert report.loc["teacher_l1", "status"] == (
        "success" if outcome == "success" else "failed"
    )
    if outcome == "mismatch":
        assert "AssertionError" in report.loc["teacher_l1", "error"]
    if outcome == "exception":
        assert "prediction failed" in report.loc["teacher_l1", "error"]
    np.testing.assert_array_equal(calls[0], calls[1])
    assert torch.equal(cpu_before, torch.get_rng_state())
    for before, after in zip(
        cuda_before, torch.cuda.get_rng_state_all(), strict=True
    ):
        assert torch.equal(before, after)


def candidate_records(winner, *, failed_cat=False):
    records = [
        {"role": "teacher_l1", "original_model": "base", "model": "base_FULL"}
    ]
    if winner == "ensemble_FULL":
        records.append(
            {
                "role": "teacher_l2",
                "original_model": "ensemble",
                "model": winner,
            }
        )
    records.extend(
        {
            "role": f"student_{family}",
            "original_model": family,
            "model": family,
        }
        for family in ("nn_torch", "gbm", "cat")
    )
    for record in records:
        record.update(status="ready", error="", teacher_model=winner)
    if failed_cat:
        records[-1].update(
            status="failed", model=None, error="CatBoost unavailable"
        )
    return records


def mock_evaluation(*, predictor, data, context, output_dir):
    deployment_path = output_dir.parent.parent / "deploy" / output_dir.name
    assert not (deployment_path / "supported_years.json").exists()
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in CSV_NAMES:
        (output_dir / f"{context['split_name']}_{name}.csv").write_text(
            "value\n1\n", encoding="utf-8"
        )
    assert context["year_values"].index.equals(data.index)
    assert predictor.class_labels == ["a", "b"]
    return {
        "sample_count": len(data),
        "accuracy": 0.5,
        "macro_f1": 0.4,
        "macro_precision": 0.4,
        "macro_recall": 0.5,
        "macro_ap": 0.6,
        "prediction_seconds": 1.0,
        "rows_per_second": float(len(data)),
    }


def setup_run(module, *, winner="ensemble_FULL", failed_cat=False):
    frames = spatial_frames(module.TRAIN_GROUP_COL)
    all_rows = pd.concat([frames["train"], frames["test"]])
    cleaned = all_rows.assign(year=[2020, 2021] * 7)
    module.clean_data.return_value = cleaned
    module.load_multiclass_dataset.return_value = frames
    predictor = SimpleNamespace(
        model_best=winner,
        class_labels=["a", "b"],
        predict_proba=Mock(side_effect=fake_probabilities),
        set_model_best=Mock(),
        clone=Mock(),
        events=[],
    )
    predictor.student_source = SimpleNamespace(
        model_best=winner,
        class_labels=["a", "b"],
        predict_proba=Mock(side_effect=fake_probabilities),
        set_model_best=Mock(),
    )
    configure_training(module, predictor)
    configure_distillation(module, predictor, failed_cat)
    deployed_predictors = []

    def export(source, name, path):
        assert source is (
            predictor.student_source
            if not name.endswith("FULL")
            else predictor
        )
        path.mkdir(parents=True, exist_ok=False)
        (path / "model.bin").write_bytes(b"model")
        shutil.copyfile(
            Path(source.path) / "supported_years.json",
            path / "supported_years.json",
        )
        loaded = SimpleNamespace(
            model_best=name,
            class_labels=["a", "b"],
            predict_proba=fake_probabilities,
        )
        deployed_predictors.append(loaded)
        return {"predictor": loaded, "load_seconds": 0.25}

    module.export_model.side_effect = export
    module.evaluate.side_effect = mock_evaluation
    return frames, cleaned, predictor, deployed_predictors


def file_state(directory):
    return {
        path.relative_to(directory).as_posix(): (
            hashlib.sha256(path.read_bytes()).hexdigest(),
            path.stat().st_mtime_ns,
        )
        for path in directory.rglob("*")
        if path.is_file()
    }


def configure_training(module, predictor):
    def train(train_data, predictor_kwargs, fit_kwargs, random_state):
        assert "label" in train_data and fit_kwargs["num_bag_folds"] == 5
        assert random_state == 42
        source = Path(predictor_kwargs["path"]).resolve()
        source.mkdir(parents=True)
        (source / "teacher.bin").write_bytes(b"frozen teacher")
        predictor.path = str(source)
        predictor.events.append("train")
        return {
            "predictor": predictor,
            "teacher_model": predictor.model_best,
            "winner_original": "ensemble"
            if predictor.model_best == "ensemble_FULL"
            else "base",
            "refit_map": {"base": "base_FULL"},
            "records": [
                row
                for row in candidate_records(predictor.model_best)
                if row["role"].startswith("teacher_")
            ],
        }

    def clone(*, path):
        source = Path(predictor.path)
        assert json.loads((source / "supported_years.json").read_text()) == [
            2020,
            2021,
        ]
        predictor.events.append("clone")
        predictor.frozen_state = file_state(source)
        return str(shutil.copytree(source, path))

    module.train_teachers.side_effect = train
    predictor.clone.side_effect = clone


def configure_distillation(module, predictor, failed_cat):
    def distill(teacher_dir, train_data, validation_data):
        directory = Path(teacher_dir).resolve()
        assert (directory / "teacher.bin").is_file()
        assert "_spatial_fold_xyzxyzxyz" not in train_data
        assert set(train_data.index) == set(range(101, 111))
        assert set(validation_data.index) == {111, 112}
        predictor.events.append("distill")
        predictor.student_source.path = str(directory)
        (directory / "students.bin").write_bytes(b"students in clone only")
        return [
            {**row, "source_dir": str(directory)}
            for row in candidate_records(
                predictor.model_best, failed_cat=failed_cat
            )
            if row["role"].startswith("student_")
        ]

    def load(path):
        return (
            predictor
            if Path(path).name == "autogluon"
            else predictor.student_source
        )

    module.distill_students.side_effect = distill
    module.TabularPredictor.load.side_effect = load


@pytest.mark.parametrize("winner", ["base_FULL", "ensemble_FULL"])
def test_run_task_exports_and_tests_each_required_candidate(
    train_module, tmp_path, winner
):
    frames, _, predictor, deployed_predictors = setup_run(
        train_module, winner=winner
    )
    config = train_module.parse_args(arguments())
    before = deepcopy(config)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    train_module.run_task(config, [2020, 2021], "tree", run_dir)
    train_module.clean_data.assert_called_once_with(
        target_level="genus",
        year=[2020, 2021],
        bounding_box={"lon_min": -10, "lon_max": 40},
        lifeform="tree",
        exclude_taxa=["Excluded"],
        rules={
            "max_coordinate_uncertainty_in_meters": 10,
            "minimum_records": 3,
            "strict_lifeform_filter": True,
        },
    )
    train_data, predictor_kwargs, fit_kwargs = (
        train_module.train_teachers.call_args.args[:3]
    )
    assert set(train_data.index) == set(range(101, 111))
    assert "sample_weight" not in predictor_kwargs
    assert fit_kwargs["num_bag_folds"] == 5
    assert (
        train_module.load_multiclass_dataset.call_args.kwargs[
            "train_fold_count"
        ]
        == 6
    )
    count = 4 if winner == "base_FULL" else 5
    comparisons = pd.read_csv(run_dir / "model_comparison.csv")
    assert len(comparisons) == count
    assert set(comparisons["status"]) == {"success"}
    assert set(comparisons["sample_count"]) == {2}
    assert set(comparisons["prediction_seconds"]) == {1.0}
    assert_complete_manifest(run_dir, count, winner)
    assert train_module.evaluate.call_count == count
    assert len(deployed_predictors) == count
    assert_evaluation_calls(
        train_module, deployed_predictors, predictor, frames["test"]
    )
    for row in comparisons.to_dict("records"):
        assert (
            run_dir / "results" / row["role"] / "test_metrics.csv"
        ).exists()
        assert json.loads(
            (
                run_dir / "deploy" / row["role"] / "supported_years.json"
            ).read_text()
        ) == [2020, 2021]
    assert (run_dir / "split_manifest.csv").is_file()
    assert_source_isolation(train_module, predictor, run_dir, comparisons)
    assert config == before


def assert_source_isolation(module, predictor, run_dir, comparisons):
    predictor.set_model_best.assert_not_called()
    predictor.student_source.set_model_best.assert_not_called()
    assert predictor.events == ["train", "clone", "distill"]
    assert file_state(run_dir / "autogluon") == predictor.frozen_state
    assert module.TabularPredictor.load.call_count == 2
    assert {
        str(Path(call.args[0]).resolve())
        for call in module.TabularPredictor.load.call_args_list
    } == {
        str((run_dir / "autogluon").resolve()),
        str((run_dir / "distillation").resolve()),
    }
    assert all(
        Path(row["source_dir"]).name
        == (
            "autogluon"
            if row["role"].startswith("teacher_")
            else "distillation"
        )
        for row in comparisons.to_dict("records")
    )


def assert_evaluation_calls(module, deployed_predictors, source, data):
    for call, deployed in zip(
        module.evaluate.call_args_list,
        deployed_predictors,
        strict=True,
    ):
        assert call.kwargs["predictor"] is deployed
        assert deployed is not source
        assert call.kwargs["context"]["split_name"] == "test"
        pd.testing.assert_frame_equal(call.kwargs["data"], data)


def assert_complete_manifest(run_dir, count, winner):
    manifest = json.loads((run_dir / "deployment_manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["teacher_model"] == winner
    assert manifest["default_model"] == winner
    assert len(manifest["models"]) == count


def test_failed_student_is_reported_and_not_exported(
    train_module, tmp_path, caplog
):
    caplog.set_level(logging.INFO)
    setup_run(train_module, failed_cat=True)
    run_dir = tmp_path / "partial"
    run_dir.mkdir()
    train_module.run_task(
        train_module.parse_args(arguments()), [2020, 2021], "tree", run_dir
    )
    report = pd.read_csv(
        run_dir / "model_comparison.csv", keep_default_na=False
    )
    failed = report.loc[report["role"] == "student_cat"].iloc[0]
    assert failed["status"] == "failed" and "CatBoost" in failed["error"]
    assert not (run_dir / "deploy" / "student_cat").exists()
    manifest = json.loads((run_dir / "deployment_manifest.json").read_text())
    assert manifest["status"] == "partial"
    assert train_module.export_model.call_count == 4
    assert "Run completed:" not in caplog.text


def test_deployment_prediction_mismatch_is_not_published(
    train_module, tmp_path
):
    setup_run(train_module)
    original_export = train_module.export_model.side_effect

    def export(source, name, path):
        result = original_export(source, name, path)
        if name == "nn_torch":

            def different(data, *, as_multiclass=True):
                return fake_probabilities(data, as_multiclass=as_multiclass)[
                    ["b", "a"]
                ]

            result["predictor"].predict_proba = different
        return result

    train_module.export_model.side_effect = export
    train_module.run_task(
        train_module.parse_args(arguments()), [2020, 2021], "tree", tmp_path
    )
    report = pd.read_csv(tmp_path / "model_comparison.csv")
    assert (
        report.loc[report["role"] == "student_nn_torch", "status"].item()
        == "failed"
    )
    assert not (
        tmp_path / "deploy" / "student_nn_torch" / "supported_years.json"
    ).exists()


def test_export_failure_does_not_hide_other_results(train_module, tmp_path):
    setup_run(train_module)
    original_export = train_module.export_model.side_effect

    def export(source, name, path):
        if name == "nn_torch":
            path.mkdir(parents=True)
            (path / "supported_years.json").write_text("[1999]")
            raise OSError("deployment write failed")
        return original_export(source, name, path)

    train_module.export_model.side_effect = export
    run_dir = tmp_path / "partial"
    run_dir.mkdir()
    train_module.run_task(
        train_module.parse_args(arguments()), [2020, 2021], "tree", run_dir
    )
    report = pd.read_csv(
        run_dir / "model_comparison.csv", keep_default_na=False
    )
    assert len(report) == 5
    assert report.loc[
        report["role"] == "student_nn_torch", "status"
    ].item() == ("failed")
    assert (
        report.loc[report["role"] == "student_cat", "status"].item()
        == "success"
    )
    assert not (
        run_dir / "deploy" / "student_nn_torch" / "supported_years.json"
    ).exists()


def test_existing_deployment_directory_is_not_cleaned(train_module, tmp_path):
    setup_run(train_module)
    existing = tmp_path / "deploy" / "teacher_l1"
    existing.mkdir(parents=True)
    (existing / "supported_years.json").write_text("[1998]")
    before = file_state(existing)
    train_module.run_task(
        train_module.parse_args(arguments()), [2020, 2021], "tree", tmp_path
    )
    assert file_state(existing) == before
    report = pd.read_csv(tmp_path / "model_comparison.csv").set_index("role")
    assert report.loc["teacher_l1", "status"] == "failed"
    assert report.loc["student_cat", "status"] == "success"


@pytest.mark.parametrize(
    "failure_stage", ["years", "clone", "load", "distill"]
)
def test_stage_exception_marks_run_failed_without_deploying(
    train_module, monkeypatch, tmp_path, failure_stage
):
    _, _, predictor, _ = setup_run(train_module)
    failure = RuntimeError(f"planned {failure_stage} failure")
    if failure_stage == "years":
        monkeypatch.setattr(
            train_module, "write_supported_years", Mock(side_effect=failure)
        )
    elif failure_stage == "clone":
        predictor.clone.side_effect = failure
    elif failure_stage == "load":
        train_module.TabularPredictor.load.side_effect = failure
    else:
        train_module.distill_students.side_effect = failure
    config = train_module.parse_args(arguments(MODEL_ROOT=str(tmp_path)))
    train_module.run_logged_task(config, [2020, 2021], "tree")
    directories = list(tmp_path.iterdir())
    assert len(directories) == 1
    run_dir = directories[0]
    manifest = json.loads((run_dir / "deployment_manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert failure_stage in manifest["error"]
    assert failure_stage in (run_dir / "log").read_text()
    assert not (run_dir / "deploy").exists()
    assert not (run_dir / "model_comparison.csv").exists()
    train_module.export_model.assert_not_called()
    if failure_stage != "years":
        assert (run_dir / "autogluon" / "supported_years.json").is_file()


def test_clone_refuses_existing_directory_without_overwriting(
    train_module, tmp_path
):
    setup_run(train_module)
    clone_dir = tmp_path / "distillation"
    clone_dir.mkdir()
    (clone_dir / "existing.bin").write_bytes(b"preserve")
    before = file_state(clone_dir)
    with pytest.raises(FileExistsError):
        train_module.run_task(
            train_module.parse_args(arguments()),
            [2020, 2021],
            "tree",
            tmp_path,
        )
    assert file_state(clone_dir) == before
    train_module.distill_students.assert_not_called()
    train_module.export_model.assert_not_called()


def test_logged_failure_keeps_log_closes_handler_and_runs_next(
    train_module, monkeypatch, tmp_path
):
    config = train_module.parse_args(arguments(MODEL_ROOT=str(tmp_path)))
    paths = iter([tmp_path / "one", tmp_path / "two"])

    def directory(_root):
        path = next(paths)
        path.mkdir()
        return path

    handler_count = len(logging.getLogger().handlers)
    monkeypatch.setattr(train_module, "prepare_run_directory", directory)
    monkeypatch.setattr(
        train_module,
        "run_task",
        Mock(side_effect=[RuntimeError("planned"), None]),
    )
    train_module.run_logged_task(config, [2020], "tree")
    train_module.run_logged_task(config, [2020], "herb")
    assert "planned" in (tmp_path / "one" / "log").read_text()
    assert (tmp_path / "two" / "log").exists()
    assert len(logging.getLogger().handlers) == handler_count


def test_timestamp_collision_preserves_existing_files(
    train_module, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        train_module,
        "datetime",
        SimpleNamespace(now=lambda: datetime(2026, 11, 11, 12, 30)),
    )
    first = train_module.prepare_run_directory(tmp_path)
    sentinel = first / "existing"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        train_module.prepare_run_directory(tmp_path)
    assert sentinel.read_text() == "keep"


def test_supported_years_are_atomic_sorted_and_unique(train_module, tmp_path):
    train_module.write_supported_years(tmp_path, [np.int64(2022), 2020, 2022])
    assert json.loads((tmp_path / "supported_years.json").read_text()) == [
        2020,
        2022,
    ]
    assert not list(tmp_path.glob("*.tmp.json"))


@pytest.mark.parametrize(
    "years", [[], [True], [False], [2020.0], ["2020"], [None], [0], [-1]]
)
def test_supported_years_retain_existing_validation(
    train_module, tmp_path, years
):
    with pytest.raises((TypeError, ValueError)):
        train_module.write_supported_years(tmp_path, years)
    assert not list(tmp_path.iterdir())


def test_supported_years_preserve_old_file_on_publish_failure(
    train_module, monkeypatch, tmp_path
):
    final = tmp_path / "supported_years.json"
    final.write_text("[2018]", encoding="utf-8")
    monkeypatch.setattr(
        Path, "replace", Mock(side_effect=OSError("publish failed"))
    )
    with pytest.raises(OSError, match="publish failed"):
        train_module.write_supported_years(tmp_path, [2020])
    assert final.read_text() == "[2018]"
    assert not list(tmp_path.glob("*.tmp.json"))
