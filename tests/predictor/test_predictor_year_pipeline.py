"""整图原子发布、内容身份和年度恢复测试."""

import datetime as dt
import json
from pathlib import Path
import re
import shutil
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from predictor import predict as pipeline
from predictor import processor
from predictor import writer

NAMES = tuple(f"A{i:02d}" for i in range(64))


LABELS = ["Populus", "background", "Alnus", "Fagus", "Betula"]


CODES = {"Populus": 1, "background": 0, "Alnus": 2, "Fagus": 3, "Betula": 4}


def source_contract():
    return {
        "feature_names": NAMES,
        "nodata": -128,
        "dtype": "int8",
        "valid_lulc": (2, 11),
    }


def native_model():
    def predict(data, *, as_multiclass=True):
        assert as_multiclass
        assert isinstance(data, pd.DataFrame)
        assert list(data.columns) == list(NAMES)
        assert data.to_numpy().dtype == np.float64
        scores = np.stack(
            [data.iloc[:, index].to_numpy() + index for index in range(5)],
            axis=1,
        )
        scores = np.exp(scores - scores.max(axis=1, keepdims=True))
        return pd.DataFrame(
            scores / scores.sum(axis=1, keepdims=True),
            index=data.index,
            columns=LABELS,
        )

    return SimpleNamespace(
        predict_proba=Mock(side_effect=predict), class_labels=LABELS
    )


def make_context(**options):
    return {
        "predictor": native_model(),
        "source_contract": source_contract(),
        "encoding_contract": {
            "dtype": "int16",
            "nodata": -32768,
            "scale": 10000,
        },
        "class_codes": CODES.copy(),
        "target_lulc": 2,
        "batch_size": 3,
        "base_seed": 42,
        "seed_protocol": "sha256-v1",
        "source_relative": "2024/32N/test.tif",
        "window_geometry": (0, 0, 7, 5),
        "window_index": 1,
        "options": {"raw_gpu": False, "post_gpu": False, **options},
    }


def make_window(kind="dense"):
    values = np.random.default_rng(91).integers(
        -127, 128, size=(65, 5, 7), dtype=np.int8
    )
    values[64] = 2
    if kind == "empty":
        values[64] = 11
    elif kind == "mixed":
        values[64, 0, :] = 11
        values[0, 1, 0] = -128
        values[:64, 1, 1] = 0
    return values


def annual_context(tmp_path):
    root = tmp_path / "inputs"
    tile = root / "2024/32N/tile.tif"
    tile.parent.mkdir(parents=True)
    with rasterio.open(
        tile,
        "w",
        driver="GTiff",
        width=7,
        height=5,
        count=65,
        dtype="int8",
        nodata=-128,
        crs="EPSG:32632",
        transform=from_origin(0, 100, 10, 10),
    ) as output:
        output.write(make_window())
        output.descriptions = (*NAMES, "LULC")
    model = tmp_path / "deploy"
    model.mkdir()
    (model / "model.pkl").write_bytes(b"model-one")
    context = {
        **make_context(),
        "input_root": root,
        "output_root": tmp_path / "outputs",
        "run_timestamp": "task/package/inference",
        "window_size": 3,
        "overwrite": True,
        "model_path": model,
        "model_group": "tree",
        "target_level": "genus",
        "task_dir": tmp_path / "task",
    }
    context["dataset_tags"] = writer.build_dataset_tags(
        CODES, model, "genus", "tree"
    )
    context["model_identity"] = pipeline.build_model_identity(model, context)
    return tile, context


def test_publication_is_closed_six_band_tiff_and_can_resume(tmp_path):
    tile, context = annual_context(tmp_path)
    state = tmp_path / "state/2024"
    first = pipeline.run_year(2024, [tile], context, state)
    assert first["counts"]["written"] == 1
    record = json.loads(
        (state / "completion.json").read_text(encoding="utf-8")
    )[str(tile)]
    with rasterio.open(record["output"]) as result:
        assert result.count == 6
        assert result.descriptions == tuple(
            f"probability_{label}" for label in CODES
        ) + ("predicted_class",)
        expected = result.read()
    calls = context["predictor"].predict_proba.call_count
    resumed = pipeline.run_year(2024, [tile], context, state)
    assert resumed["counts"]["resumed"] == 1
    assert context["predictor"].predict_proba.call_count == calls
    assert not list(Path(record["output"]).parent.glob("*.tmp.tif"))
    (state / "completion.json").unlink()
    repeated = pipeline.run_year(2024, [tile], context, state)
    assert repeated["counts"]["written"] == 1
    with rasterio.open(record["output"]) as result:
        np.testing.assert_array_equal(result.read(), expected)


def test_failure_preserves_old_output_and_does_not_complete(tmp_path):
    tile, context = annual_context(tmp_path)
    target = tmp_path / "old.tif"
    target.write_bytes(b"previous-complete-file")
    context["predictor"].predict_proba.side_effect = RuntimeError(
        "native failed"
    )
    record = {}
    with pytest.raises(RuntimeError, match="native failed"):
        pipeline.process_tile(tile, target, context, record=record)
    assert target.read_bytes() == b"previous-complete-file"
    assert record["status"] == "failed"
    assert not target.with_suffix(".tmp.tif").exists()


def test_empty_completion_has_no_tiff_and_is_reusable(tmp_path):
    tile, context = annual_context(tmp_path)
    with rasterio.open(tile, "r+") as source:
        source.write(make_window("empty"))
    state = tmp_path / "state/2024"
    first = pipeline.run_year(2024, [tile], context, state)
    second = pipeline.run_year(2024, [tile], context, state)
    assert first["counts"]["empty"] == second["counts"]["resumed"] == 1
    assert context["predictor"].predict_proba.call_count == 0


def test_package_and_configuration_identity_ignore_location(tmp_path):
    _tile, context = annual_context(tmp_path)
    model = context["model_path"]
    original = pipeline.build_model_identity(model, context)
    copied = tmp_path / "copied"
    shutil.copytree(model, copied)
    assert pipeline.build_model_identity(copied, context) == original
    changed = pipeline.build_model_identity(model, dict(context, batch_size=4))
    assert changed["package_id"] == original["package_id"]
    assert changed["inference_id"] != original["inference_id"]
    changed = pipeline.build_model_identity(
        model, dict(context, window_size=4)
    )
    assert changed["inference_id"] != original["inference_id"]
    (model / "model.pkl").write_bytes(b"model-two")
    assert (
        pipeline.build_model_identity(model, context)["package_id"]
        != original["package_id"]
    )


def test_mismatching_identity_or_missing_output_cannot_resume(tmp_path):
    output = tmp_path / "output.tif"
    output.write_bytes(b"complete")
    record = {
        "status": "written",
        "input_identity": {"path": "tile"},
        "model_identity": {"id": 1},
    }
    assert pipeline.completion_matches(
        record, {"path": "tile"}, {"id": 1}, output
    )
    assert not pipeline.completion_matches(
        record, {"path": "tile"}, {"id": 2}, output
    )
    output.unlink()
    assert not pipeline.completion_matches(
        record, {"path": "tile"}, {"id": 1}, output
    )


def test_cleanup_only_removes_owned_task(tmp_path):
    owned = tmp_path / ".tmp/predictor-20261112-task"
    owned.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(RuntimeError):
        pipeline.cleanup_task_directory(outside, tmp_path)
    pipeline.cleanup_task_directory(owned, tmp_path)
    assert outside.exists() and owned.parent.exists() and not owned.exists()


def test_fatal_cuda_classifier_does_not_treat_oom_as_context_corruption():
    assert processor.is_unrecoverable_cuda_error(
        RuntimeError("CUDA error: illegal memory access")
    )
    assert not processor.is_unrecoverable_cuda_error(
        RuntimeError("ordinary failure")
    )


def test_no_input_skips_loading_and_keeps_unrelated_temporary_files(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    model = tmp_path / "deploy"
    model.mkdir()
    (model / "supported_years.json").write_text("[2024]", encoding="utf-8")
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    unrelated = tmp_path / ".tmp/other-task"
    unrelated.mkdir(parents=True)
    config = pipeline.default_config()
    config.update(
        MODEL_PATH=model, INPUT_ROOT=inputs, OUTPUT_ROOT=tmp_path / "outputs"
    )
    load = Mock(side_effect=AssertionError("no model load"))
    monkeypatch.setattr(processor, "load_model", load)
    monkeypatch.setenv(
        "PREDICTOR_PROCESS_STARTED_MONOTONIC", "invalid-old-clock"
    )
    started = time.monotonic()
    report = pipeline.run(
        config,
        options={"raw_gpu": False, "post_gpu": False},
        diagnostics={"traceback_delay_seconds": 0},
    )
    assert report["no_input_tiles"] and report["status"] == "完成"
    assert started <= report["process_started_monotonic"] <= time.monotonic()
    assert report["cold_clock_origin"] == report["total_process_clock_origin"]
    assert report["cold_clock_origin"] == (
        "pipeline_run_entry_excludes_python_imports"
    )
    load.assert_not_called()
    assert unrelated.is_dir()


def test_model_load_failure_keeps_primary_error_and_cleans_task(
    tmp_path, monkeypatch
):
    tile, context = annual_context(tmp_path)
    monkeypatch.chdir(tmp_path)
    (context["model_path"] / "supported_years.json").write_text(
        "[2024]", encoding="utf-8"
    )
    config = pipeline.default_config()
    config.update(
        MODEL_PATH=context["model_path"],
        INPUT_ROOT=context["input_root"],
        OUTPUT_ROOT=context["output_root"],
    )
    primary = RuntimeError("model load failed")
    monkeypatch.setattr(processor, "load_model", Mock(side_effect=primary))
    with pytest.raises(RuntimeError) as caught:
        pipeline.run(
            config,
            options={"raw_gpu": False, "post_gpu": False},
            diagnostics={"traceback_delay_seconds": 0},
        )
    assert caught.value is primary and tile.exists()
    assert (tmp_path / ".tmp").is_dir()
    assert not list((tmp_path / ".tmp").iterdir())


def test_corrupt_state_does_not_prevent_later_year(tmp_path):
    tile, context = annual_context(tmp_path)
    previous = context["input_root"] / "2023/32N/tile.tif"
    previous.parent.mkdir(parents=True)
    shutil.copyfile(tile, previous)
    state = tmp_path / "state"
    (state / "2023").mkdir(parents=True)
    broken = state / "2023/completion.json"
    broken.write_text("{broken", encoding="utf-8")
    report = pipeline.run_years([tile, previous], context, state)
    assert report["errors"]
    assert broken.read_text(encoding="utf-8") == "{broken"
    assert report["years"][-1]["counts"]["written"] == 1


def test_fatal_cuda_stops_later_year_and_saves_failure(tmp_path):
    tile, context = annual_context(tmp_path)
    previous = context["input_root"] / "2023/32N/tile.tif"
    previous.parent.mkdir(parents=True)
    shutil.copyfile(tile, previous)
    context["predictor"].predict_proba.side_effect = RuntimeError(
        "CUDA error: illegal memory access"
    )
    with pytest.raises(RuntimeError, match="illegal memory access"):
        pipeline.run_years([tile, previous], context, tmp_path / "state")
    assert not (tmp_path / "state/2024/completion.json").exists()
    records = json.loads(
        (tmp_path / "state/2023/completion.json").read_text(encoding="utf-8")
    )
    assert records[str(previous)]["status"] == "failed"


def test_one_native_model_is_loaded_for_multiple_years(tmp_path, monkeypatch):
    tile, context = annual_context(tmp_path)
    monkeypatch.chdir(tmp_path)
    previous = context["input_root"] / "2023/32N/tile.tif"
    previous.parent.mkdir(parents=True)
    shutil.copyfile(tile, previous)
    (context["model_path"] / "supported_years.json").write_text(
        "[2023,2024]", encoding="utf-8"
    )
    model = context["predictor"]
    model.persist = Mock(return_value=["best"])
    model.model_names = Mock(return_value=["best"])
    model.model_best = "best"
    model.unpersist = Mock()
    load = Mock(return_value=(model, CODES))
    monkeypatch.setattr(processor, "load_model", load)
    config = pipeline.default_config()
    config.update(
        MODEL_PATH=context["model_path"],
        INPUT_ROOT=context["input_root"],
        OUTPUT_ROOT=context["output_root"],
        READ_WINDOW_SIZE=3,
        PREDICTION_BATCH_SIZE=3,
    )
    report = pipeline.run(
        config,
        options={"raw_gpu": False, "post_gpu": False, "pinned": False},
        diagnostics={"traceback_delay_seconds": 0},
    )
    assert sum(year["counts"]["written"] for year in report["years"]) == 2
    load.assert_called_once()


def test_completion_identity_survives_json_roundtrip(tmp_path):
    tile, context = annual_context(tmp_path)
    target = tmp_path / "output.tif"
    target.write_bytes(b"complete")
    record = dict(
        status="written",
        input_identity=pipeline.source_identity(tile, context["input_root"]),
        model_identity=context["model_identity"],
    )
    state = tmp_path / "state/completion.json"
    pipeline.save_state(state, record, tmp_path / "task")
    restored = json.loads(state.read_text(encoding="utf-8"))
    assert pipeline.completion_matches(
        restored, record["input_identity"], context["model_identity"], target
    )


def fresh_run_config(tmp_path, monkeypatch):
    tile, context = annual_context(tmp_path)
    monkeypatch.chdir(tmp_path)
    for year in (2022, 2023):
        previous = context["input_root"] / f"{year}/32N/tile.tif"
        previous.parent.mkdir(parents=True)
        shutil.copyfile(tile, previous)
    (context["model_path"] / "supported_years.json").write_text(
        "[2023,2024]", encoding="utf-8"
    )
    model = context["predictor"]
    model.persist = Mock(return_value=["best"])
    model.model_names = Mock(return_value=["best"])
    model.model_best = "best"
    model.unpersist = Mock()
    load = Mock(return_value=(model, CODES))
    monkeypatch.setattr(processor, "load_model", load)
    config = pipeline.default_config()
    config.update(
        MODEL_PATH=context["model_path"],
        INPUT_ROOT=context["input_root"],
        OUTPUT_ROOT=tmp_path / "outputs",
        READ_WINDOW_SIZE=3,
        PREDICTION_BATCH_SIZE=3,
    )
    return config, load


def run_fresh(config):
    return pipeline.run(
        config,
        options={"raw_gpu": False, "post_gpu": False, "pinned": False},
        diagnostics={"traceback_delay_seconds": 0},
    )


def assert_fresh_pixels(path):
    values = make_window()
    with rasterio.open(path) as output:
        for index, window in enumerate(pipeline.read_windows(7, 5, 3), 1):
            col, row, width, height = map(int, window.flatten())
            call = dict(
                make_context(),
                window_index=index,
                window_geometry=tuple(window.flatten()),
                source_relative="2024/32N/tile.tif",
            )
            expected = processor.run_window(
                values[:, row : row + height, col : col + width], call
            )["encoded"]
            np.testing.assert_array_equal(output.read(window=window), expected)


@pytest.mark.parametrize("destination", [None, "relative output", "absolute"])
def test_fresh_output_layout_and_selected_year(
    tmp_path, monkeypatch, destination
):
    config, load = fresh_run_config(tmp_path, monkeypatch)
    explicit = (
        tmp_path / "absolute output"
        if destination == "absolute"
        else destination
    )
    config.update(
        YEARS=[2022, 2024], OUTPUT_DIR=Path(explicit) if explicit else None
    )
    before = dt.datetime.now(dt.timezone(dt.timedelta(hours=8)))
    report = run_fresh(config)
    after = dt.datetime.now(dt.timezone(dt.timedelta(hours=8)))
    task_id = report["task_id"]
    assert re.fullmatch(r"\d{8}-\d{6}-\d{6}", task_id)
    stamp = dt.datetime.strptime(task_id, "%Y%m%d-%H%M%S-%f").replace(
        tzinfo=dt.timezone(dt.timedelta(hours=8))
    )
    assert before <= stamp <= after
    root = Path(explicit) if explicit else config["OUTPUT_ROOT"] / task_id
    assert Path(report["output_directory"]).resolve() == root.resolve()
    assert [year["year"] for year in report["years"]] == [2024]
    assert report["years"][0]["counts"]["written"] == 1
    load.assert_called_once()
    assert (root / "log").is_file()
    assert (root / ".state/run_summary.json").is_file()
    assert (root / ".state/2024/completion.json").is_file()
    assert (root / ".state/2024/summary.json").is_file()
    assert {
        p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_dir()
    } == {".state", ".state/2024", "2024", "2024/32N"}
    assert_fresh_pixels(root / "2024/32N/tile.tif")
    with rasterio.open(root / "2024/32N/tile.tif") as output:
        assert (
            output.tags()["package_id"]
            == report["model_identity"]["package_id"]
        )
        assert (
            output.tags()["inference_id"]
            == report["model_identity"]["inference_id"]
        )


def test_each_default_run_creates_new_task_directory(tmp_path, monkeypatch):
    config, _load = fresh_run_config(tmp_path, monkeypatch)
    config["YEARS"] = [2024]
    original = config.copy()
    first = run_fresh(config)
    second = run_fresh(config)
    assert first["task_id"] != second["task_id"]
    assert first["output_directory"] != second["output_directory"]
    assert config == original
    assert second["years"][0]["counts"]["written"] == 1
    assert second["years"][0]["counts"]["resumed"] == 0


def test_default_task_id_collision_preserves_first_run(tmp_path, monkeypatch):
    config, load = fresh_run_config(tmp_path, monkeypatch)
    config["YEARS"] = [2024]
    fixed = dt.datetime(2026, 11, 12, 23, 0, 0, 123456)
    monkeypatch.setattr(
        dt, "datetime", Mock(wraps=dt.datetime, now=Mock(return_value=fixed))
    )
    first = run_fresh(config)
    root = Path(first["output_directory"])
    before = {
        p.relative_to(root): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file()
    }
    with pytest.raises(FileExistsError):
        run_fresh(config)
    load.assert_called_once()
    assert {
        p.relative_to(root): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file()
    } == before


@pytest.mark.parametrize("kind", ["directory", "empty_directory", "file"])
def test_existing_output_rejected_before_loading_or_writing(
    tmp_path, monkeypatch, kind
):
    config, load = fresh_run_config(tmp_path, monkeypatch)
    target = tmp_path / "occupied"
    if kind in ("directory", "empty_directory"):
        target.mkdir()
        if kind == "directory":
            (target / "sentinel").write_bytes(b"untouched")
    else:
        target.write_bytes(b"untouched")
    config.update(YEARS=[2024], OUTPUT_DIR=target)
    with pytest.raises(FileExistsError):
        run_fresh(config)
    load.assert_not_called()
    if kind == "directory":
        assert list(target.iterdir()) == [target / "sentinel"]
        assert (target / "sentinel").read_bytes() == b"untouched"
    elif kind == "empty_directory":
        assert list(target.iterdir()) == []
    else:
        assert target.read_bytes() == b"untouched"
    assert not (tmp_path / ".tmp").exists()


def test_unsupported_requested_year_skips_model_and_keeps_flat_logs(
    tmp_path, monkeypatch
):
    config, load = fresh_run_config(tmp_path, monkeypatch)
    root = tmp_path / "empty selection"
    config.update(YEARS=[2022], OUTPUT_DIR=root)
    report = run_fresh(config)
    load.assert_not_called()
    assert report["no_input_tiles"] and not report["years"]
    assert (root / "log").is_file()
    assert (root / ".state/run_summary.json").is_file()
    assert not list(root.rglob("*.tif"))
    assert {
        p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_dir()
    } == {".state"}


def test_loading_failure_logs_stay_in_final_directory(tmp_path, monkeypatch):
    config, load = fresh_run_config(tmp_path, monkeypatch)
    root = tmp_path / "failed selection"
    config.update(YEARS=[2024], OUTPUT_DIR=root)
    load.side_effect = RuntimeError("new model load failure")
    with pytest.raises(RuntimeError, match="new model load failure"):
        run_fresh(config)
    assert (root / "log").is_file()
    assert (root / ".state/run_summary.json").is_file()
    assert {
        p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_dir()
    } == {".state"}
