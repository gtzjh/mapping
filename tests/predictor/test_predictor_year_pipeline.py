"""整图原子发布、内容身份和年度恢复测试."""

from copy import deepcopy
import datetime as dt
import json
import logging
from pathlib import Path
import re
import shutil
import time
from unittest.mock import ANY
from unittest.mock import Mock

from affine import Affine
import numpy as np
from numpy.typing import NDArray
import pytest
import rasterio
from rasterio.transform import from_origin
from test_predictor_core import CODES
from test_predictor_core import make_context
from test_predictor_core import make_window
from test_predictor_core import NAMES
import torch

from predictor import predict as pipeline
from predictor import processor
from predictor import writer


def write_input_tile(
    path: Path, values: NDArray[np.int8], crs: str, transform: Affine
) -> None:
    """Write a small input TIFF with production band descriptions."""
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=values.shape[2],
        height=values.shape[1],
        count=values.shape[0],
        dtype="int8",
        nodata=-128,
        crs=crs,
        transform=transform,
    ) as output:
        output.write(values)
        output.descriptions = (*NAMES, "LULC")


def annual_context(tmp_path: Path) -> tuple[Path, dict]:
    """Build an annual context with a real input tile."""
    root = tmp_path / "inputs"
    tile = root / "2024/32N/tile.tif"
    tile.parent.mkdir(parents=True)
    write_input_tile(
        tile, make_window(), "EPSG:32632", from_origin(0, 100, 10, 10)
    )
    model = tmp_path / "deploy"
    model.mkdir()
    (model / "model.pkl").write_bytes(b"model-one")
    context: dict = {
        **make_context(),
        "input_root": root,
        "output_root": tmp_path / "outputs",
        "run_timestamp": "task/package/inference",
        "window_size": 3,
        "overwrite": True,
        "model_path": model,
        "model_group": "tree",
        "task_dir": tmp_path / "task",
    }
    context["dataset_tags"] = writer.build_dataset_tags(CODES, model, "tree")
    context["model_identity"] = pipeline.build_model_identity(model, context)
    return tile, context


def test_publication_is_closed_six_band_tiff_and_can_resume(
    tmp_path: Path,
) -> None:
    """Check published bands, resume counts and repeated pixels."""
    tile, context = annual_context(tmp_path)
    state = tmp_path / "state/2024"
    first = pipeline.run_year(2024, [tile], context, state)
    np.testing.assert_equal(first["counts"]["written"], 1)
    record = json.loads(
        (state / "completion.json").read_text(encoding="utf-8")
    )[str(tile)]
    with rasterio.open(record["output"]) as result:
        np.testing.assert_equal(result.count, 6)
        np.testing.assert_equal("target_level" in result.tags(), False)
        np.testing.assert_equal(result.tags()["model_group"], "tree")
        descriptions = [f"probability_{label}" for label in CODES]
        np.testing.assert_equal(
            result.descriptions, (*descriptions, "predicted_class")
        )
        expected = result.read()
    calls = context["predictor"].predict_proba.call_count
    resumed = pipeline.run_year(2024, [tile], context, state)
    np.testing.assert_equal(resumed["counts"]["resumed"], 1)
    np.testing.assert_equal(
        context["predictor"].predict_proba.call_count, calls
    )
    np.testing.assert_equal(
        list(Path(record["output"]).parent.glob("*.tmp.tif")), []
    )
    (state / "completion.json").unlink()
    repeated = pipeline.run_year(2024, [tile], context, state)
    np.testing.assert_equal(repeated["counts"]["written"], 1)
    with rasterio.open(record["output"]) as result:
        np.testing.assert_array_equal(result.read(), expected)


def test_failure_preserves_old_output_and_does_not_complete(
    tmp_path: Path,
) -> None:
    """Fill the caller's empty record before raising the model error."""
    check_failed_tile_record(tmp_path, prefilled=False)


def test_failure_preserves_old_output_and_prefilled_record(
    tmp_path: Path,
) -> None:
    """Keep caller-owned record fields when the model raises."""
    check_failed_tile_record(tmp_path, prefilled=True)


def check_failed_tile_record(tmp_path: Path, *, prefilled: bool) -> None:
    """Preserve the output and remove the failed temporary TIFF."""
    tile, context = annual_context(tmp_path)
    target = tmp_path / "old.tif"
    target.write_bytes(b"previous-complete-file")
    primary = RuntimeError("native failed")
    context["predictor"].predict_proba.side_effect = primary
    record: dict = {}
    if prefilled:
        record.update(
            processing_started_monotonic=1.25, caller_label="orchard"
        )
    with pytest.raises(RuntimeError, match="native failed") as caught:
        pipeline.process_tile_with_record(tile, target, context, record=record)
    if caught.value is not primary:
        pytest.fail(f"Expected original {primary!r}, got {caught.value!r}")
    if prefilled:
        np.testing.assert_equal(record["processing_started_monotonic"], 1.25)
        np.testing.assert_equal(record["caller_label"], "orchard")
    np.testing.assert_equal(target.read_bytes(), b"previous-complete-file")
    np.testing.assert_equal(record["status"], "failed")
    np.testing.assert_equal(target.with_suffix(".tmp.tif").exists(), False)


def test_empty_completion_has_no_tiff_and_is_reusable(tmp_path: Path) -> None:
    """Reuse an empty completion without asking the model to predict."""
    tile, context = annual_context(tmp_path)
    with rasterio.open(tile, "r+") as source:
        source.write(make_window("empty"))
    state = tmp_path / "state/2024"
    first = pipeline.run_year(2024, [tile], context, state)
    second = pipeline.run_year(2024, [tile], context, state)
    np.testing.assert_equal(first["counts"]["empty"], 1)
    np.testing.assert_equal(second["counts"]["resumed"], 1)
    context["predictor"].predict_proba.assert_not_called()


def test_package_and_configuration_identity_ignore_location(
    tmp_path: Path,
) -> None:
    """Track model contents and inference settings across relocation."""
    _tile, context = annual_context(tmp_path)
    model = context["model_path"]
    original = pipeline.build_model_identity(model, context)
    copied = tmp_path / "copied"
    shutil.copytree(model, copied)
    np.testing.assert_equal(
        pipeline.build_model_identity(copied, context), original
    )
    changed = pipeline.build_model_identity(model, dict(context, batch_size=4))
    np.testing.assert_equal(changed["package_id"], original["package_id"])
    if changed["inference_id"] == original["inference_id"]:
        pytest.fail(
            f"Batch size left inference ID at {changed['inference_id']!r}"
        )
    changed = pipeline.build_model_identity(
        model, dict(context, window_size=4)
    )
    if changed["inference_id"] == original["inference_id"]:
        pytest.fail(
            f"Window size left inference ID at {changed['inference_id']!r}"
        )
    (model / "model.pkl").write_bytes(b"model-two")
    package_id = pipeline.build_model_identity(model, context)["package_id"]
    if package_id == original["package_id"]:
        pytest.fail(f"Changed model bytes retained package ID {package_id!r}")


def test_mismatching_identity_or_missing_output_cannot_resume(
    tmp_path: Path,
) -> None:
    """Require matching identities and a published output."""
    output = tmp_path / "output.tif"
    output.write_bytes(b"complete")
    record = {
        "status": "written",
        "input_identity": {"path": "tile"},
        "model_identity": {"id": 1},
    }
    np.testing.assert_equal(
        pipeline.completion_matches(
            record, {"path": "tile"}, {"id": 1}, output
        ),
        True,
    )
    np.testing.assert_equal(
        pipeline.completion_matches(
            record, {"path": "tile"}, {"id": 2}, output
        ),
        False,
    )
    output.unlink()
    np.testing.assert_equal(
        pipeline.completion_matches(
            record, {"path": "tile"}, {"id": 1}, output
        ),
        False,
    )


def test_cleanup_only_removes_owned_task(tmp_path: Path) -> None:
    """Check that task cleanup preserves neighboring directories."""
    owned = tmp_path / ".tmp/predictor-20261112-task"
    owned.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(RuntimeError):
        pipeline.cleanup_task_directory(outside, tmp_path)
    pipeline.cleanup_task_directory(owned, tmp_path)
    np.testing.assert_equal(outside.exists(), True)
    np.testing.assert_equal(owned.parent.exists(), True)
    np.testing.assert_equal(owned.exists(), False)


def test_fatal_cuda_classifier_does_not_treat_oom_as_context_corruption() -> (
    None
):
    """Distinguish device corruption from ordinary model errors."""
    np.testing.assert_equal(
        processor.is_unrecoverable_cuda_error(
            RuntimeError("CUDA error: illegal memory access")
        ),
        True,
    )
    np.testing.assert_equal(
        processor.is_unrecoverable_cuda_error(
            RuntimeError("ordinary failure")
        ),
        False,
    )


def test_no_input_skips_loading_and_keeps_unrelated_temporary_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check timing and retained files when inputs are absent."""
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
        config
        | {"RAW_GPU": False, "POST_GPU": False, "TRACEBACK_DELAY_SECONDS": 0},
    )
    np.testing.assert_equal(report["no_input_tiles"], True)
    np.testing.assert_equal(report["status"], "完成")
    entry = report["process_started_monotonic"]
    if not started <= entry:
        pytest.fail(f"Entry {entry} predates start {started}")
    finished = time.monotonic()
    if not entry <= finished:
        pytest.fail(f"Entry {entry} exceeds observation {finished}")
    np.testing.assert_equal(
        report["cold_clock_origin"], report["total_process_clock_origin"]
    )
    np.testing.assert_equal(
        report["cold_clock_origin"],
        "pipeline_run_entry_excludes_python_imports",
    )
    load.assert_not_called()
    np.testing.assert_equal(unrelated.is_dir(), True)


def test_model_load_failure_keeps_primary_error_and_cleans_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preserve the load error and clean the failed task."""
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
            config
            | {
                "RAW_GPU": False,
                "POST_GPU": False,
                "TRACEBACK_DELAY_SECONDS": 0,
            },
        )
    if caught.value is not primary:
        pytest.fail(f"Expected original {primary!r}, got {caught.value!r}")
    np.testing.assert_equal(tile.exists(), True)
    np.testing.assert_equal((tmp_path / ".tmp").is_dir(), True)
    np.testing.assert_equal(list((tmp_path / ".tmp").iterdir()), [])


def test_corrupt_state_does_not_prevent_later_year(tmp_path: Path) -> None:
    """Process the next year while retaining corrupt state."""
    tile, context = annual_context(tmp_path)
    previous = context["input_root"] / "2023/32N/tile.tif"
    previous.parent.mkdir(parents=True)
    shutil.copyfile(tile, previous)
    state = tmp_path / "state"
    (state / "2023").mkdir(parents=True)
    broken = state / "2023/completion.json"
    broken.write_text("{broken", encoding="utf-8")
    report = pipeline.run_years([tile, previous], context, state)
    if not report["errors"]:
        pytest.fail(
            f"Expected a corrupt-state error, got {report['errors']!r}"
        )
    np.testing.assert_equal(broken.read_text(encoding="utf-8"), "{broken")
    np.testing.assert_equal(report["years"][-1]["counts"]["written"], 1)


def test_fatal_cuda_stops_later_year_and_saves_failure(tmp_path: Path) -> None:
    """Persist the failed tile before aborting subsequent years."""
    tile, context = annual_context(tmp_path)
    previous = context["input_root"] / "2023/32N/tile.tif"
    previous.parent.mkdir(parents=True)
    shutil.copyfile(tile, previous)
    context["predictor"].predict_proba.side_effect = RuntimeError(
        "CUDA error: illegal memory access"
    )
    with pytest.raises(RuntimeError, match="illegal memory access"):
        pipeline.run_years([tile, previous], context, tmp_path / "state")
    np.testing.assert_equal(
        (tmp_path / "state/2024/completion.json").exists(), False
    )
    records = json.loads(
        (tmp_path / "state/2023/completion.json").read_text(encoding="utf-8")
    )
    np.testing.assert_equal(records[str(previous)]["status"], "failed")


def test_one_native_model_is_loaded_for_multiple_years(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run both years using one native model instance."""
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
        config
        | {
            "RAW_GPU": False,
            "POST_GPU": False,
            "PINNED": False,
            "TRACEBACK_DELAY_SECONDS": 0,
        },
    )
    np.testing.assert_equal(
        sum(year["counts"]["written"] for year in report["years"]), 2
    )
    load.assert_called_once()


def test_completion_identity_survives_json_roundtrip(tmp_path: Path) -> None:
    """Match reloaded completion data to its original identities."""
    tile, context = annual_context(tmp_path)
    target = tmp_path / "output.tif"
    target.write_bytes(b"complete")
    record = {
        "status": "written",
        "input_identity": pipeline.source_identity(
            tile, context["input_root"]
        ),
        "model_identity": context["model_identity"],
    }
    state = tmp_path / "state/completion.json"
    pipeline.save_state(state, record, tmp_path / "task")
    restored = json.loads(state.read_text(encoding="utf-8"))
    np.testing.assert_equal(
        pipeline.completion_matches(
            restored,
            record["input_identity"],
            context["model_identity"],
            target,
        ),
        True,
    )


def fresh_run_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict, Mock]:
    """Create three input years and install a counting loader."""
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


@pytest.mark.parametrize("mode", ["defaults", "overrides", "diagnostics"])
def test_run_uses_flat_settings_without_mutating_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Observe the resolved settings in their runtime consumers."""
    config, load = fresh_run_config(tmp_path, monkeypatch)
    expected = {
        "raw_gpu": True,
        "post_gpu": True,
        "pipeline": True,
        "pinned": True,
        "reuse_buffers": False,
        "decode_threads": 2,
        "write_threads": 1,
        "zstd_level": 1,
        "torch_threads": 4,
        "queue_capacity": 2,
    }
    level = logging.INFO
    synchronize = mode == "diagnostics"
    delay = 120 if synchronize else 0
    if mode != "defaults":
        config.update(
            RAW_GPU=False,
            POST_GPU=False,
            PIPELINE=False,
            PINNED=False,
            REUSE_BUFFERS=True,
            DECODE_THREADS=3,
            WRITE_THREADS=2,
            ZSTD_LEVEL=0,
            TORCH_THREADS=2,
            QUEUE_CAPACITY=3,
            DEVICE="cpu",
            RETURN_DEVICE=False,
            RECORD_WINDOWS=True,
            LOG_LEVEL=logging.DEBUG,
            CUDA_SYNCHRONIZE=synchronize,
            TRACEBACK_DELAY_SECONDS=delay,
        )
        expected.update(
            raw_gpu=False,
            post_gpu=False,
            pipeline=False,
            pinned=False,
            reuse_buffers=True,
            decode_threads=3,
            write_threads=2,
            zstd_level=0,
            torch_threads=2,
            queue_capacity=3,
            device="cpu",
            return_device=False,
            record_windows=True,
        )
        level = logging.DEBUG
    snapshot = deepcopy(config)
    configure = Mock()
    runtime = Mock(spec=processor.prepare_runtime, return_value={})
    set_threads = Mock()
    monkeypatch.setattr(torch, "set_num_threads", set_threads)
    monkeypatch.setattr(pipeline, "configure_logging", configure)
    monkeypatch.setattr(processor, "prepare_runtime", runtime)
    monkeypatch.setattr(pipeline, "run_years", Mock(return_value={}))
    report = pipeline.run(config)
    np.testing.assert_equal(config, snapshot)
    np.testing.assert_equal(report["options"], expected)
    runtime.assert_called_once_with(ANY, expected)
    set_threads.assert_called_once_with(expected["torch_threads"])
    configure.assert_called_once_with(
        Path(report["output_directory"]) / "log",
        log_level=level,
        cuda_synchronize=synchronize,
        traceback_delay_seconds=delay,
    )
    load.assert_called_once()


def run_fresh(config: dict) -> dict:
    """Run an annual test with the CPU model and unpinned buffers."""
    return pipeline.run(
        config
        | {
            "RAW_GPU": False,
            "POST_GPU": False,
            "PINNED": False,
            "TRACEBACK_DELAY_SECONDS": 0,
        },
    )


def assert_fresh_pixels(path: Path) -> None:
    """Compare published pixels against per-window predictions."""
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, destination: str | None
) -> None:
    """Check output selection, metadata and filtered years."""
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
    if re.fullmatch(r"\d{8}-\d{6}-\d{6}", task_id) is None:
        pytest.fail(
            f"Expected a timestamp-based task identifier, got {task_id!r}"
        )
    stamp = dt.datetime.strptime(task_id, "%Y%m%d-%H%M%S-%f").replace(
        tzinfo=dt.timezone(dt.timedelta(hours=8))
    )
    if not before <= stamp <= after:
        pytest.fail(f"Expected {stamp} between {before} and {after}")
    root = Path(explicit) if explicit else config["OUTPUT_ROOT"] / task_id
    np.testing.assert_equal(
        Path(report["output_directory"]).resolve(), root.resolve()
    )
    np.testing.assert_equal([year["year"] for year in report["years"]], [2024])
    np.testing.assert_equal(report["years"][0]["counts"]["written"], 1)
    load.assert_called_once()
    np.testing.assert_equal((root / "log").is_file(), True)
    np.testing.assert_equal((root / ".state/run_summary.json").is_file(), True)
    np.testing.assert_equal(
        (root / ".state/2024/completion.json").is_file(), True
    )
    np.testing.assert_equal(
        (root / ".state/2024/summary.json").is_file(), True
    )
    np.testing.assert_equal(
        {
            p.relative_to(root).as_posix()
            for p in root.rglob("*")
            if p.is_dir()
        },
        {".state", ".state/2024", "2024", "2024/32N"},
    )
    assert_fresh_pixels(root / "2024/32N/tile.tif")
    with rasterio.open(root / "2024/32N/tile.tif") as output:
        np.testing.assert_equal(
            output.tags()["package_id"], report["model_identity"]["package_id"]
        )
        np.testing.assert_equal(
            output.tags()["inference_id"],
            report["model_identity"]["inference_id"],
        )


def test_each_default_run_creates_new_task_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Create a distinct default destination for every invocation."""
    config, _load = fresh_run_config(tmp_path, monkeypatch)
    config["YEARS"] = [2024]
    original = config.copy()
    first = run_fresh(config)
    second = run_fresh(config)
    if first["task_id"] == second["task_id"]:
        pytest.fail(f"Expected a new task ID, got {second['task_id']!r} twice")
    if first["output_directory"] == second["output_directory"]:
        pytest.fail(f"Reused output directory {second['output_directory']!r}")
    np.testing.assert_equal(config, original)
    np.testing.assert_equal(second["years"][0]["counts"]["written"], 1)
    np.testing.assert_equal(second["years"][0]["counts"]["resumed"], 0)


def test_default_task_id_collision_preserves_first_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preserve every published byte when a task identifier collides."""
    config, load = fresh_run_config(tmp_path, monkeypatch)
    config["YEARS"] = [2024]
    fixed = dt.datetime.fromisoformat("2026-11-12T23:00:00.123456")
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
    np.testing.assert_equal(
        {
            p.relative_to(root): p.read_bytes()
            for p in root.rglob("*")
            if p.is_file()
        },
        before,
    )


@pytest.mark.parametrize("kind", ["directory", "empty_directory", "file"])
def test_existing_output_rejected_before_loading_or_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Reject occupied destinations before creating outputs."""
    config, load = fresh_run_config(tmp_path, monkeypatch)
    target = tmp_path / "occupied"
    if kind in {"directory", "empty_directory"}:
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
        np.testing.assert_equal(list(target.iterdir()), [target / "sentinel"])
        np.testing.assert_equal(
            (target / "sentinel").read_bytes(), b"untouched"
        )
    elif kind == "empty_directory":
        np.testing.assert_equal(list(target.iterdir()), [])
    else:
        np.testing.assert_equal(target.read_bytes(), b"untouched")
    np.testing.assert_equal((tmp_path / ".tmp").exists(), False)


def test_unsupported_requested_year_skips_model_and_keeps_flat_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the empty-year summary and log together."""
    config, load = fresh_run_config(tmp_path, monkeypatch)
    root = tmp_path / "empty selection"
    config.update(YEARS=[2022], OUTPUT_DIR=root)
    report = run_fresh(config)
    load.assert_not_called()
    np.testing.assert_equal(bool(report["no_input_tiles"]), True)
    np.testing.assert_equal(report["years"], [])
    np.testing.assert_equal((root / "log").is_file(), True)
    np.testing.assert_equal((root / ".state/run_summary.json").is_file(), True)
    np.testing.assert_equal(list(root.rglob("*.tif")), [])
    np.testing.assert_equal(
        {
            p.relative_to(root).as_posix()
            for p in root.rglob("*")
            if p.is_dir()
        },
        {".state"},
    )


def test_loading_failure_logs_stay_in_final_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the failed-run summary and log together."""
    config, load = fresh_run_config(tmp_path, monkeypatch)
    root = tmp_path / "failed selection"
    config.update(YEARS=[2024], OUTPUT_DIR=root)
    load.side_effect = RuntimeError("new model load failure")
    with pytest.raises(RuntimeError, match="new model load failure"):
        run_fresh(config)
    np.testing.assert_equal((root / "log").is_file(), True)
    np.testing.assert_equal((root / ".state/run_summary.json").is_file(), True)
    np.testing.assert_equal(
        {
            p.relative_to(root).as_posix()
            for p in root.rglob("*")
            if p.is_dir()
        },
        {".state"},
    )


@pytest.mark.parametrize(
    "mode",
    ["business", "two_cleanup_errors", "cleanup_interrupt", "primary_fatal"],
)
def test_run_cleanup_log_failure_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Keep the selected error through cleanup and broken logging."""
    config, load = fresh_run_config(tmp_path, monkeypatch)
    root = tmp_path / "checked run"
    config.update(
        OUTPUT_DIR=root,
        RAW_GPU=False,
        POST_GPU=False,
        PINNED=False,
        YEARS=[2022] if mode == "two_cleanup_errors" else [2024],
    )
    model_error = RuntimeError(
        "CUDA error: illegal memory access"
        if mode == "primary_fatal"
        else "original model load error"
    )
    load.side_effect = model_error
    cleanup_error: BaseException = (
        SystemExit(7)
        if mode in {"cleanup_interrupt", "primary_fatal"}
        else OSError("task cleanup")
    )
    expected = (
        model_error if mode in {"business", "primary_fatal"} else cleanup_error
    )
    actions = Mock()
    actions.save.side_effect = pipeline.save_state
    actions.cleanup.side_effect = cleanup_error
    if mode == "two_cleanup_errors":
        actions.close.side_effect = OSError("close logging")
    error_log = Mock(side_effect=RuntimeError("error handler failed"))
    monkeypatch.setattr(pipeline.logger, "exception", error_log)
    monkeypatch.setattr(pipeline, "configure_logging", Mock())
    monkeypatch.setattr(pipeline, "save_state", actions.save)
    monkeypatch.setattr(pipeline, "cleanup_task_directory", actions.cleanup)
    monkeypatch.setattr(pipeline, "close_logging", actions.close)
    with pytest.raises(type(expected)) as caught:
        pipeline.run(config)
    if caught.value is not expected:
        pytest.fail(f"Expected original {expected!r}, got {caught.value!r}")
    np.testing.assert_equal(
        [action[0] for action in actions.method_calls],
        ["save", "cleanup", "close"],
    )
    np.testing.assert_equal(error_log.call_count, 2)
    report = json.loads(
        (root / ".state/run_summary.json").read_text(encoding="utf-8")
    )
    if mode == "two_cleanup_errors":
        load.assert_not_called()
        np.testing.assert_equal(report["status"], "完成")
        np.testing.assert_equal(report["errors"], [])
    else:
        load.assert_called_once()
        np.testing.assert_equal(report["status"], "中断")
        np.testing.assert_equal(
            report["errors"][-1]["error"], str(model_error)
        )
    if mode == "cleanup_interrupt":
        causes: list[BaseException] = []
        cause = caught.value.__cause__ or caught.value.__context__
        while cause is not None and cause not in causes:
            causes.append(cause)
            cause = cause.__cause__ or cause.__context__
        if model_error not in causes:
            pytest.fail(f"Missing model error in interrupt chain {causes!r}")
