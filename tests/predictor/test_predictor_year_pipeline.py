"""整图成对发布、内容身份和年度恢复测试."""

from collections.abc import Iterator
from copy import deepcopy
import datetime as dt
from io import StringIO
import json
import logging
from pathlib import Path
import re
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
import time
from typing import TypedDict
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

from predictor import device as device_utils
from predictor import parallel
from predictor import predict as pipeline
from predictor import processor
from predictor import reader
from predictor import worker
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


def test_publication_is_closed_pair_and_can_resume(
    tmp_path: Path,
) -> None:
    """Check both products, resume counts and repeated pixels."""
    tile, context = annual_context(tmp_path)
    state = tmp_path / "state/2024"
    first = pipeline.run_year(2024, [tile], context, state)
    np.testing.assert_equal(first["counts"]["written"], 1)
    record = json.loads(
        (state / "completion.json").read_text(encoding="utf-8")
    )[str(tile)]
    logical = (
        context["output_root"] / context["run_timestamp"] / "2024/32N/tile.tif"
    )
    class_path = logical.with_name("tile_class.tif")
    prob_path = logical.with_name("tile_prob.tif")
    np.testing.assert_equal(record["output"], str(logical))
    np.testing.assert_equal(record["class_output"], str(class_path))
    np.testing.assert_equal(record["prob_output"], str(prob_path))
    np.testing.assert_equal(logical.exists(), False)
    with (
        rasterio.open(class_path) as classes,
        rasterio.open(prob_path) as probabilities,
    ):
        np.testing.assert_equal((classes.count, probabilities.count), (1, 5))
        for result in (classes, probabilities):
            np.testing.assert_equal("target_level" in result.tags(), False)
            np.testing.assert_equal(result.tags()["model_group"], "tree")
        descriptions = [f"probability_{label}" for label in CODES]
        np.testing.assert_equal(
            probabilities.descriptions, tuple(descriptions)
        )
        np.testing.assert_equal(classes.descriptions, ("predicted_class",))
        expected = np.concatenate((probabilities.read(), classes.read()))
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
    with (
        rasterio.open(class_path) as classes,
        rasterio.open(prob_path) as probabilities,
    ):
        np.testing.assert_array_equal(
            np.concatenate((probabilities.read(), classes.read())), expected
        )


@pytest.mark.parametrize("missing", ["class", "prob"])
def test_missing_product_reprocesses_tile(
    tmp_path: Path, missing: str
) -> None:
    """Treat either missing half of a completion as incomplete."""
    tile, context = annual_context(tmp_path)
    state = tmp_path / "state/2024"
    first = pipeline.run_year(2024, [tile], context, state)
    np.testing.assert_equal(first["counts"]["written"], 1)
    record = json.loads((state / "completion.json").read_text("utf-8"))[
        str(tile)
    ]
    paths = [Path(record[key]) for key in ("class_output", "prob_output")]
    Path(record[f"{missing}_output"]).unlink()
    calls = context["predictor"].predict_proba.call_count
    repeated = pipeline.run_year(2024, [tile], context, state)
    np.testing.assert_equal(repeated["counts"]["resumed"], 0)
    np.testing.assert_equal(repeated["counts"]["written"], 1)
    np.testing.assert_equal(all(path.is_file() for path in paths), True)
    np.testing.assert_equal(
        context["predictor"].predict_proba.call_count > calls, True
    )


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
    """Preserve both outputs and remove failed temporary TIFFs."""
    tile, context = annual_context(tmp_path)
    target = tmp_path / "old.tif"
    classes, probabilities = (
        tmp_path / "old_class.tif",
        tmp_path / "old_prob.tif",
    )
    classes.write_bytes(b"old-class")
    probabilities.write_bytes(b"old-prob")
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
    np.testing.assert_equal(
        (classes.read_bytes(), probabilities.read_bytes()),
        (b"old-class", b"old-prob"),
    )
    np.testing.assert_equal(record["status"], "failed")
    np.testing.assert_equal(list(tmp_path.glob("*.tmp.tif")), [])


def test_second_publish_failure_preserves_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restore the preceding pair if the second rename fails."""
    tile, context = annual_context(tmp_path)
    destination = (
        context["output_root"] / context["run_timestamp"] / "2024/32N"
    )
    destination.mkdir(parents=True)
    classes, probabilities = (
        destination / "tile_class.tif",
        destination / "tile_prob.tif",
    )
    classes.write_bytes(b"old-class")
    probabilities.write_bytes(b"old-prob")
    original_replace = Path.replace

    def fail_second(source: Path, target: Path) -> Path:
        if (
            source.name == "tile_prob.tmp.tif"
            and Path(target) == probabilities
        ):
            message = "second publication failure"
            raise OSError(message)
        return original_replace(source, target)

    monkeypatch.setattr(Path, "replace", fail_second)
    state = tmp_path / "state/2024"
    report = pipeline.run_year(2024, [tile], context, state)
    np.testing.assert_equal(
        (classes.read_bytes(), probabilities.read_bytes()),
        (b"old-class", b"old-prob"),
    )
    np.testing.assert_equal(
        (report["counts"]["failed"], report["counts"]["written"]), (1, 0)
    )
    np.testing.assert_equal(
        set(destination.iterdir()), {classes, probabilities}
    )
    record = json.loads((state / "completion.json").read_text("utf-8"))[
        str(tile)
    ]
    np.testing.assert_equal(record["status"], "failed")
    np.testing.assert_equal(
        "second publication failure" in record["error"], True
    )


def test_empty_completion_has_no_tiff_and_is_reusable(tmp_path: Path) -> None:
    """Reuse an empty completion without asking the model to predict."""
    tile, context = annual_context(tmp_path)
    destination = (
        context["output_root"] / context["run_timestamp"] / "2024/32N"
    )
    with rasterio.open(tile, "r+") as source:
        source.write(make_window("empty"))
    state = tmp_path / "state/2024"
    first = pipeline.run_year(2024, [tile], context, state)
    second = pipeline.run_year(2024, [tile], context, state)
    np.testing.assert_equal(first["counts"]["empty"], 1)
    np.testing.assert_equal(second["counts"]["resumed"], 1)
    np.testing.assert_equal(list(destination.iterdir()), [])
    record = json.loads((state / "completion.json").read_text("utf-8"))[
        str(tile)
    ]
    for key, name in (
        ("class_output", "tile_class.tif"),
        ("prob_output", "tile_prob.tif"),
    ):
        path = destination / name
        np.testing.assert_equal(record[key], str(path))
        path.write_bytes(b"stale")
        repeated = pipeline.run_year(2024, [tile], context, state)
        np.testing.assert_equal(repeated["counts"]["resumed"], 0)
        np.testing.assert_equal(repeated["counts"]["empty"], 1)
        np.testing.assert_equal(list(destination.iterdir()), [])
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
    """Require matching identities, paths and both products."""
    output = tmp_path / "output.tif"
    classes = tmp_path / "output_class.tif"
    probabilities = tmp_path / "output_prob.tif"
    classes.write_bytes(b"complete-class")
    probabilities.write_bytes(b"complete-prob")
    record: dict = {
        "status": "written",
        "input_identity": {"path": "tile"},
        "model_identity": {"id": 1},
        "output": str(output),
        "class_output": str(classes),
        "prob_output": str(probabilities),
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
    for key in ("class_output", "prob_output"):
        mismatching = dict(record, **{key: str(tmp_path / "another.tif")})
        np.testing.assert_equal(
            pipeline.completion_matches(
                mismatching, {"path": "tile"}, {"id": 1}, output
            ),
            False,
        )
        path = Path(record[key])
        contents = path.read_bytes()
        path.unlink()
        np.testing.assert_equal(
            pipeline.completion_matches(
                record, {"path": "tile"}, {"id": 1}, output
            ),
            False,
        )
        path.write_bytes(contents)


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


def test_no_input_skips_parallel_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Avoid GPU discovery and loading when no selected tiles exist."""
    config, load = fresh_run_config(tmp_path, monkeypatch)
    config.update(YEARS=[2028], OUTPUT_DIR=tmp_path / "no parallel inputs")
    visible = Mock(side_effect=AssertionError("unexpected device discovery"))
    start = Mock(side_effect=AssertionError("unexpected worker startup"))
    monkeypatch.setattr(device_utils, "visible_devices", visible)
    monkeypatch.setattr(parallel, "start", start, raising=False)
    report = pipeline.run(config)
    np.testing.assert_equal(report["no_input_tiles"], True)
    np.testing.assert_equal(report["status"], "完成")
    load.assert_not_called()
    visible.assert_not_called()
    start.assert_not_called()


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
    class_path, prob_path = (
        tmp_path / "output_class.tif",
        tmp_path / "output_prob.tif",
    )
    class_path.write_bytes(b"complete-class")
    prob_path.write_bytes(b"complete-prob")
    record = {
        "status": "written",
        "input_identity": pipeline.source_identity(
            tile, context["input_root"]
        ),
        "model_identity": context["model_identity"],
        "output": str(target),
        "class_output": str(class_path),
        "prob_output": str(prob_path),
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


def worker_options(config: dict, inputs: dict, max_tiles: int) -> dict:
    """Exercise worker option setup without a CUDA process."""
    wire_config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in config.items()
    }
    messages = [
        {
            "command": "init",
            "config": wire_config,
            "source_contract": inputs["source_contract"],
            "target_lulc": inputs["target_lulc"],
            "slot": [0, "GPU-A", 0],
        },
        {"command": "stop"},
    ]
    commands = StringIO("".join(json.dumps(row) + "\n" for row in messages))
    events = StringIO()
    worker.serve(commands, events)
    ready = json.loads(events.getvalue())
    np.testing.assert_equal(ready["event"], "ready")
    np.testing.assert_equal(max_tiles, 1)
    return {
        "slots": [(0, "GPU-A", 0)],
        "model_identity": ready["model_identity"],
        "options": ready["options"],
        "summary": {
            "requested_devices": -1,
            "visible_devices": 1,
            "usable_devices": 1,
            "jobs_per_device": 1,
            "worker_count": 1,
            "workers": [
                {
                    "device": 0,
                    "uuid": "GPU-A",
                    "job": 0,
                    "pid": ready["pid"],
                }
            ],
        },
    }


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
    monkeypatch.setattr(device_utils, "verify_device", Mock())
    monkeypatch.setattr(worker, "configure_stream", Mock())
    start = Mock(side_effect=worker_options)
    close = Mock()
    monkeypatch.setattr(parallel, "start", start, raising=False)
    monkeypatch.setattr(parallel, "close", close, raising=False)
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
    if mode == "defaults":
        start.assert_called_once()
        close.assert_called_once()
        np.testing.assert_equal(report["parallel"]["worker_count"], 1)
    else:
        start.assert_not_called()
        close.assert_not_called()


FAKE_WORKER = """
import json
import os
from pathlib import Path
import sys
import time

mode, gate = sys.argv[1], Path(sys.argv[2])
init = json.loads(sys.stdin.readline())
device, uuid, job = init['slot']
identity = {'package_id': 'package-id', 'inference_id': 'inference-id'}
print(json.dumps(dict(event='ready', pid=os.getpid(), slot=init['slot'],
                      model_identity=identity, options={'torch_threads': 4})),
      flush=True)
for line in sys.stdin:
    task = json.loads(line)
    if task['command'] == 'stop':
        break
    record = task['record']
    year, source = task['year'], task['source']
    began = time.monotonic()
    if year == 2023 and device == 0:
        deadline = time.monotonic() + 10
        while not gate.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not gate.exists() or mode == 'fatal':
            sys.exit(17)
    failed = mode == 'failed' and year == 2023 and device == 0
    status = 'failed' if failed else 'written'
    print(f'tile={source} status={status}', file=sys.stderr, flush=True)
    if not failed:
        for key in ('class_output', 'prob_output'):
            dest = Path(record[key])
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b'complete')
        record['published_monotonic'] = time.monotonic()
    record.update(status=status, error='bad tile' if failed else None,
                  valid_pixels=0 if failed else 17, device=device, uuid=uuid,
                  job=job, pid=os.getpid(), processing_started_monotonic=began,
                  processing_until_return_seconds=time.monotonic()-began)
    print(json.dumps(dict(event='result', source=source, year=year,
                          status=status, record=record)), flush=True)
"""


class _WorkerPipeOptions(TypedDict):
    stdin: int
    stdout: int
    stderr: int
    text: bool
    encoding: str
    errors: str
    bufsize: int
    env: dict[str, str]


def fake_workers(
    monkeypatch: pytest.MonkeyPatch, gate: Path, mode: str
) -> tuple[list[str], list[subprocess.Popen[str]], list[str]]:
    """Inject JSON children while keeping the real scheduler."""
    trace: list[str] = []
    returned: list[str] = []
    children: list[subprocess.Popen[str]] = []
    popen = subprocess.Popen
    original_batch = parallel.run_batch

    def launch(
        args: list[str],
        *,
        stdin: int,
        stdout: int,
        stderr: int,
        text: bool,
        encoding: str,
        errors: str,
        bufsize: int,
        env: dict[str, str],
    ) -> subprocess.Popen[str]:
        np.testing.assert_equal(
            args[-3:], ["-m", "predictor.worker", "--serve"]
        )
        options: _WorkerPipeOptions = {
            "stdin": stdin,
            "stdout": stdout,
            "stderr": stderr,
            "text": text,
            "encoding": encoding,
            "errors": errors,
            "bufsize": bufsize,
            "env": env,
        }
        process = popen(
            [sys.executable, "-u", "-c", FAKE_WORKER, mode, str(gate)],
            **options,
        )
        if process.stdin is None:
            pytest.fail("Expected worker command pipe")
        write = process.stdin.write

        def record_command(line: str) -> int:
            message = json.loads(line)
            if message["command"] == "tile":
                trace.append(f"send:{message['year']}")
            return write(line)

        monkeypatch.setattr(process.stdin, "write", record_command)
        children.append(process)
        return process

    def read_results(pool: dict, tasks: list[dict]) -> Iterator[dict]:
        for result in original_batch(pool, tasks):
            trace.append(f"recv:{result['year']}")
            returned.append(result["source"])
            if result["year"] == 2023 and result["record"]["device"] == 1:
                gate.touch()
            yield result

    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(parallel, "run_batch", read_results, raising=False)
    monkeypatch.setattr(
        device_utils,
        "visible_devices",
        lambda: [(0, "GPU-A"), (1, "GPU-B"), (2, "GPU-C")],
    )
    monkeypatch.setattr(device_utils, "probe", Mock())
    return trace, children, returned


def check_parallel_summary(
    root: Path, children: list[subprocess.Popen[str]]
) -> dict:
    """Verify the recorded pool, its bound and process cleanup."""
    np.testing.assert_equal(len(children), 2)
    np.testing.assert_equal(
        all(child.poll() is not None for child in children), True
    )
    summary = json.loads((root / ".state/run_summary.json").read_text("utf-8"))
    counts = summary["parallel"]
    np.testing.assert_equal(counts["requested_devices"], -1)
    np.testing.assert_equal(counts["visible_devices"], 3)
    np.testing.assert_equal(counts["usable_devices"], 3)
    np.testing.assert_equal(counts["jobs_per_device"], 4)
    np.testing.assert_equal(counts["worker_count"], 2)
    np.testing.assert_equal(
        counts["workers"],
        [
            {"device": 0, "uuid": "GPU-A", "job": 0, "pid": children[0].pid},
            {"device": 1, "uuid": "GPU-B", "job": 0, "pid": children[1].pid},
        ],
    )
    return summary


def check_parallel_records(
    root: Path,
    summary: dict,
    mode: str,
    source: Path,
    extra: Path,
    later: Path,
    trace: list[str],
    returned: list[str],
) -> None:
    """Verify completion records, ordering and log provenance."""
    completed = json.loads(
        (root / ".state/2023/completion.json").read_text("utf-8")
    )
    np.testing.assert_equal(completed[str(extra)]["status"], "written")
    np.testing.assert_equal(
        completed[str(extra)]["input_identity"]["path"], "2023/33N/tile.tif"
    )
    np.testing.assert_equal(list(root.glob("log*")), [root / "log"])
    log = (root / "log").read_text("utf-8")
    np.testing.assert_equal(
        all(s in log for s in ("device=1", "job=0", "pid=", str(extra))), True
    )
    if mode == "fatal":
        np.testing.assert_equal(trace, ["send:2023", "send:2023", "recv:2023"])
        np.testing.assert_equal(returned, [str(extra)])
        np.testing.assert_equal(
            (root / ".state/2024/completion.json").exists(), False
        )
        np.testing.assert_equal(summary["status"], "中断")
        np.testing.assert_equal("17" in str(summary["errors"]), True)
        return

    np.testing.assert_equal(
        trace,
        [
            "send:2023",
            "send:2023",
            "recv:2023",
            "recv:2023",
            "send:2024",
            "recv:2024",
        ],
    )
    np.testing.assert_equal(returned, [str(extra), str(source), str(later)])
    np.testing.assert_equal(set(completed), {str(source), str(extra)})
    np.testing.assert_equal(completed[str(source)]["status"], mode)
    np.testing.assert_equal(
        completed[str(source)]["input_identity"]["path"], "2023/32N/tile.tif"
    )
    np.testing.assert_equal(
        [row["year"] for row in summary["years"]], [2023, 2024]
    )
    np.testing.assert_equal(
        [row["source"] for row in summary["years"][0]["files"]],
        [str(source), str(extra)],
    )
    np.testing.assert_equal(summary["years"][1]["counts"]["written"], 1)
    np.testing.assert_equal(
        all(s in log for s in ("device=0", "job=0", "pid=", str(source))), True
    )


@pytest.mark.parametrize("mode", ["written", "failed", "fatal"])
def test_year_barrier_and_single_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Keep records and year order despite reversed result arrival."""
    config, load = fresh_run_config(tmp_path, monkeypatch)
    load.side_effect = AssertionError("unexpected parent model load")
    source = config["INPUT_ROOT"] / "2023/32N/tile.tif"
    extra = config["INPUT_ROOT"] / "2023/33N/tile.tif"
    extra.parent.mkdir()
    shutil.copyfile(source, extra)
    later = config["INPUT_ROOT"] / "2024/32N/tile.tif"
    root = tmp_path / "parallel prediction"
    config.update(OUTPUT_DIR=root, N_DEVICES=-1, N_JOBS=4, YEARS=[2023, 2024])
    snapshot = deepcopy(config)
    trace, children, returned = fake_workers(
        monkeypatch, tmp_path / "second-result-received", mode
    )
    discover = Mock(wraps=reader.discover_input_tiles)
    monkeypatch.setattr(reader, "discover_input_tiles", discover)

    if mode == "fatal":
        with pytest.raises(device_utils.WorkerFailure, match="17"):
            pipeline.run(config)
    elif mode == "failed":
        with pytest.raises(RuntimeError, match="bad tile"):
            pipeline.run(config)
    else:
        pipeline.run(config)

    np.testing.assert_equal(config, snapshot)
    load.assert_not_called()
    discover.assert_called_once()
    summary = check_parallel_summary(root, children)
    check_parallel_records(
        root, summary, mode, source, extra, later, trace, returned
    )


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
    class_path = path.with_name(f"{path.stem}_class.tif")
    prob_path = path.with_name(f"{path.stem}_prob.tif")
    with (
        rasterio.open(class_path) as classes,
        rasterio.open(prob_path) as probabilities,
    ):
        np.testing.assert_equal(
            (classes.width, classes.height, classes.count), (7, 5, 1)
        )
        np.testing.assert_equal(
            (probabilities.width, probabilities.height, probabilities.count),
            (7, 5, len(CODES)),
        )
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
            np.testing.assert_array_equal(
                np.concatenate(
                    (
                        probabilities.read(window=window),
                        classes.read(window=window),
                    )
                ),
                expected,
            )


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
        YEARS=[2024], OUTPUT_DIR=Path(explicit) if explicit else None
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
    paths = [root / "2024/32N/tile_class.tif", root / "2024/32N/tile_prob.tif"]
    np.testing.assert_equal(set(root.rglob("*.tif")), set(paths))
    for path in paths:
        with rasterio.open(path) as output:
            np.testing.assert_equal(
                output.tags()["package_id"],
                report["model_identity"]["package_id"],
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
@pytest.mark.parametrize("use_parallel", [False, True])
def test_existing_output_rejected_before_loading_or_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    use_parallel: bool,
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
    start = Mock(side_effect=AssertionError("unexpected worker startup"))
    visible = Mock(side_effect=AssertionError("unexpected GPU discovery"))
    monkeypatch.setattr(parallel, "start", start, raising=False)
    monkeypatch.setattr(device_utils, "visible_devices", visible)
    execute = pipeline.run if use_parallel else run_fresh
    with pytest.raises(FileExistsError):
        execute(config)
    load.assert_not_called()
    start.assert_not_called()
    visible.assert_not_called()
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


@pytest.mark.parametrize(
    ("requested", "expected", "outside"),
    [
        (None, [2022, 2023, 2024, 2025], [2023, 2025]),
        ([2022, 2024], [2022, 2024], []),
        (
            [2025, 2023, 2024, 2026, 2023],
            [2023, 2024, 2025],
            [2023, 2025, 2026],
        ),
        ([2028], [], [2028]),
    ],
)
def test_requested_years_and_extrapolation_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    requested: list[int] | None,
    expected: list[int],
    outside: list[int],
) -> None:
    """Predict selected years and warn once about extrapolation."""
    config, load = fresh_run_config(tmp_path, monkeypatch)
    root = tmp_path / "selected years"
    (config["MODEL_PATH"] / "supported_years.json").write_text(
        "[2022,2024]", encoding="utf-8"
    )
    inputs = config["INPUT_ROOT"]
    source = inputs / "2024/32N/tile.tif"
    for relative in (
        "2025/32N/tile.tif",
        "2026/33N/other.tif",
        "2027/32N/incomplete.tmp.tif",
    ):
        path = inputs / relative
        path.parent.mkdir(parents=True)
        shutil.copyfile(source, path)
    config.update(YEARS=requested, UTM_ZONES=["32N"], OUTPUT_DIR=root)
    report = run_fresh(config)
    np.testing.assert_equal(load.call_count, int(bool(expected)))
    np.testing.assert_equal(bool(report.get("no_input_tiles")), not expected)
    np.testing.assert_equal(report["status"], "完成")
    np.testing.assert_equal([row["year"] for row in report["years"]], expected)
    np.testing.assert_equal(
        [row["counts"]["written"] for row in report["years"]],
        [1] * len(expected),
    )
    np.testing.assert_equal((root / "log").is_file(), True)
    np.testing.assert_equal((root / ".state/run_summary.json").is_file(), True)
    np.testing.assert_equal(
        {p.relative_to(root).as_posix() for p in root.rglob("*.tif")},
        {
            f"{year}/32N/tile_{kind}.tif"
            for year in expected
            for kind in ("class", "prob")
        },
    )
    log = (root / "log").read_text(encoding="utf-8")
    warnings = [
        line.partition(" thread=MainThread ")[2]
        for line in log.splitlines()
        if " WARNING " in line
    ]
    expected_warnings = []
    if outside:
        expected_warnings.append(
            "Prediction years outside supported years (extrapolation): "
            f"{outside}"
        )
    if not expected:
        expected_warnings.append("No input tiles found")
        np.testing.assert_equal(
            {
                p.relative_to(root).as_posix()
                for p in root.rglob("*")
                if p.is_dir()
            },
            {".state"},
        )
    np.testing.assert_equal(warnings, expected_warnings)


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
        YEARS=[2028] if mode == "two_cleanup_errors" else [2024],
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
