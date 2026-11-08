# Copyright (c) 2026 mapping contributors.
"""HDD年度编排、身份恢复及记录的CPU检查，不加载真实模型或使用GPU."""

import faulthandler
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from autogluon.tabular import TabularPredictor
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from test_predictor_gpu_window import make_state
import torch

from predictor import auditor
from predictor import pipeline


def write_source(path, empty=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.ones((65, 3, 5), dtype=np.int8)
    values[-1] = 2
    values[-1, 0, 0] = 11
    values[0, 0, 1] = -128
    values[:64, 1, 1] = 0
    if empty:
        values[:64] = 0
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        count=65,
        dtype="int8",
        nodata=-128,
        width=5,
        height=3,
        crs="EPSG:32633",
        transform=from_origin(100, 200, 10, 10),
    ) as source:
        source.write(values)
        source.descriptions = (*(f"A{i:02d}" for i in range(64)), "LULC")
    return path


@pytest.fixture(autouse=True)
def cpu_diagnostics(monkeypatch):
    monkeypatch.setattr(faulthandler, "dump_traceback_later", Mock())
    monkeypatch.setattr(faulthandler, "cancel_dump_traceback_later", Mock())
    monkeypatch.setattr(torch.cuda, "is_initialized", Mock(return_value=False))
    monkeypatch.setattr(torch, "set_num_threads", Mock())


def data_contracts():
    source = {
        "feature_names": tuple(f"A{i:02d}" for i in range(64)),
        "dtype": "int8",
        "nodata": -128,
        "valid_lulc": (2, 11),
    }
    encoding = {
        "dtype": "int16",
        "nodata": -32768,
        "scale": 10000,
        "block_size": 1024,
    }
    return source, encoding


@pytest.fixture
def annual(tmp_path):
    labels = {"Alnus": 1, "Betula": 2, "Fagus": 3, "background": 0}
    source_contract, encoding_contract = data_contracts()

    def predict(data, **_kwargs):
        return pd.DataFrame(
            np.tile([0.1, 0.2, 0.3, 0.4], (len(data), 1)),
            index=data.index,
            columns=labels,
        )

    prediction = Mock(side_effect=predict)
    model = SimpleNamespace(predict_proba=prediction, unpersist=Mock())
    context = {
        "predictor": model,
        "processor_state": None,
        "source_contract": source_contract,
        "encoding_contract": encoding_contract,
        "predict_proba_fn": prediction,
        "class_codes": labels,
        "dataset_tags": pipeline.build_dataset_tags(
            labels, Path("model/autogluon"), "genus", "tree"
        ),
        "input_root": tmp_path / "input",
        "output_root": tmp_path / "output",
        "run_timestamp": "stamp",
        "target_lulc": 2,
        "window_size": 2,
        "batch_size": 3,
        "enable_year_end_audit": False,
        "task_dir": tmp_path / ".tmp/predictor-test",
        "model_identity": {
            "model": "fixed_c03",
            "child": "S1F7",
            "precision": "fp16",
        },
        "options": None,
    }
    source = write_source(context["input_root"] / "2024/33N/tile.tif")
    return source, context, context["output_root"] / "stamp/.state"


def test_process_record_counts_and_atomic_publication(annual, monkeypatch):
    source, context, _ = annual
    output = pipeline.relative_output_path(
        source, context["input_root"], context["output_root"], "stamp"
    )
    handles = []
    original_open, original_replace = rasterio.open, Path.replace
    original_identity = pipeline.source_identity

    def opened(*args, **kwargs):
        result = original_open(*args, **kwargs)
        handles.append(result)
        return result

    def publish(path, target):
        assert all(handle.closed for handle in handles)
        return original_replace(path, target)

    monkeypatch.setattr(rasterio, "open", opened)
    monkeypatch.setattr(Path, "replace", publish)
    record = {}
    tile_context = {
        "predictor": context["predictor"],
        "target_lulc": 2,
        "class_codes": context["class_codes"],
        "source_contract": context["source_contract"],
        "encoding_contract": context["encoding_contract"],
        "dataset_tags": context["dataset_tags"],
        "overwrite": False,
        "input_root": context["input_root"],
        "window_size": 2,
        "batch_size": 3,
        "predict_proba_fn": context["predict_proba_fn"],
    }
    before = tile_context.copy()
    result = pipeline.process_tile(source, output, tile_context, record=record)
    assert tile_context == before
    assert result == ("written", None)
    assert record["valid_pixels"] == 12 and record["status"] == "written"
    assert record["input_identity"] == original_identity(
        source, context["input_root"]
    )
    assert output.is_file() and not output.with_name("tile.tmp.tif").exists()


def test_audit_sample_error_survives_logging_failure(tmp_path, monkeypatch):
    manifest = tmp_path / "audit_samples.json"
    manifest.mkdir()
    with pytest.raises(OSError) as expected:
        manifest.read_text(encoding="utf-8")
    for name in ("exception", "error"):
        monkeypatch.setattr(
            logging.Logger, name, Mock(side_effect=OSError("log failed"))
        )
    errors = []
    samples, report = auditor.prepare_year_audit(
        2024, [], tmp_path, {"enable_year_end_audit": True}, errors=errors
    )
    assert samples is None
    assert report["failed"] == 1 and report["error"] == str(expected.value)
    assert errors == [{"stage": "audit_samples", "error": str(expected.value)}]


@pytest.mark.parametrize("empty_kind", ["zero_features", "no_target_lulc"])
def test_empty_record_has_zero_valid_pixels_and_no_formal_publication(
    annual, empty_kind
):
    source, context, _ = annual
    if empty_kind == "zero_features":
        write_source(source, empty=True)
    else:
        with rasterio.open(source, "r+") as dataset:
            dataset.write(np.full((3, 5), 11, dtype=np.int8), 65)
    output = pipeline.relative_output_path(
        source, context["input_root"], context["output_root"], "stamp"
    )
    output.parent.mkdir(parents=True)
    output.write_bytes(b"stale old output")
    record = {"model_identity": context["model_identity"]}
    assert pipeline.process_tile(
        source,
        output,
        {
            "predictor": context["predictor"],
            "target_lulc": 2,
            "class_codes": context["class_codes"],
            "source_contract": context["source_contract"],
            "encoding_contract": context["encoding_contract"],
            "dataset_tags": context["dataset_tags"],
            "overwrite": True,
            "input_root": context["input_root"],
            "window_size": 2,
            "batch_size": 3,
            "predict_proba_fn": context["predict_proba_fn"],
        },
        record=record,
    ) == ("skipped", "no valid target pixels")
    assert record["status"] == "empty" and record["valid_pixels"] == 0
    assert "published_monotonic" not in record and not output.exists()
    assert not output.with_name("tile.tmp.tif").exists()
    context["predict_proba_fn"].assert_not_called()
    assert auditor.completion_matches(
        record, record["input_identity"], context["model_identity"], output
    )


@pytest.mark.parametrize(
    "error",
    [
        OSError("model IO"),
        RuntimeError("CUDA OOM"),
        ValueError("bad probability"),
    ],
)
@pytest.mark.parametrize("use_callback", [False, True])
def test_prediction_failure_records_error_cleans_temp_and_keeps_old_output(
    annual, error, use_callback
):
    source, context, _ = annual
    output = pipeline.relative_output_path(
        source, context["input_root"], context["output_root"], "stamp"
    )
    output.parent.mkdir(parents=True)
    output.write_bytes(b"old formal output")
    context["predict_proba_fn"].side_effect = error
    record = {}
    with pytest.raises(type(error)) as caught:
        pipeline.process_tile(
            source,
            output,
            {
                "predictor": context["predictor"],
                "target_lulc": 2,
                "class_codes": context["class_codes"],
                "source_contract": context["source_contract"],
                "encoding_contract": context["encoding_contract"],
                "dataset_tags": context["dataset_tags"],
                "overwrite": True,
                "input_root": context["input_root"],
                "window_size": 2,
                "batch_size": 3,
                "predict_proba_fn": context["predict_proba_fn"]
                if use_callback
                else None,
            },
            record=record,
        )
    assert caught.value is error
    assert record["status"] == "failed" and record["error"] == str(error)
    assert output.read_bytes() == b"old formal output"
    assert not output.with_name("tile.tmp.tif").exists()


@pytest.mark.parametrize("selected", [True, False])
def test_optional_gpu_handoff_preserves_pixel_count(annual, selected):
    source, context, _ = annual
    output = pipeline.relative_output_path(
        source, context["input_root"], context["output_root"], "stamp"
    )
    network = Mock(
        side_effect=lambda x, _: torch.zeros(
            (len(x), 1, 4), dtype=torch.float32
        )
    )
    state = make_state(network=network)
    options = {
        "raw_gpu": True,
        "post_gpu": False,
        "decode_threads": 2,
        "write_threads": 1,
        "zstd_level": 1,
    }
    record = {}
    assert pipeline.process_tile(
        source,
        output,
        {
            "predictor": context["predictor"],
            "target_lulc": 2,
            "class_codes": context["class_codes"],
            "source_contract": context["source_contract"],
            "encoding_contract": context["encoding_contract"],
            "dataset_tags": context["dataset_tags"],
            "overwrite": True,
            "input_root": context["input_root"],
            "window_size": 2,
            "batch_size": 3,
            "predict_proba_fn": context["predict_proba_fn"],
            "processor_state": state if selected else None,
            "options": options,
        },
        record=record,
    ) == ("written", None)
    assert record["valid_pixels"] == 12
    assert type(record["valid_pixels"]) is int
    assert bool(network.call_count) is selected
    if selected:
        context["predict_proba_fn"].assert_not_called()


@pytest.mark.parametrize("change", ["input", "model"])
def test_orphan_output_is_recomputed_then_matching_record_resumes(
    annual, change
):
    source, context, state_dir = annual
    output = pipeline.relative_output_path(
        source, context["input_root"], context["output_root"], "stamp"
    )
    output.parent.mkdir(parents=True)
    output.write_bytes(b"orphan same-name file")
    first = pipeline.run_year(2024, [source], context, state_dir / "2024")
    assert (
        first["counts"]["written"] == 1
        and output.read_bytes() != b"orphan same-name file"
    )
    saved = json.loads(
        (state_dir / "2024/completion.json").read_text(encoding="utf-8")
    )[str(source)]
    assert (
        saved["valid_pixels"] == 12
        and saved["model_identity"] == context["model_identity"]
    )
    context["predict_proba_fn"].reset_mock()
    resumed = pipeline.run_year(2024, [source], context, state_dir / "2024")
    assert resumed["counts"]["resumed"] == 1
    context["predict_proba_fn"].assert_not_called()
    if change == "input":
        stat = source.stat()
        os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000000))
    else:
        context["model_identity"] = {"model": "changed source model"}
    repeated = pipeline.run_year(2024, [source], context, state_dir / "2024")
    assert (
        repeated["counts"]["written"] == 1
        and repeated["counts"]["resumed"] == 0
    )
    assert context["predict_proba_fn"].call_count > 0


def test_legal_empty_completion_resumes_without_model_calls(annual):
    source, context, state_dir = annual
    write_source(source, empty=True)
    first = pipeline.run_year(2024, [source], context, state_dir / "2024")
    second = pipeline.run_year(2024, [source], context, state_dir / "2024")
    assert first["counts"]["empty"] == 1 and second["counts"]["resumed"] == 1
    context["predict_proba_fn"].assert_not_called()


def test_disabled_year_audit_never_samples_reads_or_predicts_for_audit(
    annual, monkeypatch
):
    source, context, state_dir = annual
    output = pipeline.relative_output_path(
        source, context["input_root"], context["output_root"], "stamp"
    )
    original_open = rasterio.open
    audit_reads = []

    def open_checked(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if Path(path) == output and mode == "r":
            audit_reads.append(path)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(rasterio, "open", open_checked)
    report = pipeline.run_year(2024, [source], context, state_dir / "2024")
    assert (
        report["audit"]["sampled"]
        == report["audit"]["audited"]
        == report["audit"]["failed"]
        == 0
    )
    assert not (state_dir / "2024/audit_samples.json").exists()
    assert not audit_reads
    calls = context["predict_proba_fn"].call_args_list
    assert sum(len(call.args[0]) for call in calls) == 12


def test_sample_manifest_precedes_processing_and_audit_follows_publication(
    annual, monkeypatch
):
    source, context, state_dir = annual
    second = write_source(source.with_name("second.tif"))
    context["enable_year_end_audit"] = True
    manifest = state_dir / "2024/audit_samples.json"
    stages = []
    original_open, original_replace = rasterio.open, Path.replace
    output_root = context["output_root"]

    def observed_open(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        location = Path(path)
        if mode == "r" and location in (source, second):
            assert manifest.is_file()
            stages.append("source")
        if mode == "w" and location.suffix == ".tif":
            assert manifest.is_file()
        if mode == "r" and output_root in location.parents:
            assert stages.count("published") == 2
            stages.append("audit")
        return original_open(path, *args, **kwargs)

    def observed_replace(path, target):
        result = original_replace(path, target)
        if Path(target).suffix == ".tif":
            stages.append("published")
        return result

    monkeypatch.setattr(rasterio, "open", observed_open)
    monkeypatch.setattr(Path, "replace", observed_replace)
    report = pipeline.run_year(
        2024, [source, second], context, state_dir / "2024"
    )
    assert stages.count("published") == 2
    assert stages.count("audit") == 2
    assert stages.index("source") < stages.index("published")
    assert stages.index("audit") > max(
        index for index, stage in enumerate(stages) if stage == "published"
    )
    assert report["audit"]["audited"] == report["audit"]["passed"] == 2


def test_file_and_audit_errors_do_not_prevent_next_year(annual, monkeypatch):
    source, context, state_dir = annual
    previous = write_source(context["input_root"] / "2023/33N/earlier.tif")
    bad = previous.with_name("bad.tif")
    bad.write_bytes(b"corrupt TIFF")
    context["enable_year_end_audit"] = True
    target = pipeline.relative_output_path(
        previous, context["input_root"], context["output_root"], "stamp"
    )
    original_open = rasterio.open

    def fail_audit_output(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if Path(path) == target and mode == "r":
            target.unlink()
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(rasterio, "open", fail_audit_output)
    report = pipeline.run_years([source, previous, bad], context, state_dir)
    assert report["status"] == "完成但有错误" and report["errors"]
    assert [year["year"] for year in report["years"]] == [2023, 2024]
    assert report["years"][0]["counts"]["failed"] == 1
    assert report["years"][0]["audit"]["failed"] == 2
    assert not target.exists()
    assert report["years"][1]["counts"]["written"] == 1
    assert Path(report["years"][1]["files"][0]["output"]).is_file()


def test_corrupt_year_state_is_preserved_and_next_year_continues(annual):
    source, context, state_dir = annual
    previous = write_source(context["input_root"] / "2023/33N/earlier.tif")
    bad_state = state_dir / "2023/completion.json"
    bad_state.parent.mkdir(parents=True)
    bad_state.write_text("{", encoding="utf-8")
    report = pipeline.run_years([source, previous], context, state_dir)
    assert report["errors"][0]["year"] == 2023 and bad_state.read_text() == "{"
    assert report["years"][-1]["year"] == 2024
    assert report["years"][-1]["counts"]["written"] == 1


def test_fatal_cuda_saves_partial_record_and_stops_later_year(annual):
    source, context, state_dir = annual
    previous = write_source(context["input_root"] / "2023/33N/earlier.tif")
    with rasterio.open(previous, "r+") as dataset:
        lulc = dataset.read(65)
        lulc[2, 2] = 11
        dataset.write(lulc, 65)
    error = RuntimeError("CUDA error: device-side assert")
    context["window_size"] = 3
    calls = []

    def predict_then_fail(data, **_kwargs):
        calls.append(len(data))
        if len(calls) == 3:
            raise error
        return pd.DataFrame(
            np.tile([0.1, 0.2, 0.3, 0.4], (len(data), 1)),
            index=data.index,
            columns=context["class_codes"],
        )

    context["predict_proba_fn"].side_effect = predict_then_fail
    with pytest.raises(RuntimeError) as caught:
        pipeline.run_years([source, previous], context, state_dir)
    assert caught.value is error and calls == [3, 2, 3]
    record = json.loads(
        (state_dir / "2023/completion.json").read_text(encoding="utf-8")
    )[str(previous)]
    assert record["status"] == "failed" and record["valid_pixels"] == 5
    assert (
        record["error"] == str(error) and record["input_identity"]["size"] > 0
    )
    assert not (state_dir / "2024/completion.json").exists()
    run = json.loads(
        (state_dir / "run_summary.json").read_text(encoding="utf-8")
    )
    assert run["status"] == "中断" and run["years"][0]["counts"]["failed"] == 1


def test_model_identity_hashes_selected_fold_and_ignores_unused_folds(
    tmp_path,
):
    model_path = tmp_path / "autogluon"
    selection = {
        "model": "c03",
        "child": "S1F7",
        "precision": "fp16",
        "labels": ["Alnus", "background"],
    }
    for name in (
        "learner.pkl",
        "metadata.json",
        "supported_years.json",
        "models/trainer.pkl",
        "models/c03/model.pkl",
        "models/c03/S1F7/model.pkl",
        "models/c03/S1F1/model.pkl",
    ):
        path = model_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    context = {
        "processor_state": {"selection": selection},
        "class_codes": {"Alnus": 1, "background": 0},
        "dataset_tags": {"inference_child": "S1F7"},
    }
    first = auditor.build_model_identity(model_path, context)
    assert "models/c03/S1F7/model.pkl" in first["source_files_sha256"]
    assert "models/c03/S1F1/model.pkl" not in first["source_files_sha256"]
    assert first["selection"] == selection and first["labels"] == [
        "Alnus",
        "background",
    ]
    (model_path / "models/c03/S1F1/model.pkl").write_bytes(
        b"changed unused fold"
    )
    assert auditor.build_model_identity(model_path, context) == first
    (model_path / "models/c03/S1F7/model.pkl").write_bytes(
        b"changed actual fold"
    )
    assert auditor.build_model_identity(model_path, context) != first


def test_full_model_identity_walks_only_best_model_dependencies(tmp_path):
    model_path = tmp_path / "autogluon"
    for name in (
        "metadata.json",
        "models/trainer.pkl",
        "models/ensemble/model.pkl",
        "models/base/model.pkl",
        "models/base/S1F1/model.pkl",
        "models/other/model.pkl",
        "models/shared/model.pkl",
        "models/unused/model.pkl",
    ):
        path = model_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    dependencies = {
        "ensemble": ["base", "other"],
        "base": ["shared"],
        "other": ["shared"],
        "shared": [],
    }
    info = Mock(
        side_effect=lambda name: (
            {"stacker_info": {"base_model_names": dependencies[name]}}
            if dependencies[name]
            else {}
        )
    )
    context = {
        "predictor": SimpleNamespace(model_best="ensemble", model_info=info),
        "processor_state": None,
        "class_codes": {"Alnus": 1, "background": 0},
        "dataset_tags": {},
    }
    identity = auditor.build_model_identity(model_path, context)
    assert identity["selection"] is None
    assert "models/base/S1F1/model.pkl" in identity["source_files_sha256"]
    assert "models/unused/model.pkl" not in identity["source_files_sha256"]
    assert "models/other/model.pkl" in identity["source_files_sha256"]
    assert "models/shared/model.pkl" in identity["source_files_sha256"]
    assert sorted(call.args[0] for call in info.call_args_list) == sorted(
        dependencies
    )


def setup_main(annual, monkeypatch, tmp_path, tiles):
    _, context, state_dir = annual
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PREDICTOR_SELECTION", raising=False)
    model_dir = tmp_path / "sync/predictors/stamp/autogluon"
    model_file = model_dir / "models/ensemble/model.pkl"
    model_file.parent.mkdir(parents=True)
    model_file.write_bytes(b"fitted ensemble")
    (model_dir / "models/trainer.pkl").write_bytes(b"trainer")
    years = sorted(
        {
            int(tile.relative_to(context["input_root"]).parts[0])
            for tile in tiles
        }
    )
    (model_dir / "supported_years.json").write_text(
        json.dumps(years), encoding="utf-8"
    )
    model = context["predictor"]
    model.problem_type = "multiclass"
    model.features = Mock(
        return_value=list(context["source_contract"]["feature_names"])
    )
    model.class_labels = list(context["class_codes"])
    model.model_best = "ensemble"
    model.model_info = Mock(return_value={})
    model.persist = Mock(return_value=["ensemble"])
    model.model_names = Mock(return_value=["ensemble"])
    load = Mock(return_value=model)
    monkeypatch.setattr(TabularPredictor, "load", load)
    monkeypatch.setattr(torch.cuda, "is_available", Mock(return_value=True))
    monkeypatch.setattr(
        torch.cuda, "get_device_name", Mock(return_value="cpu")
    )
    config = {
        "MODEL_DIR": "stamp",
        "INPUT_ROOT": context["input_root"],
        "OUTPUT_ROOT": context["output_root"],
        "UTM_ZONES": [],
        "TARGET_LEVEL": "genus",
        "MODEL_GROUP": "tree",
        "READ_WINDOW_SIZE": 2,
        "PREDICTION_BATCH_SIZE": 3,
        "PERSIST_MAX_MEMORY": 0.4,
    }
    options = {
        "raw_gpu": False,
        "post_gpu": False,
        "pipeline": False,
        "enable_year_end_audit": False,
        "torch_threads": 1,
    }
    diagnostics = {"traceback_delay_seconds": 0, "cuda_synchronize": False}
    handlers = tuple(logging.getLogger("predictor").handlers)
    return {
        "config": config,
        "options": options,
        "diagnostics": diagnostics,
        "state_dir": state_dir,
        "load": load,
        "model": model,
        "handlers": handlers,
    }


def test_main_reuses_one_loaded_model_across_years_and_cleans_only_own_task(
    annual, monkeypatch, tmp_path
):
    source, context, _ = annual
    earlier = write_source(context["input_root"] / "2023/33N/earlier.tif")
    prepared = setup_main(annual, monkeypatch, tmp_path, [source, earlier])
    unrelated = tmp_path / ".tmp/other-task/keep.txt"
    unrelated.parent.mkdir(parents=True)
    unrelated.write_text("keep", encoding="utf-8")
    returned = pipeline.run(
        prepared["config"],
        options=prepared["options"],
        diagnostics=prepared["diagnostics"],
    )
    report = json.loads(
        (prepared["state_dir"] / "run_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert returned == report
    assert report["status"] == "完成" and [
        item["year"] for item in report["years"]
    ] == [2023, 2024]
    assert all(item["counts"]["written"] == 1 for item in report["years"])
    assert (
        not Path(report["temporary_directory"]).exists()
        and unrelated.read_text(encoding="utf-8") == "keep"
    )
    prepared["load"].assert_called_once()
    prepared["model"].persist.assert_called_once()
    prepared["model"].unpersist.assert_called_once()
    assert (
        tuple(logging.getLogger("predictor").handlers) == prepared["handlers"]
    )


def test_main_finishes_later_year_before_nonzero_error_exit(
    annual, monkeypatch, tmp_path
):
    source, context, _ = annual
    bad = context["input_root"] / "2023/33N/bad.tif"
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"not a TIFF")
    prepared = setup_main(annual, monkeypatch, tmp_path, [source, bad])
    with pytest.raises(RuntimeError, match="年度处理或审核存在错误"):
        pipeline.run(
            prepared["config"],
            options=prepared["options"],
            diagnostics=prepared["diagnostics"],
        )
    report = json.loads(
        (prepared["state_dir"] / "run_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["status"] == "完成但有错误"
    assert (
        report["years"][-1]["year"] == 2024
        and report["years"][-1]["counts"]["written"] == 1
    )
    assert not Path(report["temporary_directory"]).exists()
    prepared["load"].assert_called_once()
    prepared["model"].persist.assert_called_once()


def test_main_model_load_failure_preserves_report_and_cleans_task(
    annual, monkeypatch, tmp_path
):
    source, _, _ = annual
    prepared = setup_main(annual, monkeypatch, tmp_path, [source])
    error = RuntimeError("model load failed")
    prepared["load"].side_effect = error
    with pytest.raises(RuntimeError) as caught:
        pipeline.run(
            prepared["config"],
            options=prepared["options"],
            diagnostics=prepared["diagnostics"],
        )
    assert caught.value is error
    report = json.loads(
        (prepared["state_dir"] / "run_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert (
        report["status"] == "中断"
        and report["errors"][0]["stage"] == "startup"
    )
    assert not Path(report["temporary_directory"]).exists()
    prepared["model"].persist.assert_not_called()
    assert (
        tuple(logging.getLogger("predictor").handlers) == prepared["handlers"]
    )


def test_cleanup_refuses_outside_task_and_keeps_tmp_root(tmp_path):
    outside = tmp_path / "not-a-task"
    outside.mkdir()
    with pytest.raises(RuntimeError, match="拒绝清理"):
        pipeline.cleanup_task_directory(outside, tmp_path)
    assert outside.exists()
    own = tmp_path / ".tmp/predictor-owned"
    own.mkdir(parents=True)
    (own / "state.tmp").write_text("owned")
    pipeline.cleanup_task_directory(own, tmp_path)
    assert not own.exists() and own.parent.exists() and outside.exists()
