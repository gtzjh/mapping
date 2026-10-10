"""Synthetic acceptance checks for the serial multiclass raster entry point."""

import ast
import inspect
import json
import logging
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import rasterio
import torch
from rasterio.transform import from_origin

from model0 import multiclass_predict as mp


class Predictor:
    problem_type = "multiclass"
    model_best = "best_model"

    def __init__(self, labels=("oak", "background", "pine"), error=None):
        self.class_labels = list(labels)
        self.error = error
        self.calls = []
        self.persist = Mock()
        self.model_names = Mock(return_value=[self.model_best])

    def features(self):
        return list(mp.AEF_BAND_NAMES)

    def predict_proba(self, data, **kwargs):
        self.calls.append(data.copy())
        if self.error is not None:
            raise self.error
        scores = [0.2, 0.3, 0.5] if len(self.class_labels) == 3 else [0.49999, 0.50001]
        return pd.DataFrame(
            np.tile(scores, (len(data), 1)), index=data.index, columns=self.class_labels
        )


@pytest.fixture
def source(tmp_path, monkeypatch):
    path = tmp_path / "input" / "2024" / "29N" / "tile.tif"
    monkeypatch.setattr(mp, "INPUT_ROOT", tmp_path / "input")
    path.parent.mkdir(parents=True)
    values = np.ones((65, 3, 5), dtype=np.int8)
    values[-1] = 2
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=5,
        height=3,
        count=65,
        dtype="int8",
        nodata=-128,
        crs="EPSG:32629",
        transform=from_origin(100, 200, 10, 10),
    ) as dataset:
        dataset.write(values)
        dataset.descriptions = (*mp.AEF_BAND_NAMES, "LULC")
    return path


@pytest.fixture
def startup(monkeypatch, tmp_path):
    stamp = "20261010_120000_123456"
    model = tmp_path / stamp / "autogluon"
    model.mkdir(parents=True)
    monkeypatch.setattr(mp, "MODEL_DIR", model)
    monkeypatch.setattr(mp, "INPUT_ROOT", tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args: "fake GPU")
    return stamp


def test_startup_and_cuda(startup, monkeypatch):
    assert mp.validate_startup() == (startup, "fake GPU")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError):
        mp.validate_startup()


@pytest.mark.parametrize(
    "name,value",
    [
        ("PREDICTION_BATCH_SIZE", 0),
        ("READ_WINDOW_SIZE", -1),
        ("GDAL_CACHEMAX_MB", 0),
        ("PERSIST_MAX_MEMORY", 1.1),
        ("MODEL_GROUP", "unknown"),
    ],
)
def test_invalid_config(startup, monkeypatch, name, value):
    monkeypatch.setattr(mp, name, value)
    with pytest.raises(ValueError):
        mp.validate_startup()


@pytest.mark.parametrize(
    "relative",
    [
        "REPLACE_WITH_TRAINING_TIMESTAMP/autogluon",
        "20261310_120000_123456/autogluon",
        "20261010_120000_123456/wrong",
    ],
)
def test_invalid_model_path(startup, monkeypatch, tmp_path, relative):
    model = tmp_path / relative
    model.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(mp, "MODEL_DIR", model)
    with pytest.raises(ValueError):
        mp.validate_startup()


@pytest.mark.parametrize(
    "labels,codes",
    [
        (["oak", "background", "pine"], [1, 0, 2]),
        (["background", "oak"], [0, 1]),
        (["pine", "oak"], [1, 2]),
    ],
)
def test_mapping_and_tags(labels, codes, tmp_path):
    mapping = mp.validate_model(Predictor(labels))
    assert list(mapping.items()) == list(zip(labels, codes, strict=True))
    tags = mp.build_dataset_tags(mapping, tmp_path, "genus", "tree")
    assert json.loads(tags["class_mapping"]) == [
        {"label": label, "code": code, "probability_band": band}
        for band, (label, code) in enumerate(mapping.items(), 1)
    ]


def test_model_contract():
    predictor = Predictor()
    predictor.problem_type = "binary"
    with pytest.raises(ValueError):
        mp.validate_model(predictor)
    predictor.problem_type = "multiclass"
    predictor.features = lambda: list(reversed(mp.AEF_BAND_NAMES))
    with pytest.raises(ValueError):
        mp.validate_model(predictor)
    with pytest.raises(ValueError):
        mp.validate_model(Predictor([f"c{i}" for i in range(32768)]))


def test_features_masks_and_numeric_equivalence():
    aef = np.ones((64, 1, 6), dtype=np.int8)
    aef[0, 0, 0] = -2
    aef[0, 0, 2] = -128
    aef[:, 0, 3] = 0
    lulc = np.array([[2, 11, 2, 2, 99, 2]], dtype=np.int8)
    positions, features = mp.prepare_features(aef, lulc, 2)
    assert positions.tolist() == [0, 5]
    expected = np.sign(aef[:, 0, [0, 5]].T) * (aef[:, 0, [0, 5]].T / 127.5) ** 2
    expected /= np.linalg.norm(expected, axis=1)[:, None]
    assert features.dtype == np.float64
    np.testing.assert_allclose(features, expected)


def test_window_batches_raw_argmax_and_tie():
    predictor = Predictor(["oak", "pine"])
    aef = np.ones((64, 1, 6), dtype=np.int8)
    lulc = np.array([[2, 2, 2, 2, 2, 99]], dtype=np.int8)
    result = mp.process_window(predictor, aef, lulc, 2, {"oak": 1, "pine": 2}, 2)
    assert [len(data) for data in predictor.calls] == [2, 2, 1]
    assert all(tuple(data.columns) == mp.AEF_BAND_NAMES for data in predictor.calls)
    assert result.dtype == np.int16
    np.testing.assert_array_equal(result[:2, 0, :5], 5000)
    np.testing.assert_array_equal(result[-1, 0, :5], 2)
    np.testing.assert_array_equal(result[:, 0, 5], mp.OUTPUT_NODATA)
    predictor.predict_proba = lambda data, **kwargs: pd.DataFrame(
        [[0.5, 0.5]] * len(data), index=data.index, columns=["oak", "pine"]
    )
    tied = mp.process_window(predictor, aef, lulc, 2, {"oak": 1, "pine": 2}, 2)
    np.testing.assert_array_equal(tied[-1, 0, :5], 1)


@pytest.mark.parametrize(
    "result",
    [
        pd.DataFrame([[0.5, 0.5]], columns=["pine", "oak"]),
        pd.DataFrame([[0.5, 0.5]], columns=["oak", "pine"], index=[1]),
        pd.DataFrame([[np.nan, 0.5]], columns=["oak", "pine"]),
        pd.DataFrame([[-0.1, 1.1]], columns=["oak", "pine"]),
        pd.DataFrame([[0.4, 0.5]], columns=["oak", "pine"]),
        pd.DataFrame([[0.5, 0.500015]], columns=["oak", "pine"]),
        pd.DataFrame([], columns=["oak", "pine"]),
    ],
)
def test_bad_probabilities(result):
    with pytest.raises(ValueError):
        mp.validate_probabilities(result, pd.RangeIndex(1), {"oak": 1, "pine": 2})


def run_tile(source, output, predictor=None, overwrite=False):
    predictor = predictor or Predictor()
    mapping = mp.validate_model(predictor)
    tags = mp.build_dataset_tags(mapping, mp.MODEL_DIR, "genus", "tree")
    return mp.process_tile(source, predictor, 2, mapping, output, tags, overwrite)


def test_tiff_contract_paths_and_skip(source, tmp_path, monkeypatch):
    root = tmp_path / "input"
    monkeypatch.setattr(mp, "INPUT_ROOT", root)
    monkeypatch.setattr(mp, "READ_WINDOW_SIZE", 2)
    output = mp.relative_output_path(source, root, tmp_path / "out", "stamp")
    assert output == tmp_path / "out/stamp/2024/29N/tile.tif"
    assert (
        mp.relative_output_path(
            root / "2025/29N/tile.tif", root, tmp_path / "out", "stamp"
        )
        != output
    )
    assert run_tile(source, output) == ("written", None)
    with rasterio.open(source) as original, rasterio.open(output) as result:
        assert result.count == 4
        assert result.dtypes == ("int16",) * 4
        assert result.nodata == -32768
        assert result.scales == (0.0001, 0.0001, 0.0001, 1)
        assert result.descriptions == (
            "probability_oak",
            "probability_background",
            "probability_pine",
            "predicted_class",
        )
        assert (result.crs, result.transform) == (original.crs, original.transform)
        assert result.tags(2)["class_label"] == "background"
        assert result.tags(2)["class_code"] == "0"
        assert "source_tile_path" in result.tags()
        assert len(json.loads(result.tags()["class_mapping"])) == 3
        np.testing.assert_array_equal(result.read(4), 2)
    predictor = Predictor(error=AssertionError("must skip"))
    assert run_tile(source, output, predictor)[0] == "skipped"
    assert not predictor.calls


def test_empty_overwrite_removes_old_output(source, tmp_path):
    output = tmp_path / "out.tif"
    output.write_bytes(b"old")
    with rasterio.open(source, "r+") as dataset:
        dataset.write(np.full((3, 5), 11, dtype=np.int8), 65)
    assert run_tile(source, output, overwrite=True)[0] == "skipped"
    assert not output.exists()
    assert not list(tmp_path.glob("*.tmp.tif"))


@pytest.mark.parametrize(
    "error",
    [OSError("model IO"), RuntimeError("CUDA OOM"), ValueError("bad probability")],
)
def test_inference_error_propagates_and_preserves_old(source, tmp_path, error):
    output = tmp_path / "out.tif"
    output.write_bytes(b"old")
    with pytest.raises(type(error)) as caught:
        run_tile(source, output, Predictor(error=error), overwrite=True)
    assert caught.value is error
    assert output.read_bytes() == b"old"
    assert not list(tmp_path.glob("*.tmp.tif"))


def test_source_errors_return_failed(source, tmp_path):
    output = tmp_path / "out.tif"
    output.write_bytes(b"old")
    status, reason = run_tile(tmp_path / "missing.tif", output, overwrite=True)
    assert status == "failed" and reason
    with rasterio.open(source, "r+") as dataset:
        dataset.descriptions = ("wrong", *mp.AEF_BAND_NAMES[1:], "LULC")
    assert run_tile(source, output, overwrite=True)[0] == "failed"
    assert output.read_bytes() == b"old"
    assert not list(tmp_path.glob("*.tmp.tif"))


def test_write_error_preserves_old_output(source, tmp_path, monkeypatch):
    output = tmp_path / "out.tif"
    output.write_bytes(b"old")
    original_open = rasterio.open

    def fail_writer(path, mode="r", **kwargs):
        if mode == "w":
            raise rasterio.errors.RasterioIOError("cannot write")
        return original_open(path, mode, **kwargs)

    monkeypatch.setattr(mp.rasterio, "open", fail_writer)
    status, reason = run_tile(source, output, overwrite=True)
    assert status == "failed" and reason
    assert output.read_bytes() == b"old"
    assert not list(tmp_path.glob("*.tmp.tif"))


@pytest.mark.parametrize("failure_stage", ["write", "close"])
def test_writer_failure_after_creation_cleans_temp(
    source, tmp_path, monkeypatch, failure_stage
):
    output = tmp_path / "out.tif"
    output.write_bytes(b"old")
    original_open = rasterio.open

    class Writer:
        def __init__(self, dataset):
            object.__setattr__(self, "dataset", dataset)

        def __getattr__(self, name):
            return getattr(self.dataset, name)

        def __setattr__(self, name, value):
            setattr(self.dataset, name, value)

        def write(self, *args, **kwargs):
            if failure_stage == "write":
                raise rasterio.errors.RasterioIOError("write failed")
            return self.dataset.write(*args, **kwargs)

        def close(self):
            self.dataset.close()
            if failure_stage == "close":
                raise OSError("close failed")

    def open_dataset(path, mode="r", **kwargs):
        dataset = original_open(path, mode, **kwargs)
        return Writer(dataset) if mode == "w" else dataset

    monkeypatch.setattr(mp.rasterio, "open", open_dataset)
    status, reason = run_tile(source, output, overwrite=True)
    assert status == "failed" and reason
    assert output.read_bytes() == b"old"
    assert not list(tmp_path.glob("*.tmp.tif"))


def test_no_input_returns_normally(startup, monkeypatch, tmp_path):
    predictor = Predictor()
    monkeypatch.setattr(
        mp, "TabularPredictor", SimpleNamespace(load=Mock(return_value=predictor))
    )
    monkeypatch.setattr(mp, "OUTPUT_ROOT", tmp_path / "out")
    monkeypatch.setattr(mp, "configure_logging", Mock())
    monkeypatch.setattr(mp, "discover_input_tiles", lambda *args: [])
    process = Mock()
    monkeypatch.setattr(mp, "process_tile", process)
    mp.pipeline()
    process.assert_not_called()


@pytest.mark.parametrize(
    "error", [OSError("model IO failed"), ValueError("invalid probabilities")]
)
def test_pipeline_fatal_logs_current_tile_and_prior_failures(
    startup, monkeypatch, tmp_path, caplog, error
):
    predictor = Predictor()
    monkeypatch.setattr(
        mp, "TabularPredictor", SimpleNamespace(load=Mock(return_value=predictor))
    )
    monkeypatch.setattr(mp, "OUTPUT_ROOT", tmp_path / "out")
    monkeypatch.setattr(mp, "configure_logging", Mock())
    monkeypatch.setattr(mp.logger, "propagate", True)
    caplog.set_level(logging.INFO, logger=mp.__name__)
    tiles = [tmp_path / f"2024/29N/{name}.tif" for name in ("bad", "fatal", "later")]
    monkeypatch.setattr(mp, "discover_input_tiles", lambda *args: tiles)
    process = Mock(side_effect=[("failed", "earlier read failure"), error])
    monkeypatch.setattr(mp, "process_tile", process)
    with pytest.raises(type(error)) as caught:
        mp.pipeline()
    assert caught.value is error
    assert process.call_count == 2
    errors = [record for record in caplog.records if record.levelno >= logging.ERROR]
    assert any(str(tiles[1]) in record.getMessage() for record in errors)
    assert any(record.exc_info and record.exc_info[1] is error for record in errors)
    assert any(
        str(tiles[0]) in record.getMessage()
        and "earlier read failure" in record.getMessage()
        for record in errors
    )


def test_invalid_lulc_fails_before_inference_preserves_old_and_continues(
    startup, source, tmp_path, monkeypatch
):
    with rasterio.open(source, "r+") as dataset:
        lulc = dataset.read(65)
        lulc[0, 0] = 99
        dataset.write(lulc, 65)
    predictor = Predictor()
    output = tmp_path / "out.tif"
    output.write_bytes(b"old")
    status, reason = run_tile(source, output, predictor, overwrite=True)
    assert status == "failed" and "LULC" in reason
    assert not predictor.calls
    assert output.read_bytes() == b"old"
    assert not list(tmp_path.glob("*.tmp.tif"))
    second = source.with_name("valid.tif")
    second.write_bytes(source.read_bytes())
    with rasterio.open(second, "r+") as dataset:
        lulc = np.full((3, 5), 2, dtype=np.int8)
        lulc[0, :2] = [-128, 11]
        dataset.write(lulc, 65)
    monkeypatch.setattr(
        mp, "TabularPredictor", SimpleNamespace(load=Mock(return_value=predictor))
    )
    monkeypatch.setattr(mp, "OUTPUT_ROOT", tmp_path / "pipeline_out")
    monkeypatch.setattr(mp, "configure_logging", Mock())
    monkeypatch.setattr(mp, "discover_input_tiles", lambda *args: [source, second])
    with pytest.raises(RuntimeError, match="LULC"):
        mp.pipeline()
    assert predictor.calls
    assert (mp.OUTPUT_ROOT / startup / "2024/29N/valid.tif").exists()
    assert not (mp.OUTPUT_ROOT / startup / "2024/29N/tile.tif").exists()


@pytest.mark.parametrize("resident", [[], ["best_model"]])
def test_persist_empty_warns_and_continues(
    startup, monkeypatch, tmp_path, caplog, resident
):
    predictor = Predictor()
    predictor.model_names.return_value = resident
    monkeypatch.setattr(
        mp, "TabularPredictor", SimpleNamespace(load=Mock(return_value=predictor))
    )
    monkeypatch.setattr(mp, "OUTPUT_ROOT", tmp_path / "out")
    monkeypatch.setattr(mp, "configure_logging", Mock())
    monkeypatch.setattr(mp.logger, "propagate", True)
    caplog.set_level(logging.WARNING, logger=mp.__name__)
    monkeypatch.setattr(
        mp, "discover_input_tiles", lambda *args: [tmp_path / "2024/29N/tile.tif"]
    )
    process = Mock(return_value=("written", None))
    monkeypatch.setattr(mp, "process_tile", process)
    mp.pipeline()
    predictor.model_names.assert_called_once_with(persisted=True)
    assert predictor.persist.call_count == process.call_count == 1
    warnings = [
        record for record in caplog.records if record.levelno == logging.WARNING
    ]
    assert bool(warnings) is (not resident)


@pytest.mark.parametrize("inference_failure", [False, True])
def test_pipeline_serial_failure_policy_and_one_load(
    startup, monkeypatch, tmp_path, inference_failure
):
    predictor = Predictor()
    load = Mock(return_value=predictor)
    monkeypatch.setattr(mp, "TabularPredictor", SimpleNamespace(load=load))
    monkeypatch.setattr(mp, "OUTPUT_ROOT", tmp_path / "out")
    log = Mock()
    monkeypatch.setattr(mp, "configure_logging", log)
    tiles = [tmp_path / f"2024/29N/{i}.tif" for i in range(3)]
    monkeypatch.setattr(mp, "discover_input_tiles", lambda *args: tiles)
    error = OSError("inference IO is fatal")
    process = Mock(
        side_effect=[error]
        if inference_failure
        else [("failed", "IO"), ("written", None), ("skipped", "empty")]
    )
    monkeypatch.setattr(mp, "process_tile", process)
    cache = []

    class Env:
        def __init__(self, **kwargs):
            cache.append(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(mp.rasterio, "Env", Env)
    with pytest.raises(OSError if inference_failure else RuntimeError) as caught:
        mp.pipeline()
    if inference_failure:
        assert caught.value is error
    assert process.call_count == (1 if inference_failure else 3)
    assert load.call_count == predictor.persist.call_count == 1
    predictor.persist.assert_called_once_with(
        models="best", with_ancestors=True, max_memory=mp.PERSIST_MAX_MEMORY
    )
    log.assert_called_once_with(tmp_path / "out" / startup / "log")
    assert cache == [{"GDAL_CACHEMAX": mp.GDAL_CACHEMAX_MB * 1024 * 1024}]


def test_no_process_thread_or_keepalive_and_main_propagates(monkeypatch):
    source = inspect.getsource(mp)
    tree = ast.parse(source)
    imports = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    names = " ".join(
        inspect.getsource(mp).splitlines()[node.lineno - 1] for node in imports
    )
    assert not any(
        name in names
        for name in ("subprocess", "multiprocessing", "concurrent.futures", "threading")
    )
    assert not any(isinstance(node, ast.ClassDef) for node in ast.walk(tree))
    pipeline = Mock()
    monkeypatch.setattr(mp, "pipeline", pipeline)
    mp.main()
    pipeline.assert_called_once_with()
    error = OSError("fatal")
    pipeline.side_effect = error
    with pytest.raises(OSError) as caught:
        mp.main()
    assert caught.value is error
