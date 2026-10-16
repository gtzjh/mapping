"""Synthetic acceptance checks for the serial multiclass raster entry point."""

import ast
import copy
import inspect
import json
import logging
import os
import shutil
import subprocess
from pathlib import Path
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
def source(tmp_path):
    path = tmp_path / "input" / "2024" / "29N" / "tile.tif"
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
    monkeypatch.chdir(tmp_path)
    model = Path("sync/predictors") / stamp / "autogluon"
    model.mkdir(parents=True)
    (model / "supported_years.json").write_text("[2024]", encoding="utf-8")
    root = tmp_path / "input"
    root.mkdir(exist_ok=True)
    monkeypatch.setattr(mp, "configure_logging", Mock())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args: "fake GPU")
    config = {
        "MODEL_DIR": stamp,
        "INPUT_ROOT": root,
        "OUTPUT_ROOT": tmp_path / "out",
        "UTM_ZONES": ["29N"],
        "TARGET_LEVEL": "genus",
        "MODEL_GROUP": "tree",
        "READ_WINDOW_SIZE": 2,
        "PREDICTION_BATCH_SIZE": 3,
        "PERSIST_MAX_MEMORY": 0.4,
    }
    monkeypatch.setattr(mp, "_parse_args", Mock(return_value=config))
    return config


@pytest.fixture
def cli_args():
    return [
        "--model-dir",
        "20261010_120000_123456",
        "--input-root",
        "input with spaces",
        "--output-root",
        "output with spaces",
        "--utm-zones",
        "29N",
        "30N",
        "--target-level",
        "genus",
        "--model-group",
        "tree",
        "--read-window-size",
        "1024",
        "--prediction-batch-size",
        "4096",
        "--persist-max-memory",
        "0.4",
    ]


def test_parser_returns_typed_uppercase_config(cli_args):
    assert mp._parse_args(cli_args) == {
        "MODEL_DIR": "20261010_120000_123456",
        "INPUT_ROOT": Path("input with spaces"),
        "OUTPUT_ROOT": Path("output with spaces"),
        "UTM_ZONES": ["29N", "30N"],
        "TARGET_LEVEL": "genus",
        "MODEL_GROUP": "tree",
        "READ_WINDOW_SIZE": 1024,
        "PREDICTION_BATCH_SIZE": 4096,
        "PERSIST_MAX_MEMORY": 0.4,
    }


@pytest.mark.parametrize(
    "flag",
    [
        "--model-dir",
        "--input-root",
        "--output-root",
        "--utm-zones",
        "--target-level",
        "--model-group",
        "--read-window-size",
        "--prediction-batch-size",
        "--persist-max-memory",
    ],
)
def test_parser_requires_each_flag(cli_args, flag):
    start = cli_args.index(flag)
    end = next(
        (i for i in range(start + 1, len(cli_args)) if cli_args[i].startswith("--")),
        len(cli_args),
    )
    with pytest.raises(SystemExit) as caught:
        mp._parse_args(cli_args[:start] + cli_args[end:])
    assert caught.value.code == 2


@pytest.mark.parametrize(
    "extra",
    [
        ["--unknown", "value"],
        ["--model-d", "stamp"],
        ["--read-window-size", "1.5"],
        ["--prediction-batch-size", "abc"],
        ["--persist-max-memory", "abc"],
    ],
)
def test_parser_rejects_unknown_abbreviated_and_wrong_types(cli_args, extra):
    with pytest.raises(SystemExit) as caught:
        mp._parse_args(cli_args + extra)
    assert caught.value.code == 2


def test_parser_later_flags_win_and_empty_utm_clears_filter(cli_args):
    config = mp._parse_args(
        cli_args
        + [
            "--model-dir",
            "20261014_182102_003018",
            "--input-root",
            "new input root",
            "--output-root",
            "new output root",
            "--utm-zones",
            "35N",
            "--target-level",
            "species",
            "--model-group",
            "shrub_herb",
            "--read-window-size",
            "7",
            "--prediction-batch-size",
            "13",
            "--persist-max-memory",
            "0.7",
            "--utm-zones",
        ]
    )
    assert config == {
        "MODEL_DIR": "20261014_182102_003018",
        "INPUT_ROOT": Path("new input root"),
        "OUTPUT_ROOT": Path("new output root"),
        "UTM_ZONES": [],
        "TARGET_LEVEL": "species",
        "MODEL_GROUP": "shrub_herb",
        "READ_WINDOW_SIZE": 7,
        "PREDICTION_BATCH_SIZE": 13,
        "PERSIST_MAX_MEMORY": 0.7,
    }


def test_parser_keeps_utm_values_as_strings_without_json(cli_args):
    assert mp._parse_args(cli_args + ["--utm-zones", '["29N"]'])["UTM_ZONES"] == [
        '["29N"]'
    ]


@pytest.mark.parametrize(
    "name,value",
    [
        ("PREDICTION_BATCH_SIZE", 0),
        ("PREDICTION_BATCH_SIZE", -1),
        ("READ_WINDOW_SIZE", 0),
        ("READ_WINDOW_SIZE", -1),
        ("PERSIST_MAX_MEMORY", 0),
        ("PERSIST_MAX_MEMORY", -0.1),
        ("PERSIST_MAX_MEMORY", 1.1),
        ("PERSIST_MAX_MEMORY", float("nan")),
        ("PERSIST_MAX_MEMORY", float("inf")),
        ("MODEL_GROUP", "unknown"),
        ("TARGET_LEVEL", "family"),
    ],
)
def test_invalid_config(startup, name, value):
    startup[name] = value
    with pytest.raises(ValueError):
        mp.validate_startup(startup)


@pytest.mark.parametrize(
    "name",
    [
        "REPLACE_WITH_TRAINING_TIMESTAMP",
        "20261310_120000_123456",
        "20260230_120000_123456",
        "20261010_250000_123456",
        "20261010_120000_12345",
        "20261010_120000_123456/autogluon",
        "sync/predictors/20261010_120000_123456/autogluon",
        "../20261010_120000_123456",
        "20261010_120000_123456\\autogluon",
    ],
)
def test_invalid_model_timestamp_name(startup, name):
    startup["MODEL_DIR"] = name
    with pytest.raises(ValueError):
        mp.validate_startup(startup)


@pytest.mark.parametrize("name", ["INPUT_ROOT", "MODEL_DIR"])
def test_startup_requires_existing_directories(startup, name):
    if name == "INPUT_ROOT":
        startup[name] = startup[name] / "missing"
    else:
        startup[name] = "20261011_120000_123456"
    with pytest.raises((ValueError, FileNotFoundError, NotADirectoryError)):
        mp.validate_startup(startup)


def test_output_root_is_passed_to_logging(startup):
    log = mp.configure_logging
    assert not startup["OUTPUT_ROOT"].exists()
    mp.validate_startup(startup)
    log.assert_called_once_with(startup["OUTPUT_ROOT"] / startup["MODEL_DIR"] / "log")


def test_cuda_unavailable_with_candidates_stops_before_model(
    startup, source, monkeypatch
):
    monkeypatch.setattr(torch.cuda, "is_available", Mock(return_value=False))
    load = Mock()
    monkeypatch.setattr(mp, "TabularPredictor", SimpleNamespace(load=load))
    with pytest.raises(RuntimeError):
        mp.validate_startup(startup)
    load.assert_not_called()


def test_supported_years_reader_normalizes_without_changing_file(tmp_path):
    path = tmp_path / mp.SUPPORTED_YEARS_FILENAME
    content = "[2022, 2020, 2022]"
    path.write_text(content, encoding="utf-8")
    assert mp.load_supported_years(tmp_path) == (2020, 2022)
    assert path.read_text(encoding="utf-8") == content


@pytest.mark.parametrize(
    "content",
    [
        b"[broken JSON",
        b"\xff",
        b"null",
        b"{}",
        b'"2020"',
        b"2020",
        b"[]",
        b"[true]",
        b"[false]",
        b"[2020.0]",
        b'["2020"]',
        b"[null]",
        b"[0]",
        b"[-2020]",
        b"[2020, false]",
    ],
)
def test_supported_years_reader_rejects_invalid_metadata(tmp_path, content):
    path = tmp_path / mp.SUPPORTED_YEARS_FILENAME
    path.write_bytes(content)
    with pytest.raises(ValueError) as caught:
        mp.load_supported_years(tmp_path)
    assert str(path) in str(caught.value)


def test_supported_years_reader_requires_json_without_csv_fallback(tmp_path):
    model = tmp_path / "autogluon"
    model.mkdir()
    csv = tmp_path / "train_predictions.csv"
    csv.write_text("year,prediction\n2020,oak\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        mp.load_supported_years(model)
    assert not list(model.iterdir())


def test_supported_years_reader_preserves_file_errors(monkeypatch, tmp_path):
    primary = PermissionError("metadata access denied")
    path = tmp_path / mp.SUPPORTED_YEARS_FILENAME
    path.write_text("[2020]", encoding="utf-8")
    path_open = Path.open

    def denied_open(candidate, *args, **kwargs):
        if candidate == path:
            raise primary
        return path_open(candidate, *args, **kwargs)

    monkeypatch.setattr(Path, "open", denied_open)
    with pytest.raises(PermissionError) as caught:
        mp.load_supported_years(tmp_path)
    assert caught.value is primary


def test_discovery_uses_exact_year_membership_and_canonical_first_level_dirs(
    source, tmp_path, monkeypatch, caplog
):
    root = tmp_path / "discovery"
    contents = source.read_bytes()
    relative_paths = [
        "2022/29N/z.tif",
        "2020/29N/b.tif",
        "2020/29N/a.tif",
        "2021/29N/gap.tif",
        "2019/29N/old.tif",
        "2023/29N/new.tif",
        "02020/29N/leading.tif",
        "+2020/29N/plus.tif",
        "-2020/29N/negative.tif",
        "0/29N/zero.tif",
        "２０２０/29N/unicode.tif",
        " 2020/29N/space.tif",
        "notes/2020/29N/nested_year.tif",
        "root.tif",
        "2020/29N/incomplete.tmp.tif",
    ]
    for relative in relative_paths:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
    monkeypatch.setattr(mp.logger, "propagate", True)
    caplog.set_level(logging.INFO, logger=mp.__name__)
    assert mp.discover_input_tiles(root, (2022, 2020), []) == [
        root / "2020/29N/a.tif",
        root / "2020/29N/b.tif",
        root / "2022/29N/z.tif",
    ]
    messages = [record.getMessage() for record in caplog.records]
    for name in (
        "2020",
        "2021",
        "2022",
        "02020",
        "+2020",
        "-2020",
        "２０２０",
        "notes",
        "root.tif",
    ):
        assert any(name in message for message in messages)
    assert any(
        "2021" in message and "support" in message.lower() for message in messages
    )
    assert any(
        "year" in message.lower() and "skip" in message.lower() for message in messages
    )


def test_discovery_numeric_year_order_utm_filter_and_temporary_exclusion(
    source, tmp_path
):
    root = tmp_path / "discovery"
    contents = source.read_bytes()
    for relative in (
        "10/29N/z.tif",
        "2/30N/b.tif",
        "2/29N/nested/a.tif",
        "2/29N/partial.tmp.tif",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
    assert mp.discover_input_tiles(root, [10, 2, 10], []) == [
        root / "2/29N/nested/a.tif",
        root / "2/30N/b.tif",
        root / "10/29N/z.tif",
    ]
    assert mp.discover_input_tiles(root, [2, 10], ["29N"]) == [
        root / "2/29N/nested/a.tif",
        root / "10/29N/z.tif",
    ]
    assert mp.discover_input_tiles(root, [2020], []) == []


@pytest.mark.parametrize("zones", [[], ["29N"]])
def test_discovery_excludes_tiff_directories_and_keeps_files(source, zones):
    source.with_name("cache.tif").mkdir()
    assert mp.discover_input_tiles(source.parents[2], [2024], zones) == [source]


@pytest.mark.parametrize(
    "labels,codes",
    [
        (["oak", "background", "pine"], [1, 0, 2]),
        (["background", "oak"], [0, 1]),
        (["pine", "oak"], [1, 2]),
    ],
)
def test_mapping_and_tags(startup, source, monkeypatch, labels, codes, tmp_path):
    predictor = Predictor(labels)
    monkeypatch.setattr(
        mp, "TabularPredictor", SimpleNamespace(load=Mock(return_value=predictor))
    )
    model_path, tiles, loaded, mapping = mp.validate_startup(startup)
    assert model_path == Path("sync/predictors") / startup["MODEL_DIR"] / "autogluon"
    assert tiles == [source]
    assert loaded is predictor
    assert list(mapping.items()) == list(zip(labels, codes, strict=True))
    tags = mp.build_dataset_tags(mapping, tmp_path, "genus", "tree")
    assert json.loads(tags["class_mapping"]) == [
        {"label": label, "code": code, "probability_band": band}
        for band, (label, code) in enumerate(mapping.items(), 1)
    ]


@pytest.mark.parametrize(
    "invalid",
    [
        "problem_type",
        "features",
        "class_count",
        "empty_labels",
        "duplicate_labels",
        "non_string_labels",
    ],
)
def test_model_contract(startup, source, monkeypatch, invalid):
    predictor = Predictor()
    if invalid == "problem_type":
        predictor.problem_type = "binary"
    elif invalid == "features":
        predictor.features = lambda: list(reversed(mp.AEF_BAND_NAMES))
    elif invalid == "class_count":
        predictor.class_labels = [f"c{i}" for i in range(32768)]
    elif invalid == "empty_labels":
        predictor.class_labels = []
    elif invalid == "duplicate_labels":
        predictor.class_labels = ["oak", "oak"]
    else:
        predictor.class_labels = [1, 2]
    monkeypatch.setattr(
        mp, "TabularPredictor", SimpleNamespace(load=Mock(return_value=predictor))
    )
    with pytest.raises(ValueError):
        mp.validate_startup(startup)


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


def test_read_windows_uses_explicit_size_and_clips_edges():
    assert [tuple(window.flatten()) for window in mp.read_windows(5, 3, 2)] == [
        (0, 0, 2, 2),
        (2, 0, 2, 2),
        (4, 0, 1, 2),
        (0, 2, 2, 1),
        (2, 2, 2, 1),
        (4, 2, 1, 1),
    ]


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
    mapping = {"oak": 1, "background": 0, "pine": 2}
    tags = mp.build_dataset_tags(mapping, Path("model/autogluon"), "genus", "tree")
    return mp.process_tile(
        source,
        predictor,
        2,
        mapping,
        output,
        tags,
        overwrite,
        input_root=source.parents[2],
        read_window_size=2,
        prediction_batch_size=3,
    )


def test_tiff_contract_paths_and_skip(source, tmp_path):
    root = tmp_path / "input"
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


def test_no_input_returns_normally(startup, monkeypatch, caplog):
    predictor = Predictor()
    load = Mock(return_value=predictor)
    monkeypatch.setattr(mp, "TabularPredictor", SimpleNamespace(load=load))
    monkeypatch.setattr(mp, "discover_input_tiles", lambda *args: [])
    process = Mock()
    monkeypatch.setattr(mp, "process_tile", process)
    cuda = Mock(side_effect=AssertionError("CUDA must not run without candidates"))
    monkeypatch.setattr(torch.cuda, "is_available", cuda)
    monkeypatch.setattr(mp.logger, "propagate", True)
    caplog.set_level(logging.INFO, logger=mp.__name__)
    config_before = copy.deepcopy(startup)
    assert mp.validate_startup(startup) == (
        Path("sync/predictors") / startup["MODEL_DIR"] / "autogluon",
        [],
        None,
        {},
    )
    assert mp.main() is None
    mp._parse_args.assert_called_once_with()
    assert [record.getMessage() for record in caplog.records].count(
        "Prediction completed successfully"
    ) == 1
    assert startup == config_before
    process.assert_not_called()
    cuda.assert_not_called()
    load.assert_not_called()
    predictor.persist.assert_not_called()


@pytest.mark.parametrize(
    "layout",
    ["no_year_dirs", "unsupported_year", "empty_supported_year", "tiff_directory"],
)
def test_real_discovery_without_candidates_skips_cuda_and_model(
    startup, source, monkeypatch, tmp_path, layout
):
    root = tmp_path / "pipeline_input"
    root.mkdir()
    if layout == "unsupported_year":
        path = root / "2023/29N/tile.tif"
        path.parent.mkdir(parents=True)
        path.write_bytes(source.read_bytes())
    elif layout == "empty_supported_year":
        (root / "2024").mkdir()
    elif layout == "tiff_directory":
        (root / "2024/29N/cache.tif").mkdir(parents=True)
    else:
        (root / "root.tif").write_bytes(source.read_bytes())
    startup["INPUT_ROOT"] = root
    monkeypatch.setattr(torch.cuda, "is_available", Mock(return_value=False))
    predictor = Predictor()
    load = Mock(return_value=predictor)
    process = Mock()
    monkeypatch.setattr(mp, "TabularPredictor", SimpleNamespace(load=load))
    monkeypatch.setattr(mp, "process_tile", process)
    mp.main()
    torch.cuda.is_available.assert_not_called()
    load.assert_not_called()
    predictor.persist.assert_not_called()
    process.assert_not_called()


@pytest.mark.parametrize("content", [None, "[false]"])
def test_main_metadata_error_precedes_discovery_cuda_and_model(
    startup, monkeypatch, tmp_path, content
):
    path = (
        Path("sync/predictors")
        / startup["MODEL_DIR"]
        / "autogluon"
        / mp.SUPPORTED_YEARS_FILENAME
    )
    if content is None:
        path.unlink()
    else:
        path.write_text(content, encoding="utf-8")
    discover, cuda, load, process = Mock(), Mock(), Mock(), Mock()
    monkeypatch.setattr(mp, "discover_input_tiles", discover)
    monkeypatch.setattr(torch.cuda, "is_available", cuda)
    monkeypatch.setattr(mp, "TabularPredictor", SimpleNamespace(load=load))
    monkeypatch.setattr(mp, "process_tile", process)
    with pytest.raises(FileNotFoundError if content is None else ValueError):
        mp.main()
    discover.assert_not_called()
    cuda.assert_not_called()
    load.assert_not_called()
    process.assert_not_called()


def test_main_reads_metadata_then_discovers_before_cuda_load_and_persist(
    startup, monkeypatch, tmp_path, caplog
):
    model_path = Path("sync/predictors") / startup["MODEL_DIR"] / "autogluon"
    metadata = model_path / mp.SUPPORTED_YEARS_FILENAME
    metadata.write_text("[2022, 2020, 2022]", encoding="utf-8")
    events = []
    log = Mock(side_effect=lambda path: events.append("logging"))
    monkeypatch.setattr(mp, "configure_logging", log)
    reader = mp.load_supported_years
    tile = startup["INPUT_ROOT"] / "2022/29N/tile.tif"
    predictor = Predictor()

    def read(model_dir):
        events.append("metadata")
        assert model_dir == model_path
        return reader(model_dir)

    def discover(input_root, years, zones):
        events.append("discovery")
        assert input_root == startup["INPUT_ROOT"]
        assert years == (2020, 2022)
        assert zones == startup["UTM_ZONES"]
        return [tile]

    def cuda():
        events.append("cuda")
        return True

    def load(path):
        events.append("load")
        assert path == str(model_path)
        return predictor

    predictor.persist.side_effect = lambda **kwargs: events.append("persist")
    process = Mock(
        side_effect=lambda *args, **kwargs: (
            events.append("predict") or ("written", None)
        )
    )
    monkeypatch.setattr(mp, "load_supported_years", read)
    monkeypatch.setattr(mp, "discover_input_tiles", discover)
    monkeypatch.setattr(torch.cuda, "is_available", cuda)
    monkeypatch.setattr(mp, "TabularPredictor", SimpleNamespace(load=load))
    monkeypatch.setattr(mp, "process_tile", process)
    monkeypatch.setattr(mp.logger, "propagate", True)
    caplog.set_level(logging.INFO, logger=mp.__name__)
    config_before = copy.deepcopy(startup)
    assert mp.main() is None
    mp._parse_args.assert_called_once_with()
    assert [record.getMessage() for record in caplog.records].count(
        "Prediction completed successfully"
    ) == 1
    assert events == [
        "logging",
        "metadata",
        "discovery",
        "cuda",
        "load",
        "persist",
        "predict",
    ]
    assert startup == config_before
    assert process.call_args.args[:5] == (
        tile,
        predictor,
        2,
        {"oak": 1, "background": 0, "pine": 2},
        startup["OUTPUT_ROOT"] / startup["MODEL_DIR"] / "2022/29N/tile.tif",
    )
    assert process.call_args.args[5]["model_dir"] == model_path.as_posix()
    assert process.call_args.args[5]["target_level"] == startup["TARGET_LEVEL"]
    assert process.call_args.args[5]["model_group"] == startup["MODEL_GROUP"]
    assert process.call_args.args[6] is mp.OVERWRITE_EXISTING
    assert process.call_args.kwargs == {
        "input_root": startup["INPUT_ROOT"],
        "read_window_size": startup["READ_WINDOW_SIZE"],
        "prediction_batch_size": startup["PREDICTION_BATCH_SIZE"],
    }
    predictor.persist.assert_called_once_with(
        models="best", with_ancestors=True, max_memory=startup["PERSIST_MAX_MEMORY"]
    )
    log.assert_called_once_with(startup["OUTPUT_ROOT"] / startup["MODEL_DIR"] / "log")


@pytest.mark.parametrize(
    "error", [OSError("model IO failed"), ValueError("invalid probabilities")]
)
def test_main_fatal_logs_current_tile_and_prior_failures(
    startup, monkeypatch, tmp_path, caplog, error
):
    predictor = Predictor()
    monkeypatch.setattr(
        mp, "TabularPredictor", SimpleNamespace(load=Mock(return_value=predictor))
    )
    monkeypatch.setattr(mp.logger, "propagate", True)
    caplog.set_level(logging.INFO, logger=mp.__name__)
    tiles = [
        startup["INPUT_ROOT"] / f"2024/29N/{name}.tif"
        for name in ("bad", "fatal", "later")
    ]
    monkeypatch.setattr(mp, "discover_input_tiles", lambda *args: tiles)
    process = Mock(side_effect=[("failed", "earlier read failure"), error])
    monkeypatch.setattr(mp, "process_tile", process)
    with pytest.raises(type(error)) as caught:
        mp.main()
    assert caught.value is error
    assert process.call_count == 2
    errors = [record for record in caplog.records if record.levelno >= logging.ERROR]
    assert any(
        record.getMessage() == "Prediction failed"
        and record.exc_info
        and record.exc_info[1] is error
        for record in errors
    )
    assert "Prediction completed successfully" not in caplog.messages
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
    startup["OUTPUT_ROOT"] = tmp_path / "pipeline_out"
    monkeypatch.setattr(mp, "discover_input_tiles", lambda *args: [source, second])
    with pytest.raises(RuntimeError, match="LULC"):
        mp.main()
    assert predictor.calls
    assert (
        startup["OUTPUT_ROOT"] / startup["MODEL_DIR"] / "2024/29N/valid.tif"
    ).exists()
    assert not (
        startup["OUTPUT_ROOT"] / startup["MODEL_DIR"] / "2024/29N/tile.tif"
    ).exists()


@pytest.mark.parametrize("resident", [[], ["best_model"]])
def test_persist_empty_warns_and_continues(
    startup, monkeypatch, tmp_path, caplog, resident
):
    predictor = Predictor()
    predictor.model_names.return_value = resident
    monkeypatch.setattr(
        mp, "TabularPredictor", SimpleNamespace(load=Mock(return_value=predictor))
    )
    monkeypatch.setattr(mp.logger, "propagate", True)
    caplog.set_level(logging.WARNING, logger=mp.__name__)
    monkeypatch.setattr(
        mp,
        "discover_input_tiles",
        lambda *args: [startup["INPUT_ROOT"] / "2024/29N/tile.tif"],
    )
    process = Mock(return_value=("written", None))
    monkeypatch.setattr(mp, "process_tile", process)
    mp.main()
    predictor.model_names.assert_called_once_with(persisted=True)
    assert predictor.persist.call_count == process.call_count == 1
    warnings = [
        record for record in caplog.records if record.levelno == logging.WARNING
    ]
    assert bool(warnings) is (not resident)


@pytest.mark.parametrize("inference_failure", [False, True])
def test_main_serial_failure_policy_and_one_load(
    startup, monkeypatch, tmp_path, inference_failure
):
    predictor = Predictor()
    load = Mock(return_value=predictor)
    monkeypatch.setattr(mp, "TabularPredictor", SimpleNamespace(load=load))
    log = Mock()
    monkeypatch.setattr(mp, "configure_logging", log)
    tiles = [startup["INPUT_ROOT"] / f"2024/29N/{i}.tif" for i in range(3)]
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
        mp.main()
    if inference_failure:
        assert caught.value is error
    assert process.call_count == (1 if inference_failure else 3)
    assert load.call_count == predictor.persist.call_count == 1
    predictor.persist.assert_called_once_with(
        models="best", with_ancestors=True, max_memory=startup["PERSIST_MAX_MEMORY"]
    )
    log.assert_called_once_with(tmp_path / "out" / startup["MODEL_DIR"] / "log")
    assert all("GDAL_CACHEMAX" not in kwargs for kwargs in cache)


def test_no_process_thread_or_keepalive_and_main_propagates(
    monkeypatch, cli_args, caplog
):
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
    assert not inspect.signature(mp.main).parameters
    assert not hasattr(mp, "pipeline")
    config = mp._parse_args(cli_args)
    validate = Mock(return_value=(Path("autogluon"), [], None, {}))
    parse = Mock(return_value=config)
    monkeypatch.setattr(mp, "_parse_args", parse)
    monkeypatch.setattr(mp, "validate_startup", validate)
    monkeypatch.setattr(mp.logger, "propagate", True)
    caplog.set_level(logging.INFO, logger=mp.__name__)
    assert mp.main() is None
    parse.assert_called_once_with()
    validate.assert_called_once_with(config)
    caplog.clear()
    error = OSError("fatal")
    validate.side_effect = error
    with pytest.raises(OSError) as caught:
        mp.main()
    assert caught.value is error
    assert any(
        record.getMessage() == "Prediction failed"
        and record.exc_info
        and record.exc_info[1] is error
        for record in caplog.records
    )
    assert "Prediction completed successfully" not in caplog.messages


def test_runtime_config_is_not_stored_in_module_globals():
    for name in (
        "MODEL_DIR",
        "INPUT_ROOT",
        "OUTPUT_ROOT",
        "UTM_ZONES",
        "TARGET_LEVEL",
        "MODEL_GROUP",
        "READ_WINDOW_SIZE",
        "PREDICTION_BATCH_SIZE",
        "PERSIST_MAX_MEMORY",
        "GDAL_CACHEMAX_MB",
        "validate_cuda",
        "validate_model",
    ):
        assert not hasattr(mp, name), name


def test_main_uses_alternate_config_and_honors_gdal_cache(startup, source, monkeypatch):
    startup.update(
        {
            "UTM_ZONES": [],
            "TARGET_LEVEL": "species",
            "MODEL_GROUP": "shrub_herb",
            "READ_WINDOW_SIZE": 7,
            "PREDICTION_BATCH_SIZE": 11,
            "PERSIST_MAX_MEMORY": 1.0,
        }
    )
    predictor = Predictor()
    load = Mock(return_value=predictor)
    monkeypatch.setattr(mp, "TabularPredictor", SimpleNamespace(load=load))
    monkeypatch.setenv("GDAL_CACHEMAX", "67108864")
    before = copy.deepcopy(startup)

    def process(*args, **kwargs):
        assert args[0] == source
        assert args[2] == 11
        assert args[5]["target_level"] == "species"
        assert args[5]["model_group"] == "shrub_herb"
        assert kwargs == {
            "input_root": startup["INPUT_ROOT"],
            "read_window_size": 7,
            "prediction_batch_size": 11,
        }
        assert rasterio.env.get_gdal_config("GDAL_CACHEMAX") == 67108864
        assert os.environ["GDAL_CACHEMAX"] == "67108864"
        return "written", None

    monkeypatch.setattr(mp, "process_tile", process)
    with rasterio.Env(GDAL_CACHEMAX=67108864):
        mp.main()
        assert rasterio.env.get_gdal_config("GDAL_CACHEMAX") == 67108864
    assert startup == before
    load.assert_called_once()
    predictor.persist.assert_called_once_with(
        models="best", with_ancestors=True, max_memory=1.0
    )


@pytest.fixture
def bash():
    candidates = [Path(r"C:\Program Files\Git\bin\bash.exe")]
    if found := shutil.which("bash"):
        candidates.append(Path(found))
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            result = subprocess.run(
                [str(candidate), "-c", "exit 0"],
                check=False,
                capture_output=True,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0:
            return str(candidate)
    pytest.skip("A working Bash executable is not available")


@pytest.fixture
def shell_root(tmp_path):
    script = Path(__file__).resolve().parents[1] / "predict.sh"
    root = tmp_path / "shell root"
    root.mkdir()
    (root / "predict.sh").write_text(
        script.read_text(encoding="utf-8"), encoding="utf-8", newline="\n"
    )
    binary = root / "bin"
    binary.mkdir()
    fake_python = binary / "python"
    fake_python.write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\nprintf "%s\\0" "$@" > args.bin\n'
        'printf "%s\\n" "$GDAL_CACHEMAX" "$INIT_DONE" > env.txt\n',
        encoding="utf-8",
        newline="\n",
    )
    fake_python.chmod(0o755)
    (root / "init.sh").write_text(
        '#!/usr/bin/env bash\nexport GDAL_CACHEMAX=17\nexport INIT_DONE=yes\nexport PATH="$PWD/bin:$PATH"\n',
        encoding="utf-8",
        newline="\n",
    )
    return root


def test_predict_shell_syntax(bash, shell_root):
    result = subprocess.run(
        [bash, "-n", "predict.sh"],
        check=False,
        cwd=shell_root,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_predict_shell_defaults_init_order_and_cache_bytes(bash, shell_root):
    result = subprocess.run(
        [bash, "predict.sh"],
        check=False,
        cwd=shell_root,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    args = (shell_root / "args.bin").read_bytes().decode().split("\0")[:-1]
    assert args[0] == "model0/multiclass_predict.py"
    assert mp._parse_args(args[1:]) == {
        "MODEL_DIR": "20261014_182102_003018",
        "INPUT_ROOT": Path("LargeImages/masked"),
        "OUTPUT_ROOT": Path("LargeImages/predictions"),
        "UTM_ZONES": ["29N", "30N", "31N", "32N", "34N", "35N", "36N", "37N"],
        "TARGET_LEVEL": "genus",
        "MODEL_GROUP": "tree",
        "READ_WINDOW_SIZE": 1024,
        "PREDICTION_BATCH_SIZE": 4096,
        "PERSIST_MAX_MEMORY": 0.4,
    }
    assert (shell_root / "env.txt").read_text().splitlines() == ["1073741824", "yes"]


def test_predict_shell_passes_empty_utm_and_paths_with_spaces(bash, shell_root):
    extra = [
        "--input-root",
        "input root with spaces",
        "--output-root",
        "output root with spaces",
        "--utm-zones",
    ]
    result = subprocess.run(
        [bash, "predict.sh", *extra],
        check=False,
        cwd=shell_root,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    args = (shell_root / "args.bin").read_bytes().decode().split("\0")[:-1]
    assert args[-len(extra) :] == extra
    config = mp._parse_args(args[1:])
    assert config["UTM_ZONES"] == []
    assert config["INPUT_ROOT"] == Path("input root with spaces")
    assert config["OUTPUT_ROOT"] == Path("output root with spaces")
