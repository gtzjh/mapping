# Copyright (c) 2026 mapping contributors.
"""检查 predictor 的启动、影像输入、概率输出、故障处理和 Shell 入口."""

import builtins
from contextlib import ExitStack
from contextlib import nullcontext
import copy
import faulthandler
import importlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

from autogluon.tabular import TabularPredictor
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
import torch

import predictor as shared
from predictor import pipeline as mp
from predictor import processor
from predictor import reader
from predictor import writer


def feature_names():
    """构造独立的输入波段预期."""
    return tuple(f"A{i:02d}" for i in range(64))


def source_contract():
    """构造独立的本次输入格式合同."""
    return {
        "feature_names": feature_names(),
        "dtype": "int8",
        "nodata": -128,
        "valid_lulc": (2, 11),
    }


def encoding_contract():
    """构造独立的本次输出编码合同."""
    return {
        "dtype": "int16",
        "nodata": -32768,
        "scale": 10000,
        "block_size": 1024,
    }


def run_options():
    """使用 CPU 和关闭年度审核，便于小型本地集成测试."""
    return {
        "raw_gpu": False,
        "post_gpu": False,
        "pipeline": False,
        "enable_year_end_audit": False,
    }


@pytest.fixture(autouse=True)
def close_test_logging():
    """确保直接测试启动入口时也关闭本次日志句柄."""
    yield
    shared.close_logging()


@pytest.fixture
def project_log_records(caplog):
    """从标准日志 API 观察 predictor 日志记录及异常信息."""
    logger = logging.getLogger("predictor")
    logger.addHandler(caplog.handler)
    caplog.set_level(logging.INFO, logger="predictor")
    yield caplog
    logger.removeHandler(caplog.handler)


@pytest.fixture
def diagnostics(tmp_path):
    """经公开操作设置本次诊断选项并在测试结束后关闭."""

    def configure(options):
        shared.configure_logging(tmp_path / "diagnostics.log", options=options)
        logging.getLogger("predictor").propagate = True

    yield configure
    shared.close_logging()


def existing_tiles(tiles):
    """创建控制流测试使用的输入文件；真实TIFF契约由其他测试核对."""
    for tile in tiles:
        tile.parent.mkdir(parents=True, exist_ok=True)
        if not tile.exists():
            tile.write_bytes(b"input fixture; prediction is mocked")
    return tiles


def mock_publication(*args, **kwargs):
    """模拟正式发布和计数，保留年度身份与完成记录检查."""
    output = args[1]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(
        b"formal publication fixture; TIFF contract checked separately"
    )
    record = kwargs.get("record")
    if record is not None:
        record["valid_pixels"] = 1
        record["published_monotonic"] = time.monotonic()
    return "written", None


def process_sequence(results):
    sequence = iter(results)

    def process(*args, **kwargs):
        result = next(sequence)
        if isinstance(result, BaseException):
            raise result
        return (
            mock_publication(*args, **kwargs)
            if result[0] == "written"
            else result
        )

    return Mock(side_effect=process)


def completion_records(config):
    paths = list(
        (config["OUTPUT_ROOT"] / config["MODEL_DIR"]).rglob("completion.json")
    )
    assert len(paths) == 1
    return json.loads(paths[0].read_text(encoding="utf-8"))


def test_legacy_modules_expose_public_operations():
    legacy_pipeline = importlib.import_module("model0.multiclass_predict")
    legacy_tabm = importlib.import_module("model0.tabm_gpu")
    root = Path("input")
    result = legacy_pipeline.relative_output_path(
        root / "2024/29N/tile.tif", root, Path("output"), "model"
    )
    assert result == Path("output/model/2024/29N/tile.tif")
    values = torch.tensor([[0.5]])
    quantiles = torch.tensor([[0.0, 1.0]])
    references = torch.tensor([0.0, 1.0])
    torch.testing.assert_close(
        legacy_tabm.interpolate(values, quantiles, references), values
    )


def make_predictor(labels=("oak", "background", "pine"), error=None):
    model = SimpleNamespace(
        problem_type="multiclass",
        model_best="best_model",
        class_labels=list(labels),
        calls=[],
        persist=Mock(),
        model_names=Mock(return_value=["best_model"]),
        model_info=Mock(return_value={}),
        features=lambda: list(feature_names()),
    )

    def predict_proba(data, **_kwargs):
        model.calls.append(data.copy())
        if error is not None:
            raise error
        scores = (
            [0.2, 0.3, 0.5]
            if len(model.class_labels) == 3
            else [0.49999, 0.50001]
        )
        return pd.DataFrame(
            np.tile(scores, (len(data), 1)),
            index=data.index,
            columns=model.class_labels,
        )

    model.predict_proba = predict_proba
    return model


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
        dataset.descriptions = (*feature_names(), "LULC")
    return path


@pytest.fixture
def startup(monkeypatch, tmp_path):
    stamp = "20261010_120000_123456"
    monkeypatch.chdir(tmp_path)
    model = Path("sync/predictors") / stamp / "autogluon"
    model.mkdir(parents=True)
    (model / "supported_years.json").write_text("[2024]", encoding="utf-8")
    model_file = model / "models" / "best_model" / "model.pkl"
    model_file.parent.mkdir(parents=True)
    model_file.write_bytes(b"model identity fixture")
    root = tmp_path / "input"
    root.mkdir(exist_ok=True)
    monkeypatch.delenv("PREDICTOR_SELECTION", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda *_args: "fake GPU"
    )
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


def run_cli(tmp_path, arguments, expected):
    """通过公开命令行和日志检查既有参数解析合同."""
    model = tmp_path / "sync/predictors" / expected["MODEL_DIR"] / "autogluon"
    model.mkdir(parents=True, exist_ok=True)
    (model / "supported_years.json").write_text("[2024]", encoding="utf-8")
    (tmp_path / expected["INPUT_ROOT"]).mkdir(parents=True, exist_ok=True)
    project_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-B", "-m", "predictor.pipeline", *arguments],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(project_root)},
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    log_path = (
        tmp_path / expected["OUTPUT_ROOT"] / expected["MODEL_DIR"] / "log"
    )
    text = log_path.read_text(encoding="utf-8")
    assert f"Execution start; config={expected}" in text
    return text


def test_parser_returns_typed_uppercase_config(cli_args, tmp_path):
    expected = {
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
    run_cli(tmp_path, cli_args, expected)


def test_parser_later_flags_win_and_empty_utm_clears_filter(
    cli_args, tmp_path
):
    extra = [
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
    expected = {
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
    run_cli(tmp_path, cli_args + extra, expected)


def test_parser_keeps_utm_values_as_strings_without_json(cli_args, tmp_path):
    expected = {
        "MODEL_DIR": "20261010_120000_123456",
        "INPUT_ROOT": Path("input with spaces"),
        "OUTPUT_ROOT": Path("output with spaces"),
        "UTM_ZONES": ['["29N"]'],
        "TARGET_LEVEL": "genus",
        "MODEL_GROUP": "tree",
        "READ_WINDOW_SIZE": 1024,
        "PREDICTION_BATCH_SIZE": 4096,
        "PERSIST_MAX_MEMORY": 0.4,
    }
    run_cli(tmp_path, cli_args + ["--utm-zones", '["29N"]'], expected)


@pytest.mark.parametrize("name", ["INPUT_ROOT", "MODEL_DIR"])
def test_startup_missing_directories_raise_natural_io_errors(startup, name):
    if name == "INPUT_ROOT":
        startup[name] = startup[name] / "missing"
    else:
        startup[name] = "20261011_120000_123456"
    with pytest.raises((FileNotFoundError, NotADirectoryError)):
        mp.validate_startup(startup)


def test_output_root_is_passed_to_logging(startup):
    assert not startup["OUTPUT_ROOT"].exists()
    mp.validate_startup(startup)
    assert (startup["OUTPUT_ROOT"] / startup["MODEL_DIR"] / "log").is_file()
    shared.close_logging()


@pytest.mark.usefixtures("source")
def test_cuda_unavailable_with_candidates_stops_before_model(
    startup, monkeypatch
):
    monkeypatch.setattr(torch.cuda, "is_available", Mock(return_value=False))
    load = Mock()
    monkeypatch.setattr(TabularPredictor, "load", load)
    with pytest.raises(RuntimeError):
        mp.validate_startup(startup)
    load.assert_not_called()


@pytest.mark.parametrize("content", ["[2020, 2022]", "[2022, 2020, 2022]"])
def test_supported_years_reader_normalizes_without_changing_file(
    tmp_path, content
):
    path = tmp_path / "supported_years.json"
    path.write_text(content, encoding="utf-8")
    assert reader.load_supported_years(tmp_path) == (2020, 2022)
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
    path = tmp_path / "supported_years.json"
    path.write_bytes(content)
    with pytest.raises(ValueError) as caught:
        reader.load_supported_years(tmp_path)
    assert str(path) in str(caught.value)


def test_supported_years_reader_requires_json_without_csv_fallback(tmp_path):
    model = tmp_path / "autogluon"
    model.mkdir()
    csv = tmp_path / "train_predictions.csv"
    csv.write_text("year,prediction\n2020,oak\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        reader.load_supported_years(model)
    assert not list(model.iterdir())


def test_supported_years_reader_preserves_file_errors(monkeypatch, tmp_path):
    primary = PermissionError("metadata access denied")
    path = tmp_path / "supported_years.json"
    path.write_text("[2020]", encoding="utf-8")
    path_open = Path.open

    def denied_open(candidate, *args, **kwargs):
        if candidate == path:
            raise primary
        return path_open(candidate, *args, **kwargs)

    monkeypatch.setattr(Path, "open", denied_open)
    with pytest.raises(PermissionError) as caught:
        reader.load_supported_years(tmp_path)
    assert caught.value is primary


def test_discovery_uses_exact_year_membership_and_canonical_first_level_dirs(
    source, tmp_path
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
    assert reader.discover_input_tiles(root, (2022, 2020), []) == [
        root / "2020/29N/a.tif",
        root / "2020/29N/b.tif",
        root / "2022/29N/z.tif",
    ]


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
    assert reader.discover_input_tiles(root, [10, 2, 10], []) == [
        root / "2/29N/nested/a.tif",
        root / "2/30N/b.tif",
        root / "10/29N/z.tif",
    ]
    assert reader.discover_input_tiles(root, [2, 10], ["29N"]) == [
        root / "2/29N/nested/a.tif",
        root / "10/29N/z.tif",
    ]
    assert reader.discover_input_tiles(root, [2020], []) == []


@pytest.mark.parametrize("zones", [[], ["29N"]])
def test_discovery_excludes_tiff_directories_and_keeps_files(source, zones):
    source.with_name("cache.tif").mkdir()
    assert reader.discover_input_tiles(source.parents[2], [2024], zones) == [
        source
    ]


@pytest.mark.parametrize(
    "labels,codes",
    [
        (["oak", "background", "pine"], [1, 0, 2]),
        (["background", "oak"], [0, 1]),
        (["pine", "oak"], [1, 2]),
    ],
)
def test_mapping_and_tags(
    startup, source, monkeypatch, labels, *, codes, tmp_path
):
    predictor = make_predictor(labels)
    monkeypatch.setattr(TabularPredictor, "load", Mock(return_value=predictor))
    model_path, tiles, loaded, mapping = mp.validate_startup(startup)
    assert (
        model_path
        == Path("sync/predictors") / startup["MODEL_DIR"] / "autogluon"
    )
    assert tiles == [source]
    assert loaded is predictor
    assert list(mapping.items()) == list(zip(labels, codes, strict=True))
    tags = writer.build_dataset_tags(mapping, tmp_path, "genus", "tree")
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
@pytest.mark.usefixtures("source")
def test_model_contract(startup, monkeypatch, invalid):
    predictor = make_predictor()
    if invalid == "problem_type":
        predictor.problem_type = "binary"
    elif invalid == "features":
        predictor.features = lambda: list(reversed(feature_names()))
    elif invalid == "class_count":
        predictor.class_labels = [f"c{i}" for i in range(32768)]
    elif invalid == "empty_labels":
        predictor.class_labels = []
    elif invalid == "duplicate_labels":
        predictor.class_labels = ["oak", "oak"]
    else:
        predictor.class_labels = [1, 2]
    monkeypatch.setattr(TabularPredictor, "load", Mock(return_value=predictor))
    with pytest.raises(ValueError):
        mp.validate_startup(startup)


def test_features_masks_and_numeric_equivalence():
    aef = np.ones((64, 1, 6), dtype=np.int8)
    aef[0, 0, 0] = -2
    aef[0, 0, 2] = -128
    aef[:, 0, 3] = 0
    lulc = np.array([[2, 11, 2, 2, 99, 2]], dtype=np.int8)
    positions, features = processor.prepare_features(
        aef, lulc, 2, source_contract=source_contract()
    )
    assert positions.tolist() == [0, 5]
    expected = (
        np.sign(aef[:, 0, [0, 5]].T) * (aef[:, 0, [0, 5]].T / 127.5) ** 2
    )
    expected /= np.linalg.norm(expected, axis=1)[:, None]
    assert features.dtype == np.float64
    np.testing.assert_allclose(features, expected)


def test_window_batches_raw_argmax_and_tie():
    predictor = make_predictor(["oak", "pine"])
    aef = np.ones((64, 1, 6), dtype=np.int8)
    lulc = np.array([[2, 2, 2, 2, 2, 99]], dtype=np.int8)
    result = processor.process_window(
        predictor,
        aef,
        lulc,
        {
            "target_lulc": 2,
            "class_codes": {"oak": 1, "pine": 2},
            "batch_size": 2,
            "source_contract": source_contract(),
            "encoding_contract": encoding_contract(),
        },
    )
    assert [len(data) for data in predictor.calls] == [2, 2, 1]
    assert all(
        tuple(data.columns) == feature_names() for data in predictor.calls
    )
    assert result.dtype == np.int16
    np.testing.assert_array_equal(result[:2, 0, :5], 5000)
    np.testing.assert_array_equal(result[-1, 0, :5], 2)
    np.testing.assert_array_equal(result[:, 0, 5], -32768)
    predictor.predict_proba = lambda data, **_kwargs: pd.DataFrame(
        [[0.5, 0.5]] * len(data), index=data.index, columns=["oak", "pine"]
    )
    tied = processor.process_window(
        predictor,
        aef,
        lulc,
        {
            "target_lulc": 2,
            "class_codes": {"oak": 1, "pine": 2},
            "batch_size": 2,
            "source_contract": source_contract(),
            "encoding_contract": encoding_contract(),
        },
    )
    np.testing.assert_array_equal(tied[-1, 0, :5], 1)


def test_read_windows_uses_explicit_size_and_clips_edges():
    assert [
        tuple(window.flatten()) for window in reader.read_windows(5, 3, 2)
    ] == [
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
        processor.validate_probabilities(
            result, pd.RangeIndex(1), {"oak": 1, "pine": 2}
        )


def run_tile(source, output, predictor=None, overwrite=False):
    predictor = predictor or make_predictor()
    mapping = {"oak": 1, "background": 0, "pine": 2}
    tags = writer.build_dataset_tags(
        mapping, Path("model/autogluon"), "genus", "tree"
    )
    return mp.process_tile(
        source,
        output,
        {
            "predictor": predictor,
            "target_lulc": 2,
            "class_codes": mapping,
            "dataset_tags": tags,
            "overwrite": overwrite,
            "input_root": source.parents[2],
            "window_size": 2,
            "batch_size": 3,
            "source_contract": source_contract(),
            "encoding_contract": encoding_contract(),
        },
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
        assert (result.crs, result.transform) == (
            original.crs,
            original.transform,
        )
        assert result.tags(2)["class_label"] == "background"
        assert result.tags(2)["class_code"] == "0"
        assert "source_tile_path" in result.tags()
        assert len(json.loads(result.tags()["class_mapping"])) == 3
        np.testing.assert_array_equal(result.read(4), 2)
    predictor = make_predictor(error=AssertionError("must skip"))
    assert run_tile(source, output, predictor)[0] == "skipped"
    assert not predictor.calls


def test_selected_callback_preserves_tiff_contract_and_atomic_failure(
    source, tmp_path
):
    output = tmp_path / "selected.tif"
    mapping = {"oak": 1, "background": 0, "pine": 2}
    tags = writer.build_dataset_tags(
        mapping, Path("model/autogluon"), "genus", "tree"
    )
    tags.update(inference_model="existing_fold", inference_precision="fp16")
    predictor = make_predictor(
        error=AssertionError("default prediction must not run")
    )

    def selected(data, **_kwargs):
        return pd.DataFrame(
            np.tile([0.2, 0.3, 0.5], (len(data), 1)),
            index=data.index,
            columns=mapping,
        )

    options = {
        "input_root": source.parents[2],
        "window_size": 2,
        "batch_size": 3,
        "source_contract": source_contract(),
        "encoding_contract": encoding_contract(),
    }
    assert mp.process_tile(
        source,
        output,
        {
            "predictor": predictor,
            "target_lulc": 2,
            "class_codes": mapping,
            "dataset_tags": tags,
            "overwrite": False,
            "predict_proba_fn": selected,
            **options,
        },
    ) == ("written", None)
    with rasterio.open(source) as original, rasterio.open(output) as result:
        assert result.count == 4
        assert result.descriptions == (
            "probability_oak",
            "probability_background",
            "probability_pine",
            "predicted_class",
        )
        assert (result.crs, result.transform) == (
            original.crs,
            original.transform,
        )
        assert result.tags()["inference_model"] == "existing_fold"
        assert result.tags()["inference_precision"] == "fp16"
        np.testing.assert_array_equal(result.read(4), 2)
    old_bytes = output.read_bytes()
    error = RuntimeError("selected callback failed")
    with pytest.raises(RuntimeError, match="selected callback failed"):
        mp.process_tile(
            source,
            output,
            {
                "predictor": predictor,
                "target_lulc": 2,
                "class_codes": mapping,
                "dataset_tags": tags,
                "overwrite": True,
                "predict_proba_fn": Mock(side_effect=error),
                **options,
            },
        )
    assert output.read_bytes() == old_bytes
    assert not list(tmp_path.glob("*.tmp.tif"))


def test_source_errors_return_failed(source, tmp_path):
    output = tmp_path / "out.tif"
    output.write_bytes(b"old")
    status, reason = run_tile(tmp_path / "missing.tif", output, overwrite=True)
    assert status == "failed" and reason
    with rasterio.open(source, "r+") as dataset:
        dataset.descriptions = ("wrong", *feature_names()[1:], "LULC")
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

    monkeypatch.setattr(rasterio, "open", fail_writer)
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

    def open_dataset(path, mode="r", **kwargs):
        dataset = original_open(path, mode, **kwargs)
        if mode == "w":
            if failure_stage == "write":
                dataset.write = Mock(
                    side_effect=rasterio.errors.RasterioIOError("write failed")
                )
            else:
                close = dataset.close

                def fail_close():
                    close()
                    raise OSError("close failed")

                dataset.close = fail_close
        return dataset

    monkeypatch.setattr(rasterio, "open", open_dataset)
    status, reason = run_tile(source, output, overwrite=True)
    assert (status, reason) == ("failed", f"{failure_stage} failed")
    assert output.read_bytes() == b"old"
    assert not list(tmp_path.glob("*.tmp.tif"))


def test_no_input_skips_model_and_cuda_and_saves_empty_report(
    startup, monkeypatch
):
    root = startup["INPUT_ROOT"]
    (root / "root.tif").touch()
    (root / "2023/29N").mkdir(parents=True)
    (root / "2023/29N/tile.tif").touch()
    (root / "2024/29N/cache.tif").mkdir(parents=True)
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name in ("torch", "tabicl", "tabpfn", "tabdpt"):
            pytest.fail(
                "No-input startup must not import CUDA or model backends"
            )
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(torch.cuda, "is_available", Mock())
    monkeypatch.setattr(torch.cuda, "is_initialized", Mock())
    load = Mock()
    monkeypatch.setattr(TabularPredictor, "load", load)
    report = mp.run(
        startup,
        options=run_options(),
        diagnostics={"traceback_delay_seconds": 0},
    )
    torch.cuda.is_available.assert_not_called()
    torch.cuda.is_initialized.assert_not_called()
    load.assert_not_called()
    log = (startup["OUTPUT_ROOT"] / startup["MODEL_DIR"] / "log").read_text(
        encoding="utf-8"
    )
    assert log.count("Prediction completed successfully; no input tiles") == 1
    summary = (
        startup["OUTPUT_ROOT"]
        / startup["MODEL_DIR"]
        / ".state/run_summary.json"
    )
    assert report == json.loads(summary.read_text(encoding="utf-8"))
    assert report["status"] == "完成" and report["no_input_tiles"]
    assert report["years"] == [] and report["errors"] == []
    assert not Path(report["temporary_directory"]).exists()


def test_module_entry_logs_completion_to_predictor_parent(cli_args, tmp_path):
    config = {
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
    log = run_cli(tmp_path, cli_args, config)
    assert log.count("Prediction completed successfully; no input tiles") == 1


@pytest.mark.parametrize("content", [None, "[false]"])
def test_main_metadata_error_precedes_discovery_cuda_and_model(
    startup, monkeypatch, content
):
    path = (
        Path("sync/predictors")
        / startup["MODEL_DIR"]
        / "autogluon"
        / "supported_years.json"
    )
    if content is None:
        path.unlink()
    else:
        path.write_text(content, encoding="utf-8")
    cuda, load, discovery = Mock(), Mock(), Mock()
    original_iterdir = Path.iterdir

    def watch_iterdir(candidate):
        if candidate.resolve() == startup["INPUT_ROOT"].resolve():
            discovery(candidate)
        return original_iterdir(candidate)

    monkeypatch.setattr(Path, "iterdir", watch_iterdir)
    monkeypatch.setattr(torch.cuda, "is_available", cuda)
    monkeypatch.setattr(TabularPredictor, "load", load)
    with pytest.raises(FileNotFoundError if content is None else ValueError):
        mp.run(startup, options=run_options())
    cuda.assert_not_called()
    load.assert_not_called()
    discovery.assert_not_called()
    assert not list(startup["OUTPUT_ROOT"].rglob("*.tif"))


def test_main_uses_metadata_to_select_inputs_and_model(
    startup, source, monkeypatch
):
    model_path = Path("sync/predictors") / startup["MODEL_DIR"] / "autogluon"
    metadata = model_path / "supported_years.json"
    metadata.write_text("[2022, 2020, 2022]", encoding="utf-8")
    tile = startup["INPUT_ROOT"] / "2022/29N/tile.tif"
    tile.parent.mkdir(parents=True)
    tile.write_bytes(source.read_bytes())
    predictor = make_predictor()
    load = Mock(return_value=predictor)
    monkeypatch.setattr(TabularPredictor, "load", load)
    config_before = copy.deepcopy(startup)
    mp.run(
        startup,
        options=run_options(),
        diagnostics={"traceback_delay_seconds": 0},
    )
    load.assert_called_once_with(str(model_path), verbosity=4)
    assert startup == config_before
    output = (
        startup["OUTPUT_ROOT"] / startup["MODEL_DIR"] / "2022/29N/tile.tif"
    )
    assert output.is_file()
    assert not (
        startup["OUTPUT_ROOT"] / startup["MODEL_DIR"] / "2024/29N/tile.tif"
    ).exists()
    with rasterio.open(output) as dataset:
        tags = dataset.tags()
        assert tags["model_dir"] == model_path.as_posix()
        assert tags["target_level"] == startup["TARGET_LEVEL"]
        assert tags["model_group"] == startup["MODEL_GROUP"]
        np.testing.assert_array_equal(dataset.read(4), 2)
    record = completion_records(startup)[str(tile)]
    assert record["source"] == str(tile) and record["status"] == "written"
    predictor.persist.assert_called_once_with(
        models="best",
        with_ancestors=True,
        max_memory=startup["PERSIST_MAX_MEMORY"],
    )


@pytest.mark.parametrize(
    "error", [OSError("model IO failed"), ValueError("invalid probabilities")]
)
def test_main_records_errors_and_empty_results_with_one_model_load(
    startup, source, monkeypatch, error
):
    predictor = make_predictor()
    load = Mock(return_value=predictor)
    monkeypatch.setattr(TabularPredictor, "load", load)
    tiles = [
        startup["INPUT_ROOT"] / f"2024/29N/{name}.tif"
        for name in ("0_bad", "1_error", "2_written", "3_empty")
    ]
    for tile in tiles:
        tile.write_bytes(source.read_bytes())
    source.unlink()
    with rasterio.open(tiles[0], "r+") as dataset:
        dataset.descriptions = ("wrong", *feature_names()[1:], "LULC")
    with rasterio.open(tiles[3], "r+") as dataset:
        dataset.write(np.full((3, 5), 11, dtype=np.int8), 65)
    original_predict = predictor.predict_proba
    failures = [error]

    def predict(data, **kwargs):
        if failures:
            raise failures.pop()
        return original_predict(data, **kwargs)

    predictor.predict_proba = Mock(side_effect=predict)
    with pytest.raises(RuntimeError):
        mp.run(startup, options=run_options())
    assert load.call_count == predictor.persist.call_count == 1
    records = completion_records(startup)
    assert [records[str(tile)]["status"] for tile in tiles] == [
        "failed",
        "failed",
        "written",
        "empty",
    ]
    assert "source band" in records[str(tiles[0])]["error"]
    assert records[str(tiles[1])]["error"] == str(error)
    assert Path(records[str(tiles[2])]["output"]).is_file()
    log = (startup["OUTPUT_ROOT"] / startup["MODEL_DIR"] / "log").read_text(
        encoding="utf-8"
    )
    assert "Prediction completed successfully" not in log


def test_main_unrecoverable_cuda_error_stops_and_preserves_prior_records(
    startup, source, monkeypatch
):
    predictor = make_predictor()
    monkeypatch.setattr(TabularPredictor, "load", Mock(return_value=predictor))
    tiles = [
        startup["INPUT_ROOT"] / f"2024/29N/{index}.tif" for index in range(3)
    ]
    for tile in tiles:
        tile.write_bytes(source.read_bytes())
    source.unlink()
    with rasterio.open(tiles[0], "r+") as dataset:
        dataset.descriptions = ("wrong", *feature_names()[1:], "LULC")
    error = RuntimeError(
        "CUDA error: an illegal memory access was encountered"
    )
    predictor.predict_proba = Mock(side_effect=error)
    with pytest.raises(RuntimeError) as captured:
        mp.run(startup, options=run_options())
    assert captured.value is error and predictor.predict_proba.call_count == 1
    records = completion_records(startup)
    assert "source band" in records[str(tiles[0])]["error"]
    assert records[str(tiles[1])]["error"] == str(error)
    assert str(tiles[2]) not in records


def test_invalid_lulc_fails_before_inference_preserves_old_and_continues(
    startup, source, tmp_path, monkeypatch
):
    with rasterio.open(source, "r+") as dataset:
        lulc = dataset.read(65)
        lulc[0, 0] = 99
        dataset.write(lulc, 65)
    predictor = make_predictor()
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
    monkeypatch.setattr(TabularPredictor, "load", Mock(return_value=predictor))
    startup["OUTPUT_ROOT"] = tmp_path / "pipeline_out"
    with pytest.raises(RuntimeError, match="LULC"):
        mp.run(startup, options=run_options())
    assert predictor.calls
    assert (
        startup["OUTPUT_ROOT"] / startup["MODEL_DIR"] / "2024/29N/valid.tif"
    ).exists()
    assert not (
        startup["OUTPUT_ROOT"] / startup["MODEL_DIR"] / "2024/29N/tile.tif"
    ).exists()


@pytest.mark.parametrize("resident", [[], ["best_model"]])
@pytest.mark.usefixtures("source")
def test_persist_empty_warns_and_continues(
    startup, monkeypatch, resident, project_log_records
):
    predictor = make_predictor()
    predictor.model_names.return_value = resident
    monkeypatch.setattr(TabularPredictor, "load", Mock(return_value=predictor))
    mp.run(startup, options=run_options())
    predictor.model_names.assert_called_once_with(persisted=True)
    assert predictor.persist.call_count == 1 and predictor.calls
    assert (
        startup["OUTPUT_ROOT"] / startup["MODEL_DIR"] / "2024/29N/tile.tif"
    ).is_file()
    log = (startup["OUTPUT_ROOT"] / startup["MODEL_DIR"] / "log").read_text(
        encoding="utf-8"
    )
    assert ("No models are resident in memory after persist" in log) is (
        not resident
    )
    warnings = [
        record
        for record in project_log_records.records
        if record.levelno == logging.WARNING
        and "No models are resident in memory after persist"
        in record.getMessage()
    ]
    assert bool(warnings) is (not resident)


def test_main_logs_and_propagates_startup_error(
    startup, monkeypatch, project_log_records
):
    error = OSError("fatal")
    metadata = (
        Path("sync/predictors")
        / startup["MODEL_DIR"]
        / "autogluon/supported_years.json"
    )
    original = Path.read_text

    def read_text(path, *args, **kwargs):
        if path == metadata:
            raise error
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    with pytest.raises(OSError) as caught:
        mp.run(startup, options=run_options())
    assert caught.value is error
    log = (startup["OUTPUT_ROOT"] / startup["MODEL_DIR"] / "log").read_text(
        encoding="utf-8"
    )
    assert "Prediction failed" in log and "OSError: fatal" in log
    assert "Traceback (most recent call last)" in log
    assert "Prediction completed successfully" not in log
    assert any(
        record.levelno == logging.ERROR
        and record.getMessage() == "Prediction failed"
        and record.exc_info
        and record.exc_info[1] is error
        for record in project_log_records.records
    )


def test_main_uses_alternate_config_and_honors_gdal_cache(
    startup, source, monkeypatch
):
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
    values = np.ones((65, 3, 12), dtype=np.int8)
    values[64] = 11
    with rasterio.open(
        source,
        "w",
        driver="GTiff",
        width=12,
        height=3,
        count=65,
        dtype="int8",
        nodata=-128,
        crs="EPSG:32629",
        transform=from_origin(100, 200, 10, 10),
    ) as dataset:
        dataset.write(values)
        dataset.descriptions = (*feature_names(), "LULC")
    predictor = make_predictor()
    load = Mock(return_value=predictor)
    monkeypatch.setattr(TabularPredictor, "load", load)
    monkeypatch.setenv("GDAL_CACHEMAX", "67108864")
    before = copy.deepcopy(startup)
    original_predict = predictor.predict_proba

    def predict(data, **kwargs):
        assert rasterio.env.get_gdal_config("GDAL_CACHEMAX") == 67108864
        assert os.environ["GDAL_CACHEMAX"] == "67108864"
        return original_predict(data, **kwargs)

    predictor.predict_proba = predict
    with rasterio.Env(GDAL_CACHEMAX=67108864):
        mp.run(startup, options=run_options())
        assert rasterio.env.get_gdal_config("GDAL_CACHEMAX") == 67108864
    assert startup == before
    load.assert_called_once()
    assert [len(batch) for batch in predictor.calls] == [11, 10, 11, 4]
    output = (
        startup["OUTPUT_ROOT"] / startup["MODEL_DIR"] / "2024/29N/tile.tif"
    )
    with rasterio.open(output) as dataset:
        assert dataset.tags()["target_level"] == "species"
        assert dataset.tags()["model_group"] == "shrub_herb"
        np.testing.assert_array_equal(dataset.read(4), 2)
    assert completion_records(startup)[str(source)]["source"] == str(source)
    predictor.persist.assert_called_once_with(
        models="best", with_ancestors=True, max_memory=1.0
    )


@pytest.mark.parametrize("failure", [False, True])
def test_diagnostic_stage_cancels_without_false_success(
    monkeypatch, caplog, diagnostics, failure
):
    diagnostics({"traceback_delay_seconds": 120})
    arm = Mock()
    cancel = Mock()
    monkeypatch.setattr(faulthandler, "dump_traceback_later", arm)
    monkeypatch.setattr(faulthandler, "cancel_dump_traceback_later", cancel)
    caplog.set_level(logging.INFO, logger="predictor")
    primary = OSError("model read failed")
    try:
        with shared.diagnostic_stage("predict_proba", batch=1):
            assert "Stage begin: predict_proba" in caplog.text
            if failure:
                raise primary
    except OSError as caught:
        assert failure and caught is primary
    assert arm.call_count == 1 and arm.call_args.args == (120,)
    assert arm.call_args.kwargs["exit"] is False
    cancel.assert_called_once_with()
    assert ("Stage end: predict_proba" in caplog.text) is (not failure)
    assert ("Stage failed: predict_proba" in caplog.text) is failure


def test_traceback_disabled_and_nested_stage_preserves_outer_timer(
    monkeypatch, diagnostics
):
    diagnostics({"traceback_delay_seconds": 120})
    arm, cancel = Mock(), Mock()
    monkeypatch.setattr(faulthandler, "dump_traceback_later", arm)
    monkeypatch.setattr(faulthandler, "cancel_dump_traceback_later", cancel)
    with shared.diagnostic_stage("load"):
        with shared.diagnostic_stage("nested"):
            pass
        cancel.assert_not_called()
    assert arm.call_count == cancel.call_count == 1
    diagnostics({"traceback_delay_seconds": 0})
    with shared.diagnostic_stage("load"):
        pass
    assert arm.call_count == cancel.call_count == 1


@pytest.mark.parametrize("fault", ["arm", "cancel", "logging"])
def test_diagnostics_failure_preserves_model_error(
    monkeypatch, diagnostics, fault
):
    diagnostics({"traceback_delay_seconds": 120})
    arm, cancel = Mock(), Mock()
    monkeypatch.setattr(faulthandler, "dump_traceback_later", arm)
    monkeypatch.setattr(faulthandler, "cancel_dump_traceback_later", cancel)
    if fault == "logging":
        monkeypatch.setattr(
            logging.getLogger("predictor"),
            "info",
            Mock(side_effect=OSError("log failed")),
        )
    else:
        (arm if fault == "arm" else cancel).side_effect = OSError(
            "timer failed"
        )
    primary = ValueError("model contract failed")
    with (
        pytest.raises(ValueError) as caught,
        shared.diagnostic_stage("predict_proba"),
    ):
        raise primary
    assert caught.value is primary


def test_logging_shares_file_without_duplicates_and_restores_library_level(
    monkeypatch, tmp_path
):
    library = logging.getLogger("autogluon")
    foreign = logging.NullHandler()
    foreign_close = Mock()
    monkeypatch.setattr(foreign, "close", foreign_close)
    library.addHandler(foreign)
    log_path = tmp_path / "diagnostics.log"
    with ExitStack() as cleanup:
        cleanup.callback(
            setattr, logging.getLogger("predictor"), "propagate", True
        )
        cleanup.callback(library.setLevel, library.level)
        cleanup.callback(library.removeHandler, foreign)
        cleanup.callback(shared.close_logging)
        library.setLevel(logging.ERROR)
        shared.configure_logging(log_path)
        first_handlers = list(logging.getLogger("predictor").handlers)
        shared.configure_logging(log_path)
        assert all(
            handler not in library.handlers for handler in first_handlers
        )
        assert foreign in library.handlers
        owned_files = [
            handler
            for handler in logging.getLogger("predictor").handlers
            if isinstance(handler, logging.FileHandler)
        ]
        assert len(owned_files) == 1
        file_handler = owned_files[0]
        assert file_handler.level == logging.NOTSET
        assert library.handlers.count(file_handler) == 1
        logging.getLogger("autogluon.tabular").debug(
            "load details appear once"
        )
        events = []
        close = file_handler.close

        def close_file():
            assert file_handler not in library.handlers
            events.append("close")
            close()

        monkeypatch.setattr(file_handler, "close", close_file)
        monkeypatch.setattr(faulthandler, "dump_traceback_later", Mock())
        stage = shared.diagnostic_stage("load")
        stage.__enter__()
        monkeypatch.setattr(
            faulthandler,
            "cancel_dump_traceback_later",
            Mock(side_effect=lambda: events.append("cancel")),
        )
        shared.close_logging()
        assert events == ["cancel", "close"]
        shared.close_logging()
        assert events == ["cancel", "close"]
        assert library.level == logging.ERROR
        assert foreign in library.handlers
        foreign_close.assert_not_called()
        content = log_path.read_text(encoding="utf-8")
        assert content.count("load details appear once") == 1
        assert f"pid={os.getpid()}" in content
        assert not logging.getLogger("predictor").handlers
        stage.__exit__(None, None, None)


@pytest.mark.parametrize("initialized", [False, True])
def test_cuda_memory_uses_initialized_guard(monkeypatch, initialized):
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: initialized)
    available = Mock(side_effect=AssertionError("must not initialize CUDA"))
    monkeypatch.setattr(torch.cuda, "is_available", available)
    methods = {}
    for name, value in (
        ("reset_peak_memory_stats", None),
        ("memory_allocated", 10),
        ("memory_reserved", 20),
        ("max_memory_allocated", 30),
    ):
        methods[name] = Mock(return_value=value)
        monkeypatch.setattr(torch.cuda, name, methods[name])
    processor.log_cuda_memory("window_start", reset_peak=True)
    available.assert_not_called()
    assert all(
        method.call_count == int(initialized) for method in methods.values()
    )


def test_cuda_memory_failure_is_best_effort(monkeypatch, caplog):
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "memory_allocated",
        Mock(side_effect=RuntimeError("stats failed")),
    )
    processor.log_cuda_memory("after_load")
    assert "CUDA memory diagnostics failed: after_load" in caplog.text


@pytest.mark.parametrize(
    "enabled,initialized,failure",
    [
        (False, True, False),
        (True, False, False),
        (True, True, False),
        (True, True, True),
    ],
)
def test_optional_sync_is_confined_to_predict_and_skips_after_failed_call(
    monkeypatch, caplog, diagnostics, enabled, *, initialized, failure
):
    diagnostics({"cuda_synchronize": enabled, "traceback_delay_seconds": 0})
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: initialized)
    sync = Mock()
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    caplog.set_level(logging.INFO, logger="predictor")
    with shared.diagnostic_stage("load"):
        pass
    sync.assert_not_called()
    primary = OSError("prediction failed")
    with pytest.raises(OSError) if failure else nullcontext() as caught:
        with shared.diagnostic_stage("predict_proba"):
            if enabled and initialized:
                assert sync.call_count == 1
                assert "CUDA sync end: before predict_proba" in caplog.text
            if failure:
                raise primary
    if failure:
        assert caught.value is primary
    assert sync.call_count == (
        (1 if failure else 2) if enabled and initialized else 0
    )
    assert ("CUDA sync begin: after predict_proba" in caplog.text) is (
        enabled and initialized and not failure
    )


@pytest.mark.parametrize("phase", ["before", "after"])
def test_cuda_sync_failure_is_fatal_and_never_reports_success(
    monkeypatch, caplog, diagnostics, phase
):
    primary = RuntimeError("asynchronous CUDA error")
    diagnostics({"cuda_synchronize": True, "traceback_delay_seconds": 0})
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    sync = Mock(
        side_effect=[primary] if phase == "before" else [None, primary]
    )
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    predict = Mock()
    caplog.set_level(logging.INFO, logger="predictor")
    with (
        pytest.raises(RuntimeError) as caught,
        shared.diagnostic_stage("predict_proba"),
    ):
        predict()
    assert caught.value is primary
    assert predict.call_count == int(phase == "after")
    assert f"CUDA sync begin: {phase} predict_proba" in caplog.text
    assert f"CUDA sync end: {phase} predict_proba" not in caplog.text
    assert "Stage failed: predict_proba" in caplog.text
    assert "Stage end: predict_proba" not in caplog.text


@pytest.mark.parametrize(
    "error", [OSError("load failed"), RuntimeError("persist failed")]
)
@pytest.mark.usefixtures("source")
def test_fatal_startup_or_persist_always_closes_diagnostics(
    startup, monkeypatch, error
):
    predictor = make_predictor()
    load = Mock(return_value=predictor)
    if isinstance(error, OSError):
        load.side_effect = error
    else:
        predictor.persist.side_effect = error
    monkeypatch.setattr(TabularPredictor, "load", load)
    with pytest.raises(type(error)) as caught:
        mp.run(startup, options=run_options())
    assert caught.value is error
    assert not any(
        isinstance(handler, logging.FileHandler)
        for handler in logging.getLogger("predictor").handlers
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
    script = Path(__file__).resolve().parents[2] / "predict.sh"
    root = tmp_path / "shell root"
    root.mkdir()
    (root / "predict.sh").write_text(
        script.read_text(encoding="utf-8"), encoding="utf-8", newline="\n"
    )
    binary = root / "bin"
    binary.mkdir()
    fake_python = binary / "python"
    fake_python.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        'printf "%s\\0" "$@" > args.bin\n'
        'printf "%s\\n" "$GDAL_CACHEMAX" "$INIT_DONE" > env.txt\n',
        encoding="utf-8",
        newline="\n",
    )
    fake_python.chmod(0o755)
    (root / "init.sh").write_text(
        "#!/usr/bin/env bash\nexport GDAL_CACHEMAX=17\n"
        'export INIT_DONE=yes\nexport PATH="$PWD/bin:$PATH"\n',
        encoding="utf-8",
        newline="\n",
    )
    return root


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
    assert args[:2] == ["-m", "predictor.pipeline"]
    assert args[2:] == [
        "--model-dir",
        "20261016_210437_322492",
        "--input-root",
        "LargeImages/masked",
        "--output-root",
        "LargeImages/predictions",
        "--utm-zones",
        "--target-level",
        "genus",
        "--model-group",
        "tree",
        "--read-window-size",
        "1024",
        "--prediction-batch-size",
        "262144",
        "--persist-max-memory",
        "0.4",
    ]
    assert (shell_root / "env.txt").read_text().splitlines() == [
        "1073741824",
        "yes",
    ]


def test_predict_shell_passes_empty_utm_and_paths_with_spaces(
    bash, shell_root
):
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
    assert args[-3:-1] == ["--output-root", "output root with spaces"]
