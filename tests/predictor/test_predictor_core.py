"""模型无关 CPU 预处理、原生概率和六波段编码合同."""

from contextlib import ExitStack
from contextlib import nullcontext
import faulthandler
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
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
from predictor import predict as mp
from predictor import predict as pipeline
from predictor import processor
from predictor import reader
from predictor import writer

NAMES = tuple(f"A{i:02d}" for i in range(64))
LABELS = ["Populus", "background", "Alnus", "Fagus", "Betula"]
CODES = {"Populus": 1, "background": 0, "Alnus": 2, "Fagus": 3, "Betula": 4}


@pytest.mark.parametrize("model", ["sync/deploy/student", "models/student nn"])
def test_main_model_override_preserves_defaults(monkeypatch, model):
    before = pipeline.default_config()
    assert "MODEL_PATH" not in before
    assert "TASK_ID" not in before
    execute = Mock()
    monkeypatch.setenv("MODEL_PATH", "wrong/old/environment")
    monkeypatch.setattr(pipeline, "run", execute)
    monkeypatch.setattr(sys, "argv", ["predictor", "--model-dir", model])
    pipeline.main()
    execute.assert_called_once_with(
        before | {"MODEL_PATH": Path(model), "YEARS": None, "OUTPUT_DIR": None}
    )
    assert pipeline.default_config() == before


def test_main_requires_model_option_even_with_old_environment(monkeypatch):
    execute = Mock()
    monkeypatch.setenv("MODEL_PATH", "ignored/old/environment")
    monkeypatch.setattr(sys, "argv", ["predictor"])
    monkeypatch.setattr(pipeline, "run", execute)
    with pytest.raises(SystemExit) as error:
        pipeline.main()
    assert error.value.code == 2
    execute.assert_not_called()


def test_main_years_and_output_directory_last_options_win(monkeypatch):
    execute = Mock()
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.setattr(pipeline, "run", execute)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "predictor",
            "--model-dir",
            "models/student nn",
            "--year",
            "[[2024]]",
            "--year",
            "[[2023],[2024,2023]]",
            "--output-dir",
            "old",
            "--output-dir",
            "new output",
        ],
    )
    pipeline.main()
    execute.assert_called_once_with(
        pipeline.default_config()
        | {
            "MODEL_PATH": Path("models/student nn"),
            "YEARS": {2023, 2024},
            "OUTPUT_DIR": Path("new output"),
        }
    )


@pytest.mark.parametrize(
    "extra",
    [
        [],
        ["--model-dir", "model path $;[]"],
        [
            "--model-dir",
            "model path $;[]",
            "--year",
            "[[2023],[2024]]",
            "--output-dir",
            "my output $;[]",
        ],
    ],
)
def test_shell_prediction_defaults_and_overrides(tmp_path, extra):
    bash = Path("C:/Program Files/Git/bin/bash.exe")
    command = str(bash) if bash.exists() else shutil.which("bash")
    if command is None:
        pytest.skip("Bash unavailable")
    script = Path(__file__).resolve().parents[2] / "predict.sh"
    shutil.copyfile(script, tmp_path / "predict.sh")
    (tmp_path / "init.sh").write_text("", encoding="utf-8")
    binary = tmp_path / "bin/python"
    binary.parent.mkdir()
    binary.write_text(
        '#!/usr/bin/env bash\nprintf "%s\\n" "$@" > captured\n',
        encoding="utf-8",
    )
    binary.chmod(0o755)
    result = subprocess.run(
        [
            command,
            "-c",
            'export PATH="$PWD/bin:$PATH"; exec bash ./predict.sh "$@"',
            "test",
            *extra,
        ],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "captured").read_text(
        encoding="utf-8"
    ).splitlines() == [
        "-m",
        "predictor.predict",
        "--model-dir",
        "sync/predictors/20261118_202735_685292/deploy/student_nn_torch",
        "--year",
        "[[2017,2018,2019,2020,2021,2022,2023,2024]]",
        *extra,
    ]


@pytest.mark.parametrize(
    "arguments",
    [
        ["old/positional/model"],
        ["--model-dir", "model", "old/positional/model"],
        ["--model-dir", "model", "--years", "2024"],
        ["--model-dir", "model", "--year", "not-json"],
    ],
)
def test_main_rejects_removed_or_malformed_cli(monkeypatch, arguments):
    execute = Mock()
    monkeypatch.setenv("MODEL_PATH", "ignored/old/environment")
    monkeypatch.setattr(sys, "argv", ["predictor", *arguments])
    monkeypatch.setattr(pipeline, "run", execute)
    with pytest.raises(SystemExit) as error:
        pipeline.main()
    assert error.value.code == 2
    execute.assert_not_called()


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


@pytest.mark.parametrize("kind", ["dense", "empty", "mixed"])
def test_features_match_independent_float64_formula(kind):
    values = make_window(kind)
    positions, features = processor.prepare_features(
        values[:64], values[64], 2, source_contract=source_contract()
    )
    flat = values[:64].reshape(64, -1).T
    mask = (values[64].reshape(-1) == 2) & (flat != -128).all(axis=1)
    expected_positions = np.flatnonzero(mask)
    transformed = (
        np.sign(flat[mask].astype(np.float64))
        * (flat[mask].astype(np.float64) / 127.5) ** 2
    )
    norms = np.linalg.norm(transformed, axis=1)
    positive = norms > 0
    np.testing.assert_array_equal(positions, expected_positions[positive])
    np.testing.assert_allclose(
        features, transformed[positive] / norms[positive, None], rtol=0, atol=0
    )
    assert features.dtype == np.float64


@pytest.mark.parametrize("kind", ["dense", "empty", "mixed"])
def test_native_window_keeps_model_order_and_empty_semantics(kind):
    values, context = make_window(kind), make_context()
    result = processor.run_window(values, context)
    positions, features = processor.prepare_features(
        values[:64], values[64], 2, source_contract=source_contract()
    )
    expected = np.full((6, 5, 7), -32768, dtype=np.int16)
    for start in range(0, len(positions), 3):
        rows = slice(start, start + 3)
        frame = pd.DataFrame(features[rows], columns=NAMES)
        probs = context["predictor"].predict_proba(frame).to_numpy()
        expected.reshape(6, -1)[:-1, positions[rows]] = np.round(
            probs.T * 10000
        ).astype(np.int16)
        expected.reshape(6, -1)[-1, positions[rows]] = np.array(
            list(CODES.values())
        )[probs.argmax(axis=1)]
    np.testing.assert_array_equal(result["encoded"], expected)
    assert result["valid_pixels"] == len(positions)


@pytest.mark.parametrize(
    "bad", ["columns", "index", "nan", "sum", "negative", "shape", "array"]
)
def test_invalid_native_probability_is_rejected(bad):
    frame = pd.DataFrame(np.full((3, 5), 0.2), columns=LABELS)
    if bad == "columns":
        frame = frame.iloc[:, ::-1]
    elif bad == "index":
        frame.index = [3, 4, 5]
    elif bad == "nan":
        frame.iloc[0, 0] = np.nan
    elif bad == "sum":
        frame.iloc[0, 0] = 0.3
    elif bad == "negative":
        frame.iloc[0, 0] = -0.1
    elif bad == "shape":
        frame = frame.iloc[:2]
    elif bad == "array":
        frame = frame.to_numpy()
    with pytest.raises(ValueError):
        processor.validate_probabilities(frame, pd.RangeIndex(3), CODES)


def test_argmax_uses_unquantized_probabilities_and_first_exact_tie():
    context, values = make_context(), make_window()
    context["batch_size"] = 64
    probabilities = np.tile([0.200001, 0.200002, 0.199997, 0.2, 0.2], (35, 1))
    probabilities[1] = 0.2
    context["predictor"].predict_proba.side_effect = lambda data, **_kw: (
        pd.DataFrame(
            probabilities[: len(data)], index=data.index, columns=LABELS
        )
    )
    output = processor.run_window(values, context)["encoded"].reshape(6, -1)
    assert output[-1, 0] == 0
    assert output[-1, 1] == 1
    np.testing.assert_array_equal(output[:-1, 0], 2000)


def test_metadata_uses_dynamic_class_mapping(tmp_path):
    tags = writer.build_dataset_tags(CODES, tmp_path, "genus", "tree")
    profile = writer.build_output_profile(
        {"crs": None, "transform": None, "width": 7, "height": 5}, 5
    )
    assert profile["count"] == 6
    assert "Populus" in tags["class_mapping"]
    assert list(reader.read_windows(7, 5, 3)) == list(
        pipeline.read_windows(7, 5, 3)
    )


def feature_names():
    """构造独立的输入波段预期."""
    return tuple(f"A{i:02d}" for i in range(64))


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


@pytest.mark.parametrize("invalid", ["none", "features", "problem", "labels"])
def test_load_model_uses_native_contract_and_class_label_order(
    monkeypatch, tmp_path, invalid
):
    context = make_context()
    model = context["predictor"]
    model.problem_type = "regression" if invalid == "problem" else "multiclass"
    model.features = lambda: (
        ["wrong"] if invalid == "features" else list(NAMES)
    )
    if invalid == "labels":
        model.class_labels = ["Alnus", "Alnus"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "fake GPU")
    load = Mock(return_value=model)
    monkeypatch.setattr(TabularPredictor, "load", load)
    if invalid == "none":
        loaded, codes = processor.load_model(tmp_path, source_contract())
        assert loaded is model and codes == CODES
        assert list(codes) == LABELS
    else:
        with pytest.raises(ValueError):
            processor.load_model(tmp_path, source_contract())
    load.assert_called_once()
