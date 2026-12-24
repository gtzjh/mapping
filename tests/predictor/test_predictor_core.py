"""模型无关 CPU 预处理、原生概率和双栅格编码合同."""

from collections.abc import Callable, Iterator, Sequence
import faulthandler
from hashlib import sha256
from importlib import import_module
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sys
import time
from types import SimpleNamespace
from typing import IO
from unittest.mock import Mock
from unittest.mock import PropertyMock

from autogluon.tabular import TabularPredictor
import numpy as np
from numpy.typing import NDArray
import pandas as pd
import pytest
import rasterio
from rasterio.io import DatasetWriterBase
from rasterio.transform import from_origin
import torch

import predictor as shared
from predictor import predict as mp
from predictor import predict as pipeline
from predictor import processor
from predictor import reader
from predictor import writer

pytest_plugins = ("pytester",)

NAMES = tuple(f"A{i:02d}" for i in range(64))
LABELS = ["Populus", "background", "Alnus", "Fagus", "Betula"]
CODES = {"Populus": 1, "background": 0, "Alnus": 2, "Fagus": 3, "Betula": 4}


@pytest.mark.parametrize("model", ["sync/deploy/student", "models/student nn"])
def test_main_model_override_preserves_defaults(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    """命令行模型目录覆盖配置并保留基础默认值."""
    before = pipeline.default_config()
    np.testing.assert_equal(
        "MODEL_PATH" in before, False, err_msg=repr(before)
    )
    np.testing.assert_equal("TASK_ID" in before, False, err_msg=repr(before))
    np.testing.assert_equal("TARGET_LEVEL" in before, False)
    np.testing.assert_equal((before["N_DEVICES"], before["N_JOBS"]), (-1, 1))
    execute = Mock()
    monkeypatch.setenv("MODEL_PATH", "wrong/old/environment")
    monkeypatch.setattr(pipeline, "run", execute)
    monkeypatch.setattr(sys, "argv", ["predictor", "--model-dir", model])
    pipeline.main()
    execute.assert_called_once_with(
        before | {"MODEL_PATH": Path(model), "YEARS": None, "OUTPUT_DIR": None}
    )
    np.testing.assert_equal(pipeline.default_config(), before)


def test_main_requires_model_option_even_with_old_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """旧环境变量不能代替必填的模型目录选项."""
    execute = Mock()
    monkeypatch.setenv("MODEL_PATH", "ignored/old/environment")
    monkeypatch.setattr(sys, "argv", ["predictor"])
    monkeypatch.setattr(pipeline, "run", execute)
    with pytest.raises(SystemExit) as error:
        pipeline.main()
    np.testing.assert_equal(error.value.code, 2)
    execute.assert_not_called()


def test_main_years_and_output_directory_last_options_win(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """重复提供年份和输出目录时采用最后一个值."""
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


def test_parallel_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    """重复并行选项采用最后一个值, 模型路径仍按完整参数解析."""
    execute = Mock()
    monkeypatch.setattr(pipeline, "run", execute)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "predictor",
            "--model-dir",
            "models/student nn",
            "--n-devices",
            "-1",
            "--n-devices",
            "2",
            "--n-jobs",
            "1",
            "--n-jobs",
            "3",
        ],
    )
    pipeline.main()
    execute.assert_called_once_with(
        pipeline.default_config()
        | {
            "MODEL_PATH": Path("models/student nn"),
            "YEARS": None,
            "OUTPUT_DIR": None,
            "N_DEVICES": 2,
            "N_JOBS": 3,
        }
    )


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--n-devices", "0"),
        ("--n-devices", "-2"),
        ("--n-devices", "1.5"),
        ("--n-jobs", "0"),
        ("--n-jobs", "-1"),
        ("--n-jobs", "1.5"),
    ],
)
def test_invalid_parallel_cli(
    monkeypatch: pytest.MonkeyPatch, option: str, value: str
) -> None:
    """非法设备或进程数在实际运行前触发 CLI 解析错误."""
    execute = Mock()
    monkeypatch.setattr(pipeline, "run", execute)
    monkeypatch.setattr(
        sys, "argv", ["predictor", "--model-dir", "model", option, value]
    )
    with pytest.raises(SystemExit) as error:
        pipeline.main()
    np.testing.assert_equal(error.value.code, 2)
    execute.assert_not_called()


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
            "--n-devices",
            "1",
            "--n-jobs",
            "2",
        ],
    ],
)
def test_shell_prediction_defaults_and_overrides(
    pytester: pytest.Pytester, extra: list[str]
) -> None:
    """通过 Bash 检查真实传给 Python 的逐项参数."""
    tmp_path = pytester.path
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
    result = pytester.run(
        command,
        "-c",
        'export PATH="$PWD/bin:$PATH"; exec bash ./predict.sh "$@"',
        "test",
        *extra,
    )
    np.testing.assert_equal(result.ret, 0, result.stderr.str())
    captured = (tmp_path / "captured").read_text(encoding="utf-8").splitlines()
    expected = [
        "-m",
        "predictor.predict",
        "--model-dir",
        "sync/predictors/20261118_202735_685292/deploy/student_nn_torch",
        "--n-devices",
        "-1",
        "--n-jobs",
        "1",
        *extra,
    ]
    np.testing.assert_equal(captured, expected)


@pytest.mark.parametrize(
    "arguments",
    [
        ["old/positional/model"],
        ["--model-dir", "model", "old/positional/model"],
        ["--model-dir", "model", "--years", "2024"],
        ["--model-dir", "model", "--year", "not-json"],
    ],
)
def test_main_rejects_removed_or_malformed_cli(
    monkeypatch: pytest.MonkeyPatch, arguments: list[str]
) -> None:
    """遇到旧参数或非法年份时返回 CLI 解析错误."""
    execute = Mock()
    monkeypatch.setenv("MODEL_PATH", "ignored/old/environment")
    monkeypatch.setattr(sys, "argv", ["predictor", *arguments])
    monkeypatch.setattr(pipeline, "run", execute)
    with pytest.raises(SystemExit) as error:
        pipeline.main()
    np.testing.assert_equal(error.value.code, 2)
    execute.assert_not_called()


def source_contract() -> dict:
    """给出测试使用的源栅格合同."""
    return {
        "feature_names": NAMES,
        "nodata": -128,
        "dtype": "int8",
        "valid_lulc": (2, 11),
    }


def native_model() -> SimpleNamespace:
    """返回按输入行计算确定性原生概率的模型替身."""

    def predict(
        data: pd.DataFrame, *, as_multiclass: bool = True
    ) -> pd.DataFrame:
        np.testing.assert_equal(as_multiclass, True)
        np.testing.assert_equal(
            isinstance(data, pd.DataFrame), True, err_msg=repr(type(data))
        )
        np.testing.assert_equal(list(data.columns), list(NAMES))
        np.testing.assert_equal(data.to_numpy().dtype, np.dtype(np.float64))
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


def make_context(
    *,
    raw_gpu: bool = False,
    post_gpu: bool = False,
    pinned: bool | None = None,
) -> dict:
    """构造测试用的模型、瓦片和批次上下文."""
    options = {"raw_gpu": raw_gpu, "post_gpu": post_gpu}
    if pinned is not None:
        options["pinned"] = pinned
    return {
        "predictor": native_model(),
        "source_contract": source_contract(),
        "encoding_contract": {
            "dtype": "uint8",
            "nodata": 255,
            "scale": 254,
        },
        "class_codes": CODES.copy(),
        "target_lulc": 2,
        "batch_size": 3,
        "base_seed": 42,
        "seed_protocol": "sha256-v1",
        "source_relative": "2024/32N/test.tif",
        "window_geometry": (0, 0, 7, 5),
        "window_index": 1,
        "options": options,
    }


def make_window(kind: str = "dense") -> NDArray[np.int8]:
    """构造密集、混合或空窗口."""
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
def test_features_match_independent_float64_formula(kind: str) -> None:
    """逐项比较有效位置和独立公式生成的双精度特征."""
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
    np.testing.assert_equal(features.dtype, np.dtype(np.float64))


@pytest.mark.parametrize("kind", ["dense", "empty", "mixed"])
def test_native_window_keeps_model_order_and_empty_semantics(
    kind: str,
) -> None:
    """验证整窗编码、模型列顺序与空窗口计数."""
    values, context = make_window(kind), make_context()
    result = processor.run_window(values, context)
    positions, features = processor.prepare_features(
        values[:64], values[64], 2, source_contract=source_contract()
    )
    expected = np.full((6, 5, 7), 255, dtype=np.uint8)
    for start in range(0, len(positions), 3):
        rows = slice(start, start + 3)
        frame = pd.DataFrame(features[rows], columns=NAMES)
        probs = context["predictor"].predict_proba(frame).to_numpy()
        expected.reshape(6, -1)[:-1, positions[rows]] = np.round(
            probs.T * 254
        ).astype(np.uint8)
        expected.reshape(6, -1)[-1, positions[rows]] = np.array(
            list(CODES.values())
        )[probs.argmax(axis=1)]
        raw = result["encoded"].reshape(6, -1)[:-1, positions[rows]]
        np.testing.assert_allclose(
            raw / 254, probs.T, atol=1 / 508 + 1e-12, rtol=0
        )
    np.testing.assert_array_equal(result["encoded"], expected)
    np.testing.assert_equal(result["valid_pixels"], len(positions))


def test_uint8_endpoints() -> None:
    """验证概率端点、等分和量化后的数据类型."""
    context = make_context()
    context["batch_size"] = 64
    pred = context["predictor"].predict_proba
    pred.side_effect = None
    pred.return_value = pd.DataFrame(
        [[1.0, 0.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0, 0.0]],
        columns=LABELS,
    )
    values = np.ones((65, 1, 2), dtype=np.int8)
    values[64] = 2
    result = processor.run_window(values, context)["encoded"]
    np.testing.assert_equal(result.dtype, np.dtype("uint8"))
    np.testing.assert_array_equal(
        result[:, 0].T, [[254, 0, 0, 0, 0, 1], [127, 127, 0, 0, 0, 1]]
    )


def test_uint8_capacity() -> None:
    """类别码允许 254 个非背景类并保持原生顺序."""
    outputs = import_module("predictor.outputs")
    labels = [f"c{i}" for i in range(254)]
    ordered = [*labels[:2], "background", *labels[2:]]
    codes = outputs.class_codes(ordered)
    np.testing.assert_equal(list(codes), ordered)
    np.testing.assert_equal([codes["background"], codes["c253"]], [0, 254])
    np.testing.assert_equal(outputs.class_codes(labels)["c253"], 254)
    with pytest.raises(ValueError, match="254"):
        outputs.class_codes([*labels, "overflow"])
    with pytest.raises(ValueError, match="254"):
        outputs.class_codes([*ordered, "overflow"])


def test_uint8_inference_identity(tmp_path: Path) -> None:
    """身份保留新编码合同且旧编码产生不同的推理身份."""
    identity = pipeline.build_model_identity(tmp_path, make_context())
    np.testing.assert_equal(
        identity["settings"]["encoding"],
        dict(encoding_contract(), layout="class_prob_v1"),
    )
    np.testing.assert_equal(json.loads(json.dumps(identity)), identity)
    settings = dict(
        identity["settings"],
        encoding={"dtype": "int16", "nodata": -32768, "scale": 10000},
    )
    old_payload = json.dumps(
        {"package_id": identity["package_id"], "settings": settings},
        sort_keys=True,
        separators=(",", ":"),
    )
    np.testing.assert_equal(
        sha256(old_payload.encode()).hexdigest() == identity["inference_id"],
        False,
    )


@pytest.mark.parametrize(
    "bad", ["columns", "index", "nan", "sum", "negative", "shape", "array"]
)
def test_invalid_native_probability_is_rejected(bad: str) -> None:
    """拒绝有误的原生输出类型、索引、标签或概率."""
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
    messages = {
        "array": "DataFrame",
        "columns": "概率列",
        "index": "shape/index",
        "shape": "shape/index",
        "nan": "概率必须有限",
        "negative": "概率必须有限",
        "sum": "概率行和",
    }
    with pytest.raises(ValueError, match=messages[bad]):
        processor.validate_probabilities(frame, pd.RangeIndex(3), CODES)


def test_argmax_uses_unquantized_probabilities_and_first_exact_tie() -> None:
    """近似并列按原始概率选类; 完全并列选第一类."""
    context, values = make_context(), make_window()
    context["batch_size"] = 64
    probabilities = np.tile([0.200001, 0.200002, 0.199997, 0.2, 0.2], (35, 1))
    probabilities[1] = 0.2

    def predict_proba(
        data: pd.DataFrame, *, as_multiclass: bool
    ) -> pd.DataFrame:
        np.testing.assert_equal(as_multiclass, True)
        return pd.DataFrame(
            probabilities[: len(data)], index=data.index, columns=LABELS
        )

    context["predictor"].predict_proba.side_effect = predict_proba
    output = processor.run_window(values, context)["encoded"].reshape(6, -1)
    np.testing.assert_equal(output[-1, 0], 0)
    np.testing.assert_equal(output[-1, 1], 1)
    np.testing.assert_array_equal(output[:-1, 0], 51)


@pytest.mark.parametrize("prebuilt", [True, False])
def test_mixed_dataset_tags(
    source: Path, tmp_path: Path, *, prebuilt: bool
) -> None:
    """验证两种标签路径都按模型顺序写入混合学名且不指定统一分类层级."""
    codes = {
        "Poaceae": 1,
        "background": 0,
        "Artemisia": 2,
        "Plantago lanceolata": 3,
    }
    metadata: dict = {
        "model_dir": tmp_path,
        "model_group": "shrub_herb",
    }
    if prebuilt:
        metadata["dataset_tags"] = writer.build_dataset_tags(
            codes, tmp_path, "shrub_herb"
        )
    with rasterio.open(source) as src:
        plan = writer.prepare_output(src.profile, codes, metadata)
    class_path, prob_path = (
        tmp_path / "mixed_class.tif",
        tmp_path / "mixed_prob.tif",
    )
    for path, profile in (
        (class_path, plan["class_profile"]),
        (prob_path, plan["profile"]),
    ):
        with rasterio.open(path, "w", **profile) as output:
            writer.configure_output(
                output, codes, plan["dataset_tags"], source.name
            )
        with rasterio.open(path) as ds:
            np.testing.assert_equal("target_level" in ds.tags(), False)
            np.testing.assert_equal(ds.tags()["model_group"], "shrub_herb")
            np.testing.assert_equal(
                ds.tags()["model_dir"], tmp_path.as_posix()
            )
            np.testing.assert_equal(
                json.loads(ds.tags()["class_mapping"]),
                [
                    {"label": name, "code": code, "probability_band": i}
                    for i, (name, code) in enumerate(codes.items(), 1)
                ],
            )
    with rasterio.open(prob_path) as ds:
        np.testing.assert_equal(ds.count, 4)
        for band, (name, code) in enumerate(codes.items(), 1):
            np.testing.assert_equal(
                ds.descriptions[band - 1], f"probability_{name}"
            )
            np.testing.assert_equal(ds.tags(band)["class_label"], name)
            np.testing.assert_equal(ds.tags(band)["class_code"], str(code))
        np.testing.assert_equal(ds.scales, (1 / 254,) * 4)
    with rasterio.open(class_path) as ds:
        np.testing.assert_equal(ds.count, 1)
        np.testing.assert_equal(ds.descriptions, ("predicted_class",))
        np.testing.assert_equal(ds.scales, (1.0,))


def test_metadata_uses_dynamic_class_mapping(tmp_path: Path) -> None:
    """验证类别映射标签、波段数和窗口枚举."""
    tags = writer.build_dataset_tags(CODES, tmp_path, "tree")
    profile = writer.build_output_profile(
        {"crs": None, "transform": None, "width": 7, "height": 5}, 5
    )
    np.testing.assert_equal(profile["count"], 5)
    np.testing.assert_equal(
        "Populus" in tags["class_mapping"], True, err_msg=tags["class_mapping"]
    )
    np.testing.assert_equal(
        list(reader.read_windows(7, 5, 3)),
        list(pipeline.read_windows(7, 5, 3)),
    )


def feature_names() -> tuple[str, ...]:
    """构造独立的输入波段预期."""
    return tuple(f"A{i:02d}" for i in range(64))


def encoding_contract() -> dict:
    """构造独立的本次输出编码合同."""
    return {
        "dtype": "uint8",
        "nodata": 255,
        "scale": 254,
        "block_size": 1024,
    }


def run_options() -> dict:
    """使用 CPU 并关闭年度审核以便小型本地集成测试."""
    return {
        "raw_gpu": False,
        "post_gpu": False,
        "pipeline": False,
        "enable_year_end_audit": False,
    }


@pytest.fixture(autouse=True)
def close_test_logging() -> Iterator[None]:
    """确保直接测试启动入口时也关闭本次日志句柄."""
    yield
    shared.close_logging()


@pytest.fixture
def project_log_records(
    caplog: pytest.LogCaptureFixture,
) -> Iterator[pytest.LogCaptureFixture]:
    """从标准日志 API 观察 predictor 日志记录及异常信息."""
    logger = logging.getLogger("predictor")
    logger.addHandler(caplog.handler)
    caplog.set_level(logging.INFO, logger="predictor")
    yield caplog
    logger.removeHandler(caplog.handler)


@pytest.fixture(name="diagnostics")
def fixture_diagnostics(tmp_path: Path) -> Iterator[Callable[[dict], None]]:
    """经公开操作设置本次诊断选项并在测试结束后关闭."""

    def configure(options: dict) -> None:
        shared.configure_logging(
            tmp_path / "diagnostics.log",
            log_level=logging.INFO,
            cuda_synchronize=options.get("cuda_synchronize", False),
            traceback_delay_seconds=options["traceback_delay_seconds"],
        )
        logging.getLogger("predictor").propagate = True

    yield configure
    shared.close_logging()


def make_predictor(
    labels: Sequence[str] = ("oak", "background", "pine"),
    error: Exception | None = None,
) -> SimpleNamespace:
    """记录模型实际接收的特征并提供可控的概率或异常."""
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

    def predict_proba(
        data: pd.DataFrame, *, as_multiclass: bool
    ) -> pd.DataFrame:
        if as_multiclass is not True:
            pytest.fail(f"Expected as_multiclass=True, got {as_multiclass!r}")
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


@pytest.fixture(name="source")
def fixture_source(tmp_path: Path) -> Path:
    """写入含 64 个特征带和土地覆盖带的微型 TIFF."""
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
    tmp_path: Path, content: str
) -> None:
    """利用相同年份集合检验顺序、去重和元数据原文."""
    path = tmp_path / "supported_years.json"
    path.write_text(content, encoding="utf-8")
    np.testing.assert_equal(
        reader.load_supported_years(tmp_path), (2020, 2022)
    )
    np.testing.assert_equal(path.read_text(encoding="utf-8"), content)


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
def test_supported_years_reader_rejects_invalid_metadata(
    tmp_path: Path, content: bytes
) -> None:
    """拒绝无法解析或不符合年份合同的元数据并报告来源."""
    path = tmp_path / "supported_years.json"
    path.write_bytes(content)
    with pytest.raises(ValueError, match=re.escape(str(path))) as caught:
        reader.load_supported_years(tmp_path)
    if str(path) not in str(caught.value):
        pytest.fail(f"Expected {path!s} in {caught.value!s}")


def test_supported_years_reader_requires_json_without_csv_fallback(
    tmp_path: Path,
) -> None:
    """只识别部署目录的 JSON 年份文件."""
    model = tmp_path / "autogluon"
    model.mkdir()
    csv = tmp_path / "train_predictions.csv"
    csv.write_text("year,prediction\n2020,oak\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        reader.load_supported_years(model)
    np.testing.assert_equal(list(model.iterdir()), [])


def test_supported_years_reader_preserves_file_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """文件权限错误保留原异常对象."""
    primary = PermissionError("metadata access denied")
    path = tmp_path / "supported_years.json"
    path.write_text("[2020]", encoding="utf-8")
    path_open = Path.open

    def denied_open(
        candidate: Path,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> IO:
        if candidate == path:
            raise primary
        return path_open(candidate, mode, buffering, encoding, errors, newline)

    monkeypatch.setattr(Path, "open", denied_open)
    with pytest.raises(PermissionError) as caught:
        reader.load_supported_years(tmp_path)
    if caught.value is not primary:
        pytest.fail(f"Unexpected metadata error: {caught.value!r}")


def test_discovery_keeps_all_canonical_first_level_year_dirs(
    source: Path, tmp_path: Path
) -> None:
    """发现所有第一层标准年份目录中的合法瓦片."""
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
        "\uff12\uff10\uff12\uff10/29N/unicode.tif",
        " 2020/29N/space.tif",
        "notes/2020/29N/nested_year.tif",
        "root.tif",
        "2020/29N/incomplete.tmp.tif",
    ]
    for relative in relative_paths:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
    np.testing.assert_equal(
        reader.discover_input_tiles(root, (2022, 2020), []),
        [
            root / "2019/29N/old.tif",
            root / "2020/29N/a.tif",
            root / "2020/29N/b.tif",
            root / "2021/29N/gap.tif",
            root / "2022/29N/z.tif",
            root / "2023/29N/new.tif",
        ],
    )


def test_discovery_numeric_year_order_utm_filter_and_temporary_exclusion(
    source: Path, tmp_path: Path
) -> None:
    """按数值年份与路径排序并应用 UTM 过滤."""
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
    np.testing.assert_equal(
        reader.discover_input_tiles(root, [10, 2, 10], []),
        [
            root / "2/29N/nested/a.tif",
            root / "2/30N/b.tif",
            root / "10/29N/z.tif",
        ],
    )
    np.testing.assert_equal(
        reader.discover_input_tiles(root, [2, 10], ["29N"]),
        [root / "2/29N/nested/a.tif", root / "10/29N/z.tif"],
    )
    np.testing.assert_equal(
        reader.discover_input_tiles(root, [2020], ["29N"]),
        [root / "2/29N/nested/a.tif", root / "10/29N/z.tif"],
    )
    np.testing.assert_equal(
        reader.discover_input_tiles(root, [2020], ["31N"]), []
    )


@pytest.mark.parametrize("zones", [[], ["29N"]])
def test_discovery_excludes_tiff_directories_and_keeps_files(
    source: Path, zones: list[str]
) -> None:
    """排除带 TIFF 后缀的目录."""
    source.with_name("cache.tif").mkdir()
    np.testing.assert_equal(
        reader.discover_input_tiles(source.parents[2], [2024], zones), [source]
    )


def test_read_windows_uses_explicit_size_and_clips_edges() -> None:
    """按指定窗口大小切分并裁剪影像边缘."""
    np.testing.assert_equal(
        [tuple(window.flatten()) for window in reader.read_windows(5, 3, 2)],
        [
            (0, 0, 2, 2),
            (2, 0, 2, 2),
            (4, 0, 1, 2),
            (0, 2, 2, 1),
            (2, 2, 2, 1),
            (4, 2, 1, 1),
        ],
    )


def run_tile(
    source: Path,
    output: Path,
    predictor: SimpleNamespace | None = None,
    overwrite: bool = False,
) -> tuple[str, str | None]:
    """使用测试替身与固定配置执行单个瓦片."""
    predictor = predictor or make_predictor()
    mapping = {"oak": 1, "background": 0, "pine": 2}
    tags = writer.build_dataset_tags(mapping, Path("model/autogluon"), "tree")
    tags.update(package_id="package-test", inference_id="inference-test")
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


def test_tiff_contract_paths_and_skip(source: Path, tmp_path: Path) -> None:
    """检验写出位置、空间元数据、波段编码和已有文件跳过."""
    root = tmp_path / "input"
    output = mp.relative_output_path(source, root, tmp_path / "out", "stamp")
    np.testing.assert_equal(output, tmp_path / "out/stamp/2024/29N/tile.tif")
    if (
        mp.relative_output_path(
            root / "2025/29N/tile.tif", root, tmp_path / "out", "stamp"
        )
        == output
    ):
        pytest.fail(f"Both years resolved to {output}")
    with rasterio.open(source, "r+") as original:
        lulc = original.read(65)
        lulc[-1, -1] = 11
        original.write(lulc, 65)
    np.testing.assert_equal(run_tile(source, output), ("written", None))
    class_path = output.with_name("tile_class.tif")
    prob_path = output.with_name("tile_prob.tif")
    np.testing.assert_equal(
        sorted(output.parent.glob("*.tif")), [class_path, prob_path]
    )
    with (
        rasterio.open(source) as original,
        rasterio.open(class_path) as classes,
        rasterio.open(prob_path) as probabilities,
    ):
        np.testing.assert_equal((classes.count, probabilities.count), (1, 3))
        np.testing.assert_equal(classes.descriptions, ("predicted_class",))
        np.testing.assert_equal(classes.scales, (1.0,))
        np.testing.assert_equal(probabilities.scales, (1 / 254,) * 3)
        np.testing.assert_equal(
            probabilities.descriptions,
            ("probability_oak", "probability_background", "probability_pine"),
        )
        np.testing.assert_equal(
            probabilities.tags(2)["class_label"], "background"
        )
        np.testing.assert_equal(probabilities.tags(2)["class_code"], "0")
        for result in (classes, probabilities):
            _check_product_metadata(result, original)
        mask = np.full((3, 5), 255, dtype=np.uint8)
        mask[-1, -1] = 0
        expected = np.full((4, 3, 5), 255, dtype=np.uint8)
        expected[:, mask != 0] = np.array([51, 76, 127, 2])[:, None]
        actual = np.concatenate((probabilities.read(), classes.read()))
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(classes.dataset_mask(), mask)
        np.testing.assert_array_equal(probabilities.dataset_mask(), mask)
    predictor = make_predictor(error=AssertionError("must skip"))
    np.testing.assert_equal(run_tile(source, output, predictor)[0], "skipped")
    np.testing.assert_equal(predictor.calls, [])


def _check_product_metadata(
    result: rasterio.io.DatasetReader, original: rasterio.io.DatasetReader
) -> None:
    """核对类别和概率图共有的栅格与模型元数据."""
    np.testing.assert_equal(result.dtypes, ("uint8",) * result.count)
    np.testing.assert_equal(result.nodata, 255)
    np.testing.assert_equal(result.offsets, (0.0,) * result.count)
    np.testing.assert_equal(result.block_shapes, [(1024, 1024)] * result.count)
    np.testing.assert_equal(result.compression.value, "ZSTD")
    np.testing.assert_equal(
        (result.crs, result.transform, result.width, result.height),
        (original.crs, original.transform, original.width, original.height),
    )
    tags = result.tags()
    np.testing.assert_equal(tags["source_tile_path"], "2024/29N/tile.tif")
    np.testing.assert_equal(tags["model_group"], "tree")
    np.testing.assert_equal(tags["model_dir"], "model/autogluon")
    np.testing.assert_equal(tags["package_id"], "package-test")
    np.testing.assert_equal(tags["inference_id"], "inference-test")
    np.testing.assert_equal(
        tags["classification_rule"],
        "argmax before probability quantization; "
        "first model class wins exact ties",
    )
    np.testing.assert_equal(
        json.loads(tags["class_mapping"]),
        [
            {"label": "oak", "code": 1, "probability_band": 1},
            {"label": "background", "code": 0, "probability_band": 2},
            {"label": "pine", "code": 2, "probability_band": 3},
        ],
    )


def test_paired_products(source: Path, tmp_path: Path) -> None:
    """文件名主体含点时仍准确发布两种正式栅格."""
    dest = tmp_path / "A.01.tif"
    np.testing.assert_equal(run_tile(source, dest), ("written", None))
    np.testing.assert_equal(dest.exists(), False)
    with (
        rasterio.open(tmp_path / "A.01_class.tif") as classes,
        rasterio.open(tmp_path / "A.01_prob.tif") as probabilities,
    ):
        np.testing.assert_equal(
            (
                classes.count,
                probabilities.count,
                classes.nodata,
                probabilities.nodata,
            ),
            (1, 3, 255, 255),
        )
        np.testing.assert_equal(classes.descriptions, ("predicted_class",))
        np.testing.assert_equal(
            probabilities.descriptions,
            ("probability_oak", "probability_background", "probability_pine"),
        )
        np.testing.assert_allclose(
            probabilities.scales, [1 / 254] * 3, atol=1e-12, rtol=0
        )
        np.testing.assert_array_equal(
            probabilities.read()[:, 0, 0], [51, 76, 127]
        )
        np.testing.assert_array_equal(classes.read(1), 2)
        np.testing.assert_array_equal(
            classes.dataset_mask(), probabilities.dataset_mask()
        )


@pytest.mark.parametrize("product", ["class", "prob"])
def test_skip_when_only_one_output_exists(
    source: Path, tmp_path: Path, product: str
) -> None:
    """无覆盖权限时单边正式文件即触发跳过."""
    existing = tmp_path / f"out_{product}.tif"
    existing.write_bytes(b"old")
    predictor = make_predictor(error=AssertionError("must skip"))
    np.testing.assert_equal(
        run_tile(source, tmp_path / "out.tif", predictor)[0], "skipped"
    )
    np.testing.assert_equal(predictor.calls, [])
    np.testing.assert_equal(list(tmp_path.glob("*.tif")), [existing])
    np.testing.assert_equal(existing.read_bytes(), b"old")


@pytest.mark.parametrize("overwrite", [False, True])
def test_empty_tile_has_no_outputs(
    source: Path, tmp_path: Path, overwrite: bool
) -> None:
    """空图不发布产品, 有覆盖权限时移除旧产品."""
    output = tmp_path / "out.tif"
    if overwrite:
        (tmp_path / "out_class.tif").write_bytes(b"old class")
        (tmp_path / "out_prob.tif").write_bytes(b"old prob")
    with rasterio.open(source, "r+") as dataset:
        dataset.write(np.full((3, 5), 11, dtype=np.int8), 65)
    predictor = make_predictor(
        error=AssertionError("empty tile must not predict")
    )
    np.testing.assert_equal(
        run_tile(source, output, predictor, overwrite),
        ("skipped", "no valid target pixels"),
    )
    np.testing.assert_equal(predictor.calls, [])
    np.testing.assert_equal(list(tmp_path.glob("*.tif")), [])


def test_source_errors_return_failed(source: Path, tmp_path: Path) -> None:
    """读取错误返回失败并清理临时文件."""
    output = tmp_path / "out.tif"
    old_class, old_prob = tmp_path / "out_class.tif", tmp_path / "out_prob.tif"
    old_class.write_bytes(b"old class")
    old_prob.write_bytes(b"old prob")
    status, reason = run_tile(tmp_path / "missing.tif", output, overwrite=True)
    np.testing.assert_equal(status, "failed")
    if not reason:
        pytest.fail(f"Expected a failure reason, got {reason!r}")
    with rasterio.open(source, "r+") as dataset:
        dataset.descriptions = ("wrong", *feature_names()[1:], "LULC")
    np.testing.assert_equal(
        run_tile(source, output, overwrite=True)[0], "failed"
    )
    np.testing.assert_equal(
        (old_class.read_bytes(), old_prob.read_bytes()),
        (b"old class", b"old prob"),
    )
    np.testing.assert_equal(list(tmp_path.glob("*.tmp.tif")), [])


@pytest.mark.parametrize("product", ["class", "prob"])
def test_write_error_preserves_old_output(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, product: str
) -> None:
    """任一输出打开失败后保留原文件对并关闭已打开的句柄."""
    output = tmp_path / "out.tif"
    old_class, old_prob = tmp_path / "out_class.tif", tmp_path / "out_prob.tif"
    old_class.write_bytes(b"old class")
    old_prob.write_bytes(b"old prob")
    failure = rasterio.errors.RasterioIOError("cannot write")
    opened_class = Mock(spec=["close", "name"])
    class_temp = tmp_path / "out_class.tmp.tif"
    prob_temp = tmp_path / "out_prob.tmp.tif"
    opened_class.name = str(class_temp)
    if product == "prob":
        class_temp.touch()
    with rasterio.open(source) as original:
        effects = (
            [original, failure]
            if product == "class"
            else [original, opened_class, failure]
        )
        opener = Mock(side_effect=effects)
        monkeypatch.setattr(rasterio, "open", opener)
        monkeypatch.setattr(writer, "configure_output", Mock())
        status, reason = run_tile(source, output, overwrite=True)
        np.testing.assert_equal(original.closed, True)
    expected = [(source,), (class_temp, "w")]
    if product == "prob":
        expected.append((prob_temp, "w"))
        opened_class.close.assert_called_once_with()
    np.testing.assert_equal(
        [entry.args for entry in opener.call_args_list],
        expected,
    )
    np.testing.assert_equal(status, "failed")
    if not reason:
        pytest.fail(f"Expected a failure reason, got {reason!r}")
    np.testing.assert_equal(
        (old_class.read_bytes(), old_prob.read_bytes()),
        (b"old class", b"old prob"),
    )
    np.testing.assert_equal(list(tmp_path.glob("*.tmp.tif")), [])


@pytest.mark.parametrize("failure_stage", ["write", "close"])
@pytest.mark.parametrize("product", ["class", "prob"])
def test_writer_failure_after_creation_cleans_temp(
    source: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
    product: str,
) -> None:
    """任一产品创建后的写出或关闭错误清理临时文件."""
    output = tmp_path / "out.tif"
    old_class, old_prob = tmp_path / "out_class.tif", tmp_path / "out_prob.tif"
    old_class.write_bytes(b"old class")
    old_prob.write_bytes(b"old prob")
    configure = writer.configure_output
    opened: list[DatasetWriterBase] = []

    def configure_with_failure(
        dataset: DatasetWriterBase,
        class_codes: dict,
        dataset_tags: dict,
        relative_source: str,
    ) -> None:
        configure(dataset, class_codes, dataset_tags, relative_source)
        opened.append(dataset)
        if not Path(dataset.name).name.endswith(f"_{product}.tmp.tif"):
            return
        if failure_stage == "write":
            dataset.write = Mock(
                side_effect=rasterio.errors.RasterioIOError("write failed")
            )
        else:
            close = dataset.close

            def fail_close() -> None:
                close()
                message = "close failed"
                raise OSError(message)

            dataset.close = fail_close

    monkeypatch.setattr(writer, "configure_output", configure_with_failure)
    status, reason = run_tile(source, output, overwrite=True)
    np.testing.assert_equal(
        (status, reason), ("failed", f"{failure_stage} failed")
    )
    np.testing.assert_equal(
        (old_class.read_bytes(), old_prob.read_bytes()),
        (b"old class", b"old prob"),
    )
    np.testing.assert_equal(len(opened), 2)
    np.testing.assert_equal(
        [dataset.closed for dataset in opened], [True, True]
    )
    np.testing.assert_equal(list(tmp_path.glob("*.tmp.tif")), [])


def _check_log_text(text: str, fragment: str, present: bool) -> None:
    """验证指定日志片段的出现状态并保留失败时的完整文本."""
    np.testing.assert_equal(
        fragment in text, present, err_msg=f"{fragment!r} in {text!r}"
    )


@pytest.mark.parametrize("failure", [False, True])
def test_diagnostic_stage_cancels_without_false_success(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    diagnostics: Callable[[dict], None],
    failure: bool,
) -> None:
    """成功和失败均取消本层计时器且只记录实际状态."""
    diagnostics({"traceback_delay_seconds": 120})
    arm = Mock()
    cancel = Mock()
    monkeypatch.setattr(faulthandler, "dump_traceback_later", arm)
    monkeypatch.setattr(faulthandler, "cancel_dump_traceback_later", cancel)
    caplog.set_level(logging.INFO, logger="predictor")
    primary = OSError("model read failed")

    def run_stage() -> None:
        """检查业务进入阶段时已写入开始日志."""
        with shared.diagnostic_stage("predict_proba"):
            _check_log_text(caplog.text, "Stage begin: predict_proba", True)
            if failure:
                raise primary

    if failure:
        with pytest.raises(OSError, match="model read failed") as caught:
            run_stage()
        if caught.value is not primary:
            pytest.fail(
                f"Expected {primary!r} by identity, got {caught.value!r}"
            )
    else:
        run_stage()
    arm.assert_called_once()
    np.testing.assert_equal(arm.call_args.args, (120,))
    if arm.call_args.kwargs["exit"] is not False:
        pytest.fail(
            f"Expected exit=False, got {arm.call_args.kwargs['exit']!r}"
        )
    cancel.assert_called_once_with()
    np.testing.assert_equal(
        "Stage end: predict_proba" in caplog.text, not failure
    )
    np.testing.assert_equal(
        "Stage failed: predict_proba" in caplog.text, failure
    )


def test_traceback_disabled_and_nested_stage_preserves_outer_timer(
    monkeypatch: pytest.MonkeyPatch, diagnostics: Callable[[dict], None]
) -> None:
    """只有启用的外层阶段持有计时器."""
    diagnostics({"traceback_delay_seconds": 120})
    arm, cancel = Mock(), Mock()
    monkeypatch.setattr(faulthandler, "dump_traceback_later", arm)
    monkeypatch.setattr(faulthandler, "cancel_dump_traceback_later", cancel)
    with shared.diagnostic_stage("load"):
        with shared.diagnostic_stage("nested"):
            pass
        cancel.assert_not_called()
    arm.assert_called_once()
    cancel.assert_called_once()
    diagnostics({"traceback_delay_seconds": 0})
    with shared.diagnostic_stage("load"):
        pass
    arm.assert_called_once()
    cancel.assert_called_once()


@pytest.mark.parametrize("fault", ["arm", "cancel", "logging"])
def test_diagnostics_failure_preserves_model_error(
    monkeypatch: pytest.MonkeyPatch,
    diagnostics: Callable[[dict], None],
    fault: str,
) -> None:
    """诊断操作失败时仍抛出模型的原异常对象."""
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
        pytest.raises(ValueError, match="model contract failed") as caught,
        shared.diagnostic_stage("predict_proba"),
    ):
        raise primary
    if caught.value is not primary:
        pytest.fail(f"Expected {primary!r} by identity, got {caught.value!r}")


def _check_shared_log_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
    log_path: Path,
    library: logging.Logger,
    foreign: logging.Handler,
    foreign_close: Mock,
) -> None:
    """核对重配后的 handler 身份与关闭事件顺序."""
    shared_log = logging.getLogger("predictor")
    library.setLevel(logging.ERROR)
    shared.configure_logging(
        log_path,
        log_level=logging.INFO,
        cuda_synchronize=False,
        traceback_delay_seconds=0,
    )
    first_handlers = list(shared_log.handlers)
    shared.configure_logging(
        log_path,
        log_level=logging.INFO,
        cuda_synchronize=False,
        traceback_delay_seconds=120,
    )
    for handler in first_handlers:
        if handler in library.handlers:
            pytest.fail(f"Unexpected {handler!r} in {library.handlers!r}")
    if foreign not in library.handlers:
        pytest.fail(f"Missing {foreign!r} in {library.handlers!r}")
    owned_files = [
        handler
        for handler in shared_log.handlers
        if isinstance(handler, logging.FileHandler)
    ]
    np.testing.assert_equal(len(owned_files), 1)
    file_handler = owned_files[0]
    np.testing.assert_equal(file_handler.level, logging.NOTSET)
    np.testing.assert_equal(library.handlers.count(file_handler), 1)
    logging.getLogger("autogluon.tabular").debug("load details appear once")
    events: list[str] = []
    close = file_handler.close

    def close_file() -> None:
        """在真正关闭前观察文件 handler 已经移出库日志器."""
        if file_handler in library.handlers:
            message = f"File handler still attached: {library.handlers!r}"
            raise AssertionError(message)
        events.append("close")
        close()

    monkeypatch.setattr(file_handler, "close", close_file)
    monkeypatch.setattr(faulthandler, "dump_traceback_later", Mock())
    with shared.diagnostic_stage("load"):
        monkeypatch.setattr(
            faulthandler,
            "cancel_dump_traceback_later",
            Mock(side_effect=lambda: events.append("cancel")),
        )
        shared.close_logging()
        np.testing.assert_equal(events, ["cancel", "close"])
        shared.close_logging()
        np.testing.assert_equal(events, ["cancel", "close"])
        np.testing.assert_equal(library.level, logging.ERROR)
        if foreign not in library.handlers:
            pytest.fail(f"Missing {foreign!r} in {library.handlers!r}")
        foreign_close.assert_not_called()
        content = log_path.read_text(encoding="utf-8")
        np.testing.assert_equal(content.count("load details appear once"), 1)
        _check_log_text(content, f"pid={os.getpid()}", True)
        np.testing.assert_equal(shared_log.handlers, [])


def test_logging_shares_file_without_duplicates_and_restores_library_level(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """重配共享文件一次并在关闭时恢复库日志级别."""
    library = logging.getLogger("autogluon")
    previous_level = library.level
    foreign = logging.NullHandler()
    foreign_close = Mock()
    monkeypatch.setattr(foreign, "close", foreign_close)
    library.addHandler(foreign)
    try:
        _check_shared_log_lifecycle(
            monkeypatch,
            tmp_path / "diagnostics.log",
            library,
            foreign,
            foreign_close,
        )
    finally:
        try:
            shared.close_logging()
        finally:
            library.removeHandler(foreign)
            library.setLevel(previous_level)
            logging.getLogger("predictor").propagate = True


@pytest.mark.parametrize("initialized", [False, True])
def test_cuda_memory_uses_initialized_guard(
    monkeypatch: pytest.MonkeyPatch, initialized: bool
) -> None:
    """显存诊断仅在上下文已初始化时查询 CUDA."""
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
    for method in methods.values():
        np.testing.assert_equal(method.call_count, int(initialized))


def test_cuda_memory_failure_is_best_effort(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """显存统计失败仅产生诊断日志."""
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "memory_allocated",
        Mock(side_effect=RuntimeError("stats failed")),
    )
    processor.log_cuda_memory("after_load", False)
    _check_log_text(
        caplog.text, "CUDA memory diagnostics failed: after_load", True
    )


@pytest.mark.parametrize(
    ("enabled", "initialized", "failure"),
    [
        (False, True, False),
        (True, False, False),
        (True, True, False),
        (True, True, True),
    ],
)
def test_optional_sync_is_confined_to_predict_and_skips_after_failed_call(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    diagnostics: Callable[[dict], None],
    enabled: bool,
    *,
    initialized: bool,
    failure: bool,
) -> None:
    """仅预测阶段执行可选同步且预测失败后跳过结束同步."""
    diagnostics({"cuda_synchronize": enabled, "traceback_delay_seconds": 0})
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: initialized)
    sync = Mock()
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    caplog.set_level(logging.INFO, logger="predictor")
    with shared.diagnostic_stage("load"):
        pass
    sync.assert_not_called()
    primary = OSError("prediction failed")

    def run_prediction() -> None:
        """检查预测开始时同步状态并按场景触发故障."""
        with shared.diagnostic_stage("predict_proba"):
            if enabled and initialized:
                sync.assert_called_once()
                _check_log_text(
                    caplog.text, "CUDA sync end: before predict_proba", True
                )
            if failure:
                raise primary

    if failure:
        with pytest.raises(OSError, match="prediction failed") as caught:
            run_prediction()
        if caught.value is not primary:
            pytest.fail(
                f"Expected {primary!r} by identity, got {caught.value!r}"
            )
    else:
        run_prediction()
    expected_count = (1 if failure else 2) if enabled and initialized else 0
    np.testing.assert_equal(sync.call_count, expected_count)
    np.testing.assert_equal(
        "CUDA sync begin: after predict_proba" in caplog.text,
        enabled and initialized and (not failure),
    )


@pytest.mark.parametrize("phase", ["before", "after"])
def test_cuda_sync_failure_is_fatal_and_never_reports_success(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    diagnostics: Callable[[dict], None],
    phase: str,
) -> None:
    """进入或退出同步抛错时保留原错误且不记录阶段成功."""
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
        pytest.raises(RuntimeError, match="asynchronous CUDA error") as caught,
        shared.diagnostic_stage("predict_proba"),
    ):
        predict()
    if caught.value is not primary:
        pytest.fail(f"Expected {primary!r} by identity, got {caught.value!r}")
    np.testing.assert_equal(predict.call_count, int(phase == "after"))
    _check_log_text(
        caplog.text, f"CUDA sync begin: {phase} predict_proba", True
    )
    _check_log_text(
        caplog.text, f"CUDA sync end: {phase} predict_proba", False
    )
    _check_log_text(caplog.text, "Stage failed: predict_proba", True)
    _check_log_text(caplog.text, "Stage end: predict_proba", False)


@pytest.mark.parametrize("invalid", ["none", "features", "problem", "labels"])
def test_load_model_uses_native_contract_and_class_label_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, invalid: str
) -> None:
    """原生模型必须有正确任务类型和特征并保留其唯一标签顺序."""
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
        if loaded is not model:
            pytest.fail(f"Expected {model!r} by identity, got {loaded!r}")
        np.testing.assert_equal(codes, CODES)
        np.testing.assert_equal(list(codes), LABELS)
    else:
        messages = {
            "features": "特征须为 A00-A63",
            "problem": "模型必须为 multiclass",
            "labels": "类别标签必须唯一",
        }
        with pytest.raises(ValueError, match=messages[invalid]):
            processor.load_model(tmp_path, source_contract())
    load.assert_called_once()


@pytest.mark.parametrize("background", [False, True])
def test_load_model_respects_uint8_capacity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, background: bool
) -> None:
    """真实加载入口应在写出前拒绝占用 NoData 码的类别."""
    labels = [f"c{i}" for i in range(254)]
    if background:
        labels.insert(1, "background")
    model = make_predictor(labels)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "fake GPU")
    monkeypatch.setattr(TabularPredictor, "load", Mock(return_value=model))
    _, codes = processor.load_model(tmp_path, source_contract())
    np.testing.assert_equal(list(codes), labels)
    np.testing.assert_equal(codes["c253"], 254)
    if background:
        np.testing.assert_equal(codes["background"], 0)
    model.class_labels.append("overflow")
    with pytest.raises(ValueError, match="254"):
        processor.load_model(tmp_path, source_contract())


def _run_logged_load(
    monkeypatch: pytest.MonkeyPatch, source: Path, failure: bool
) -> dict:
    """经启动入口调用一次模型加载并观察它的原始结果或异常."""
    path = Path("fixture/model")
    contract = source_contract()
    inputs = {
        "tiles": [source],
        "supported_years": [2024],
        "source_contract": contract,
    }
    monkeypatch.setattr(reader, "prepare_inputs", Mock(return_value=inputs))
    monkeypatch.setattr(pipeline, "configure_logging", Mock())
    primary = OSError("model load failed")
    model = make_predictor()
    load = Mock(
        return_value=(model, CODES), side_effect=primary if failure else None
    )
    monkeypatch.setattr(processor, "load_model", load)
    config = pipeline.default_config() | {
        "MODEL_PATH": path,
        "INPUT_ROOT": source.parents[2],
    }
    if failure:
        with pytest.raises(OSError, match="model load failed") as caught:
            pipeline.validate_startup(config)
        if caught.value is not primary:
            pytest.fail(f"Expected {primary!r}, got {caught.value!r}")
    else:
        _, _, loaded, codes = pipeline.validate_startup(config)
        if loaded is not model:
            pytest.fail(f"Expected {model!r}, got {loaded!r}")
        np.testing.assert_equal(codes, CODES)
    load.assert_called_once_with(path, contract)
    return {"model_path": path}


def _run_logged_output_close(
    monkeypatch: pytest.MonkeyPatch, source: Path, output: Path, scenario: str
) -> dict:
    """从真实输入运行单瓦片并记录关闭的输出句柄何时读取名称."""
    dataset = Mock(spec=["close", "write"])
    path = "out_prob.tmp.tif"
    missing = scenario == "missing_name"
    name = PropertyMock(
        return_value=path,
        side_effect=AttributeError("name") if missing else None,
    )
    monkeypatch.setattr(type(dataset), "name", name, raising=False)
    seen_name_counts: list[int] = []
    primary = OSError("output close failed")

    def close() -> None:
        """在关闭时观察名称读取次数并只在首次关闭制造指定故障."""
        seen_name_counts.append(name.call_count)
        if scenario == "failed" and len(seen_name_counts) == 1:
            raise primary

    dataset.close.side_effect = close
    class_temp = output.with_name(f"{output.stem}_class.tmp.tif")
    prob_temp = output.with_name(f"{output.stem}_prob.tmp.tif")
    class_temp.touch()
    prob_temp.touch()
    class_dataset = Mock(spec=["name", "close", "write"])
    class_dataset.name = "out_class.tmp.tif"
    monkeypatch.setattr(writer, "configure_output", Mock())
    with rasterio.open(source) as src:
        monkeypatch.setattr(
            rasterio, "open", Mock(side_effect=[src, class_dataset, dataset])
        )
        result = run_tile(source, output)
    expected = (
        ("failed", str(primary)) if scenario == "failed" else ("written", None)
    )
    np.testing.assert_equal(result, expected)
    expected_reads = list(range(1, dataset.close.call_count + 1))
    np.testing.assert_equal(seen_name_counts, expected_reads)
    if not expected_reads:
        pytest.fail("Expected an output handle close")
    np.testing.assert_equal(name.call_count, len(expected_reads))
    class_dataset.close.assert_called_once_with()
    return {"resource": "output", "path": "output" if missing else path}


@pytest.mark.parametrize(
    ("stage", "scenario"),
    [
        ("load", "end"),
        ("load", "failed"),
        ("close", "end"),
        ("close", "failed"),
        ("close", "missing_name"),
    ],
)
def test_named_stage_fields_stay_on_the_status_line(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    source: Path,
    tmp_path: Path,
    stage: str,
    scenario: str,
) -> None:
    """每条开始及结束或失败消息同行保留实际路径和有序字段."""
    caplog.set_level(logging.INFO, logger="predictor")
    monkeypatch.setattr(logging.getLogger("predictor"), "propagate", True)
    monkeypatch.setattr(time, "perf_counter", lambda: 10.0)
    failed = scenario == "failed"
    fields = (
        _run_logged_load(monkeypatch, source, failed)
        if stage == "load"
        else _run_logged_output_close(
            monkeypatch, source, tmp_path / "out.tif", scenario
        )
    )
    observed = []
    for record in caplog.records:
        message = record.getMessage()
        if not re.match(
            rf"Stage (?:begin|end|failed): {stage}(?: |$)", message
        ):
            continue
        if (
            "'resource': 'source'" in message
            or "'resource': 'cleanup'" in message
            or "'path': 'out_class.tmp.tif'" in message
        ):
            continue
        observed.append((record.name, record.levelno, message))
    status = "failed" if failed else "end"
    np.testing.assert_equal(
        observed,
        [
            ("predictor", logging.INFO, f"Stage begin: {stage} {fields}"),
            (
                "predictor",
                logging.INFO,
                f"Stage {status}: {stage} elapsed=0.000000s {fields}",
            ),
        ],
    )


def test_diagnostics_failure_allows_success(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """开始日志抛错时跳过计时器并完整返回唯一一次业务结果."""
    shared.configure_logging(
        tmp_path / "diagnostics.log",
        log_level=logging.INFO,
        cuda_synchronize=False,
        traceback_delay_seconds=120,
    )
    begin_failure = OSError("could not log stage begin")
    info = Mock(side_effect=[begin_failure, None])
    monkeypatch.setattr(logging.getLogger("predictor"), "info", info)
    arm = Mock()
    monkeypatch.setattr(faulthandler, "dump_traceback_later", arm)
    expected = object()
    work = Mock(return_value=expected)
    with shared.diagnostic_stage("read"):
        result = work()
    if result is not expected:
        pytest.fail(f"Expected {expected!r}, got {result!r}")
    work.assert_called_once_with()
    arm.assert_not_called()
    np.testing.assert_equal(info.call_count, 2)


@pytest.mark.parametrize(
    ("copy_error", "cleanup_error", "use_cleanup"),
    [
        (
            OSError("copy failed"),
            RuntimeError("CUDA error: illegal memory access"),
            True,
        ),
        (OSError("copy failed"), SystemExit(7), True),
        (
            RuntimeError("CUDA error: illegal memory access"),
            SystemExit(9),
            False,
        ),
        (
            SystemExit(7),
            RuntimeError("CUDA error: illegal memory access"),
            False,
        ),
        (SystemExit(7), SystemExit(9), False),
        (OSError("copy failed"), OSError("stream cleanup failed"), False),
    ],
)
def test_worker_error_and_resource_cleanup_for_pinned_copy(
    monkeypatch: pytest.MonkeyPatch,
    copy_error: BaseException,
    cleanup_error: BaseException,
    use_cleanup: bool,
) -> None:
    """检查 pinned 拷贝与流清理同时失败时的异常身份和前因."""
    context = make_context(raw_gpu=True)
    state = processor.prepare_runtime(
        source_contract(), {"device": "cpu", "pinned": False}
    )
    stream = Mock()
    stream.synchronize.side_effect = cleanup_error
    state.update(
        pinned=True,
        feature_stream=stream,
        feature_host=torch.empty((context["batch_size"], len(NAMES))),
    )
    context["gpu_state"] = state
    monkeypatch.setattr(
        torch.Tensor, "is_cuda", PropertyMock(return_value=True)
    )
    monkeypatch.setattr(
        torch.cuda, "current_stream", Mock(return_value=stream)
    )
    monkeypatch.setattr(torch.cuda, "Event", Mock())
    enter_stream = Mock(side_effect=copy_error)
    monkeypatch.setattr(torch.cuda, "stream", enter_stream)
    expected = cleanup_error if use_cleanup else copy_error
    with pytest.raises(type(expected)) as caught:
        processor.run_window(make_window(), context)
    if caught.value is not expected:
        pytest.fail(f"Expected {expected!r}, got {caught.value!r}")
    prior = caught.value.__cause__ or caught.value.__context__
    if use_cleanup and prior is not copy_error:
        pytest.fail(f"Expected {copy_error!r} in the chain, found {prior!r}")
    enter_stream.assert_called_once_with(stream)
    stream.synchronize.assert_called_once_with()
    context["predictor"].predict_proba.assert_not_called()
