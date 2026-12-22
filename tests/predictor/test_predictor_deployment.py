"""仅在显式环境配置下执行真实部署的三图预检和完整推理."""

from hashlib import sha256
import json
import os
from pathlib import Path
import time
from typing import NoReturn

import numpy as np
from numpy.typing import NDArray
import pytest
import rasterio
from rasterio.windows import Window

from predictor import predict as pipeline
from predictor import processor
from predictor import reader
from predictor import writer

MANIFEST = os.getenv("PREDICTOR_DEPLOYMENT_MANIFEST", "")
MODEL = os.getenv("PREDICTOR_DEPLOYMENT_MODEL", "")
OUTPUT = os.getenv("PREDICTOR_DEPLOYMENT_OUTPUT", "")
PHASE = os.getenv("PREDICTOR_DEPLOYMENT_PHASE", "preflight")


def deployment_config() -> tuple[dict, dict]:
    """按清单链接输入瓦片并配置本阶段的输出目录."""
    manifest = json.loads(Path(MANIFEST).read_text(encoding="utf-8-sig"))
    root = Path(OUTPUT)
    inputs = root / "inputs"
    for item in manifest["selected"]:
        destination = inputs / item["relative_path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            destination.symlink_to(item["path"])
    config = pipeline.default_config()
    config.update(
        MODEL_PATH=Path(MODEL),
        INPUT_ROOT=inputs,
        OUTPUT_ROOT=root / PHASE,
        TASK_ID="three-tiles",
        UTM_ZONES=[manifest["selected_utm"]],
    )
    config["READ_WINDOW_SIZE"] = int(
        os.getenv("PREDICTOR_DEPLOYMENT_WINDOW", "1024")
    )
    config["PREDICTION_BATCH_SIZE"] = int(
        os.getenv("PREDICTOR_DEPLOYMENT_BATCH", "262144")
    )
    return manifest, config


def compare_outputs(left_root: Path, right_root: Path) -> list[str]:
    """逐窗口对比两次推理输出的空间信息、波段和像素."""
    files = sorted(left_root.rglob("*.tif"))
    np.testing.assert_equal(len(files), 3)
    result = []
    for path in files:
        other = next(right_root.rglob(path.name))
        with rasterio.open(path) as left, rasterio.open(other) as right:
            np.testing.assert_equal((left.count, right.count), (6, 6))
            np.testing.assert_equal(left.descriptions, right.descriptions)
            np.testing.assert_equal(left.crs, right.crs)
            np.testing.assert_equal(left.transform, right.transform)
            for _index, window in left.block_windows(1):
                np.testing.assert_array_equal(
                    left.read(window=window), right.read(window=window)
                )
        result.append(path.name)
    return result


def preflight_context(config: dict) -> dict:
    """加载部署模型并准备 GPU 预检上下文."""
    inputs = reader.prepare_inputs(
        config["MODEL_PATH"],
        config["INPUT_ROOT"],
        config["UTM_ZONES"],
        config["MODEL_GROUP"],
    )
    predictor, codes = processor.load_model(
        config["MODEL_PATH"], inputs["source_contract"]
    )
    tags = writer.build_dataset_tags(
        codes, config["MODEL_PATH"], config["MODEL_GROUP"]
    )
    prepared = processor.prepare_prediction(
        predictor,
        config,
        tags,
        codes,
        source_contract=inputs["source_contract"],
    )
    return {
        **prepared,
        "predictor": predictor,
        "class_codes": codes,
        "source_contract": inputs["source_contract"],
        "encoding_contract": {
            "dtype": "int16",
            "nodata": -32768,
            "scale": 10000,
        },
        "target_lulc": inputs["target_lulc"],
        "batch_size": config["PREDICTION_BATCH_SIZE"],
        "base_seed": config["BASE_SEED"],
        "seed_protocol": "sha256-v1",
        "gpu_state": processor.prepare_runtime(
            inputs["source_contract"], {"device": "cuda:0", "pinned": True}
        ),
        "options": {"raw_gpu": True, "post_gpu": True, "pinned": True},
    }


def valid_source_window(
    path: str, size: int
) -> tuple[Window, NDArray[np.int8]]:
    """选择第一个含有效目标像素的窗口."""
    with rasterio.open(path) as source:
        for window in reader.read_windows(source.width, source.height, size):
            values = source.read(window=window)
            target = (values[-1] == 2) & (values[:64] != -128).all(axis=0)
            if np.any(target & np.any(values[:64] != 0, axis=0)):
                return window, values
    message = f"no valid target pixels in {path}"
    raise AssertionError(message)


def compare_preflight(
    values: NDArray[np.int8], call: dict, config: dict
) -> dict:
    """核对重复执行、不同设备、重新加载及中断恢复的编码结果."""
    first = processor.run_window(values, call)
    np.testing.assert_equal(first["valid_pixels"] > 0, True)
    second = processor.run_window(values, call)
    np.testing.assert_array_equal(first["encoded"], second["encoded"])
    cpu = dict(call, options={**call["options"], "post_gpu": False})
    np.testing.assert_array_equal(
        first["encoded"], processor.run_window(values, cpu)["encoded"]
    )
    cold = {
        **preflight_context(config),
        **{
            key: call[key]
            for key in ("source_relative", "window_index", "window_geometry")
        },
    }
    np.testing.assert_array_equal(
        first["encoded"], processor.run_window(values, cold)["encoded"]
    )
    native = call["predict_proba_fn"]

    def failed(data: object, *, as_multiclass: bool) -> NoReturn:
        native(data, as_multiclass=as_multiclass)
        message = "injected native interruption"
        raise RuntimeError(message)

    call["predict_proba_fn"] = failed
    with pytest.raises(RuntimeError, match="injected native interruption"):
        processor.run_window(values, call)
    call["predict_proba_fn"] = native
    np.testing.assert_array_equal(
        first["encoded"], processor.run_window(values, call)["encoded"]
    )
    return first


def preflight(config: dict, manifest: dict) -> dict:
    """为每幅选中影像记录一个有效窗口的预检结果."""
    context = preflight_context(config)
    result = []
    size = int(os.getenv("PREDICTOR_PREFLIGHT_WINDOW", "128"))
    for item in manifest["selected"]:
        window, values = valid_source_window(item["path"], size)
        call = dict(
            context,
            source_relative=item["relative_path"],
            window_index=1,
            window_geometry=tuple(window.flatten()),
        )
        first = compare_preflight(values, call, config)
        result.append(
            {
                "source": item["relative_path"],
                "window": list(window.flatten()),
                "valid_pixels": first["valid_pixels"],
                "encoded_sha256": sha256(
                    first["encoded"].tobytes(order="C")
                ).hexdigest(),
                "encoded_shape": list(first["encoded"].shape),
                "encoded_dtype": str(first["encoded"].dtype),
                "configured_batch_size": config["PREDICTION_BATCH_SIZE"],
                "same_model_repeat_equal": True,
                "cpu_gpu_encoding_equal": True,
                "fresh_model_equal": True,
                "native_interruption_recovery_equal": True,
            }
        )
    return {
        "scope": "selected-three-valid-source-windows-only",
        "actual_window_size": size,
        "configured_batch_size": config["PREDICTION_BATCH_SIZE"],
        "results": result,
    }


def run_phase(config: dict, manifest: dict) -> dict:
    """运行指定阶段并核对重复推理或断点恢复的结果."""
    if PHASE == "preflight":
        return preflight(config, manifest)
    if PHASE == "resume":
        config["OUTPUT_ROOT"] = Path(OUTPUT) / "baseline"
    report = pipeline.run(config)
    if PHASE == "repeat":
        report["compared_files"] = compare_outputs(
            Path(OUTPUT) / "baseline", Path(OUTPUT) / "repeat"
        )
    if PHASE == "resume":
        resumed = sum(year["counts"]["resumed"] for year in report["years"])
        np.testing.assert_equal(resumed, 3)
    return report


@pytest.mark.skipif(
    not (MANIFEST and MODEL and OUTPUT),
    reason="real deployment requires explicit environment",
)
def test_real_deployment_phase() -> None:
    """记录指定部署阶段的结果和起止时间."""
    started = time.time()
    manifest, config = deployment_config()
    report = run_phase(config, manifest)
    report.update(phase=PHASE, started_unix=started, finished_unix=time.time())
    destination = Path(OUTPUT) / f"{PHASE}-report.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
