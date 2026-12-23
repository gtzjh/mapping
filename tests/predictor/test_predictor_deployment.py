"""仅在显式配置下执行真实部署预检和 MX 四图七组验收."""

from hashlib import sha256
from importlib import import_module
from itertools import combinations
import json
import os
from pathlib import Path
import re
from shutil import which
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
from threading import Event
from threading import Thread
import time
from typing import NoReturn

import numpy as np
from numpy.typing import NDArray
import pytest
import rasterio
from rasterio.windows import Window

# pylint: disable-next=unused-import
from test_predictor_core import fixture_source  # ruff: ignore[unused-import]
from test_predictor_core import run_tile

from predictor import outputs
from predictor import predict as pipeline
from predictor import processor
from predictor import reader
from predictor import writer

MANIFEST = os.getenv("PREDICTOR_DEPLOYMENT_MANIFEST", "")
MODEL = os.getenv("PREDICTOR_DEPLOYMENT_MODEL", "")
OUTPUT = os.getenv("PREDICTOR_DEPLOYMENT_OUTPUT", "")
PHASE = os.getenv("PREDICTOR_DEPLOYMENT_PHASE", "preflight")
MATRIX_DIR = os.getenv("PREDICTOR_MX_MATRIX_DIR", "")
MX_MODEL = Path(
    "sync/predictors/20261212_075257_623057/deploy/student_nn_torch"
)
MX_INPUT_ROOT = Path("LargeImages/masked")
MX_LABELS = ["Alnus", "Betula", "Fagus", "Populus", "background"]
MX_CODES = dict(zip(MX_LABELS, (1, 2, 3, 4, 0), strict=True))
MX_DEVICE_COUNT = 8
SAMPLE_INTERVAL_SECONDS = 2.0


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


def _product_inventory(root: Path) -> set[Path]:
    files = {path.relative_to(root) for path in root.rglob("*.tif")}
    classes = {
        path.with_name(f"{path.stem[:-6]}.tif")
        for path in files
        if path.stem.endswith("_class")
    }
    probabilities = {
        path.with_name(f"{path.stem[:-5]}.tif")
        for path in files
        if path.stem.endswith("_prob")
    }
    np.testing.assert_equal(classes, probabilities, err_msg=str(root))
    np.testing.assert_equal(len(files), 2 * len(classes), err_msg=str(root))
    return files


def _compare_metadata(
    left: rasterio.io.DatasetReader, right: rasterio.io.DatasetReader
) -> None:
    for key in (
        "count",
        "shape",
        "dtypes",
        "nodata",
        "descriptions",
        "scales",
        "offsets",
        "crs",
        "transform",
        "block_shapes",
        "compression",
    ):
        np.testing.assert_equal(getattr(left, key), getattr(right, key))
    for band in range(left.count + 1):
        np.testing.assert_equal(left.tags(band), right.tags(band))


def compare_outputs(left_root: Path, right_root: Path) -> list[str]:
    """逐窗口对比两次推理的完整产品对、元数据和原始像元."""
    files = _product_inventory(left_root)
    np.testing.assert_equal(files, _product_inventory(right_root))
    for path in sorted(files):
        with (
            rasterio.open(left_root / path) as left,
            rasterio.open(right_root / path) as right,
        ):
            _compare_metadata(left, right)
            for _index, window in left.block_windows(1):
                np.testing.assert_array_equal(
                    left.read(window=window), right.read(window=window)
                )
                np.testing.assert_array_equal(
                    left.read_masks(window=window),
                    right.read_masks(window=window),
                )
    return [path.as_posix() for path in sorted(files)]


def matrix_cases() -> list[tuple[int, int, int]]:
    """返回设备数、每卡进程数及四幅图对应的预期进程数."""
    return [
        (1, 1, 1),
        (1, 2, 2),
        (1, 4, 4),
        (2, 1, 2),
        (2, 2, 4),
        (4, 1, 4),
        (-1, 1, 4),
    ]


def test_matrix_contract() -> None:
    """固定矩阵执行顺序及四幅瓦片对应的进程数量."""
    np.testing.assert_equal(
        matrix_cases(),
        [
            (1, 1, 1),
            (1, 2, 2),
            (1, 4, 4),
            (2, 1, 2),
            (2, 2, 4),
            (4, 1, 4),
            (-1, 1, 4),
        ],
    )


@pytest.mark.parametrize("damage", ["missing", "both_missing", "pixel", "utm"])
def test_matrix_rejects_incomplete_or_changed_pair(
    source: Path, tmp_path: Path, damage: str
) -> None:
    """拒绝缺半对, 像元差异以及同名影像的相对路径差异."""
    left, right = tmp_path / "left", tmp_path / "right"
    relative = Path("2024/29N/tile.tif")
    for root in (left, right):
        np.testing.assert_equal(
            run_tile(source, root / relative)[0], "written"
        )
    np.testing.assert_equal(len(compare_outputs(left, right)), 2)
    left_prob, right_prob = (
        outputs.paths(root / relative)[1] for root in (left, right)
    )
    if damage in {"missing", "both_missing"}:
        right_prob.unlink()
        if damage == "both_missing":
            left_prob.unlink()
    elif damage == "pixel":
        with rasterio.open(right_prob, "r+") as product:
            values = product.read(1)
            values[0, 0] += 1
            product.write(values, 1)
    else:
        new_utm = right / "2024/30N"
        new_utm.mkdir()
        for path in outputs.paths(right / relative):
            path.rename(new_utm / path.name)
    with pytest.raises(AssertionError):
        compare_outputs(left, right)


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
        "encoding_contract": outputs.encoding_contract(),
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


def _matrix_sources() -> list[Path]:
    """固定此前预检的四幅 2024/30N 影像并检查当年输入未变化."""
    prefix = "xchz5sv1i1og5miw0"
    offsets = ("0000000000", "0000008192")
    expected = sorted(
        Path(f"2024/30N/{prefix}-{row}-{col}.tif")
        for row in offsets
        for col in offsets
    )
    actual = sorted(
        path.relative_to(MX_INPUT_ROOT)
        for path in (MX_INPUT_ROOT / "2024").rglob("*.tif")
        if path.is_file() and not path.name.endswith(".tmp.tif")
    )
    np.testing.assert_equal(actual, expected)
    return expected


def _runtime_devices() -> list[str]:
    """在短命进程中独立读取真实可见设备 UUID."""
    script = (
        "import json, torch\n"
        "print(json.dumps([str(torch.cuda.get_device_properties(i).uuid) "
        "for i in range(torch.cuda.device_count())]))"
    )
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    uuids = json.loads(result.stdout)
    np.testing.assert_equal(len(uuids), MX_DEVICE_COUNT)
    np.testing.assert_equal(len(set(uuids)), MX_DEVICE_COUNT)
    return [
        uuid if uuid.startswith("GPU-") else f"GPU-{uuid}" for uuid in uuids
    ]


def _expected_products(sources: list[Path]) -> set[Path]:
    return {
        source.with_name(f"{source.stem}_{kind}.tif")
        for source in sources
        for kind in ("class", "prob")
    }


def _check_product_grid(
    dataset: rasterio.io.DatasetReader,
    source: rasterio.io.DatasetReader,
    count: int,
) -> None:
    np.testing.assert_equal(dataset.count, count)
    for key in ("shape", "crs", "transform"):
        np.testing.assert_equal(getattr(dataset, key), getattr(source, key))
    np.testing.assert_equal(dataset.dtypes, ("uint8",) * count)
    np.testing.assert_equal(dataset.nodata, 255)
    np.testing.assert_equal(dataset.offsets, (0.0,) * count)
    np.testing.assert_equal(dataset.block_shapes, [(1024, 1024)] * count)
    np.testing.assert_equal(dataset.driver, "GTiff")
    np.testing.assert_equal(dataset.compression.value, "ZSTD")


def _check_product_tags(
    dataset: rasterio.io.DatasetReader, source: Path, identity: dict
) -> None:
    tags = dataset.tags()
    mapping = [
        {"label": label, "code": MX_CODES[label], "probability_band": index}
        for index, label in enumerate(MX_LABELS, 1)
    ]
    expected = {
        "source_tile_path": source.as_posix(),
        "package_id": identity["package_id"],
        "inference_id": identity["inference_id"],
        "model_group": "tree",
        "model_dir": Path(MODEL).as_posix(),
        "classification_rule": (
            "argmax before probability quantization; "
            "first model class wins exact ties"
        ),
        "probability_scale_factor": "254",
        "probability_valid_range": "0 254",
    }
    np.testing.assert_equal({key: tags[key] for key in expected}, expected)
    np.testing.assert_equal(json.loads(tags["class_mapping"]), mapping)


def _check_probability_bands(probabilities: rasterio.io.DatasetReader) -> None:
    np.testing.assert_equal(
        probabilities.descriptions,
        tuple(f"probability_{label}" for label in MX_LABELS),
    )
    np.testing.assert_equal(probabilities.scales, (1 / 254,) * len(MX_LABELS))
    for band, label in enumerate(MX_LABELS, 1):
        tags = probabilities.tags(band)
        np.testing.assert_equal(tags["class_label"], label)
        np.testing.assert_equal(tags["class_code"], str(MX_CODES[label]))


def _check_window(
    original: rasterio.io.DatasetReader,
    classes: rasterio.io.DatasetReader,
    probabilities: rasterio.io.DatasetReader,
    window: Window,
) -> int:
    raw = original.read(window=window)
    features = raw[:64]
    valid = (
        (raw[64] == 2)
        & (features != -128).all(axis=0)
        & (features != 0).any(axis=0)
    )
    mask = valid.astype(np.uint8) * 255
    probability_mask = np.broadcast_to(mask, (len(MX_LABELS), *mask.shape))
    np.testing.assert_array_equal(classes.read_masks(1, window=window), mask)
    np.testing.assert_array_equal(
        probabilities.read_masks(window=window), probability_mask
    )
    codes = classes.read(1, window=window)
    values = probabilities.read(window=window)
    np.testing.assert_equal(codes[~valid], 255)
    np.testing.assert_equal(values[:, ~valid], 255)
    _check_valid_values(codes[valid], values[:, valid])
    return int(np.count_nonzero(valid))


def _check_valid_values(
    codes: NDArray[np.uint8], values: NDArray[np.uint8]
) -> None:
    np.testing.assert_equal(
        np.isin(codes, list(MX_CODES.values())).all(), True
    )
    np.testing.assert_equal((values <= 254).all(), True)
    # 原始概率 argmax 的类别量化后仍应为最大值, 允许量化并列。
    bands = np.argsort([MX_CODES[label] for label in MX_LABELS])
    winning = values[bands[codes], np.arange(codes.size)]
    np.testing.assert_array_equal(winning, values.max(axis=0))


def _verify_tile(root: Path, source: Path, identity: dict) -> int:
    class_path, prob_path = outputs.paths(root / source)
    with (
        rasterio.open(MX_INPUT_ROOT / source) as original,
        rasterio.open(class_path) as classes,
        rasterio.open(prob_path) as probabilities,
    ):
        np.testing.assert_equal(original.count, 65)
        _check_product_grid(classes, original, 1)
        _check_product_grid(probabilities, original, len(MX_LABELS))
        for product in (classes, probabilities):
            _check_product_tags(product, source, identity)
        np.testing.assert_equal(classes.descriptions, ("predicted_class",))
        np.testing.assert_equal(classes.scales, (1.0,))
        _check_probability_bands(probabilities)
        pixels = sum(
            _check_window(original, classes, probabilities, window)
            for _index, window in classes.block_windows(1)
        )
    np.testing.assert_equal(pixels > 0, True, err_msg=str(source))
    return pixels


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _check_worker_slots(
    case: dict, summary: dict, uuids: list[str]
) -> list[dict]:
    parallel = summary["parallel"]
    requested, jobs = case["n_devices"], case["n_jobs"]
    usable = len(uuids) if requested == -1 else requested
    workers = parallel["workers"]
    expected = [
        (index, uuids[index], job)
        for job in range(jobs)
        for index in range(usable)
    ][: case["expected_workers"]]
    observed = [
        (worker["device"], worker["uuid"], worker["job"]) for worker in workers
    ]
    np.testing.assert_equal(observed, expected)
    np.testing.assert_equal(parallel["requested_devices"], requested)
    np.testing.assert_equal(parallel["visible_devices"], len(uuids))
    np.testing.assert_equal(parallel["usable_devices"], usable)
    np.testing.assert_equal(parallel["jobs_per_device"], jobs)
    np.testing.assert_equal(parallel["worker_count"], case["expected_workers"])
    np.testing.assert_equal(
        len({worker["pid"] for worker in workers}), len(workers)
    )
    return workers


def _check_record(
    root: Path, record: dict, source: Path, worker: dict, identity: dict
) -> None:
    paths = outputs.paths(root / source)
    np.testing.assert_equal(
        record["input_identity"]["path"], source.as_posix()
    )
    np.testing.assert_equal(
        Path(record["source"]).resolve(), (MX_INPUT_ROOT / source).resolve()
    )
    for key, value in zip(("class_output", "prob_output"), paths, strict=True):
        np.testing.assert_equal(Path(record[key]).resolve(), value.resolve())
    np.testing.assert_equal(record["status"], "written")
    np.testing.assert_equal(record["error"], None)
    np.testing.assert_equal(record["model_identity"], identity)
    np.testing.assert_equal({key: record[key] for key in worker}, worker)
    np.testing.assert_equal(record["valid_pixels"] > 0, True)


def _check_completion(
    root: Path, summary: dict, sources: list[Path], workers: list[dict]
) -> list[dict]:
    np.testing.assert_equal(summary["status"], "完成")
    np.testing.assert_equal(summary["errors"], [])
    np.testing.assert_equal(len(summary["years"]), 1)
    year = summary["years"][0]
    np.testing.assert_equal(year["year"], 2024)
    np.testing.assert_equal(year["errors"], [])
    np.testing.assert_equal(
        year["counts"], {"written": 4, "empty": 0, "resumed": 0, "failed": 0}
    )
    np.testing.assert_equal(
        _read_json(root / ".state/2024/summary.json"), year
    )
    completion = _read_json(root / ".state/2024/completion.json")
    records = sorted(
        completion.values(), key=lambda item: item["input_identity"]["path"]
    )
    np.testing.assert_equal(len(records), 4)
    np.testing.assert_equal(year["files"], records)
    for index, (record, source) in enumerate(
        zip(records, sources, strict=True)
    ):
        _check_record(
            root,
            record,
            source,
            workers[index % len(workers)],
            summary["model_identity"],
        )
    return records


def _check_overlap(records: list[dict], workers: list[dict]) -> dict:
    intervals = [
        {
            "pid": item["pid"],
            "source": item["input_identity"]["path"],
            "start_monotonic": item["processing_started_monotonic"],
            "end_monotonic": item["published_monotonic"],
        }
        for item in records
    ]
    overlaps = []
    overlapping_pids: set[int] = set()
    for first, second in combinations(intervals, 2):
        overlap = min(first["end_monotonic"], second["end_monotonic"]) - max(
            first["start_monotonic"], second["start_monotonic"]
        )
        if first["pid"] == second["pid"]:
            np.testing.assert_equal(overlap <= 0, True)
        elif overlap > 0:
            overlaps.append(overlap)
            overlapping_pids.update((first["pid"], second["pid"]))
    for item in intervals:
        np.testing.assert_equal(
            item["end_monotonic"] > item["start_monotonic"], True
        )
    if len(workers) > 1:
        np.testing.assert_equal(
            overlapping_pids, {worker["pid"] for worker in workers}
        )
    return {
        "intervals": intervals,
        "overlapping_pairs": len(overlaps),
        "max_overlap_seconds": max(overlaps, default=0.0),
    }


def _check_forward_log(root: Path, workers: list[dict]) -> dict:
    np.testing.assert_equal([path.name for path in root.glob("log*")], ["log"])
    lines = (root / "log").read_text(encoding="utf-8").splitlines()
    verified = [line for line in lines if "Device forward verified:" in line]
    np.testing.assert_equal(len(verified), len(workers))
    counts = {}
    for worker in workers:
        label = (
            f"device={worker['device']} uuid={worker['uuid']} "
            f"job={worker['job']} pid={worker['pid']} "
        )
        detail = (
            f"Device forward verified: uuid={worker['uuid']} device=cuda:0"
        )
        count = sum(label in line and detail in line for line in verified)
        np.testing.assert_equal(count, 1, err_msg=label)
        counts[str(worker["pid"])] = count
    return counts


def _sample_rss(pid: int) -> tuple[int | None, str]:
    """采样预测命令所在进程树的 RSS 和不可读原因."""
    try:
        psutil = import_module("psutil")
    except ImportError as error:
        return None, str(error)
    try:
        parent = psutil.Process(pid)
        processes = [parent, *parent.children(recursive=True)]
    except psutil.Error as error:
        return None, str(error)
    rss = 0
    reason = ""
    for process in processes:
        try:
            rss += process.memory_info().rss
        except psutil.NoSuchProcess:  # ruff: ignore[try-except-in-loop]
            continue
        except psutil.Error as error:
            reason = str(error)
    return rss or None, reason


def _sample_device_memory() -> tuple[list[int], str]:
    """采样 mx-smi 每卡总显存占用, 不将其归因给单进程."""
    executable = which("mx-smi")
    if executable is None:
        return [], "mx-smi unavailable"
    try:
        result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            [executable],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return [], str(error)
    matches = re.findall(r"(\d+)\s*(?:MiB)?\s*/\s*\d+\s*MiB", result.stdout)
    if len(matches) != MX_DEVICE_COUNT:
        return (
            [],
            f"mx-smi format: expected 8 memory rows, found {len(matches)}",
        )
    return [int(value) for value in matches], ""


def _sample_resources(pid: int, stop: Event, report: dict) -> None:
    """持续采样直到预测命令退出, 保存峰值和采样间隔."""
    previous = time.monotonic()
    while not stop.is_set():
        now = time.monotonic()
        report["max_sample_gap_seconds"] = max(
            report["max_sample_gap_seconds"], now - previous
        )
        previous = now
        rss, reason = _sample_rss(pid)
        if rss is not None:
            report["rss_samples"] += 1
            report["peak_process_tree_rss_bytes"] = max(
                report["peak_process_tree_rss_bytes"] or 0, rss
            )
        if reason and reason not in report["rss_sampling_notes"]:
            report["rss_sampling_notes"].append(reason)
        memory, reason = _sample_device_memory()
        if memory:
            report["device_samples"] += 1
            previous_peaks = report["peak_device_memory_mib"] or [0] * len(
                memory
            )
            report["peak_device_memory_mib"] = list(
                map(max, previous_peaks, memory)
            )
        if reason and reason not in report["device_sampling_notes"]:
            report["device_sampling_notes"].append(reason)
        stop.wait(SAMPLE_INTERVAL_SECONDS)


def _run_prediction(root: Path, case: dict) -> None:
    directory = Path(case["directory"])
    console = root / f"{directory.name}.console.log"
    bash = which("bash")
    if bash is None:
        pytest.fail("bash unavailable")
    command = [
        bash,
        "predict.sh",
        "--model-dir",
        MODEL,
        "--year",
        "[[2024]]",
        "--output-dir",
        str(directory),
        "--n-devices",
        str(case["n_devices"]),
        "--n-jobs",
        str(case["n_jobs"]),
    ]
    resources: dict = {
        "sample_interval_seconds": SAMPLE_INTERVAL_SECONDS,
        "max_sample_gap_seconds": 0.0,
        "rss_samples": 0,
        "device_samples": 0,
        "peak_process_tree_rss_bytes": None,
        "peak_device_memory_mib": None,
        "rss_sampling_notes": [],
        "device_sampling_notes": [],
        "device_memory_scope": "total device occupancy in mx-smi row order",
    }
    case.update(command=command, console_log=str(console), resources=resources)
    stop = Event()
    with console.open("w", encoding="utf-8") as output:
        started = time.monotonic()
        with subprocess.Popen(  # ruff: ignore[subprocess-without-shell-equals-true]
            command, stdout=output, stderr=subprocess.STDOUT
        ) as process:
            sampler = Thread(
                target=_sample_resources, args=(process.pid, stop, resources)
            )
            sampler.start()
            try:
                case["returncode"] = process.wait()
            finally:
                case["wall_seconds"] = time.monotonic() - started
                stop.set()
                sampler.join()
    for kind in ("rss", "device"):
        if (
            not resources[f"{kind}_samples"]
            and not resources[f"{kind}_sampling_notes"]
        ):
            resources[f"{kind}_sampling_notes"].append(
                "No sample before command exit"
            )
    np.testing.assert_equal(case["returncode"], 0, err_msg=str(console))


def _check_case(
    case: dict, sources: list[Path], uuids: list[str], baseline: dict | None
) -> None:
    root = Path(case["directory"])
    summary = _read_json(root / ".state/run_summary.json")
    case["parallel"] = summary["parallel"]
    identity = summary["model_identity"]
    np.testing.assert_equal(identity["settings"]["labels"], MX_LABELS)
    np.testing.assert_equal(identity["settings"]["class_codes"], MX_CODES)
    case["model_identity"] = identity
    workers = _check_worker_slots(case, summary, uuids)
    records = _check_completion(root, summary, sources, workers)
    np.testing.assert_equal(
        _product_inventory(root), _expected_products(sources)
    )
    if baseline is None:
        counts = {
            source.as_posix(): _verify_tile(root, source, identity)
            for source in sources
        }
    else:
        np.testing.assert_equal(identity, baseline["model_identity"])
        counts = baseline["valid_pixels_by_source"]
    case["compared_files"] = compare_outputs(
        Path((baseline or case)["directory"]), root
    )
    np.testing.assert_equal(len(case["compared_files"]), 8)
    observed = {
        record["input_identity"]["path"]: record["valid_pixels"]
        for record in records
    }
    np.testing.assert_equal(observed, counts)
    case.update(
        written=len(records),
        valid_pixels_by_source=counts,
        valid_pixels=sum(counts.values()),
        overlap=_check_overlap(records, workers),
        forward_verifications=_check_forward_log(root, workers),
    )
    case["pixels_per_second"] = case["valid_pixels"] / case["wall_seconds"]
    case["speedup"] = (baseline or case)["wall_seconds"] / case["wall_seconds"]


def _save_matrix(root: Path, report: dict) -> None:
    (root / "matrix.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _run_matrix_cases(root: Path, report: dict) -> None:
    sources = _matrix_sources()
    uuids = _runtime_devices()
    report.update(
        source_tiles=[source.as_posix() for source in sources],
        visible_device_uuids=uuids,
    )
    baseline = None
    for devices, jobs, expected in matrix_cases():
        case = {
            "n_devices": devices,
            "n_jobs": jobs,
            "expected_workers": expected,
            "directory": str(root / f"{devices}x{jobs}"),
            "status": "running",
        }
        report["cases"].append(case)
        _save_matrix(root, report)
        _run_prediction(root, case)
        _check_case(case, sources, uuids, baseline)
        case["status"] = "passed"
        _save_matrix(root, report)
        if baseline is None:
            baseline = case


@pytest.mark.skipif(
    not MATRIX_DIR, reason="MX matrix requires PREDICTOR_MX_MATRIX_DIR"
)
def test_mx_matrix() -> None:
    """以同一模型和四幅 TIFF 执行七组端到端预测与验收."""
    np.testing.assert_equal(bool(MODEL), True)
    np.testing.assert_equal(Path(MODEL).resolve(), MX_MODEL.resolve())
    root = Path(MATRIX_DIR).resolve()
    for protected in (Path("sync"), Path("LargeImages/predictions")):
        np.testing.assert_equal(
            root.is_relative_to(protected.resolve()), False
        )
    root.mkdir(parents=True)
    report: dict = {
        "model": MODEL,
        "year": 2024,
        "status": "running",
        "cases": [],
    }
    _save_matrix(root, report)
    try:
        _run_matrix_cases(root, report)
        report["status"] = "passed"
    except BaseException as error:
        report.update(status="failed", error=str(error))
        if report["cases"]:
            report["cases"][-1].update(status="failed", error=str(error))
        raise
    finally:
        _save_matrix(root, report)
