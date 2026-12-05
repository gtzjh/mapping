"""配置输出栅格元数据并在线程中写出处理完成的窗口."""

from collections.abc import Sequence
import json
import logging
from pathlib import Path
import time
from typing import TypeAlias

from rasterio.io import DatasetWriterBase
from rasterio.windows import Window

import predictor as shared

Win: TypeAlias = Window | Sequence[slice | Sequence[int | float | None]]
OUTPUT_DTYPE, OUTPUT_NODATA, OUTPUT_BLOCK_SIZE = "int16", -32768, 1024
PROBABILITY_SCALE_FACTOR = 10000
RULE = (
    "argmax before probability quantization; first model class wins exact ties"
)
_WRITE_BEGIN = (
    "Stage begin: image_write source_relative=%s window_index=%s geometry=%s"
)
_WRITE_END = (
    "Stage end: image_write source_relative=%s "
    "window_index=%s wall_s=%.6f bytes=%s"
)
_SUMMARY = "Window summary: source_relative=%s window_index=%s/%s metrics=%s"
logger = logging.getLogger(__name__)


def build_dataset_tags(
    class_codes: dict, model_dir: Path, target_level: str, model_group: str
) -> dict[str, str]:
    """返回记录类别编码、概率缩放和模型来源的栅格标签."""
    rows = [
        {"label": label, "code": code, "probability_band": band}
        for band, (label, code) in enumerate(class_codes.items(), 1)
    ]
    return {
        "target_level": target_level,
        "model_group": model_group,
        "model_dir": model_dir.as_posix(),
        "classification_rule": RULE,
        "class_mapping": json.dumps(rows, ensure_ascii=False),
        "probability_scale_factor": str(PROBABILITY_SCALE_FACTOR),
        "probability_valid_range": f"0 {PROBABILITY_SCALE_FACTOR}",
    }


def build_output_profile(source_profile: dict, class_count: int) -> dict:
    """继承空间元数据并返回分块 ZSTD 输出配置."""
    keys = ("crs", "transform", "width", "height")
    return {key: source_profile[key] for key in keys} | {
        "driver": "GTiff",
        "dtype": OUTPUT_DTYPE,
        "nodata": OUTPUT_NODATA,
        "tiled": True,
        "count": class_count + 1,
        "compress": "zstd",
        "predictor": 2,
        "BIGTIFF": "IF_SAFER",
        "blockxsize": OUTPUT_BLOCK_SIZE,
        "blockysize": OUTPUT_BLOCK_SIZE,
    }


def set_output_write_options(
    profile: dict, *, zstd_level: int | None, write_threads: int | None
) -> None:
    """为当前创建配置设置显式压缩级别和写线程数."""
    profile.update(zstd_level=zstd_level, num_threads=write_threads)


def configure_output(
    dataset: DatasetWriterBase,
    class_codes: dict[str, int],
    dataset_tags: dict[str, str],
    relative_source: str,
) -> None:
    """设置输出波段说明、缩放、来源和类别标签."""
    names = (f"probability_{label}" for label in class_codes)
    dataset.descriptions = (*names, "predicted_class")
    dataset.scales = (1 / PROBABILITY_SCALE_FACTOR,) * len(class_codes) + (1,)
    dataset.offsets = (0,) * (len(class_codes) + 1)
    dataset.update_tags(**dataset_tags, source_tile_path=relative_source)
    for band, (label, code) in enumerate(class_codes.items(), 1):
        dataset.update_tags(band, class_label=label, class_code=str(code))


def prepare_output(
    source_profile: dict, class_codes: dict[str, int], model_metadata: dict
) -> dict:
    """准备输出配置、标签与本次编码合同."""
    if "dataset_tags" in model_metadata:
        tags = dict(model_metadata["dataset_tags"])
    else:
        tags = build_dataset_tags(
            class_codes,
            model_metadata["model_dir"],
            model_metadata["target_level"],
            model_metadata["model_group"],
        )
    return {
        "profile": build_output_profile(source_profile, len(class_codes)),
        "dataset_tags": tags,
        "encoding_contract": {
            "dtype": OUTPUT_DTYPE,
            "nodata": OUTPUT_NODATA,
            "scale": PROBABILITY_SCALE_FACTOR,
            "block_size": OUTPUT_BLOCK_SIZE,
        },
    }


def write_window(
    dataset: DatasetWriterBase, values: object, window: Win
) -> None:
    """向输出数据集写入一个窗口."""
    dataset.write(values, window=window)


def _write_job(output: DatasetWriterBase, job: dict, context: dict) -> None:
    if (event := job.get("ready_event")) is not None:
        event.synchronize()
    t0 = time.monotonic()
    source = context.get("source_relative")
    index, window = job["index"], job["window"]
    logger.info(_WRITE_BEGIN, source, index, tuple(window.flatten()))
    write_window(output, job["array"], window)
    context["write_seconds"] += (t1 := time.monotonic()) - t0
    context["write_windows"] += 1
    source = context.get("source_relative")
    logger.info(_WRITE_END, source, index, t1 - t0, job["array"].nbytes)
    metrics = job.get("metrics", {})
    device = metrics.setdefault("device_ms", {})
    for name, begin, end in job.get("device_events", ()):
        device[name] = device.get(name, 0.0) + begin.elapsed_time(end)
    for clock, stages in metrics.items():
        group = context.setdefault("stage_metrics", {}).setdefault(clock, {})
        for name, value in stages.items():
            group[name] = group.get(name, 0.0) + value
    source = context.get("source_relative")
    expected = context.get("expected", "?")
    logger.info(_SUMMARY, source, index, expected, metrics)
    if context.get("record_windows"):
        context["write_timeline"].append(
            shared.window_timing("write", index, window, t0, finished=t1)
        )


def consume_windows(output: DatasetWriterBase, context: dict) -> None:
    """在线程中写出已处理窗口."""
    stop, pool = context["stop"], context.get("output_pool")
    context.update(write_seconds=0.0, write_windows=0)
    if context.get("record_windows"):
        context["write_timeline"] = []
    with shared.worker_lifecycle(
        context, "output_pool", "write_error", "write_done"
    ) as owned:
        while (job := shared.take(context["write_queue"], stop)) is not None:
            slot = owned["slot"] = job.get("slot")
            _write_job(output, job, context)
            if slot is None:
                continue
            owned["slot"] = None
            if pool is None:
                message = "'NoneType' object has no attribute 'put_nowait'"
                raise AttributeError(message, name="put_nowait", obj=pool)
            pool.put_nowait(slot)
