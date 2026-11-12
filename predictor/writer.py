"""配置输出栅格元数据，并在线程中写出处理完成的窗口."""

import json
import logging
from pathlib import Path
import time
from typing import Any

from predictor import take
from predictor import window_timing
from predictor import worker_lifecycle

OUTPUT_DTYPE, OUTPUT_NODATA, OUTPUT_BLOCK_SIZE = "int16", -32768, 1024
PROBABILITY_SCALE_FACTOR = 10000
RULE = (
    "argmax before probability quantization; first model class wins exact ties"
)
logger = logging.getLogger(__name__)


def build_dataset_tags(
    class_codes: dict, model_dir: Path, target_level: str, model_group: str
) -> dict[str, str]:
    """返回记录类别编码、概率缩放和模型来源的栅格标签."""
    items = enumerate(class_codes.items(), 1)
    rows = [dict(label=k, code=v, probability_band=i) for i, (k, v) in items]
    return dict(
        target_level=target_level,
        model_group=model_group,
        model_dir=model_dir.as_posix(),
        classification_rule=RULE,
        class_mapping=json.dumps(rows, ensure_ascii=False),
        probability_scale_factor=str(PROBABILITY_SCALE_FACTOR),
        probability_valid_range=f"0 {PROBABILITY_SCALE_FACTOR}",
    )


def build_output_profile(
    source_profile: dict, class_count: int, options: dict | None = None
) -> dict:
    """继承空间元数据，返回分块 ZSTD 输出配置."""
    keys = "crs transform width height".split()
    profile = {k: source_profile[k] for k in keys}
    profile.update(
        driver="GTiff",
        dtype=OUTPUT_DTYPE,
        nodata=OUTPUT_NODATA,
        tiled=True,
        count=class_count + 1,
        compress="zstd",
        predictor=2,
        BIGTIFF="IF_SAFER",
        blockxsize=OUTPUT_BLOCK_SIZE,
        blockysize=OUTPUT_BLOCK_SIZE,
    )
    if options:
        profile.update(zstd_level=options.get("zstd_level", 9))
        profile.update(num_threads=options.get("write_threads", 1))
    return profile


def configure_output(
    dataset: Any, class_codes: dict, dataset_tags: dict, relative_source: str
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
    source_profile: dict,
    class_codes: dict,
    model_metadata: dict,
    options: dict | None = None,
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
        "profile": build_output_profile(
            source_profile, len(class_codes), options
        ),
        "dataset_tags": tags,
        "encoding_contract": {
            "dtype": OUTPUT_DTYPE,
            "nodata": OUTPUT_NODATA,
            "scale": PROBABILITY_SCALE_FACTOR,
            "block_size": OUTPUT_BLOCK_SIZE,
        },
    }


def write_window(dataset: Any, values: Any, window: Any) -> None:
    """向输出数据集写入一个窗口."""
    dataset.write(values, window=window)


def _window_metrics(job: dict, context: dict) -> dict:
    metrics = job.get("metrics", {})
    device = metrics.setdefault("device_ms", {})
    for name, begin, end in job.get("device_events", ()):
        device[name] = device.get(name, 0.0) + begin.elapsed_time(end)
    for clock, stages in metrics.items():
        group = context.setdefault("stage_metrics", {}).setdefault(clock, {})
        for name, value in stages.items():
            group[name] = group.get(name, 0.0) + value
    return metrics


def consume_windows(output: Any, context: dict) -> None:
    """在线程中写出已处理窗口."""
    stop, pool = context["stop"], context.get("output_pool")
    trace = {"write_timeline": []} if context.get("record_windows") else {}
    context.update(write_seconds=0.0, write_windows=0, **trace)
    with worker_lifecycle(
        context, "output_pool", "write_error", "write_done"
    ) as owned:
        while (job := take(context["write_queue"], stop)) is not None:
            slot = owned["slot"] = job.get("slot")
            if (event := job.get("ready_event")) is not None:
                event.synchronize()
            t0 = time.monotonic()
            logger.info(
                "Stage begin: image_write source_relative=%s "
                "window_index=%s geometry=%s",
                context.get("source_relative"),
                job["index"],
                tuple(job["window"].flatten()),
            )
            write_window(output, job["array"], job["window"])
            context["write_seconds"] += (t1 := time.monotonic()) - t0
            context["write_windows"] += 1
            logger.info(
                "Stage end: image_write source_relative=%s "
                "window_index=%s wall_s=%.6f bytes=%s",
                context.get("source_relative"),
                job["index"],
                t1 - t0,
                job["array"].nbytes,
            )
            metrics = _window_metrics(job, context)
            logger.info(
                "Window summary: source_relative=%s "
                "window_index=%s/%s metrics=%s",
                context.get("source_relative"),
                job["index"],
                context.get("expected", "?"),
                metrics,
            )
            if context.get("record_windows"):
                context["write_timeline"].append(
                    window_timing(
                        "write", job["index"], job["window"], t0, finished=t1
                    )
                )
            if slot is not None:
                pool.put_nowait(slot)
                owned["slot"] = None
