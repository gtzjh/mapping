"""按年份处理 HDD 栅格：身份恢复、窗口推理、原子发布和阶段计时."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import datetime as dt
from functools import partial
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
from platform import python_version
from queue import Queue
import re
import shutil
import sys
from threading import Event
import time
from typing import Any

import numpy as np
import rasterio

from predictor import close_logging
from predictor import configure_logging
from predictor import diagnostic_stage
from predictor import processor
from predictor import put
from predictor import reader
from predictor import take
from predictor import writer
from predictor.processor import is_unrecoverable_cuda_error as fatal_cuda
from predictor.processor import log_cuda_memory as log_cuda_memory
from predictor.processor import prepare_prediction
from predictor.processor import process_window as process_window
from predictor.reader import read_windows
from predictor.reader import validate_source
from predictor.writer import build_dataset_tags
from predictor.writer import build_output_profile as build_output_profile

logger = logging.getLogger("predictor.pipeline")
RAW_GPU = POST_GPU = PIPELINE = PINNED = True
REUSE_BUFFERS, TORCH_THREADS, QUEUE_CAPACITY = False, 4, 2
DECODE_THREADS, WRITE_THREADS, ZSTD_LEVEL = 2, 1, 1
FIRST_PUBLISHED = "first_published_monotonic"

MODEL_PATH = Path("sync/predictors/20261111_123931_937665/deploy/teacher_l1")
INPUT_ROOT, OUTPUT_ROOT = (
    Path("LargeImages/masked"),
    Path("LargeImages/predictions"),
)
TASK_ID, TARGET_LEVEL, MODEL_GROUP, UTM_ZONES = (
    "single-model",
    "genus",
    "tree",
    (),
)
READ_WINDOW_SIZE, PREDICTION_BATCH_SIZE, PERSIST_MAX_MEMORY, BASE_SEED = (
    1024,
    262144,
    0.4,
    42,
)


def default_config() -> dict:
    """返回模块级配置；更换兼容模型只需修改实际部署路径."""
    names = (
        "MODEL_PATH INPUT_ROOT OUTPUT_ROOT TASK_ID TARGET_LEVEL "
        "MODEL_GROUP UTM_ZONES READ_WINDOW_SIZE PREDICTION_BATCH_SIZE "
        "PERSIST_MAX_MEMORY BASE_SEED"
    ).split()
    return {name: globals()[name] for name in names}


def _hash_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _package_digest(path: Path) -> tuple:
    files = {
        item.relative_to(path).as_posix(): _hash_file(item)
        for item in sorted(path.rglob("*"))
        if item.is_file()
    }
    payload = json.dumps(files, sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode()).hexdigest(), files


def build_model_identity(model_path: Path, context: dict) -> dict:
    """按部署内容及影响数值的配置形成互相隔离的输出身份."""
    package, files = _package_digest(model_path)
    torch = import_module("torch")
    keys = (
        "source_contract target_lulc window_size batch_size "
        "base_seed seed_protocol class_codes"
    ).split()
    settings = {key: context.get(key) for key in keys}
    settings["labels"] = list(context["class_codes"])
    settings["encoding"] = dict(dtype="int16", nodata=-32768, scale=10000)
    options = context.get("options") or {}
    settings["backend"] = {
        key: options.get(key, False) for key in ("raw_gpu", "post_gpu")
    }
    settings["torch"] = dict(
        threads=torch.get_num_threads(),
        tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        matmul_precision=torch.get_float32_matmul_precision(),
    )
    settings["versions"] = dict(python=python_version())
    for name in ("autogluon.tabular", "torch", "numpy", "pandas", "rasterio"):
        with contextlib.suppress(Exception):
            settings["versions"][name] = version(name)
    if torch.cuda.is_available():
        with contextlib.suppress(Exception):
            settings["gpu"] = dict(
                name=torch.cuda.get_device_name(),
                cuda=torch.version.cuda,
                capability=torch.cuda.get_device_capability(),
            )
    settings["implementation"] = {
        item.name: _hash_file(item)
        for item in sorted(Path(__file__).parent.glob("*.py"))
    }
    payload = json.dumps(
        dict(package_id=package, settings=settings),
        sort_keys=True,
        separators=(",", ":"),
    )
    result = dict(
        package_id=package,
        inference_id=sha256(payload.encode()).hexdigest(),
        source_files_sha256=files,
        settings=settings,
    )
    return json.loads(json.dumps(result))


def completion_matches(
    record: dict, input_identity: dict, model_identity: dict, output_path: Path
) -> bool:
    """仅恢复输入、推理身份与正式输出状态均匹配的整图记录."""
    if not record or record.get("input_identity") != input_identity:
        return False
    if record.get("model_identity") != model_identity:
        return False
    if record.get("status") == "written":
        return output_path.is_file()
    return (
        record.get("status") == "empty"
        and record.get("valid_pixels") == 0
        and not output_path.exists()
    )


def _drain_pipeline_events(workers: dict) -> None:
    pending = []
    totals = workers.setdefault("cuda_timing_summary", {})
    for stage, index, begin, end in workers["cuda_events"]:
        if end.query():
            seconds = begin.elapsed_time(end) / 1000
            totals[stage] = totals.get(stage, 0.0) + seconds
            logger.info(
                "GPU transfer complete: source_relative=%s window_index=%s "
                "stage=%s clock=cuda_event device_ms=%.6f",
                workers.get("source_relative"),
                index,
                stage,
                seconds * 1000,
            )
        else:
            pending.append((stage, index, begin, end))
    workers["cuda_events"][:] = pending


def source_identity(tile: Path, input_root: Path) -> dict:
    """返回源文件的相对路径、大小和修改时间."""
    st, path = tile.stat(), tile.relative_to(input_root).as_posix()
    return {"path": path, "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def save_state(path: Path, value: Any, task_dir: Path) -> None:
    """通过任务目录中的临时文件原子保存状态."""
    for folder in (path.parent, task_dir):
        folder.mkdir(parents=True, exist_ok=True)
    tmp = task_dir / f"{path.parent.name}-{path.name}.tmp"
    try:
        tmp.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp.replace(path)
    finally:
        _cleanup(tmp.unlink, missing_ok=True, catch=OSError)


def _quiet(action: Any, *args: Any, **kwargs: Any):
    with contextlib.suppress(Exception):
        action(*args, **kwargs)
        return True


def _cleanup(action: Any, *args: Any, catch: Any = Exception, **kwargs: Any):
    try:
        action(*args, **kwargs)
    except catch as exc:
        logger.exception("Cleanup failed: %s(%s)", action, args)
        return exc


@contextlib.contextmanager
def _summary(r: dict, ctx: dict, path: Path, seconds: str):
    started = time.monotonic()
    try:
        yield started
        r["status"] = "完成但有错误" if r["errors"] else "完成"
    except BaseException as e:
        r.update(status="中断", **({"error": str(e)} if "year" in r else {}))
        raise
    finally:
        r[seconds] = time.monotonic() - started
        caught = Exception if sys.exc_info()[1] is not None else ()
        _cleanup(save_state, path, r, ctx["task_dir"], catch=caught)


def run_year(
    year: int, tiles: list[Path], context: dict, state_dir: Path
) -> dict:
    """恢复并处理一个年度，保存完成记录和年度运行摘要."""
    c, path = context, state_dir / "completion.json"
    r = dict(
        year=year,
        status="运行中",
        files=[],
        errors=[],
        counts=dict.fromkeys("written empty resumed failed".split(), 0),
    )
    c["active_year_summary"] = r
    with _summary(r, c, state_dir / "summary.json", "year_total_seconds") as t:
        records = json.loads(path.read_text("utf-8")) if path.exists() else {}
        queued = r["queue_enqueued_monotonic"] = time.monotonic()
        for tile in sorted(tiles):
            began = time.monotonic()
            fatal = None
            rec = dict(
                source=str(tile),
                input_identity=None,
                processing_started_monotonic=began,
                valid_pixels=0,
                model_identity=c["model_identity"],
                queue_enqueued_monotonic=r["queue_enqueued_monotonic"],
            )
            rec["output"] = str(
                relative_output_path(
                    tile, c["input_root"], c["output_root"], c["run_timestamp"]
                )
            )
            rec["queue_wait_seconds"] = began - queued
            try:
                if _run_year_tile(tile, c, records, rec):
                    r["counts"]["resumed"] += 1
                    r["files"].append(dict(source=str(tile), status="resumed"))
                    continue
            except BaseException as error:
                with contextlib.suppress(Exception):
                    logger.exception("Tile failed: %s", tile)
                rec.update(status="failed", error=str(error))
                fatal = (
                    error
                    if (not isinstance(error, Exception) or fatal_cuda(error))
                    else None
                )
            rec["processing_until_return_seconds"] = time.monotonic() - began
            r["counts"][rec["status"]] += 1
            records[str(tile)] = rec
            r["files"].append(rec)
            if rec["status"] == "failed":
                r["errors"].append(dict(source=str(tile), error=rec["error"]))
            if rec["status"] == "written" and FIRST_PUBLISHED not in c:
                c[FIRST_PUBLISHED] = rec["published_monotonic"]
                c["first_process_to_publication_seconds"] = c[
                    FIRST_PUBLISHED
                ] - c.get("process_started_monotonic", t)
            _cleanup(
                save_state,
                path,
                records,
                c["task_dir"],
                catch=Exception if fatal is not None else (),
            )
            if fatal is not None:
                raise fatal
    return r


def _run_year_tile(tile: Path, context: dict, records: dict, record: dict):
    record["input_identity"] = source_identity(tile, context["input_root"])
    if completion_matches(
        records.get(str(tile)),
        record["input_identity"],
        context["model_identity"],
        Path(record["output"]),
    ):
        return True
    record["status"], record["error"] = process_tile(
        tile,
        Path(record["output"]),
        dict(context, overwrite=True),
        record=record,
    )
    if (
        record["status"] == "skipped"
        and record["error"] == "no valid target pixels"
    ):
        record["status"] = "empty"
    return False


def run_years(tiles: list[Path], context: dict, state_dir: Path) -> dict:
    """按年份处理影像并汇总可恢复错误."""
    c, sd = context, state_dir
    r = c.get("run_report", {"years": [], "errors": []})
    r["status"] = "运行中"
    with _summary(r, c, sd / "run_summary.json", "years_total_seconds"):
        groups = {}
        for tile in tiles:
            year = int(tile.relative_to(c["input_root"]).parts[0])
            groups.setdefault(year, []).append(tile)
        for year in sorted(groups):
            try:
                result = run_year(year, groups[year], c, sd / str(year))
                r["years"].append(result)
                if errors := result["errors"]:
                    r["errors"].append({"year": year, "errors": errors})
            except BaseException as error:
                partial = c.get("active_year_summary")
                if partial and partial["year"] == year:
                    r["years"].append(partial)
                r["errors"].append({"year": year, "error": str(error)})
                if not isinstance(error, Exception) or fatal_cuda(error):
                    raise
    return r


def _parse_args(argv: list[str] | None = None):
    description = "按模型支持年份执行单 GPU 多分类影像推理。"
    p = argparse.ArgumentParser(description=description, allow_abbrev=False)
    names = (
        "MODEL_DIR INPUT_ROOT OUTPUT_ROOT UTM_ZONES TARGET_LEVEL "
        "MODEL_GROUP READ_WINDOW_SIZE PREDICTION_BATCH_SIZE PERSIST_MAX_MEMORY"
    ).split()
    types = str, Path, Path, str, str, str, int, int, float
    for name, typ in zip(names, types):
        p.add_argument(
            "--" + name.lower().replace("_", "-"),
            dest=name,
            type=typ,
            required=True,
            nargs="*" if name == "UTM_ZONES" else None,
        )
    return vars(p.parse_args(argv))


def relative_output_path(
    tile_path: Path, input_root: Path, output_root: Path, run_timestamp: str
) -> Path:
    """按运行时间戳和源文件相对路径构造输出路径."""
    return output_root / run_timestamp / tile_path.relative_to(input_root)


def _mark(w: dict, stream: Any, *, force: bool = False, pair: Any = None):
    timed = not (force and pair is None)
    if stream is not None and (timed or force):
        event = import_module("torch").cuda.Event(enable_timing=timed)
        event.record(stream)
        if pair is not None and pair[-1] is not None:
            w["cuda_events"].append((*pair, event))
        return event


def stage_pipeline_output(
    processed: dict, item: dict, workers: dict
) -> dict | None:
    """准备写出数据并等待所需的设备复制事件."""
    w, data, idx = workers, processed["encoded"], item["index"]
    payload = {k: item[k] for k in ("index", "window")}
    payload.update(
        slot=None,
        ready_event=processed.get("ready_event"),
        metrics=processed.get("metrics", {}),
        device_events=processed.get("device_events", ()),
    )
    on_gpu = getattr(data, "is_cuda", False)
    if not on_gpu or w.get("output_pool") is None:
        return dict(payload, array=np.asarray(data.cpu() if on_gpu else data))
    torch = import_module("torch")
    complete = _mark(w, w["compute_stream"], force=True)
    slot = w["held_output_slot"] = take(w["output_pool"], w["stop"])
    if slot is None or w["stop"].is_set():
        return None
    target = slot["tensor"][: data.numel()].reshape(data.shape)
    stream = w["d2h_stream"]
    with torch.cuda.stream(stream):
        stream.wait_event(complete)
        begin = _mark(w, stream)
        data.record_stream(stream)
        target.copy_(data, non_blocking=True)
        ready = _mark(w, stream, force=True, pair=("d2h", idx, begin))
    return dict(payload, array=target.numpy(), slot=slot, ready_event=ready)


def _pipeline_workers(src: Any, c: dict, r: dict):
    opts, k = dict(c.get("options") or {}), c["window_size"]
    n = c.get("queue_capacity", opts.get("queue_capacity", QUEUE_CAPACITY))
    w = dict(c, cuda_events=[], held_output_slot=None, held_input_slot=None)
    w["queue_capacity"] = n
    w.update({key: Queue(n) for key in ("read_queue", "write_queue")})
    w.update({key: Event() for key in ("stop", "read_done", "write_done")})
    w.update({key: c.get(key) for key in ("input_pool", "output_pool")})
    w.update(count=0, valid=0, seconds=0.0, expected=_window_count(src, k))
    w["record_windows"] = bool(
        opts.get("record_windows") and w["expected"] <= 1024
    )
    st, compute, h2d, d2h = c.get("gpu_state"), None, None, None
    if st is not None and (opts.get("raw_gpu") or opts.get("post_gpu")):
        th = import_module("torch")
        d = w["device"] = th.device(st["device"])
        compute = th.cuda.current_stream(d) if d.type == "cuda" else None
    if pinned := bool(compute is not None and opts.get("pinned")):
        h2d = th.cuda.Stream(device=d) if opts.get("raw_gpu") else None
        d2h = th.cuda.Stream(device=d) if opts.get("post_gpu") else None
    w.update(h2d_stream=h2d, compute_stream=compute, d2h_stream=d2h)
    if pinned:
        _pinned_buffers(src, w)
    r.update(pipeline=True, queue_capacity=n, pinned_active=pinned)
    r.update({"compute_timeline": []} if w["record_windows"] else {})
    return w, dict(c, options=dict(opts, return_device=d2h is not None))


def _pinned_buffers(source: Any, workers: dict):
    torch = import_module("torch")
    size = workers["window_size"]
    pixels = min(source.width, size) * min(source.height, size)
    counts = (
        len(workers["source_contract"]["feature_names"]) + 1,
        len(workers["class_codes"]) + 1,
    )
    types = (
        workers["source_contract"]["dtype"],
        workers["encoding_contract"]["dtype"],
    )
    for key, bands, dtype in zip(("input_pool", "output_pool"), counts, types):
        if workers[key] is not None or (
            key == "output_pool" and workers["d2h_stream"] is None
        ):
            continue
        capacity = workers.get("queue_capacity", QUEUE_CAPACITY)
        workers[key] = Queue(capacity)
        for index in range(capacity):
            tensor = torch.empty(
                bands * pixels, dtype=getattr(torch, dtype), pin_memory=True
            )
            workers[key].put_nowait(
                dict(slot=index, tensor=tensor, array=tensor.numpy())
            )


def _pipeline_compute(item: dict, w: dict, ctx: dict, r: dict):
    values = item["array"]
    h2d, compute = w["h2d_stream"], w["compute_stream"]
    start = time.monotonic()
    if h2d is not None:
        torch = import_module("torch")
        with torch.cuda.stream(h2d):
            begin = _mark(w, h2d)
            values = torch.as_tensor(values).to(w["device"], non_blocking=True)
            uploaded = _mark(
                w, h2d, force=True, pair=("h2d", item["index"], begin)
            )
        compute.wait_event(uploaded)
        values.record_stream(compute)
    with diagnostic_stage("process_window"):
        call = dict(
            ctx,
            window_index=item["index"],
            window_geometry=tuple(item["window"].flatten()),
        )
        result = processor.run_window(values, call)
    w["seconds"] += (end := time.monotonic()) - start
    w["count"] += 1
    w["valid"] += int(result["valid_pixels"])
    if w["record_windows"]:
        r["compute_timeline"].append(
            dict(
                index=item["index"],
                window=list(item["window"].flatten()),
                compute_call_started_monotonic=start,
                compute_call_returned_monotonic=end,
                compute_call_seconds=end - start,
            )
        )
    if h2d is not None:
        uploaded.synchronize()
    if (slot := w["held_input_slot"]) is not None:
        w["input_pool"].put_nowait(slot)
        w["held_input_slot"] = None
    _drain_pipeline_events(w)
    return result


def _pipeline_cleanup(w: dict, r: dict, completed: bool):
    streams = (w[k] for k in ("h2d_stream", "d2h_stream", "compute_stream"))
    feature = (w.get("gpu_state") or {}).get("feature_stream")
    if feature is not None:
        streams = (*streams, feature)
    sync = [_cleanup(s.synchronize) for s in streams if s is not None]
    cleanup = next((err for err in sync if err is not None), None)
    for side, queue in (("input", "read_queue"), ("output", "write_queue")):
        pool, held = w[f"{side}_pool"], w[f"held_{side}_slot"]
        if held is not None:
            pool.put_nowait(held)
        while not w[queue].empty():
            item = w[queue].get_nowait()
            if item and item.get("slot") is not None:
                pool.put_nowait(item["slot"])
    r["valid_pixels"] = w["valid"]
    r["pipeline_compute_windows"] = w["count"]
    r["pipeline_compute_call_seconds"] = w["seconds"]
    r["pipeline_timing_note"] = "含CPU时间；阶段可重叠，总和非发布耗时。"
    keys = "read_windows write_windows read_seconds write_seconds".split()
    r.update({f"pipeline_{k}": w.get(k, 0) for k in keys})
    if cleanup is None:
        _drain_pipeline_events(w)
    r["stage_metrics"] = w.get("stage_metrics", {})
    r["cuda_timing_summary"] = w.get("cuda_timing_summary", {})
    if cleanup is not None:
        if completed:
            raise cleanup
        logger.error("Could not finish owned CUDA pipeline work: %s", cleanup)


def run_window_pipeline(
    source: Any, output: Any, context: dict, record: dict
) -> dict:
    """流水执行读取、计算和写出并回收缓冲区."""
    w, ctx = _pipeline_workers(source, context, record)
    completed = False
    pool = ThreadPoolExecutor(2, thread_name_prefix="predictor-window")
    reading = pool.submit(reader.feed_windows, source, w)
    writing = pool.submit(writer.consume_windows, output, w)
    try:
        _compute_windows(w, ctx, record, writing)
        reading.result()
        completed = True
    finally:
        w["stop"].set()
        pool.shutdown(wait=True, cancel_futures=True)
        _pipeline_cleanup(w, record, completed)
    return _pipeline_result(w)


def _compute_windows(w: dict, context: dict, record: dict, writing: Any):
    stop = w["stop"]
    enqueue = partial(put, w["write_queue"], stop=stop, future=writing)
    while (item := take(w["read_queue"], stop, w["read_done"])) is not None:
        w["held_input_slot"] = item.get("slot")
        if stop.is_set():
            break
        result = _pipeline_compute(item, w, context, record)
        payload = stage_pipeline_output(result, item, w)
        if payload is None or not enqueue(payload):
            break
        w["held_output_slot"] = None
    if not stop.is_set():
        enqueue(None)
        writing.result()


def _pipeline_result(w: dict):
    errors = []
    for stage, key in (("read", "reader_error"), ("write", "write_error")):
        if (error := w.get(key)) is not None:
            if fatal_cuda(error):
                raise error
            errors.append((stage, error))
    counts = (w["count"], w.get("read_windows"), w.get("write_windows"))
    if not errors and any(n != w["expected"] for n in counts):
        errors.append(("write", RuntimeError("窗口读取、计算、写出数不一致")))
    stage, error = errors[0] if errors else (None, None)
    return dict(valid_pixels=w["valid"], error=error, failed_stage=stage)


def _window_count(source: Any, size: int):
    return -(-source.width // size) * -(-source.height // size)


def _close(resource: str, dataset: Any):
    with diagnostic_stage(
        "close", resource=resource, path=getattr(dataset, "name", resource)
    ) as elapsed:
        dataset.close()
    return elapsed["seconds"]


def _merge_metrics(target: dict, metrics: dict) -> None:
    for clock, stages in metrics.items():
        group = target.setdefault(clock, {})
        for name, value in stages.items():
            group[name] = group.get(name, 0.0) + value


def _serial_window(src: Any, out: Any, c: dict, r: dict, *, item: tuple):
    index, window = item
    tick = time.perf_counter()
    _quiet(
        logger.info,
        "Window begin: index=%s geometry=%s",
        index,
        tuple(window.flatten()),
    )
    c.update(window_index=index, window_geometry=tuple(window.flatten()))
    c["stage"] = "read"
    with diagnostic_stage("read") as read:
        values = reader.read_window(src, window)
    with diagnostic_stage("lulc_validation") as lulc:
        reader.validate_lulc(
            values[len(c["source_contract"]["feature_names"])]
        )
    c["stage"], begin = None, time.perf_counter()
    with diagnostic_stage("process_window"):
        values = processor.run_window(values, c)
    duration = time.perf_counter() - begin
    r["valid_pixels"] += int(values["valid_pixels"])
    _merge_metrics(
        r.setdefault("stage_metrics", {}), values.get("metrics", {})
    )
    c["stage"] = "write"
    with diagnostic_stage("write") as write:
        writer.write_window(out, values["encoded"], window)
    c["stage"] = None
    _quiet(
        logger.info,
        "Window summary: index=%s wall_s=%.6f metrics=%s",
        index,
        time.perf_counter() - tick,
        dict(
            read=read["seconds"],
            lulc=lulc["seconds"],
            compute=duration,
            write=write["seconds"],
            stages=values.get("metrics", {}),
        ),
    )


def _execute_tile(tile: Path, dest: Path, c: dict, handles: list, *, r: dict):
    if r.get("input_identity") is None:
        r["input_identity"] = source_identity(tile, c["input_root"])
    c["source_relative"] = tile.relative_to(c["input_root"]).as_posix()
    opts, tmp = c["options"] or {}, dest.with_suffix(".tmp.tif")
    kw = {}
    if "decode_threads" in opts:
        kw["NUM_THREADS"] = str(opts["decode_threads"])
    with diagnostic_stage("open", path=tile):
        handles.append(("source", src := rasterio.open(tile, **kw)))
    _quiet(logger.info, "Tile profile: %s", src.profile)
    validate_source(src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out = _open_output(tile, tmp, src, c, handles=handles)
    c["stage"] = None
    if opts.get("pipeline"):
        result = run_window_pipeline(src, out, c, r)
        r["valid_pixels"] = result["valid_pixels"]
        if result["error"] is not None:
            r.update(status="failed", error=str(result["error"]))
            return "failed", r["error"]
    else:
        windows = read_windows(src.width, src.height, c["window_size"])
        for item in enumerate(windows, 1):
            _serial_window(src, out, c, r, item=item)
    c["stage"] = "finalize"
    while handles:
        r["close_seconds"] = r.get("close_seconds", 0.0) + _close(*handles[-1])
        handles.pop()
    if not r["valid_pixels"]:
        for path in (tmp, dest) if c["overwrite"] else (tmp,):
            path.unlink(missing_ok=True)
        r.update(
            status="empty", error=None, completed_monotonic=time.monotonic()
        )
        return "skipped", "no valid target pixels"
    with diagnostic_stage("publish", path=dest) as published:
        tmp.replace(dest)
        r["published_monotonic"] = time.monotonic()
        r.update(status="written", error=None)
        r["processing_to_publication_seconds"] = (
            r["published_monotonic"] - r["processing_started_monotonic"]
        )
    r["publish_seconds"] = published["seconds"]
    return "written", None


def _open_output(
    tile: Path, path: Path, source: Any, c: dict, *, handles: list
):
    metadata = {"dataset_tags": c["dataset_tags"]}
    with diagnostic_stage("output_open", path=path):
        plan = writer.prepare_output(
            source.profile, c["class_codes"], metadata, c["options"] or {}
        )
        c["encoding_contract"] = dict(plan["encoding_contract"])
        output = rasterio.open(path, "w", **plan["profile"])
        handles.append(("output", output))
    writer.configure_output(
        output,
        c["class_codes"],
        plan["dataset_tags"],
        tile.relative_to(c["input_root"]).as_posix(),
    )
    return output


def _process_tile(tile: Path, dest: Path, c: dict, r: dict):
    r.update(source=str(tile), output=str(dest), valid_pixels=0)
    r.setdefault("processing_started_monotonic", time.monotonic())
    _quiet(logger.info, "Tile begin: input=%s output=%s", tile, dest)
    if not c["overwrite"] and dest.exists():
        r.update(status="skipped", error="output already exists")
        return "skipped", r["error"]
    handles, c["stage"] = [], "initialize"
    try:
        return _execute_tile(tile, dest, c, handles, r=r)
    except BaseException as error:
        r.update(status="failed", error=str(error))
        if not c["stage"] or not isinstance(error, Exception):
            raise
        logger.exception("Could not %s tile %s", c["stage"], tile)
        return "failed", str(error)
    finally:
        elapsed = time.monotonic() - r["processing_started_monotonic"]
        r.update(
            wall_total_seconds=elapsed,
            rows_per_second=r["valid_pixels"] / elapsed if elapsed else 0.0,
        )
        _quiet(
            logger.info,
            "Tile summary: overlapping stages are not additive; %s",
            r,
        )
        for _, dataset in reversed(handles):
            _cleanup(_close, "cleanup", dataset)
        _cleanup(
            dest.with_suffix(".tmp.tif").unlink, missing_ok=True, catch=OSError
        )


def process_tile(
    tile_path: Path,
    output_path: Path,
    context: dict,
    *,
    record: dict | None = None,
) -> tuple[str, str | None]:
    """按独立配置副本处理影像，关闭文件后原子发布并记录状态."""
    return _process_tile(
        tile_path,
        output_path,
        dict(predict_proba_fn=None, gpu_state=None, options=None) | context,
        {} if record is None else record,
    )


def cleanup_task_directory(task_dir: Path, project_root: Path) -> None:
    """仅清理本次任务拥有的临时目录."""
    target, root = task_dir.resolve(), (project_root / ".tmp").resolve()
    owned = target.name.startswith("predictor-") or re.fullmatch(
        r"\d{8}-\d{6}-predictor-\d{6}(?:-\d+)?", target.name
    )
    if target.parent != root or not owned:
        raise RuntimeError(f"拒绝清理不属于本次任务的目录：{target}")
    shutil.rmtree(target)
    if target.exists():
        raise OSError(f"任务临时目录仍存在：{target}")
    logger.info("Removed owned temporary directory: %s", target)


def _task_directory() -> Path:
    stamp = dt.datetime.now(dt.timezone(dt.timedelta(hours=8)))
    name = stamp.strftime("%Y%m%d-%H%M%S-predictor-%f")
    base = Path.cwd().resolve() / ".tmp" / name
    task, serial = base, 2
    while task.exists():
        task = base.with_name(f"{base.name}-{serial}")
        serial += 1
    task.mkdir(parents=True)
    return task


def _switch_logging(
    config: dict, namespace: str, diagnostics: dict | None
) -> None:
    original = config["OUTPUT_ROOT"] / config["RUN_NAMESPACE"] / "log"
    final = config["OUTPUT_ROOT"] / namespace / "log"
    close_logging()
    final.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(original, final)
    configure_logging(final, options=diagnostics)


def _start_run(c: dict, ctx: dict, r: dict, started: float):
    """准备本次运行，并协调输入、模型和年度任务."""
    task = _task_directory()
    c["_RUN_ID"] = task.name
    ctx["task_dir"], r["temporary_directory"] = task, str(task)
    path, inputs, ctx["predictor"], codes = _prepare_startup(
        c, ctx.get("diagnostics")
    )
    tiles = inputs["tiles"]
    if not tiles:
        r.update(status="完成", no_input_tiles=True)
        logger.info("Prediction completed successfully; no input tiles")
        return
    ctx["run_report"] = r
    opts = _setup_model(c, ctx, path, inputs, codes=codes)
    ctx["stage"], tick = "model_identity", time.monotonic()
    identity = build_model_identity(path, ctx)
    r["model_identity"] = ctx["model_identity"] = identity
    namespace = (
        f"{c['TASK_ID']}/{identity['package_id']}/{identity['inference_id']}"
    )
    _switch_logging(c, namespace, ctx.get("diagnostics"))
    c["RUN_NAMESPACE"] = ctx["run_timestamp"] = namespace
    ctx["dataset_tags"].update(
        package_id=identity["package_id"],
        inference_id=identity["inference_id"],
    )
    r.update(
        model_identity_seconds=time.monotonic() - tick,
        options=opts.copy(),
        initialization_seconds=time.monotonic() - started,
    )
    ctx["stage"] = "year_loop"
    with rasterio.Env():
        run_years(tiles, ctx, c["OUTPUT_ROOT"] / c["RUN_NAMESPACE"] / ".state")
    ctx["stage"] = "complete"
    if r["errors"]:
        raise RuntimeError(f"年度处理存在错误：{r['errors']}")
    logger.info("Prediction completed successfully")


def _setup_model(c: dict, ctx: dict, path: Path, inputs: dict, *, codes: dict):
    tags = build_dataset_tags(codes, path, c["TARGET_LEVEL"], c["MODEL_GROUP"])
    ctx["stage"] = "model_preparation"
    source = inputs["source_contract"]
    ctx.update(
        prepare_prediction(
            ctx["predictor"], c, tags, codes, source_contract=source
        )
    )
    opts = _run_options(ctx.get("runtime_options"))
    import_module("torch").set_num_threads(opts["torch_threads"])
    ctx.update(
        class_codes=codes,
        dataset_tags=tags,
        source_contract=source,
        encoding_contract={},
        input_root=c["INPUT_ROOT"],
        output_root=c["OUTPUT_ROOT"],
        model_path=path,
        target_level=c["TARGET_LEVEL"],
        model_group=c["MODEL_GROUP"],
        target_lulc=inputs["target_lulc"],
        window_size=c["READ_WINDOW_SIZE"],
        options=opts,
        batch_size=c["PREDICTION_BATCH_SIZE"],
        base_seed=c.get("BASE_SEED", 42),
        seed_protocol="sha256-v1",
        run_timestamp=c["TASK_ID"],
        queue_capacity=opts["queue_capacity"],
    )
    ctx["gpu_state"] = processor.prepare_runtime(source, opts)
    return opts


def _run_options(options: dict | None) -> dict:
    defaults = dict(
        raw_gpu=RAW_GPU,
        post_gpu=POST_GPU,
        reuse_buffers=REUSE_BUFFERS,
        pipeline=PIPELINE,
        pinned=PINNED,
        decode_threads=DECODE_THREADS,
        write_threads=WRITE_THREADS,
        zstd_level=ZSTD_LEVEL,
        torch_threads=TORCH_THREADS,
        queue_capacity=QUEUE_CAPACITY,
    )
    return defaults | (options or {})


def _prepare_startup(config: dict, diagnostics: dict | None) -> tuple:
    path = Path(config["MODEL_PATH"])
    package, _files = _package_digest(path)
    config["RUN_NAMESPACE"] = (
        f"{config['TASK_ID']}/{package}/startup/"
        f"{config.get('_RUN_ID', 'direct')}"
    )
    configure_logging(
        config["OUTPUT_ROOT"] / config["RUN_NAMESPACE"] / "log",
        options=diagnostics,
    )
    logger.info("Execution start; config=%s", config)
    logger.info(
        "Runtime: python=%s gdal=%s",
        python_version(),
        rasterio.__gdal_version__,
    )
    inputs = reader.prepare_inputs(
        path, config["INPUT_ROOT"], config["UTM_ZONES"], config["MODEL_GROUP"]
    )
    logger.info(
        "Range: supported years=%s UTM=%s group=%s",
        inputs["supported_years"],
        config["UTM_ZONES"],
        config["MODEL_GROUP"],
    )
    if not inputs["tiles"]:
        logger.warning("No input tiles found for supported years")
        return path, inputs, None, {}
    with diagnostic_stage("load", model_path=path):
        predictor, codes = processor.load_model(
            path, inputs["source_contract"]
        )
    return path, inputs, predictor, codes


def validate_startup(config: dict) -> tuple:
    """准备输入和模型，保留公开启动接口."""
    path, inputs, predictor, codes = _prepare_startup(config, None)
    return path, inputs["tiles"], predictor, codes


def run(
    config: dict,
    *,
    options: dict | None = None,
    diagnostics: dict | None = None,
) -> dict:
    """执行一次推理并返回落盘的运行报告."""
    started, c = time.monotonic(), dict(config)
    origin = os.environ.get("PREDICTOR_PROCESS_STARTED_MONOTONIC")
    report = dict(
        cold_clock_origin="external_process_start"
        if origin
        else "main_entry_excludes_python_imports",
        process_started_monotonic=float(origin or started),
        status="初始化",
        years=[],
        errors=[],
    )
    ctx = dict(
        report,
        task_dir=None,
        predictor=None,
        stage="startup",
        runtime_options=dict(options or {}),
        diagnostics=dict(diagnostics or {}),
    )
    try:
        _start_run(c, ctx, report, started)
    except BaseException as exc:
        if ctx["stage"] != "complete":
            report["status"] = "中断"
            report["errors"].append(dict(stage=ctx["stage"], error=str(exc)))
        logger.exception("Prediction failed")
        raise
    finally:
        _finish_run(c, ctx, report, started, primary=sys.exc_info()[1])
    return report


def _finish_run(
    c: dict, ctx: dict, report: dict, started: float, *, primary: Any
):
    task = ctx["task_dir"]
    key = "first_process_to_publication_seconds"
    report.update({key: ctx[key]} if key in ctx else {})
    with contextlib.suppress(Exception):
        ctx["predictor"].unpersist()
    ctx.clear()
    with contextlib.suppress(Exception):
        torch = sys.modules.get("torch")
        if torch and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    report["total_process_clock_origin"] = "main_entry_excludes_python_imports"
    report["total_process_seconds"] = time.monotonic() - started
    namespace = c.get("RUN_NAMESPACE", c["TASK_ID"])
    state = c["OUTPUT_ROOT"] / namespace / ".state/run_summary.json"
    actions = (
        [
            (save_state, (state, report, task)),
            (cleanup_task_directory, (task, task.parent.parent)),
        ]
        if task
        else []
    )
    errors = [
        _cleanup(action, *args, catch=BaseException)
        for action, args in [*actions, (close_logging, ())]
    ]
    for error in errors:
        if primary is None and error is not None:
            raise error


def main() -> None:
    """使用脚本指定的部署目录和模块配置执行推理."""
    model = Path(os.environ["MAPPING_PREDICT_MODEL_PATH"])
    run(default_config() | {"MODEL_PATH": model})


if __name__ == "__main__":
    main()
