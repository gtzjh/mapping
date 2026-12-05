"""按年份处理 HDD 栅格, 身份恢复、窗口推理、原子发布和阶段计时."""

import argparse
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
from functools import partial
from hashlib import file_digest
from hashlib import sha256
from importlib.metadata import version
import json
import logging
from pathlib import Path
from platform import python_version
from queue import Queue
import re
import shutil
import sys
from threading import Event
import time
from typing import TypeVar

import numpy as np
import rasterio
from rasterio.io import DatasetReaderBase
from rasterio.io import DatasetWriterBase
from rasterio.windows import Window
import torch

from predictor import close_logging
from predictor import configure_logging
from predictor import diagnostic_stage
from predictor import logger as stage_log
from predictor import processor
from predictor import reader
from predictor import take
from predictor import writer
from predictor.processor import is_unrecoverable_cuda_error as fatal_cuda
from predictor.processor import prepare_prediction
from predictor.reader import read_windows
from predictor.reader import validate_source
from predictor.writer import build_dataset_tags

log_cuda_memory = processor.log_cuda_memory
process_window = processor.process_window
build_output_profile = writer.build_output_profile
logger = logging.getLogger(__name__)
RAW_GPU = POST_GPU = PIPELINE = PINNED = True
REUSE_BUFFERS, TORCH_THREADS, QUEUE_CAPACITY = False, 4, 2
DECODE_THREADS, WRITE_THREADS, ZSTD_LEVEL = 2, 1, 1
T = TypeVar("T")
FIRST_PUBLISHED = "first_published_monotonic"
_WINDOW_BEGIN = "Window begin: index=%s geometry=%s"
_WINDOW_SUMMARY = "Window summary: index=%s wall_s=%.6f metrics=%s"
LOCAL_TIMEZONE = dt.timezone(dt.timedelta(hours=8))
MAX_RECORDED_WINDOWS = 1024
RUN_CLOCK_ORIGIN = "pipeline_run_entry_excludes_python_imports"
_TRANSFER_COMPLETE = (
    "GPU transfer complete: source_relative=%s window_index=%s "
    "stage=%s clock=cuda_event device_ms=%.6f"
)

INPUT_ROOT = Path("LargeImages/masked")
OUTPUT_ROOT = Path("LargeImages/predictions")
TARGET_LEVEL, MODEL_GROUP, UTM_ZONES = "genus", "tree", ()
READ_WINDOW_SIZE = 1024
PREDICTION_BATCH_SIZE = 262144
PERSIST_MAX_MEMORY = 0.4
BASE_SEED = 42


def default_config() -> dict:
    """返回不包含模型路径的模块级推理配置."""
    return {
        "INPUT_ROOT": INPUT_ROOT,
        "OUTPUT_ROOT": OUTPUT_ROOT,
        "TARGET_LEVEL": TARGET_LEVEL,
        "MODEL_GROUP": MODEL_GROUP,
        "UTM_ZONES": UTM_ZONES,
        "READ_WINDOW_SIZE": READ_WINDOW_SIZE,
        "PREDICTION_BATCH_SIZE": PREDICTION_BATCH_SIZE,
        "PERSIST_MAX_MEMORY": PERSIST_MAX_MEMORY,
        "BASE_SEED": BASE_SEED,
    }


def _hash_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _json_digest(value: dict) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode()).hexdigest()


def build_model_identity(model_path: Path, context: dict) -> dict:
    """按部署内容及影响数值的配置形成互相隔离的输出身份."""
    files = {
        item.relative_to(model_path).as_posix(): _hash_file(item)
        for item in sorted(model_path.rglob("*"))
        if item.is_file()
    }
    package = _json_digest(files)
    keys = [
        "source_contract",
        "target_lulc",
        "window_size",
        "batch_size",
        "base_seed",
        "seed_protocol",
        "class_codes",
    ]
    settings: dict = {key: context.get(key) for key in keys}
    settings["labels"] = list(context["class_codes"])
    settings["encoding"] = {"dtype": "int16", "nodata": -32768, "scale": 10000}
    options = context.get("options") or {}
    settings["backend"] = {
        key: options.get(key, False) for key in ("raw_gpu", "post_gpu")
    }
    settings["torch"] = {
        "threads": torch.get_num_threads(),
        "tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "matmul_precision": torch.get_float32_matmul_precision(),
    }
    versions = {"python": python_version()}
    settings["versions"] = versions

    def add_version(name: str) -> None:
        versions[name] = version(name)

    def add_gpu() -> None:
        settings["gpu"] = {
            "name": torch.cuda.get_device_name(),
            "cuda": torch.version.cuda,
            "capability": torch.cuda.get_device_capability(),
        }

    for name in ("autogluon.tabular", "torch", "numpy", "pandas", "rasterio"):
        _optional_operation(partial(add_version, name), stop_on_cuda=False)
    if torch.cuda.is_available():
        _optional_operation(add_gpu, stop_on_cuda=False)
    settings["implementation"] = {
        item.name: _hash_file(item)
        for item in sorted(Path(__file__).parent.glob("*.py"))
    }
    inference_id = _json_digest({"package_id": package, "settings": settings})
    return {
        "package_id": package,
        "inference_id": inference_id,
        "source_files_sha256": files,
        "settings": json.loads(json.dumps(settings)),
    }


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
            source, ms = workers.get("source_relative"), seconds * 1000
            logger.info(_TRANSFER_COMPLETE, source, index, stage, ms)
        else:
            pending.append((stage, index, begin, end))
    workers["cuda_events"][:] = pending


def source_identity(tile: Path, input_root: Path) -> dict:
    """返回源文件的相对路径、大小和修改时间."""
    st, path = tile.stat(), tile.relative_to(input_root).as_posix()
    return {"path": path, "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _quiet(action: Callable[[], object]) -> bool:
    handling_failure = sys.exc_info()[1] is not None
    try:
        action()
    except BaseException as error:
        if isinstance(error, Exception) or handling_failure:
            return False
        raise
    return True


def _attempt(
    action: Callable[[], object], errors: list[BaseException] | None
) -> None:
    """执行必要动作并按调用方策略传播或收集清理错误."""
    try:
        action()
    except BaseException as error:
        if errors is not None:
            errors.append(error)
            _quiet(partial(logger.exception, "Cleanup failed: %s", action))
            return
        raise


def _unlink_temporary(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        _quiet(partial(logger.exception, "Cleanup failed: unlink(%s)", path))


def save_state(path: Path, value: object, task_dir: Path) -> None:
    """通过任务目录中的临时文件原子保存状态."""
    for folder in (path.parent, task_dir):
        folder.mkdir(parents=True, exist_ok=True)
    tmp = task_dir / f"{path.parent.name}-{path.name}.tmp"
    try:
        snapshot = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
        tmp.write_text(snapshot, encoding="utf-8")
        tmp.replace(path)
    finally:
        _unlink_temporary(tmp)


def _save_record(
    path: Path, value: dict, task: Path, primary: BaseException | None
) -> None:
    errors: list[BaseException] = []
    write = partial(save_state, path, value, task)
    _attempt(write, None if primary is None else errors)
    selected = processor.select_failure(primary, errors)
    if selected is not None and selected is not primary:
        raise selected


def _annual(
    report: dict,
    c: dict,
    path: Path,
    clock: str,
    work: Callable[[float], None],
) -> dict:
    started, failure = time.monotonic(), None
    try:
        work(started)
        report["status"] = "完成但有错误" if report["errors"] else "完成"
    except BaseException as error:
        failure = error
        report["status"] = "中断"
        if "year" in report:
            report["error"] = str(error)
        raise
    finally:
        report[clock] = time.monotonic() - started
        _save_record(path, report, c["task_dir"], failure)
    return report


def run_year(
    year: int, tiles: list[Path], context: dict, state_dir: Path
) -> dict:
    """按年度恢复并处理瓦片并保存年度摘要."""
    r: dict = {"year": year, "status": "运行中", "files": [], "errors": []}
    r["counts"] = dict.fromkeys(("written", "empty", "resumed", "failed"), 0)
    context["active_year_summary"] = r

    def process(start: float) -> None:
        path = state_dir / "completion.json"
        saved = json.loads(path.read_text("utf-8")) if path.exists() else {}
        r["queue_enqueued_monotonic"] = time.monotonic()
        for tile in sorted(tiles):
            _record_tile(tile, context, saved, path, r, start)

    return _annual(
        r, context, state_dir / "summary.json", "year_total_seconds", process
    )


def _record_tile(
    tile: Path, c: dict, saved: dict, path: Path, report: dict, start: float
) -> None:
    began, queued = time.monotonic(), report["queue_enqueued_monotonic"]
    output = relative_output_path(
        tile, c["input_root"], c["output_root"], c["run_timestamp"]
    )
    source = str(tile)
    rec: dict = {
        "source": source,
        "output": str(output),
        "input_identity": None,
        "processing_started_monotonic": began,
        "valid_pixels": 0,
        "model_identity": c["model_identity"],
        "queue_enqueued_monotonic": queued,
        "queue_wait_seconds": began - queued,
    }

    def outcome() -> tuple[str, str | None]:
        identity = rec["input_identity"] = source_identity(
            tile, c["input_root"]
        )
        previous = saved.get(source) or {}
        if completion_matches(previous, identity, c["model_identity"], output):
            return "resumed", None
        settings = dict(c, overwrite=True)
        result = process_tile_with_record(tile, output, settings, record=rec)
        if result == ("skipped", "no valid target pixels"):
            return "empty", result[1]
        return result

    def publish(failure: BaseException | None) -> None:
        status = rec["status"]
        if status == "resumed":
            report["counts"][status] += 1
            report["files"].append({"source": source, "status": status})
            return
        rec["processing_until_return_seconds"] = time.monotonic() - began
        report["counts"][status] += 1
        saved[source] = rec
        report["files"].append(rec)
        if status == "failed":
            report["errors"].append({"source": source, "error": rec["error"]})
        if status == "written" and FIRST_PUBLISHED not in c:
            c[FIRST_PUBLISHED] = published = rec["published_monotonic"]
            c["first_process_to_publication_seconds"] = published - c.get(
                "process_started_monotonic", start
            )
        _save_record(path, saved, c["task_dir"], failure)

    failure = None
    try:
        rec["status"], rec["error"] = outcome()
    except BaseException as error:
        _quiet(partial(logger.exception, "Tile failed: %s", tile))
        rec.update(status="failed", error=str(error))
        if not processor.stops_inference(error):
            return
        failure = error
        raise
    finally:
        publish(failure)


def run_years(tiles: list[Path], context: dict, state_dir: Path) -> dict:
    """按年份处理影像并汇总可恢复错误."""
    r = context.get("run_report", {"years": [], "errors": []})
    r["status"] = "运行中"

    def process(_start: float) -> None:
        groups: dict[int, list[Path]] = {}
        for tile in tiles:
            year = int(tile.relative_to(context["input_root"]).parts[0])
            groups.setdefault(year, []).append(tile)
        for year, paths in sorted(groups.items()):
            _record_year(year, paths, context, state_dir / str(year), r)

    return _annual(
        r,
        context,
        state_dir / "run_summary.json",
        "years_total_seconds",
        process,
    )


def _record_year(
    year: int, tiles: list[Path], c: dict, path: Path, r: dict
) -> None:
    try:
        result = run_year(year, tiles, c, path)
    except BaseException as error:
        active = c.get("active_year_summary")
        if active and active["year"] == year:
            r["years"].append(active)
        r["errors"].append({"year": year, "error": str(error)})
        if not processor.stops_inference(error):
            return
        raise
    r["years"].append(result)
    if result["errors"]:
        r["errors"].append({"year": year, "errors": result["errors"]})


def _runtime_args() -> dict:
    """解析必填部署目录、JSON 年份组和可选最终任务目录."""
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument(
        "--model-dir", dest="MODEL_PATH", type=Path, required=True
    )
    parser.add_argument("--year", dest="YEAR", type=json.loads)
    parser.add_argument("--output-dir", dest="OUTPUT_DIR", type=Path)
    args = vars(parser.parse_args())
    years = args.pop("YEAR")
    return args | {"YEARS": set().union(*years) if years is not None else None}


def relative_output_path(
    tile_path: Path, input_root: Path, output_root: Path, run_timestamp: str
) -> Path:
    """按运行时间戳和源文件相对路径构造输出路径."""
    return output_root / run_timestamp / tile_path.relative_to(input_root)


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
    compute = w["compute_stream"]
    complete = compute.record_event() if compute is not None else None
    slot = w["held_output_slot"] = take(w["output_pool"], w["stop"])
    if slot is None or w["stop"].is_set():
        return None
    target = slot["tensor"][: data.numel()].reshape(data.shape)
    stream = w["d2h_stream"]
    with torch.cuda.stream(stream):
        stream.wait_event(complete)
        begin = stream.record_event(torch.cuda.Event(enable_timing=True))
        data.record_stream(stream)
        target.copy_(data, non_blocking=True)
        ready = stream.record_event(torch.cuda.Event(enable_timing=True))
        w["cuda_events"].append(("d2h", idx, begin, ready))
    return dict(payload, array=target.numpy(), slot=slot, ready_event=ready)


def _pipeline_workers(
    src: DatasetReaderBase, c: dict, r: dict
) -> tuple[dict, dict]:
    opts: dict = c.get("options") or {}
    default_capacity: int = opts.get("queue_capacity", QUEUE_CAPACITY)
    n = c.get("queue_capacity", default_capacity)
    w = dict(c, cuda_events=[], held_output_slot=None, held_input_slot=None)
    w["queue_capacity"] = n
    w.update({key: Queue(n) for key in ("read_queue", "write_queue")})
    w.update({key: Event() for key in ("stop", "read_done", "write_done")})
    w.update({key: c.get(key) for key in ("input_pool", "output_pool")})
    size = c["window_size"]
    expected = -(-src.width // size) * -(-src.height // size)
    w.update(count=0, valid=0, seconds=0.0, expected=expected)
    w["record_windows"] = bool(
        opts.get("record_windows") and expected <= MAX_RECORDED_WINDOWS
    )
    st, compute, h2d, d2h = c.get("gpu_state"), None, None, None
    if st is not None and (opts.get("raw_gpu") or opts.get("post_gpu")):
        d = w["device"] = torch.device(st["device"])
        compute = torch.cuda.current_stream(d) if d.type == "cuda" else None
    if pinned := bool(compute is not None and opts.get("pinned")):
        h2d = torch.cuda.Stream(device=d) if opts.get("raw_gpu") else None
        d2h = torch.cuda.Stream(device=d) if opts.get("post_gpu") else None
    w.update(h2d_stream=h2d, compute_stream=compute, d2h_stream=d2h)
    if pinned:
        _pinned_buffers(src, w)
    r.update(pipeline=True, queue_capacity=n, pinned_active=pinned)
    r.update({"compute_timeline": []} if w["record_windows"] else {})
    return w, dict(c, options=dict(opts, return_device=d2h is not None))


def _pinned_buffers(source: DatasetReaderBase, workers: dict) -> None:
    size = workers["window_size"]
    pixels = min(source.width, size) * min(source.height, size)
    source_format = workers["source_contract"]
    input_bands = source_format["feature_names"]
    output_type = workers["encoding_contract"]["dtype"]
    specs = (
        ("input_pool", input_bands, source_format["dtype"]),
        ("output_pool", workers["class_codes"], output_type),
    )
    for key, labels, dtype_name in specs:
        if workers[key] is not None or (
            key == "output_pool" and workers["d2h_stream"] is None
        ):
            continue
        capacity = workers.get("queue_capacity", QUEUE_CAPACITY)
        workers[key] = Queue(capacity)
        elements = (len(labels) + 1) * pixels
        dtype = getattr(torch, dtype_name)
        for index in range(capacity):
            tensor = torch.empty(elements, dtype=dtype, pin_memory=True)
            workers[key].put_nowait(
                {"slot": index, "tensor": tensor, "array": tensor.numpy()}
            )


def _pipeline_compute(item: dict, w: dict, ctx: dict, r: dict) -> dict:
    values = item["array"]
    h2d, compute = w["h2d_stream"], w["compute_stream"]
    start = time.monotonic()
    if h2d is not None:
        with torch.cuda.stream(h2d):
            begin = h2d.record_event(torch.cuda.Event(enable_timing=True))
            values = torch.as_tensor(values).to(w["device"], non_blocking=True)
            uploaded = h2d.record_event(torch.cuda.Event(enable_timing=True))
            w["cuda_events"].append(("h2d", item["index"], begin, uploaded))
        compute.wait_event(uploaded)
        values.record_stream(compute)
    with diagnostic_stage("process_window"):
        call = dict(ctx, window_index=item["index"])
        call["window_geometry"] = tuple(item["window"].flatten())
        result = processor.run_window(values, call)
    w["seconds"] += (end := time.monotonic()) - start
    w["count"] += 1
    w["valid"] += int(result["valid_pixels"])
    if w["record_windows"]:
        r["compute_timeline"].append(
            {
                "index": item["index"],
                "window": list(item["window"].flatten()),
                "compute_call_started_monotonic": start,
                "compute_call_returned_monotonic": end,
                "compute_call_seconds": end - start,
            }
        )
    if h2d is not None:
        uploaded.synchronize()
    if (slot := w.pop("held_input_slot", None)) is not None:
        w["input_pool"].put_nowait(slot)
    _drain_pipeline_events(w)
    return result


def _return_slots(
    w: dict, side: str, queue: Queue, errors: list[BaseException]
) -> None:
    pool = w[f"{side}_pool"]
    if (held := w.pop(f"held_{side}_slot", None)) is not None:
        _attempt(lambda: pool.put_nowait(held), errors)
    while not queue.empty():
        item = queue.get_nowait()
        if item is not None and (slot := item.get("slot")) is not None:
            _attempt(lambda: pool.put_nowait(slot), errors)


def _pipeline_cleanup(w: dict, r: dict, errors: list[BaseException]) -> None:
    streams = [w[k] for k in ("h2d_stream", "d2h_stream", "compute_stream")]
    device = w.get("gpu_state")
    if device is not None:
        streams.append(device.get("feature_stream"))
    previous_errors = len(errors)
    for stream in streams:
        if stream is not None:
            _attempt(stream.synchronize, errors)
    synchronized = len(errors) == previous_errors
    _return_slots(w, "input", w["read_queue"], errors)
    _return_slots(w, "output", w["write_queue"], errors)
    r.update(
        valid_pixels=w["valid"],
        pipeline_compute_windows=w["count"],
        pipeline_compute_call_seconds=w["seconds"],
        pipeline_timing_note="含CPU时间;阶段可重叠,总和非发布耗时。",
    )
    keys = ("read_windows", "write_windows", "read_seconds", "write_seconds")
    r.update({f"pipeline_{k}": w.get(k, 0) for k in keys})
    if synchronized:
        _attempt(partial(_drain_pipeline_events, w), errors)
        if device is not None and device.get("events"):
            _attempt(partial(processor.drain_device_events, device), errors)
    r["stage_metrics"] = w.get("stage_metrics", {})
    r["cuda_timing_summary"] = w.get("cuda_timing_summary", {})


def run_window_pipeline(
    source: DatasetReaderBase,
    output: DatasetWriterBase,
    context: dict,
    record: dict,
) -> dict:
    """流水执行读取、计算和写出并回收缓冲区."""
    w, ctx = _pipeline_workers(source, context, record)
    tasks: list[Future[None]] = []

    def finish(primary: BaseException | None) -> BaseException | None:
        w["stop"].set()
        cleanup: list[BaseException] = []
        _attempt(
            partial(pool.shutdown, wait=True, cancel_futures=True), cleanup
        )
        results: list[BaseException] = []
        for task in tasks:
            if not task.cancelled():
                _attempt(task.result, results)
        error_keys = ("reader_error", "write_error")
        workers = [w[k] for k in error_keys if w.get(k) is not None]
        _pipeline_cleanup(w, record, cleanup)
        reported = workers + results
        first = primary
        if primary is None or any(primary is error for error in results):
            first = next(iter(reported), None)
        chosen = processor.select_failure(first, reported + cleanup)
        if chosen is not None and (
            processor.stops_inference(chosen)
            or all(chosen is not e for e in workers)
        ):
            if chosen is not primary:
                raise chosen
            return chosen
        return None

    pool = ThreadPoolExecutor(2, thread_name_prefix="predictor-window")
    try:
        for work, dataset in (
            (reader.feed_windows, source),
            (writer.consume_windows, output),
        ):
            tasks.append(pool.submit(work, dataset, w))
        _compute_windows(w, ctx, record, tasks[-1])
    except BaseException as exc:
        if finish(exc) is None:
            return _pipeline_result(w)
        raise
    finish(None)
    return _pipeline_result(w)


def _compute_windows(
    w: dict, context: dict, record: dict, writing: Future[None]
) -> None:
    stop = w["stop"]
    enqueue = partial(
        processor.put_with_future, w["write_queue"], stop=stop, future=writing
    )
    queue, done = w["read_queue"], w["read_done"]
    while (
        item := processor.take_until_drained(queue, stop, done)
    ) is not None:
        w["held_input_slot"] = item.get("slot")
        if stop.is_set():
            break
        result = _pipeline_compute(item, w, context, record)
        payload = stage_pipeline_output(result, item, w)
        if payload is None or not enqueue(payload):
            break
        w["held_output_slot"] = None
    if not stop.is_set() and enqueue(None) and not writing.cancelled():
        writing.exception()


def _pipeline_result(w: dict) -> dict:
    stage, error = "read", w.get("reader_error")
    if error is None:
        stage, error = "write", w.get("write_error")
    counts = (w["count"], w.get("read_windows"), w.get("write_windows"))
    if error is None and any(n != w["expected"] for n in counts):
        error = RuntimeError("窗口读取、计算、写出数不一致")
    failed = stage if error is not None else None
    return {"valid_pixels": w["valid"], "error": error, "failed_stage": failed}


def _file_operation(
    stage: str, path: object, resource: str | None, operation: Callable[[], T]
) -> tuple[T, float]:
    key = "model_path" if stage == "load" else "path"
    started = time.perf_counter()
    logged = _quiet(
        lambda: stage_log.info(
            "Stage begin: %s %s",
            stage,
            {key: path}
            if resource is None
            else {"resource": resource, "path": path},
        )
    )
    owned = processor.begin_diagnostic_timer(logged)
    status = "failed"
    try:
        result = operation()
        status = "end"
    finally:
        seconds = processor.finish_diagnostic_timer(owned, started)
        _quiet(
            lambda: stage_log.info(
                "Stage %s: %s elapsed=%.6fs %s",
                status,
                stage,
                seconds,
                {key: path}
                if resource is None
                else {"resource": resource, "path": path},
            )
        )
    return result, seconds


def _close(
    resource: str, dataset: DatasetReaderBase | DatasetWriterBase
) -> float:
    path = getattr(dataset, "name", resource)

    def close_resource() -> None:
        dataset.close()

    return _file_operation("close", path, resource, close_resource)[1]


def _serial_window(
    src: DatasetReaderBase,
    out: DatasetWriterBase,
    c: dict,
    r: dict,
    *,
    item: tuple[int, Window],
) -> None:
    index, window = item
    tick = time.perf_counter()
    geometry = tuple(window.flatten())
    _quiet(partial(logger.info, _WINDOW_BEGIN, index, geometry))
    c.update(window_index=index, window_geometry=geometry)
    c["stage"] = "read"
    with diagnostic_stage("read") as read:
        values = reader.read_window(src, window)
    with diagnostic_stage("lulc_validation") as lulc:
        bands = len(c["source_contract"]["feature_names"])
        reader.validate_lulc(values[bands])
    c["stage"], begin = None, time.perf_counter()
    with diagnostic_stage("process_window"):
        result = processor.run_window(values, c)
    duration = time.perf_counter() - begin
    r["valid_pixels"] += int(result["valid_pixels"])
    metrics = result.get("metrics", {})
    processor.merge_stage_metrics(r.setdefault("stage_metrics", {}), metrics)
    c["stage"] = "write"
    with diagnostic_stage("write") as write:
        writer.write_window(out, result["encoded"], window)
    c["stage"] = None
    elapsed = time.perf_counter() - tick
    summary = {
        "read": read["seconds"],
        "lulc": lulc["seconds"],
        "compute": duration,
        "write": write["seconds"],
        "stages": metrics,
    }
    _quiet(partial(logger.info, _WINDOW_SUMMARY, index, elapsed, summary))


def _execute_tile(
    tile: Path, dest: Path, c: dict, handles: list, *, r: dict
) -> tuple[str, str | BaseException | None]:
    c["source_relative"] = tile.relative_to(c["input_root"]).as_posix()
    opts, tmp = c["options"] or {}, dest.with_suffix(".tmp.tif")
    kw = {}
    if "decode_threads" in opts:
        kw["NUM_THREADS"] = str(opts["decode_threads"])

    def open_source() -> DatasetReaderBase:
        source = rasterio.open(tile, **kw)
        handles.append(("source", source))
        return source

    src, _ = _file_operation("open", tile, None, open_source)
    _quiet(partial(logger.info, "Tile profile: %s", src.profile))
    validate_source(src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out = _open_output(tmp, src, c, handles)
    c["stage"] = None
    if opts.get("pipeline"):
        result = run_window_pipeline(src, out, c, r)
        r["valid_pixels"] = result["valid_pixels"]
        if (failure := result["error"]) is not None:
            return "failed", failure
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

    def publish() -> None:
        tmp.replace(dest)
        published = r["published_monotonic"] = time.monotonic()
        r.update(status="written", error=None)
        r["processing_to_publication_seconds"] = (
            published - r["processing_started_monotonic"]
        )

    _, r["publish_seconds"] = _file_operation("publish", dest, None, publish)
    return "written", None


def _open_output(
    path: Path, source: DatasetReaderBase, c: dict, handles: list
) -> DatasetWriterBase:
    metadata = {"dataset_tags": c["dataset_tags"]}

    def create() -> tuple[DatasetWriterBase, dict]:
        codes = c["class_codes"]
        plan = writer.prepare_output(source.profile, codes, metadata)
        if options := c["options"]:
            writer.set_output_write_options(
                plan["profile"],
                zstd_level=options.get("zstd_level", 9),
                write_threads=options.get("write_threads", 1),
            )
        c["encoding_contract"] = dict(plan["encoding_contract"])
        output = rasterio.open(path, "w", **plan["profile"])
        handles.append(("output", output))
        return output, plan

    (output, plan), _ = _file_operation("output_open", path, None, create)
    writer.configure_output(
        output, c["class_codes"], plan["dataset_tags"], c["source_relative"]
    )
    return output


def _finish_tile(
    dest: Path, handles: list, record: dict, primary: BaseException | None
) -> None:
    elapsed = time.monotonic() - record["processing_started_monotonic"]
    record.update(
        wall_total_seconds=elapsed,
        rows_per_second=record["valid_pixels"] / elapsed if elapsed else 0.0,
    )
    message = "Tile summary: overlapping stages are not additive; %s"
    summary = partial(logger.info, message, record)
    errors: list[BaseException] = []
    _attempt(partial(_quiet, summary), errors)
    if primary is not None:
        errors.clear()
    for _, dataset in reversed(handles):
        _attempt(partial(_close, "cleanup", dataset), errors)
    _attempt(partial(_unlink_temporary, dest.with_suffix(".tmp.tif")), errors)
    selected = processor.select_failure(primary, errors)
    if selected is not None and selected is not primary:
        record.update(status="failed", error=str(selected))
        raise selected


def process_tile(
    tile_path: Path, output_path: Path, context: dict
) -> tuple[str, str | None]:
    """处理一幅影像并返回状态和原因."""
    return process_tile_with_record(tile_path, output_path, context, record={})


def process_tile_with_record(
    tile_path: Path, output_path: Path, context: dict, *, record: dict
) -> tuple[str, str | None]:
    """在调用者的记录中保存读取、发布和失败信息."""
    tile, dest, r = tile_path, output_path, record
    c = dict.fromkeys(("predict_proba_fn", "gpu_state", "options")) | context
    r.update(source=str(tile), output=str(dest), valid_pixels=0)
    r.setdefault("processing_started_monotonic", time.monotonic())
    _quiet(lambda: logger.info("Tile begin: input=%s output=%s", tile, dest))
    if not c["overwrite"] and dest.exists():
        r.update(status="skipped", error="output already exists")
        return "skipped", r["error"]
    handles: list[tuple[str, DatasetReaderBase | DatasetWriterBase]] = []
    c["stage"] = "initialize"
    primary = None
    try:
        if r.get("input_identity") is None:
            r["input_identity"] = source_identity(tile, c["input_root"])
        status, detail = _execute_tile(tile, dest, c, handles, r=r)
    except BaseException as error:
        primary = error
        r.update(status="failed", error=str(error))
        if c["stage"] and not processor.stops_inference(error):
            message = "Could not %s tile %s"
            _quiet(partial(logger.exception, message, c["stage"], tile))
            return "failed", str(error)
        raise
    else:
        if isinstance(detail, BaseException):
            primary = detail
            r.update(status=status, error=str(detail))
            if processor.stops_inference(detail):
                raise detail
            return status, str(detail)
        return status, detail
    finally:
        _finish_tile(dest, handles, r, primary)


def cleanup_task_directory(task_dir: Path, project_root: Path) -> None:
    """仅清理本次任务拥有的临时目录."""
    target, root = task_dir.resolve(), (project_root / ".tmp").resolve()
    owned = target.name.startswith("predictor-") or re.fullmatch(
        r"\d{8}-\d{6}-predictor-\d{6}(?:-\d+)?", target.name
    )
    if target.parent != root or not owned:
        message = f"拒绝清理不属于本次任务的目录:{target}"
        raise RuntimeError(message)
    shutil.rmtree(target)
    if target.exists():
        message = f"任务临时目录仍存在:{target}"
        raise OSError(message)
    logger.info("Removed owned temporary directory: %s", target)


def _task_directory() -> Path:
    stamp = dt.datetime.now(LOCAL_TIMEZONE)
    name = stamp.strftime("%Y%m%d-%H%M%S-predictor-%f")
    base = Path.cwd().resolve() / ".tmp" / name
    task, serial = base, 2
    while task.exists():
        task = base.with_name(f"{base.name}-{serial}")
        serial += 1
    task.mkdir(parents=True)
    return task


def _start_run(c: dict, ctx: dict, r: dict, started: float) -> None:
    """准备本次运行及其输入、模型和年度任务."""
    task = _task_directory()
    ctx["task_dir"], r["temporary_directory"] = task, str(task)
    path, inputs, ctx["predictor"], codes = _prepare_startup(
        c, log_config=True
    )
    tiles = inputs["tiles"]
    if not tiles:
        r.update(status="完成", no_input_tiles=True)
        logger.info("Prediction completed successfully; no input tiles")
        return
    ctx["run_report"] = r
    _setup_model(c, ctx, path, inputs, codes)
    ctx["stage"], tick = "model_identity", time.monotonic()
    identity = build_model_identity(path, ctx)
    r["model_identity"] = ctx["model_identity"] = identity
    tags = {key: identity[key] for key in ("package_id", "inference_id")}
    ctx["dataset_tags"].update(tags)
    r.update(
        model_identity_seconds=time.monotonic() - tick,
        options=ctx["options"].copy(),
        initialization_seconds=time.monotonic() - started,
    )
    ctx["stage"] = "year_loop"
    with rasterio.Env():
        run_years(tiles, ctx, c["OUTPUT_ROOT"] / ".state")
    ctx["stage"] = "complete"
    if r["errors"]:
        message = f"年度处理存在错误:{r['errors']}"
        raise RuntimeError(message)
    logger.info("Prediction completed successfully")


def _setup_model(
    c: dict, ctx: dict, path: Path, inputs: dict, codes: dict
) -> None:
    tags = build_dataset_tags(codes, path, c["TARGET_LEVEL"], c["MODEL_GROUP"])
    ctx["stage"] = "model_preparation"
    source = inputs["source_contract"]
    model = ctx["predictor"]
    residency = prepare_prediction(
        model, c, tags, codes, source_contract=source
    )
    ctx.update(residency)
    opts = _run_options(c)
    torch.set_num_threads(opts["torch_threads"])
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
        run_timestamp="",
        queue_capacity=opts["queue_capacity"],
    )
    ctx["gpu_state"] = processor.prepare_runtime(source, opts)


def _run_options(config: dict) -> dict:
    options = {
        "raw_gpu": config.get("RAW_GPU", RAW_GPU),
        "post_gpu": config.get("POST_GPU", POST_GPU),
        "reuse_buffers": config.get("REUSE_BUFFERS", REUSE_BUFFERS),
        "pipeline": config.get("PIPELINE", PIPELINE),
        "pinned": config.get("PINNED", PINNED),
        "decode_threads": config.get("DECODE_THREADS", DECODE_THREADS),
        "write_threads": config.get("WRITE_THREADS", WRITE_THREADS),
        "zstd_level": config.get("ZSTD_LEVEL", ZSTD_LEVEL),
        "torch_threads": config.get("TORCH_THREADS", TORCH_THREADS),
        "queue_capacity": config.get("QUEUE_CAPACITY", QUEUE_CAPACITY),
    }
    for key in ("DEVICE", "RECORD_WINDOWS", "RETURN_DEVICE"):
        if key in config:
            options[key.lower()] = config[key]
    return options


def _load_for_startup(
    model_path: Path, source_contract: dict
) -> tuple[processor.TabularPredictor, dict[str, int]]:
    return _file_operation(
        "load",
        model_path,
        None,
        lambda: processor.load_model(model_path, source_contract),
    )[0]


def _prepare_startup(config: dict, *, log_config: bool) -> tuple:
    path = Path(config["MODEL_PATH"])
    settings = config if log_config else {}
    configure_logging(
        config["OUTPUT_ROOT"] / "log",
        log_level=settings.get("LOG_LEVEL", processor.LOG_LEVEL),
        cuda_synchronize=settings.get(
            "CUDA_SYNCHRONIZE", processor.CUDA_SYNCHRONIZE
        ),
        traceback_delay_seconds=settings.get(
            "TRACEBACK_DELAY_SECONDS", processor.TRACEBACK_DELAY_SECONDS
        ),
    )
    logger.info("Execution start; config=%s", config)
    runtime = python_version()
    logger.info(
        "Runtime: python=%s gdal=%s", runtime, rasterio.__gdal_version__
    )
    root = config["INPUT_ROOT"]
    zones, group = config["UTM_ZONES"], config["MODEL_GROUP"]
    inputs = reader.prepare_inputs(path, root, zones, group)
    if (years := config.get("YEARS")) is not None:
        inputs["tiles"] = [
            tile
            for tile in inputs["tiles"]
            if int(tile.relative_to(root).parts[0]) in years
        ]
    logger.info(
        "Range: supported years=%s requested years=%s UTM=%s group=%s",
        inputs["supported_years"],
        years,
        zones,
        group,
    )
    if not inputs["tiles"]:
        logger.warning("No input tiles found for supported years")
        return path, inputs, None, {}
    return path, inputs, *_load_for_startup(path, inputs["source_contract"])


def validate_startup(config: dict) -> tuple:
    """通过公开启动接口准备输入和模型."""
    path, inputs, predictor, codes = _prepare_startup(config, log_config=False)
    return path, inputs["tiles"], predictor, codes


def run(config: dict) -> dict:
    """从本函数入口开始计时并执行推理."""
    started, c = time.monotonic(), dict(config)
    c["TASK_ID"] = dt.datetime.now(LOCAL_TIMEZONE).strftime("%Y%m%d-%H%M%S-%f")
    c["OUTPUT_ROOT"] = Path(
        c.get("OUTPUT_DIR") or Path(c["OUTPUT_ROOT"]) / c["TASK_ID"]
    )
    c["OUTPUT_ROOT"].mkdir(parents=True, exist_ok=False)
    report: dict = {
        "task_id": c["TASK_ID"],
        "output_directory": str(c["OUTPUT_ROOT"]),
        "cold_clock_origin": RUN_CLOCK_ORIGIN,
        "process_started_monotonic": started,
        "status": "初始化",
        "years": [],
        "errors": [],
    }
    ctx = dict(report, task_dir=None, predictor=None, stage="startup")
    failure = None
    try:
        _start_run(c, ctx, report, started)
    except BaseException as exc:
        failure = exc
        if ctx["stage"] != "complete":
            report["status"] = "中断"
            report["errors"].append({"stage": ctx["stage"], "error": str(exc)})
        _quiet(lambda: logger.exception("Prediction failed"))
        raise
    finally:
        _finish_run(c, ctx, report, started, primary=failure)
    return report


def _empty_cuda_cache() -> None:
    loaded = sys.modules.get("torch")
    if loaded and loaded.cuda.is_initialized():
        loaded.cuda.empty_cache()


def _optional_operation(
    action: Callable[[], object], *, stop_on_cuda: bool
) -> None:
    try:
        action()
    except Exception as error:
        if not stop_on_cuda or not fatal_cuda(error):
            return
        raise


def _finish_run(
    c: dict,
    ctx: dict,
    report: dict,
    started: float,
    *,
    primary: BaseException | None,
) -> None:
    task = ctx["task_dir"]
    key = "first_process_to_publication_seconds"
    if key in ctx:
        report[key] = ctx[key]
    errors: list[BaseException] = []

    def unpersist() -> None:
        if ctx["predictor"] is not None:
            ctx["predictor"].unpersist()

    release = partial(_optional_operation, stop_on_cuda=True)
    _attempt(partial(release, unpersist), errors)
    ctx.clear()
    _attempt(partial(release, _empty_cuda_cache), errors)
    report["total_process_clock_origin"] = RUN_CLOCK_ORIGIN
    report["total_process_seconds"] = time.monotonic() - started
    state = c["OUTPUT_ROOT"] / ".state/run_summary.json"
    if task:
        _attempt(partial(save_state, state, report, task), errors)
        _attempt(
            partial(cleanup_task_directory, task, task.parent.parent), errors
        )
    _attempt(close_logging, errors)
    selected = processor.select_failure(primary, errors)
    if selected is not None and selected is not primary:
        raise selected


def main() -> None:
    """使用脚本指定的部署目录和模块配置执行推理."""
    run(default_config() | _runtime_args())


if __name__ == "__main__":
    main()
