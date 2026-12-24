"""并行配置、固定设备槽位及常驻推理进程通信."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from dataclasses import field
from functools import partial
from hashlib import file_digest
from hashlib import sha256
from importlib.metadata import version
from itertools import islice
import json
import logging
from operator import itemgetter
from pathlib import Path
from platform import python_version
from queue import Empty
from queue import Queue
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
from threading import Thread
import time
from typing import IO, TextIO

import torch

from predictor import device as device_utils
from predictor import outputs
from predictor import processor

logger = logging.getLogger(__name__)
STOP_TIMEOUT = 5
EXIT_EVENT_TIMEOUT = 1.0


@dataclass
class _Worker:
    slot: tuple[int, str, int]
    process: subprocess.Popen[str]
    readers: list[Thread] = field(default_factory=list)

    @property
    def metadata(self) -> dict:
        """记录工作进程的逻辑设备、卡 UUID、槽位及 PID."""
        device, uuid, job = self.slot
        return {
            "device": device,
            "uuid": uuid,
            "job": job,
            "pid": self.process.pid,
        }

    @property
    def label(self) -> str:
        """构造统一日志前缀."""
        device, uuid, job = self.slot
        return f"device={device} uuid={uuid} job={job} pid={self.process.pid}"


def validate_counts(n_devices: int, n_jobs: int) -> None:
    """设备数为 -1 或正整数, 每卡进程数为正整数."""
    if (
        not isinstance(n_devices, int)
        or isinstance(n_devices, bool)
        or (n_devices != -1 and n_devices < 1)
    ):
        message = "--n-devices must be -1 or a positive integer"
        raise ValueError(message)
    if not isinstance(n_jobs, int) or isinstance(n_jobs, bool) or n_jobs < 1:
        message = "--n-jobs must be a positive integer"
        raise ValueError(message)


def worker_slots(
    devices: list[tuple[int, str]], n_jobs: int, max_tiles: int
) -> list[tuple[int, str, int]]:
    """优先分配不同卡, 以单年最大图数限制实际槽位数量."""
    validate_counts(-1, n_jobs)
    if not devices or max_tiles == 0:
        return []
    slots = (
        (index, uuid, job) for job in range(n_jobs) for index, uuid in devices
    )
    return list(islice(slots, max_tiles))


def partition(tiles: list[Path], workers: int) -> list[list[Path]]:
    """排序后轮流分配 TIFF, 保留没有图的槽位对应的空分片."""
    if workers < 0 or (workers == 0 and tiles):
        message = "workers must be positive when tiles are present"
        raise ValueError(message)
    ordered = sorted(tiles)
    return [ordered[index::workers] for index in range(workers)]


def _decode_event(line: str) -> dict:
    try:
        event = json.loads(line)
    except ValueError as error:
        return {"event": "invalid", "error": str(error)}
    if not isinstance(event, dict):
        return {"event": "invalid", "error": "Expected JSON object"}
    return event


def _read_events(index: int, stream: TextIO, events: Queue) -> None:
    try:
        for line in stream:
            events.put((index, _decode_event(line)))
    except (OSError, ValueError) as error:
        events.put((index, {"event": "invalid", "error": str(error)}))
    finally:
        events.put((index, {"event": "eof"}))


def _read_log(index: int, stream: TextIO, label: str, events: Queue) -> None:
    try:
        for line in stream:
            logger.info("%s %s", label, line.rstrip("\r\n"))
    except (OSError, ValueError) as error:
        events.put((index, {"event": "invalid", "error": str(error)}))


def _launch(pool: dict, slot: tuple[int, str, int]) -> None:
    process = subprocess.Popen(
        [sys.executable, "-u", "-m", "predictor.worker", "--serve"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=device_utils.device_env(slot[1]),
    )
    worker = _Worker(slot, process)
    index = len(pool["workers"])
    pool["workers"].append(worker)
    pool["summary"]["workers"].append(worker.metadata)
    pool["summary"]["worker_count"] = len(pool["workers"])
    if process.stdout is None or process.stderr is None:
        message = f"Worker output pipes unavailable: {worker.label}"
        raise device_utils.WorkerFailure(message)
    events = pool["events"]
    for target, args in (
        (_read_events, (index, process.stdout, events)),
        (_read_log, (index, process.stderr, worker.label, events)),
    ):
        reader = Thread(target=target, args=args, daemon=True)
        reader.start()
        worker.readers.append(reader)


def _wire_value(value: object) -> str | list:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    message = f"Cannot serialize worker argument: {type(value).__name__}"
    raise TypeError(message)


def _write(worker: _Worker, command: dict) -> None:
    stream = worker.process.stdin
    if stream is None:
        message = "Worker command pipe unavailable"
        raise OSError(message)
    stream.write(
        json.dumps(command, ensure_ascii=False, default=_wire_value) + "\n"
    )
    stream.flush()


def _failure(
    pool: dict, index: int, reason: str
) -> device_utils.WorkerFailure:
    worker = pool["workers"][index]
    active = pool["active"].get(index, {})
    source = active.get("source")
    pool["failed"] = True
    pool.setdefault("failure", {"source": source, "worker": worker.metadata})
    return device_utils.WorkerFailure(
        f"{worker.label} source={source}: {reason}"
    )


def _send(pool: dict, index: int, command: dict) -> None:
    try:
        _write(pool["workers"][index], command)
    except (OSError, ValueError, TypeError) as error:
        code = pool["workers"][index].process.poll()
        reason = f"Command failed: {error} (exit code={code})"
        raise _failure(pool, index, reason) from error


def _exit_reason(worker: _Worker) -> str:
    code: int | None
    try:
        code = worker.process.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        code = worker.process.poll()
    return f"Unexpected worker EOF (exit code={code})"


def _validate_event(pool: dict, index: int, event: dict) -> None:
    kind = event.get("event")
    if kind == "fatal":
        reason = (
            f"Worker fatal stage={event.get('stage')}: {event.get('error')}"
        )
        raise _failure(pool, index, reason)
    if kind == "eof":
        raise _failure(pool, index, _exit_reason(pool["workers"][index]))
    if kind == "invalid":
        raise _failure(
            pool, index, f"Invalid worker event: {event.get('error')}"
        )


def _next_event(pool: dict) -> tuple[int, dict]:
    while (event := _timed_event(pool)) is None:
        continue
    return event


def _timed_event(pool: dict) -> tuple[int, dict] | None:
    event = _get_event(pool, 0.5)
    if event is not None:
        return event
    dead = _dead_worker(pool)
    if dead is None:
        return None
    # 退出状态可能先于 stdout 读线程收到已写出的 fatal 事件.
    event = _get_event(pool, EXIT_EVENT_TIMEOUT)
    if event is not None:
        return event
    code = pool["workers"][dead].process.returncode
    raise _failure(pool, dead, f"Unexpected worker exit code={code}")


def _get_event(pool: dict, timeout: float) -> tuple[int, dict] | None:
    try:
        index, event = pool["events"].get(timeout=timeout)
    except Empty:
        return None
    _validate_event(pool, index, event)
    return index, event


def _dead_worker(pool: dict) -> int | None:
    return next(
        (
            index
            for index, worker in enumerate(pool["workers"])
            if worker.process.poll() is not None
        ),
        None,
    )


def _queued_event(pool: dict) -> tuple[int, dict] | None:
    try:
        index, event = pool["events"].get_nowait()
    except Empty:
        if _dead_worker(pool) is not None:
            return _next_event(pool)
        return None
    _validate_event(pool, index, event)
    return index, event


def _check_idle(pool: dict) -> None:
    queued = _queued_event(pool)
    if queued is None:
        return
    index, event = queued
    raise _failure(
        pool, index, f"Unexpected worker event: {event.get('event')}"
    )


def _ready(pool: dict) -> None:
    ready: set[int] = set()
    for _ in pool["workers"]:
        index, event = _next_event(pool)
        worker = pool["workers"][index]
        if (
            event.get("event") != "ready"
            or index in ready
            or event.get("pid") != worker.process.pid
            or event.get("slot") != list(worker.slot)
        ):
            raise _failure(pool, index, "Invalid or duplicate ready event")
        identity, options = event.get("model_identity"), event.get("options")
        if not isinstance(identity, dict) or not isinstance(options, dict):
            raise _failure(pool, index, "Missing model identity or options")
        if not all(
            identity.get(key) for key in ("package_id", "inference_id")
        ):
            raise _failure(pool, index, "Missing model identity identifiers")
        if not ready:
            pool.update(model_identity=identity, options=options)
        elif (identity, options) != (pool["model_identity"], pool["options"]):
            raise _failure(
                pool, index, "Inconsistent model identity or options"
            )
        ready.add(index)


def start(config: dict, inputs: dict, max_tiles: int) -> dict:
    """预检设备, 启动固定槽位并等待全部模型加载完成."""
    requested, jobs = config.get("N_DEVICES", -1), config.get("N_JOBS", 1)
    validate_counts(requested, jobs)
    summary = inputs.get("parallel_summary", empty_summary(config))
    pool: dict = {
        "slots": [],
        "workers": [],
        "events": Queue(),
        "summary": summary,
        "active": {},
        "failed": False,
        "closed": False,
    }
    if not max_tiles:
        return pool
    visible = device_utils.visible_devices()
    summary["visible_devices"] = len(visible)
    logger.info(
        "Requested devices=%s visible devices=%s", requested, len(visible)
    )
    try:
        devices = device_utils.select_devices(
            visible, requested, device_utils.probe
        )
    except RuntimeError:
        summary["usable_devices"] = 0
        raise
    slots = worker_slots(devices, jobs, max_tiles)
    pool["slots"] = slots
    summary["usable_devices"] = len(devices)
    logger.info("Parallel inference: %s slots=%d", summary, len(slots))
    try:
        _start_workers(pool, config, inputs)
    except BaseException as error:
        pool["failed"] = True
        try:
            close(pool)
        except BaseException as cleanup:  # pylint: disable=broad-exception-caught
            error.add_note(f"Pool cleanup failed: {cleanup}")
        raise
    return pool


def _start_workers(pool: dict, config: dict, inputs: dict) -> None:
    slots = pool["slots"]
    shared_cards = len({slot[1] for slot in slots}) < len(slots)
    if shared_cards:
        logger.info("Workers sharing a device use default CUDA streams")
    for slot in slots:
        _launch(pool, slot)
    for index, worker in enumerate(pool["workers"]):
        init = {
            "command": "init",
            "config": config,
            "slot": worker.slot,
            "source_contract": inputs["source_contract"],
            "target_lulc": inputs["target_lulc"],
        }
        if shared_cards:
            init["default_cuda_stream"] = True
        _send(pool, index, init)
    _ready(pool)
    logger.info("Worker identities: %s", pool["summary"]["workers"])
    _check_idle(pool)


def _dispatch(pool: dict, index: int, task: dict | None) -> None:
    if task is None:
        return
    pool["active"][index] = task
    identity = task["record"].get("input_identity") or {}
    logger.info(
        "%s source=%s",
        pool["workers"][index].label,
        identity.get("path", task["source"]),
    )
    _send(pool, index, task)


def _check_result(pool: dict, index: int, event: dict) -> None:
    task = pool["active"].get(index)
    if (
        event.get("event") != "result"
        or task is None
        or event.get("source") != task["source"]
        or event.get("year") != task["year"]
    ):
        raise _failure(pool, index, "Unexpected or duplicate result event")
    record, status = event.get("record"), event.get("status")
    if not isinstance(status, str) or status not in {
        "written",
        "empty",
        "failed",
    }:
        raise _failure(pool, index, "Invalid result status")
    if (
        not isinstance(record, dict)
        or record.get("source") != task["source"]
        or record.get("status") != status
    ):
        raise _failure(pool, index, "Invalid result record")
    worker = pool["workers"][index]
    if any(record.get(k) != v for k, v in worker.metadata.items()):
        raise _failure(pool, index, "Invalid result worker identity")


def run_batch(pool: dict, tasks: list[dict]) -> Iterator[dict]:
    """每槽位只运行自己的静态分片, 逐项回报年度结果."""
    if pool["failed"] or pool["closed"]:
        message = "Cannot dispatch tasks to an inactive worker pool"
        raise device_utils.WorkerFailure(message)
    by_path = {Path(task["source"]): task for task in tasks}
    if len(by_path) != len(tasks):
        pool["failed"] = True
        message = "Duplicate source in worker tasks"
        raise device_utils.WorkerFailure(message)
    shards: list[Iterator[dict]] = [
        iter(by_path[path] for path in paths)
        for paths in partition(list(by_path), len(pool["slots"]))
    ]
    try:
        yield from _run_shards(pool, shards)
    except BaseException:
        pool["failed"] = True
        raise


def _run_shards(pool: dict, shards: list[Iterator[dict]]) -> Iterator[dict]:
    _check_idle(pool)
    for index, shard in enumerate(shards):
        _dispatch(pool, index, next(shard, None))
    while pool["active"]:
        available = []
        for index, event in _available_events(pool):
            _check_result(pool, index, event)
            del pool["active"][index]
            available.append(index)
            yield event
        for index in available:
            _dispatch(pool, index, next(shards[index], None))
    _check_idle(pool)


def _available_events(pool: dict) -> Iterator[tuple[int, dict]]:
    yield _next_event(pool)
    while (event := _queued_event(pool)) is not None:
        yield event


def _wait_processes(workers: list[_Worker], timeout: float) -> list[_Worker]:
    deadline = time.monotonic() + timeout
    return [worker for worker in workers if not _wait(worker, deadline)]


def _wait(worker: _Worker, deadline: float) -> bool:
    try:
        worker.process.wait(timeout=max(0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        return False
    return True


def _signal_process(worker: _Worker, method: str) -> None:
    try:
        getattr(worker.process, method)()
    except OSError:
        logger.exception("%s %s failed", worker.label, method)


def _signal(workers: list[_Worker], method: str) -> None:
    for worker in workers:
        _signal_process(worker, method)


def _stop_workers(pool: dict) -> set[int]:
    stopped = set()
    for index, worker in enumerate(pool["workers"]):
        if worker.process.poll() is not None:
            continue
        try:
            _write(worker, {"command": "stop"})
        except (OSError, ValueError):
            logger.exception("%s stop command failed", worker.label)
        else:
            stopped.add(index)
    workers = _wait_processes(pool["workers"], STOP_TIMEOUT)
    _signal(workers, "terminate")
    workers = _wait_processes(workers, STOP_TIMEOUT)
    _signal(workers, "kill")
    for worker in _wait_processes(workers, STOP_TIMEOUT):
        logger.error("%s process did not exit after kill", worker.label)
    return stopped


def _close_pipe(worker: _Worker, stream: IO[str] | None) -> None:
    if stream is not None:
        try:
            stream.close()
        except OSError:
            logger.exception("%s pipe close failed", worker.label)


def _join_readers(worker: _Worker, deadline: float) -> bool:
    for reader in worker.readers:
        reader.join(timeout=max(0, deadline - time.monotonic()))
    if any(reader.is_alive() for reader in worker.readers):
        logger.error("%s pipe readers did not exit", worker.label)
        return False
    for stream in (
        worker.process.stdin,
        worker.process.stdout,
        worker.process.stderr,
    ):
        _close_pipe(worker, stream)
    return True


def _check_shutdown(pool: dict, stopped: set[int]) -> None:
    while not pool["events"].empty():
        index, event = pool["events"].get_nowait()
        if event.get("event") == "eof" and index in stopped:
            continue
        _validate_event(pool, index, event)
        raise _failure(
            pool, index, f"Unexpected shutdown event: {event.get('event')}"
        )
    for index, worker in enumerate(pool["workers"]):
        code = worker.process.returncode
        if index not in stopped or code != 0:
            raise _failure(pool, index, f"Unexpected worker exit code={code}")


def close(pool: dict) -> None:
    """停止并回收全部已启动工作进程, 正常关闭时核对退出状态."""
    if pool["closed"]:
        return
    pool["closed"] = True
    stopped = _stop_workers(pool)
    deadline = time.monotonic() + STOP_TIMEOUT
    unfinished = [
        index
        for index, worker in enumerate(pool["workers"])
        if not _join_readers(worker, deadline)
    ]
    if not pool["failed"]:
        _check_shutdown(pool, stopped)
        if unfinished:
            raise _failure(
                pool, unfinished[0], "Worker pipe reader did not exit"
            )


def empty_summary(config: dict) -> dict:
    """未发现输入时记录零进程, 不推测未探测的设备数."""
    return {
        "requested_devices": config.get("N_DEVICES", -1),
        "visible_devices": None,
        "usable_devices": None,
        "jobs_per_device": config.get("N_JOBS", 1),
        "worker_count": 0,
        "workers": [],
    }


def group_years(tiles: list[Path], input_root: Path) -> dict[int, list[Path]]:
    """使用源目录的年份分组, 不重复扫描文件系统."""
    groups: dict[int, list[Path]] = {}
    for tile in tiles:
        year = int(tile.relative_to(input_root).parts[0])
        groups.setdefault(year, []).append(tile)
    return groups


def annual(
    report: dict,
    context: dict,
    path: Path,
    clock: str,
    work: Callable[[float], None],
    save_record: Callable[[Path, dict, Path, BaseException | None], None],
) -> dict:
    """计时并保存年度或本次运行的最终摘要, 保留首因."""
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
        if "year" in report:
            for key in ("files", "errors"):
                report[key].sort(key=itemgetter("source"))
        report[clock] = time.monotonic() - started
        save_record(path, report, context["task_dir"], failure)
    return report


def schedule_year(
    tiles: list[Path],
    context: dict,
    path: Path,
    report: dict,
    route_tile: Callable[[Path, dict, dict, Path, dict, float], dict | None],
    save_tile: Callable[[dict, dict, dict, Path, dict, float], None],
    started: float,
) -> None:
    """恢复年度记录, 按静态分片派发并逐一持久化完成事件."""
    saved = json.loads(path.read_text("utf-8")) if path.exists() else {}
    report["queue_enqueued_monotonic"] = time.monotonic()
    pending = {}
    for tile in sorted(tiles):
        task = route_tile(tile, context, saved, path, report, started)
        if task is not None:
            pending[task["source"]] = task
    pool = context.get("pool")
    if pool is None:
        return
    try:
        for event in run_batch(pool, list(pending.values())):
            save_tile(event["record"], context, saved, path, report, started)
            pending.pop(event["source"])
    except device_utils.WorkerFailure as error:
        failure = pool.get("failure", {})
        if (task := pending.get(failure.get("source"))) is not None:
            record = task["record"]
            record.update(
                failure.get("worker", {}), status="failed", error=str(error)
            )
            save_tile(record, context, saved, path, report, started)
        pool["failed"] = True
        raise
    if pending:
        pool["failed"] = True
        message = f"Missing worker results: {sorted(pending)}"
        raise device_utils.WorkerFailure(message)


def _record_year(
    year: int,
    tiles: list[Path],
    context: dict,
    path: Path,
    report: dict,
    run_year: Callable[[int, list[Path], dict, Path], dict],
) -> None:
    try:
        result = run_year(year, tiles, context, path)
    except BaseException as error:
        active = context.get("active_year_summary")
        if active and active["year"] == year:
            report["years"].append(active)
        report["errors"].append({"year": year, "error": str(error)})
        if not processor.stops_inference(error):
            return
        raise
    report["years"].append(result)
    if result["errors"]:
        report["errors"].append({"year": year, "errors": result["errors"]})


def report_years(
    tiles: list[Path],
    context: dict,
    state_dir: Path,
    run_year: Callable[[int, list[Path], dict, Path], dict],
    save_record: Callable[[Path, dict, Path, BaseException | None], None],
) -> dict:
    """在同一组工作进程上逐年收齐后进入下一年."""
    report = context.get("run_report", {"years": [], "errors": []})
    report["status"] = "运行中"

    def process(_start: float) -> None:
        groups = group_years(tiles, context["input_root"])
        for year, paths in sorted(groups.items()):
            _record_year(
                year, paths, context, state_dir / str(year), report, run_year
            )

    return annual(
        report,
        context,
        state_dir / "run_summary.json",
        "years_total_seconds",
        process,
        save_record,
    )


def _hash_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _json_digest(value: dict) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode()).hexdigest()


def model_identity(
    model_path: Path, context: dict, optional_operation: Callable[..., None]
) -> dict:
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
    settings["encoding"] = dict(
        outputs.encoding_contract(), layout="class_prob_v1"
    )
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
        optional_operation(partial(add_version, name), stop_on_cuda=False)
    if torch.cuda.is_available():
        optional_operation(add_gpu, stop_on_cuda=False)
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
