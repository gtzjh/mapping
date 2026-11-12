"""共享日志、阶段计时、有界队列和线程缓冲区生命周期."""

from collections.abc import Callable, Iterator
import contextlib
import faulthandler
from importlib import import_module
import logging
from pathlib import Path
import queue as queues
import time
from typing import Any

CUDA_SYNCHRONIZE, LOG_LEVEL, TRACEBACK_DELAY_SECONDS = False, logging.INFO, 120
logger = logging.getLogger(__name__)
_owned_handlers, _restore = [], contextlib.ExitStack()
_state = {"traceback_active": False}
_defaults = dict(
    traceback_delay_seconds=TRACEBACK_DELAY_SECONDS,
    cuda_synchronize=CUDA_SYNCHRONIZE,
    log_level=LOG_LEVEL,
)
_diagnostic_options = _defaults.copy()


def _quiet(action: Callable, *args: object, **kwargs: object) -> bool | None:
    with contextlib.suppress(Exception):
        action(*args, **kwargs)
        return True


def configure_logging(log_path: Path, *, options: dict | None = None) -> None:
    """配置带时区时间及线程标识的日志，保留外部日志器状态."""
    close_logging()
    _diagnostic_options.update(options or {})
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger.setLevel(_diagnostic_options["log_level"])
    logger.propagate = False
    console = logging.StreamHandler()
    file = logging.FileHandler(log_path, encoding="utf-8")
    _owned_handlers[:] = console, file
    library = logging.getLogger("autogluon")
    _restore.callback(library.setLevel, library.level)
    pattern = (
        "%(asctime)s %(levelname)s pid=%(process)d "
        "thread=%(threadName)s %(message)s"
    )
    for log, handler in ((logger, console), (logger, file), (library, file)):
        handler.setFormatter(
            logging.Formatter(pattern, datefmt="%Y-%m-%dT%H:%M:%S%z")
        )
        log.addHandler(handler)
        _restore.callback(log.removeHandler, handler)
    library.setLevel(logging.DEBUG)
    _quiet(logger.info, "Diagnostics: %s", _diagnostic_options)


def close_logging() -> None:
    """关闭自有处理器、取消诊断计时器并恢复外部日志级别."""
    if _state["traceback_active"]:
        _quiet(faulthandler.cancel_dump_traceback_later)
        _state["traceback_active"] = False
    _restore.close()
    for handler in _owned_handlers:
        _quiet(handler.flush)
        _quiet(handler.close)
    _owned_handlers.clear()
    _diagnostic_options.update(_defaults)


@contextlib.contextmanager
def diagnostic_stage(
    name: str, **details: object
) -> Iterator[dict[str, float]]:
    """记录阶段起止墙钟耗时；显式诊断模式才额外同步 CUDA."""
    start, stats = time.perf_counter(), {}
    status, owned, sync = "failed", False, None
    logged = _quiet(logger.info, "Stage begin: %s %s", name, details)
    delay = _diagnostic_options["traceback_delay_seconds"]
    if logged and delay and not _state["traceback_active"]:
        stream = _owned_handlers[-1].stream if _owned_handlers else None
        parameters = dict(file=stream, exit=False)
        owned = bool(
            _quiet(faulthandler.dump_traceback_later, delay, **parameters)
        )
        _state["traceback_active"] = owned
    if name == "predict_proba" and _diagnostic_options["cuda_synchronize"]:
        with contextlib.suppress(Exception):
            cuda = import_module("torch").cuda
            sync = cuda.synchronize if cuda.is_initialized() else None

    def synchronize(phase: str) -> None:
        if sync is not None:
            _quiet(logger.info, "CUDA sync begin: %s predict_proba", phase)
            sync()
            _quiet(logger.info, "CUDA sync end: %s predict_proba", phase)

    try:
        synchronize("before")
        yield stats
        synchronize("after")
        status = "end"
    finally:
        if owned:
            _quiet(faulthandler.cancel_dump_traceback_later)
            _state["traceback_active"] = False
        stats["seconds"] = time.perf_counter() - start
        _quiet(
            logger.info,
            "Stage %s: %s elapsed=%.6fs %s",
            status,
            name,
            stats["seconds"],
            details,
        )


def take(queue: Any, stop: Any, done: Any = None) -> Any:
    """等待队列条目，遇到停止或耗尽信号时结束."""
    while not stop.is_set() and not (done and done.is_set() and queue.empty()):
        with contextlib.suppress(queues.Empty):
            return queue.get(timeout=0.1)


def put(queue: Any, item: Any, stop: Any, future: Any = None) -> bool:
    """等待队列空位，并传播已经结束的消费线程异常."""
    while not stop.is_set():
        with contextlib.suppress(queues.Full):
            queue.put(item, timeout=0.1)
            return True
        if future is not None and future.done():
            future.result()
    return False


def window_timing(
    stage: str, index: int, window: Any, started: float, *, finished: float
) -> dict:
    """返回读写线程共用的窗口阶段计时."""
    return {
        "index": index,
        "window": list(window.flatten()),
        f"{stage}_started_monotonic": started,
        f"{stage}_finished_monotonic": finished,
        f"{stage}_seconds": finished - started,
    }


@contextlib.contextmanager
def worker_lifecycle(
    context: dict, pool_key: str, error_key: str, done_key: str
) -> Iterator[dict]:
    """传播线程异常，仅归还该线程仍持有的缓冲槽并发送完成信号."""
    owned = {"slot": None}
    try:
        yield owned
    except Exception as error:
        context[error_key] = error
        context["stop"].set()
        with contextlib.suppress(Exception):
            logger.exception("Window worker failed: %s", error_key)
    finally:
        if owned["slot"] is not None:
            try:
                context.get(pool_key).put_nowait(owned["slot"])
            except (AttributeError, queues.Full) as error:
                context.setdefault(error_key, error)
                context["stop"].set()
        context[done_key].set()
