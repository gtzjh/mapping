"""配置共享日志和 CUDA 诊断，并提供流水线队列与窗口计时工具."""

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
_owned_handlers, _traceback_active = [], False
_restore = contextlib.ExitStack()
_diagnostic_options = {
    "traceback_delay_seconds": TRACEBACK_DELAY_SECONDS,
    "cuda_synchronize": CUDA_SYNCHRONIZE,
    "log_level": LOG_LEVEL,
}
# 保留模块级布尔状态，供嵌套阶段及日志关闭共同管理计时器.
_state = globals()


def _quiet(
    action: Callable[..., object], *args: object, **kwargs: object
) -> bool | None:
    with contextlib.suppress(Exception):
        action(*args, **kwargs)
        return True


def configure_logging(log_path: Path, *, options: dict | None = None) -> None:
    """设置日志和本次诊断选项，并保存外部日志器的级别."""
    close_logging()
    selected = {} if options is None else options
    _diagnostic_options.update(
        traceback_delay_seconds=selected.get(
            "traceback_delay_seconds", TRACEBACK_DELAY_SECONDS
        ),
        cuda_synchronize=selected.get("cuda_synchronize", CUDA_SYNCHRONIZE),
        log_level=selected.get("log_level", LOG_LEVEL),
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger.setLevel(_diagnostic_options["log_level"])
    logger.propagate = False
    console = logging.StreamHandler()
    file = logging.FileHandler(log_path, encoding="utf-8")
    _owned_handlers[:] = console, file
    library = logging.getLogger("autogluon")
    _restore.callback(library.setLevel, library.level)
    for log, handler in ((logger, console), (logger, file), (library, file)):
        pattern = "%(asctime)s %(levelname)s pid=%(process)d %(message)s"
        handler.setFormatter(logging.Formatter(pattern))
        log.addHandler(handler)
        _restore.callback(log.removeHandler, handler)
    library.setLevel(logging.DEBUG)
    _quiet(
        logger.info,
        "Diagnostics: traceback_delay_seconds=%s "
        "cuda_synchronize=%s log_level=%s",
        _diagnostic_options["traceback_delay_seconds"],
        _diagnostic_options["cuda_synchronize"],
        _diagnostic_options["log_level"],
    )


def close_logging() -> None:
    """关闭自有处理器，恢复外部日志级别和默认诊断选项."""
    if _traceback_active:
        _quiet(faulthandler.cancel_dump_traceback_later)
        _state["_traceback_active"] = False
    _restore.close()
    for action in (fn for h in _owned_handlers for fn in (h.flush, h.close)):
        _quiet(action)
    _owned_handlers.clear()
    _diagnostic_options.update(
        traceback_delay_seconds=TRACEBACK_DELAY_SECONDS,
        cuda_synchronize=CUDA_SYNCHRONIZE,
        log_level=LOG_LEVEL,
    )


@contextlib.contextmanager
def diagnostic_stage(
    name: str, **details: object
) -> Iterator[dict[str, float]]:
    """记录阶段耗时并管理诊断计时器，保留原始异常及同步错误."""
    start, stats = time.perf_counter(), {}
    status, owned, sync = "failed", False, None
    logged = _quiet(logger.info, "Stage begin: %s %s", name, details)
    delay = _diagnostic_options["traceback_delay_seconds"]
    if logged and delay and not _traceback_active:
        stream = _owned_handlers[-1].stream if _owned_handlers else None
        _state["_traceback_active"] = owned = bool(
            _quiet(
                faulthandler.dump_traceback_later,
                delay,
                file=stream,
                exit=False,
            )
        )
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
        for phase in ("before", "after"):
            synchronize(phase)
            if phase == "before":
                yield stats
        status = "end"
    finally:
        if owned:
            _quiet(faulthandler.cancel_dump_traceback_later)
            _state["_traceback_active"] = False
        dt = stats["seconds"] = time.perf_counter() - start
        _quiet(
            logger.info,
            "Stage %s: %s elapsed=%.6fs %s",
            status,
            name,
            dt,
            details,
        )


def take(queue: Any, stop: Any, done: Any = None) -> Any:
    """等待队列条目，遇到停止或耗尽信号时结束."""
    while not stop.is_set() and not (done and done.is_set() and queue.empty()):
        with contextlib.suppress(queues.Empty):
            return queue.get(timeout=0.1)


def put(queue: Any, item: Any, stop: Any, future: Any = None) -> bool:
    """等待写入队列，并传播已结束工作线程的异常."""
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


def _need(valid: Any, message: str, exception: type = ValueError) -> None:
    if not valid:
        raise exception(message)
