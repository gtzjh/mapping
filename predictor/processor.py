"""CPU/GPU 特征、预测编码及共享日志、诊断、队列和线程生命周期."""

from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Future
import contextlib
import faulthandler
from functools import partial
from hashlib import sha256
import json
import logging
from pathlib import Path
import queue as queues
from queue import Queue
import random
import sys
from threading import Event
import time
from typing import TypeVar

from autogluon.tabular import TabularPredictor
from datasets.utils.py_utils import temp_seed
import numpy as np
from numpy.typing import NDArray
import pandas as pd
from pandas import DataFrame as Frame
from rasterio.windows import Window
import torch
from torch import Tensor

T = TypeVar("T")
R = TypeVar("R")
AUTOGLUON_VERBOSITY = 4
MIN_CLASSES = 2
AEF_DEQUANTIZATION_SCALE, PROBABILITY_SUM_ATOL = 127.5, 1e-5
_GPU_DONE = "GPU stage complete: stage=%s clock=cuda_event device_ms=%.6f "
_WINDOW_FIELDS = (
    "'source_relative': %r, 'window_index': %r, 'window_geometry': %r"
)
_PROGRESS_FIELDS = (
    "'batch_index': %r, 'total_batches': %r, 'rows': %r, "
    "'completed_rows': %r, 'window_rows': %r"
)
_GPU_DONE_EMPTY = _GPU_DONE + "{}"
_GPU_DONE_WINDOW = _GPU_DONE + "{" + _WINDOW_FIELDS + "}"
_GPU_DONE_BATCH = (
    _GPU_DONE + "{" + _WINDOW_FIELDS + ", " + _PROGRESS_FIELDS + "}"
)
_BATCH_COMPLETE = (
    "Batch complete: {"
    + _WINDOW_FIELDS
    + ", "
    + _PROGRESS_FIELDS
    + "} completed_rows=%s/%s"
)
_WINDOW_SUMMARY = (
    "Window inference summary: {"
    + _WINDOW_FIELDS
    + "} valid_pixels=%s batches=%s"
)
_WALL_BEGIN = "Stage %s: %s "
_WALL_END = "Stage %s: %s elapsed=%.6fs "
_HOST_CLOCK = "{'clock': 'host_wall'"
_HOST_WINDOW = _HOST_CLOCK + ", " + _WINDOW_FIELDS
_HOST_BATCH = _HOST_WINDOW + ", " + _PROGRESS_FIELDS + "}"
_HOST_PREDICTION = (
    _HOST_WINDOW + ", 'batch_index': %r, 'batch_start': %r, 'batch_rows': %r, "
    "'seed_protocol': %r, 'base_seed': %r}"
)
logger = logging.getLogger(__name__)
CUDA_SYNCHRONIZE, LOG_LEVEL, TRACEBACK_DELAY_SECONDS = False, logging.INFO, 0
package_logger = logging.getLogger(__package__)
_owned_handlers: list[logging.StreamHandler] = []
_restore: list[Callable[[], object]] = []
_state = {"traceback_active": False}
_defaults = {
    "traceback_delay_seconds": TRACEBACK_DELAY_SECONDS,
    "cuda_synchronize": CUDA_SYNCHRONIZE,
    "log_level": LOG_LEVEL,
}
_diagnostic_options: dict = _defaults.copy()


def _diagnostic_action(
    action: Callable[[], T], *, required: bool
) -> tuple[bool, T | None, BaseException | None]:
    handling_failure = sys.exc_info()[1] is not None
    try:
        result = action()
    except BaseException as error:
        if not required and (isinstance(error, Exception) or handling_failure):
            return False, None, error
        raise
    return True, result, None


def _quiet(action: Callable[[], object]) -> bool:
    return _diagnostic_action(action, required=False)[0]


def configure_logging(
    log_path: Path,
    *,
    log_level: int | str,
    cuda_synchronize: bool,
    traceback_delay_seconds: float,
) -> None:
    """配置共享日志并登记自有处理器和外部日志器的原状态."""
    close_logging()
    _diagnostic_options.update(
        log_level=log_level,
        cuda_synchronize=cuda_synchronize,
        traceback_delay_seconds=traceback_delay_seconds,
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    package_logger.setLevel(log_level)
    package_logger.propagate = False
    console = logging.StreamHandler()
    _owned_handlers.append(console)
    file = logging.FileHandler(log_path, encoding="utf-8")
    _owned_handlers.append(file)
    library = logging.getLogger("autogluon")
    _restore.append(partial(library.setLevel, library.level))
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s pid=%(process)d "
        "thread=%(threadName)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )
    for log, handler in (
        (package_logger, console),
        (package_logger, file),
        (library, file),
    ):
        handler.setFormatter(formatter)
        log.addHandler(handler)
        _restore.append(partial(log.removeHandler, handler))
    library.setLevel(logging.DEBUG)
    _quiet(
        partial(package_logger.info, "Diagnostics: %s", _diagnostic_options)
    )


def _cancel_timer() -> None:
    _quiet(faulthandler.cancel_dump_traceback_later)
    _state["traceback_active"] = False


def close_logging() -> None:
    """取消计时并依次拆除自有处理器、恢复库级别、刷新和关闭处理器."""
    if _state["traceback_active"]:
        _cancel_timer()
    while _restore:
        _quiet(_restore.pop())
    for handler in _owned_handlers:
        _quiet(handler.flush)
        _quiet(handler.close)
    _owned_handlers.clear()
    _diagnostic_options.update(_defaults)


def begin_diagnostic_timer(begin_logged: bool) -> bool:
    """仅在起始日志成功且没有外层计时器时启动 watchdog."""
    delay = _diagnostic_options["traceback_delay_seconds"]
    if not begin_logged or not delay or _state["traceback_active"]:
        return False
    arm = partial(faulthandler.dump_traceback_later, delay, exit=False)
    if _owned_handlers:
        arm = partial(arm, file=_owned_handlers[-1].stream)
    owned = _quiet(arm)
    _state["traceback_active"] = owned
    return owned


def finish_diagnostic_timer(owned: bool, started: float) -> float:
    """释放本阶段持有的计时器并返回墙钟秒数."""
    if owned:
        _cancel_timer()
    return time.perf_counter() - started


def _synchronize_prediction(
    sync: Callable[[], None] | None, phase: str
) -> None:
    """显式同步失败时向调用者传播原异常."""
    if sync is not None:
        _quiet(
            partial(
                package_logger.info, "CUDA sync begin: %s predict_proba", phase
            )
        )
        _diagnostic_action(sync, required=True)
        _quiet(
            partial(
                package_logger.info, "CUDA sync end: %s predict_proba", phase
            )
        )


def _begin_prediction_sync() -> Callable[[], None] | None:
    """在预测前执行同步并保存此阶段选择的同步函数."""
    if not _diagnostic_options["cuda_synchronize"]:
        return None
    initialized = _diagnostic_action(
        torch.cuda.is_initialized, required=False
    )[1]
    if initialized:
        sync = torch.cuda.synchronize
        _synchronize_prediction(sync, "before")
        return sync
    return None


@contextlib.contextmanager
def diagnostic_stage(name: str) -> Generator[dict[str, float], None, None]:
    """记录无额外字段的阶段耗时和完成状态."""
    started = time.perf_counter()
    stats: dict[str, float] = {}
    owned = begin_diagnostic_timer(
        _quiet(partial(package_logger.info, "Stage begin: %s {}", name))
    )
    try:
        sync = _begin_prediction_sync() if name == "predict_proba" else None
        yield stats
        _synchronize_prediction(sync, "after")
    except BaseException:
        status = "failed"
        raise
    else:
        status = "end"
    finally:
        elapsed = stats["seconds"] = finish_diagnostic_timer(owned, started)
        message = "Stage %s: %s elapsed=%.6fs {}"
        _quiet(partial(package_logger.info, message, status, name, elapsed))


def _take(queue: Queue[T], stop: Event, done: Event | None) -> T | None:
    while not stop.is_set():
        if done is not None and done.is_set() and queue.empty():
            break
        try:
            return queue.get(timeout=0.1)
        except queues.Empty:
            continue
    return None


def take(queue: Queue[T], stop: Event) -> T | None:
    """等待条目, 直到收到停止信号."""
    return _take(queue, stop, None)


def take_until_drained(queue: Queue[T], stop: Event, done: Event) -> T | None:
    """等待条目, 生产结束后排尽队列, 停止信号始终优先."""
    return _take(queue, stop, done)


def _put(
    queue: Queue[T], item: T, stop: Event, future: Future[R] | None
) -> bool:
    while not stop.is_set():
        try:
            queue.put(item, timeout=0.1)
        except queues.Full:
            if future is not None and future.done():
                future.result()
            continue
        return True
    return False


def put(queue: Queue[T], item: T, stop: Event) -> bool:
    """在停止前等待队列空位."""
    return _put(queue, item, stop, None)


def put_with_future(
    queue: Queue[T], item: T, stop: Event, future: Future[R]
) -> bool:
    """等待队列空位. 发生背压时检查已结束的消费者."""
    return _put(queue, item, stop, future)


def window_timing(
    stage: str, index: int, window: Window, started: float, *, finished: float
) -> dict[str, int | float | list[float]]:
    """返回读写线程共用的窗口阶段计时."""
    return {
        "index": index,
        "window": list(window.flatten()),
        f"{stage}_started_monotonic": started,
        f"{stage}_finished_monotonic": finished,
        f"{stage}_seconds": finished - started,
    }


def merge_stage_metrics(target: dict, metrics: dict) -> None:
    """把窗口的分阶段统计累加到给定的汇总表."""
    for clock, stages in metrics.items():
        group = target.setdefault(clock, {})
        for name, value in stages.items():
            group[name] = group.get(name, 0.0) + value


def stops_inference(error: BaseException) -> bool:
    """识别须立即终止后续推理的故障或中断."""
    return not isinstance(error, Exception) or is_unrecoverable_cuda_error(
        error
    )


def select_failure(
    primary: BaseException | None, errors: list[BaseException]
) -> BaseException | None:
    """按业务与收尾优先级选择原始异常并保留错误链."""
    if primary is None:
        return next(iter(errors), None)
    if stops_inference(primary):
        return primary
    for error in errors:
        if error is not primary and stops_inference(error):
            error.__cause__ = primary
            return error
    return primary


def _worker_pool(context: dict, key: str) -> Queue:
    pool = context.get(key)
    if pool is None:
        message = "'NoneType' object has no attribute 'put_nowait'"
        raise AttributeError(message, name="put_nowait", obj=pool)
    return pool


def _return_worker_slot(
    context: dict, pool_key: str, error_key: str, slot: object
) -> None:
    try:
        _worker_pool(context, pool_key).put_nowait(slot)
    except BaseException as error:
        primary = context.setdefault(error_key, error)
        context["stop"].set()
        _quiet(
            lambda: package_logger.exception(
                "Window worker failed: %s", error_key
            )
        )
        if primary is error and not isinstance(error, Exception):
            raise
        if select_failure(primary, [error]) is primary:
            return
        raise


@contextlib.contextmanager
def worker_lifecycle(
    context: dict, pool_key: str, error_key: str, done_key: str
) -> Generator[dict, None, None]:
    """归还工作线程仍持有的槽位并发送完成信号."""
    owned: dict = {"slot": None}
    try:
        yield owned
    except BaseException as error:
        context[error_key] = error
        context["stop"].set()
        if isinstance(error, Exception):
            _quiet(
                lambda: package_logger.exception(
                    "Window worker failed: %s", error_key
                )
            )
            return
        raise
    finally:
        try:
            if owned["slot"] is not None:
                _return_worker_slot(
                    context, pool_key, error_key, owned["slot"]
                )
        finally:
            context[done_key].set()


def _need(valid: object, message: str, exception: type[Exception]) -> None:
    if not valid:
        raise exception(message)


def log_cuda_memory(stage: str, reset_peak: bool) -> None:
    """记录已初始化设备的进程显存. 诊断故障保留其原始回溯."""

    def sample() -> None:
        cuda = torch.cuda
        if not cuda.is_initialized():
            return
        if reset_peak:
            cuda.reset_peak_memory_stats()
        logger.info(
            "CUDA memory: stage=%s scope=PyTorch-process bytes allocated=%s "
            "reserved=%s max_allocated=%s",
            stage,
            cuda.memory_allocated(),
            cuda.memory_reserved(),
            cuda.max_memory_allocated(),
        )

    _, _, error = _diagnostic_action(sample, required=False)
    if error is not None:
        _quiet(
            partial(
                logger.warning,
                "CUDA memory diagnostics failed: %s",
                stage,
                exc_info=error,
            )
        )


def is_unrecoverable_cuda_error(error: BaseException) -> bool:
    """判断错误是否代表不可恢复的 CUDA 执行故障."""
    oom = torch.cuda.OutOfMemoryError
    markers = (
        "cuda error|device-side assert|illegal memory access|"
        "cublas_status_execution_failed|cudnn_status_execution_failed"
    )
    fatal = isinstance(error, RuntimeError) and not isinstance(error, oom)
    return fatal and any(
        value in str(error).lower() for value in markers.split("|")
    )


def load_model(
    model_path: Path, source_contract: dict
) -> tuple[TabularPredictor, dict[str, int]]:
    """加载部署包并按原生类别顺序生成输出编码."""
    _need(torch.cuda.is_available(), "CUDA is unavailable", RuntimeError)
    logger.info("Model: %s; GPU: %s", model_path, torch.cuda.get_device_name())
    predictor = _run_seeded(
        42,
        lambda: TabularPredictor.load(
            str(model_path), verbosity=AUTOGLUON_VERBOSITY
        ),
    )
    log_cuda_memory("after_load", False)
    _need(
        predictor.problem_type == "multiclass",
        "模型必须为 multiclass",
        ValueError,
    )
    features = tuple(predictor.features())
    expected = tuple(source_contract["feature_names"])
    _need(features == expected, "特征须为 A00-A63", ValueError)
    labels = list(predictor.class_labels)
    valid = len(labels) >= MIN_CLASSES and all(
        isinstance(label, str) and label for label in labels
    )
    _need(valid, "类别必须包含至少两个非空字符串标签", ValueError)
    _need(len(set(labels)) == len(labels), "类别标签必须唯一", ValueError)
    maximum = len(labels) - ("background" in labels)
    capacity = np.iinfo(np.int16).max
    _need(maximum <= capacity, "Class codes exceed int16 capacity", ValueError)
    ids = iter(range(1, len(labels) + 1))
    codes = {name: 0 if name == "background" else next(ids) for name in labels}
    return predictor, codes


def _run_seeded(seed: int, action: Callable[[], T]) -> T:
    before = random.getstate()
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0

    def run_with_seed() -> T:
        random.seed(seed)
        with temp_seed(seed, set_pytorch=False, set_tensorflow=False):
            torch.manual_seed(seed)
            return action()

    try:
        with torch.random.fork_rng(devices=range(count)):
            return run_with_seed()
    finally:
        random.setstate(before)


def prepare_runtime(source_contract: dict, options: dict) -> dict:
    """创建仅含设备和通用缓冲的运行时."""
    gpu = options.get("raw_gpu") or options.get("post_gpu")
    device = torch.device(options.get("device", "cuda:0" if gpu else "cpu"))
    cuda = device.type == "cuda"
    return {
        "device": device,
        "source_contract": source_contract.copy(),
        "pinned": cuda and options.get("pinned", True),
        "feature_stream": torch.cuda.Stream(device=device) if cuda else None,
        "events": [],
        "event_peak": 0,
    }


def drain_device_events(state: dict) -> None:
    """非阻塞结算原窗口已就绪的设备事件."""
    events = state["events"]
    index = 0
    while index < len(events):
        name, begin, end, metrics, window, batch = events[index]
        if not end.query():
            index += 1
            continue
        elapsed = begin.elapsed_time(end)
        totals = metrics["device_ms"]
        totals[name] = totals.get(name, 0.0) + elapsed
        del events[index]
        if window is None:
            logger.info(_GPU_DONE_EMPTY, name, elapsed)
        elif batch is None:
            logger.info(_GPU_DONE_WINDOW, name, elapsed, *window)
        else:
            logger.info(_GPU_DONE_BATCH, name, elapsed, *window, *batch)


def _window_events(
    state: dict | None, metrics: dict
) -> list[tuple[str, torch.cuda.Event, torch.cuda.Event]]:
    if state is None:
        return []
    events = state["events"]
    owned = [event[:3] for event in events if event[3] is metrics]
    events[:] = [event for event in events if event[3] is not metrics]
    return owned


def _record_device_event(
    state: dict,
    name: str,
    begin: torch.cuda.Event,
    end: torch.cuda.Event,
    metrics: dict,
    batch: tuple[int, int, int, int, int] | None,
) -> None:
    window = None
    if "window_index" in state:
        geometry = state["window_geometry"]
        window = (
            state["source_relative"],
            state["window_index"],
            geometry.copy() if isinstance(geometry, list) else geometry,
        )
    events = state["events"]
    events.append((name, begin, end, metrics, window, batch))
    state["event_peak"] = max(state["event_peak"], len(events))


def _run_wall_action(
    name: str,
    context: dict,
    started: float,
    begin_logged: bool,
    timing: dict[str, float],
    action: Callable[[], T],
) -> T:
    metrics = context.setdefault("metrics", {"wall_s": {}, "device_ms": {}})
    wall = metrics["wall_s"]
    owned = begin_diagnostic_timer(begin_logged)
    entered = False

    def perform() -> T:
        nonlocal entered
        sync = _begin_prediction_sync() if name == "predict_proba" else None
        entered = True
        result = action()
        _synchronize_prediction(sync, "after")
        return result

    try:
        return perform()
    finally:
        seconds = finish_diagnostic_timer(owned, started)
        timing["seconds"] = seconds
        wall[name] = wall.get(name, 0.0) + (seconds if entered else 0.0)


def _run_window_stage(name: str, context: dict, action: Callable[[], T]) -> T:
    source = context.get("source_relative")
    index, geometry = (
        context.get("window_index"),
        context.get("window_geometry"),
    )
    fresh = "device" in context and "window_index" not in context

    def record(status: str, seconds: tuple[float, ...]) -> bool:
        prefix = _WALL_END if seconds else _WALL_BEGIN
        if fresh:
            message = prefix + _HOST_CLOCK + "}"
            return _quiet(
                partial(package_logger.info, message, status, name, *seconds)
            )
        message = prefix + _HOST_WINDOW + "}"
        return _quiet(
            partial(
                package_logger.info,
                message,
                status,
                name,
                *seconds,
                source,
                index,
                geometry,
            )
        )

    timing: dict[str, float] = {}
    started = time.perf_counter()
    logged = record("begin", ())
    status = "failed"
    try:
        result = _run_wall_action(
            name, context, started, logged, timing, action
        )
        status = "end"
        return result
    finally:
        if "seconds" in timing:
            record(status, (timing["seconds"],))


def _run_progress_stage(
    name: str,
    context: dict,
    action: Callable[[], T],
    *,
    batch_start: int,
    batch_size: int,
    window_rows: int,
) -> T:
    source = context.get("source_relative")
    index, geometry = (
        context.get("window_index"),
        context.get("window_geometry"),
    )
    batch = batch_start // batch_size + 1
    count = -(-window_rows // batch_size)
    rows = min(batch_size, window_rows - batch_start)

    def record(status: str, seconds: tuple[float, ...]) -> bool:
        prefix = _WALL_END if seconds else _WALL_BEGIN
        message = prefix + _HOST_BATCH
        return _quiet(
            partial(
                package_logger.info,
                message,
                status,
                name,
                *seconds,
                source,
                index,
                geometry,
                batch,
                count,
                rows,
                batch_start,
                window_rows,
            )
        )

    timing: dict[str, float] = {}
    started = time.perf_counter()
    logged = record("begin", ())
    status = "failed"
    try:
        result = _run_wall_action(
            name, context, started, logged, timing, action
        )
        status = "end"
        return result
    finally:
        if "seconds" in timing:
            record(status, (timing["seconds"],))


def _run_prediction_stage(
    name: str,
    context: dict,
    action: Callable[[], T],
    *,
    batch_index: int,
    batch_start: int,
    batch_rows: int,
) -> T:
    source = context.get("source_relative")
    index, geometry = (
        context.get("window_index"),
        context.get("window_geometry"),
    )
    protocol = context.get("seed_protocol", "sha256-v1")
    seed = context.get("base_seed", 42)

    def record(status: str, seconds: tuple[float, ...]) -> bool:
        prefix = _WALL_END if seconds else _WALL_BEGIN
        message = prefix + _HOST_PREDICTION
        return _quiet(
            partial(
                package_logger.info,
                message,
                status,
                name,
                *seconds,
                source,
                index,
                geometry,
                batch_index,
                batch_start,
                batch_rows,
                protocol,
                seed,
            )
        )

    timing: dict[str, float] = {}
    started = time.perf_counter()
    logged = record("begin", ())
    status = "failed"
    try:
        result = _run_wall_action(
            name, context, started, logged, timing, action
        )
        status = "end"
        return result
    finally:
        if "seconds" in timing:
            record(status, (timing["seconds"],))


def prepare_features(
    aef: NDArray[np.generic],
    lulc: NDArray[np.generic],
    target_lulc: int,
    *,
    source_contract: dict,
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """筛选目标像元并返回位置及 float64 反量化归一化特征."""
    with np.errstate(over="ignore", invalid="ignore"):
        with diagnostic_stage("pixel_filter"):
            nodata = source_contract["nodata"]
            mask = (lulc == target_lulc) & (aef != nodata).all(0)
            positions = np.flatnonzero(mask)
            bands = len(source_contract["feature_names"])
            rows = aef.reshape(bands, -1)[:, positions].T
        with diagnostic_stage("dequantize"):
            raw = rows.astype(np.float64)
            features = np.sign(raw) * (raw / AEF_DEQUANTIZATION_SCALE) ** 2
        with diagnostic_stage("l2_normalize"):
            norms = np.linalg.norm(features, axis=1)
            valid = np.isfinite(norms) & (norms > 0)
            features = features[valid]
            features /= norms[valid, None]
    return positions[valid], features


def validate_probabilities(
    result: object, index: pd.Index, class_codes: dict[str, int]
) -> NDArray[np.float64]:
    """检查概率表的索引、类别顺序、范围与行和."""
    if isinstance(result, Frame):
        shape = len(index), len(class_codes)
        matches = result.index.equals(index) and result.shape == shape
        _need(matches, "Probability shape/index mismatch", ValueError)
        labels = list(result.columns)
        _need(
            labels == list(class_codes), "概率列须按模型顺序排列", ValueError
        )
        probabilities = result.to_numpy(dtype=np.float64)
        bounded = ((probabilities >= 0) & (probabilities <= 1)).all()
        _need(bounded, "概率必须有限并位于 [0,1]", ValueError)
        sums = probabilities.sum(1)
        normalized = np.allclose(sums, 1, atol=PROBABILITY_SUM_ATOL, rtol=0)
        _need(normalized, "概率行和必须为 1", ValueError)
        return probabilities
    message = "predict_proba 必须返回 DataFrame"
    raise ValueError(message)


def _batch_seed(
    *,
    source_relative: str | None,
    window_index: int | None,
    window_geometry: Sequence[int | float] | None,
    batch_index: int,
    batch_start: int,
    batch_rows: int,
    seed_protocol: str,
    base_seed: int,
) -> int:
    identity = {
        "source_relative": source_relative,
        "window_index": window_index,
        "window_geometry": window_geometry,
        "batch_index": batch_index,
        "batch_start": batch_start,
        "batch_rows": batch_rows,
        "seed_protocol": seed_protocol,
        "base_seed": base_seed,
    }
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return int.from_bytes(sha256(payload.encode("utf-8")).digest()[:4], "big")


def prepare_prediction(
    predictor: TabularPredictor,
    config: dict,
    dataset_tags: dict[str, str],
    class_codes: dict[str, int],
    *,
    source_contract: dict,
) -> dict:
    """通过原生持久化接口准备模型并保留全部变换和校准."""
    dataset_tags.update(
        inference_backend="native_predict_proba",
        inference_preprocessing="float64_dequantize_l2",
        inference_features=json.dumps(list(source_contract["feature_names"])),
    )
    classes = list(class_codes)
    started = time.perf_counter()
    logged = _quiet(
        lambda: package_logger.info(
            "Stage begin: model_preparation {'classes': %r}", classes
        )
    )
    owned = begin_diagnostic_timer(logged)
    status = "failed"
    try:
        persisted = _run_seeded(
            int(config.get("BASE_SEED", 42)),
            lambda: predictor.persist(
                models="best",
                with_ancestors=True,
                max_memory=config["PERSIST_MAX_MEMORY"],
            ),
        )
        status = "end"
    finally:
        seconds = finish_diagnostic_timer(owned, started)
        _quiet(
            lambda: package_logger.info(
                "Stage %s: model_preparation elapsed=%.6fs {'classes': %r}",
                status,
                seconds,
                classes,
            )
        )
    resident = predictor.model_names(persisted=True)
    logger.info(
        "Persist returned: %s; final resident models: %s", persisted, resident
    )
    if not resident:
        logger.warning("No models are resident in memory after persist")
    logger.info("Best=%s; class codes=%s", predictor.model_best, class_codes)
    return {"predict_proba_fn": predictor.predict_proba}


def predict_batch(
    data: Frame, context: dict, *, batch_index: int, batch_start: int
) -> NDArray[np.float64]:
    """以稳定种子调用原生概率预测并核对结果的行、列及概率."""
    rows = len(data)
    seed = _batch_seed(
        source_relative=context.get("source_relative"),
        window_index=context.get("window_index"),
        window_geometry=context.get("window_geometry"),
        batch_index=batch_index,
        batch_start=batch_start,
        batch_rows=rows,
        seed_protocol=context.get("seed_protocol", "sha256-v1"),
        base_seed=context.get("base_seed", 42),
    )

    def stage(name: str, action: Callable[[], T]) -> T:
        return _run_prediction_stage(
            name,
            context,
            action,
            batch_index=batch_index,
            batch_start=batch_start,
            batch_rows=rows,
        )

    def predict() -> object:
        native = (
            context.get("predict_proba_fn")
            or context["predictor"].predict_proba
        )
        return native(data, as_multiclass=True)

    result = _run_seeded(seed, lambda: stage("predict_proba", predict))
    return stage(
        "probability_validation",
        lambda: validate_probabilities(
            result, data.index, context["class_codes"]
        ),
    )


def _copy_feature_rows(
    features: Tensor,
    target: Tensor,
    stream: torch.cuda.Stream,
    ready: torch.cuda.Event,
) -> tuple[torch.cuda.Event, torch.cuda.Event]:
    with torch.cuda.stream(stream):
        stream.wait_event(ready)
        features.record_stream(stream)
        begin = torch.cuda.Event(enable_timing=True)
        begin.record(stream)
        target.copy_(features, non_blocking=True)
        complete = torch.cuda.Event(enable_timing=True)
        complete.record(stream)
    return begin, complete


def _pinned_features(
    features: Tensor, context: dict, batch: tuple[int, int, int, int, int]
) -> NDArray[np.float64]:
    state = context["gpu_state"]
    host = state.get("feature_host")
    if host is None or host.shape[0] < len(features):
        host = torch.empty(
            features.shape, dtype=torch.float64, pin_memory=True
        )
        state["feature_host"] = host
    target = host[: len(features)]
    ready = torch.cuda.Event()
    ready.record(torch.cuda.current_stream(features.device))
    stream = state["feature_stream"]
    try:
        begin, end = _copy_feature_rows(features, target, stream, ready)
        _record_device_event(
            state, "feature_download", begin, end, context["metrics"], batch
        )
        end.synchronize()
    except BaseException as primary:
        try:
            stream.synchronize()
        except BaseException as cleanup:
            if select_failure(primary, [cleanup]) is not cleanup:
                raise primary from cleanup
            raise
        raise
    return target.numpy()


def _host_frame(
    features: NDArray[np.float64] | Tensor,
    context: dict,
    *,
    batch_start: int,
    batch_size: int,
    window_rows: int,
) -> Frame:
    def download() -> NDArray[np.float64]:
        if not isinstance(features, Tensor):
            return features
        if not features.is_cuda:
            return features.numpy()
        state = context["gpu_state"]
        if state["pinned"]:
            batch = _batch_progress(batch_start, batch_size, window_rows)
            values = _pinned_features(features, context, batch)
        else:
            values = features.cpu().numpy()
        drain_device_events(state)
        return values

    rows = _run_progress_stage(
        "feature_download",
        context,
        download,
        batch_start=batch_start,
        batch_size=batch_size,
        window_rows=window_rows,
    )

    def make_frame() -> Frame:
        columns = context["source_contract"]["feature_names"]
        return Frame(rows, columns=columns, copy=False)

    return _run_progress_stage(
        "dataframe",
        context,
        make_frame,
        batch_start=batch_start,
        batch_size=batch_size,
        window_rows=window_rows,
    )


def _window_features(
    values: NDArray[np.generic] | Tensor, context: dict, *, gpu: bool
) -> tuple[NDArray[np.intp] | Tensor, NDArray[np.float64] | Tensor]:
    source, options = context["source_contract"], context.get("options") or {}
    bands, target = len(source["feature_names"]), context["target_lulc"]
    raw_gpu = gpu and options.get("raw_gpu")
    if not raw_gpu:
        valid = (source["nodata"], *source["valid_lulc"])
        _need(
            np.isin(values[bands], valid).all(),
            "源窗口包含未知LULC值",
            ValueError,
        )

    def prepare() -> (
        tuple[NDArray[np.intp], NDArray[np.float64]] | tuple[Tensor, Tensor]
    ):
        if raw_gpu:
            reuse = options.get("reuse_buffers", False)
            return prepare_gpu_features(
                values, context["gpu_state"], target, reuse
            )
        host = np.asarray(values)
        return prepare_features(
            host[:bands], host[bands], target, source_contract=source
        )

    return _run_window_stage("feature_preparation", context, prepare)


def _batch_progress(
    batch_start: int, batch_size: int, window_rows: int
) -> tuple[int, int, int, int, int]:
    return (
        batch_start // batch_size + 1,
        -(-window_rows // batch_size),
        min(batch_size, window_rows - batch_start),
        batch_start,
        window_rows,
    )


def _device_action(
    name: str,
    state: dict,
    batch: tuple[int, int, int, int, int] | None,
    action: Callable[[], T],
) -> Callable[[], T]:
    if state["device"].type != "cuda":
        return action
    start = torch.cuda.Event(enable_timing=True)

    def record_end(*, required: bool) -> None:
        try:
            end = torch.cuda.Event(enable_timing=True)
            end.record(torch.cuda.current_stream(state["device"]))
            _record_device_event(
                state, name, start, end, state["metrics"], batch
            )
        except BaseException:
            if not required:
                _quiet(
                    lambda: logger.warning(
                        "GPU timing cleanup failed", exc_info=True
                    )
                )
                return
            raise

    def run() -> T:
        start.record(torch.cuda.current_stream(state["device"]))
        try:
            result = action()
        except BaseException:
            record_end(required=False)
            raise
        record_end(required=True)
        return result

    return run


def _upload_raw(tensor: Tensor, state: dict, reuse: bool) -> Tensor:
    if not reuse or tensor.device == state["device"]:
        return tensor.to(device=state["device"], dtype=torch.int8)
    raw = state.get("raw_buffer")
    if raw is None or raw.shape != tensor.shape:
        raw = torch.empty(
            tensor.shape, dtype=torch.int8, device=state["device"]
        )
        state["raw_buffer"] = raw
    raw.copy_(tensor)
    return raw


def prepare_gpu_features(
    values: object, state: dict, target_lulc: int, reuse_buffers: bool
) -> tuple[Tensor, Tensor]:
    """在目标设备上筛选、反量化及归一化窗口特征."""
    source = state["source_contract"]
    tensor = torch.as_tensor(values)

    def measure(name: str, action: Callable[[], T]) -> T:
        return _run_window_stage(
            name, state, _device_action(name, state, None, action)
        )

    raw = measure(
        "data_upload", partial(_upload_raw, tensor, state, reuse_buffers)
    )
    bands = len(source["feature_names"])
    lulc = raw[bands]
    allowed = lulc == source["nodata"]
    for value in source["valid_lulc"]:
        allowed |= lulc == value
    _need(allowed.all(), "源窗口包含未知LULC值", ValueError)

    def filter_pixels() -> tuple[Tensor, Tensor]:
        aef = raw[:bands]
        mask = (lulc == target_lulc) & (aef != source["nodata"]).all(0)
        positions = mask.flatten().nonzero().flatten()
        return positions, aef.reshape(bands, -1)[:, positions].T

    positions, rows = measure("pixel_filter", filter_pixels)

    def dequantize() -> Tensor:
        scaled = rows.double()
        return torch.sign(scaled) * (scaled / AEF_DEQUANTIZATION_SCALE) ** 2

    features = measure("dequantize", dequantize)

    def normalize() -> tuple[Tensor, Tensor]:
        norms = torch.linalg.vector_norm(features, ord=2, dim=1)
        valid = torch.isfinite(norms) & (norms > 0)
        return positions[valid], features[valid] / norms[valid, None]

    return measure("l2_normalize", normalize)


def _predict_window(
    values: NDArray[np.generic] | Tensor, context: dict, *, gpu: bool
) -> dict:
    metrics: dict[str, dict[str, float]] = {"wall_s": {}, "device_ms": {}}
    context = {
        **context,
        "metrics": metrics,
        "window_index": context.get("window_index"),
    }
    options, state = context.get("options") or {}, context.get("gpu_state")
    if state is not None:
        state.update(
            metrics=metrics,
            source_relative=context.get("source_relative"),
            window_index=context.get("window_index"),
            window_geometry=context.get("window_geometry"),
        )
    positions, features = _window_features(values, context, gpu=gpu)
    encoding = context["encoding_contract"]
    labels = list(context["class_codes"].values())
    codes: NDArray[np.generic] | Tensor = np.array(
        labels, dtype=encoding["dtype"]
    )
    shape = (len(labels) + 1, *values.shape[1:])
    post = bool(gpu and options.get("post_gpu"))
    encoded: NDArray[np.generic] | Tensor
    if post:
        device = context["gpu_state"]["device"]
        positions = torch.as_tensor(positions, device=device)
        codes = torch.as_tensor(codes, device=device)
        encoded = codes.new_full(shape, encoding["nodata"])
    else:
        if isinstance(positions, Tensor):
            positions = positions.cpu().numpy()
        encoded = np.full(shape, encoding["nodata"], dtype=encoding["dtype"])
    _predict_batches((encoded, positions, features, codes), context, post=post)
    if isinstance(encoded, Tensor) and not options.get("return_device"):
        encoded = encoded.cpu().numpy()
    if state is not None:
        drain_device_events(state)
    count = len(positions)
    logger.info(
        _WINDOW_SUMMARY,
        context.get("source_relative"),
        context.get("window_index"),
        context.get("window_geometry"),
        count,
        -(-count // context["batch_size"]),
    )
    return {
        "encoded": encoded,
        "valid_pixels": count,
        "metrics": metrics,
        "device_events": _window_events(state, metrics),
    }


def _predict_batches(arrays: tuple, context: dict, *, post: bool) -> None:
    window_rows = len(arrays[1])
    for start in range(0, window_rows, context["batch_size"]):
        _encode_batch(arrays, context, start, window_rows, post)


def _encode_batch(
    arrays: tuple, context: dict, start: int, count: int, post: bool
) -> None:
    encoded, positions, features, codes = arrays
    size = context["batch_size"]
    batch = _batch_progress(start, size, count)
    rows = slice(start, start + size)
    data = _host_frame(
        features[rows],
        context,
        batch_start=start,
        batch_size=size,
        window_rows=count,
    )
    probabilities: NDArray[np.float64] | Tensor = predict_batch(
        data, context, batch_index=batch[0], batch_start=start
    )

    def measure(name: str, action: Callable[[], T]) -> T:
        work = (
            _device_action(name, context["gpu_state"], batch, action)
            if post
            else action
        )
        return _run_progress_stage(
            name,
            context,
            work,
            batch_start=start,
            batch_size=size,
            window_rows=count,
        )

    if post:
        probabilities = measure(
            "probability_upload",
            partial(
                torch.as_tensor,
                probabilities,
                dtype=torch.float64,
                device=context["gpu_state"]["device"],
            ),
        )

    def encode() -> None:
        output = encoded.reshape(len(codes) + 1, -1)
        subset = positions[rows]
        output[-1, subset] = codes[probabilities.argmax(1)]
        packed = (
            probabilities * context["encoding_contract"]["scale"]
        ).round()
        output[:-1, subset] = (
            packed.to(output.dtype)
            if isinstance(packed, Tensor)
            else packed.astype(output.dtype)
        ).T

    measure("encoding", encode)
    if post:
        drain_device_events(context["gpu_state"])
    completed = min(start + size, count)
    logger.info(
        _BATCH_COMPLETE,
        context.get("source_relative"),
        context.get("window_index"),
        context.get("window_geometry"),
        *batch,
        completed,
        count,
    )


def process_window(
    predictor: TabularPredictor,
    aef_window: NDArray[np.generic],
    lulc_window: NDArray[np.generic],
    context: dict,
) -> NDArray[np.generic]:
    """通过 CPU 特征与原生模型返回窗口的编码影像."""
    values = np.concatenate((aef_window, lulc_window[None]), axis=0)
    call = {**context, "predictor": predictor}
    return _predict_window(values, call, gpu=False)["encoded"]


def process_gpu_window(
    values: NDArray[np.generic] | Tensor, context: dict
) -> dict:
    """通过独立 GPU 运行时及普通 pandas 原生模型完成窗口推理."""
    return _predict_window(values, context, gpu=True)


def run_window(values: NDArray[np.generic] | Tensor, context: dict) -> dict:
    """按通用 GPU 选项处理窗口."""
    options = context.get("options") or {}
    if options.get("raw_gpu") or options.get("post_gpu"):
        return process_gpu_window(values, context)
    return _predict_window(values, context, gpu=False)
