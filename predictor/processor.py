"""模型无关的 CPU/GPU 特征、原生预测、随机隔离与概率编码."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextlib import suppress
from hashlib import sha256
from importlib import import_module
import json
import logging
from pathlib import Path
import random
import sys
from typing import Any

from autogluon.tabular import TabularPredictor
import numpy as np
from numpy import ndarray as array
import pandas as pd
from pandas import DataFrame as Frame

from predictor import diagnostic_stage

AUTOGLUON_VERBOSITY = 4
AEF_DEQUANTIZATION_SCALE, PROBABILITY_SUM_ATOL = 127.5, 1e-5
logger = logging.getLogger(__name__)


def _need(valid: Any, message: str, exception: type = ValueError) -> None:
    if not valid:
        raise exception(message)


def log_cuda_memory(stage: str, reset_peak: bool = False) -> None:
    """记录已初始化 CUDA 的进程显存；诊断失败不覆盖推理错误."""
    try:
        cuda = import_module("torch").cuda
        if cuda.is_initialized():
            if reset_peak:
                cuda.reset_peak_memory_stats()
            logger.info(
                "CUDA memory: stage=%s scope=PyTorch-process bytes "
                "allocated=%s reserved=%s max_allocated=%s",
                stage,
                cuda.memory_allocated(),
                cuda.memory_reserved(),
                cuda.max_memory_allocated(),
            )
    except Exception:
        with suppress(Exception):
            logger.warning(
                "CUDA memory diagnostics failed: %s", stage, exc_info=True
            )


def is_unrecoverable_cuda_error(error: BaseException) -> bool:
    """判断错误是否代表不可恢复的 CUDA 执行故障."""
    oom = import_module("torch").cuda.OutOfMemoryError
    markers = (
        "cuda error|device-side assert|illegal memory access|"
        "cublas_status_execution_failed|cudnn_status_execution_failed"
    )
    fatal = isinstance(error, RuntimeError) and not isinstance(error, oom)
    return fatal and any(
        value in str(error).lower() for value in markers.split("|")
    )


def load_model(model_path: Path, source_contract: dict) -> tuple:
    """加载部署包并按其原生类别顺序生成输出编码."""
    torch = import_module("torch")
    _need(torch.cuda.is_available(), "CUDA is unavailable", RuntimeError)
    logger.info("Model: %s; GPU: %s", model_path, torch.cuda.get_device_name())
    with _random_scope(42):
        predictor = TabularPredictor.load(
            str(model_path), verbosity=AUTOGLUON_VERBOSITY
        )
    log_cuda_memory("after_load")
    _need(predictor.problem_type == "multiclass", "模型必须为 multiclass")
    _need(
        tuple(predictor.features()) == tuple(source_contract["feature_names"]),
        "特征须为 A00-A63",
    )
    labels = list(predictor.class_labels)
    _need(
        len(labels) >= 2
        and all(isinstance(value, str) and value for value in labels),
        "类别必须包含至少两个非空字符串标签",
    )
    _need(len(set(labels)) == len(labels), "类别标签必须唯一")
    _need(
        len(labels) - ("background" in labels) <= 32767,
        "Class codes exceed int16 capacity",
    )
    numbers = iter(range(1, len(labels) + 1))
    return predictor, {
        value: 0 if value == "background" else next(numbers)
        for value in labels
    }


@contextmanager
def _random_scope(seed: int) -> Iterator[None]:
    torch = import_module("torch")
    before = random.getstate(), np.random.get_state()
    devices = (
        list(range(torch.cuda.device_count()))
        if torch.cuda.is_available()
        else []
    )
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            yield
    finally:
        random.setstate(before[0])
        np.random.set_state(before[1])


def prepare_prediction(
    predictor: Any,
    config: dict,
    dataset_tags: dict,
    class_codes: dict,
    *,
    source_contract: dict,
) -> dict:
    """通过原生持久化接口准备模型，保留其全部变换和校准."""
    dataset_tags.update(
        inference_backend="native_predict_proba",
        inference_preprocessing="float64_dequantize_l2",
        inference_features=json.dumps(list(source_contract["feature_names"])),
    )
    with diagnostic_stage("model_preparation", classes=list(class_codes)):
        with _random_scope(int(config.get("BASE_SEED", 42))):
            persisted = predictor.persist(
                models="best",
                with_ancestors=True,
                max_memory=config["PERSIST_MAX_MEMORY"],
            )
    resident = predictor.model_names(persisted=True)
    logger.info(
        "Persist returned: %s; final resident models: %s", persisted, resident
    )
    if not resident:
        logger.warning("No models are resident in memory after persist")
    logger.info("Best=%s; class codes=%s", predictor.model_best, class_codes)
    return {"predict_proba_fn": predictor.predict_proba}


def prepare_runtime(source_contract: dict, options: dict) -> dict:
    """创建仅含设备和通用缓冲的运行时，不保存模型状态."""
    torch = import_module("torch")
    device = torch.device(
        options.get(
            "device",
            "cuda:0"
            if options.get("raw_gpu") or options.get("post_gpu")
            else "cpu",
        )
    )
    cuda = device.type == "cuda"
    return dict(
        device=device,
        source_contract=source_contract.copy(),
        pinned=cuda and options.get("pinned", True),
        feature_stream=torch.cuda.Stream(device=device) if cuda else None,
        events=[],
        event_peak=0,
    )


def _details(context: dict, **extra: object) -> dict:
    keys = ("source_relative", "window_index", "window_geometry")
    return {key: context.get(key) for key in keys} | extra


@contextmanager
def _wall_stage(name: str, context: dict, **details: object) -> Iterator[None]:
    metrics = context.setdefault("metrics", dict(wall_s={}, device_ms={}))
    elapsed = {}
    try:
        with diagnostic_stage(name, clock="host_wall", **details) as elapsed:
            yield
    finally:
        metrics["wall_s"][name] = metrics["wall_s"].get(
            name, 0.0
        ) + elapsed.get("seconds", 0.0)


@contextmanager
def _device_stage(name: str, state: dict, details: dict) -> Iterator[None]:
    torch = import_module("torch")
    cuda = state["device"].type == "cuda"
    start = torch.cuda.Event(enable_timing=True) if cuda else None
    with _wall_stage(name, state, **details):
        if start is not None:
            start.record(torch.cuda.current_stream(state["device"]))
        try:
            yield
        finally:
            if start is not None:
                primary = sys.exc_info()[1]
                try:
                    end = torch.cuda.Event(enable_timing=True)
                    end.record(torch.cuda.current_stream(state["device"]))
                    state["events"].append(
                        (name, start, end, details, state["metrics"])
                    )
                    state["event_peak"] = max(
                        state["event_peak"], len(state["events"])
                    )
                except BaseException:
                    if primary is None:
                        raise
                    with suppress(Exception):
                        logger.warning(
                            "GPU timing cleanup failed", exc_info=True
                        )


def _drain_events(state: dict) -> None:
    pending = []
    for name, start, end, details, metrics in state["events"]:
        if end.query():
            milliseconds = start.elapsed_time(end)
            metrics["device_ms"][name] = (
                metrics["device_ms"].get(name, 0.0) + milliseconds
            )
            logger.info(
                "GPU stage complete: stage=%s clock=cuda_event "
                "device_ms=%.6f %s",
                name,
                milliseconds,
                details,
            )
        else:
            pending.append((name, start, end, details, metrics))
    state["events"][:] = pending


def _features(
    aef: Any,
    lulc: Any,
    target: int,
    lib: Any,
    *,
    source_contract: dict,
    state: dict | None = None,
) -> tuple:
    bands = len(source_contract["feature_names"])

    def stage(name: str) -> Any:
        return (
            diagnostic_stage(name)
            if state is None
            else _device_stage(name, state, state.get("details", {}))
        )

    with stage("pixel_filter"):
        mask = (
            (lulc == target) & (aef != source_contract["nodata"]).all(0)
        ).reshape(-1)
        positions = (
            np.flatnonzero(mask) if lib is np else mask.nonzero().flatten()
        )
        rows = aef.reshape(bands, -1)[:, positions].T
    with stage("dequantize"):
        raw = rows.astype(np.float64) if lib is np else rows.double()
        features = lib.sign(raw) * (raw / AEF_DEQUANTIZATION_SCALE) ** 2
    with stage("l2_normalize"):
        norms = (
            np.linalg.norm(features, axis=1)
            if lib is np
            else lib.linalg.vector_norm(features, ord=2, dim=1)
        )
        valid = lib.isfinite(norms) & (norms > 0)
        features = features[valid]
        features /= norms[valid, None]
    return positions[valid], features


def prepare_features(
    aef: array, lulc: array, target_lulc: int, *, source_contract: dict
) -> tuple:
    """筛选目标像元，返回位置及 float64 反量化归一化特征."""
    with np.errstate(over="ignore", invalid="ignore"):
        return _features(
            aef, lulc, target_lulc, np, source_contract=source_contract
        )


def prepare_gpu_features(
    values: Any, state: dict, target_lulc: int, reuse_buffers: bool = False
) -> tuple:
    """上传原始窗口并在设备筛选、反量化及归一化特征."""
    torch, source = import_module("torch"), state["source_contract"]
    tensor = torch.as_tensor(values)
    with _device_stage("data_upload", state, state.get("details", {})):
        if reuse_buffers and tensor.device != state["device"]:
            raw = state.get("raw_buffer")
            if raw is None or raw.shape != tensor.shape:
                raw = torch.empty(
                    tensor.shape, dtype=torch.int8, device=state["device"]
                )
                state["raw_buffer"] = raw
            raw.copy_(tensor)
        else:
            raw = tensor.to(device=state["device"], dtype=torch.int8)
    bands = len(source["feature_names"])
    lulc = raw[bands]
    valid = lulc == source["nodata"]
    for value in source["valid_lulc"]:
        valid |= lulc == value
    _need(valid.all(), "源窗口包含未知LULC值")
    return _features(
        raw[:bands],
        lulc,
        target_lulc,
        torch,
        source_contract=source,
        state=state,
    )


def validate_probabilities(
    result: Any, index: pd.Index, class_codes: dict
) -> array:
    """检查概率表的索引、类别顺序、范围与行和."""
    _need(isinstance(result, Frame), "predict_proba 必须返回 DataFrame")
    _need(
        result.index.equals(index)
        and result.shape == (len(index), len(class_codes)),
        "Probability shape/index mismatch",
    )
    _need(list(result.columns) == list(class_codes), "概率列须按模型顺序排列")
    probabilities = result.to_numpy(dtype=np.float64)
    _need(
        ((probabilities >= 0) & (probabilities <= 1)).all(),
        "概率必须有限并位于 [0,1]",
    )
    _need(
        np.allclose(
            probabilities.sum(1), 1, atol=PROBABILITY_SUM_ATOL, rtol=0
        ),
        "概率行和必须为 1",
    )
    return probabilities


def predict_batch(data: Frame, context: dict, *, batch_index: int) -> array:
    """隔离稳定批次随机状态，调用原生接口并核对概率合同."""
    identity = _details(
        context,
        batch_index=batch_index,
        batch_start=context.get("batch_start", 0),
        batch_rows=len(data),
        seed_protocol=context.get("seed_protocol", "sha256-v1"),
        base_seed=context.get("base_seed", 42),
    )
    seed = int.from_bytes(
        sha256(
            json.dumps(
                identity, sort_keys=True, separators=(",", ":")
            ).encode()
        ).digest()[:4],
        "big",
    )
    with _random_scope(seed):
        with _wall_stage("predict_proba", context, **identity):
            native = (
                context.get("predict_proba_fn")
                or context["predictor"].predict_proba
            )
            probabilities = native(data, as_multiclass=True)
    with _wall_stage("probability_validation", context, **identity):
        return validate_probabilities(
            probabilities, data.index, context["class_codes"]
        )


@contextmanager
def _stream_guard(stream: Any) -> Iterator[None]:
    try:
        yield
    except BaseException:
        with suppress(BaseException):
            stream.synchronize()
        raise


def _host_frame(features: Any, context: dict, details: dict) -> Frame:
    torch = import_module("torch")
    state = context.get("gpu_state")
    with _wall_stage("feature_download", context, **details):
        if isinstance(features, torch.Tensor) and features.is_cuda:
            if state["pinned"]:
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
                with _stream_guard(stream):
                    with torch.cuda.stream(stream):
                        stream.wait_event(ready)
                        features.record_stream(stream)
                        begin = torch.cuda.Event(enable_timing=True)
                        begin.record(stream)
                        target.copy_(features, non_blocking=True)
                        complete = torch.cuda.Event(enable_timing=True)
                        complete.record(stream)
                    state["events"].append(
                        (
                            "feature_download",
                            begin,
                            complete,
                            details,
                            context["metrics"],
                        )
                    )
                    state["event_peak"] = max(
                        state["event_peak"], len(state["events"])
                    )
                    complete.synchronize()
                features = target.numpy()
            else:
                features = features.cpu().numpy()
            _drain_events(state)
        elif isinstance(features, torch.Tensor):
            features = features.numpy()
    with _wall_stage("dataframe", context, **details):
        return Frame(
            features,
            columns=context["source_contract"]["feature_names"],
            copy=False,
        )


def _encode(
    encoded: Any,
    positions: Any,
    probabilities: Any,
    codes: Any,
    *,
    context: dict,
) -> None:
    encoded[-1, positions] = codes[probabilities.argmax(1)]
    packed = (probabilities * context["encoding_contract"]["scale"]).round()
    encoded[:-1, positions] = (
        packed.astype(encoded.dtype)
        if hasattr(packed, "astype")
        else packed.to(dtype=encoded.dtype)
    ).T


def _predict_window(values: Any, context: dict, *, gpu: bool) -> dict:
    context = dict(context, metrics=dict(wall_s={}, device_ms={}))
    torch, source = import_module("torch"), context["source_contract"]
    options, state = context.get("options") or {}, context.get("gpu_state")
    if state is not None:
        state.update(details=_details(context), metrics=context["metrics"])
    bands = len(source["feature_names"])
    if not (gpu and options.get("raw_gpu")):
        _need(
            np.isin(
                values[bands], (source["nodata"], *source["valid_lulc"])
            ).all(),
            "源窗口包含未知LULC值",
        )
    with _wall_stage("feature_preparation", context, **_details(context)):
        positions, features = (
            prepare_gpu_features(
                values,
                state,
                context["target_lulc"],
                options.get("reuse_buffers", False),
            )
            if gpu and options.get("raw_gpu")
            else prepare_features(
                values[:bands],
                values[bands],
                context["target_lulc"],
                source_contract=source,
            )
        )
    post = bool(gpu and options.get("post_gpu"))
    shape = (len(context["class_codes"]) + 1, *values.shape[1:])
    encoding = context["encoding_contract"]
    codes = np.array(
        list(context["class_codes"].values()), dtype=encoding["dtype"]
    )
    if post:
        positions = torch.as_tensor(positions, device=state["device"])
        codes = torch.as_tensor(codes, device=state["device"])
        encoded = torch.full(
            shape,
            encoding["nodata"],
            dtype=getattr(torch, encoding["dtype"]),
            device=state["device"],
        )
    else:
        positions = (
            positions.cpu().numpy()
            if isinstance(positions, torch.Tensor)
            else positions
        )
        encoded = np.full(shape, encoding["nodata"], dtype=encoding["dtype"])
    _predict_batches((encoded, positions, features, codes), context, post=post)
    if post and not options.get("return_device"):
        encoded = encoded.cpu().numpy()
    if state is not None:
        _drain_events(state)
    logger.info(
        "Window inference summary: %s valid_pixels=%s batches=%s",
        _details(context),
        len(positions),
        -(-len(positions) // context["batch_size"]),
    )
    context["device_events"] = (
        []
        if state is None
        else [(event[0], event[1], event[2]) for event in state["events"]]
    )
    if state is not None:
        state["events"].clear()
    return dict(
        encoded=encoded,
        valid_pixels=len(positions),
        metrics=context["metrics"],
        device_events=context["device_events"],
    )


def _predict_batches(
    arrays: tuple,
    context: dict,
    *,
    post: bool,
) -> None:
    encoded, positions, features, codes = arrays
    size = context["batch_size"]
    for index, start in enumerate(range(0, len(positions), size), 1):
        rows = slice(start, start + size)
        call = dict(context, batch_start=start, batch_rows=len(features[rows]))
        details = _details(
            call,
            batch_index=index,
            total_batches=-(-len(positions) // size),
            rows=call["batch_rows"],
            completed_rows=start,
            window_rows=len(positions),
        )
        data = _host_frame(features[rows], call, details)
        probabilities = predict_batch(data, call, batch_index=index)
        if post:
            with _device_stage(
                "probability_upload", context["gpu_state"], details
            ):
                probabilities = import_module("torch").as_tensor(
                    probabilities,
                    dtype=import_module("torch").float64,
                    device=context["gpu_state"]["device"],
                )
            with _device_stage("encoding", context["gpu_state"], details):
                _encode(
                    encoded.reshape(len(codes) + 1, -1),
                    positions[rows],
                    probabilities,
                    codes,
                    context=context,
                )
        else:
            with _wall_stage("encoding", context, **details):
                _encode(
                    encoded.reshape(len(codes) + 1, -1),
                    positions[rows],
                    probabilities,
                    codes,
                    context=context,
                )
        if post:
            _drain_events(context["gpu_state"])
        logger.info(
            "Batch complete: %s completed_rows=%s/%s",
            details,
            min(start + size, len(positions)),
            len(positions),
        )


def process_window(
    predictor: Any, aef_window: array, lulc_window: array, context: dict
) -> array:
    """通过 CPU 特征与原生模型处理一个窗口，返回编码影像."""
    values = np.concatenate((aef_window, lulc_window[None]), axis=0)
    return _predict_window(
        values, dict(context, predictor=predictor), gpu=False
    )["encoded"]


def process_gpu_window(values: Any, context: dict) -> dict:
    """通过独立 GPU 运行时及普通 pandas 原生模型完成窗口推理."""
    return _predict_window(values, context, gpu=True)


def run_window(values: Any, context: dict) -> dict:
    """按通用 GPU 选项处理窗口，不根据模型家族分派."""
    options = context.get("options") or {}
    if options.get("raw_gpu") or options.get("post_gpu"):
        return process_gpu_window(values, context)
    return _predict_window(values, context, gpu=False)
