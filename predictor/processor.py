"""HDD 光栅特征处理、已拟合折加载与 CPU/GPU 窗口推理."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextlib import suppress
from functools import partial
from importlib import import_module
import json
import logging
import os
from pathlib import Path
import time
from typing import Any

from autogluon.core.models import BaggedEnsembleModel
from autogluon.tabular import TabularPredictor
import numpy as np
from numpy import ndarray as array
import pandas as pd
from pandas import DataFrame as Frame

AUTOGLUON_VERBOSITY = 4
AEF_DEQUANTIZATION_SCALE, PROBABILITY_SUM_ATOL = 127.5, 1e-5
BOUNDS_THRESHOLD = 1e-7
logger = logging.getLogger(__name__)


def _need(valid: Any, message: str, exception: type = ValueError) -> None:
    if not valid:
        raise exception(message)


def _quiet(
    action: Callable[..., object], *args: object, **kwargs: object
) -> bool | None:
    with suppress(Exception):
        action(*args, **kwargs)
        return True


def _synchronize(sync: Callable | None, phase: str) -> None:
    if sync is not None:
        _quiet(logger.info, "CUDA sync begin: %s predict_proba", phase)
        sync()
        _quiet(logger.info, "CUDA sync end: %s predict_proba", phase)


@contextmanager
def _diagnostic_stage(
    name: str, diagnostics: dict, **details: object
) -> Iterator[dict[str, float]]:
    start, stats, status, sync = time.perf_counter(), {}, "failed", None
    _quiet(logger.info, "Stage begin: %s %s", name, details)
    if name == "predict_proba" and diagnostics.get("cuda_synchronize"):
        with suppress(Exception):
            cuda = import_module("torch").cuda
            sync = cuda.synchronize if cuda.is_initialized() else None
    try:
        for phase in ("before", "after"):
            _synchronize(sync, phase)
            if phase == "before":
                yield stats
        status = "end"
    finally:
        elapsed = stats["seconds"] = time.perf_counter() - start
        _quiet(
            logger.info,
            "Stage %s: %s elapsed=%.6fs %s",
            status,
            name,
            elapsed,
            details,
        )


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
                *(
                    getattr(cuda, n)()
                    for n in (
                        "memory_allocated",
                        "memory_reserved",
                        "max_memory_allocated",
                    )
                ),
            )
    except Exception:
        with suppress(Exception):
            logger.warning(
                "CUDA memory diagnostics failed: %s", stage, exc_info=True
            )


def is_unrecoverable_cuda_error(error: BaseException) -> bool:
    """判断错误是否代表不可恢复的 CUDA 执行故障."""
    oom = import_module("torch").cuda.OutOfMemoryError
    markers = "cuda error|device-side assert|illegal memory access|"
    markers += "cublas_status_execution_failed|cudnn_status_execution_failed"
    fatal = isinstance(error, RuntimeError) and not isinstance(error, oom)
    return fatal and any(s in str(error).lower() for s in markers.split("|"))


def load_model(model_path: Path, source_contract: dict) -> tuple:
    """加载模型并按其类别顺序生成输出编码."""
    torch = import_module("torch")
    _need(torch.cuda.is_available(), "CUDA is unavailable", RuntimeError)
    logger.info("Model: %s; GPU: %s", model_path, torch.cuda.get_device_name())
    verbosity = AUTOGLUON_VERBOSITY
    _quiet(logger.info, "AutoGluon model load verbosity: %s", verbosity)
    predictor = TabularPredictor.load(str(model_path), verbosity=verbosity)
    log_cuda_memory("after_load")
    _need(predictor.problem_type == "multiclass", "模型必须为 multiclass")
    features = tuple(source_contract["feature_names"])
    _need(tuple(predictor.features()) == features, "特征须为 A00-A63")
    labels = list(predictor.class_labels)
    _need(
        len(labels) >= 2 and all(isinstance(s, str) and s for s in labels),
        "类别必须包含至少两个非空字符串标签",
    )
    _need(len(set(labels)) == len(labels), "类别标签必须唯一")
    _need(
        len(labels) - ("background" in labels) <= 32767,
        "Class codes exceed int16 capacity",
    )
    numbers = iter(range(1, len(labels) + 1))
    codes = {s: 0 if s == "background" else next(numbers) for s in labels}
    return predictor, codes


def prepare_prediction(
    predictor: Any,
    config: dict,
    dataset_tags: dict,
    class_codes: dict,
    *,
    source_contract: dict,
) -> dict:
    """准备指定已有折或常驻模型，并更新推理标签."""
    diagnostics = config.get("diagnostics") or {}
    if path := os.getenv("PREDICTOR_SELECTION"):
        selection = json.loads(Path(path).read_text(encoding="utf-8"))
        with _diagnostic_stage("load_selected", diagnostics, selection=path):
            state = load_selected(
                predictor, selection, source_contract=source_contract
            )
        state["selection"] = selection
        dataset_tags.update(state["metadata"])
        logger.info("Selected existing model: %s", state["metadata"])
        callback = partial(predict_proba, state)
        return dict(predict_proba_fn=callback, processor_state=state)
    limit = config["PERSIST_MAX_MEMORY"]
    with _diagnostic_stage("persist", diagnostics, max_memory=limit):
        persisted = predictor.persist(
            models="best", with_ancestors=True, max_memory=limit
        )
    resident = predictor.model_names(persisted=True)
    logger.info(
        "Persist returned: %s; final resident models: %s", persisted, resident
    )
    log_cuda_memory("after_persist")
    if not resident:
        logger.warning("No models are resident in memory after persist")
    logger.info("Best=%s; class codes=%s", predictor.model_best, class_codes)
    return {"predict_proba_fn": None, "processor_state": None}


def _features(
    aef: Any, lulc: Any, target: int, lib: Any, *, source_contract: dict
) -> tuple:
    bands = len(source_contract["feature_names"])
    nodata = source_contract["nodata"]
    mask = ((lulc == target) & (aef != nodata).all(0)).reshape(-1)
    pos = np.flatnonzero(mask) if lib is np else mask.nonzero().flatten()
    rows = aef.reshape(bands, -1)[:, pos].T
    raw = rows.astype(np.float64) if lib is np else rows.double()
    x = lib.sign(raw) * (raw / AEF_DEQUANTIZATION_SCALE) ** 2
    norms = (
        np.linalg.norm(x, axis=1)
        if lib is np
        else lib.linalg.vector_norm(x, ord=2, dim=1)
    )
    valid = lib.isfinite(norms) & (norms > 0)
    x = x[valid]
    x /= norms[valid, None]
    return pos[valid], x


def prepare_features(
    aef: array,
    lulc: array,
    target_lulc: int,
    *,
    source_contract: dict,
) -> tuple:
    """筛选目标像元并返回位置及归一化的浮点特征."""
    with np.errstate(over="ignore", invalid="ignore"):
        return _features(
            aef, lulc, target_lulc, np, source_contract=source_contract
        )


def prepare_gpu_features(
    values: Any, state: dict, target_lulc: int, reuse_buffers: bool = False
) -> tuple:
    """上传原始窗口，在设备上筛选并归一化特征."""
    source_contract, torch = state["source_contract"], import_module("torch")
    source = torch.as_tensor(values)
    if reuse_buffers:
        raw = state.get("_window_raw_buffer")
        if raw is None or raw.shape != source.shape:
            raw = torch.empty(
                source.shape, dtype=torch.int8, device=state["device"]
            )
            state["_window_raw_buffer"] = raw
        raw.copy_(source, non_blocking=False)
    else:
        raw = source.to(
            device=state["device"], dtype=torch.int8, non_blocking=False
        )
    bands = len(source_contract["feature_names"])
    aef, lulc = raw[:bands], raw[bands]
    valid = lulc == source_contract["nodata"]
    for value in source_contract["valid_lulc"]:
        valid |= lulc == value
    _need(valid.all(), "源窗口包含未知LULC值")
    return _features(
        aef, lulc, target_lulc, torch, source_contract=source_contract
    )


def validate_probabilities(
    result: Any, index: pd.Index, class_codes: dict
) -> array:
    """检查概率表的索引、类别顺序、范围与行和."""
    _need(isinstance(result, Frame), "predict_proba 必须返回 DataFrame")
    same_rows = result.index.equals(index)
    _need(
        same_rows and result.shape == (len(index), len(class_codes)),
        "Probability shape/index mismatch",
    )
    _need(list(result.columns) == list(class_codes), "概率列须按模型顺序排列")
    p = result.to_numpy(dtype=np.float64)
    _need(((p >= 0) & (p <= 1)).all(), "概率必须有限并位于 [0,1]")
    _need(
        np.allclose(p.sum(1), 1, atol=PROBABILITY_SUM_ATOL, rtol=0),
        "概率行和必须为 1",
    )
    return p


def _pack_probabilities(
    flat_result: Any,
    selected: Any,
    probabilities: Any,
    codes: Any,
    *,
    scale: int,
) -> None:
    flat_result[-1, selected] = codes[probabilities.argmax(1)]
    packed = (probabilities * scale).round()
    packed = (
        packed.astype(flat_result.dtype)
        if hasattr(packed, "astype")
        else packed.to(dtype=flat_result.dtype)
    )
    flat_result[:-1, selected] = packed.T


def process_window(
    predictor: Any,
    aef_window: array,
    lulc_window: array,
    context: dict,
) -> array:
    """按共享上下文分批编码窗口并记录阶段耗时."""
    class_codes, batch_size = context["class_codes"], context["batch_size"]
    encoding = context["encoding_contract"]
    diagnostics = context.get("diagnostics") or {}

    def batches(features: array, pos: array, out: array) -> dict:
        codes = np.array(list(class_codes.values()), dtype=encoding["dtype"])
        out = out.reshape(len(codes) + 1, -1)
        total = -(-len(pos) // batch_size)
        stages = "dataframe predict_proba probability_validation packing"
        timings = dict.fromkeys(stages.split(), 0.0)

        def timed(stage: str, fn: Callable, *args: Any, **kw: Any) -> Any:
            with _diagnostic_stage(stage, diagnostics, **details) as elapsed:
                value = fn(*args, **kw)
            timings[stage] += elapsed["seconds"]
            return value

        for i, start in enumerate(range(0, len(pos), batch_size), 1):
            details = dict(
                batch=i,
                total_batches=total,
                rows=min(batch_size, len(pos) - start),
                completed_window_rows=start,
                window_rows=len(pos),
            )
            rows = slice(start, start + batch_size)
            data = timed(
                "dataframe",
                Frame,
                features[rows],
                columns=context["source_contract"]["feature_names"],
            )
            fn = context.get("predict_proba_fn") or predictor.predict_proba
            pred = timed("predict_proba", fn, data, as_multiclass=True)
            timed(
                "packing",
                _pack_probabilities,
                out,
                pos[rows],
                timed(
                    "probability_validation",
                    validate_probabilities,
                    pred,
                    data.index,
                    class_codes,
                ),
                codes,
                scale=encoding["scale"],
            )
            _quiet(
                logger.info,
                "Batch complete: index=%s/%s rows=%s "
                "cumulative_window_rows=%s/%s",
                i,
                total,
                details["rows"],
                start + details["rows"],
                len(pos),
            )
        return dict(rows=len(pos), batches=total, batch_seconds=timings)

    with _diagnostic_stage("output_allocation", diagnostics) as allocated:
        result = np.full(
            (len(class_codes) + 1, *lulc_window.shape),
            encoding["nodata"],
            encoding["dtype"],
        )
    with _diagnostic_stage("feature_preparation", diagnostics) as prepared:
        pos, features = prepare_features(
            aef_window,
            lulc_window,
            context["target_lulc"],
            source_contract=context["source_contract"],
        )
    _quiet(
        logger.info,
        "Features ready: shape=%s dtype=%s nbytes=%s "
        "valid_rows=%s total_batches=%s",
        features.shape,
        features.dtype,
        features.nbytes,
        len(pos),
        -(-len(pos) // batch_size),
    )
    timings = batches(features, pos, result)
    timings.update(
        output_allocation=allocated["seconds"],
        feature_preparation=prepared["seconds"],
    )
    _quiet(logger.info, "Window inference summary: %s", timings)
    return result


def run_window(values: Any, context: dict) -> dict:
    """按配置分派窗口推理，返回编码影像及有效像元数."""
    opts = context.get("options") or {}
    gpu = opts.get("raw_gpu") or opts.get("post_gpu")
    if context.get("processor_state") is not None and gpu:
        return process_gpu_window(values, context)
    bands = len(context["source_contract"]["feature_names"])
    block = process_window(
        context["predictor"], values[:bands], values[bands], context
    )
    valid = int(
        np.count_nonzero(block[-1] != context["encoding_contract"]["nodata"])
    )
    return dict(encoded=block, valid_pixels=valid)


def _window_inputs(
    values: Any, context: dict, *, state: dict | None, options: dict
) -> tuple:
    source = context["source_contract"]
    if state is not None and options.get("raw_gpu"):
        return prepare_gpu_features(
            values,
            state,
            context["target_lulc"],
            options.get("reuse_buffers", False),
        )
    bands = len(source["feature_names"])
    allowed = (source["nodata"], *source["valid_lulc"])
    _need(np.isin(values[bands], allowed).all(), "源窗口包含未知LULC值")
    return prepare_features(
        values[:bands],
        values[bands],
        context["target_lulc"],
        source_contract=source,
    )


def _encoded_window(
    values: Any, positions: Any, codes: array, context: dict, *, post: bool
) -> tuple:
    torch, encoding = import_module("torch"), context["encoding_contract"]
    shape = (len(codes) + 1, *values.shape[1:])
    if post:
        device = context["processor_state"]["device"]
        positions = torch.as_tensor(positions, dtype=torch.long, device=device)
        codes = torch.as_tensor(
            codes, dtype=getattr(torch, encoding["dtype"]), device=device
        )
        return positions, codes, codes.new_full(shape, encoding["nodata"])
    if isinstance(positions, torch.Tensor):
        positions = positions.cpu().numpy()
    return (
        positions,
        codes,
        np.full(shape, encoding["nodata"], encoding["dtype"]),
    )


def _fill_window(
    arrays: tuple, context: dict, *, post: bool, reference_rows: int | None
) -> dict:
    encoded, positions, features, codes = arrays
    result = {"encoded": encoded}
    if reference_rows is not None:
        result["probabilities"] = np.empty((len(positions), len(codes)))
    for start in range(0, len(positions), context["batch_size"]):
        rows = slice(start, min(start + context["batch_size"], len(positions)))
        p = _window_probabilities(features[rows], context, post)
        _pack_probabilities(
            encoded.reshape(len(codes) + 1, -1),
            positions[rows],
            p,
            codes,
            scale=context["encoding_contract"]["scale"],
        )
        if "probabilities" in result:
            result["probabilities"][rows] = p.cpu().numpy() if post else p
    if post and not (context.get("options") or {}).get("return_device"):
        result["encoded"] = encoded.cpu().numpy()
    if "probabilities" in result:
        result["positions"] = positions.cpu().numpy() if post else positions
    return result


def process_gpu_window(
    values: Any, context: dict, reference_rows: int | None = None
) -> dict:
    """执行设备特征或概率处理，可返回审核所需参考概率."""
    torch, options = import_module("torch"), context.get("options") or {}
    state = context.get("processor_state")
    codes = np.array(
        list(context["class_codes"].values()),
        context["encoding_contract"]["dtype"],
    )
    _need(
        state is None or list(context["class_codes"]) == list(state["labels"]),
        "类别顺序不一致",
    )
    post = state is not None and options.get("post_gpu")
    with torch.inference_mode():
        pos, features = _window_inputs(
            values, context, state=state, options=options
        )
        count = len(pos)
        pos = pos[:reference_rows]
        pos, codes, encoded = _encoded_window(
            values, pos, codes, context, post=post
        )
        result = _fill_window(
            (encoded, pos, features, codes),
            context,
            post=post,
            reference_rows=reference_rows,
        )
        result["valid_pixels"] = count
    return result


def predict_reference(values: Any, context: dict, reference_rows: int) -> dict:
    """按实际部署后端重推参考样本并返回主机端结果."""
    options = context.get("options") or {}
    if context.get("processor_state") is not None and (
        options.get("raw_gpu") or options.get("post_gpu")
    ):
        call = dict(context, options={**options, "return_device": False})
        result = process_gpu_window(
            values, call, reference_rows=reference_rows
        )
        return {
            "positions": result["positions"],
            "probabilities": result["probabilities"],
        }
    source = context["source_contract"]
    bands = len(source["feature_names"])
    pos, features = prepare_features(
        values[:bands],
        values[bands],
        context["target_lulc"],
        source_contract=source,
    )
    pos, features = pos[:reference_rows], features[:reference_rows]
    if not len(pos):
        return {
            "positions": pos,
            "probabilities": np.empty((0, len(context["class_codes"]))),
        }
    frame = Frame(features, columns=source["feature_names"])
    fn = context.get("predict_proba_fn") or context["predictor"].predict_proba
    probabilities = validate_probabilities(
        fn(frame, as_multiclass=True), frame.index, context["class_codes"]
    )
    return {"positions": pos, "probabilities": probabilities}


def _window_probabilities(features: Any, ctx: dict, post: bool) -> Any:
    state = ctx.get("processor_state")
    if post:
        p = predict_child_gpu(state, features).double()
        valid = ((p >= 0) & (p <= 1)).all()
        valid &= (p.sum(1) - 1).abs().le(PROBABILITY_SUM_ATOL).all()
        _need(valid, "设备概率必须有限、位于[0,1]且逐行和为1")
        return p
    if state is None:
        fn = ctx.get("predict_proba_fn") or ctx["predictor"].predict_proba
        columns = ctx["source_contract"]["feature_names"]
        pred = fn(Frame(features, columns=columns), as_multiclass=True)
    else:
        pred = Frame(
            predict_child(
                state, features, state["batch_size"], state["precision"]
            ),
            columns=ctx["class_codes"],
        )
    return validate_probabilities(
        pred, pd.RangeIndex(len(features)), ctx["class_codes"]
    )


def load_selected(
    predictor: Any, selection: dict, *, source_contract: dict
) -> dict:
    """加载经身份核对的已有折并保存固定推理配置."""
    torch = import_module("torch")
    labels = list(predictor.class_labels)
    stamp = Path(predictor.path).parent.name
    identity = stamp, labels, tuple(predictor.features())
    expected = selection["model_timestamp"], list(selection["labels"])
    _need(
        identity == (*expected, tuple(source_contract["feature_names"])),
        "折身份错误",
        RuntimeError,
    )
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = (
        False
    )
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(42)
    bag = BaggedEnsembleModel.load(
        str(Path(predictor.path) / "models" / selection["model"])
    )
    fitted = bag.load_child(bag.models[selection["child_index"]])
    _need(fitted.name == selection["child"], "折成员不匹配", RuntimeError)
    state = prepare_child(fitted, source_contract=source_contract)
    _need(
        torch.device(state["device"]).type == "cuda",
        "折未使用 CUDA",
        RuntimeError,
    )
    size, precision = selection["batch_size"], selection["precision"]
    tags = {k: selection[k] for k in ("model", "child", "precision")}
    tags.update(batch_size=str(size), preprocessing="fitted_quantiles_on_gpu")
    tags.update(torch_threads="8", tf32="disabled", random_seed="42")
    state.update(labels=labels, precision=precision, batch_size=size)
    state["metadata"] = {f"inference_{k}": v for k, v in tags.items()}
    return state


def predict_proba(
    state: dict, data: Frame, as_multiclass: bool = True
) -> Frame:
    """以兼容预测器的接口返回既定多类别概率表."""
    _ = as_multiclass
    columns = list(state["source_contract"]["feature_names"])
    p = predict_child(
        state,
        data.loc[:, columns].to_numpy(),
        state["batch_size"],
        state["precision"],
    )
    return Frame(p, index=data.index, columns=state["labels"])


def prepare_child(fitted_child: Any, *, source_contract: dict) -> dict:
    """通过公开预处理接口读取特征顺序，并建立已有折的设备张量."""
    torch, norm = import_module("torch"), import_module("scipy.stats").norm
    impl = fitted_child.model
    _need(
        fitted_child.get_preprocessor() is None,
        "不支持的模型特征变换",
        RuntimeError,
    )
    prepared = fitted_child.preprocess(
        Frame(0.0, index=[0], columns=fitted_child.features)
    )
    names = list(prepared.columns)
    _need(
        not impl.cat_col_names_
        and impl.task_type_ == "multiclass"
        and impl.has_num_cols
        and prepared.select_dtypes(include="category").empty
        and (getattr(fitted_child, "conformalize", None) is None)
        and set(names) <= set(source_contract["feature_names"]),
        "不支持的类别、任务或特征变换",
        RuntimeError,
    )
    qt = impl.num_prep_.named_steps["qt"].normalizer_
    imp = impl.num_prep_.named_steps["imp"]
    _need(
        qt.output_distribution == "normal"
        and qt.quantiles_.shape[1] == len(names)
        and (len(qt.quantiles_) >= 2)
        and (imp.strategy == "mean")
        and np.isnan(imp.missing_values),
        "不支持的分位变换或缺失值状态",
        RuntimeError,
    )
    tensor = partial(torch.as_tensor, device=impl.device_)
    q, ref = (
        tensor(v.copy(), dtype=torch.float64)
        for v in (qt.quantiles_.T, qt.references_)
    )
    keep = imp.keep_empty_features | ~np.isnan(imp.statistics_)
    indicators = imp.indicator_.features_ if imp.add_indicator else []
    edge = BOUNDS_THRESHOLD - np.spacing(1)
    impl.model_.eval()
    return dict(
        device=impl.device_,
        network=impl.model_,
        features=names,
        source_contract=source_contract.copy(),
        input_indices=[
            source_contract["feature_names"].index(s) for s in names
        ],
        quantiles=q,
        references=ref,
        reverse_quantiles=-q.flip(1).contiguous(),
        reverse_references=-ref.flip(0),
        keep=tensor(keep),
        statistics=tensor(imp.statistics_[keep], dtype=torch.float32),
        indicators=tensor(indicators, dtype=torch.long),
        clip=tuple(norm.ppf((edge, 1 - edge))),
        classes=impl.n_classes_,
        num_mask=tensor(impl.num_col_mask_, dtype=torch.bool),
        average_logits=impl.config.get("average_logits", False),
        normalize=getattr(fitted_child, "normalize_pred_probas", False),
        temperature_scalar=getattr(fitted_child, "temperature_scalar", None),
    )


def interpolate(values: Any, quantiles: Any, references: Any) -> Any:
    """按已拟合分位点执行含端点处理的逐特征线性插值."""
    t = import_module("torch")
    q, v, ref = quantiles, values, references
    right = t.searchsorted(q, v.contiguous(), right=True).clamp(
        1, q.size(1) - 1
    )
    left = right - 1
    x0, y0 = q.gather(1, left), ref[left]
    result = y0 + (v - x0) * ((ref[right] - y0) / (q.gather(1, right) - x0))
    result = t.where(v < q[:, :1], ref[0], result)
    return t.where(v >= q[:, -1:], ref[-1], result)


def transform_features(state: dict, features: Any) -> Any:
    """复现拟合分位变换、缺失值填充及特征掩码."""
    s, t = state, import_module("torch")
    x = t.as_tensor(
        features[:, s["input_indices"]], device=s["device"], dtype=t.float32
    ).T.contiguous()
    q = s["quantiles"]
    forward = interpolate(x.double(), q, s["references"])
    reverse = interpolate(
        -x.double(), s["reverse_quantiles"], s["reverse_references"]
    )
    u = (0.5 * (forward - reverse)).float()
    u[(x + BOUNDS_THRESHOLD).double() > q[:, -1:]] = 1
    u[(x - BOUNDS_THRESHOLD).double() < q[:, :1]] = 0
    normal = t.special.ndtri(u.double()).float().double()
    normal = normal.clamp(*s["clip"]).float().T
    missing, keep = t.isnan(normal), s["keep"]
    normal = t.where(missing[:, keep], s["statistics"], normal[:, keep])
    if s["indicators"].numel():
        normal = t.cat((normal, missing[:, s["indicators"]].float()), 1)
    return normal[:, s["num_mask"]]


def _child_probs(
    state: dict, features: Any, size: int, precision: str, *, cpu: bool
) -> Any:
    s, t = state, import_module("torch")
    dt = dict(fp32=t.float32, fp16=t.float16, bf16=t.bfloat16)[precision]
    dev = t.device(s["device"])
    with t.inference_mode():
        batches = []
        for start in range(0, len(features), size):
            x = transform_features(s, features[start : start + size])
            with t.autocast(dev.type, dtype=dt, enabled=precision != "fp32"):
                logits = s["network"](x, None).squeeze(-1).float()
            mean = (
                logits.mean(1)
                if s["average_logits"]
                else (logits.softmax(-1).mean(1) + 1e-30).log()
            )
            batches.append((mean.cpu() if cpu else mean).softmax(-1))
        return (
            t.cat(batches)
            if batches
            else t.empty(
                (0, s["classes"]),
                dtype=t.float32,
                device="cpu" if cpu else dev,
            )
        )


def predict_child(
    state: dict, features: Any, batch_size: int = 8192, precision: str = "fp32"
) -> array:
    """按批次推理已有折，返回校准后的 CPU 概率数组."""
    s = state
    p = _child_probs(s, features, batch_size, precision, cpu=True).numpy()
    if len(p) and s["normalize"]:
        utils = import_module("autogluon.core.utils.utils")
        p = utils.normalize_pred_probas(p, "multiclass").astype(np.float32)
    if len(p) and (temp := s["temperature_scalar"]) is not None:
        ts = import_module("autogluon.core.calibrate.temperature_scaling")
        p = ts.apply_temperature_scaling(
            p, temperature_scalar=temp, problem_type="multiclass"
        )
    return p


def predict_child_gpu(state: dict, features: Any) -> Any:
    """按批次推理已有折并在设备上归一化与温度校准."""
    s, t = state, import_module("torch")
    with t.inference_mode():
        p = _child_probs(
            s, features, s["batch_size"], s["precision"], cpu=False
        )
        if len(p) and s["normalize"]:
            clipped = p.clamp_min(1e-7)
            p = t.where(
                p.min() < 1e-7, clipped / clipped.sum(1, keepdim=True), p
            )
        if len(p) and s["temperature_scalar"] is not None:
            logits = p.log() / s["temperature_scalar"]
            exp = (logits - logits.max(1, keepdim=True).values).exp()
            p = exp / exp.sum(1, keepdim=True)
        return p
