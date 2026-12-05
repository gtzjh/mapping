"""Torch 通用预处理和概率后处理的模型无关检查."""

import gc
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock
from unittest.mock import Mock
import weakref

import numpy as np
import pandas as pd
import pytest
from test_predictor_core import make_context
from test_predictor_core import make_window
from test_predictor_core import source_contract
import torch

from predictor import processor


@pytest.mark.parametrize("kind", ["dense", "mixed", "empty"])
@pytest.mark.parametrize("post_gpu", [False, True])
def test_tensor_path_matches_cpu_encoding_and_native_frames(
    kind: str, post_gpu: bool
) -> None:
    """比较两种设备路径的编码及送入模型的特征表."""
    values, context = (
        make_window(kind),
        make_context(raw_gpu=True, post_gpu=post_gpu),
    )
    context["gpu_state"] = processor.prepare_runtime(
        source_contract(), {"device": "cpu", "pinned": False}
    )
    expected = processor.process_window(
        context["predictor"], values[:64], values[64], context
    )
    actual = processor.process_gpu_window(torch.as_tensor(values), context)
    np.testing.assert_array_equal(actual["encoded"], expected)
    np.testing.assert_equal(
        actual["valid_pixels"], np.count_nonzero(expected[-1] != -32768)
    )


@pytest.mark.parametrize("kind", ["dense", "mixed", "empty"])
def test_torch_float64_features_keep_order_and_mask(kind: str) -> None:
    """核对 Tensor 特征的精度、顺序与有效像元."""
    values = make_window(kind)
    state = processor.prepare_runtime(
        source_contract(), {"device": "cpu", "pinned": False}
    )
    positions, features = processor.prepare_gpu_features(
        values, state, 2, True
    )
    expected_pos, expected = processor.prepare_features(
        values[:64], values[64], 2, source_contract=source_contract()
    )
    np.testing.assert_array_equal(positions.numpy(), expected_pos)
    np.testing.assert_allclose(
        features.numpy(), expected, rtol=1e-14, atol=1e-15
    )
    np.testing.assert_equal(features.dtype, torch.float64)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a real CUDA device"
)
def test_real_cuda_feature_bridge_and_postprocessing() -> None:
    """核对真实设备两次运行后的编码与缓冲独立性."""
    values, context = (
        make_window("mixed"),
        make_context(raw_gpu=True, post_gpu=True),
    )
    context["gpu_state"] = processor.prepare_runtime(
        source_contract(), {"device": "cuda:0", "pinned": True}
    )
    context["options"]["pinned"] = True
    expected = processor.process_window(
        context["predictor"], values[:64], values[64], context
    )
    first = processor.process_gpu_window(values, context)
    preserved = first["encoded"].copy()
    second = processor.process_gpu_window(make_window("empty"), context)
    np.testing.assert_array_equal(preserved, expected)
    np.testing.assert_array_equal(first["encoded"], preserved)
    np.testing.assert_equal(second["valid_pixels"], 0)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires real pinned transfers"
)
@pytest.mark.parametrize("raw_gpu", [False, True])
def test_pinned_bridge_is_ready_before_native_and_events_stay_bounded(
    raw_gpu: bool,
) -> None:
    """重复运行固定内存桥接并核对输出与设备事件峰值."""
    values, context = (
        make_window("mixed"),
        make_context(raw_gpu=raw_gpu, post_gpu=True, pinned=True),
    )
    state = processor.prepare_runtime(
        source_contract(), {"device": "cuda:0", "pinned": True}
    )
    context["gpu_state"] = state
    context["batch_size"] = 4
    expected = processor.process_window(
        context["predictor"], values[:64], values[64], context
    )
    for _ in range(20):
        result = processor.process_gpu_window(values, context)
        np.testing.assert_array_equal(result["encoded"], expected)
        minimum = 4 if raw_gpu else 1
        peak = state["event_peak"]
        if not minimum <= peak <= 8:
            pytest.fail(f"Observed event peak {peak}, expected [{minimum}, 8]")
        pending = len(result["device_events"])
        if pending > 8:
            pytest.fail(f"Expected at most 8 pending events, got {pending}")


@pytest.mark.parametrize("raw_gpu", [False, True])
def test_native_interface_is_not_wrapped_in_inference_mode(
    raw_gpu: bool,
) -> None:
    """确认进入原生模型时已退出 Torch 推理模式."""
    context = make_context(raw_gpu=raw_gpu, post_gpu=raw_gpu)
    context["gpu_state"] = processor.prepare_runtime(
        source_contract(), {"device": "cpu", "pinned": False}
    )
    native = context["predictor"].predict_proba.side_effect

    def predict(data: pd.DataFrame, *, as_multiclass: bool) -> pd.DataFrame:
        np.testing.assert_equal(torch.is_inference_mode_enabled(), False)
        return native(data, as_multiclass=as_multiclass)

    context["predictor"].predict_proba.side_effect = predict
    processor.run_window(make_window(), context)


@pytest.mark.parametrize("raw_gpu", [False, True])
def test_unknown_source_lulc_is_rejected_on_cpu_and_tensor_paths(
    raw_gpu: bool,
) -> None:
    """未知土地类别在两个计算路径中均须报错."""
    context = make_context(raw_gpu=raw_gpu, post_gpu=False)
    context["gpu_state"] = processor.prepare_runtime(
        source_contract(), {"device": "cpu", "pinned": False}
    )
    values = make_window()
    values[-1, 0, 0] = 99
    with pytest.raises(ValueError, match="LULC"):
        processor.run_window(values, context)


def test_window_metrics_are_separate_and_cover_native_bridge_stages() -> None:
    """逐项检查各桥接阶段耗时及窗口之间的指标隔离."""
    context = make_context(raw_gpu=True, post_gpu=True)
    context["gpu_state"] = processor.prepare_runtime(
        source_contract(), {"device": "cpu", "pinned": False}
    )
    first = processor.run_window(make_window(), context)
    first_values = dict(first["metrics"]["wall_s"])
    second = processor.run_window(make_window(), context)
    if first["metrics"] is second["metrics"]:
        pytest.fail("Two windows returned the same metrics object")
    np.testing.assert_equal(first["metrics"]["wall_s"], first_values)
    for stage in (
        "feature_preparation",
        "pixel_filter",
        "dequantize",
        "l2_normalize",
        "feature_download",
        "dataframe",
        "predict_proba",
        "encoding",
    ):
        seconds = first["metrics"]["wall_s"][stage]
        if not seconds >= 0:
            pytest.fail(f"Expected {stage} time >= 0, got {seconds}")
    np.testing.assert_equal(context["gpu_state"]["events"], [])


@pytest.mark.parametrize("fault", ["construct", "record", "synchronize"])
@pytest.mark.parametrize("cleanup_failure", [False, True])
def test_feature_copy_event_failure_owns_stream_and_keeps_primary(
    monkeypatch: pytest.MonkeyPatch, fault: str, cleanup_failure: bool
) -> None:
    """复制事件各阶段失败后仍须同步原流并抛出首个错误."""
    trace: list[str] = []
    primary = RuntimeError(f"primary {fault}")
    context = make_context(raw_gpu=True, post_gpu=False)
    state = processor.prepare_runtime(
        source_contract(), {"device": "cpu", "pinned": False}
    )
    stream = SimpleNamespace(
        wait_event=Mock(),
        synchronize=Mock(
            side_effect=RuntimeError("secondary cleanup")
            if cleanup_failure
            else None
        ),
    )
    state.update(feature_stream=stream, pinned=True)
    context["gpu_state"] = state
    complete = SimpleNamespace(
        record=Mock(side_effect=primary if fault == "record" else None),
        synchronize=Mock(
            side_effect=primary if fault == "synchronize" else None
        ),
    )
    monkeypatch.setattr(
        torch.cuda,
        "Event",
        Mock(
            side_effect=[
                SimpleNamespace(record=Mock()),
                SimpleNamespace(record=Mock()),
                primary if fault == "construct" else complete,
            ]
        ),
    )
    monkeypatch.setattr(
        torch.cuda, "current_stream", Mock(return_value=stream)
    )
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: MagicMock())
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
    monkeypatch.setattr(
        torch.Tensor,
        "record_stream",
        lambda _self, _stream: trace.append("record_stream"),
    )
    original_empty, original_copy = torch.empty, torch.Tensor.copy_

    def empty(
        size: torch.Size, *, dtype: torch.dtype, pin_memory: bool
    ) -> torch.Tensor:
        # CPU 替身分配普通内存。生产路径请求 pin_memory=True。
        del pin_memory
        return original_empty(size, dtype=dtype)

    def copy(
        target: torch.Tensor, source: torch.Tensor, *, non_blocking: bool
    ) -> torch.Tensor:
        trace.append("copy")
        return original_copy(target, source, non_blocking=non_blocking)

    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.Tensor, "copy_", copy)
    with pytest.raises(RuntimeError) as caught:
        processor.run_window(make_window(), context)
    if caught.value is not primary:
        pytest.fail(f"Expected the original {primary!r}, got {caught.value!r}")
    if trace.index("record_stream") >= trace.index("copy"):
        pytest.fail(f"Expected record_stream before copy, got {trace!r}")
    stream.synchronize.assert_called_once()
    context["predictor"].predict_proba.assert_not_called()


def test_tensor_encoding_preserves_unquantized_ties() -> None:
    """近并列和完全并列按原始概率选类。屏蔽的像元保留 NoData."""
    values = make_window()
    values[-1, -1, -1] = 11
    scores = np.tile([0.200001, 0.200002, 0.199997, 0.2, 0.2], (34, 1))
    scores[1, :] = 0.2
    outputs = []
    for post_gpu in (False, True):
        context = make_context(raw_gpu=False, post_gpu=post_gpu)
        context["batch_size"] = 64
        context["gpu_state"] = processor.prepare_runtime(
            source_contract(), {"device": "cpu", "pinned": False}
        )
        context["predictor"].predict_proba.side_effect = None
        context["predictor"].predict_proba.return_value = pd.DataFrame(
            scores, columns=list(context["class_codes"])
        )
        outputs.append(processor.run_window(values, context)["encoded"])
    np.testing.assert_array_equal(outputs[0], outputs[1])
    first, tied, masked = (
        outputs[1][:, 0, 0],
        outputs[1][:, 0, 1],
        outputs[1][:, -1, -1],
    )
    np.testing.assert_array_equal(first, [2000, 2000, 2000, 2000, 2000, 0])
    np.testing.assert_array_equal(tied, [2000, 2000, 2000, 2000, 2000, 1])
    np.testing.assert_array_equal(masked, [-32768] * 6)


def install_cpu_event_timing(monkeypatch: pytest.MonkeyPatch) -> list[Mock]:
    """让 CPU Tensor 执行计算。由受控事件提供设备计时."""
    tensor_from, full = torch.as_tensor, torch.full

    def cpu_tensor(
        data: object, *, device: torch.device, dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        np.testing.assert_equal(device.type, "cuda")
        return tensor_from(data, device="cpu", dtype=dtype)

    def cpu_full(
        size: tuple[int, ...],
        fill_value: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        np.testing.assert_equal(device.type, "cuda")
        return full(size, fill_value, dtype=dtype, device="cpu")

    # A 与 B 各有一个完成的批次。每个批次有上传与编码两对事件。
    events = [Mock() for _ in range(8)]
    for event in events:
        event.query.return_value = True
        event.elapsed_time.return_value = 1.0
    monkeypatch.setattr(torch, "as_tensor", cpu_tensor)
    monkeypatch.setattr(torch, "full", cpu_full)
    monkeypatch.setattr(torch.cuda, "Event", Mock(side_effect=events))
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    return events


def failed_window_with_pending_event(state: dict) -> dict:
    """窗口 A 在第二批模型调用处失败。第一批的编码计时仍由 A 持有."""
    context = make_context(raw_gpu=False, post_gpu=True)
    context["gpu_state"] = state
    primary = OSError("second native batch failed")
    context["predictor"].predict_proba.side_effect = [
        pd.DataFrame(
            np.full((3, 5), 0.2), columns=list(context["class_codes"])
        ),
        primary,
    ]
    with pytest.raises(OSError, match="second native batch failed") as caught:
        processor.run_window(make_window(), context)
    if caught.value is not primary:
        pytest.fail(f"Expected {primary!r}, got {caught.value!r}")
    return state["metrics"]


@pytest.mark.parametrize("late_ready", [True, False])
def test_failed_window_events_stay_with_owner(
    monkeypatch: pytest.MonkeyPatch, late_ready: bool
) -> None:
    """失败窗口的延迟计时只记入原指标。运行时结束允许留空."""
    state = processor.prepare_runtime(
        source_contract(), {"device": "cpu", "pinned": False}
    )
    state["device"] = torch.device("cuda")
    events = install_cpu_event_timing(monkeypatch)
    a_begin, a_end, b_begin, b_end = events[2], events[3], events[6], events[7]
    a_begin.elapsed_time.return_value = 4.0
    a_end.query.return_value = False
    b_end.query.return_value = False
    barrier = Mock()
    monkeypatch.setattr(torch.cuda, "synchronize", barrier)
    a_metrics = failed_window_with_pending_event(state)
    context = make_context(raw_gpu=False, post_gpu=True)
    context.update(gpu_state=state, window_index=2, batch_size=64)
    result = processor.run_window(make_window(), context)
    transferred = result["device_events"]
    if transferred != [("encoding", b_begin, b_end)]:
        pytest.fail(f"Expected only window B's encoding, got {transferred!r}")
    np.testing.assert_equal("encoding" in a_metrics["device_ms"], False)
    a_end.query.return_value = late_ready
    poll = make_context() | {"gpu_state": state}
    for _ in range(2):
        processor.run_window(make_window("empty"), poll)
    if late_ready:
        np.testing.assert_equal(a_metrics["device_ms"]["encoding"], 4.0)
        a_begin.elapsed_time.assert_called_once_with(a_end)
        np.testing.assert_equal(len(state["events"]), 0)
    else:
        np.testing.assert_equal("encoding" in a_metrics["device_ms"], False)
        a_begin.elapsed_time.assert_not_called()
        np.testing.assert_equal(len(state["events"]), 1)
    np.testing.assert_equal(
        "encoding" in result["metrics"]["device_ms"], False
    )
    a_end.synchronize.assert_not_called()
    b_end.synchronize.assert_not_called()
    barrier.assert_not_called()
    # 仅由失败窗口的指标持有此标记。可观察整个运行时释放后是否仍有引用。
    marker = Mock()
    retained = weakref.ref(marker)
    a_metrics["lifetime_marker"] = marker
    del a_metrics, context, poll, state, marker
    gc.collect()
    if retained() is not None:
        pytest.fail("Failed-window metrics outlived the owning runtime")


def _queue_timed_uploads(
    monkeypatch: pytest.MonkeyPatch, events: tuple[Mock, Mock, Mock, Mock]
) -> dict:
    """Enqueue two timed uploads using the normal device stage."""
    state = processor.prepare_runtime(source_contract(), {"device": "cpu"})
    state["device"] = torch.device("cuda:0")
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "Event", Mock(side_effect=events))
        patch.setattr(torch.cuda, "current_stream", Mock())
        patch.setattr(torch.Tensor, "to", Mock(side_effect=OSError("upload")))
        for _ in range(2):
            with pytest.raises(OSError, match="upload"):
                processor.prepare_gpu_features(make_window(), state, 2, False)
    state["device"] = torch.device("cpu")
    np.testing.assert_equal(len(state["events"]), 2)
    return state


@pytest.mark.parametrize("fault", ["query", "log"])
def test_device_event_retry_counts_once(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    fault: str,
) -> None:
    """A retry accounts for each ready device event exactly once."""
    first, first_end, second, second_end = (Mock() for _ in range(4))
    first.elapsed_time.return_value = 2.0
    second.elapsed_time.return_value = 3.0
    first_end.query.return_value = second_end.query.return_value = True
    state = _queue_timed_uploads(
        monkeypatch, (first, first_end, second, second_end)
    )
    owner = state["metrics"]["device_ms"]
    context = make_context() | {"gpu_state": state}
    values = make_window("empty")
    problem = OSError(f"event {fault} interrupted")
    if fault == "query":
        second_end.query.side_effect = [problem, True]
    else:
        caplog.set_level(logging.INFO, logger=processor.logger.name)
        original_handle = processor.logger.handle
        log_event = Mock(side_effect=problem)

        def handle(record: logging.LogRecord) -> None:
            completed = record.getMessage().startswith("GPU stage complete:")
            if completed and not log_event.called:
                log_event()
            original_handle(record)

        monkeypatch.setattr(processor.logger, "handle", handle)
    with pytest.raises(OSError, match=f"event {fault} interrupted") as caught:
        processor.run_window(values, context)
    if caught.value is not problem:
        pytest.fail(f"Expected the injected error, got {caught.value!r}")
    np.testing.assert_equal(owner["data_upload"], 2.0)
    processor.run_window(values, context)
    np.testing.assert_equal(owner["data_upload"], 5.0)
    first.elapsed_time.assert_called_once_with(first_end)
    second.elapsed_time.assert_called_once_with(second_end)
    first_end.synchronize.assert_not_called()
    second_end.synchronize.assert_not_called()
