"""Torch 通用预处理和概率后处理的模型无关检查."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch

from predictor import processor

NAMES = tuple(f"A{i:02d}" for i in range(64))


LABELS = ["Populus", "background", "Alnus", "Fagus", "Betula"]


CODES = {"Populus": 1, "background": 0, "Alnus": 2, "Fagus": 3, "Betula": 4}


def source_contract():
    return {
        "feature_names": NAMES,
        "nodata": -128,
        "dtype": "int8",
        "valid_lulc": (2, 11),
    }


def native_model():
    def predict(data, *, as_multiclass=True):
        assert as_multiclass
        assert isinstance(data, pd.DataFrame)
        assert list(data.columns) == list(NAMES)
        assert data.to_numpy().dtype == np.float64
        scores = np.stack(
            [data.iloc[:, index].to_numpy() + index for index in range(5)],
            axis=1,
        )
        scores = np.exp(scores - scores.max(axis=1, keepdims=True))
        return pd.DataFrame(
            scores / scores.sum(axis=1, keepdims=True),
            index=data.index,
            columns=LABELS,
        )

    return SimpleNamespace(
        predict_proba=Mock(side_effect=predict), class_labels=LABELS
    )


def make_context(**options):
    return {
        "predictor": native_model(),
        "source_contract": source_contract(),
        "encoding_contract": {
            "dtype": "int16",
            "nodata": -32768,
            "scale": 10000,
        },
        "class_codes": CODES.copy(),
        "target_lulc": 2,
        "batch_size": 3,
        "base_seed": 42,
        "seed_protocol": "sha256-v1",
        "source_relative": "2024/32N/test.tif",
        "window_geometry": (0, 0, 7, 5),
        "window_index": 1,
        "options": {"raw_gpu": False, "post_gpu": False, **options},
    }


def make_window(kind="dense"):
    values = np.random.default_rng(91).integers(
        -127, 128, size=(65, 5, 7), dtype=np.int8
    )
    values[64] = 2
    if kind == "empty":
        values[64] = 11
    elif kind == "mixed":
        values[64, 0, :] = 11
        values[0, 1, 0] = -128
        values[:64, 1, 1] = 0
    return values


@pytest.mark.parametrize("kind", ["dense", "mixed", "empty"])
@pytest.mark.parametrize("post_gpu", [False, True])
def test_tensor_path_matches_cpu_encoding_and_native_frames(kind, post_gpu):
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
    assert actual["valid_pixels"] == np.count_nonzero(expected[-1] != -32768)


@pytest.mark.parametrize("kind", ["dense", "mixed", "empty"])
def test_torch_float64_features_keep_order_and_mask(kind):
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
    assert features.dtype == torch.float64


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a real CUDA device"
)
def test_real_cuda_feature_bridge_and_postprocessing():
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
    assert second["valid_pixels"] == 0


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires real pinned transfers"
)
@pytest.mark.parametrize("raw_gpu", [False, True])
def test_pinned_bridge_is_ready_before_native_and_events_stay_bounded(raw_gpu):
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
        assert (4 if raw_gpu else 1) <= state["event_peak"] <= 8
        assert len(result["device_events"]) <= 8


@pytest.mark.parametrize("raw_gpu", [False, True])
def test_native_interface_is_not_wrapped_in_inference_mode(raw_gpu):
    context = make_context(raw_gpu=raw_gpu, post_gpu=raw_gpu)
    context["gpu_state"] = processor.prepare_runtime(
        source_contract(), {"device": "cpu", "pinned": False}
    )
    native = context["predictor"].predict_proba.side_effect

    def predict(data, **kwargs):
        assert not torch.is_inference_mode_enabled()
        return native(data, **kwargs)

    context["predictor"].predict_proba.side_effect = predict
    processor.run_window(make_window(), context)


@pytest.mark.parametrize("raw_gpu", [False, True])
def test_unknown_source_lulc_is_rejected_on_cpu_and_tensor_paths(raw_gpu):
    context = make_context(raw_gpu=raw_gpu, post_gpu=False)
    context["gpu_state"] = processor.prepare_runtime(
        source_contract(), {"device": "cpu", "pinned": False}
    )
    values = make_window()
    values[-1, 0, 0] = 99
    with pytest.raises(ValueError, match="LULC"):
        processor.run_window(values, context)


def test_window_metrics_are_separate_and_cover_native_bridge_stages():
    context = make_context(raw_gpu=True, post_gpu=True)
    context["gpu_state"] = processor.prepare_runtime(
        source_contract(), {"device": "cpu", "pinned": False}
    )
    first = processor.run_window(make_window(), context)
    first_values = dict(first["metrics"]["wall_s"])
    second = processor.run_window(make_window(), context)
    assert first["metrics"] is not second["metrics"]
    assert first["metrics"]["wall_s"] == first_values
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
        assert first["metrics"]["wall_s"][stage] >= 0
    assert context["gpu_state"]["events"] == []


@pytest.mark.parametrize("fault", ["construct", "record", "synchronize"])
@pytest.mark.parametrize("cleanup_failure", [False, True])
def test_feature_copy_event_failure_owns_stream_and_keeps_primary(
    monkeypatch, fault, cleanup_failure
):
    trace = []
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
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: nullcontext())
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
    monkeypatch.setattr(
        torch.Tensor,
        "record_stream",
        lambda _self, _stream: trace.append("record_stream"),
    )
    original_empty, original_copy = torch.empty, torch.Tensor.copy_

    def empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return original_empty(*args, **kwargs)

    def copy(target, source, **kwargs):
        trace.append("copy")
        return original_copy(target, source, **kwargs)

    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.Tensor, "copy_", copy)
    with pytest.raises(RuntimeError) as caught:
        processor.run_window(make_window(), context)
    assert caught.value is primary
    assert trace.index("record_stream") < trace.index("copy")
    stream.synchronize.assert_called_once()
    context["predictor"].predict_proba.assert_not_called()
