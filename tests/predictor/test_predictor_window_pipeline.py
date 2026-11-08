# Copyright (c) 2026 mapping contributors.
"""同图流水线的 CPU 检查，不替代真实 CUDA 验收."""

from contextlib import nullcontext
import logging
from queue import Queue
from threading import enumerate as threads
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from test_predictor_gpu_window import make_context
from test_predictor_gpu_window import make_state
from test_predictor_gpu_window import make_window
from test_predictor_window_io import memory_source
from test_predictor_window_io import read_context
from test_predictor_window_io import write_context
import torch

from predictor import pipeline
from predictor import processor
from predictor import reader
from predictor import writer

# 测试独立定义输入与期望，不读取其他模块的全局变量。
AEF_BAND_NAMES = tuple(f"A{i:02d}" for i in range(64))
CLASS_CODES = {"Alnus": 1, "Betula": 2, "Fagus": 3, "background": 0}
OUTPUT_NODATA = -32768


def context(network=None, **options):
    return {
        **make_context(
            make_state(network=network), raw_gpu=True, post_gpu=True, **options
        ),
        "window_size": 3,
    }


def scored_prediction(features, _categories):
    scores = torch.stack(
        (features[:, 0], -features[:, 0], features[:, 1], -features[:, 1]),
        dim=1,
    )
    return scores[:, None, :].expand(-1, 3, -1)


def expected_by_window(values):
    reference = context(network=Mock(side_effect=scored_prediction))
    reference["processor_state"]["batch_size"] = 17
    expected = {}
    for window in reader.read_windows(values.shape[2], values.shape[1], 3):
        col, row, width, height = map(int, window.flatten())
        block = values[:, row : row + height, col : col + width].copy()
        expected[(col, row, width, height)] = processor.process_gpu_window(
            block, reference
        )["encoded"]
    return expected


@pytest.mark.parametrize("side", ["read", "write"])
def test_worker_log_failure_keeps_primary_error_and_returns_slot(
    monkeypatch, side
):
    for name in ("exception", "error"):
        monkeypatch.setattr(
            logging.Logger, name, Mock(side_effect=OSError("log failed"))
        )
    error = OSError("worker failed")
    state = read_context(window_size=2) if side == "read" else write_context()
    slot = {"slot": 0, "array": np.zeros(65 * 4, dtype=np.int8)}
    pool = Queue(maxsize=1)
    handle = SimpleNamespace(
        width=2,
        height=2,
        read=Mock(side_effect=error),
        write=Mock(side_effect=error),
    )
    if side == "read":
        state["input_pool"] = pool
        pool.put_nowait(slot)
        reader.feed_windows(handle, state)
        assert state["reader_error"] is error
        assert state["read_queue"].empty()
    else:
        state["output_pool"] = pool
        state["write_queue"].put_nowait(
            {
                "index": 1,
                "window": next(reader.read_windows(2, 2, 2)),
                "array": np.zeros((5, 2, 2), dtype=np.int16),
                "slot": slot,
                "ready_event": None,
            }
        )
        writer.consume_windows(handle, state)
        assert state["write_error"] is error
        assert state["write_windows"] == 0
    assert state["stop"].is_set() and state[f"{side}_done"].is_set()
    assert pool.get_nowait() is slot and pool.empty()


@pytest.mark.parametrize(
    "kind", ["dense", "sparse", "empty", "nodata_zero", "boundary_view"]
)
def test_pipeline_cpu_tensor_path_matches_serial_all_pixels_and_order(kind):
    values, state = make_window(kind), context()
    observed = np.full((5, *values.shape[1:]), OUTPUT_NODATA, dtype=np.int16)
    order = []

    def write(block, *, window):
        col, row, width, height = map(int, window.flatten())
        observed[:, row : row + height, col : col + width] = block
        order.append(list(window.flatten()))

    expected = np.empty_like(observed)
    for window in reader.read_windows(values.shape[2], values.shape[1], 3):
        col, row, width, height = map(int, window.flatten())
        block = values[:, row : row + height, col : col + width]
        expected[:, row : row + height, col : col + width] = (
            processor.process_gpu_window(block, state)["encoded"]
        )
    record = {}
    result = pipeline.run_window_pipeline(
        memory_source(values), SimpleNamespace(write=write), state, record
    )
    np.testing.assert_array_equal(observed, expected)
    assert result["error"] is None and result[
        "valid_pixels"
    ] == np.count_nonzero(expected[-1] != OUTPUT_NODATA)
    assert order == [
        list(window.flatten())
        for window in reader.read_windows(values.shape[2], values.shape[1], 3)
    ]
    assert (
        record["pipeline_read_windows"]
        == record["pipeline_compute_windows"]
        == record["pipeline_write_windows"]
        == len(order)
    )
    assert not record["pinned_active"]
    assert not any(
        thread.name.startswith("predictor-window") for thread in threads()
    )


def test_input_pool_keeps_blocks_stable_until_compute_returns():
    values = make_window()
    values[0] = 1
    windows = list(reader.read_windows(values.shape[2], values.shape[1], 3))
    expected = expected_by_window(values)
    pool = Queue(maxsize=2)
    for index in range(2):
        pool.put({"slot": index, "array": np.zeros(65 * 9, dtype=np.int8)})
    signals = {
        "entered": [Event() for _ in windows],
        "read": [Event() for _ in windows],
        "snapshots": [],
        "checked": [],
        "calls": [],
        "writes": [],
    }

    def predict(features, _categories):
        index = len(signals["calls"])
        signals["calls"].append(index)
        signals["entered"][index].set()
        if index + 1 < len(windows):
            assert signals["read"][index + 1].wait(10)
        key, block, snapshot = signals["snapshots"][index]
        np.testing.assert_array_equal(block, snapshot)
        signals["checked"].append(key)
        return scored_prediction(features, _categories)

    state = context(network=Mock(side_effect=predict))
    state["input_pool"] = pool
    state["processor_state"]["batch_size"] = 17
    source = memory_source(values)
    original_read = source.read

    def read(*, window, out=None):
        index = len(signals["snapshots"])
        if index:
            assert signals["entered"][index - 1].wait(10)
        block = original_read(window=window, out=out)
        col, row, width, height = map(int, window.flatten())
        np.testing.assert_array_equal(
            block, values[:, row : row + height, col : col + width]
        )
        key = (col, row, width, height)
        signals["snapshots"].append((key, block, block.copy()))
        signals["read"][index].set()
        return block

    def write(block, *, window):
        key = tuple(map(int, window.flatten()))
        np.testing.assert_array_equal(block, expected[key])
        signals["writes"].append(key)

    source.read = read
    result = pipeline.run_window_pipeline(
        source, SimpleNamespace(write=write), state, {}
    )
    assert result["error"] is None
    assert len(signals["calls"]) == len(windows)
    assert len(signals["checked"]) == len(windows)
    assert set(signals["checked"]) == set(expected)
    assert signals["writes"] == [tuple(map(int, w.flatten())) for w in windows]
    assert (
        np.unique(
            np.concatenate([block[0].ravel() for block in expected.values()])
        ).size
        > 1
    )
    assert pool.full()


@pytest.mark.parametrize(
    "failure_stage", ["read", "write", "compute", "invalid_lulc"]
)
def test_failure_stops_workers_returns_slots_and_keeps_primary_error(
    failure_stage,
):
    values = make_window()
    pool = Queue(maxsize=2)
    for index in range(2):
        pool.put({"slot": index, "array": np.zeros(65 * 9, dtype=np.int8)})
    error = OSError(f"{failure_stage} failure")
    network = Mock(side_effect=error) if failure_stage == "compute" else None
    state = context(network=network)
    state["input_pool"] = pool

    def fail(*_args, **_kwargs):
        raise error

    source = memory_source(values)
    output = SimpleNamespace(write=lambda *_a, **_kw: None)
    if failure_stage == "read":
        source.read = fail
    elif failure_stage == "write":
        output.write = fail
    elif failure_stage == "invalid_lulc":
        values[64, 0, 0] = 99
    record = {}
    if failure_stage == "compute":
        with pytest.raises(OSError) as caught:
            pipeline.run_window_pipeline(source, output, state, record)
        assert caught.value is error
        network.assert_called()
    else:
        result = pipeline.run_window_pipeline(source, output, state, record)
        assert (
            result["error"] is error
            if failure_stage != "invalid_lulc"
            else isinstance(result["error"], ValueError)
        )
    assert pool.full()
    assert not any(
        thread.name.startswith("predictor-window") for thread in threads()
    )


def test_real_tiff_publication_empty_and_model_failure_keep_atomic_semantics(
    tmp_path,
):
    source, output = tmp_path / "source.tif", tmp_path / "output.tif"
    values = make_window("nodata_zero")
    with rasterio.open(
        source,
        "w",
        driver="GTiff",
        width=11,
        height=7,
        count=65,
        dtype="int8",
        nodata=-128,
        crs="EPSG:32633",
        transform=from_origin(500000, 6000000, 10, 10),
    ) as dataset:
        dataset.write(values)
        dataset.descriptions = (*AEF_BAND_NAMES, "LULC")
    state = context()
    tags = writer.build_dataset_tags(
        CLASS_CODES, tmp_path / "model", "genus", "tree"
    )
    record = {}
    options = {
        "input_root": tmp_path,
        "window_size": 3,
        "batch_size": 17,
        "processor_state": state["processor_state"],
        "source_contract": state["source_contract"],
        "encoding_contract": state["encoding_contract"],
        "options": {**state["options"], "pipeline": True},
    }
    assert pipeline.process_tile(
        source,
        output,
        {
            "predictor": None,
            "target_lulc": 2,
            "class_codes": CLASS_CODES,
            "dataset_tags": tags,
            "overwrite": False,
            **options,
        },
        record=record,
    ) == ("written", None)
    before = output.read_bytes()
    with rasterio.open(output) as dataset:
        assert dataset.count == 5 and dataset.scales == (0.0001,) * 4 + (1,)
        assert dataset.tags()["source_tile_path"] == "source.tif"
        assert dataset.transform == from_origin(500000, 6000000, 10, 10)
    error = RuntimeError("model error")
    network = Mock(side_effect=error)
    options["processor_state"] = context(network=network)["processor_state"]
    with pytest.raises(RuntimeError) as caught:
        pipeline.process_tile(
            source,
            output,
            {
                "predictor": None,
                "target_lulc": 2,
                "class_codes": CLASS_CODES,
                "dataset_tags": tags,
                "overwrite": True,
                **options,
            },
            record=record,
        )
    assert caught.value is error and output.read_bytes() == before
    network.assert_called()
    assert not (tmp_path / "output.tmp.tif").exists()
    options["processor_state"] = state["processor_state"]
    with rasterio.open(source, "r+") as dataset:
        dataset.write(np.full((7, 11), 11, dtype=np.int8), 65)
    assert pipeline.process_tile(
        source,
        output,
        {
            "predictor": None,
            "target_lulc": 2,
            "class_codes": CLASS_CODES,
            "dataset_tags": tags,
            "overwrite": True,
            **options,
        },
        record=record,
    ) == ("skipped", "no valid target pixels")
    assert not output.exists() and not (tmp_path / "output.tmp.tif").exists()


def cuda_tensor_transfer(copies):
    original_to = torch.Tensor.to

    def tensor_to(self, *args, **kwargs):
        destination = args[0] if args else kwargs.get("device")
        if str(destination).startswith("cuda"):
            if args:
                args = (torch.device("cpu"), *args[1:])
            else:
                kwargs["device"] = "cpu"
            uploaded = original_to(self, *args, **kwargs).clone()
            copies.append(("h2d", (self, uploaded)))
            return uploaded
        return original_to(self, *args, **kwargs)

    return tensor_to


def mock_cuda_transfers(monkeypatch, copies, events):
    streams = []
    compute_stream = SimpleNamespace(
        synchronize=lambda: None,
        wait_event=lambda event: copies.append(("wait", event)),
    )

    def stream(**_kwargs):
        current = SimpleNamespace(
            synchronize=lambda: None,
            wait_event=lambda event: copies.append(("wait", event)),
        )
        streams.append(current)
        return current

    def event_factory(**_kwargs):
        event = SimpleNamespace(recorded=False, done=False, stream=None)

        def record(current):
            event.recorded, event.stream = True, current
            copies.append(("record", event))

        def synchronize():
            assert event.recorded
            event.done = True
            copies.append(("synchronize", event))

        event.record = record
        event.synchronize = synchronize
        event.elapsed_time = lambda _end: 1.0
        events.append(event)
        return event

    original_empty = torch.empty
    original_as_tensor = torch.as_tensor

    def empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        if str(kwargs.get("device")).startswith("cuda"):
            kwargs["device"] = "cpu"
        return original_empty(*args, **kwargs)

    def as_tensor(*args, **kwargs):
        if str(kwargs.get("device")).startswith("cuda"):
            kwargs["device"] = "cpu"
        return original_as_tensor(*args, **kwargs)

    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda *_a: compute_stream
    )
    monkeypatch.setattr(torch.cuda, "Stream", stream)
    monkeypatch.setattr(torch.cuda, "Event", event_factory)
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: nullcontext())
    monkeypatch.setattr(torch.Tensor, "to", cuda_tensor_transfer(copies))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
    monkeypatch.setattr(
        torch.Tensor, "record_stream", lambda _self, _stream: None
    )
    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch, "as_tensor", as_tensor)
    return streams


def assert_record_before_wait(copies):
    recorded = set()
    for kind, item in copies:
        if kind == "record":
            recorded.add(id(item))
        elif kind == "wait":
            assert id(item) in recorded


@pytest.mark.parametrize("fail_write", [False, True])
def test_pinned_event_order_and_slot_return_without_real_cuda(
    monkeypatch, fail_write
):
    # 用 CPU 张量模拟事件接口，只检查调度及所有权。
    # 此测试不能证明 CUDA 数值或性能通过验收。
    values, events, copies = make_window(), [], []
    values[0] = 1
    expected = expected_by_window(values)
    network = Mock(side_effect=scored_prediction)
    state = context(network=network, pinned=True)
    state["processor_state"]["device"] = "cuda:0"
    state["processor_state"]["batch_size"] = 17
    streams = mock_cuda_transfers(monkeypatch, copies, events)
    error, writes = OSError("write failure"), []

    def write(block, *, window):
        ready_events = [e for e in events if e.stream is streams[1]]
        assert len(ready_events) > len(writes)
        assert ready_events[len(writes)].done
        key = tuple(map(int, window.flatten()))
        writes.append(key)
        if fail_write:
            raise error
        np.testing.assert_array_equal(block, expected[key])

    record = {}
    result = pipeline.run_window_pipeline(
        memory_source(values), SimpleNamespace(write=write), state, record
    )
    assert result["error"] is error if fail_write else result["error"] is None
    assert (
        record["pinned_active"]
        and events
        and all(event.recorded for event in events)
    )
    assert any(kind == "h2d" for kind, _ in copies) and any(
        kind == "wait" for kind, _ in copies
    )
    assert all(
        original.data_ptr() != uploaded.data_ptr()
        for kind, payload in copies
        if kind == "h2d"
        for original, uploaded in [payload]
    )
    assert_record_before_wait(copies)
    network.assert_called()
    if not fail_write:
        assert len(writes) == record["pipeline_compute_windows"]
        assert writes == [
            tuple(map(int, window.flatten()))
            for window in reader.read_windows(
                values.shape[2], values.shape[1], 3
            )
        ]
        assert (
            np.unique(
                np.concatenate(
                    [block[0].ravel() for block in expected.values()]
                )
            ).size
            > 1
        )
    assert not any(
        thread.name.startswith("predictor-window") for thread in threads()
    )
