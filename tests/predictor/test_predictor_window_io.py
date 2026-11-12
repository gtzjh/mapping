# Copyright (c) 2026 mapping contributors.
"""有界窗口读写的 CPU 检查，不加载模型或使用 CUDA."""

import json
import logging
from queue import Empty
from queue import Full
from queue import Queue
from threading import Event
from threading import Thread
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

from predictor import reader
from predictor import writer

AEF_BAND_NAMES = tuple(f"A{i:02d}" for i in range(64))


def values_fixture(height=5, width=7):
    values = np.ones((65, height, width), dtype=np.int8)
    values[:5] = (
        np.arange(5 * height * width, dtype=np.int16)
        .reshape(5, height, width)
        .astype(np.int8)
    )
    values[64] = 2
    return values


def read_context(window_size=3, capacity=2):
    return {
        "window_size": window_size,
        "read_queue": Queue(maxsize=capacity),
        "stop": Event(),
        "read_done": Event(),
    }


def write_context(capacity=2):
    return {
        "write_queue": Queue(maxsize=capacity),
        "stop": Event(),
        "write_done": Event(),
    }


def launch(function, handle, context):
    thread = Thread(target=function, args=(handle, context), daemon=True)
    thread.start()
    return thread


def memory_source(values, on_read=None):
    def read(*, window, out=None):
        if on_read is not None:
            on_read(window)
        col, row, width, height = map(int, window.flatten())
        block = values[:, row : row + height, col : col + width]
        if out is None:
            return block.copy(order="C")
        out[...] = block
        return out

    return SimpleNamespace(
        width=values.shape[2],
        height=values.shape[1],
        read=read,
        close=lambda: pytest.fail(
            "the unit must not close its coordinator's dataset"
        ),
    )


def test_real_tiff_queue_preserves_pixels_order_and_boundary_windows(
    tmp_path,
):
    values = values_fixture()
    source_path = tmp_path / "source.tif"
    temporary = tmp_path / "output.tmp.tif"
    with rasterio.open(
        source_path,
        "w",
        driver="GTiff",
        width=7,
        height=5,
        count=65,
        dtype="int8",
        nodata=-128,
        crs="EPSG:32633",
        transform=from_origin(500000, 6000000, 10, 10),
    ) as source:
        source.write(values)
        source.descriptions = (*AEF_BAND_NAMES, "LULC")
    read_state, write_state = read_context(), write_context()
    write_state["stop"] = read_state["stop"]
    seen = []
    with rasterio.open(source_path) as source:
        reader.validate_source(source)
        with rasterio.open(
            temporary, "w", **writer.build_output_profile(source.profile, 4)
        ) as output:
            reading = launch(reader.feed_windows, source, read_state)
            writing = launch(writer.consume_windows, output, write_state)

            def run_scenario():
                while (
                    not read_state["read_done"].is_set()
                    or not read_state["read_queue"].empty()
                ):
                    try:
                        item = read_state["read_queue"].get(timeout=0.1)
                    except Empty:
                        continue
                    assert (
                        item["array"].dtype == np.int8
                        and item["array"].flags.c_contiguous
                    )
                    assert item["slot"] is None
                    seen.append(
                        (item["index"], tuple(item["window"].flatten()))
                    )
                    # 预先编码的数组只验证窗口 I/O。
                    # 模型语义由处理器测试覆盖。
                    write_state["write_queue"].put(
                        {
                            "index": item["index"],
                            "window": item["window"],
                            "array": item["array"][:5].astype(np.int16),
                            "slot": None,
                        },
                        timeout=1,
                    )
                write_state["write_queue"].put(None, timeout=1)
                reading.join(timeout=2)
                writing.join(timeout=2)
                assert not reading.is_alive() and not writing.is_alive()
                assert not source.closed and not output.closed

            try:
                run_scenario()
            finally:
                read_state["stop"].set()
                reading.join(timeout=2)
                writing.join(timeout=2)
    assert (
        "reader_error" not in read_state and "write_error" not in write_state
    )
    assert seen == list(
        enumerate(
            [
                tuple(window.flatten())
                for window in reader.read_windows(7, 5, 3)
            ],
            1,
        )
    )
    assert read_state["read_windows"] == write_state["write_windows"] == 6
    assert (
        read_state["read_done"].is_set() and write_state["write_done"].is_set()
    )
    assert temporary.is_file() and not (tmp_path / "output.tif").exists()
    with rasterio.open(temporary) as output:
        np.testing.assert_array_equal(
            output.read(), values[:5].astype(np.int16)
        )


@pytest.mark.parametrize("capacity", [1, 3])
def test_reader_backpressure_bounds_prefetch_and_stops(capacity):
    state = read_context(window_size=2, capacity=capacity)
    pending_read = Event()
    calls = []

    def observed(window):
        calls.append(window)
        if len(calls) == capacity + 1:
            pending_read.set()

    thread = launch(
        reader.feed_windows,
        memory_source(values_fixture(8, 8), observed),
        state,
    )

    def run_scenario():
        assert pending_read.wait(timeout=1)
        assert state["read_queue"].full() and len(calls) == capacity + 1
        assert not state["read_done"].is_set()
        state["stop"].set()
        assert state["read_done"].wait(timeout=1)
        thread.join(timeout=1)
        assert not thread.is_alive() and len(calls) == capacity + 1
        assert "reader_error" not in state

    try:
        run_scenario()
    finally:
        state["stop"].set()
        thread.join(timeout=1)


def test_input_slot_lifetime_and_contiguous_boundary_prefix():
    values = values_fixture()
    state = read_context()
    slot = {
        "array": np.full(65 * 3 * 3, -99, dtype=np.int8),
        "slot": 0,
        "tensor": None,
    }
    pool = Queue(maxsize=1)
    pool.put(slot)
    state["input_pool"] = pool
    calls = []
    second_read = Event()

    def observed(window):
        calls.append(window)
        if len(calls) == 2:
            second_read.set()

    thread = launch(
        reader.feed_windows, memory_source(values, observed), state
    )

    def run_scenario():
        for index, window in enumerate(reader.read_windows(7, 5, 3), 1):
            item = state["read_queue"].get(timeout=1)
            assert item["index"] == index and item["slot"] is slot
            assert pool.empty() and np.shares_memory(
                item["array"], slot["array"]
            )
            assert item["array"].flags.c_contiguous
            col, row, width, height = map(int, window.flatten())
            assert item["array"].shape == (65, height, width)
            np.testing.assert_array_equal(
                item["array"], values[:, row : row + height, col : col + width]
            )
            if index == 1:
                assert not second_read.wait(timeout=0.15)
            pool.put(slot)
        assert state["read_done"].wait(timeout=1)
        thread.join(timeout=1)
        assert not thread.is_alive() and pool.qsize() == 1
        assert "reader_error" not in state

    try:
        run_scenario()
    finally:
        state["stop"].set()
        thread.join(timeout=1)


def test_reader_stop_returns_acquired_but_unhanded_slot():
    state = read_context(window_size=2, capacity=1)
    pool = Queue(maxsize=2)
    slots = [
        {
            "array": np.zeros(65 * 2 * 2, dtype=np.int8),
            "slot": index,
            "tensor": None,
        }
        for index in range(2)
    ]
    for slot in slots:
        pool.put(slot)
    state["input_pool"] = pool
    second_read = Event()
    calls = []

    def observed(window):
        calls.append(window)
        if len(calls) == 2:
            second_read.set()

    thread = launch(
        reader.feed_windows, memory_source(values_fixture(), observed), state
    )

    def run_scenario():
        assert second_read.wait(timeout=1)
        state["stop"].set()
        assert state["read_done"].wait(timeout=1)
        thread.join(timeout=1)
        assert not thread.is_alive() and pool.qsize() == 1
        handed = state["read_queue"].get_nowait()["slot"]
        returned = pool.get_nowait()
        assert {handed["slot"], returned["slot"]} == {0, 1}
        assert "reader_error" not in state

    try:
        run_scenario()
    finally:
        state["stop"].set()
        thread.join(timeout=1)


def test_reader_stop_unblocks_empty_input_pool_without_reading():
    state = read_context()
    state["input_pool"] = Queue(maxsize=1)
    source = SimpleNamespace(
        width=7, height=5, read=lambda **_kw: pytest.fail("no slot available")
    )
    thread = launch(reader.feed_windows, source, state)
    state["stop"].set()
    assert state["read_done"].wait(timeout=1)
    thread.join(timeout=1)
    assert not thread.is_alive() and state["read_windows"] == 0


@pytest.mark.parametrize(
    "failure", [OSError("read failure"), ValueError("invalid LULC")]
)
def test_reader_failure_sets_error_stop_done_and_returns_slot(failure):
    state = read_context(window_size=2)
    slot = {
        "array": np.zeros(65 * 2 * 2, dtype=np.int8),
        "slot": 0,
        "tensor": None,
    }
    state["input_pool"] = Queue(maxsize=1)
    state["input_pool"].put(slot)

    def read(**kwargs):
        if isinstance(failure, OSError):
            raise failure
        kwargs["out"][:] = 1
        kwargs["out"][64] = 99

    reader.feed_windows(SimpleNamespace(width=2, height=2, read=read), state)
    assert state["stop"].is_set() and state["read_done"].is_set()
    assert isinstance(state["reader_error"], type(failure))
    if isinstance(failure, OSError):
        assert state["reader_error"] is failure
    assert (
        state["read_queue"].empty()
        and state["input_pool"].get_nowait() is slot
    )


def test_output_slot_returns_only_after_ready_event_and_completed_write():
    state = write_context()
    state["output_pool"] = Queue(maxsize=1)
    slot = {
        "array": np.ones(5 * 2 * 3, dtype=np.int16),
        "slot": 0,
        "tensor": None,
    }
    wait_started, ready, write_started, finish_write = (
        Event(),
        Event(),
        Event(),
        Event(),
    )

    def synchronize():
        wait_started.set()
        assert ready.wait(timeout=2)

    def write(array, *, window):
        assert ready.is_set()
        assert np.shares_memory(array, slot["array"])
        assert tuple(window.flatten()) == (0, 0, 3, 2)
        write_started.set()
        assert finish_write.wait(timeout=2)

    state["write_queue"].put(
        {
            "index": 1,
            "window": Window(0, 0, 3, 2),
            "array": slot["array"].reshape(5, 2, 3),
            "ready_event": SimpleNamespace(synchronize=synchronize),
            "slot": slot,
        }
    )
    state["write_queue"].put(None)
    output = SimpleNamespace(
        write=write, close=lambda: pytest.fail("writer must not close output")
    )
    thread = launch(writer.consume_windows, output, state)

    def run_scenario():
        assert wait_started.wait(timeout=1) and state["output_pool"].empty()
        assert not write_started.is_set()
        ready.set()
        assert write_started.wait(timeout=1) and state["output_pool"].empty()
        finish_write.set()
        assert state["write_done"].wait(timeout=1)
        thread.join(timeout=1)
        assert not thread.is_alive() and not state["stop"].is_set()
        assert state["write_windows"] == 1
        assert state["output_pool"].get_nowait() is slot
        assert "write_error" not in state

    try:
        run_scenario()
    finally:
        ready.set()
        finish_write.set()
        state["stop"].set()
        thread.join(timeout=2)


def test_writer_failure_sets_stop_and_unblocks_backpressured_producer():
    state = write_context()
    entered, release, first_put, producer_done = (
        Event(),
        Event(),
        Event(),
        Event(),
    )
    error = OSError("write failure")
    calls = []
    payload = {
        "index": 1,
        "window": Window(0, 0, 1, 1),
        "array": np.ones((5, 1, 1), dtype=np.int16),
        "slot": None,
    }
    state["write_queue"].put(payload)
    state["write_queue"].put(payload)

    def write(*_args, **_kwargs):
        calls.append(True)
        entered.set()
        assert release.wait(timeout=2)
        raise error

    def enqueue():
        while not state["stop"].is_set():
            try:
                state["write_queue"].put(payload, timeout=0.1)
            except Full:
                continue
            first_put.set()
            return

    def produce():
        try:
            for _ in range(2):
                enqueue()
        finally:
            producer_done.set()

    writing = launch(
        writer.consume_windows, SimpleNamespace(write=write), state
    )
    producing = Thread(target=produce, daemon=True)

    def run_scenario():
        assert entered.wait(timeout=1)
        producing.start()
        assert first_put.wait(timeout=1) and not producer_done.is_set()
        assert state["write_queue"].full()
        release.set()
        assert state["write_done"].wait(timeout=1) and producer_done.wait(
            timeout=1
        )
        writing.join(timeout=1)
        producing.join(timeout=1)
        assert state["write_error"] is error and state["stop"].is_set()
        assert (
            calls == [True]
            and not writing.is_alive()
            and not producing.is_alive()
        )

    try:
        run_scenario()
    finally:
        release.set()
        state["stop"].set()
        writing.join(timeout=2)
        if producing.ident is not None:
            producing.join(timeout=2)


@pytest.mark.parametrize("event_failure", [False, True])
def test_writer_error_returns_output_slot_and_preserves_exception(
    event_failure,
):
    state = write_context()
    state["output_pool"] = Queue(maxsize=1)
    slot = {"array": np.ones(5, dtype=np.int16), "slot": 0, "tensor": None}
    error = (
        RuntimeError("ready event failure")
        if event_failure
        else OSError("write failure")
    )

    def fail(*_args, **_kwargs):
        raise error

    state["write_queue"].put(
        {
            "index": 1,
            "window": Window(0, 0, 1, 1),
            "array": slot["array"].reshape(5, 1, 1),
            "ready_event": SimpleNamespace(synchronize=fail)
            if event_failure
            else None,
            "slot": slot,
        }
    )
    output = SimpleNamespace(
        write=(lambda *_a, **_kw: pytest.fail("event failed before write"))
        if event_failure
        else fail
    )
    writer.consume_windows(output, state)
    assert state["write_error"] is error
    assert state["write_done"].is_set() and state["stop"].is_set()
    assert (
        state["output_pool"].get_nowait() is slot
        and state["write_windows"] == 0
    )


def test_writer_stop_unblocks_empty_queue_without_write_or_close():
    state = write_context()
    output = SimpleNamespace(
        write=lambda *_a, **_kw: pytest.fail("nothing queued"),
        close=lambda: pytest.fail("coordinator closes output"),
    )
    thread = launch(writer.consume_windows, output, state)
    state["stop"].set()
    assert state["write_done"].wait(timeout=1)
    thread.join(timeout=1)
    assert not thread.is_alive() and state["write_windows"] == 0


@pytest.mark.parametrize(
    ("model_group", "target_lulc"), [("tree", 2), ("shrub_herb", 11)]
)
def test_prepare_inputs_returns_selected_tiles_and_source_contract(
    tmp_path, model_group, target_lulc
):
    model = tmp_path / "model"
    model.mkdir()
    (model / "supported_years.json").write_text(
        "[2022, 2020, 2022]", encoding="utf-8"
    )
    root = tmp_path / "input"
    selected = [root / "2020/33N/a.tif", root / "2022/33N/b.tif"]
    excluded = [
        root / "2022/35N/other.tif",
        root / "2024/33N/untrained.tif",
        root / "2022/33N/incomplete.tmp.tif",
    ]
    for path in selected + excluded:
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=1,
            height=1,
            count=65,
            dtype="int8",
            nodata=-128,
            crs="EPSG:32633",
            transform=from_origin(500000, 6000000, 10, 10),
        ) as dataset:
            dataset.descriptions = (*AEF_BAND_NAMES, "LULC")
            dataset.write(values_fixture(1, 1))

    result = reader.prepare_inputs(model, root, ["33N"], model_group)

    assert result["tiles"] == selected
    assert result["supported_years"] == (2020, 2022)
    assert result["target_lulc"] == target_lulc
    source = result["source_contract"]
    assert source["feature_names"] == tuple(f"A{i:02d}" for i in range(64))
    assert source["dtype"] == "int8" and source["nodata"] == -128
    assert source["valid_lulc"] == (2, 11)


def test_read_window_fills_buffer_and_keeps_dataset_open(tmp_path):
    source_path = tmp_path / "window_source.tif"
    values = values_fixture(4, 5)
    with rasterio.open(
        source_path,
        "w",
        driver="GTiff",
        width=5,
        height=4,
        count=65,
        dtype="int8",
        nodata=-128,
        crs="EPSG:32633",
        transform=from_origin(500000, 6000000, 10, 10),
    ) as dataset:
        dataset.write(values)

    out = np.empty((65, 2, 2), dtype=np.int8)
    with rasterio.open(source_path) as dataset:
        result = reader.read_window(dataset, Window(2, 1, 2, 2), out=out)
        assert not dataset.closed

    np.testing.assert_array_equal(result, values[:, 1:3, 2:4])
    np.testing.assert_array_equal(out, values[:, 1:3, 2:4])


def test_prepare_output_copies_tags_and_returns_encoding_contract(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    source_profile = {
        "width": 5,
        "height": 4,
        "crs": "EPSG:32633",
        "transform": from_origin(500000, 6000000, 10, 10),
    }
    class_codes = {"Alnus": 1, "background": 0}
    tags = {
        "target_level": "genus",
        "model_group": "tree",
        "model_dir": model.as_posix(),
        "classification_rule": (
            "argmax before probability quantization; "
            "first model class wins exact ties"
        ),
        "class_mapping": json.dumps(
            [
                {"label": "Alnus", "code": 1, "probability_band": 1},
                {"label": "background", "code": 0, "probability_band": 2},
            ]
        ),
        "probability_scale_factor": "10000",
        "probability_valid_range": "0 10000",
        "inference_backend": "cpu",
    }
    metadata = {
        "model_dir": model,
        "target_level": "genus",
        "model_group": "tree",
        "dataset_tags": tags,
    }
    original_tags = tags.copy()

    result = writer.prepare_output(source_profile, class_codes, metadata)

    assert result["dataset_tags"] == original_tags
    assert result["dataset_tags"] is not tags
    result["dataset_tags"]["inference_backend"] = "changed"
    assert tags == original_tags
    assert metadata["dataset_tags"] is tags
    profile = result["profile"]
    assert profile["width"] == 5 and profile["height"] == 4
    assert profile["count"] == 3 and profile["dtype"] == "int16"
    assert profile["nodata"] == -32768
    assert profile["crs"] == source_profile["crs"]
    assert profile["transform"] == source_profile["transform"]
    encoding = result["encoding_contract"]
    assert encoding["dtype"] == "int16" and encoding["nodata"] == -32768
    assert encoding["scale"] == 10000 and encoding["block_size"] == 1024


def test_write_window_changes_only_the_requested_pixels(tmp_path):
    output_path = tmp_path / "window_output.tif"
    initial = np.full((3, 4, 5), -32768, dtype=np.int16)
    values = np.arange(12, dtype=np.int16).reshape(3, 2, 2)
    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        width=5,
        height=4,
        count=3,
        dtype="int16",
        nodata=-32768,
        crs="EPSG:32633",
        transform=from_origin(500000, 6000000, 10, 10),
    ) as dataset:
        dataset.write(initial)
        assert writer.write_window(dataset, values, Window(2, 1, 2, 2)) is None
        assert not dataset.closed

    expected = initial.copy()
    expected[:, 1:3, 2:4] = values
    with rasterio.open(output_path) as dataset:
        np.testing.assert_array_equal(dataset.read(), expected)


def test_writer_summary_reports_completed_and_total_windows(
    caplog, monkeypatch
):
    caplog.set_level(logging.INFO, logger="predictor")
    monkeypatch.setattr(logging.getLogger("predictor"), "propagate", True)
    state = write_context(capacity=3)
    state.update(expected=2, source_relative="2024/32N/log.tif")
    for index in (1, 2):
        state["write_queue"].put(
            dict(
                index=index,
                window=Window(0, 0, 2, 2),
                array=np.ones((6, 2, 2), dtype=np.int16),
            )
        )
    state["write_queue"].put(None)
    output = SimpleNamespace(write=lambda *_args, **_kwargs: None)
    writer.consume_windows(output, state)
    assert state["write_windows"] == 2
    for index in (1, 2):
        assert f"window_index={index}/2" in caplog.text
    assert "source_relative=2024/32N/log.tif" in caplog.text
