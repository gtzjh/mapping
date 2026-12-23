# Copyright (c) 2026 mapping contributors.
"""有界窗口读写的 CPU 检查. 不加载模型或使用 CUDA."""

from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
from queue import Empty
from queue import Full
from queue import Queue
from threading import Event
from threading import Thread
from types import SimpleNamespace
from unittest.mock import call
from unittest.mock import Mock

import numpy as np
from numpy.typing import NDArray
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window
from test_predictor_year_pipeline import write_input_tile

from predictor import predict as pipeline
from predictor import processor
from predictor import reader
from predictor import writer


def values_fixture(height: int = 5, width: int = 7) -> NDArray[np.int8]:
    """Make a small AEF and LULC raster with distinct pixels."""
    values = np.ones((65, height, width), dtype=np.int8)
    values[:5] = (
        np.arange(5 * height * width, dtype=np.int16)
        .reshape(5, height, width)
        .astype(np.int8)
    )
    values[64] = 2
    return values


def read_context(window_size: int = 3, capacity: int = 2) -> dict:
    """Build a read queue with stop and completion events."""
    return {
        "window_size": window_size,
        "read_queue": Queue(maxsize=capacity),
        "stop": Event(),
        "read_done": Event(),
    }


def write_context(capacity: int = 2) -> dict:
    """Build a write queue with stop and completion events."""
    return {
        "write_queue": Queue(maxsize=capacity),
        "stop": Event(),
        "write_done": Event(),
    }


def launch(
    function: Callable[[object, dict], None], handle: object, context: dict
) -> Thread:
    """Start a worker that borrows its dataset from the coordinator."""
    thread = Thread(target=function, args=(handle, context), daemon=True)
    thread.start()
    return thread


def memory_source(
    values: NDArray[np.int8], on_read: Callable[[Window], None] | None = None
) -> SimpleNamespace:
    """Provide Rasterio-style window reads over an in-memory array."""

    def read(
        *, window: Window, out: NDArray[np.int8] | None = None
    ) -> NDArray[np.int8]:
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


def _forward_read_windows(
    read_state: dict,
    write_state: dict,
    seen: list[tuple[int, tuple[float, ...]]],
) -> None:
    """Forward each read window and the final sentinel."""
    while (
        not read_state["read_done"].is_set()
        or not read_state["read_queue"].empty()
    ):
        try:
            item = read_state["read_queue"].get(timeout=0.1)
        except Empty:
            continue
        np.testing.assert_equal(item["array"].dtype, np.int8)
        np.testing.assert_equal(item["array"].flags.c_contiguous, True)
        np.testing.assert_equal(
            item["slot"] is None,
            True,
            err_msg="item['slot'] is None",
        )
        seen.append((item["index"], tuple(item["window"].flatten())))
        # 预先编码的数组只验证窗口 I/O。
        # 模型语义由处理器测试覆盖。
        write_state["write_queue"].put(
            {
                "index": item["index"],
                "window": item["window"],
                "array": (item["array"][:6].astype(np.int16) + 128).astype(
                    np.uint8
                ),
                "slot": None,
            },
            timeout=1,
        )
    write_state["write_queue"].put(None, timeout=1)


def test_real_tiff_queue_preserves_pixels_order_and_boundary_windows(
    tmp_path: Path,
) -> None:
    """Round-trip all six windows through the I/O queues."""
    values = values_fixture()
    source_path = tmp_path / "source.tif"
    class_path = tmp_path / "output_class.tmp.tif"
    prob_path = tmp_path / "output_prob.tmp.tif"
    write_input_tile(
        source_path, values, "EPSG:32633", from_origin(500000, 6000000, 10, 10)
    )
    read_state, write_state = read_context(), write_context()
    write_state["stop"] = read_state["stop"]
    seen: list[tuple[int, tuple[float, ...]]] = []
    with rasterio.open(source_path) as source:
        reader.validate_source(source)
        profile = writer.build_output_profile(source.profile, 5)
        with (
            rasterio.open(prob_path, "w", **profile) as output,
            rasterio.open(
                class_path, "w", **(profile | {"count": 1})
            ) as classes,
        ):
            write_state["class_dataset"] = classes
            reading = launch(reader.feed_windows, source, read_state)
            writing = launch(writer.consume_windows, output, write_state)

            def run_scenario() -> None:
                _forward_read_windows(read_state, write_state, seen)
                reading.join(timeout=2)
                writing.join(timeout=2)
                np.testing.assert_equal(reading.is_alive(), False)
                np.testing.assert_equal(writing.is_alive(), False)
                np.testing.assert_equal(source.closed, False)
                np.testing.assert_equal(output.closed, False)
                np.testing.assert_equal(classes.closed, False)

            try:
                run_scenario()
            finally:
                read_state["stop"].set()
                reading.join(timeout=2)
                writing.join(timeout=2)
    np.testing.assert_equal("reader_error" not in read_state, True)
    np.testing.assert_equal("write_error" not in write_state, True)
    expected = list(
        enumerate(
            [
                tuple(window.flatten())
                for window in reader.read_windows(7, 5, 3)
            ],
            1,
        )
    )
    np.testing.assert_equal(seen, expected)
    np.testing.assert_equal(
        read_state["read_windows"], write_state["write_windows"]
    )
    np.testing.assert_equal(write_state["write_windows"], 6)
    np.testing.assert_equal(read_state["read_done"].is_set(), True)
    np.testing.assert_equal(write_state["write_done"].is_set(), True)
    _check_queue_tiffs(class_path, prob_path, values)


def _check_queue_tiffs(
    class_path: Path, prob_path: Path, values: NDArray[np.int8]
) -> None:
    """Verify both temporary rasters written by the queues."""
    np.testing.assert_equal(class_path.is_file(), True)
    np.testing.assert_equal(prob_path.is_file(), True)
    np.testing.assert_equal(
        (class_path.parent / "output_class.tif").exists(), False
    )
    np.testing.assert_equal(
        (prob_path.parent / "output_prob.tif").exists(), False
    )
    with (
        rasterio.open(prob_path) as output,
        rasterio.open(class_path) as classes,
    ):
        np.testing.assert_equal((output.count, classes.count), (5, 1))
        np.testing.assert_array_equal(
            np.concatenate((output.read(), classes.read())),
            (values[:6].astype(np.int16) + 128).astype(np.uint8),
        )


@pytest.mark.parametrize("capacity", [1, 3])
def test_reader_backpressure_bounds_prefetch_and_stops(capacity: int) -> None:
    """Stop the reader while it waits for room in a full queue."""
    state = read_context(window_size=2, capacity=capacity)
    pending_read = Event()
    calls = []

    def observed(window: Window) -> None:
        calls.append(window)
        if len(calls) == capacity + 1:
            pending_read.set()

    thread = launch(
        reader.feed_windows,
        memory_source(values_fixture(8, 8), observed),
        state,
    )

    def run_scenario() -> None:
        np.testing.assert_equal(pending_read.wait(timeout=1), True)
        np.testing.assert_equal(state["read_queue"].full(), True)
        np.testing.assert_equal(len(calls), capacity + 1)
        np.testing.assert_equal(state["read_done"].is_set(), False)
        state["stop"].set()
        np.testing.assert_equal(state["read_done"].wait(timeout=1), True)
        thread.join(timeout=1)
        np.testing.assert_equal(thread.is_alive(), False)
        np.testing.assert_equal(len(calls), capacity + 1)
        np.testing.assert_equal("reader_error" not in state, True)

    try:
        run_scenario()
    finally:
        state["stop"].set()
        thread.join(timeout=1)


def test_input_slot_lifetime_and_contiguous_boundary_prefix() -> None:
    """Reuse a single slot only after its consumer releases it."""
    values = values_fixture()
    state = read_context()
    slot: dict = {
        "array": np.full(65 * 3 * 3, -99, dtype=np.int8),
        "slot": 0,
        "tensor": None,
    }
    pool: Queue[dict] = Queue(maxsize=1)
    pool.put(slot)
    state["input_pool"] = pool
    calls = []
    second_read = Event()

    def observed(window: Window) -> None:
        calls.append(window)
        if len(calls) == 2:
            second_read.set()

    thread = launch(
        reader.feed_windows, memory_source(values, observed), state
    )

    def run_scenario() -> None:
        for index, window in enumerate(reader.read_windows(7, 5, 3), 1):
            item = state["read_queue"].get(timeout=1)
            np.testing.assert_equal(item["index"], index)
            np.testing.assert_equal(
                item["slot"] is slot, True, err_msg="item['slot'] is slot"
            )
            np.testing.assert_equal(pool.empty(), True)
            np.testing.assert_equal(
                np.shares_memory(item["array"], slot["array"]), True
            )
            np.testing.assert_equal(item["array"].flags.c_contiguous, True)
            col, row, width, height = map(int, window.flatten())
            np.testing.assert_equal(item["array"].shape, (65, height, width))
            np.testing.assert_array_equal(
                item["array"], values[:, row : row + height, col : col + width]
            )
            if index == 1:
                np.testing.assert_equal(second_read.wait(timeout=0.15), False)
            pool.put(slot)
        np.testing.assert_equal(state["read_done"].wait(timeout=1), True)
        thread.join(timeout=1)
        np.testing.assert_equal(thread.is_alive(), False)
        np.testing.assert_equal(pool.qsize(), 1)
        np.testing.assert_equal("reader_error" not in state, True)

    try:
        run_scenario()
    finally:
        state["stop"].set()
        thread.join(timeout=1)


def test_reader_stop_returns_acquired_but_unhanded_slot() -> None:
    """Return the unqueued slot once when a full read queue stops."""
    state = read_context(window_size=2, capacity=1)
    pool: Queue[dict] = Queue(maxsize=2)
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

    def observed(window: Window) -> None:
        calls.append(window)
        if len(calls) == 2:
            second_read.set()

    thread = launch(
        reader.feed_windows, memory_source(values_fixture(), observed), state
    )

    def run_scenario() -> None:
        np.testing.assert_equal(second_read.wait(timeout=1), True)
        state["stop"].set()
        np.testing.assert_equal(state["read_done"].wait(timeout=1), True)
        thread.join(timeout=1)
        np.testing.assert_equal(thread.is_alive(), False)
        np.testing.assert_equal(pool.qsize(), 1)
        handed = state["read_queue"].get_nowait()["slot"]
        returned = pool.get_nowait()
        np.testing.assert_equal({handed["slot"], returned["slot"]}, {0, 1})
        np.testing.assert_equal("reader_error" not in state, True)

    try:
        run_scenario()
    finally:
        state["stop"].set()
        thread.join(timeout=1)


def test_reader_stop_unblocks_empty_input_pool_without_reading() -> None:
    """Release a waiting reader before it calls the source."""
    state = read_context()
    state["input_pool"] = Queue(maxsize=1)
    source = SimpleNamespace(
        width=7,
        height=5,
        read=Mock(side_effect=pytest.fail.Exception("no slot available")),
    )
    thread = launch(reader.feed_windows, source, state)
    state["stop"].set()
    np.testing.assert_equal(state["read_done"].wait(timeout=1), True)
    thread.join(timeout=1)
    np.testing.assert_equal(thread.is_alive(), False)
    np.testing.assert_equal(state["read_windows"], 0)


@pytest.mark.parametrize(
    "failure", [OSError("read failure"), ValueError("invalid LULC")]
)
def test_reader_failure_sets_error_stop_done_and_returns_slot(
    failure: Exception,
) -> None:
    """Retain the read error and release the owned input slot."""
    state = read_context(window_size=2)
    slot: dict = {
        "array": np.zeros(65 * 2 * 2, dtype=np.int8),
        "slot": 0,
        "tensor": None,
    }
    state["input_pool"] = Queue(maxsize=1)
    state["input_pool"].put(slot)

    def read(*, window: Window, out: NDArray[np.int8]) -> None:
        if isinstance(failure, OSError):
            raise failure
        out[...] = 1
        out[64, : int(window.height), : int(window.width)] = 99

    reader.feed_windows(SimpleNamespace(width=2, height=2, read=read), state)
    np.testing.assert_equal(state["stop"].is_set(), True)
    np.testing.assert_equal(state["read_done"].is_set(), True)
    np.testing.assert_equal(
        isinstance(state["reader_error"], type(failure)), True
    )
    if isinstance(failure, OSError):
        np.testing.assert_equal(
            state["reader_error"] is failure,
            True,
            err_msg="state['reader_error'] is failure",
        )
    np.testing.assert_equal(state["read_queue"].empty(), True)
    np.testing.assert_equal(
        state["input_pool"].get_nowait() is slot,
        True,
        err_msg="state['input_pool'].get_nowait() is slot",
    )


def _gated_output(
    slot: dict, ready: Event, write_started: Event, finish_write: Event
) -> SimpleNamespace:
    """Enforce slot ownership throughout the write operation."""

    def write(array: NDArray[np.uint8], *, window: Window) -> None:
        if not ready.is_set():
            message = "Write began before the ready event"
            raise AssertionError(message)
        if not np.shares_memory(array, slot["array"]):
            message = "Write received a different output slot"
            raise AssertionError(message)
        geometry = tuple(window.flatten())
        if geometry != (0, 0, 3, 2):
            message = f"Expected (0, 0, 3, 2), received {geometry!r}"
            raise AssertionError(message)
        write_started.set()
        if not finish_write.wait(timeout=2):
            message = "Timed out waiting for write completion"
            raise AssertionError(message)

    return SimpleNamespace(
        write=write, close=lambda: pytest.fail("writer must not close output")
    )


def test_output_slot_returns_only_after_ready_event_and_completed_write() -> (
    None
):
    """Hold the slot through transfer completion and both writes."""
    state = write_context()
    state["output_pool"] = Queue(maxsize=1)
    slot: dict = {
        "array": np.ones(5 * 2 * 3, dtype=np.uint8),
        "slot": 0,
        "tensor": None,
    }
    wait_started, ready = Event(), Event()
    class_started, finish_class = Event(), Event()
    prob_started, finish_prob = Event(), Event()

    def synchronize() -> None:
        wait_started.set()
        if not ready.wait(timeout=2):
            message = "Timed out waiting for the ready event"
            raise AssertionError(message)

    state["write_queue"].put(
        {
            "index": 1,
            "window": Window(0, 0, 3, 2),
            "array": slot["array"].reshape((5, 2, 3)),
            "ready_event": SimpleNamespace(synchronize=synchronize),
            "slot": slot,
        }
    )
    state["write_queue"].put(None)
    state["class_dataset"] = _gated_output(
        slot, ready, class_started, finish_class
    )
    output = _gated_output(slot, ready, prob_started, finish_prob)
    thread = launch(writer.consume_windows, output, state)

    def run_scenario() -> None:
        np.testing.assert_equal(wait_started.wait(timeout=1), True)
        np.testing.assert_equal(state["output_pool"].empty(), True)
        np.testing.assert_equal(
            (class_started.is_set(), prob_started.is_set()), (False, False)
        )
        ready.set()
        for started, finished in (
            (class_started, finish_class),
            (prob_started, finish_prob),
        ):
            np.testing.assert_equal(started.wait(timeout=1), True)
            np.testing.assert_equal(state["output_pool"].empty(), True)
            np.testing.assert_equal(state["write_windows"], 0)
            finished.set()
        np.testing.assert_equal(state["write_done"].wait(timeout=1), True)
        thread.join(timeout=1)
        np.testing.assert_equal(thread.is_alive(), False)
        np.testing.assert_equal(state["stop"].is_set(), False)
        np.testing.assert_equal(state["write_windows"], 1)
        np.testing.assert_equal(
            state["output_pool"].get_nowait() is slot,
            True,
            err_msg="state['output_pool'].get_nowait() is slot",
        )
        np.testing.assert_equal("write_error" not in state, True)

    try:
        run_scenario()
    finally:
        ready.set()
        finish_class.set()
        finish_prob.set()
        state["stop"].set()
        thread.join(timeout=2)


def _produce_two_windows(
    state: dict, payload: dict, first_put: Event, producer_done: Event
) -> None:
    """Offer two windows until the writer asks the producer to stop."""

    def enqueue() -> None:
        while not state["stop"].is_set():
            try:
                state["write_queue"].put(payload, timeout=0.1)
            except Full:
                continue
            first_put.set()
            return

    try:
        for _ in range(2):
            enqueue()
    finally:
        producer_done.set()


def test_writer_failure_sets_stop_and_unblocks_backpressured_producer() -> (
    None
):
    """Stop a blocked producer and preserve the writer failure."""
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
        "array": np.ones((5, 1, 1), dtype=np.uint8),
        "slot": None,
    }
    state["write_queue"].put(payload)
    state["write_queue"].put(payload)

    def write(array: NDArray[np.uint8], *, window: Window) -> None:
        calls.append((array, window))
        entered.set()
        if not release.wait(timeout=2):
            message = "Timed out waiting for the producer to release the write"
            raise AssertionError(message)
        raise error

    writing = launch(
        writer.consume_windows, SimpleNamespace(write=write), state
    )
    producing = Thread(
        target=_produce_two_windows,
        args=(state, payload, first_put, producer_done),
        daemon=True,
    )

    def run_scenario() -> None:
        np.testing.assert_equal(entered.wait(timeout=1), True)
        producing.start()
        np.testing.assert_equal(first_put.wait(timeout=1), True)
        np.testing.assert_equal(producer_done.is_set(), False)
        np.testing.assert_equal(state["write_queue"].full(), True)
        release.set()
        np.testing.assert_equal(state["write_done"].wait(timeout=1), True)
        np.testing.assert_equal(producer_done.wait(timeout=1), True)
        writing.join(timeout=1)
        producing.join(timeout=1)
        np.testing.assert_equal(
            state["write_error"] is error,
            True,
            err_msg="state['write_error'] is error",
        )
        np.testing.assert_equal(state["stop"].is_set(), True)
        np.testing.assert_equal(len(calls), 1)
        np.testing.assert_equal(writing.is_alive(), False)
        np.testing.assert_equal(producing.is_alive(), False)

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
    event_failure: bool,
) -> None:
    """Return the slot on transfer and write errors."""
    state = write_context()
    state["output_pool"] = Queue(maxsize=1)
    slot: dict = {
        "array": np.ones(5, dtype=np.uint8),
        "slot": 0,
        "tensor": None,
    }
    error = (
        RuntimeError("ready event failure")
        if event_failure
        else OSError("write failure")
    )

    fail = Mock(side_effect=error)

    state["write_queue"].put(
        {
            "index": 1,
            "window": Window(0, 0, 1, 1),
            "array": slot["array"].reshape((5, 1, 1)),
            "ready_event": SimpleNamespace(synchronize=fail)
            if event_failure
            else None,
            "slot": slot,
        }
    )
    output = SimpleNamespace(
        write=Mock(
            side_effect=pytest.fail.Exception("event failed before write")
        )
        if event_failure
        else fail
    )
    writer.consume_windows(output, state)
    np.testing.assert_equal(
        state["write_error"] is error,
        True,
        err_msg="state['write_error'] is error",
    )
    np.testing.assert_equal(state["write_done"].is_set(), True)
    np.testing.assert_equal(state["stop"].is_set(), True)
    np.testing.assert_equal(
        state["output_pool"].get_nowait() is slot,
        True,
        err_msg="state['output_pool'].get_nowait() is slot",
    )
    np.testing.assert_equal(state["write_windows"], 0)


def test_second_write_failure_returns_slot_without_counting_window() -> None:
    """A failure after the class write must not complete the window."""
    state = write_context()
    pool: Queue[dict] = Queue(1)
    values = np.arange(8, dtype=np.uint8).reshape(4, 1, 2)
    slot = {"array": values, "slot": 0}
    error = OSError("probability write failed")
    classes = SimpleNamespace(write=Mock())
    probabilities = SimpleNamespace(write=Mock(side_effect=error))
    state.update(output_pool=pool, class_dataset=classes)
    window = Window(1, 2, 2, 1)
    state["write_queue"].put(
        {"slot": slot, "array": values, "window": window, "index": 1}
    )
    state["write_queue"].put(None)

    writer.consume_windows(probabilities, state)

    classes.write.assert_called_once()
    probabilities.write.assert_called_once()
    for output, expected in (
        (classes, values[-1:]),
        (probabilities, values[:-1]),
    ):
        np.testing.assert_array_equal(output.write.call_args.args[0], expected)
        np.testing.assert_equal(
            output.write.call_args.kwargs["window"], window
        )
    np.testing.assert_equal(state["write_error"] is error, True)
    np.testing.assert_equal(state["stop"].is_set(), True)
    np.testing.assert_equal(state["write_done"].is_set(), True)
    np.testing.assert_equal(state["write_windows"], 0)
    np.testing.assert_equal(pool.get_nowait() is slot, True)


def test_writer_stop_unblocks_empty_queue_without_write_or_close() -> None:
    """Stop an idle writer without taking ownership of its dataset."""
    state = write_context()
    output = SimpleNamespace(
        write=Mock(side_effect=pytest.fail.Exception("nothing queued")),
        close=lambda: pytest.fail("coordinator closes output"),
    )
    thread = launch(writer.consume_windows, output, state)
    state["stop"].set()
    np.testing.assert_equal(state["write_done"].wait(timeout=1), True)
    thread.join(timeout=1)
    np.testing.assert_equal(thread.is_alive(), False)
    np.testing.assert_equal(state["write_windows"], 0)


@pytest.mark.parametrize(
    ("model_group", "target_lulc"), [("tree", 2), ("shrub_herb", 11)]
)
def test_prepare_inputs_returns_selected_tiles_and_source_contract(
    tmp_path: Path, model_group: str, target_lulc: int
) -> None:
    """Check selected tiles and their source contract."""
    model = tmp_path / "model"
    model.mkdir()
    (model / "supported_years.json").write_text(
        "[2022, 2020, 2022]", encoding="utf-8"
    )
    root = tmp_path / "input"
    selected = [
        root / "2020/33N/a.tif",
        root / "2022/33N/b.tif",
        root / "2024/33N/untrained.tif",
    ]
    excluded = [
        root / "2022/35N/other.tif",
        root / "2022/33N/incomplete.tmp.tif",
    ]
    for path in selected + excluded:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_input_tile(
            path,
            values_fixture(1, 1),
            "EPSG:32633",
            from_origin(500000, 6000000, 10, 10),
        )

    result = reader.prepare_inputs(model, root, ["33N"], model_group)

    np.testing.assert_equal(result["tiles"], selected)
    np.testing.assert_equal(result["supported_years"], (2020, 2022))
    np.testing.assert_equal(result["target_lulc"], target_lulc)
    source = result["source_contract"]
    np.testing.assert_equal(
        source["feature_names"], tuple(f"A{i:02d}" for i in range(64))
    )
    np.testing.assert_equal(source["dtype"], "int8")
    np.testing.assert_equal(source["nodata"], -128)
    np.testing.assert_equal(source["valid_lulc"], (2, 11))


def test_read_window_fills_buffer_and_keeps_dataset_open(
    tmp_path: Path,
) -> None:
    """Read the requested pixels into a caller-owned buffer."""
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
        result = reader.read_window_into(dataset, Window(2, 1, 2, 2), out)
        if result is not out:
            pytest.fail("The buffered read returned a different array")
        edge = reader.read_window(dataset, Window(4, 3, 1, 1))
        np.testing.assert_equal(edge.flags.c_contiguous, True)
        np.testing.assert_equal(edge.dtype, values.dtype)
        np.testing.assert_array_equal(edge, values[:, 3:4, 4:5])
        np.testing.assert_equal(dataset.closed, False)

    np.testing.assert_array_equal(result, values[:, 1:3, 2:4])
    np.testing.assert_array_equal(out, values[:, 1:3, 2:4])


def test_prepare_output_copies_tags_and_returns_encoding_contract(
    tmp_path: Path,
) -> None:
    """Copy the caller's tags and preserve the output encoding."""
    model = tmp_path / "model"
    model.mkdir()
    source_profile = {
        "width": 5,
        "height": 4,
        "crs": "EPSG:32633",
        "transform": from_origin(500000, 6000000, 10, 10),
    }
    class_codes = {"Alnus": 1, "background": 0}
    expected = {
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
        "probability_scale_factor": "254",
        "probability_valid_range": "0 254",
    }
    metadata: dict = {"model_dir": model, "model_group": "tree"}
    fallback = writer.prepare_output(source_profile, class_codes, metadata)
    np.testing.assert_equal(fallback["dataset_tags"], expected)
    tags = expected | {
        "inference_backend": "cpu",
        "survey_origin": "窗口观测",
    }
    metadata["dataset_tags"] = tags
    original_tags = tags.copy()

    result = writer.prepare_output(source_profile, class_codes, metadata)

    np.testing.assert_equal(result["dataset_tags"], original_tags)
    np.testing.assert_equal(
        result["dataset_tags"] is not tags,
        True,
        err_msg="result['dataset_tags'] is not tags",
    )
    result["dataset_tags"]["inference_backend"] = "changed"
    np.testing.assert_equal(tags, original_tags)
    np.testing.assert_equal(
        metadata["dataset_tags"] is tags,
        True,
        err_msg="metadata['dataset_tags'] is tags",
    )
    profile = result["profile"]
    np.testing.assert_equal(profile["width"], 5)
    np.testing.assert_equal(profile["height"], 4)
    np.testing.assert_equal(profile["count"], 2)
    class_profile = result["class_profile"]
    np.testing.assert_equal(class_profile, profile | {"count": 1})
    np.testing.assert_equal(profile["dtype"], "uint8")
    np.testing.assert_equal(profile["nodata"], 255)
    np.testing.assert_equal(profile["crs"], source_profile["crs"])
    np.testing.assert_equal(profile["transform"], source_profile["transform"])
    encoding = result["encoding_contract"]
    np.testing.assert_equal(encoding["dtype"], "uint8")
    np.testing.assert_equal(encoding["nodata"], 255)
    np.testing.assert_equal(encoding["scale"], 254)
    np.testing.assert_equal(encoding["block_size"], 1024)

    np.testing.assert_equal(
        {"zstd_level", "num_threads"}.intersection(profile), set()
    )
    for name, product_profile in (("prob", profile), ("class", class_profile)):
        _check_written_tags(
            tmp_path / f"tagged_{name}.tif",
            product_profile,
            class_codes,
            result["dataset_tags"],
        )


def _check_written_tags(
    path: Path, profile: dict, class_codes: dict, tags: dict[str, str]
) -> None:
    """Inspect band metadata after closing and reopening the TIFF."""
    with rasterio.open(path, "w", **profile) as output:
        writer.configure_output(output, class_codes, tags, "2024/32N/test.tif")
        duplicate_tags = tags | {"source_tile_path": "duplicate"}
        with pytest.raises(TypeError, match="source_tile_path"):
            writer.configure_output(
                output, class_codes, duplicate_tags, "2024/32N/test.tif"
            )
    with rasterio.open(path) as output:
        actual_tags = output.tags()
        np.testing.assert_equal(actual_tags["survey_origin"], "窗口观测")
        np.testing.assert_equal(
            actual_tags["source_tile_path"], "2024/32N/test.tif"
        )
        np.testing.assert_equal(
            actual_tags["class_mapping"], tags["class_mapping"]
        )
        np.testing.assert_equal(
            actual_tags["classification_rule"], tags["classification_rule"]
        )
        np.testing.assert_equal(output.offsets, (0.0,) * output.count)
        if output.count == 1:
            np.testing.assert_equal(output.descriptions, ("predicted_class",))
            np.testing.assert_equal(output.scales, (1.0,))
        else:
            np.testing.assert_equal(
                output.descriptions,
                ("probability_Alnus", "probability_background"),
            )
            np.testing.assert_equal(output.scales, (1 / 254, 1 / 254))
            for band, (label, code) in enumerate(class_codes.items(), 1):
                np.testing.assert_equal(
                    output.tags(band)["class_label"], label
                )
                np.testing.assert_equal(
                    output.tags(band)["class_code"], str(code)
                )


def test_write_window_changes_only_the_requested_pixels(
    tmp_path: Path,
) -> None:
    """Write one subwindow without changing surrounding pixels."""
    output_path = tmp_path / "window_output.tif"
    initial = np.full((3, 4, 5), 255, dtype=np.uint8)
    values = np.arange(12, dtype=np.uint8).reshape(3, 2, 2)
    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        width=5,
        height=4,
        count=3,
        dtype="uint8",
        nodata=255,
        crs="EPSG:32633",
        transform=from_origin(500000, 6000000, 10, 10),
    ) as dataset:
        dataset.write(initial)
        write = Mock(wraps=writer.write_window)
        np.testing.assert_equal(
            write(dataset, values, Window(2, 1, 2, 2)) is None,
            True,
            err_msg="write(dataset, values, Window(2, 1, 2, 2)) is None",
        )
        np.testing.assert_equal(dataset.closed, False)

    expected = initial.copy()
    expected[:, 1:3, 2:4] = values
    with rasterio.open(output_path) as dataset:
        np.testing.assert_array_equal(dataset.read(), expected)


def test_writer_summary_reports_completed_and_total_windows(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Report both the completed index and the total window count."""
    caplog.set_level(logging.INFO, logger="predictor")
    monkeypatch.setattr(logging.getLogger("predictor"), "propagate", True)
    state = write_context(capacity=3)
    state.update(expected=2, source_relative="2024/32N/log.tif")
    for index in (1, 2):
        state["write_queue"].put(
            {
                "index": index,
                "window": Window(0, 0, 2, 2),
                "array": np.ones((6, 2, 2), dtype=np.uint8),
            }
        )
    state["write_queue"].put(None)
    output = SimpleNamespace(write=Mock(return_value=None))
    writer.consume_windows(output, state)
    np.testing.assert_equal(state["write_windows"], 2)
    for index in (1, 2):
        np.testing.assert_equal(f"window_index={index}/2" in caplog.text, True)
    np.testing.assert_equal(
        "source_relative=2024/32N/log.tif" in caplog.text, True
    )


def test_queue_modes_preserve_drain_and_future_order() -> None:
    """Preserve FIFO draining and observe the consumer after Full."""
    stop, done = Event(), Event()
    buffer: Queue[int] = Queue(maxsize=2)
    queue = Mock(wraps=buffer, spec=Queue)
    buffer.put_nowait(7)
    buffer.put_nowait(9)
    done.set()
    stop.set()
    result = processor.take_until_drained(queue, stop, done)
    np.testing.assert_equal(result, None)
    queue.get.assert_not_called()
    stop.clear()
    for expected in (7, 9, None):
        result = processor.take_until_drained(queue, stop, done)
        np.testing.assert_equal(result, expected)
    np.testing.assert_equal(queue.get.call_count, 2)
    queue.get.assert_has_calls([call(timeout=0.1), call(timeout=0.1)])

    # A timed-out get retries the same wait. The FIFO remains untouched.
    queue.get.side_effect = [Empty(), 13]
    np.testing.assert_equal(processor.take(queue, stop), 13)
    queue.get.assert_has_calls([call(timeout=0.1)] * 4)

    _check_consumer_after_full(stop)


def _check_consumer_after_full(stop: Event) -> None:
    """Inspect the consumer only when the put operation sees Full."""
    trace = Mock()
    trace.queue = Mock(spec=Queue)
    trace.future = Mock(spec=Future)
    np.testing.assert_equal(
        processor.put_with_future(trace.queue, None, stop, trace.future), True
    )
    trace.queue.put.assert_called_once_with(None, timeout=0.1)
    trace.future.done.assert_not_called()
    trace.future.result.assert_not_called()

    trace.reset_mock()
    trace.queue.put.side_effect = [Full(), Full(), None]
    trace.future.done.side_effect = [False, True]
    np.testing.assert_equal(
        processor.put_with_future(trace.queue, 2, stop, trace.future), True
    )
    put = call.queue.put(2, timeout=0.1)
    expected_calls = [
        put,
        call.future.done(),
        put,
        call.future.done(),
        call.future.result(),
        put,
    ]
    if trace.mock_calls != expected_calls:
        pytest.fail(f"Expected {expected_calls!r}, got {trace.mock_calls!r}")

    trace.reset_mock()
    problem = OSError("stopped consuming")
    trace.queue.put.side_effect = Full()
    trace.future.done.side_effect = None
    trace.future.done.return_value = True
    trace.future.result.side_effect = problem
    with pytest.raises(OSError, match="stopped consuming") as caught:
        processor.put_with_future(trace.queue, 2, stop, trace.future)
    if caught.value is not problem:
        pytest.fail(f"Expected the consumer exception, got {caught.value!r}")
    expected_calls = [put, call.future.done(), call.future.result()]
    if trace.mock_calls != expected_calls:
        pytest.fail(f"Expected {expected_calls!r}, got {trace.mock_calls!r}")


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, {}),
        ({"write_threads": 4}, {"zstd_level": 9, "num_threads": 4}),
        ({"zstd_level": 7}, {"zstd_level": 7, "num_threads": 1}),
        ({"torch_threads": 4}, {"zstd_level": 9, "num_threads": 1}),
        (
            {"zstd_level": 5, "write_threads": 3},
            {"zstd_level": 5, "num_threads": 3},
        ),
        (
            {
                "zstd_level": pipeline.ZSTD_LEVEL,
                "write_threads": pipeline.WRITE_THREADS,
            },
            {"zstd_level": 1, "num_threads": 1},
        ),
        (
            {"zstd_level": 0, "write_threads": 0},
            {"zstd_level": 0, "num_threads": 0},
        ),
        (
            {"zstd_level": None, "write_threads": None},
            {"zstd_level": None, "num_threads": None},
        ),
    ],
    ids=[
        "omitted",
        "threads-only",
        "level-only",
        "unrelated",
        "both",
        "production-defaults",
        "zero",
        "explicit-none",
    ],
)
def test_output_creation_options_are_explicit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    options: dict[str, int | None],
    expected: dict[str, int | None],
) -> None:
    """Observe GDAL creation options at the raster open call."""
    source_path = tmp_path / "source.tif"
    output_path = tmp_path / "out.tif"
    write_input_tile(
        source_path,
        values_fixture(1, 1),
        "EPSG:32633",
        from_origin(500000, 6000000, 10, 10),
    )
    context = {
        "options": options,
        "input_root": tmp_path,
        "overwrite": True,
        "class_codes": {"Alnus": 1, "background": 0},
        "dataset_tags": {},
    }
    with rasterio.open(source_path) as source:
        first_output = Mock(count=1)
        opener = Mock(
            side_effect=[source, first_output, OSError("stop at output open")]
        )
        monkeypatch.setattr(rasterio, "open", opener)
        outcome = pipeline.process_tile(source_path, output_path, context)
    np.testing.assert_equal(outcome, ("failed", "stop at output open"))
    np.testing.assert_equal(opener.call_count, 3)
    first_output.close.assert_called_once()
    for request, product, count in zip(
        opener.call_args_list[1:], ("class", "prob"), (1, 2), strict=True
    ):
        destination = output_path.with_name(f"out_{product}.tmp.tif")
        np.testing.assert_equal(request.args, (destination, "w"))
        np.testing.assert_equal(request.kwargs["count"], count)
        actual = {
            key: request.kwargs[key]
            for key in ("zstd_level", "num_threads")
            if key in request.kwargs
        }
        np.testing.assert_equal(actual, expected)


def _wait_for_pipeline_event(event: Event, description: str) -> None:
    """Bound a synchronization point in a worker or its caller."""
    if not event.wait(timeout=3):
        message = f"Timed out waiting for {description}"
        raise AssertionError(message)


def _require_prior_failure(error: BaseException, prior: BaseException) -> None:
    """Find the worker failure in the visible exception chain."""
    seen: set[BaseException] = set()
    cause: BaseException | None = error.__cause__ or error.__context__
    while cause is not None and cause not in seen:
        if cause is prior:
            return
        seen.add(cause)
        cause = cause.__cause__ or cause.__context__
    pytest.fail(f"Expected {prior!r} in the chain of {error!r}, got {seen!r}")


def test_pipeline_partial_submit_stops_and_joins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The started reader releases its acquired slot before return."""
    source_entered = Event()
    slot = {"array": np.empty(65, np.int8), "slot": 0}
    slots: Queue[dict] = Queue(1)
    slots.put_nowait(slot)
    input_pool = Mock(wraps=slots)
    primary = RuntimeError("second submission failed")
    submitted: list[Future[None]] = []
    workers: dict = {}

    def on_read(_window: Window) -> None:
        source_entered.set()
        _wait_for_pipeline_event(workers["stop"], "partial-start stop")

    source = memory_source(values_fixture(1, 1), on_read)
    with ThreadPoolExecutor(1) as running:

        def submit(
            operation: Callable[[object, dict], None],
            handle: object,
            state: dict,
        ) -> Future[None]:
            if submitted:
                _wait_for_pipeline_event(source_entered, "reader slot")
                raise primary
            workers.update(state)
            future = running.submit(operation, handle, state)
            submitted.append(future)
            return future

        shutdown = Mock(wraps=running.shutdown)
        executor = SimpleNamespace(submit=submit, shutdown=shutdown)
        monkeypatch.setattr(
            pipeline, "ThreadPoolExecutor", Mock(return_value=executor)
        )
        context = {"window_size": 1, "input_pool": input_pool}
        try:
            with pytest.raises(RuntimeError, match="second submission") as exc:
                pipeline.run_window_pipeline(source, Mock(), context, {})
            stopped = workers["stop"].is_set()
        finally:
            if workers:
                workers["stop"].set()
        if exc.value is not primary:
            pytest.fail(f"Unexpected submission error {exc.value!r}")
        if not (stopped and workers["read_done"].is_set()):
            pytest.fail("Expected both stop and reader completion")
        np.testing.assert_equal(submitted[0].done(), True)
        submitted[0].result(timeout=0)
        shutdown.assert_called_once_with(wait=True, cancel_futures=True)
        input_pool.put_nowait.assert_called_once_with(slot)
        if slots.get_nowait() is not slot:
            pytest.fail("The reader's acquired slot was not returned")


@pytest.mark.parametrize("interrupt_writer", [True, False])
def test_stopped_pipeline_observes_writer_interrupt(
    monkeypatch: pytest.MonkeyPatch, interrupt_writer: bool
) -> None:
    """Observe both workers after the reader sets stop."""
    read_error = OSError("source read failed")
    write_error = SystemExit(7) if interrupt_writer else OSError("write")
    writing = Event()

    def fail_read(_window: Window) -> None:
        _wait_for_pipeline_event(writing, "writer startup")
        raise read_error

    def consume(_output: object, state: dict) -> None:
        with processor.worker_lifecycle(
            state, "output_pool", "write_error", "write_done"
        ):
            writing.set()
            _wait_for_pipeline_event(state["stop"], "reader failure")
            raise write_error

    source = memory_source(values_fixture(1, 1), fail_read)
    monkeypatch.setattr(writer, "consume_windows", consume)
    context = {"window_size": 1}
    if interrupt_writer:
        with pytest.raises(SystemExit, match=r"^7$") as exc:
            pipeline.run_window_pipeline(source, Mock(), context, {})
        if exc.value is not write_error:
            pytest.fail(f"Writer interrupt replaced by {exc.value!r}")
        _require_prior_failure(exc.value, read_error)
    else:
        result = pipeline.run_window_pipeline(source, Mock(), context, {})
        np.testing.assert_equal(result["failed_stage"], "read")
        if result["error"] is not read_error:
            pytest.fail(f"Reader error replaced by {result['error']!r}")


def test_stopped_pipeline_ignores_cancelled_writer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancelled writer contributes no error to a failed reader."""
    read_error = OSError("read failed before writer started")
    cancelled: Future[None] = Future()
    cancelled.cancel()
    source = SimpleNamespace(
        width=1, height=1, read=Mock(side_effect=read_error)
    )

    def submit(
        operation: Callable[[object, dict], None], handle: object, state: dict
    ) -> Future[None]:
        if operation is writer.consume_windows:
            return cancelled
        operation(handle, state)
        completed: Future[None] = Future()
        completed.set_result(None)
        return completed

    executor = SimpleNamespace(submit=submit, shutdown=Mock())
    monkeypatch.setattr(
        pipeline, "ThreadPoolExecutor", Mock(return_value=executor)
    )
    result = pipeline.run_window_pipeline(
        source, Mock(), {"window_size": 1}, {}
    )
    np.testing.assert_equal(result["failed_stage"], "read")
    if result["error"] is not read_error:
        pytest.fail(f"Reader error replaced by {result['error']!r}")


def test_stop_returns_from_waiting_for_output_slot() -> None:
    """Stop an empty output-pool wait before copying."""
    entered = Event()
    stop = Event()
    slots: Queue[dict] = Queue(1)

    def get(*, timeout: float) -> dict:
        entered.set()
        return slots.get(timeout=timeout)

    state = {
        "stop": stop,
        "output_pool": SimpleNamespace(get=get),
        "compute_stream": None,
    }
    item = {"window": Window(0, 0, 1, 1), "index": 1}
    processed = {"encoded": SimpleNamespace(is_cuda=True)}
    with ThreadPoolExecutor(1) as running:
        result = running.submit(
            pipeline.stage_pipeline_output, processed, item, state
        )
        try:
            _wait_for_pipeline_event(entered, "an output-slot request")
            stop.set()
            value = result.result(timeout=3)
        finally:
            stop.set()
            slots.put_nowait({})
        if value is not None:
            pytest.fail("The stopped copy produced a slot")
        if state["held_output_slot"] is not None:
            pytest.fail("The interrupted wait acquired an output slot")


@pytest.mark.parametrize("resource", ["stream", "slot"])
@pytest.mark.parametrize(
    "cleanup_error",
    [
        OSError("ordinary cleanup failure"),
        RuntimeError("CUDA error: illegal memory access"),
        KeyboardInterrupt("interrupted cleanup"),
    ],
)
def test_worker_error_and_resource_cleanup_priority(
    resource: str, cleanup_error: BaseException
) -> None:
    """Preserve cleanup and worker failure priorities."""
    read_error = OSError("read failed before cleanup")
    slots: Queue[dict] = Queue(1)
    slots.put_nowait({"array": np.empty(65, np.int8), "slot": 0})
    pool = Mock(wraps=slots)
    synchronize = Mock()
    if resource == "slot":
        pool.put_nowait.side_effect = cleanup_error
    else:
        synchronize.side_effect = cleanup_error
    context = {
        "input_pool": pool,
        "window_size": 1,
        "gpu_state": {
            "feature_stream": SimpleNamespace(synchronize=synchronize)
        },
    }
    source = SimpleNamespace(
        width=1, height=1, read=Mock(side_effect=read_error)
    )
    if isinstance(cleanup_error, OSError):
        result = pipeline.run_window_pipeline(source, Mock(), context, {})
        np.testing.assert_equal(result["failed_stage"], "read")
        if result["error"] is not read_error:
            pytest.fail(f"Read error replaced by {result['error']!r}")
    else:
        with pytest.raises(type(cleanup_error)) as exc:
            pipeline.run_window_pipeline(source, Mock(), context, {})
        if exc.value is not cleanup_error:
            pytest.fail(f"Unexpected cleanup error {exc.value!r}")
        _require_prior_failure(exc.value, read_error)
    pool.put_nowait.assert_called_once()
    synchronize.assert_called_once_with()


def test_worker_error_and_resource_cleanup_after_successful_write() -> None:
    """Report an output-slot return failure after a successful write."""
    error = OSError("output pool rejected the completed slot")
    state = write_context()
    pool = Mock(spec=Queue)
    pool.put_nowait.side_effect = error
    state["output_pool"] = pool
    slot = {"array": np.ones((3, 1, 1), dtype=np.uint8)}
    window = Window(0, 0, 1, 1)
    state["write_queue"].put(
        {"slot": slot, "array": slot["array"], "index": 1, "window": window}
    )
    state["write_queue"].put(None)
    output = Mock()
    writer.consume_windows(output, state)
    output.write.assert_called_once_with(slot["array"], window=window)
    pool.put_nowait.assert_called_once_with(slot)
    if state["write_error"] is not error:
        pytest.fail(f"Output pool error replaced by {state['write_error']!r}")
    np.testing.assert_equal(state["stop"].is_set(), True)
    np.testing.assert_equal(state["write_done"].is_set(), True)
