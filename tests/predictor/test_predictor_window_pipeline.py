"""有界窗口流水线与串行结果、错误清理的独立比较."""

from queue import Queue
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from predictor import predict as pipeline
from predictor import processor
from predictor import reader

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


def pipeline_context():
    return {
        **make_context(),
        "window_size": 3,
        "queue_capacity": 2,
        "options": {
            "pipeline": True,
            "raw_gpu": False,
            "post_gpu": False,
            "pinned": False,
            "queue_capacity": 2,
        },
    }


@pytest.mark.parametrize("kind", ["dense", "mixed", "empty"])
def test_pipeline_matches_serial_pixels_order_and_counts(kind):
    values, context = make_window(kind), pipeline_context()
    actual = np.full((6, 5, 7), -32768, dtype=np.int16)

    def write(data, *, window):
        col, row, width, height = map(int, window.flatten())
        actual[:, row : row + height, col : col + width] = data

    result = pipeline.run_window_pipeline(
        memory_source(values), SimpleNamespace(write=write), context, {}
    )
    expected = np.full_like(actual, -32768)
    for index, window in enumerate(reader.read_windows(7, 5, 3), 1):
        col, row, width, height = map(int, window.flatten())
        call = dict(
            context,
            window_index=index,
            window_geometry=tuple(window.flatten()),
        )
        expected[:, row : row + height, col : col + width] = (
            processor.run_window(
                values[:, row : row + height, col : col + width], call
            )["encoded"]
        )
    np.testing.assert_array_equal(actual, expected)
    assert result["error"] is None
    assert result["valid_pixels"] == np.count_nonzero(expected[-1] != -32768)


@pytest.mark.parametrize("stage", ["read", "predict", "write"])
def test_worker_failure_finishes_and_keeps_primary_error(stage):
    context, error = pipeline_context(), RuntimeError(f"{stage} failed")
    source = memory_source(make_window())
    output = SimpleNamespace(write=Mock())
    if stage == "read":
        source.read = Mock(side_effect=error)
    elif stage == "predict":
        context["predictor"].predict_proba.side_effect = error
    else:
        output.write.side_effect = error
    if stage == "predict":
        with pytest.raises(RuntimeError, match="predict failed"):
            pipeline.run_window_pipeline(source, output, context, {})
    else:
        result = pipeline.run_window_pipeline(source, output, context, {})
        assert result["error"] is error


def test_input_slot_is_not_reused_before_compute_returns():
    context = pipeline_context()
    pool = Queue(1)
    array = np.empty(65 * 9, dtype=np.int8)
    pool.put({"array": array, "slot": 0})
    context["input_pool"] = pool
    snapshots = []
    native = context["predictor"].predict_proba.side_effect

    def predict(data, **kwargs):
        before = array.copy()
        result = native(data, **kwargs)
        np.testing.assert_array_equal(array, before)
        snapshots.append(before)
        return result

    context["predictor"].predict_proba.side_effect = predict
    result = pipeline.run_window_pipeline(
        memory_source(make_window()),
        SimpleNamespace(write=Mock()),
        context,
        {},
    )
    assert result["error"] is None and snapshots
    assert pool.qsize() == 1


def test_stage_output_cpu_does_not_consume_pinned_slot():
    workers = {"output_pool": Queue(1), "stop": Event()}
    data = np.ones((6, 2, 2), dtype=np.int16)
    item = {"index": 1, "window": next(reader.read_windows(2, 2, 2))}
    result = pipeline.stage_pipeline_output({"encoded": data}, item, workers)
    assert result["array"] is data
    assert result["slot"] is None
