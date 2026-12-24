"""有界窗口流水线与串行结果、错误清理的独立比较."""

from pathlib import Path
from queue import Queue
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from predictor import predict as pipeline
from predictor import processor
from predictor import reader
from predictor import writer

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
            "dtype": "uint8",
            "nodata": 255,
            "scale": 254,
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
def test_pipeline_matches_serial_pixels_order_and_counts(
    kind: str, tmp_path: Path
) -> None:
    """Compare both five-class rasters with serial output."""
    values, context = make_window(kind), pipeline_context()
    grid = {
        "width": 7,
        "height": 5,
        "crs": "EPSG:32632",
        "transform": from_origin(500000, 6000000, 10, 10),
    }
    tags = writer.build_dataset_tags(CODES, tmp_path / "model", "tree")
    plan = writer.prepare_output(grid, CODES, {"dataset_tags": tags})
    prob_path = tmp_path / "tile_prob.tif"
    class_path = tmp_path / "tile_class.tif"
    with (
        rasterio.open(prob_path, "w", **plan["profile"]) as probabilities,
        rasterio.open(class_path, "w", **plan["class_profile"]) as classes,
    ):
        writer.configure_output(
            probabilities, CODES, tags, context["source_relative"]
        )
        writer.configure_output(
            classes, CODES, tags, context["source_relative"]
        )
        context["class_dataset"] = classes
        result = pipeline.run_window_pipeline(
            memory_source(values), probabilities, context, {}
        )
    expected = np.full((6, 5, 7), 255, dtype=np.uint8)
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
    _check_pipeline_products(prob_path, class_path, grid, expected)
    np.testing.assert_equal(result["error"] is None, True)
    np.testing.assert_equal(
        result["valid_pixels"], np.count_nonzero(expected[-1] != 255)
    )


def _check_pipeline_products(
    prob_path: Path, class_path: Path, grid: dict, expected: np.ndarray
) -> None:
    """Compare each output window and both spatial masks."""
    with (
        rasterio.open(prob_path) as probabilities,
        rasterio.open(class_path) as classes,
    ):
        np.testing.assert_equal((probabilities.count, classes.count), (5, 1))
        np.testing.assert_equal(probabilities.transform, grid["transform"])
        np.testing.assert_equal(classes.transform, grid["transform"])
        np.testing.assert_equal(probabilities.crs, classes.crs)
        np.testing.assert_array_equal(
            probabilities.dataset_mask(), classes.dataset_mask()
        )
        np.testing.assert_array_equal(
            probabilities.dataset_mask(),
            (expected[-1] != 255).astype(np.uint8) * 255,
        )
        for window in reader.read_windows(7, 5, 3):
            col, row, width, height = map(int, window.flatten())
            actual = np.concatenate(
                (
                    probabilities.read(window=window),
                    classes.read(window=window),
                )
            )
            np.testing.assert_array_equal(
                actual, expected[:, row : row + height, col : col + width]
            )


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
    np.testing.assert_equal(result["error"] is None, True)
    np.testing.assert_equal(bool(snapshots), True)
    assert pool.qsize() == 1


def test_stage_output_cpu_does_not_consume_pinned_slot():
    workers = {"output_pool": Queue(1), "stop": Event()}
    data = np.ones((6, 2, 2), dtype=np.uint8)
    item = {"index": 1, "window": next(reader.read_windows(2, 2, 2))}
    result = pipeline.stage_pipeline_output({"encoded": data}, item, workers)
    assert result["array"] is data
    assert result["slot"] is None
