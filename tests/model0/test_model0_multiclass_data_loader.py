from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch

import pandas as pd
import pytest

MODULE_PATH = Path(__file__).resolve().parents[2] / "model0" / "data_loader.py"
spec = importlib.util.spec_from_file_location(
    "_data_loader_behavior_test", MODULE_PATH
)
data_loader = importlib.util.module_from_spec(spec)
with patch.dict(
    sys.modules,
    {"model0.utils.spatialSplit": SimpleNamespace(SpatialSplitter=Mock())},
):
    spec.loader.exec_module(data_loader)
FEATURE_COLUMNS = data_loader.FEATURE_COLUMNS
LABEL_COLUMN = data_loader.LABEL_COLUMN
BACKGROUND_LABEL = data_loader.BACKGROUND_LABEL


def _source(labels):
    return pd.DataFrame(
        {
            "decimalLatitude": 10.0,
            "decimalLongitude": 20.0,
            "family": [f"Family {label}" for label in labels],
            "genus": [f"Genus {label}" for label in labels],
            "species": labels,
            **{
                column: [float(i) for i in range(len(labels))]
                for column in FEATURE_COLUMNS
            },
        },
        index=pd.Index(range(100, 100 + len(labels)), name="id"),
    )


def _splitter(monkeypatch, train_ids, test_ids, folds):
    splitter = SimpleNamespace(
        split=Mock(
            side_effect=lambda frame, **_kwargs: (
                frame.loc[train_ids].copy(),
                frame.loc[test_ids].copy(),
            )
        ),
        assign_folds=Mock(return_value=folds.rename_axis("id")),
    )
    constructor = Mock(return_value=splitter)
    monkeypatch.setattr(data_loader, "SpatialSplitter", constructor)
    return constructor, splitter


@pytest.mark.parametrize("level", ["species", "genus", "family"])
def test_loader_uses_selected_level_and_preserves_input(monkeypatch, level):
    source = _source(["A", "A", "B", "B", "A", "B"])
    source[LABEL_COLUMN] = "existing input label"
    original = source.copy(deep=True)
    _, splitter = _splitter(
        monkeypatch,
        [100, 101, 102, 103],
        [104, 105],
        pd.Series([0, 1, 0, 1], index=[100, 101, 102, 103]),
    )
    bundle = data_loader.load_multiclass_dataset(
        source, target_level=level, train_fold_count=2
    )
    pd.testing.assert_frame_equal(source, original)
    for name, indices in (
        ("train", [100, 101, 102, 103]),
        ("test", [104, 105]),
    ):
        expected = source.loc[indices, list(FEATURE_COLUMNS)].assign(
            label=source.loc[indices, level]
        )
        pd.testing.assert_frame_equal(bundle[name], expected)
    splitter.split.assert_called_once()
    splitter.assign_folds.assert_called_once()


@pytest.mark.parametrize("taxa_type", [list, tuple])
@pytest.mark.parametrize("dtype", ["object", "string", "category"])
def test_loader_keeps_each_target_and_background(
    monkeypatch, taxa_type, dtype
):
    source = _source(["A", "A", "B", "B", "C", "C", "A", "B", "C"])
    source["species"] = source["species"].astype(dtype)
    original = source.copy(deep=True)
    _, splitter = _splitter(
        monkeypatch,
        list(range(100, 106)),
        [106, 107, 108],
        pd.Series([0, 1, 0, 1, 0, 1], index=range(100, 106)),
    )
    bundle = data_loader.load_multiclass_dataset(
        source,
        target_level="species",
        target_taxa=taxa_type(["A", "C"]),
        train_fold_count=2,
    )
    assert bundle["train"][LABEL_COLUMN].tolist() == [
        "A",
        "A",
        BACKGROUND_LABEL,
        BACKGROUND_LABEL,
        "C",
        "C",
    ]
    assert bundle["test"][LABEL_COLUMN].tolist() == [
        "A",
        BACKGROUND_LABEL,
        "C",
    ]
    pd.testing.assert_frame_equal(source, original)
    splitter.assign_folds.assert_called_once()


@pytest.mark.parametrize(
    ("labels", "targets", "match"),
    [
        (["A", None], None, "missing"),
        (["A", "  "], None, "blank"),
        (["A", BACKGROUND_LABEL], None, "background"),
        (["A", "A"], None, "at least two classes"),
        (["A", "B"], [], "at least two classes"),
        (["A", "B"], (), "at least two classes"),
        (["A", "  "], ["A", "  "], "blank"),
    ],
)
def test_loader_rejects_invalid_generated_labels_before_spatial_work(
    monkeypatch, labels, targets, match
):
    constructor = Mock(
        side_effect=AssertionError(
            "No spatial work is allowed for invalid labels"
        )
    )
    monkeypatch.setattr(data_loader, "SpatialSplitter", constructor)
    with pytest.raises(ValueError, match=match):
        data_loader.load_multiclass_dataset(
            _source(labels), target_level="species", target_taxa=targets
        )
    constructor.assert_not_called()


def test_loader_splits_once_aligns_and_filters_with_training_coverage(
    monkeypatch, caplog
):
    source = _source(["A", "A", "B", "B", "C", "A", "B", "C", "D"])
    original = source.copy(deep=True)
    constructor, splitter = _splitter(
        monkeypatch,
        [100, 101, 102, 103, 104],
        [105, 106, 107, 108],
        pd.Series([2, 0, 2, 1, 1], index=[103, 100, 104, 102, 101]),
    )
    with caplog.at_level(logging.WARNING, logger=data_loader.__name__):
        bundle = data_loader.load_multiclass_dataset(
            source,
            target_level="species",
            spatial_grid_size=3000,
            spatial_crs=3857,
            spatial_buffer_distance=25,
            test_size=0.3,
            train_fold_count=3,
            random_state=9,
        )
    constructor.assert_called_once_with(
        grid_size=3000,
        crs=3857,
        region_path=data_loader.REGION_PATH,
        region_col=data_loader.REGION_COLUMN,
    )
    splitter.split.assert_called_once()
    splitter.assign_folds.assert_called_once()
    assert splitter.split.call_args.kwargs == {
        "lon_col": data_loader.LONGITUDE_COLUMN,
        "lat_col": data_loader.LATITUDE_COLUMN,
        "test_size": 0.3,
        "label_col": LABEL_COLUMN,
        "random_state": 9,
        "buffer_distance": 25,
    }
    pd.testing.assert_frame_equal(
        splitter.assign_folds.call_args.args[0],
        source.loc[[100, 101, 102, 103, 104]].assign(
            label=source.loc[[100, 101, 102, 103, 104], "species"]
        ),
    )
    assert splitter.assign_folds.call_args.kwargs == {
        "lon_col": data_loader.LONGITUDE_COLUMN,
        "lat_col": data_loader.LATITUDE_COLUMN,
        "n_splits": 3,
        "label_col": LABEL_COLUMN,
        "random_state": 9,
    }
    assert set(bundle) == {"train", "test"}
    for name, indices in (
        ("train", [103, 100, 102, 101]),
        ("test", [105, 106]),
    ):
        expected = source.loc[indices, list(FEATURE_COLUMNS)].assign(
            label=source.loc[indices, "species"]
        )
        pd.testing.assert_frame_equal(bundle[name], expected)
    assert any(
        "C" in message and "D" in message for message in caplog.messages
    )
    pd.testing.assert_frame_equal(source, original)


def test_loader_aligns_train_groups_and_allows_missing_test_class(
    monkeypatch,
):
    source = _source(["A", "A", "B", "B", "A"])
    _, splitter = _splitter(
        monkeypatch,
        [100, 101, 102, 103],
        [104],
        pd.Series([1.0, 0.0, 1.0, 0.0], index=[103, 100, 101, 102]),
    )
    bundle = data_loader.load_multiclass_dataset(
        source,
        target_level="species",
        train_fold_count=2,
        train_group_col="fold",
    )
    assert bundle["train"].index.tolist() == [103, 100, 101, 102]
    assert list(bundle["train"].columns) == [
        *FEATURE_COLUMNS,
        LABEL_COLUMN,
        "fold",
    ]
    assert bundle["train"]["fold"].tolist() == [1, 0, 1, 0]
    assert str(bundle["train"]["fold"].dtype) == "int64"
    assert list(bundle["test"].columns) == [*FEATURE_COLUMNS, LABEL_COLUMN]
    assert set(bundle["train"][LABEL_COLUMN]) == {"A", "B"}
    assert set(bundle["test"][LABEL_COLUMN]) == {"A"}
    splitter.assign_folds.assert_called_once()


def test_loader_uses_ten_folds_by_default(monkeypatch):
    source = _source(["A", "B"] * 10 + ["A"])
    _, splitter = _splitter(
        monkeypatch,
        list(range(100, 120)),
        [120],
        pd.Series(list(range(10)) * 2, index=range(100, 120)),
    )
    bundle = data_loader.load_multiclass_dataset(
        source, target_level="species"
    )
    splitter.assign_folds.assert_called_once()
    assert splitter.assign_folds.call_args.kwargs["n_splits"] == 10
    assert len(bundle["train"]) == 20


@pytest.mark.parametrize(
    "folds",
    [
        pd.Series([0, 0, 1], index=[100, 102, 103]),
        pd.Series([0, 1, 0, 1, 0], index=[100, 101, 102, 103, 999]),
    ],
    ids=["missing-training-row", "outside-training-row"],
)
def test_loader_rejects_incomplete_or_outside_fold_rows(monkeypatch, folds):
    _splitter(monkeypatch, [100, 101, 102, 103], [104], folds)
    with pytest.raises(ValueError, match="index|indices|rows|cover"):
        data_loader.load_multiclass_dataset(
            _source(["A", "A", "B", "B", "A"]),
            target_level="species",
            train_fold_count=2,
        )


@pytest.mark.parametrize(
    "case",
    [
        (
            ["A", "A", "B", "B", "C", "A"],
            [100, 101, 102, 103, 104],
            [105],
            [0, 1, 0, 1, 2],
            3,
            "fold",
        ),
        (
            ["A", "A", "B", "B", "C"],
            [100, 101, 102, 103],
            [104],
            [0, 1, 0, 1],
            2,
            "test.*empty",
        ),
        (
            ["A", "A", "B", "A"],
            [100, 101, 102],
            [103],
            [0, 1, 0],
            2,
            "at least two classes",
        ),
        (
            ["A", "B", "A"],
            [100, 101],
            [102],
            [0, 1],
            2,
            "training.*empty|at least two classes",
        ),
    ],
    ids=[
        "fold-count-reduced",
        "test-emptied",
        "one-class-left",
        "no-class-left",
    ],
)
def test_loader_rejects_unusable_final_splits(monkeypatch, case):
    labels, train_ids, test_ids, fold_ids, fold_count, match = case
    _splitter(
        monkeypatch, train_ids, test_ids, pd.Series(fold_ids, index=train_ids)
    )
    with pytest.raises(ValueError, match=match):
        data_loader.load_multiclass_dataset(
            _source(labels),
            target_level="species",
            train_fold_count=fold_count,
        )
