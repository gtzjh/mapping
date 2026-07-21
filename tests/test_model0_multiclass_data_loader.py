from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL0_DIR = PROJECT_ROOT / "model0"
if str(MODEL0_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL0_DIR))

import data_loader  # noqa: E402
from data_loader import (  # noqa: E402
    BACKGROUND_LABEL,
    FEATURE_COLUMNS,
    GENUS_COLUMN,
    LABEL_COLUMN,
    SPECIES_COLUMN,
)


def _multiclass_source_df() -> pd.DataFrame:
    columns: dict[str, list[Any]] = {
        "id": list(range(8)),
        "decimalLatitude": [10.0] * 8,
        "decimalLongitude": [20.0] * 8,
        "family": ["Family A"] * 4 + ["Family B"] * 4,
        "genus": ["Genus A"] * 4 + ["Genus B"] * 4,
        "species": ["Species A", "Species B"] * 4,
    }
    for feature_column in FEATURE_COLUMNS:
        columns[feature_column] = [0.0] * 8
    return pd.DataFrame(columns).set_index("id")


def test_create_multiclass_y_label_uses_selected_level_directly() -> None:
    source = _multiclass_source_df()

    labeled = data_loader.create_multiclass_y_label(source, "genus")

    assert labeled[LABEL_COLUMN].tolist() == source[GENUS_COLUMN].tolist()
    assert BACKGROUND_LABEL not in set(labeled[LABEL_COLUMN])
    assert LABEL_COLUMN not in source.columns


@pytest.mark.parametrize(
    ("labels", "match"),
    [
        (["Species A", None], "missing"),
        (["Species A", "  "], "blank"),
        (["Species A", BACKGROUND_LABEL], "background"),
        (["Species A", "Species A"], "at least two classes"),
    ],
)
def test_load_multiclass_dataset_rejects_invalid_labels_before_spatial_work(
    labels: list[str | None],
    match: str,
) -> None:
    source = _multiclass_source_df().iloc[:2].copy()
    source.loc[:, SPECIES_COLUMN] = labels

    with pytest.raises(ValueError, match=match):
        data_loader.load_multiclass_dataset(
            source,
            target_level="species",
            minimum_class_grid_count=1,
        )


def test_load_multiclass_dataset_preserves_classes_and_bundle_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _multiclass_source_df()
    labeled = data_loader.create_multiclass_y_label(source, "species")
    calls: list[str] = []

    class FakeSpatialSplitter:
        def __init__(self, **kwargs: object) -> None:
            calls.append("init")

        def assign_grid_ids(self, df: pd.DataFrame, **kwargs: object) -> pd.Series:
            calls.append("grids")
            return pd.Series([f"grid-{index}" for index in df.index], index=df.index)

        def split(
            self, df: pd.DataFrame, *args: object, **kwargs: object
        ) -> tuple[pd.DataFrame, pd.DataFrame]:
            calls.append("split")
            if len(df) == 8:
                return labeled.loc[:5].copy(), labeled.loc[6:].copy()
            return labeled.loc[:3].copy(), labeled.loc[4:5].copy()

        def assign_folds(
            self, df: pd.DataFrame, *args: object, **kwargs: object
        ) -> pd.Series:
            calls.append("folds")
            return pd.Series([0, 0, 1, 1], index=df.index)

    monkeypatch.setattr(data_loader, "SpatialSplitter", FakeSpatialSplitter)

    bundle = data_loader.load_multiclass_dataset(
        source,
        target_level="species",
        minimum_class_grid_count=4,
        train_fold_count=2,
    )

    assert calls == ["init", "grids", "split", "split", "folds"]
    assert set(bundle) == {"train", "val", "test"}
    assert set(bundle["test"]) == {"test_full"}
    assert set(bundle["train"][LABEL_COLUMN]) == {"Species A", "Species B"}
    assert set(bundle["val"][LABEL_COLUMN]) == {"Species A", "Species B"}
    assert set(bundle["test"]["test_full"][LABEL_COLUMN]) == {
        "Species A",
        "Species B",
    }
    assert list(bundle["train"].columns) == [*FEATURE_COLUMNS, LABEL_COLUMN]


def test_load_multiclass_dataset_rejects_low_input_grid_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _multiclass_source_df()

    class GridOnlySpatialSplitter:
        def __init__(self, **kwargs: object) -> None:
            pass

        def assign_grid_ids(self, df: pd.DataFrame, **kwargs: object) -> pd.Series:
            return pd.Series(["a", "b", "c", "d", "a", "a", "a", "a"], index=df.index)

        def split(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("splitting must not start after failed coverage")

    monkeypatch.setattr(data_loader, "SpatialSplitter", GridOnlySpatialSplitter)

    with pytest.raises(ValueError, match="at least 4 input spatial grids"):
        data_loader.load_multiclass_dataset(
            source,
            target_level="species",
            minimum_class_grid_count=4,
        )


def test_multiclass_split_validation_rejects_class_loss_and_fold_undercoverage() -> (
    None
):
    train = pd.DataFrame({LABEL_COLUMN: ["A", "B", "A", "B"]}, index=range(4))
    empty = pd.DataFrame({LABEL_COLUMN: pd.Series(dtype="object")})
    bundle: data_loader.LoadedDataset = {
        "train": train,
        "val": empty,
        "test": {"test_full": empty},
    }

    with pytest.raises(ValueError, match="absent from training"):
        data_loader._validate_multiclass_splits(
            bundle,
            pd.Series([0, 0, 1, 1], index=train.index),
            input_classes=pd.Index(["A", "B", "C"]),
        )

    with pytest.raises(ValueError, match="at least two training folds"):
        data_loader._validate_multiclass_splits(
            bundle,
            pd.Series([0, 0, 1, 0], index=train.index),
            input_classes=pd.Index(["A", "B"]),
        )


def test_multiclass_split_validation_rejects_unseen_evaluation_labels() -> None:
    train = pd.DataFrame({LABEL_COLUMN: ["A", "B", "A", "B"]}, index=range(4))
    validation = pd.DataFrame({LABEL_COLUMN: ["C"]}, index=[4])
    empty = pd.DataFrame({LABEL_COLUMN: pd.Series(dtype="object")})
    bundle: data_loader.LoadedDataset = {
        "train": train,
        "val": validation,
        "test": {"test_full": empty},
    }

    with pytest.raises(ValueError, match="Validation labels unseen"):
        data_loader._validate_multiclass_splits(
            bundle,
            pd.Series([0, 0, 1, 1], index=train.index),
            input_classes=pd.Index(["A", "B"]),
        )
