from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL0_DIR = PROJECT_ROOT / "model0"
if str(MODEL0_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL0_DIR))


class ImportOnlySpatialSplitter:
    pass


spatial_split_module = types.ModuleType("utils.spatialSplit")
spatial_split_module.SpatialSplitter = ImportOnlySpatialSplitter
sys.modules["utils.spatialSplit"] = spatial_split_module

import data_loader  # noqa: E402
import data_clean  # noqa: E402
from data_loader import (  # noqa: E402
    BACKGROUND_LABEL,
    FAMILY_COLUMN,
    FEATURE_COLUMNS,
    GENUS_COLUMN,
    LABEL_COLUMN,
    SPECIES_COLUMN,
)
from data_clean import URBAN_COLUMN, sparse_by_stratified_target  # noqa: E402

DATASETKEY_COLUMN = "datasetKey"
PRIMARY_DATASET_KEY = "primary-dataset-key"
TRAIN_GROUP_COL = "train_group"


@pytest.fixture
def stratified_target_dataset() -> pd.DataFrame:
    return pd.DataFrame(
        {
            LABEL_COLUMN: [
                "Target species",
                "Target species",
                BACKGROUND_LABEL,
                BACKGROUND_LABEL,
                BACKGROUND_LABEL,
                BACKGROUND_LABEL,
            ],
            FAMILY_COLUMN: [
                "Target family",
                "Target family",
                "Target family",
                "Target family",
                "Other family",
                "Other family",
            ],
            GENUS_COLUMN: [
                "Target genus",
                "Target genus",
                "Target genus",
                "Other genus",
                "Other genus",
                "Other genus",
            ],
            SPECIES_COLUMN: [
                "Target species",
                "Target species",
                "Related species 1",
                "Same family species",
                "Other species 1",
                "Other species 2",
            ],
            "value": [0, 1, 2, 3, 4, 5],
        },
        index=[5, 4, 3, 2, 1, 0],
    )


def test_sparse_by_stratified_target_preserves_same_genus_and_samples_other_negatives(
    stratified_target_dataset: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sampler_calls: list[dict[str, object]] = []

    class SpySampler:
        def __init__(self, dataset: pd.DataFrame, random_state: int = 42) -> None:
            self.dataset = dataset
            self.random_state = random_state

        def stratified_subsample(
            self,
            target_num: int,
            stratified_col: str,
        ) -> pd.DataFrame:
            sampler_calls.append(
                {
                    "values": self.dataset["value"].tolist(),
                    "random_state": self.random_state,
                    "target_num": target_num,
                    "stratified_col": stratified_col,
                }
            )
            return self.dataset.iloc[[0]].copy()

    monkeypatch.setattr(data_clean, "Sampler", SpySampler)

    sampled = sparse_by_stratified_target(
        stratified_target_dataset,
        label_col=LABEL_COLUMN,
        target_taxon=("Target species",),
        genus_col=GENUS_COLUMN,
        stratified_col=SPECIES_COLUMN,
        negative_sample_ratio=1,
        exclude_target_genus=True,
        random_state=7,
    )

    assert sampler_calls == [
        {
            "values": [3, 4, 5],
            "random_state": 7,
            "target_num": 2,
            "stratified_col": SPECIES_COLUMN,
        }
    ]
    assert sampled.index.tolist() == [2, 3, 4, 5]
    assert set(sampled["value"]) == {0, 1, 2, 3}


def test_sparse_by_stratified_target_can_sample_all_non_targets(
    stratified_target_dataset: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sampler_calls: list[list[int]] = []

    class SpySampler:
        def __init__(self, dataset: pd.DataFrame, random_state: int = 42) -> None:
            self.dataset = dataset

        def stratified_subsample(
            self,
            target_num: int,
            stratified_col: str,
        ) -> pd.DataFrame:
            sampler_calls.append(self.dataset["value"].tolist())
            return self.dataset.iloc[[0]].copy()

    monkeypatch.setattr(data_clean, "Sampler", SpySampler)

    sampled = sparse_by_stratified_target(
        stratified_target_dataset,
        label_col=LABEL_COLUMN,
        target_taxon=("Target species",),
        genus_col=GENUS_COLUMN,
        stratified_col=SPECIES_COLUMN,
        negative_sample_ratio=1,
        exclude_target_genus=False,
    )

    assert sampler_calls == [[2, 3, 4, 5]]
    assert set(sampled["value"]) == {0, 1, 2}


def test_sparse_by_stratified_target_keeps_insufficient_negatives() -> None:
    dataset = pd.DataFrame(
        {
            LABEL_COLUMN: [
                "Target species",
                "Target species",
                "Target species",
                BACKGROUND_LABEL,
                BACKGROUND_LABEL,
            ],
            FAMILY_COLUMN: [
                "Target family",
                "Target family",
                "Target family",
                "Other family",
                "Other family",
            ],
            GENUS_COLUMN: [
                "Target genus",
                "Target genus",
                "Target genus",
                "Other genus",
                "Other genus",
            ],
            SPECIES_COLUMN: [
                "Target species",
                "Target species",
                "Target species",
                "Other species 1",
                "Other species 2",
            ],
            "value": [0, 1, 2, 3, 4],
        },
        index=[4, 3, 2, 1, 0],
    )

    sampled = sparse_by_stratified_target(
        dataset,
        label_col=LABEL_COLUMN,
        target_taxon=("Target species",),
        genus_col=GENUS_COLUMN,
        stratified_col=SPECIES_COLUMN,
        negative_sample_ratio=10,
    )

    assert sampled.index.tolist() == [0, 1, 2, 3, 4]
    assert set(sampled["value"]) == {0, 1, 2, 3, 4}


def test_load_dataset_returns_train_validation_and_merged_test_splits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Downsample once globally, then spatially split train/validation/test."""
    base_columns: dict[str, list[Any]] = {
        "id": list(range(8)),
        "year": [2024] * 8,
        "continent": ["Europe"] * 8,
        "decimalLatitude": [10.0] * 8,
        "decimalLongitude": [20.0] * 8,
        "family": [
            "Target family",
            *["Other family"] * 4,
            "Target family",
            *["Other family"] * 2,
        ],
        "genus": [
            "Target genus",
            *["Other genus"] * 4,
            "Target genus",
            *["Other genus"] * 2,
        ],
        "species": [
            "Target species",
            *["Other species"] * 4,
            "Target species",
            *["Other species"] * 2,
        ],
        DATASETKEY_COLUMN: [PRIMARY_DATASET_KEY] * 8,
        URBAN_COLUMN: [
            False,
            False,
            False,
            False,
            False,
            True,
            False,
            True,
        ],
    }
    for feature_column in FEATURE_COLUMNS:
        base_columns[feature_column] = [0.0] * 8
    source_df = pd.DataFrame(base_columns).set_index("id")
    labeled_source_df = data_loader.create_y_label(
        source_df,
        "species",
        ("Target species",),
    )
    sampled_df = labeled_source_df.loc[[0, 1, 2, 3, 5, 6, 7]].copy()

    def with_rows(indexes: list[int], *, dataset_key: str = PRIMARY_DATASET_KEY) -> pd.DataFrame:
        frame = labeled_source_df.loc[indexes].copy()
        frame.loc[:, DATASETKEY_COLUMN] = dataset_key
        return frame

    initial_train_df = pd.concat(
        [
            with_rows([0, 1]),
            with_rows([2, 3]),
        ]
    )
    initial_test_df = pd.concat(
        [
            with_rows([5]),
            with_rows(
                [6, 7],
                dataset_key="other-dataset-key",
            ),
        ]
    )
    final_train_df = initial_train_df.loc[[0, 1]].copy()
    final_val_df = initial_train_df.loc[[3, 2]].copy()
    split_calls: list[dict[str, object]] = []
    assign_folds_calls: list[dict[str, object]] = []
    splitter_init_calls: list[dict[str, object]] = []

    class FakeSpatialSplitter:
        def __init__(
            self,
            *,
            grid_size: float,
            crs: int,
            region_path: str,
            region_col: str,
        ) -> None:
            splitter_init_calls.append(
                {
                    "grid_size": grid_size,
                    "crs": crs,
                    "region_path": region_path,
                    "region_col": region_col,
                }
            )

        def split(
            self,
            df: pd.DataFrame,
            lon_col: str,
            lat_col: str,
            *,
            test_size: float,
            random_state: int,
            label_col: str,
            buffer_distance: float,
        ) -> tuple[pd.DataFrame, pd.DataFrame]:
            split_calls.append(
                {
                    "index": df.index.tolist(),
                    "lon_col": lon_col,
                    "lat_col": lat_col,
                    "test_size": test_size,
                    "random_state": random_state,
                    "label_col": label_col,
                    "buffer_distance": buffer_distance,
                }
            )
            if len(split_calls) == 1:
                assert df.index.tolist() == sampled_df.index.tolist()
                return initial_train_df, initial_test_df

            assert df.index.tolist() == [0, 1, 2, 3]
            return final_train_df, final_val_df

        def assign_folds(
            self,
            df: pd.DataFrame,
            lon_col: str,
            lat_col: str,
            n_splits: int,
            label_col: str,
            *,
            random_state: int,
        ) -> pd.Series:
            assign_folds_calls.append(
                {
                    "index": df.index.tolist(),
                    "lon_col": lon_col,
                    "lat_col": lat_col,
                    "n_splits": n_splits,
                    "label_col": label_col,
                    "random_state": random_state,
                }
            )
            return pd.Series([0, 1], index=df.index)

    monkeypatch.setattr(
        data_loader,
        "SpatialSplitter",
        FakeSpatialSplitter,
    )

    dataset_bundle = data_loader.load_dataset(
        dataset=sampled_df,
        target_level="species",
        target_taxon=("Target species",),
        random_state=123,
    )
    train_data = dataset_bundle["train"]
    val_data = dataset_bundle["val"]
    test_full = dataset_bundle["test"]["test_full"]
    test_urban = dataset_bundle["test"]["test_urban"]

    expected_eval_output_columns = [*FEATURE_COLUMNS, LABEL_COLUMN]
    expected_train_output_columns = [*FEATURE_COLUMNS, LABEL_COLUMN]

    assert splitter_init_calls == [
        {
            "grid_size": 10_000,
            "crs": 3035,
            "region_path": data_loader.REGION_PATH,
            "region_col": data_loader.REGION_COLUMN,
        }
    ]
    assert split_calls == [
        {
            "index": [0, 1, 2, 3, 5, 6, 7],
            "lon_col": "decimalLongitude",
            "lat_col": "decimalLatitude",
            "test_size": 0.2,
            "random_state": 123,
            "label_col": LABEL_COLUMN,
            "buffer_distance": data_loader.DEFAULT_SPATIAL_BUFFER_DISTANCE,
        },
        {
            "index": [0, 1, 2, 3],
            "lon_col": "decimalLongitude",
            "lat_col": "decimalLatitude",
            "test_size": 0.125,
            "random_state": 123,
            "label_col": LABEL_COLUMN,
            "buffer_distance": data_loader.DEFAULT_SPATIAL_BUFFER_DISTANCE,
        },
    ]
    assert set(dataset_bundle) == {"train", "val", "test"}
    assert set(dataset_bundle["test"]) == {"test_full", "test_urban"}
    assert assign_folds_calls == []
    assert train_data.index.tolist() == [0, 1]
    assert val_data.index.tolist() == [3, 2]
    assert test_full.index.tolist() == [5, 6, 7]
    assert test_urban.index.tolist() == [5, 7]
    assert list(train_data.columns) == expected_train_output_columns
    assert list(val_data.columns) == expected_eval_output_columns
    assert list(test_full.columns) == expected_eval_output_columns
    assert list(test_urban.columns) == expected_eval_output_columns


def test_load_dataset_materializes_requested_train_group_series(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When requested, training folds are written as the configured group column."""
    base_columns: dict[str, list[Any]] = {
        "id": list(range(4)),
        "year": [2024] * 4,
        "continent": ["Europe"] * 4,
        "decimalLatitude": [10.0] * 4,
        "decimalLongitude": [20.0] * 4,
        "family": ["Target family", "Other family", "Other family", "Other family"],
        "genus": ["Target genus", "Other genus", "Other genus", "Other genus"],
        "species": ["Target species", "Other species 1", "Other species 2", "Other species 3"],
        URBAN_COLUMN: [False] * 4,
    }
    for feature_column in FEATURE_COLUMNS:
        base_columns[feature_column] = [0.0] * 4
    source_df = pd.DataFrame(base_columns).set_index("id")
    labeled_source_df = data_loader.create_y_label(
        source_df,
        "species",
        ("Target species",),
    )
    final_train_df = labeled_source_df.loc[[0, 1, 2]].copy()
    final_val_df = labeled_source_df.loc[[]].copy()
    final_test_df = labeled_source_df.loc[[3]].copy()
    assign_folds_calls: list[dict[str, object]] = []

    class FakeSpatialSplitter:
        def __init__(
            self,
            *,
            grid_size: float,
            crs: int,
            region_path: str,
            region_col: str,
        ) -> None:
            pass

        def split(
            self,
            df: pd.DataFrame,
            lon_col: str,
            lat_col: str,
            *,
            test_size: float,
            random_state: int,
            label_col: str,
            buffer_distance: float,
        ) -> tuple[pd.DataFrame, pd.DataFrame]:
            if len(df) == 4:
                return final_train_df, final_test_df
            return final_train_df, final_val_df

        def assign_folds(
            self,
            df: pd.DataFrame,
            lon_col: str,
            lat_col: str,
            n_splits: int,
            label_col: str,
            *,
            random_state: int,
        ) -> pd.Series:
            assign_folds_calls.append(
                {
                    "index": df.index.tolist(),
                    "n_splits": n_splits,
                    "random_state": random_state,
                }
            )
            return pd.Series([0.0, 1.0], index=pd.Index([0, 2], name=df.index.name))

    monkeypatch.setattr(
        data_loader,
        "SpatialSplitter",
        FakeSpatialSplitter,
    )

    dataset_bundle = data_loader.load_dataset(
        dataset=labeled_source_df,
        target_level="species",
        target_taxon=("Target species",),
        train_group_col=TRAIN_GROUP_COL,
        train_fold_count=2,
        random_state=123,
    )
    train_data = dataset_bundle["train"]
    val_data = dataset_bundle["val"]
    test_data = dataset_bundle["test"]["test_full"]

    assert assign_folds_calls == [
        {
            "index": [0, 1, 2],
            "n_splits": 2,
            "random_state": 123,
        }
    ]
    assert train_data.index.tolist() == [0, 2]
    assert list(train_data.columns) == [*FEATURE_COLUMNS, LABEL_COLUMN, TRAIN_GROUP_COL]
    assert train_data[TRAIN_GROUP_COL].tolist() == [0, 1]
    assert str(train_data[TRAIN_GROUP_COL].dtype) == "int64"
    assert list(val_data.columns) == [*FEATURE_COLUMNS, LABEL_COLUMN]
    assert list(test_data.columns) == [*FEATURE_COLUMNS, LABEL_COLUMN]


@pytest.mark.parametrize(
    ("fold_assignment", "error_type", "match"),
    [
        (
            pd.DataFrame({"fold": [0, 1]}, index=[0, 1]),
            TypeError,
            "pandas Series",
        ),
        (
            pd.Series([0, 1], index=[0, 1], name="fold"),
            ValueError,
            "must be unnamed",
        ),
        (
            pd.Series([0, 1], index=[99, 100]),
            ValueError,
            "outside training data",
        ),
        (
            pd.Series([0, 1], index=[0, 0]),
            ValueError,
            "unique",
        ),
        (
            pd.Series([], dtype="int64"),
            ValueError,
            "empty",
        ),
        (
            pd.Series([0, None], index=[0, 1]),
            ValueError,
            "missing values",
        ),
        (
            pd.Series([0, 0], index=[0, 1]),
            ValueError,
            "exactly 2 unique folds",
        ),
    ],
)
def test_load_dataset_rejects_invalid_train_group_assignment(
    fold_assignment: object,
    error_type: type[Exception],
    match: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject group fold outputs that cannot safely become an AutoGluon group column."""
    base_columns: dict[str, list[Any]] = {
        "id": list(range(4)),
        "year": [2024] * 4,
        "continent": ["Europe"] * 4,
        "decimalLatitude": [10.0] * 4,
        "decimalLongitude": [20.0] * 4,
        "family": ["Target family", "Other family", "Other family", "Other family"],
        "genus": ["Target genus", "Other genus", "Other genus", "Other genus"],
        "species": [
            "Target species",
            "Other species 1",
            "Other species 2",
            "Other species 3",
        ],
        URBAN_COLUMN: [False] * 4,
    }
    for feature_column in FEATURE_COLUMNS:
        base_columns[feature_column] = [0.0] * 4
    source_df = pd.DataFrame(base_columns).set_index("id")
    labeled_source_df = data_loader.create_y_label(
        source_df,
        "species",
        ("Target species",),
    )
    final_train_df = labeled_source_df.loc[[0, 1]].copy()
    final_val_df = labeled_source_df.loc[[2]].copy()
    final_test_df = labeled_source_df.loc[[3]].copy()

    class FakeSpatialSplitter:
        def __init__(
            self,
            *,
            grid_size: float,
            crs: int,
            region_path: str,
            region_col: str,
        ) -> None:
            pass

        def split(
            self,
            df: pd.DataFrame,
            lon_col: str,
            lat_col: str,
            *,
            test_size: float,
            random_state: int,
            label_col: str,
            buffer_distance: float,
        ) -> tuple[pd.DataFrame, pd.DataFrame]:
            if len(df) == 4:
                return labeled_source_df.loc[[0, 1, 2]].copy(), final_test_df
            return final_train_df, final_val_df

        def assign_folds(
            self,
            df: pd.DataFrame,
            lon_col: str,
            lat_col: str,
            n_splits: int,
            label_col: str,
            *,
            random_state: int,
        ) -> object:
            return fold_assignment

    monkeypatch.setattr(
        data_loader,
        "SpatialSplitter",
        FakeSpatialSplitter,
    )

    with pytest.raises(error_type, match=match):
        data_loader.load_dataset(
            dataset=labeled_source_df,
            target_level="species",
            target_taxon=("Target species",),
            train_group_col=TRAIN_GROUP_COL,
            train_fold_count=2,
        )


def test_load_dataset_rejects_existing_train_group_column(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not overwrite an existing training column with generated group folds."""
    base_columns: dict[str, list[Any]] = {
        "id": list(range(4)),
        "year": [2024] * 4,
        "continent": ["Europe"] * 4,
        "decimalLatitude": [10.0] * 4,
        "decimalLongitude": [20.0] * 4,
        "family": ["Target family", "Other family", "Other family", "Other family"],
        "genus": ["Target genus", "Other genus", "Other genus", "Other genus"],
        "species": [
            "Target species",
            "Other species 1",
            "Other species 2",
            "Other species 3",
        ],
        URBAN_COLUMN: [False] * 4,
    }
    for feature_column in FEATURE_COLUMNS:
        base_columns[feature_column] = [0.0] * 4
    source_df = pd.DataFrame(base_columns).set_index("id")
    labeled_source_df = data_loader.create_y_label(
        source_df,
        "species",
        ("Target species",),
    )
    final_train_df = labeled_source_df.loc[[0, 1]].copy()
    final_train_df.loc[:, TRAIN_GROUP_COL] = [99, 100]
    final_val_df = labeled_source_df.loc[[2]].copy()
    final_test_df = labeled_source_df.loc[[3]].copy()

    class FakeSpatialSplitter:
        def __init__(
            self,
            *,
            grid_size: float,
            crs: int,
            region_path: str,
            region_col: str,
        ) -> None:
            pass

        def split(
            self,
            df: pd.DataFrame,
            lon_col: str,
            lat_col: str,
            *,
            test_size: float,
            random_state: int,
            label_col: str,
            buffer_distance: float,
        ) -> tuple[pd.DataFrame, pd.DataFrame]:
            if len(df) == 4:
                return labeled_source_df.loc[[0, 1, 2]].copy(), final_test_df
            return final_train_df, final_val_df

        def assign_folds(self, *args: object, **kwargs: object) -> pd.Series:
            raise AssertionError("assign_folds should not run after a column collision")

    monkeypatch.setattr(
        data_loader,
        "SpatialSplitter",
        FakeSpatialSplitter,
    )

    with pytest.raises(ValueError, match="already contains group column"):
        data_loader.load_dataset(
            dataset=labeled_source_df,
            target_level="species",
            target_taxon=("Target species",),
            train_group_col=TRAIN_GROUP_COL,
            train_fold_count=2,
        )


@pytest.mark.parametrize(
    ("urban_values", "match"),
    [
        ([1, 0, 1, 0], "must be boolean"),
        ([True, False, False, None], "must not contain missing values"),
    ],
)
def test_load_dataset_rejects_invalid_urban_column(
    monkeypatch: pytest.MonkeyPatch,
    urban_values: list[object],
    match: str,
) -> None:
    """The urban test subset requires an explicit boolean URBAN column."""
    base_columns: dict[str, list[Any]] = {
        "id": list(range(4)),
        "year": [2024] * 4,
        "continent": ["Europe"] * 4,
        "decimalLatitude": [10.0] * 4,
        "decimalLongitude": [20.0] * 4,
        "family": ["Target family", "Other family", "Other family", "Other family"],
        "genus": ["Target genus", "Other genus", "Other genus", "Other genus"],
        "species": [
            "Target species",
            "Other species 1",
            "Other species 2",
            "Other species 3",
        ],
        URBAN_COLUMN: urban_values,
    }
    for feature_column in FEATURE_COLUMNS:
        base_columns[feature_column] = [0.0] * 4
    source_df = pd.DataFrame(base_columns).set_index("id")
    labeled_source_df = data_loader.create_y_label(
        source_df,
        "species",
        ("Target species",),
    )

    class FakeSpatialSplitter:
        def __init__(
            self,
            *,
            grid_size: float,
            crs: int,
            region_path: str,
            region_col: str,
        ) -> None:
            pass

        def split(
            self,
            df: pd.DataFrame,
            lon_col: str,
            lat_col: str,
            *,
            test_size: float,
            random_state: int,
            label_col: str,
            buffer_distance: float,
        ) -> tuple[pd.DataFrame, pd.DataFrame]:
            if len(df) == 4:
                return (
                    labeled_source_df.loc[[0, 1, 2]].copy(),
                    labeled_source_df.loc[[3]].copy(),
                )
            return (
                labeled_source_df.loc[[0, 1]].copy(),
                labeled_source_df.loc[[2]].copy(),
            )

        def assign_folds(self, *args: object, **kwargs: object) -> pd.Series:
            raise AssertionError("assign_folds should not run")

    monkeypatch.setattr(
        data_loader,
        "SpatialSplitter",
        FakeSpatialSplitter,
    )

    with pytest.raises(ValueError, match=match):
        data_loader.load_dataset(
            dataset=labeled_source_df,
            target_level="species",
            target_taxon=("Target species",),
        )
