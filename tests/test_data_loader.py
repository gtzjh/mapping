from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pandas.testing as pdt
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL0_DIR = PROJECT_ROOT / "model0"
if str(MODEL0_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL0_DIR))

import data_loader  # noqa: E402
from data_loader import (  # noqa: E402
    BACKGROUND_LABEL,
    FAMILY_COLUMN,
    FEATURE_COLUMNS,
    GRID_ID_COLUMN,
    LABEL_COLUMN,
    SPECIES_COLUMN,
    URBAN_COLUMN,
    sparse_by_stratified_target,
    sparse_negatives_by_grid,
)

DATASETKEY_COLUMN = "datasetKey"
PRIMARY_DATASET_KEY = "primary-dataset-key"


def test_sparse_negatives_by_grid_keeps_targets_and_limits_background_per_grid() -> (
    None
):
    dataset = pd.DataFrame(
        {
            LABEL_COLUMN: [
                "target_species",
                "target_species",
                "background",
                "background",
                "background",
                "background",
                "background",
            ],
            GRID_ID_COLUMN: ["g1", "g1", "g1", "g1", "g1", "g2", "g2"],
            "value": [0, 1, 2, 3, 4, 5, 6],
        },
        index=[6, 5, 4, 3, 2, 1, 0],
    )

    sampled = sparse_negatives_by_grid(
        dataset,
        label_col=LABEL_COLUMN,
        target_taxon=("target_species",),
        group_id_col=GRID_ID_COLUMN,
        keep_records_per_group=2,
    )

    assert sampled.index.tolist() == sorted(sampled.index.tolist())
    assert set(sampled.loc[sampled[LABEL_COLUMN] == "target_species", "value"]) == {
        0,
        1,
    }
    background = sampled.loc[sampled[LABEL_COLUMN] == "background"]
    assert background.groupby(GRID_ID_COLUMN).size().to_dict() == {"g1": 2, "g2": 2}


def test_sparse_negatives_by_grid_returns_copy_when_groups_are_under_limit() -> None:
    dataset = pd.DataFrame(
        {
            LABEL_COLUMN: ["target_species", "background", "background"],
            GRID_ID_COLUMN: ["g1", "g1", "g2"],
            "value": [0, 1, 2],
        },
        index=[2, 0, 1],
    )

    sampled = sparse_negatives_by_grid(
        dataset,
        label_col=LABEL_COLUMN,
        target_taxon=("target_species",),
        group_id_col=GRID_ID_COLUMN,
        keep_records_per_group=1000,
    )

    assert sampled.index.tolist() == [0, 1, 2]
    assert sampled is not dataset
    sampled.loc[0, "value"] = 99
    assert dataset.loc[0, "value"] == 1


def test_sparse_negatives_by_grid_forwards_random_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = pd.DataFrame(
        {
            LABEL_COLUMN: ["target_species", "background", "background"],
            GRID_ID_COLUMN: ["g1", "g1", "g1"],
            "value": [0, 1, 2],
        }
    )
    sampler_random_states: list[int] = []

    class SpySampler:
        def __init__(self, dataset: pd.DataFrame, random_state: int = 42) -> None:
            self.dataset = dataset
            sampler_random_states.append(random_state)

        def sparse_by_group(
            self,
            keep_records: int,
            group_id_col: str,
        ) -> pd.DataFrame:
            return self.dataset.iloc[[0]].copy()

    monkeypatch.setattr(data_loader, "Sampler", SpySampler)

    sparse_negatives_by_grid(
        dataset,
        label_col=LABEL_COLUMN,
        target_taxon=("target_species",),
        group_id_col=GRID_ID_COLUMN,
        random_state=123,
    )

    assert sampler_random_states == [123]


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
            SPECIES_COLUMN: [
                "Target species",
                "Target species",
                "Related species 1",
                "Related species 2",
                "Other species 1",
                "Other species 2",
            ],
            "value": [0, 1, 2, 3, 4, 5],
        },
        index=[5, 4, 3, 2, 1, 0],
    )


def test_sparse_by_stratified_target_preserves_same_family_and_samples_other_negatives(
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

    monkeypatch.setattr(data_loader, "Sampler", SpySampler)

    sampled = sparse_by_stratified_target(
        stratified_target_dataset,
        label_col=LABEL_COLUMN,
        target_taxon=("Target species",),
        family_col=FAMILY_COLUMN,
        stratified_col=SPECIES_COLUMN,
        negative_sample_ratio=1,
        exclude_target_family=True,
        random_state=7,
    )

    assert sampler_calls == [
        {
            "values": [4, 5],
            "random_state": 7,
            "target_num": 2,
            "stratified_col": SPECIES_COLUMN,
        }
    ]
    assert sampled.index.tolist() == [1, 2, 3, 4, 5]
    assert set(sampled["value"]) == {0, 1, 2, 3, 4}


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

    monkeypatch.setattr(data_loader, "Sampler", SpySampler)

    sampled = sparse_by_stratified_target(
        stratified_target_dataset,
        label_col=LABEL_COLUMN,
        target_taxon=("Target species",),
        family_col=FAMILY_COLUMN,
        stratified_col=SPECIES_COLUMN,
        negative_sample_ratio=1,
        exclude_target_family=False,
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
        family_col=FAMILY_COLUMN,
        stratified_col=SPECIES_COLUMN,
        negative_sample_ratio=10,
    )

    assert sampled.index.tolist() == [0, 1, 2, 3, 4]
    assert set(sampled["value"]) == {0, 1, 2, 3, 4}


def test_load_dataset_returns_train_validation_and_merged_test_splits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Downsample once globally, then split train/validation/test."""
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
        URBAN_COLUMN: [False] * 8,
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
    sampled_df.loc[:, GRID_ID_COLUMN] = "sampled_grid"

    def with_rows(
        indexes: list[int],
        *,
        dataset_key: str = PRIMARY_DATASET_KEY,
        urban: bool = False,
        grid_id: str,
    ) -> pd.DataFrame:
        frame = labeled_source_df.loc[indexes].copy()
        frame.loc[:, DATASETKEY_COLUMN] = dataset_key
        frame.loc[:, URBAN_COLUMN] = urban
        frame.loc[:, GRID_ID_COLUMN] = grid_id
        return frame

    initial_train_df = pd.concat(
        [
            with_rows([0, 1], grid_id="train_grid"),
            with_rows([2, 3], grid_id="val_grid"),
        ]
    )
    initial_test_df = pd.concat(
        [
            with_rows([5], grid_id="test_primary_grid"),
            with_rows(
                [6, 7],
                dataset_key="other-dataset-key",
                grid_id="test_other_grid",
            ),
        ]
    )
    split_calls: list[dict[str, object]] = []

    def fake_train_test_spatialsplit(
        df: pd.DataFrame,
        *args: object,
        keep_grid_id: bool = False,
        **kwargs: object,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        split_calls.append(
            {
                "index": df.index.tolist(),
                "keep_grid_id": keep_grid_id,
                "kwargs": kwargs,
            }
        )
        if len(split_calls) == 1:
            assert keep_grid_id is True
            assert df.index.tolist() == sampled_df.index.tolist()
            return initial_train_df, initial_test_df

        assert keep_grid_id is False
        assert df.index.tolist() == [0, 1, 2, 3]
        assert GRID_ID_COLUMN in df.columns
        return df.loc[[0, 1]].copy(), df.loc[[2, 3]].copy()

    def fail_sparse_negatives_by_grid(
        *_args: object,
        **_kwargs: object,
    ) -> pd.DataFrame:
        raise AssertionError("sparse_negatives_by_grid should not be called")

    sparse_by_stratified_target_calls: list[dict[str, object]] = []

    def fake_sparse_by_stratified_target(
        dataset: pd.DataFrame,
        **kwargs: object,
    ) -> pd.DataFrame:
        sparse_by_stratified_target_calls.append(
            {
                "dataset": dataset.copy(),
                "index": dataset.index.tolist(),
                "kwargs": kwargs,
            }
        )
        return sampled_df.copy()

    monkeypatch.setattr(
        data_loader, "read_parquet_files", lambda dataset_path: source_df
    )
    monkeypatch.setattr(data_loader, "filters", lambda dataset, **kwargs: dataset)
    monkeypatch.setattr(
        data_loader, "train_test_spatialsplit", fake_train_test_spatialsplit
    )
    monkeypatch.setattr(
        data_loader, "sparse_negatives_by_grid", fail_sparse_negatives_by_grid
    )
    monkeypatch.setattr(
        data_loader,
        "sparse_by_stratified_target",
        fake_sparse_by_stratified_target,
    )

    (
        train_data,
        val_data,
        test_data,
    ) = data_loader.load_dataset(
        "unused.parquet",
        target_level="species",
        target_taxon=("Target species",),
        random_state=123,
    )

    expected_output_columns = [*FEATURE_COLUMNS, LABEL_COLUMN]

    assert len(split_calls) == 2
    split_random_states = [
        cast(dict[str, object], call["kwargs"])["random_state"] for call in split_calls
    ]
    assert split_random_states == [123, 123]
    assert len(sparse_by_stratified_target_calls) == 1
    assert sparse_by_stratified_target_calls[0]["index"] == list(range(8))
    captured_dataset = cast(
        pd.DataFrame,
        sparse_by_stratified_target_calls[0]["dataset"],
    )
    pdt.assert_frame_equal(captured_dataset, labeled_source_df)
    sparse_kwargs = cast(
        dict[str, object],
        sparse_by_stratified_target_calls[0]["kwargs"],
    )
    assert sparse_kwargs["random_state"] == 123
    assert sparse_kwargs["negative_sample_ratio"] == 10
    assert sparse_kwargs["stratified_col"] == SPECIES_COLUMN
    assert train_data.index.tolist() == [0, 1]
    assert val_data.index.tolist() == [2, 3]
    assert test_data.index.tolist() == [5, 6, 7]
    assert list(train_data.columns) == expected_output_columns
    assert list(val_data.columns) == expected_output_columns
    assert list(test_data.columns) == expected_output_columns
