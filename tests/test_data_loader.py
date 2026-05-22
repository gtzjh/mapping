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
    DATASETKEY_COLUMN,
    FEATURE_COLUMNS,
    GRID_ID_COLUMN,
    INATURALIST_DATASET_KEY,
    LABEL_COLUMN,
    URBAN_COLUMN,
    sparse_negatives_by_grid,
)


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


def test_load_dataset_sparsifies_all_final_splits_by_propagated_grid_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Propagate first-split grid IDs and sparsify every final split."""
    # Build the smallest source frame that exercises all loader branches.
    base_columns: dict[str, list[Any]] = {
        "id": list(range(14)),
        "year": [2024] * 14,
        "continent": ["Europe"] * 14,
        "decimalLatitude": [10.0] * 14,
        "decimalLongitude": [20.0] * 14,
        "family": ["Target family", *["Other family"] * 13],
        "genus": ["Target genus", *["Other genus"] * 13],
        "species": ["Target species", *["Other species"] * 13],
        DATASETKEY_COLUMN: [INATURALIST_DATASET_KEY] * 14,
        URBAN_COLUMN: [False] * 14,
    }
    for feature_column in FEATURE_COLUMNS:
        base_columns[feature_column] = [0.0] * 14
    source_df = pd.DataFrame(base_columns).set_index("id")
    labeled_source_df = data_loader.create_y_label(
        source_df,
        "species",
        ("Target species",),
    )

    def with_rows(
        indexes: list[int],
        *,
        dataset_key: str = INATURALIST_DATASET_KEY,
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
            with_rows([0], grid_id="train_target_grid"),
            with_rows([1, 2], grid_id="train_background_grid"),
            with_rows([3, 4], grid_id="val_background_grid"),
        ]
    )
    initial_test_df = pd.concat(
        [
            with_rows([5, 6], dataset_key="non-inaturalist", grid_id="non_inat_grid"),
            with_rows([7, 8], grid_id="inat_grid"),
            with_rows([9, 10], urban=True, grid_id="inat_grid"),
        ]
    )
    train_df = initial_train_df.loc[[0, 1, 2]].copy()
    val_df = initial_train_df.loc[[3, 4]].copy()
    split_calls = 0

    # The first split must create grid IDs; the second must preserve them.
    def fake_train_test_spatialsplit(
        df: pd.DataFrame,
        *args: object,
        keep_grid_id: bool = False,
        **kwargs: object,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        nonlocal split_calls
        split_calls += 1
        if split_calls == 1:
            assert keep_grid_id is True
            return initial_train_df, initial_test_df

        assert keep_grid_id is False
        assert GRID_ID_COLUMN in df.columns
        return train_df, val_df

    monkeypatch.setattr(
        data_loader, "read_parquet_files", lambda dataset_path: source_df
    )
    monkeypatch.setattr(data_loader, "filters", lambda dataset, **kwargs: dataset)
    monkeypatch.setattr(
        data_loader, "train_test_spatialsplit", fake_train_test_spatialsplit
    )

    # Each returned frame should have its own per-grid background cap applied.
    train_data, val_data, non_inat_data, inat_data, urban_data = (
        data_loader.load_dataset(
            "unused.parquet",
            target_level="species",
            target_taxon=("Target species",),
            negative_keep_records_per_grid=1,
        )
    )

    train_background = train_data.loc[train_data[LABEL_COLUMN] == BACKGROUND_LABEL]
    val_background = val_data.loc[val_data[LABEL_COLUMN] == BACKGROUND_LABEL]
    non_inat_background = non_inat_data.loc[
        non_inat_data[LABEL_COLUMN] == BACKGROUND_LABEL
    ]
    inat_background = inat_data.loc[inat_data[LABEL_COLUMN] == BACKGROUND_LABEL]
    urban_background = urban_data.loc[urban_data[LABEL_COLUMN] == BACKGROUND_LABEL]

    assert split_calls == 2
    assert len(train_background) == 1
    assert len(val_background) == 1
    assert len(non_inat_background) == 1
    assert len(inat_background) == 1
    assert len(urban_background) == 1
