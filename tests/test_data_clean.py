from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL0_DIR = PROJECT_ROOT / "model0"
if str(MODEL0_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL0_DIR))

import data_clean  # noqa: E402
from data_clean import (  # noqa: E402
    BACKGROUND_LABEL,
    CONTINENT_COLUMN,
    FAMILY_COLUMN,
    FEATURE_COLUMNS,
    GENUS_COLUMN,
    LABEL_COLUMN,
    LATITUDE_COLUMN,
    LONGITUDE_COLUMN,
    SPECIES_COLUMN,
    URBAN_COLUMN,
    YEAR_COLUMN,
)


@pytest.fixture
def raw_dataset() -> pd.DataFrame:
    columns: dict[str, list[object]] = {
        "id": list(range(7)),
        YEAR_COLUMN: [2024, 2024, 2024, 2023, 2024, 2024, 2024],
        CONTINENT_COLUMN: [
            "Europe",
            "Europe",
            "Europe",
            "Europe",
            "Asia",
            "Europe",
            "Europe",
        ],
        LATITUDE_COLUMN: [45.0, 46.0, 47.0, 45.0, 45.0, 71.0, 45.0],
        LONGITUDE_COLUMN: [10.0, 11.0, 12.0, 10.0, 10.0, 10.0, -20.0],
        FAMILY_COLUMN: [
            "Target family",
            "Other family",
            "Target family",
            "Other family",
            "Other family",
            "Other family",
            "Other family",
        ],
        GENUS_COLUMN: [
            "Target genus",
            "Other genus",
            "Target genus",
            "Other genus",
            "Other genus",
            "Other genus",
            "Other genus",
        ],
        SPECIES_COLUMN: [
            "Target species 1",
            "Other species 1",
            "Target species 2",
            "Other species 2",
            "Other species 3",
            "Other species 4",
            "Other species 5",
        ],
        URBAN_COLUMN: [False] * 7,
    }
    for feature_column in FEATURE_COLUMNS:
        columns[feature_column] = [0.0] * 7
    return pd.DataFrame(columns).set_index("id")


def test_data_clean_filters_year_continent_and_bounding_box(
    raw_dataset: pd.DataFrame,
    tmp_path: Path,
) -> None:
    dataset_path = tmp_path / "dataset.parquet"
    raw_dataset.reset_index().to_parquet(dataset_path)

    cleaned = data_clean.data_clean(
        dataset_path,
        year=(2024,),
        continent="Europe",
        bounding_box={
            "lat_min": 40.0,
            "lat_max": 50.0,
            "lon_min": 0.0,
            "lon_max": 20.0,
        },
        target_level="species",
        target_taxon=("Target species 1", "Target species 2"),
        negative_sample_ratio=10,
    )

    assert cleaned.index.tolist() == [0, 1, 2]
    assert LABEL_COLUMN not in cleaned.columns


def test_data_clean_downsamples_using_all_target_taxa_as_positive_pool(
    raw_dataset: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path = tmp_path / "dataset.parquet"
    raw_dataset.reset_index().to_parquet(dataset_path)
    sampler_calls: list[dict[str, object]] = []

    class SpySampler:
        def __init__(self, dataset: pd.DataFrame, random_state: int = 0) -> None:
            self.dataset = dataset
            self.random_state = random_state

        def stratified_subsample(
            self,
            target_num: int,
            stratified_col: str,
        ) -> pd.DataFrame:
            sampler_calls.append(
                {
                    "candidate_index": self.dataset.index.tolist(),
                    "random_state": self.random_state,
                    "target_num": target_num,
                    "stratified_col": stratified_col,
                }
            )
            return self.dataset.iloc[[0]].copy()

    monkeypatch.setattr(data_clean, "Sampler", SpySampler)

    cleaned = data_clean.data_clean(
        dataset_path,
        year=(2024,),
        continent="Europe",
        bounding_box={"lat_max": 50.0, "lon_min": 0.0},
        target_level="species",
        target_taxon=("Target species 1", "Target species 2"),
        negative_sample_ratio=3,
        negative_stratified_col=SPECIES_COLUMN,
    )

    assert sampler_calls == [
        {
            "candidate_index": [1],
            "random_state": 0,
            "target_num": 6,
            "stratified_col": SPECIES_COLUMN,
        }
    ]
    assert cleaned.index.tolist() == [0, 1, 2]
    assert LABEL_COLUMN not in cleaned.columns


def test_sparse_by_stratified_target_preserves_same_genus_negatives_and_samples_others(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = pd.DataFrame(
        {
            LABEL_COLUMN: [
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
                "Other family",
                "Other family",
            ],
            GENUS_COLUMN: [
                "Target genus",
                "Target genus",
                "Other genus",
                "Other genus",
                "Other genus",
            ],
            SPECIES_COLUMN: [
                "Target species",
                "Related species",
                "Same family species",
                "Other species 1",
                "Other species 2",
            ],
            "value": [0, 1, 2, 3, 4],
        },
        index=[10, 11, 12, 13, 14],
    )
    sampler_calls: list[list[int]] = []

    class SpySampler:
        def __init__(self, dataset: pd.DataFrame, random_state: int = 0) -> None:
            self.dataset = dataset

        def stratified_subsample(
            self,
            target_num: int,
            stratified_col: str,
        ) -> pd.DataFrame:
            sampler_calls.append(self.dataset["value"].tolist())
            return self.dataset.iloc[[1]].copy()

    monkeypatch.setattr(data_clean, "Sampler", SpySampler)

    sampled = data_clean.sparse_by_stratified_target(
        dataset,
        label_col=LABEL_COLUMN,
        target_taxon="Target species",
        genus_col=GENUS_COLUMN,
        stratified_col=SPECIES_COLUMN,
        negative_sample_ratio=2,
    )

    assert sampler_calls == [[2, 3, 4]]
    assert sampled.index.tolist() == [10, 11, 13]
    assert set(sampled["value"]) == {0, 1, 3}


def test_data_clean_honors_explicit_random_state(
    raw_dataset: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path = tmp_path / "dataset.parquet"
    raw_dataset.reset_index().to_parquet(dataset_path)
    random_states: list[int] = []

    class SpySampler:
        def __init__(self, dataset: pd.DataFrame, random_state: int = 0) -> None:
            self.dataset = dataset
            random_states.append(random_state)

        def stratified_subsample(
            self,
            target_num: int,
            stratified_col: str,
        ) -> pd.DataFrame:
            return self.dataset.iloc[[0]].copy()

    monkeypatch.setattr(data_clean, "Sampler", SpySampler)

    data_clean.data_clean(
        dataset_path,
        target_level="species",
        target_taxon=("Target species 1", "Target species 2"),
        random_state=99,
    )

    assert random_states == [99]
