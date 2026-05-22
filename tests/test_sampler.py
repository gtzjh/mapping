from __future__ import annotations

import importlib

import pandas as pd
import pandas.testing as pdt
import pytest
from pydantic import ValidationError


sampler_module = importlib.import_module("model0.utils.sampler")
utils_module = importlib.import_module("model0.utils")
Sampler = sampler_module.Sampler


@pytest.fixture
def imbalanced_dataset() -> pd.DataFrame:
    """Create a dataset with 6/4/2 stratum counts and unsorted indices."""
    rows = [
        {"species": "oak", "record_id": "oak-0"},
        {"species": "oak", "record_id": "oak-1"},
        {"species": "oak", "record_id": "oak-2"},
        {"species": "oak", "record_id": "oak-3"},
        {"species": "oak", "record_id": "oak-4"},
        {"species": "oak", "record_id": "oak-5"},
        {"species": "pine", "record_id": "pine-0"},
        {"species": "pine", "record_id": "pine-1"},
        {"species": "pine", "record_id": "pine-2"},
        {"species": "pine", "record_id": "pine-3"},
        {"species": "cedar", "record_id": "cedar-0"},
        {"species": "cedar", "record_id": "cedar-1"},
    ]
    index = [11, 3, 8, 1, 10, 0, 7, 2, 9, 4, 6, 5]
    return pd.DataFrame(rows, index=index)


def test_utils_exports_sampler_only() -> None:
    assert utils_module.Sampler is Sampler
    assert not hasattr(utils_module, "StratifiedSampler")
    assert not hasattr(utils_module, "sample_records")


def test_stratified_subsample_downsamples_proportionally(
    imbalanced_dataset: pd.DataFrame,
) -> None:
    sampled = Sampler(
        dataset=imbalanced_dataset,
        random_state=42,
    ).stratified_subsample(target_num=8, stratified_col="species")

    assert len(sampled) == 8
    assert sampled.index.tolist() == sorted(sampled.index.tolist())
    assert sampled["species"].value_counts().to_dict() == {
        "oak": 4,
        "pine": 3,
        "cedar": 1,
    }


def test_stratified_subsample_accepts_coercible_random_state(
    imbalanced_dataset: pd.DataFrame,
) -> None:
    sampled_from_string = Sampler(
        dataset=imbalanced_dataset,
        random_state="7",
    ).stratified_subsample(target_num=8, stratified_col="species")
    sampled_from_int = Sampler(
        dataset=imbalanced_dataset,
        random_state=7,
    ).stratified_subsample(target_num=8, stratified_col="species")

    pdt.assert_frame_equal(sampled_from_string, sampled_from_int)


def test_stratified_subsample_keeps_missing_value_strata() -> None:
    dataset = pd.DataFrame(
        {
            "species": ["oak", "oak", "oak", "oak", None, None],
            "record_id": ["oak-0", "oak-1", "oak-2", "oak-3", "na-0", "na-1"],
        },
        index=[5, 1, 4, 0, 3, 2],
    )

    sampled = Sampler(
        dataset=dataset,
        random_state=42,
    ).stratified_subsample(target_num=4, stratified_col="species")

    assert len(sampled) == 4
    assert sampled.index.tolist() == sorted(sampled.index.tolist())
    assert sampled["species"].isna().sum() == 1


def test_drop_sparse_subsample_removes_strata_below_threshold(
    imbalanced_dataset: pd.DataFrame,
) -> None:
    filtered = Sampler(
        dataset=imbalanced_dataset,
        random_state=42,
    ).drop_sparse_subsample(min_records=4, stratified_col="species")

    assert filtered["species"].value_counts().to_dict() == {"oak": 6, "pine": 4}
    assert "cedar" not in filtered["species"].tolist()


def test_drop_sparse_subsample_keeps_equal_threshold_and_returns_copy(
    imbalanced_dataset: pd.DataFrame,
) -> None:
    dataset = imbalanced_dataset
    sampler = Sampler(
        dataset=imbalanced_dataset,
        random_state=42,
    )

    filtered = sampler.drop_sparse_subsample(min_records=2, stratified_col="species")

    assert filtered["species"].value_counts().to_dict() == {
        "oak": 6,
        "pine": 4,
        "cedar": 2,
    }
    filtered.loc[0, "record_id"] = "changed"
    assert dataset.loc[0, "record_id"] == "oak-5"


def test_drop_sparse_subsample_keeps_missing_value_strata_at_threshold() -> None:
    dataset = pd.DataFrame(
        {
            "species": ["oak", "oak", None, None, "pine"],
            "record_id": ["oak-0", "oak-1", "na-0", "na-1", "pine-0"],
        },
        index=[4, 2, 3, 1, 0],
    )

    filtered = Sampler(
        dataset=dataset,
        random_state=42,
    ).drop_sparse_subsample(min_records=2, stratified_col="species")

    assert filtered.index.tolist() == [1, 2, 3, 4]
    assert filtered["species"].isna().sum() == 2
    assert set(filtered["record_id"]) == {"oak-0", "oak-1", "na-0", "na-1"}


def test_drop_sparse_subsample_returns_empty_dataframe_with_same_columns() -> None:
    dataset = pd.DataFrame(
        {
            "species": ["oak", "pine", None],
            "record_id": ["oak-0", "pine-0", "na-0"],
        },
        index=[2, 0, 1],
    )

    filtered = Sampler(
        dataset=dataset,
        random_state=42,
    ).drop_sparse_subsample(min_records=3, stratified_col="species")

    assert filtered.empty
    assert filtered.index.tolist() == []
    assert filtered.columns.tolist() == dataset.columns.tolist()


def test_drop_sparse_subsample_returns_sorted_copy_by_original_index() -> None:
    dataset = pd.DataFrame(
        {
            "species": ["oak", "oak", "pine", "pine"],
            "record_id": ["oak-3", "oak-1", "pine-2", "pine-0"],
        },
        index=[3, 1, 2, 0],
    )

    filtered = Sampler(
        dataset=dataset,
        random_state=42,
    ).drop_sparse_subsample(min_records=2, stratified_col="species")

    expected = dataset.loc[[0, 1, 2, 3]].copy()
    pdt.assert_frame_equal(filtered, expected)

    filtered.loc[0, "record_id"] = "changed"
    assert dataset.loc[0, "record_id"] == "pine-0"


@pytest.mark.parametrize("min_records", [0, -1, 1.5, True])
def test_drop_sparse_subsample_rejects_invalid_min_records(min_records: object) -> None:
    dataset = pd.DataFrame({"species": ["oak"], "record_id": ["oak-0"]})
    sampler = Sampler(
        dataset=dataset,
        random_state=42,
    )

    with pytest.raises(ValidationError, match="min_records"):
        sampler.drop_sparse_subsample(min_records=min_records, stratified_col="species")


@pytest.mark.parametrize("target_num", [-1, 1.5, True])
def test_stratified_subsample_rejects_invalid_target_num(target_num: object) -> None:
    dataset = pd.DataFrame({"species": ["oak"], "record_id": ["oak-0"]})
    sampler = Sampler(
        dataset=dataset,
        random_state=42,
    )

    with pytest.raises(ValidationError, match="target_num"):
        sampler.stratified_subsample(target_num=target_num, stratified_col="species")


@pytest.mark.parametrize("stratified_col", ["", "   ", "missing_species"])
def test_stratified_subsample_rejects_invalid_stratified_col(
    stratified_col: str,
) -> None:
    dataset = pd.DataFrame({"species": ["oak"], "record_id": ["oak-0"]})
    sampler = Sampler(
        dataset=dataset,
        random_state=42,
    )

    with pytest.raises(ValidationError, match="stratified_col"):
        sampler.stratified_subsample(target_num=1, stratified_col=stratified_col)


@pytest.mark.parametrize("stratified_col", ["", "   ", "missing_species"])
def test_drop_sparse_subsample_rejects_invalid_stratified_col(
    stratified_col: str,
) -> None:
    dataset = pd.DataFrame({"species": ["oak"], "record_id": ["oak-0"]})
    sampler = Sampler(
        dataset=dataset,
        random_state=42,
    )

    with pytest.raises(ValidationError, match="stratified_col"):
        sampler.drop_sparse_subsample(min_records=1, stratified_col=stratified_col)
