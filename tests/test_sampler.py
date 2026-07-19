from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import importlib

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest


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


@pytest.mark.parametrize(
    "random_state",
    [1.5, float("inf"), np.float32(1.5), Decimal("1.5"), Fraction(3, 2)],
)
def test_sampler_rejects_invalid_float_random_state(random_state: object) -> None:
    dataset = pd.DataFrame({"species": ["oak"], "record_id": ["oak-0"]})

    with pytest.raises(ValueError, match="random_state"):
        Sampler(dataset=dataset, random_state=random_state)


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


@pytest.mark.parametrize(
    ("min_records", "exception_type"),
    [(0, ValueError), (-1, ValueError), (1.5, TypeError), (True, TypeError)],
)
def test_drop_sparse_subsample_rejects_invalid_min_records(
    min_records: object,
    exception_type: type[Exception],
) -> None:
    dataset = pd.DataFrame({"species": ["oak"], "record_id": ["oak-0"]})
    sampler = Sampler(
        dataset=dataset,
        random_state=42,
    )

    with pytest.raises(exception_type, match="min_records"):
        sampler.drop_sparse_subsample(min_records=min_records, stratified_col="species")


@pytest.mark.parametrize(
    ("target_num", "exception_type"),
    [(-1, ValueError), (1.5, TypeError), (True, TypeError)],
)
def test_stratified_subsample_rejects_invalid_target_num(
    target_num: object,
    exception_type: type[Exception],
) -> None:
    dataset = pd.DataFrame({"species": ["oak"], "record_id": ["oak-0"]})
    sampler = Sampler(
        dataset=dataset,
        random_state=42,
    )

    with pytest.raises(exception_type, match="target_num"):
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

    with pytest.raises(ValueError, match="stratified_col"):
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

    with pytest.raises(ValueError, match="stratified_col"):
        sampler.drop_sparse_subsample(min_records=1, stratified_col=stratified_col)


def test_sparse_by_group_limits_each_group_and_keeps_small_groups() -> None:
    dataset = pd.DataFrame(
        {
            "grid_id": ["a", "a", "a", "b", "b", "c"],
            "record_id": ["a-0", "a-1", "a-2", "b-0", "b-1", "c-0"],
        },
        index=[5, 1, 4, 3, 0, 2],
    )

    sampled = Sampler(dataset=dataset, random_state=42).sparse_by_group(
        keep_records=2,
        group_id_col="grid_id",
    )

    assert sampled.index.tolist() == sorted(sampled.index.tolist())
    assert sampled["grid_id"].value_counts().to_dict() == {
        "a": 2,
        "b": 2,
        "c": 1,
    }
    assert set(sampled.loc[sampled["grid_id"] == "b", "record_id"]) == {"b-0", "b-1"}
    assert set(sampled.loc[sampled["grid_id"] == "c", "record_id"]) == {"c-0"}


def test_sparse_by_group_keeps_missing_values_as_one_group() -> None:
    dataset = pd.DataFrame(
        {
            "grid_id": ["a", None, None, None, "b"],
            "record_id": ["a-0", "na-0", "na-1", "na-2", "b-0"],
        },
        index=[4, 3, 1, 2, 0],
    )

    sampled = Sampler(dataset=dataset, random_state=42).sparse_by_group(
        keep_records=2,
        group_id_col="grid_id",
    )

    assert sampled.index.tolist() == sorted(sampled.index.tolist())
    assert sampled["grid_id"].isna().sum() == 2
    assert sampled["grid_id"].eq("a").sum() == 1
    assert sampled["grid_id"].eq("b").sum() == 1


def test_sparse_by_group_uses_random_state_for_oversized_groups() -> None:
    dataset = pd.DataFrame(
        {
            "grid_id": ["a"] * 20 + ["b"] * 20,
            "record_id": [f"a-{index}" for index in range(20)]
            + [f"b-{index}" for index in range(20)],
        }
    )

    sampled_seed_1 = Sampler(dataset=dataset, random_state=1).sparse_by_group(
        keep_records=5,
        group_id_col="grid_id",
    )
    sampled_seed_2 = Sampler(dataset=dataset, random_state=2).sparse_by_group(
        keep_records=5,
        group_id_col="grid_id",
    )

    seed_1_records = set(sampled_seed_1["record_id"])
    seed_2_records = set(sampled_seed_2["record_id"])
    assert seed_1_records != seed_2_records

    for sampled in [sampled_seed_1, sampled_seed_2]:
        group_counts = sampled["grid_id"].value_counts().to_dict()
        assert group_counts == {"a": 5, "b": 5}
        assert set(sampled.loc[sampled["grid_id"] == "a", "record_id"]) <= {
            f"a-{index}" for index in range(20)
        }
        assert set(sampled.loc[sampled["grid_id"] == "b", "record_id"]) <= {
            f"b-{index}" for index in range(20)
        }


def test_sparse_by_group_accepts_group_id_col_with_surrounding_whitespace() -> None:
    dataset = pd.DataFrame(
        {
            "grid_id": ["a", "a", "a", "b", "b"],
            "record_id": ["a-0", "a-1", "a-2", "b-0", "b-1"],
        },
        index=[4, 2, 0, 3, 1],
    )

    expected = Sampler(dataset=dataset, random_state=42).sparse_by_group(
        keep_records=2,
        group_id_col="grid_id",
    )
    sampled = Sampler(dataset=dataset, random_state=42).sparse_by_group(
        keep_records=2,
        group_id_col=" grid_id ",
    )

    pdt.assert_frame_equal(sampled, expected)


def test_sparse_by_group_returns_sorted_copy() -> None:
    dataset = pd.DataFrame(
        {
            "grid_id": ["a", "a", "b"],
            "record_id": ["a-1", "a-0", "b-0"],
        },
        index=[2, 0, 1],
    )

    sampled = Sampler(dataset=dataset, random_state=42).sparse_by_group(
        keep_records=2,
        group_id_col="grid_id",
    )

    expected = dataset.loc[[0, 1, 2]].copy()
    pdt.assert_frame_equal(sampled, expected)

    sampled.loc[0, "record_id"] = "changed"
    assert dataset.loc[0, "record_id"] == "a-0"


def test_sparse_by_group_returns_empty_dataframe_with_same_columns() -> None:
    dataset = pd.DataFrame(
        {
            "grid_id": pd.Series(dtype="object"),
            "record_id": pd.Series(dtype="object"),
        }
    )

    sampled = Sampler(dataset=dataset, random_state=42).sparse_by_group(
        keep_records=2,
        group_id_col="grid_id",
    )

    assert sampled.empty
    assert sampled.index.tolist() == []
    assert sampled.columns.tolist() == dataset.columns.tolist()


@pytest.mark.parametrize(
    ("keep_records", "exception_type"),
    [(0, ValueError), (-1, ValueError), (1.5, TypeError), (True, TypeError)],
)
def test_sparse_by_group_rejects_invalid_keep_records(
    keep_records: object,
    exception_type: type[Exception],
) -> None:
    dataset = pd.DataFrame({"grid_id": ["a"], "record_id": ["a-0"]})
    sampler = Sampler(dataset=dataset, random_state=42)

    with pytest.raises(exception_type, match="keep_records"):
        sampler.sparse_by_group(keep_records=keep_records, group_id_col="grid_id")


@pytest.mark.parametrize("group_id_col", ["", "   ", "missing_grid"])
def test_sparse_by_group_rejects_invalid_group_id_col(group_id_col: str) -> None:
    dataset = pd.DataFrame({"grid_id": ["a"], "record_id": ["a-0"]})
    sampler = Sampler(dataset=dataset, random_state=42)

    with pytest.raises(ValueError, match="group_id_col"):
        sampler.sparse_by_group(keep_records=1, group_id_col=group_id_col)


def test_sparse_by_group_rejects_duplicate_index() -> None:
    dataset = pd.DataFrame(
        {
            "grid_id": ["a", "a"],
            "record_id": ["a-0", "a-1"],
        },
        index=[0, 0],
    )
    sampler = Sampler(dataset=dataset, random_state=42)

    with pytest.raises(ValueError, match="index"):
        sampler.sparse_by_group(keep_records=1, group_id_col="grid_id")
