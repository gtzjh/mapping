"""Exercise GeoParquet inputs through the public spatial split."""

import json
from pathlib import Path

import geopandas
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import shapely
from test_spatialsplit import split_by_region


def _samples() -> pd.DataFrame:
    return pd.DataFrame({"lon": [0.2, 1.2, 2.2], "lat": 0.2, "label": "a"})


@pytest.mark.parametrize(
    ("dtype", "lower_id"), [("Int64", 2**53), ("UInt64", 2**63)]
)
def test_pandas_metadata_is_optional_for_nullable_region_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dtype: str, lower_id: int
) -> None:
    """Compare signed and unsigned IDs without pandas metadata."""
    monkeypatch.setattr(
        "datapreparation.utils.spatialsplit.REGION_CACHE_DIR",
        tmp_path / "cache",
    )
    original = tmp_path / "pandas.parquet"
    stripped = tmp_path / "arrow.parquet"
    geopandas.GeoDataFrame(
        {"region": pd.Series([lower_id, None, lower_id + 1], dtype=dtype)},
        geometry=[shapely.box(left, 0, left + 4, 1) for left in (0, 40, 4)],
        crs=4326,
    ).to_parquet(original, index=False)
    table = pq.read_table(original)
    metadata = dict(table.schema.metadata)
    del metadata[b"pandas"]
    pq.write_table(table.replace_schema_metadata(metadata), stripped)
    samples = pd.DataFrame(
        {
            "lon": [i + 0.2 for i in range(8)],
            "lat": 0.2,
            "label": ["a", "b"] * 4,
        }
    )

    expected_train, expected_test = split_by_region(samples, original)
    actual_train, actual_test = split_by_region(samples, stripped)
    np.testing.assert_equal((len(actual_train), len(actual_test)), (6, 2))
    pd.testing.assert_frame_equal(
        actual_train, expected_train, check_exact=True
    )
    pd.testing.assert_frame_equal(actual_test, expected_test, check_exact=True)


def test_parquet_preserves_nullable_large_ids_and_split_membership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Split both regions after dropping the null source ID."""
    monkeypatch.setattr(
        "datapreparation.utils.spatialsplit.REGION_CACHE_DIR",
        tmp_path / "cache",
    )
    path = tmp_path / "regions.parquet"
    geopandas.GeoDataFrame(
        {
            "region": pd.Series(
                [9007199254740993, None, 9007199254740995], dtype="Int64"
            )
        },
        geometry=[shapely.box(left, 0, left + 2, 1) for left in (0, 2, 4)],
        crs="EPSG:4326",
    ).to_parquet(path, index=False)
    frame = pd.DataFrame(
        {"lon": [0.2, 1.2, 2.2, 3.2, 4.2, 5.2], "lat": 0.2, "label": "a"}
    )
    train, test = split_by_region(frame, path, test_size=0.5)
    np.testing.assert_equal((len(train), len(test)), (2, 2))
    np.testing.assert_equal(set(train.index).union(test.index), {0, 1, 4, 5})
    for subset in (train, test):
        np.testing.assert_equal(len(subset.loc[subset["lon"] < 2]), 1)
        np.testing.assert_equal(len(subset.loc[subset["lon"] > 4]), 1)
    np.testing.assert_equal(
        bool(set(train["grid_id"]).isdisjoint(test["grid_id"])), True
    )


def test_parquet_requires_explicit_crs_instead_of_default_crs84(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject source geometry metadata missing an explicit CRS."""
    monkeypatch.setattr(
        "datapreparation.utils.spatialsplit.REGION_CACHE_DIR",
        tmp_path / "cache",
    )
    path = tmp_path / "implicit-crs.parquet"
    geopandas.GeoDataFrame(
        {"region": ["A"]},
        geometry=[shapely.box(0, 0, 1, 1)],
        crs="EPSG:4326",
    ).to_parquet(path, index=False)
    table = pq.read_table(path)
    metadata = dict(table.schema.metadata)
    geo = json.loads(metadata[b"geo"])
    del geo["columns"][geo["primary_column"]]["crs"]
    metadata[b"geo"] = json.dumps(geo).encode()
    pq.write_table(table.replace_schema_metadata(metadata), path)
    with pytest.raises(ValueError, match="explicit CRS"):
        split_by_region(_samples(), path)


@pytest.mark.parametrize(
    ("target", "extra_column", "expected_cache"),
    [(None, False, False), (3035, False, True), (None, True, True)],
)
def test_canonical_parquet_skips_only_redundant_projected_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    target: int | None,
    extra_column: bool,
    expected_cache: bool,
) -> None:
    """Compare canonical data with a source requiring projection."""
    cache = tmp_path / "cache"
    monkeypatch.setattr(
        "datapreparation.utils.spatialsplit.REGION_CACHE_DIR", cache
    )
    path = tmp_path / "regions.parquet"
    fields = {"region": ["A"]}
    if extra_column:
        fields["unused"] = ["retained in original input"]
    geopandas.GeoDataFrame(
        fields, geometry=[shapely.box(0, 0, 3, 1)], crs="EPSG:4326"
    ).to_parquet(path, index=False)

    samples = _samples()
    grid_size = 1 if target is None else 25_000
    train, test = split_by_region(
        samples, path, crs=target, grid_size=grid_size
    )
    repeated_train, repeated_test = split_by_region(
        samples, path, crs=target, grid_size=grid_size
    )
    np.testing.assert_equal((len(train), len(test)), (2, 1))
    np.testing.assert_equal(set(train.index).union(test.index), {0, 1, 2})
    pd.testing.assert_frame_equal(train, repeated_train, check_exact=True)
    pd.testing.assert_frame_equal(test, repeated_test, check_exact=True)
    np.testing.assert_equal(
        bool(list(cache.glob("*.parquet"))), expected_cache
    )
