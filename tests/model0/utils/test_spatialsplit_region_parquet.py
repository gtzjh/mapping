import json

import geopandas as gpd
import pandas as pd
import pyarrow.parquet as pq
import pytest
import shapely

from tests.model0.utils.test_spatialsplit import context_with
from tests.model0.utils.test_spatialsplit import settings
from tests.model0.utils.test_spatialsplit import split_with


def test_parquet_preserves_nullable_large_ids_and_split_membership(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "model0.utils.spatialsplit.REGION_CACHE_DIR", tmp_path / "cache"
    )
    path = tmp_path / "regions.parquet"
    gpd.GeoDataFrame(
        {
            "region": pd.Series(
                [9007199254740993, None, 9007199254740995], dtype="Int64"
            )
        },
        geometry=[shapely.box(left, 0, left + 2, 1) for left in (0, 2, 4)],
        crs="EPSG:4326",
    ).to_parquet(path, index=False)
    splitter = settings(1, region_path=path, region_col="region")
    assert context_with(splitter)[2].tolist() == [
        9007199254740993,
        9007199254740995,
    ]
    frame = pd.DataFrame(
        {"lon": [0.2, 1.2, 2.2, 3.2, 4.2, 5.2], "lat": [0.2] * 6}
    )
    train, test = split_with(
        splitter,
        frame,
        "lon",
        "lat",
        test_size=0.5,
        random_state=42,
        keep_grid_id=True,
    )
    assert len(train) == len(test) == 2
    assert set(train.index).union(test.index) == {0, 1, 4, 5}
    assert set(train.grid_id).isdisjoint(test.grid_id)


def test_parquet_requires_explicit_crs_instead_of_default_crs84(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "model0.utils.spatialsplit.REGION_CACHE_DIR", tmp_path / "cache"
    )
    path = tmp_path / "implicit-crs.parquet"
    gpd.GeoDataFrame(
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
    splitter = settings(1, region_path=path, region_col="region")
    with pytest.raises(ValueError, match="explicit CRS"):
        context_with(splitter)


@pytest.mark.parametrize(
    ("target", "extra_column", "expected_cache"),
    [(None, False, False), (3035, False, True), (None, True, True)],
)
def test_canonical_parquet_skips_only_redundant_projected_cache(
    tmp_path, monkeypatch, *, target, extra_column, expected_cache
):
    cache = tmp_path / "cache"
    monkeypatch.setattr("model0.utils.spatialsplit.REGION_CACHE_DIR", cache)
    path = tmp_path / "regions.parquet"
    fields = {"region": ["A"]}
    if extra_column:
        fields["unused"] = ["retained in original input"]
    gpd.GeoDataFrame(
        fields, geometry=[shapely.box(0, 0, 1, 1)], crs="EPSG:4326"
    ).to_parquet(path, index=False)
    first = settings(1, crs=target, region_path=path, region_col="region")
    second = settings(1, crs=target, region_path=path, region_col="region")
    assert context_with(first)[2].tolist() == ["A"]
    assert context_with(second)[2].tolist() == ["A"]
    assert bool(list(cache.glob("*.parquet"))) is expected_cache
