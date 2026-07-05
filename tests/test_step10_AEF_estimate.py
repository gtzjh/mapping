from __future__ import annotations

import geopandas as gpd
import pytest
from shapely.geometry import box

from datapreparation import step10_AEF_estimate as step10


def test_main_joins_selected_tile_stats_when_tile_row_is_index_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = gpd.GeoDataFrame(
        {
            "path": [
                step10.S3_ROOT + "v1/annual/2024/30N/tile-a.tiff",
                step10.S3_ROOT + "v1/annual/2024/30N/tile-b.tiff",
            ],
            "year": [step10.YEAR, step10.YEAR],
            "utm_zone": ["30N", "30N"],
        },
        geometry=[
            box(-4.4, 39.1, -3.8, 39.8),
            box(-3.7, 39.2, -3.1, 39.9),
        ],
        crs="EPSG:4326",
    )
    land = gpd.GeoDataFrame(
        geometry=[box(-5.0, 38.0, -2.0, 42.0)],
        crs="EPSG:4326",
    )
    captured_download_uris = []

    monkeypatch.setattr(step10, "ensure_index", lambda: None)
    monkeypatch.setattr(step10.gpd, "read_parquet", lambda _: index)
    monkeypatch.setattr(step10.gpd, "read_file", lambda _: land)
    monkeypatch.setattr(
        step10,
        "write_download_commands",
        lambda uris: captured_download_uris.extend(uris),
    )
    monkeypatch.setattr(
        step10,
        "estimate_size_with_s5cmd",
        lambda uris: (len(uris), 0),
    )

    step10.main()

    assert captured_download_uris == [
        step10.S3_ROOT + "v1/annual/2024/30N/tile-a.tiff",
        step10.S3_ROOT + "v1/annual/2024/30N/tile-a.vrt",
        step10.S3_ROOT + "v1/annual/2024/30N/tile-b.tiff",
        step10.S3_ROOT + "v1/annual/2024/30N/tile-b.vrt",
    ]
