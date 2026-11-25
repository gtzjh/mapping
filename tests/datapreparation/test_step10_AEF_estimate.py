"""Check AEF and LULC download manifest estimation."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import Mock

import geopandas as gpd
import pytest
from shapely.geometry import box
from shapely.geometry import mapping

from datapreparation import step10_estimate_AEF_LULC as step10


class FakeResponse:
    """Provide a response with a payload and optional error."""

    def __init__(
        self, payload: object, status_error: Exception | None = None
    ) -> None:
        """Store the JSON payload and optional HTTP failure."""
        self.payload = payload
        self.status_error = status_error

    def raise_for_status(self) -> None:
        """Raise the stored HTTP error, when present."""
        if self.status_error is not None:
            raise self.status_error

    def json(self) -> object:
        """Return the stored response payload."""
        return self.payload


def lulc_feature(
    item_id: str = "30T-2024",
    href: str = "https://io-10m-annual-lulc.s3.us-west-2.amazonaws.com/30T_2024.tif",
) -> dict[str, object]:
    """Build a LULC STAC feature with a single raster asset."""
    return {
        "type": "Feature",
        "id": item_id,
        "properties": {"year": 2024},
        "geometry": mapping(box(-4.4, 39.1, -3.8, 39.8)),
        "assets": {"supercell": {"href": href}},
    }


def test_aef_manifest_destinations_use_large_images(tmp_path: Path) -> None:
    """Verify AEF manifest paths use the LargeImages directory."""
    commands_path = tmp_path / "aef_download.s5cmd"
    uri = step10.S3_ROOT + "v1/annual/2024/30N/tile-a.tiff"

    step10.write_download_commands(
        [uri],
        step10.OUT_DIR,
        commands_path,
        step10.aef_destination_path,
    )

    assert (
        commands_path.read_text()
        == f'cp "{uri}" "LargeImages/AEF/v1/annual/2024/30N/tile-a.tiff"\n'
    )


def test_lulc_feature_parsing_uses_asset_href_basename_not_item_id() -> None:
    """Verify LULC filenames come from asset URLs, not item IDs."""
    parsed = step10.parse_lulc_stac_features(
        [
            lulc_feature(),
            lulc_feature(
                item_id="strange-item",
                href=(
                    "https://io-10m-annual-lulc.s3.us-west-2.amazonaws.com/31U_2024.tif"
                ),
            ),
        ],
        year=2024,
        bbox_bounds=(-10.0, 35.0, 40.0, 70.0),
    )

    assert parsed["supercell_id"].tolist() == ["30T", "31U"]
    assert parsed["filename"].tolist() == ["30T_2024.tif", "31U_2024.tif"]
    assert parsed["s3_uri"].tolist() == [
        "s3://io-10m-annual-lulc/30T_2024.tif",
        "s3://io-10m-annual-lulc/31U_2024.tif",
    ]


def test_lulc_manifest_writes_flat_tif_commands(tmp_path: Path) -> None:
    """Verify LULC manifest commands target flat TIFF paths."""
    commands_path = tmp_path / "lulc_download.s5cmd"
    uri = "s3://io-10m-annual-lulc/30T_2024.tif"

    step10.write_download_commands(
        [uri],
        step10.LULC_OUT_DIR,
        commands_path,
        step10.lulc_destination_path,
    )

    command_text = commands_path.read_text()
    assert command_text == f'cp "{uri}" "LargeImages/LULC/30T_2024.tif"\n'
    assert ".vrt" not in command_text


def test_fetch_lulc_items_follows_next_href_as_is_and_parser_deduplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Follow the next STAC link and deduplicate returned features."""
    next_url = "https://example.test/stac/collections/lulc/items?page=2"
    calls = []
    feature = lulc_feature()

    def fake_get(url: str, *, params=None, timeout: float | None = None):
        """Return paginated responses and record request arguments."""
        calls.append((url, params, timeout))
        if url == step10.LULC_STAC_ITEMS_URL:
            assert params["bbox"] == "-10.0,35.0,40.0,70.0"
            return FakeResponse(
                {
                    "features": [feature],
                    "links": [{"rel": "next", "href": next_url}],
                }
            )
        if url == next_url:
            return FakeResponse({"features": [feature], "links": []})
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(step10.requests, "get", fake_get)

    features = step10.fetch_lulc_stac_items(2024, (-10.0, 35.0, 40.0, 70.0))
    parsed = step10.parse_lulc_stac_features(
        features,
        year=2024,
        bbox_bounds=(-10.0, 35.0, 40.0, 70.0),
    )

    assert len(features) == 2
    assert len(calls) == 2
    assert calls[1] == (
        next_url,
        None,
        step10.LULC_STAC_REQUEST_TIMEOUT_SECONDS,
    )
    assert parsed["s3_uri"].tolist() == [
        "s3://io-10m-annual-lulc/30T_2024.tif"
    ]


def test_fetch_lulc_items_empty_result_raises_with_year_and_bbox(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify an empty STAC result reports its year and bounds."""
    monkeypatch.setattr(
        step10.requests,
        "get",
        Mock(return_value=FakeResponse({"features": [], "links": []})),
    )

    with pytest.raises(RuntimeError, match=r"2024.*-10\.0,35\.0,40\.0,70\.0"):
        step10.fetch_lulc_stac_items(2024, (-10.0, 35.0, 40.0, 70.0))


def test_lulc_collection_metadata_failure_logs_warning_and_continues(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Log a collection metadata request failure without raising."""
    monkeypatch.setattr(
        step10.requests,
        "get",
        Mock(side_effect=step10.requests.RequestException("temporary outage")),
    )

    with caplog.at_level(logging.WARNING, logger=step10.logger.name):
        result = step10.fetch_lulc_collection_metadata()

    assert result is None
    assert "LULC STAC collection metadata" in caplog.text


def test_lulc_collection_metadata_malformed_json_logs_without_raising(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Log incomplete collection metadata without raising."""
    with caplog.at_level(logging.INFO, logger=step10.logger.name):
        step10.log_lulc_collection_metadata([])
        step10.log_lulc_collection_metadata({"extent": None})

    assert "LULC STAC collection metadata" in caplog.text
    assert "unknown" in caplog.text


def test_main_generates_aef_and_lulc_uri_sets_for_all_configured_years(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AEF and LULC URIs are generated for each target year."""
    index = gpd.GeoDataFrame(
        {
            "path": [
                step10.S3_ROOT + "v1/annual/2023/30N/tile-a.tiff",
                step10.S3_ROOT + "v1/annual/2023/30N/tile-b.tiff",
                step10.S3_ROOT + "v1/annual/2024/30N/tile-a.tiff",
                step10.S3_ROOT + "v1/annual/2024/30N/tile-b.tiff",
            ],
            "year": [2023, 2023, 2024, 2024],
            "utm_zone": ["30N", "30N", "30N", "30N"],
        },
        geometry=[
            box(-4.4, 39.1, -3.8, 39.8),
            box(-3.7, 39.2, -3.1, 39.9),
            box(-4.4, 39.1, -3.8, 39.8),
            box(-3.7, 39.2, -3.1, 39.9),
        ],
        crs="EPSG:4326",
    )
    land = gpd.GeoDataFrame(
        geometry=[box(-5.0, 38.0, -2.0, 42.0)],
        crs="EPSG:4326",
    )
    captured: dict[object, list[str]] = {}

    def fake_write_download_commands(
        file_uris,
        _out_dir: Path,
        commands_path: Path,
        _destination_path,
    ) -> None:
        """Record the URIs for each commands path."""
        captured[commands_path] = list(file_uris)

    monkeypatch.setattr(step10, "YEARS", (2023, 2024))
    monkeypatch.setattr(step10, "ensure_index", lambda: None)
    monkeypatch.setattr(step10.gpd, "read_parquet", lambda _: index)
    monkeypatch.setattr(step10.gpd, "read_file", lambda _: land)
    monkeypatch.setattr(step10, "fetch_lulc_collection_metadata", lambda: None)
    monkeypatch.setattr(
        step10,
        "fetch_lulc_stac_items",
        lambda year, _bbox_bounds: [
            lulc_feature(
                item_id=f"30T-{year}",
                href=(
                    "https://io-10m-annual-lulc.s3.us-west-2.amazonaws.com/"
                    f"30T_{year}.tif"
                ),
            )
        ],
    )
    monkeypatch.setattr(
        step10, "write_download_commands", fake_write_download_commands
    )
    monkeypatch.setattr(
        step10,
        "estimate_size_with_s5cmd",
        lambda uris: (len(uris), 0),
    )

    step10.main()

    assert captured[step10.DOWNLOAD_CMDS] == [
        step10.S3_ROOT + "v1/annual/2023/30N/tile-a.tiff",
        step10.S3_ROOT + "v1/annual/2023/30N/tile-a.vrt",
        step10.S3_ROOT + "v1/annual/2023/30N/tile-b.tiff",
        step10.S3_ROOT + "v1/annual/2023/30N/tile-b.vrt",
        step10.S3_ROOT + "v1/annual/2024/30N/tile-a.tiff",
        step10.S3_ROOT + "v1/annual/2024/30N/tile-a.vrt",
        step10.S3_ROOT + "v1/annual/2024/30N/tile-b.tiff",
        step10.S3_ROOT + "v1/annual/2024/30N/tile-b.vrt",
    ]
    assert captured[step10.LULC_DOWNLOAD_CMDS] == [
        "s3://io-10m-annual-lulc/30T_2023.tif",
        "s3://io-10m-annual-lulc/30T_2024.tif",
    ]
