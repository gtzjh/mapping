# Step10 LULC Download Manifest Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend `datapreparation/step10_AEF_estimate.py` so one run writes both AEF and LULC `s5cmd` manifests under `LargeImages/`, and synchronize Step11's default AEF input path.

**Architecture:** Keep Step10 as one independent preprocessing script, but split its current inline `main()` into shared setup plus AEF and LULC pipeline helpers. AEF keeps its index-driven URI expansion, while LULC uses a small `requests` STAC client, parses `assets.supercell.href` basenames into S3 URIs, applies the shared land-fraction calculation, and writes a flat manifest.

**Tech Stack:** Python, GeoPandas/Shapely, `requests`, `s5cmd`, pytest, Ruff, Conda environment `mapping2`.

---

## File Structure

- Modify `datapreparation/step10_AEF_estimate.py`: constants, top Chinese comment, shared land-fraction helper, generic manifest writer, AEF pipeline, LULC STAC client/parser/pipeline, `main()` orchestration.
- Modify `datapreparation/step11_extract_from_AEF.py`: top Chinese comment and `AEF_DIR = Path("LargeImages/AEF/v1/annual")`.
- Modify `tests/test_step10_AEF_estimate.py`: focused tests for AEF `LargeImages` output, LULC href parsing, flat LULC manifest, pagination/deduplication, empty item failure, non-fatal collection metadata failure, and `main()` orchestration.
- Modify `tests/test_step11_extract_from_AEF.py`: assert the default Step11 AEF directory matches `LargeImages/AEF/v1/annual`.

## Task 1: Add Step10 Tests First

**Files:**
- Modify: `tests/test_step10_AEF_estimate.py`

- [ ] **Step 1: Replace the single Step10 test with focused failing tests**

Add helpers and tests with this shape:

```python
from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import box, mapping

from datapreparation import step10_AEF_estimate as step10


class FakeResponse:
    def __init__(self, payload, status_error: Exception | None = None) -> None:
        self.payload = payload
        self.status_error = status_error

    def raise_for_status(self) -> None:
        if self.status_error is not None:
            raise self.status_error

    def json(self):
        return self.payload


def lulc_feature(item_id: str = "30T-2024", href: str = "https://io-10m-annual-lulc.s3.us-west-2.amazonaws.com/30T_2024.tif") -> dict[str, object]:
    return {
        "type": "Feature",
        "id": item_id,
        "properties": {"year": 2024},
        "geometry": mapping(box(-4.4, 39.1, -3.8, 39.8)),
        "assets": {"supercell": {"href": href}},
    }
```

Add these tests:

```python
def test_aef_manifest_destinations_use_large_images(tmp_path) -> None:
    commands_path = tmp_path / "aef.s5cmd"
    uri = step10.S3_ROOT + "v1/annual/2024/30N/tile-a.tiff"

    step10.write_download_commands(
        [uri],
        step10.OUT_DIR,
        commands_path,
        step10.aef_destination_path,
    )

    assert commands_path.read_text() == (
        f'cp "{uri}" "LargeImages/AEF/v1/annual/2024/30N/tile-a.tiff"\n'
    )


def test_lulc_feature_parsing_uses_asset_href_basename_not_item_id() -> None:
    result = step10.parse_lulc_stac_features(
        [lulc_feature()],
        year=2024,
        bbox_bounds=(-10.0, 35.0, 40.0, 70.0),
    )

    assert result["supercell_id"].tolist() == ["30T"]
    assert result["filename"].tolist() == ["30T_2024.tif"]
    assert result["s3_uri"].tolist() == [
        "s3://io-10m-annual-lulc/30T_2024.tif",
    ]


def test_lulc_manifest_writes_flat_tif_commands(tmp_path) -> None:
    commands_path = tmp_path / "lulc.s5cmd"
    uri = "s3://io-10m-annual-lulc/30T_2024.tif"

    step10.write_download_commands(
        [uri],
        step10.LULC_OUT_DIR,
        commands_path,
        step10.lulc_destination_path,
    )

    assert commands_path.read_text() == (
        f'cp "{uri}" "LargeImages/LULC/30T_2024.tif"\n'
    )
    assert ".vrt" not in commands_path.read_text()
```

Add pagination, empty items, collection warning, and orchestration tests:

```python
def test_fetch_lulc_items_follows_next_href_as_is_and_parser_deduplicates(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    first_url = step10.LULC_STAC_ITEMS_URL
    next_url = "https://example.test/next?page=token&bbox=kept"

    def fake_get(url, *, params=None, timeout=None):
        calls.append((url, params, timeout))
        if url == first_url:
            return FakeResponse({"features": [lulc_feature()], "links": [{"rel": "next", "href": next_url}]})
        return FakeResponse({"features": [lulc_feature()], "links": []})

    monkeypatch.setattr(step10.requests, "get", fake_get)

    features = step10.fetch_lulc_stac_items(2024, (-10.0, 35.0, 40.0, 70.0))
    parsed = step10.parse_lulc_stac_features(features, 2024, (-10.0, 35.0, 40.0, 70.0))

    assert calls[0][0] == first_url
    assert calls[0][1]["bbox"] == "-10.0,35.0,40.0,70.0"
    assert calls[1] == (next_url, None, step10.LULC_STAC_REQUEST_TIMEOUT_SECONDS)
    assert len(features) == 2
    assert parsed["s3_uri"].tolist() == ["s3://io-10m-annual-lulc/30T_2024.tif"]


def test_fetch_lulc_items_empty_result_raises_with_year_and_bbox(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        step10.requests,
        "get",
        lambda *args, **kwargs: FakeResponse({"features": [], "links": []}),
    )

    with pytest.raises(RuntimeError, match="No LULC STAC items.*2024.*-10.0,35.0,40.0,70.0"):
        step10.fetch_lulc_stac_items(2024, (-10.0, 35.0, 40.0, 70.0))


def test_lulc_collection_metadata_failure_logs_warning_and_continues(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    def fake_get(*args, **kwargs):
        raise step10.requests.RequestException("temporary outage")

    monkeypatch.setattr(step10.requests, "get", fake_get)

    with caplog.at_level(logging.WARNING, logger=step10.LOGGER.name):
        result = step10.fetch_lulc_collection_metadata()

    assert result is None
    assert "LULC STAC collection metadata" in caplog.text


def test_main_generates_aef_and_lulc_uri_sets_when_external_calls_are_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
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
    land = gpd.GeoDataFrame(geometry=[box(-5.0, 38.0, -2.0, 42.0)], crs="EPSG:4326")
    captured = {}

    def fake_write(file_uris, destination_root, commands_path, destination_path_for_uri):
        captured[commands_path] = list(file_uris)

    monkeypatch.setattr(step10, "ensure_index", lambda: None)
    monkeypatch.setattr(step10.gpd, "read_parquet", lambda _: index)
    monkeypatch.setattr(step10.gpd, "read_file", lambda _: land)
    monkeypatch.setattr(step10, "fetch_lulc_collection_metadata", lambda: None)
    monkeypatch.setattr(
        step10,
        "fetch_lulc_stac_items",
        lambda year, bbox_bounds: [lulc_feature()],
    )
    monkeypatch.setattr(step10, "write_download_commands", fake_write)
    monkeypatch.setattr(step10, "estimate_size_with_s5cmd", lambda uris: (len(uris), 0))

    step10.main()

    assert captured[step10.DOWNLOAD_CMDS] == [
        step10.S3_ROOT + "v1/annual/2024/30N/tile-a.tiff",
        step10.S3_ROOT + "v1/annual/2024/30N/tile-a.vrt",
        step10.S3_ROOT + "v1/annual/2024/30N/tile-b.tiff",
        step10.S3_ROOT + "v1/annual/2024/30N/tile-b.vrt",
    ]
    assert captured[step10.LULC_DOWNLOAD_CMDS] == [
        "s3://io-10m-annual-lulc/30T_2024.tif",
    ]
```

- [ ] **Step 2: Run Step10 tests and confirm RED**

Run:

```bash
conda run -n mapping2 python -m pytest tests/test_step10_AEF_estimate.py -q
```

Expected: FAIL because `aef_destination_path`, `LULC_OUT_DIR`, `parse_lulc_stac_features`, `fetch_lulc_stac_items`, and the new `write_download_commands` signature are not implemented yet.

## Task 2: Implement Step10 Constants, Manifest Writer, and LULC STAC Helpers

**Files:**
- Modify: `datapreparation/step10_AEF_estimate.py`

- [ ] **Step 1: Update imports and module-level configuration**

Add imports:

```python
from datetime import datetime, timezone
from urllib.parse import unquote, urlparse

import requests
from shapely.geometry import box, shape
```

Replace `MIN_LAND_FRACTION` and path constants with:

```python
LARGE_IMAGES_DIR = Path("LargeImages")
OUT_DIR = LARGE_IMAGES_DIR / "AEF"
LULC_OUT_DIR = LARGE_IMAGES_DIR / "LULC"
AEF_MIN_LAND_FRACTION = 0.20
LULC_MIN_LAND_FRACTION = 0.0
DOWNLOAD_CMDS = Path("datapreparation/step10_AEF_download.s5cmd")
LULC_DOWNLOAD_CMDS = Path("datapreparation/step10_LULC_download.s5cmd")
LULC_STAC_COLLECTION_URL = "https://api.impactobservatory.com/stac-aws/collections/io-10m-annual-lulc"
LULC_STAC_ITEMS_URL = LULC_STAC_COLLECTION_URL + "/items"
LULC_S3_ROOT = "s3://io-10m-annual-lulc/"
LULC_STAC_ASSET_KEY = "supercell"
LULC_STAC_ITEMS_LIMIT = 200
LULC_STAC_REQUEST_TIMEOUT_SECONDS = 30
LULC_STAC_DATETIME_TEMPLATE = "{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z"
```

- [ ] **Step 2: Implement destination helpers and generic manifest writer**

Add:

```python
def aef_destination_path(uri, destination_root):
    if "tge-labs/aef/" not in uri:
        raise ValueError(f"AEF URI does not contain expected prefix: {uri}")
    rel = uri.split("tge-labs/aef/", 1)[1]
    return destination_root / rel


def lulc_destination_path(uri, destination_root):
    if not uri.startswith(LULC_S3_ROOT):
        raise ValueError(f"LULC URI must start with {LULC_S3_ROOT}: {uri}")
    filename = uri.rsplit("/", 1)[-1]
    if not filename.endswith(".tif"):
        raise ValueError(f"LULC download must be a .tif object: {uri}")
    return destination_root / filename


def write_download_commands(file_uris, destination_root, commands_path, destination_path_for_uri):
    commands_path.parent.mkdir(parents=True, exist_ok=True)
    with commands_path.open("w", encoding="utf-8") as f:
        for uri in file_uris:
            dst = destination_path_for_uri(uri, destination_root)
            f.write(f'cp "{uri}" "{dst}"\n')
```

- [ ] **Step 3: Implement LULC STAC fetch and parse helpers**

Add:

```python
def format_bbox_for_stac(bbox_bounds):
    return ",".join(str(value) for value in bbox_bounds)


def fetch_lulc_collection_metadata():
    try:
        response = requests.get(
            LULC_STAC_COLLECTION_URL,
            timeout=LULC_STAC_REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError) as exc:
        LOGGER.warning("Unable to read LULC STAC collection metadata: %s", exc)
        return None


def find_next_href(payload):
    for link in payload.get("links", []):
        if link.get("rel") == "next" and link.get("href"):
            return link["href"]
    return None
```

Add item retrieval and parsing:

```python
def fetch_lulc_stac_items(year, bbox_bounds):
    bbox_text = format_bbox_for_stac(bbox_bounds)
    params = {
        "bbox": bbox_text,
        "datetime": LULC_STAC_DATETIME_TEMPLATE.format(year=year),
        "limit": LULC_STAC_ITEMS_LIMIT,
    }
    url = LULC_STAC_ITEMS_URL
    features = []
    while url is not None:
        try:
            response = requests.get(
                url,
                params=params,
                timeout=LULC_STAC_REQUEST_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise RuntimeError(
                f"Failed to fetch LULC STAC items for year={year}, "
                f"bbox={bbox_text}, endpoint={url}"
            ) from exc
        page_features = payload.get("features")
        if not isinstance(page_features, list):
            raise RuntimeError(
                f"Invalid LULC STAC item response for year={year}, "
                f"bbox={bbox_text}, endpoint={url}: missing features list"
            )
        features.extend(page_features)
        url = find_next_href(payload)
        params = None
    if not features:
        raise RuntimeError(
            f"No LULC STAC items returned for year={year}, "
            f"bbox={bbox_text}, endpoint={LULC_STAC_ITEMS_URL}"
        )
    return features


def lulc_asset_href_to_s3_uri(href):
    parsed = urlparse(href)
    filename = unquote(Path(parsed.path).name)
    if not filename or not filename.endswith(".tif"):
        raise ValueError(f"LULC asset href does not point to a .tif object: {href}")
    return LULC_S3_ROOT + filename, filename


def parse_lulc_stac_features(features, year, bbox_bounds):
    bbox_text = format_bbox_for_stac(bbox_bounds)
    records = []
    seen_s3_uris = set()
    for feature in features:
        item_id = feature.get("id")
        if not item_id:
            raise ValueError(f"LULC STAC feature is missing id for year={year}, bbox={bbox_text}")
        geometry = feature.get("geometry")
        if geometry is None:
            raise ValueError(f"LULC STAC feature {item_id} is missing geometry for year={year}, bbox={bbox_text}")
        href = feature.get("assets", {}).get(LULC_STAC_ASSET_KEY, {}).get("href")
        if not href:
            raise ValueError(f"LULC STAC feature {item_id} is missing assets.{LULC_STAC_ASSET_KEY}.href")
        s3_uri, filename = lulc_asset_href_to_s3_uri(href)
        if s3_uri in seen_s3_uris:
            continue
        seen_s3_uris.add(s3_uri)
        properties = feature.get("properties") or {}
        records.append(
            {
                "item_id": item_id,
                "supercell_id": str(item_id).rsplit("-", 1)[0],
                "year": properties.get("year", year),
                "s3_uri": s3_uri,
                "filename": filename,
                "geometry": shape(geometry),
            }
        )
    return gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:4326")
```

- [ ] **Step 4: Run Step10 tests and confirm helper tests go GREEN or reveal pipeline-only failures**

Run:

```bash
conda run -n mapping2 python -m pytest tests/test_step10_AEF_estimate.py -q
```

Expected: helper tests pass; orchestration may still fail until Task 3 extracts pipelines and updates `main()`.

## Task 3: Refactor Step10 Pipelines and Shared Land-Fraction Calculation

**Files:**
- Modify: `datapreparation/step10_AEF_estimate.py`
- Modify: `tests/test_step10_AEF_estimate.py` only if a test assertion needs to match a clearer public helper name

- [ ] **Step 1: Extract shared setup helpers**

Add:

```python
def normalize_to_epsg4326(gdf):
    if gdf.crs is None:
        return gdf.set_crs("EPSG:4326")
    return gdf.to_crs("EPSG:4326")


def build_target_bbox():
    bbox = box(MIN_LON, MIN_LAT, MAX_LON, MAX_LAT)
    bbox_gdf = gpd.GeoDataFrame(
        {"name": ["target_bbox"]},
        geometry=[bbox],
        crs="EPSG:4326",
    )
    return bbox, bbox_gdf


def read_land_in_bbox(bbox_gdf):
    land = gpd.read_file(LAND_URL).to_crs("EPSG:4326")
    land_in_bbox = gpd.overlay(
        land[["geometry"]],
        bbox_gdf[["geometry"]],
        how="intersection",
    )
    if land_in_bbox.empty:
        raise RuntimeError("bbox 内没有陆地，请检查经纬度范围。")
    return land_in_bbox
```

- [ ] **Step 2: Extract shared land-fraction helper**

Add:

```python
def add_land_fraction_columns(candidates, row_id_column, bbox_gdf, land_in_bbox):
    result = normalize_to_epsg4326(candidates).copy()
    if result.empty:
        for column in ("tile_bbox_km2", "land_km2", "land_fraction", "sea_fraction"):
            result[column] = []
        return result

    candidates_ea = result[[row_id_column, result.geometry.name]].to_crs("EPSG:6933")
    bbox_ea = bbox_gdf.to_crs("EPSG:6933")
    land_ea = land_in_bbox.to_crs("EPSG:6933")

    tile_bbox_intersection = gpd.overlay(
        candidates_ea,
        bbox_ea[["geometry"]],
        how="intersection",
    )
    tile_bbox_intersection["tile_bbox_km2"] = tile_bbox_intersection.geometry.area / 1e6
    tile_bbox_area = tile_bbox_intersection.groupby(row_id_column)["tile_bbox_km2"].sum()

    tile_land_intersection = gpd.overlay(
        candidates_ea,
        land_ea[["geometry"]],
        how="intersection",
    )
    tile_land_intersection["land_km2"] = tile_land_intersection.geometry.area / 1e6
    tile_land_area = tile_land_intersection.groupby(row_id_column)["land_km2"].sum()

    stats = tile_bbox_area.to_frame("tile_bbox_km2")
    stats["land_km2"] = tile_land_area
    stats["land_km2"] = stats["land_km2"].fillna(0.0)
    stats["land_fraction"] = stats["land_km2"] / stats["tile_bbox_km2"]
    stats["sea_fraction"] = 1.0 - stats["land_fraction"]
    stats = stats.reset_index()
    return result.merge(stats, on=row_id_column, how="left")
```

- [ ] **Step 3: Implement `run_aef_pipeline()`**

Add:

```python
def run_aef_pipeline(bbox, bbox_gdf, land_in_bbox):
    idx = gpd.read_parquet(INDEX_LOCAL)
    idx = normalize_to_epsg4326(idx)
    idx = idx[idx["year"] == YEAR].copy().reset_index(drop=True)
    idx["tile_row"] = idx.index
    if PATH_COLUMN not in idx.columns:
        raise ValueError(f"找不到路径字段 {PATH_COLUMN!r}。索引字段为: {list(idx.columns)}")

    idx_bbox = idx[idx.geometry.intersects(bbox)].copy()
    LOGGER.info("AEF tiles intersecting bbox: %s", len(idx_bbox))
    idx_with_stats = add_land_fraction_columns(idx_bbox, "tile_row", bbox_gdf, land_in_bbox)
    hits = idx_with_stats[idx_with_stats["land_fraction"] >= AEF_MIN_LAND_FRACTION].copy()

    if "utm_zone" in hits.columns:
        zones = sorted(map(str, hits["utm_zone"].unique()))
        LOGGER.info("Selected AEF UTM zones:\n  %s", " ".join(zones))

    download_uris = build_download_uris(hits[PATH_COLUMN])
    write_download_commands(download_uris, OUT_DIR, DOWNLOAD_CMDS, aef_destination_path)
    objects, total_bytes = estimate_size_with_s5cmd(download_uris)
    log_download_summary("AEF", download_uris, objects, total_bytes, DOWNLOAD_CMDS)
    return {
        "dataset": "AEF",
        "download_uris": download_uris,
        "objects": objects,
        "total_bytes": total_bytes,
        "commands_path": DOWNLOAD_CMDS,
    }
```

- [ ] **Step 4: Implement `run_lulc_pipeline()`**

Add:

```python
def log_lulc_collection_metadata(metadata):
    if metadata is None:
        return
    LOGGER.info(
        "LULC STAC collection metadata: stac_version=%s temporal_extent=%s",
        metadata.get("stac_version", "unknown"),
        metadata.get("extent", {}).get("temporal", {}).get("interval", "unknown"),
    )


def run_lulc_pipeline(bbox, bbox_gdf, land_in_bbox):
    metadata = fetch_lulc_collection_metadata()
    log_lulc_collection_metadata(metadata)
    bbox_bounds = bbox.bounds
    features = fetch_lulc_stac_items(YEAR, bbox_bounds)
    lulc_tiles = parse_lulc_stac_features(features, YEAR, bbox_bounds)
    lulc_tiles = lulc_tiles[lulc_tiles.geometry.intersects(bbox)].copy()
    lulc_tiles = lulc_tiles.reset_index(drop=True)
    lulc_tiles["tile_row"] = lulc_tiles.index
    lulc_with_stats = add_land_fraction_columns(lulc_tiles, "tile_row", bbox_gdf, land_in_bbox)
    hits = lulc_with_stats[lulc_with_stats["land_fraction"] > LULC_MIN_LAND_FRACTION].copy()
    if hits.empty:
        raise RuntimeError(
            f"No LULC STAC items remain after land filtering for year={YEAR}, "
            f"bbox={format_bbox_for_stac(bbox_bounds)}"
        )

    hits = hits.sort_values("s3_uri")
    download_uris = hits["s3_uri"].tolist()
    LOGGER.info("Selected LULC files:\n  %s", "\n  ".join(hits["filename"].tolist()))
    write_download_commands(download_uris, LULC_OUT_DIR, LULC_DOWNLOAD_CMDS, lulc_destination_path)
    objects, total_bytes = estimate_size_with_s5cmd(download_uris)
    log_download_summary("LULC", download_uris, objects, total_bytes, LULC_DOWNLOAD_CMDS)
    return {
        "dataset": "LULC",
        "download_uris": download_uris,
        "objects": objects,
        "total_bytes": total_bytes,
        "commands_path": LULC_DOWNLOAD_CMDS,
    }
```

- [ ] **Step 5: Simplify `main()`**

Replace the inline AEF workflow with:

```python
def log_download_summary(dataset_name, download_uris, objects, total_bytes, commands_path):
    LOGGER.info("%s download objects: %s", dataset_name, len(download_uris))
    LOGGER.info("%s wrote %s", dataset_name, commands_path)
    LOGGER.info(
        "%s estimated download size:\n  objects: %s\n  bytes:   %s\n  size:    %s",
        dataset_name,
        objects,
        total_bytes,
        human_size(total_bytes),
    )
    LOGGER.info("To download %s:\n  s5cmd --no-sign-request run %s", dataset_name, commands_path)


def main():
    LOGGER.info("Step10 run timestamp UTC: %s", datetime.now(timezone.utc).isoformat())
    LOGGER.info("Configured YEAR=%s bbox=%s", YEAR, format_bbox_for_stac((MIN_LON, MIN_LAT, MAX_LON, MAX_LAT)))
    ensure_index()
    bbox, bbox_gdf = build_target_bbox()
    land_in_bbox = read_land_in_bbox(bbox_gdf)
    run_aef_pipeline(bbox, bbox_gdf, land_in_bbox)
    run_lulc_pipeline(bbox, bbox_gdf, land_in_bbox)
```

- [ ] **Step 6: Run Step10 tests and confirm GREEN**

Run:

```bash
conda run -n mapping2 python -m pytest tests/test_step10_AEF_estimate.py -q
```

Expected: PASS.

## Task 4: Update Step10 and Step11 Documentation Blocks and Step11 Path

**Files:**
- Modify: `datapreparation/step10_AEF_estimate.py`
- Modify: `datapreparation/step11_extract_from_AEF.py`
- Modify: `tests/test_step11_extract_from_AEF.py`

- [ ] **Step 1: Update Step10 top Chinese comment**

Use a concise block that says Step10 now generates AEF and LULC manifests, AEF uses the index parquet and LULC uses Impact Observatory STAC, outputs are `datapreparation/step10_AEF_download.s5cmd` and `datapreparation/step10_LULC_download.s5cmd`, download roots are `LargeImages/AEF` and `LargeImages/LULC`, and thresholds are `AEF_MIN_LAND_FRACTION` and `LULC_MIN_LAND_FRACTION`.

- [ ] **Step 2: Update Step11 default path and comment**

Change:

```python
AEF_DIR = Path("AEF/v1/annual")
```

to:

```python
AEF_DIR = Path("LargeImages/AEF/v1/annual")
```

Update references in the Chinese comment from `AEF/v1/annual` to `LargeImages/AEF/v1/annual`.

- [ ] **Step 3: Add Step11 default path assertion**

In `test_constants_and_path_helpers_use_configured_paths()`, add:

```python
assert step11.AEF_DIR == Path("LargeImages/AEF/v1/annual")
```

- [ ] **Step 4: Run focused Step11 test**

Run:

```bash
conda run -n mapping2 python -m pytest tests/test_step11_extract_from_AEF.py::test_constants_and_path_helpers_use_configured_paths -q
```

Expected: PASS.

## Task 5: Full Verification and Python Completion Review

**Files:**
- Verify all changed Python files.

- [ ] **Step 1: Run focused pytest**

Run:

```bash
conda run -n mapping2 python -m pytest tests/test_step10_AEF_estimate.py tests/test_step11_extract_from_AEF.py
```

Expected: PASS.

- [ ] **Step 2: Run Ruff on changed Python files**

Run:

```bash
conda run -n mapping2 python -m ruff check datapreparation/step10_AEF_estimate.py datapreparation/step11_extract_from_AEF.py tests/test_step10_AEF_estimate.py tests/test_step11_extract_from_AEF.py
```

Expected: PASS.

- [ ] **Step 3: Completion review**

Review changed Python files against the local Python skill:

- Check imports are used and sorted by Ruff expectations.
- Check all configurable constants in `datapreparation/step10_AEF_estimate.py` are module-level uppercase constants.
- Check Step10 and Step11 Chinese comment blocks match the actual behavior.
- Check no tests or implementation touch unrelated Step6/GEE dirty files.
- Check LULC filenames and S3 URIs come from `assets.supercell.href` basename, never item id.
- Check `fetch_lulc_stac_items()` follows `next` hrefs as-is by setting `params = None` after the first request.

- [ ] **Step 4: Optional focused real AWS smoke check**

If network and `s5cmd` are available, this command can be used as a non-test smoke check:

```bash
conda run -n mapping2 s5cmd --no-sign-request ls s3://io-10m-annual-lulc/30T_2024.tif
```

Expected: exits 0 and prints an object size. This has already been verified manually in the design notes, so do not block completion if the command is slow or network-limited.
