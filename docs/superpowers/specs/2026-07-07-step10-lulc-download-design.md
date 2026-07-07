# Design: Add LULC AWS Download Manifest to Step10

**Date:** 2026-07-07  
**Scope:** `datapreparation/step10_AEF_estimate.py`, `datapreparation/step11_extract_from_AEF.py`, and focused tests

---

## Background

`step10_AEF_estimate.py` currently uses an AEF annual index, a configured year, and a
configured WGS84 bounding box to select AEF tiles, remove mostly ocean tiles using a
Natural Earth land mask, write an AEF `s5cmd` download file, and estimate the selected
download size.

The project also needs Esri / Impact Observatory / Microsoft 10m Annual LULC data for
the same year and spatial range. The LULC AWS dataset is exposed through the public
bucket `io-10m-annual-lulc` and through the Impact Observatory STAC endpoint. STAC items
include supercell geometry, year metadata, and the GeoTIFF asset URL, so STAC is the
primary source for selecting LULC download paths.

---

## Goal

Extend Step10 so one run produces both:

- the existing AEF download manifest, now targeting `LargeImages/AEF`;
- a new LULC download manifest targeting `LargeImages/LULC`.

Both manifests must use the same `YEAR`, bbox, and `MIN_LAND_FRACTION` logic. The script
must estimate download size for both datasets before the user runs the generated
`s5cmd` files.

---

## Configuration

Add or update module-level constants in `step10_AEF_estimate.py`:

| Constant | Value / purpose |
|---|---|
| `LARGE_IMAGES_DIR` | `Path("LargeImages")` |
| `OUT_DIR` | `LARGE_IMAGES_DIR / "AEF"` |
| `LULC_OUT_DIR` | `LARGE_IMAGES_DIR / "LULC"` |
| `DOWNLOAD_CMDS` | `Path("datapreparation/step10_AEF_download.s5cmd")` |
| `LULC_DOWNLOAD_CMDS` | `Path("datapreparation/step10_LULC_download.s5cmd")` |
| `LULC_STAC_COLLECTION_URL` | `https://api.impactobservatory.com/stac-aws/collections/io-10m-annual-lulc` |
| `LULC_STAC_ITEMS_URL` | `LULC_STAC_COLLECTION_URL + "/items"` |
| `LULC_S3_ROOT` | `s3://io-10m-annual-lulc/` |

Synchronize `datapreparation/step11_extract_from_AEF.py` so its default `AEF_DIR`
becomes `LargeImages/AEF/v1/annual`, and update its top Chinese comment block to match.

---

## Data Flow

`main()` keeps the existing AEF sequence and appends the LULC sequence:

1. Ensure the local AEF index exists.
2. Build the configured bbox and `bbox_gdf`.
3. Read the AEF index, normalize CRS to EPSG:4326, filter by `YEAR`, and intersect with bbox.
4. Read Natural Earth land polygons and clip them to the bbox.
5. Compute land fraction for selected AEF tiles and keep tiles with
   `land_fraction >= MIN_LAND_FRACTION`.
6. Write AEF `.tiff` and `.vrt` download commands to `datapreparation/step10_AEF_download.s5cmd`.
   Destinations are under `LargeImages/AEF`.
7. Estimate AEF download size with the existing batched `s5cmd ls` strategy.
8. Read LULC STAC collection metadata and log the described availability range.
9. Query LULC STAC items with the same `YEAR` and bbox, following pagination.
10. Convert returned STAC features into a GeoDataFrame with `supercell_id`, `year`, `s3_uri`,
    and geometry.
11. Reuse the same land-fraction function used for AEF tiles.
12. Write LULC `.tif` download commands to `datapreparation/step10_LULC_download.s5cmd`.
    Destinations are flat under `LargeImages/LULC`, for example
    `LargeImages/LULC/37W_2024.tif`.
13. Estimate LULC download size with the same batched `s5cmd ls` helper.
14. Log separate object counts, estimated sizes, and download commands for AEF and LULC.

---

## Components

### Shared tile filtering

Extract the land-fraction filtering into a reusable helper that accepts:

- a GeoDataFrame of candidate tiles in EPSG:4326;
- the URI/path column name;
- `bbox_gdf`;
- `land_in_bbox`;
- `MIN_LAND_FRACTION`.

The helper returns the selected tile rows joined with `tile_bbox_km2`, `land_km2`,
`land_fraction`, and `sea_fraction`. This keeps AEF and LULC selection behavior aligned.

### Manifest writing

Keep AEF-specific URI expansion in `build_download_uris()` because AEF needs both
`.tiff`/`.tif` and matching `.vrt` paths.

Add a generic manifest writer that accepts:

- file URIs;
- destination root;
- output `.s5cmd` path;
- a function or prefix rule for deriving each relative destination path.

AEF preserves paths relative to `tge-labs/aef/`. LULC writes only the object filename
under `LargeImages/LULC`.

### LULC STAC client

Use `requests`, already present in `environment.yml`. The STAC item request uses:

```text
bbox=MIN_LON,MIN_LAT,MAX_LON,MAX_LAT
datetime=<YEAR>-01-01T00:00:00Z/<YEAR>-12-31T23:59:59Z
limit=200
```

Pagination follows links with `rel == "next"` until none remain.

Convert `assets.supercell.href` from HTTPS to S3:

```text
https://io-10m-annual-lulc.s3.us-west-2.amazonaws.com/37W_2024.tif
```

becomes:

```text
s3://io-10m-annual-lulc/37W_2024.tif
```

Only `.tif` files are downloaded for LULC. No `.vrt` paths are generated for LULC.

---

## Error Handling

The script should fail clearly when LULC metadata or item retrieval is not trustworthy.
Failing the whole Step10 run is preferred over silently producing only the AEF manifest.

Raise an exception with `YEAR`, bbox, and endpoint context when:

- STAC collection or item requests fail;
- the response is not valid JSON;
- no LULC items are returned for the requested `YEAR` and bbox;
- a feature lacks geometry, item id, or `assets.supercell.href`;
- the asset href cannot be converted to the expected `s3://io-10m-annual-lulc/...` URI.

Do not hard-code valid LULC years. Use STAC collection metadata for logging and use an
empty item result as the operational failure condition.

---

## Outputs

Generated files:

| File | Purpose |
|---|---|
| `datapreparation/step10_AEF_download.s5cmd` | AEF `.tiff` and `.vrt` download commands |
| `datapreparation/step10_LULC_download.s5cmd` | LULC `.tif` download commands |

Download destinations:

| Dataset | Destination |
|---|---|
| AEF | `LargeImages/AEF/v1/annual/...` |
| LULC | `LargeImages/LULC/<supercell>_<year>.tif` |

No extra LULC CSV, parquet, or manifest table is required.

---

## Tests

Focused tests should avoid network access and avoid running real `s5cmd`.

Update or add tests in `tests/test_step10_AEF_estimate.py`:

- AEF manifest destinations use `LargeImages/AEF`.
- LULC STAC feature parsing converts a representative HTTPS asset href to the expected
  S3 URI.
- `main()` can generate both AEF and LULC URI sets when STAC requests and size estimates
  are mocked.
- LULC manifest writing emits only `.tif` commands and uses flat destinations under
  `LargeImages/LULC`.

Update `datapreparation/step11_extract_from_AEF.py` expectations only if tests assert
the default `AEF_DIR`. Existing monkeypatched tests should continue to work.

Verification commands:

```bash
conda run -n mapping2 python -m pytest tests/test_step10_AEF_estimate.py tests/test_step11_extract_from_AEF.py
conda run -n mapping2 python -m ruff check datapreparation/step10_AEF_estimate.py datapreparation/step11_extract_from_AEF.py tests/test_step10_AEF_estimate.py tests/test_step11_extract_from_AEF.py
```

---

## Acceptance Criteria

- Running `step10_AEF_estimate.py` generates both AEF and LULC `s5cmd` files by default.
- AEF downloads target `LargeImages/AEF`, and Step11 defaults to
  `LargeImages/AEF/v1/annual`.
- LULC downloads target `LargeImages/LULC` with flat `<supercell>_<year>.tif` filenames.
- AEF and LULC use the same `YEAR`, bbox, Natural Earth land mask, and
  `MIN_LAND_FRACTION` threshold.
- LULC paths come from Impact Observatory STAC items and are converted to S3 URIs for
  `s5cmd`.
- LULC generates only `.tif` download commands, not `.vrt` commands.
- The script estimates and logs download size separately for AEF and LULC.
- No LULC CSV/parquet sidecar is produced.
- Focused pytest and ruff checks pass under `conda run -n mapping2`.
