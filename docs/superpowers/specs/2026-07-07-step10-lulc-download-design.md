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

One STAC naming detail must be preserved in implementation: item ids use a hyphen, for
example `30T-2024`, while the real object filename uses an underscore, for example
`30T_2024.tif`. LULC S3 URIs and destination filenames must therefore be derived from
the STAC asset href basename, not from the item id.

---

## Goal

Extend Step10 so one run produces both:

- the existing AEF download manifest, now targeting `LargeImages/AEF`;
- a new LULC download manifest targeting `LargeImages/LULC`.

Both manifests must use the same `YEAR`, bbox, and land-mask calculation. The script
must estimate download size for both datasets before the user runs the generated
`s5cmd` files.

AEF and LULC share the same land-mask calculation, but they use separate configurable
land-fraction thresholds because LULC supercells are much larger than AEF tiles. AEF
keeps the current `0.20` threshold. LULC defaults to retaining any supercell with
`land_fraction > 0.0` inside the bbox.

---

## Configuration

Add or update module-level constants in `step10_AEF_estimate.py`:

| Constant | Value / purpose |
|---|---|
| `LARGE_IMAGES_DIR` | `Path("LargeImages")` |
| `OUT_DIR` | `LARGE_IMAGES_DIR / "AEF"` |
| `LULC_OUT_DIR` | `LARGE_IMAGES_DIR / "LULC"` |
| `AEF_MIN_LAND_FRACTION` | `0.20`; AEF tile threshold, replacing the current generic `MIN_LAND_FRACTION` |
| `LULC_MIN_LAND_FRACTION` | `0.0`; retain LULC supercells where `land_fraction > LULC_MIN_LAND_FRACTION` |
| `DOWNLOAD_CMDS` | `Path("datapreparation/step10_AEF_download.s5cmd")` |
| `LULC_DOWNLOAD_CMDS` | `Path("datapreparation/step10_LULC_download.s5cmd")` |
| `LULC_STAC_COLLECTION_URL` | `https://api.impactobservatory.com/stac-aws/collections/io-10m-annual-lulc` |
| `LULC_STAC_ITEMS_URL` | `LULC_STAC_COLLECTION_URL + "/items"` |
| `LULC_S3_ROOT` | `s3://io-10m-annual-lulc/` |
| `LULC_STAC_ASSET_KEY` | `"supercell"` |
| `LULC_STAC_ITEMS_LIMIT` | `200` |
| `LULC_STAC_REQUEST_TIMEOUT_SECONDS` | `30`; request timeout for collection and item requests |
| `LULC_STAC_DATETIME_TEMPLATE` | `"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z"` |

Synchronize `datapreparation/step11_extract_from_AEF.py` so its default `AEF_DIR`
becomes `LargeImages/AEF/v1/annual`, and update its top Chinese comment block to match.

Also update the top Chinese comment block in `step10_AEF_estimate.py` after changing the
module. It must cover the new LULC purpose, STAC input, both output command files, the
`LargeImages/` download root, and the separate AEF/LULC land-fraction thresholds while
staying concise.

---

## Data Flow

`main()` keeps the existing AEF sequence and appends the LULC sequence:

1. Ensure the local AEF index exists.
2. Build the configured bbox and `bbox_gdf`.
3. Read the AEF index, normalize CRS to EPSG:4326, filter by `YEAR`, and intersect with bbox.
4. Read Natural Earth land polygons and clip them to the bbox.
5. Compute land fraction for selected AEF tiles and keep tiles with
   `land_fraction >= AEF_MIN_LAND_FRACTION`.
6. Write AEF `.tiff` and `.vrt` download commands to `datapreparation/step10_AEF_download.s5cmd`.
   Destinations are under `LargeImages/AEF`.
7. Estimate AEF download size with the existing batched `s5cmd ls` strategy.
8. Try to read LULC STAC collection metadata and log the described availability range.
   If this metadata request fails, log a warning and continue to item retrieval.
9. Query LULC STAC items with the same `YEAR` and bbox, following pagination.
10. Convert returned STAC features into a GeoDataFrame with `supercell_id`, `year`, `s3_uri`,
    `filename`, and geometry. `s3_uri` and `filename` are derived from the asset href basename.
11. Reuse the same land-fraction function used for AEF tiles.
    Keep LULC supercells with `land_fraction > LULC_MIN_LAND_FRACTION`.
12. Write LULC `.tif` download commands to `datapreparation/step10_LULC_download.s5cmd`.
    Destinations are flat under `LargeImages/LULC`, for example
    `LargeImages/LULC/37W_2024.tif`.
13. Estimate LULC download size with the same batched `s5cmd ls` helper.
14. Log separate object counts, estimated sizes, and download commands for AEF and LULC.

---

## Components

### Shared tile filtering

Extract the land-fraction calculation into a reusable helper that accepts:

- a GeoDataFrame of candidate tiles in EPSG:4326;
- the URI/path column name;
- `bbox_gdf`;
- `land_in_bbox`;

The helper returns candidate rows joined with `tile_bbox_km2`, `land_km2`,
`land_fraction`, and `sea_fraction`. The calculation is shared, but the caller applies
dataset-specific selection predicates: AEF keeps rows with
`land_fraction >= AEF_MIN_LAND_FRACTION`, while LULC keeps rows with
`land_fraction > LULC_MIN_LAND_FRACTION`.

### Pipeline functions

Avoid expanding `main()` into a long inline script. Split the workflow into small
pipeline functions:

- an AEF pipeline that reads the index, selects tiles, expands `.tiff`/`.vrt` URIs,
  writes the AEF manifest, estimates size, and returns summary information;
- a LULC pipeline that retrieves STAC items, selects supercells, writes the LULC manifest,
  estimates size, and returns summary information;
- a shared setup path in `main()` that builds the bbox, reads/clips Natural Earth land
  polygons, invokes both pipelines, and logs their summaries.

This keeps tests focused: STAC retrieval, manifest writing, size estimation, and the two
pipeline calls can be mocked independently.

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
datetime=LULC_STAC_DATETIME_TEMPLATE.format(year=YEAR)
limit=LULC_STAC_ITEMS_LIMIT
```

Pagination follows links with `rel == "next"` until none remain. The next link href is
requested as-is; do not rebuild query parameters for subsequent pages.

Convert `assets[LULC_STAC_ASSET_KEY].href` from HTTPS to S3 by taking the URL basename
and appending it to `LULC_S3_ROOT`:

```text
https://io-10m-annual-lulc.s3.us-west-2.amazonaws.com/37W_2024.tif
```

becomes:

```text
s3://io-10m-annual-lulc/37W_2024.tif
```

Do not derive the filename from the item id because ids use `37W-2024` while object
filenames use `37W_2024.tif`. Only `.tif` files are downloaded for LULC. No `.vrt` paths
are generated for LULC. Deduplicate returned items by S3 URI before writing commands.

---

## Error Handling

The script should fail clearly when LULC item retrieval is not trustworthy.
Failing the whole Step10 run is preferred over silently producing only the AEF manifest.

Raise an exception with `YEAR`, bbox, and endpoint context when:

- STAC item requests fail;
- an item response is not valid JSON;
- no LULC items are returned for the requested `YEAR` and bbox;
- a feature lacks geometry, item id, or `assets.supercell.href`;
- the asset href cannot be converted to the expected `s3://io-10m-annual-lulc/...` URI.

Collection metadata retrieval is non-critical because it is used only for logging. If the
collection request fails or is not valid JSON, log a warning and continue with item
retrieval. Do not hard-code valid LULC years. Use an empty item result as the operational
failure condition.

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

No extra LULC CSV, parquet, or manifest table is required. For reproducibility, logs
should record the run timestamp, STAC collection/items URLs, STAC collection
`stac_version` and description when available, requested `YEAR` and bbox, selected
LULC item count, and selected LULC S3 URIs or supercell filenames.

The existing downloaded AEF data under the old `AEF/` path does not need migration or
compatibility handling. Treat the `LargeImages/AEF` layout as the new default for a fresh
download.

Manual environment check on 2026-07-07: `conda run -n mapping2 s5cmd --no-sign-request ls
s3://io-10m-annual-lulc/30T_2024.tif` succeeded, so the existing `s5cmd ls` size-estimate
strategy is suitable for LULC.

---

## Tests

Focused tests should avoid network access and avoid running real `s5cmd`.

Update or add tests in `tests/test_step10_AEF_estimate.py`:

- AEF manifest destinations use `LargeImages/AEF`.
- LULC STAC feature parsing converts a representative HTTPS asset href to the expected
  S3 URI and filename. Include the `30T-2024` / `30T_2024.tif` case so implementation
  cannot accidentally derive filenames from item ids.
- `main()` can generate both AEF and LULC URI sets when STAC requests and size estimates
  are mocked.
- LULC manifest writing emits only `.tif` commands and uses flat destinations under
  `LargeImages/LULC`.
- STAC pagination merges multiple pages, follows `next` hrefs as-is, and deduplicates
  repeated S3 URIs.
- Empty LULC item results raise a clear exception with `YEAR` and bbox context.
- Collection metadata request failures log a warning but do not block item retrieval.

Update `datapreparation/step11_extract_from_AEF.py` expectations only if tests assert
the default `AEF_DIR`. Existing monkeypatched tests should continue to work.
Existing Step10 tests that monkeypatch `write_download_commands` or
`estimate_size_with_s5cmd` must be updated to the new generic writer/pipeline boundaries.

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
- AEF and LULC use the same `YEAR`, bbox, and Natural Earth land mask.
- AEF uses `land_fraction >= AEF_MIN_LAND_FRACTION == 0.20`.
- LULC uses `land_fraction > LULC_MIN_LAND_FRACTION == 0.0`.
- LULC paths come from Impact Observatory STAC items and are converted to S3 URIs for
  `s5cmd`.
- LULC S3 URIs and destination filenames are derived from the STAC asset href basename,
  not from item ids.
- LULC generates only `.tif` download commands, not `.vrt` commands.
- The script estimates and logs download size separately for AEF and LULC.
- No LULC CSV/parquet sidecar is produced.
- Step10 and Step11 top Chinese comment blocks are updated to match the new behavior.
- Focused pytest and ruff checks pass under `conda run -n mapping2`.
