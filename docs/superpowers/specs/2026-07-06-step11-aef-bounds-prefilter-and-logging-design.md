# Step11 AEF Bounds Prefilter And Logging Design

## Context

`datapreparation/step11_extract_from_AEF.py` currently extracts AEF raster values by opening each yearly GeoTIFF and transforming all yearly Step4 points from WGS84 (`EPSG:4326`) into the raster CRS before checking raster bounds.

This fails for projected AEF tiles such as UTM zone rasters. For example, an `EPSG:32630` tile only accepts coordinates in its projection domain, while the Step4 yearly point file contains global points. Transforming all global points first can raise GDAL/PROJ errors such as:

`Reprojection failed, err = 2050`

The intended behavior is to use the raster extent to find candidate points before doing raster-CRS reprojection.

The same change should also make Step11 logging reliably visible in both stderr and the configured log file during long runs. The default log file remains:

`sync/step10_AEF_download/step11_extract_from_AEF.log`

## Goals

- Avoid transforming all yearly points into each raster CRS.
- Avoid skipping valid AEF tiles merely because unrelated global points are outside the tile projection domain.
- Keep the existing Step11 output schema and yearly processing contract unchanged.
- Keep the existing one-raster-at-a-time extraction and temporary part parquet workflow unchanged.
- Ensure Step11 logs are written to both terminal and log file when running through `main()` or calling `process_year()` directly.
- Ensure log file updates are flushed promptly during long runs.

## Non-Goals

- Do not add parallel processing.
- Do not add resumable checkpointing.
- Do not add a persistent spatial index.
- Do not switch to VRT-based extraction.
- Do not add diagnostic columns to Step11 outputs.
- Do not add per-raster candidate-count info logs by default.

## Chosen Approach

For each raster, compute a WGS84 bounding box from the raster bounds, use that box to prefilter WGS84 Step4 points, then transform only those candidate points into the raster CRS.

This is the smallest change that fixes the current projection-domain failure. It also reduces unnecessary coordinate transforms while keeping the existing final spatial checks in raster CRS.

Alternatives considered:

- Prebuilding a spatial index for all points or AEF tiles would improve repeated lookup performance, but adds more state and complexity than needed for this fix.
- Using VRT or GDAL CLI extraction would expand the change and reintroduce known AEF/GDAL compatibility concerns from the original Step11 design.
- Catching reprojection errors and skipping bad points after a failed full transform is less reliable because the failure can abort the entire transform operation before point-level results exist.

## Raster Candidate Flow

`extract_raster_points()` should keep the existing early raster checks:

1. Open raster with `rasterio`.
2. Require exactly 64 bands.
3. Require a non-missing raster CRS.
4. Validate raster bounds and affine transform.

After these checks, it should:

1. Convert raster bounds from `dataset.crs` to `EPSG:4326` with `rasterio.warp.transform_bounds`.
2. Use densification, for example `densify_pts=21`, so projected raster edges are represented more safely in WGS84.
3. Apply a small WGS84 buffer of `1e-9` degrees to the bounding box before filtering points.
4. Build a WGS84 candidate mask on `decimalLongitude` and `decimalLatitude`.
5. Support bounding boxes that cross the antimeridian:
   - if `lon_min <= lon_max`, use normal inclusive longitude bounds;
   - if `lon_min > lon_max`, use `longitude >= lon_min OR longitude <= lon_max`.
6. Use normal inclusive latitude bounds after applying the buffer.
7. Return an empty extraction frame immediately if no candidates remain.
8. Transform only candidate points from `EPSG:4326` into `dataset.crs`.
9. Keep the existing precise raster-CRS bounds check.
10. Keep the existing `rowcol()` pixel validation.
11. Keep the existing `dataset.sample()` pixel extraction.
12. Keep existing NoData conversion and all-empty-band row removal.

The WGS84 bounds prefilter is only a coarse filter. The raster-CRS bounds check and row/column validation remain the final spatial authority.

## Error Handling

If WGS84 bounds conversion fails for a raster, Step11 should log a warning and return an empty extraction frame for that raster. This matches the existing skip-one-raster behavior for bad band count, missing CRS, invalid geometry, open failures, and extraction errors.

Final output write failures and schema failures should keep raising as they do now.

## Logging

`setup_logging()` should configure both stderr and file logging as the canonical Step11 logging setup.

The file handler should flush after each emitted record so that the log file updates promptly during long runs.

`main()` should continue to call `setup_logging()`.

`process_year()` should also ensure logging is configured before it emits warnings or info messages. This covers direct use from notebooks, ad hoc scripts, or tests where users call `process_year()` without calling `main()`.

Repeated setup must not duplicate handlers. Existing cleanup behavior should be preserved or replaced with equivalent idempotent behavior.

## Configuration

Add one module-level constant near the other Step11 constants:

`RASTER_WGS84_BOUNDS_BUFFER = 1e-9`

This is intentionally tiny. It only protects the coarse WGS84 prefilter from floating-point boundary loss; precise inclusion is still decided after projection into the raster CRS.

No CLI arguments should be added.

## Tests

Add focused tests in `tests/test_step11_extract_from_AEF.py`:

- An `EPSG:32630` raster test with one point inside the tile and one point outside the projection domain or far outside the tile. The function should not raise a reprojection error and should return only the inside point.
- A test for antimeridian-aware WGS84 longitude masking, preferably through a small helper if the implementation exposes one.
- A test that direct `process_year()` usage creates and writes the configured log file without requiring an explicit prior `setup_logging()` call.

Preserve existing tests for:

- NoData conversion.
- All-empty-band row removal.
- Positive y pixel size / reversed bounds handling.
- Bad band count skip behavior.
- Yearly part writing and finalization.
- Bad raster skip-and-continue behavior.

Verification commands must run in the repository Conda environment:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py -q
conda run -n mapping2 python -m ruff check datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
```

## Acceptance Criteria

- The reported `EPSG:32630` reprojection-domain failure is avoided by filtering points in WGS84 before raster-CRS transformation.
- Valid points inside a projected raster are still extracted correctly.
- Points outside a raster do not appear in the output.
- Antimeridian-crossing WGS84 bounds do not silently exclude valid longitudes.
- Step11 logs appear in both terminal output and `sync/step10_AEF_download/step11_extract_from_AEF.log`.
- Direct `process_year()` calls produce file logs without requiring users to call `setup_logging()` manually.
- Existing Step11 output columns and final deduplication behavior remain unchanged.
