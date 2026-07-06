# Step11 AEF Local VRT And Dequantization Design

## Context

`datapreparation/step11_extract_from_AEF.py` currently extracts AEF annual raster values from local `.tiff` files and writes `A00` through `A63` values directly into the yearly parquet output.

The AEF README states that AEF GeoTIFFs are bottom-up Cloud Optimized GeoTIFFs and should be read through the provided VRT files for normal raster access. It also states that the stored int8 values are quantized and should be converted back to floating-point AEF values with:

```python
de_quantized_values = ((values / 127.5) ** 2) * np.sign(values)
```

Source reference:

`https://source.coop/tge-labs/aef/README.md`

The current local AEF download layout already includes paired `.tiff` and `.vrt` files under:

`/mnt/d/AEF/v1/annual/<year>/...`

The local VRT files are downloaded from Source Cooperative and their `SourceDataset` entries point to `/vsis3/.../*.tiff`. The accepted requirement is stricter than simply opening those local VRT files: Step11 must not read remote VRT files or remote TIFF data. It should use local VRT files while forcing the VRT source dataset to the local paired TIFF.

This design builds on the existing Step11 behavior and the current uncommitted bounds-prefilter/logging work: one-raster-at-a-time processing, WGS84 candidate prefiltering, temporary part parquet files, final yearly merge, and deterministic deduplication by `id`.

## Accepted Requirements

- Enumerate local `.vrt` files instead of local `.tiff` files.
- Do not read remote VRT files.
- Do not read remote TIFF data through `/vsis3`.
- Assume each local `.vrt` has a paired local `.tiff`, and each local `.tiff` has a paired local `.vrt`; do not add extra missing-pair workflow.
- Preserve the final output columns:
  `id`, `year`, `decimalLatitude`, `decimalLongitude`, `A00` through `A63`.
- Preserve raw int8 AEF values only in temporary part parquet files.
- Write only dequantized floating-point AEF values in final yearly parquet outputs.
- Convert `-128` nodata to missing before dequantization; missing values remain missing.
- Do not add CLI arguments, parallel processing, checkpoint/resume logic, or diagnostic output columns.

## Chosen Approach

Use a temporary local-source VRT for each input VRT.

For each local source VRT, Step11 will create a temporary VRT copy under the yearly temporary directory:

`sync/step11_extract_from_AEF/_tmp_<year>/vrt/`

The temporary VRT will be produced with a structured XML edit:

1. Parse the local VRT with `xml.etree.ElementTree`.
2. Find `SourceDataset` nodes.
3. Replace each AEF TIFF source path with the same-directory local TIFF path.
4. Set `relativeToVRT="0"` for an absolute local path.
5. Write the rewritten VRT to the temporary VRT directory.

`extract_raster_points()` will open the temporary VRT with rasterio. It will not open the `.tiff` path directly, and it will not rely on `AWS_NO_SIGN_REQUEST` or `/vsis3` access.

Alternatives considered:

- Modify downloaded VRT files in place. This makes runtime simpler but mutates source data under `/mnt/d/AEF`, making future sync, validation, or comparison against the original download less clean.
- Open original local VRT files with anonymous S3 configuration. This can work, but it reads remote TIFF data through `/vsis3`, which violates the accepted local-only requirement.
- Continue reading TIFFs and only apply dequantization. This does not satisfy the AEF README guidance or the user requirement to read through VRT.

## Function-Level Design

Keep Step11 as a focused single-file preprocessing script.

Update or add these module-local helpers:

- `find_year_rasters(year)`: keep the existing function name for a small API diff, but return sorted local `.vrt` paths and update the docstring/log messages to say VRT.
- `year_tmp_vrt_dir(year)` or equivalent local path construction: return `_tmp_<year>/vrt`.
- `local_tiff_for_vrt(vrt_path)`: return `vrt_path.with_suffix(".tiff")`.
- `write_local_source_vrt(vrt_path, tmp_vrt_dir)`: create the temporary local-source VRT and return its path.
- `dequantize_aef_band_values(df)`: return a copy whose `A00` through `A63` columns are float values produced from the raw int8 values.

The existing `extract_raster_points(raster_path, points)` can keep its signature. The `raster_path` argument will now be a temporary VRT path. Its internal rasterio workflow remains the same:

1. Open with rasterio.
2. Require 64 bands.
3. Require CRS and valid geometry.
4. Compute WGS84 bounds and prefilter points.
5. Transform only candidates to the raster CRS.
6. Validate raster bounds and row/column indices.
7. Sample pixel values without interpolation.
8. Convert `AEF_NODATA` (`-128`) to missing.
9. Drop all-empty-band rows.

## Yearly Data Flow

For each year:

1. Remove any stale `_tmp_<year>` directory.
2. Check the Step4 yearly parquet.
3. Find sorted local `.vrt` files under `/mnt/d/AEF/v1/annual/<year>/`.
4. Read Step4 point columns.
5. For each source VRT:
   - materialize a temporary local-source VRT under `_tmp_<year>/vrt/`;
   - pass the temporary VRT to `extract_raster_points()`;
   - write non-empty raw extraction rows to `part_*.parquet`.
6. Finalize the year by reading parts in order.
7. Drop all-empty-band rows again.
8. Deduplicate by `id`, keeping the first row.
9. Dequantize `A00` through `A63` on the final table.
10. Write `sync/step11_extract_from_AEF/global_<year>.parquet`.
11. Delete `_tmp_<year>` after successful finalization.

If an unexpected year-level failure occurs, keep `_tmp_<year>` for inspection, including the temporary VRT copies and part parquet files.

## Output Contract

The final parquet output keeps the same column names and order:

`id`, `year`, `decimalLatitude`, `decimalLongitude`, `A00` through `A63`

The final AEF columns are floating-point values after dequantization. For example:

- raw `127` becomes approximately `0.992172`.
- raw `-127` becomes approximately `-0.992172`.
- raw `0` becomes `0.0`.
- nodata `-128` becomes missing and is not dequantized.

Temporary part parquet files may contain raw integer-like values. They are not public output and are removed after successful finalization.

## Error Handling And Logging

Update wording from TIFF to VRT where appropriate:

- Missing AEF year directory or no `.vrt` files: warning, skip year.
- VRT XML rewrite failure: warning, skip that VRT.
- Raster open, CRS, band count, transform, bounds, or extraction failure: warning, skip that VRT.
- No valid rows from a VRT: warning, write no part.
- No valid parts for a year: warning, write empty yearly output with the target schema.

Final output write failures and unexpected year-level failures still raise, preserving temporary files for inspection.

## Testing

Update `tests/test_step11_extract_from_AEF.py` with focused temporary-file tests:

- `find_year_rasters()` returns sorted `.vrt` files and ignores `.tiff` files.
- A local-source VRT helper rewrites a `/vsis3/.../tile.tiff` `SourceDataset` to the paired local `tile.tiff`.
- `process_year()` passes temporary `.vrt` paths from `_tmp_<year>/vrt/` into `extract_raster_points()`.
- Final yearly output contains dequantized floating-point values, not raw int8 values.
- Nodata values remain missing after finalization and are not dequantized.
- Existing tests for WGS84 prefiltering, projected rasters, empty rows, deduplication, logging, temporary directory cleanup, and bad-raster skip behavior continue to pass after updating TIFF wording and fixture filenames.

Verification commands must use the repository Conda environment:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py -q
conda run -n mapping2 python -m ruff check datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
```

## Acceptance Criteria

- Step11 enumerates local `.vrt` files, not local `.tiff` files.
- Step11 opens temporary local-source VRT files for extraction.
- Step11 does not require network access or anonymous S3 configuration for AEF extraction.
- Final yearly parquet files preserve the existing schema and contain only dequantized floating-point AEF values.
- Raw int8 values are limited to temporary part files.
- `-128` nodata values become missing values and stay missing.
- Existing deterministic deduplication and WGS84 prefilter behavior remain unchanged.
