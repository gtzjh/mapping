# Step11 AEF Extraction Design

## Context

`datapreparation/step11_extract_from_AEF.py` will implement the workflow described in its current module comment:

- read yearly Step4 point data from `sync/step4_clean/global_<year>.parquet`;
- iterate local AEF annual GeoTIFF files under `/mnt/d/AEF/v1/annual/<year>/`;
- use each raster extent to find candidate points;
- extract the 64 AEF band values for those points;
- write yearly parquet outputs under `sync/step11_extract_from_AEF/`.

Step4 point files contain the required columns `id`, `year`, `decimalLatitude`, and `decimalLongitude`. AEF rasters have 64 bands named `A00` through `A63`, and use `-128` as NoData.

## Chosen Approach

Use a single-process Python implementation with `rasterio`.

Alternatives considered:

- GDAL CLI extraction avoids a new dependency, but is awkward and likely too slow for millions of points.
- Building yearly VRTs or a heavier raster index is more complex than needed for the first version and is affected by local GDAL compatibility with the AEF VRT `Int8` metadata.

The first version will not implement parallel processing or resumable checkpointing.

## Configuration And Entry Point

The script remains an independent preprocessing module. Its top Chinese comment block must be updated to describe the implemented workflow, inputs, outputs, configurable parameters, and important notes.

Configurable constants live near the top of the module, after imports and before main logic:

- `YEARS = (2024,)`: tuple controlling processed years.
- `PROJECT_ROOT`: repository root.
- `INPUT_DIR = PROJECT_ROOT / "sync" / "step4_clean"`.
- `AEF_DIR = Path("/mnt/d/AEF/v1/annual")`.
- `OUTPUT_DIR = PROJECT_ROOT / "sync" / "step11_extract_from_AEF"`.
- `LOG_FILE = PROJECT_ROOT / "sync" / "step10_AEF_download" / "step11_extract_from_AEF.log"`.
- input column constants for `id`, `year`, `decimalLatitude`, and `decimalLongitude`.
- `BAND_COLUMNS = tuple(f"A{i:02d}" for i in range(64))`.
- `AEF_NODATA = -128`.

There will be no CLI arguments. Users configure the run by editing module-level constants.

`environment.yml` must add `rasterio`.

## Output Contract

For each successfully processed year, write and overwrite:

`sync/step11_extract_from_AEF/global_<year>.parquet`

The output columns are exactly:

`id`, `year`, `decimalLatitude`, `decimalLongitude`, `A00` through `A63`

No raster path, tile metadata, or extra diagnostic columns are included in the final output.

Only successfully extracted points are written. A point with all 64 AEF bands missing is not a successful extraction.

## Yearly Processing Flow

For each year in `YEARS`:

1. Remove any old temporary directory for that year, then recreate it.
2. Check `sync/step4_clean/global_<year>.parquet`; if missing, log a warning and skip the year.
3. Check `/mnt/d/AEF/v1/annual/<year>/`; if missing or containing no `.tiff` files, log a warning and skip the year.
4. Read only `id`, `year`, `decimalLatitude`, and `decimalLongitude` from the Step4 parquet.
5. Preserve Step4 row order.
6. Process `.tiff` files in lexicographic path order, one at a time.
7. For each raster:
   - open with `rasterio`;
   - require 64 bands;
   - transform point coordinates from WGS84 to the raster CRS;
   - use raster bounds as the rectangular prefilter;
   - convert candidate coordinates to raster row and column indices;
   - read the pixel containing each point without interpolation;
   - convert `-128` values to missing values;
   - drop rows where all 64 band columns are missing.
8. If a raster produces valid candidate rows, immediately write them to a temporary part parquet and release memory.
9. If a raster produces no valid candidate rows, log a warning and write no part file.
10. After all rasters for the year finish, read all temporary part parquet files in part order.
11. Drop rows where all 64 band columns are missing again.
12. Deduplicate by `id`, keeping the first row.
13. Write the yearly output parquet, overwriting any existing file.
14. Delete the temporary directory after successful yearly output.

If a year finishes successfully but has no valid temporary part files, write an empty parquet with the target schema and log a warning.

## Temporary Files

Temporary files are only for memory management, not resumable execution.

Use a year-specific directory under the output area, for example:

`sync/step11_extract_from_AEF/_tmp_<year>/`

Each non-empty raster result writes one part parquet. The part order follows raster lexicographic order and is used to define stable "first row" deduplication.

If a run fails unexpectedly, keep the temporary directory for inspection. On the next normal run of that year, delete the old temporary directory before processing starts so stale parts cannot contaminate new output.

## Duplicate Handling

Extraction first keeps all candidate rows from all rasters. Finalization then deduplicates by `id`, keeping the first row.

"First" is defined by:

1. raster path lexicographic order;
2. Step4 original row order within each raster.

This makes outputs deterministic without introducing a spatial priority rule.

## NoData And Empty Rows

AEF NoData value `-128` is converted to missing values before writing parts.

Rows where all `A00` through `A63` are missing are dropped.

Rows where only some AEF bands are missing are retained.

## Error Handling And Logging

Use Python `logging` with both stderr and file handlers.

Log file:

`sync/step10_AEF_download/step11_extract_from_AEF.log`

Warnings and skip behavior:

- Missing Step4 input file: warning, skip year.
- Missing AEF year directory or no `.tiff`: warning, skip year.
- Raster cannot be opened: warning, skip raster.
- Raster CRS, transform, bounds, or band count is invalid: warning, skip raster.
- Raster value extraction fails for that raster: warning, skip raster.
- Raster has no valid extracted candidates: warning, write no part.
- Year has no valid parts: warning, write an empty output parquet.

Failures that should raise:

- final output write failure;
- unexpected year-level exceptions.

For unexpected year-level failures, leave the temporary directory in place.

Log summary information for each year:

- input point count;
- raster count;
- per-raster candidate and valid row counts;
- skipped rasters and reasons;
- temporary part row count;
- final deduplicated row count;
- output path.

## Implementation Structure

Keep the implementation in `datapreparation/step11_extract_from_AEF.py` as a focused single-file script.

Suggested function boundaries:

- `year_input_path(year)`;
- `year_output_path(year)`;
- `year_tmp_dir(year)`;
- `find_year_rasters(year)`;
- `read_year_points(year)`;
- `extract_raster_points(raster_path, points)`;
- `write_part(part_df, tmp_dir, part_index)`;
- `finalize_year(tmp_dir, year, output_path)`;
- `process_year(year)`;
- `main()`.

The module should avoid CLI arguments, concurrency, checkpoint/resume logic, and unrelated refactoring.

## Testing

Add `tests/test_step11_extract_from_AEF.py`.

Tests should use small temporary data and monkeypatching rather than real AEF rasters.

Coverage targets:

- `YEARS` is a tuple.
- input, temporary, output, and log paths are named correctly.
- missing Step4 input logs warning and skips the year.
- missing AEF rasters log warning and skip the year.
- a raster with no valid candidates writes no part and logs warning.
- a year with no valid parts writes an empty output parquet with the exact target columns.
- `-128` converts to missing.
- rows with all 64 band columns missing are dropped.
- rows with partial missing band values are retained.
- multiple parts are merged in part order.
- deduplication by `id` keeps the first row.
- final output columns are exactly `id`, `year`, `decimalLatitude`, `decimalLongitude`, `A00` through `A63`.
- successful yearly processing deletes the temporary directory.
- unexpected failure leaves the temporary directory for inspection.

Verification commands must use the repository Conda environment:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py
conda run -n mapping2 python -m ruff check datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
```

