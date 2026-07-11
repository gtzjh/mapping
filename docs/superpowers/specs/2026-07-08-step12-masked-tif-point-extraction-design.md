# Step12 Masked TIFF Point Extraction Design

Date: 2026-07-08

Revision note: the input source and reliability semantics were revised on 2026-07-11. The newer
design in `docs/superpowers/specs/2026-07-11-step12-reliable-output-design.md` supersedes this
document's run cleanup, empty-output, error-handling, and publication behavior.

## Goal

Migrate the old point-extraction module `datapreparation/step11_extract_from_AEF_LULC.py` into a new pipeline step, `datapreparation/step12_extract.py`.

Step12 consumes the masked 65-band GeoTIFF outputs produced by Step11 under:

```text
LargeImages/masked/<year>/**/*.tif
```

For each year, it filters yearly sample points by each TIFF extent, extracts 64 AEF bands plus the `LULC` band, writes per-TIFF temporary parquet parts, then combines all parts into one final yearly parquet. Final AEF values use the current module's post-processing method: dequantization followed by row-wise L2 normalization.

## Confirmed Requirements

- Rename and migrate the old module to `datapreparation/step12_extract.py`.
- Delete the old `datapreparation/step11_extract_from_AEF_LULC.py` entry point instead of keeping a compatibility wrapper.
- Read yearly sample points from `sync/step4_clean/global_<year>.parquet`.
- Use only `id`, `year`, `decimalLatitude`, and `decimalLongitude` from the sample input.
- Do not trust or reuse any existing `A00-A63` columns in the sample input.
- Iterate over sorted masked TIFFs from `LargeImages/masked/<year>/**/*.tif`.
- Extract bands 1-64 as `A00-A63` and band 65 as `LULC`.
- Write final output to `sync/step12_extract/global_<year>.parquet`.
- Write temporary part parquet files under `sync/step12_extract/_tmp_<year>/parts/`.
- After all TIFFs finish, read the whole parts directory directly with `pd.read_parquet(parts_dir)`.
- Delete the whole `_tmp_<year>` directory after finalization.
- If the same `id` is extracted from multiple TIFFs, keep the first record by sorted TIFF and part order.

## Non-Goals

- Do not add command-line arguments.
- Do not add parallel processing in this change.
- Do not use point-by-point `rasterio.sample()` extraction.
- Do not import helpers from `datapreparation/step11_extract.py`.
- Do not change Step11 masked GeoTIFF generation.
- Do not change the AEF dequantization or L2 normalization formula.
- Do not normalize or transform `LULC`; keep it as the extracted class integer.

## Default Configuration

The new module keeps user-adjustable constants at the top of the file:

- `YEARS = (2024,)`
- `INPUT_DIR = PROJECT_ROOT / "sync" / "step4_clean"`
- `MASKED_TIF_DIR = Path("LargeImages/masked")`
- `OUTPUT_DIR = PROJECT_ROOT / "sync" / "step12_extract"`
- `LOG_FILE = OUTPUT_DIR / "step12.log"`
- `ID_COLUMN = "id"`
- `YEAR_COLUMN = "year"`
- `LAT_COLUMN = "decimalLatitude"`
- `LON_COLUMN = "decimalLongitude"`
- `BAND_COLUMNS = tuple(f"A{i:02d}" for i in range(64))`
- `LULC_COLUMN = "LULC"`
- `POINT_COLUMNS = (ID_COLUMN, YEAR_COLUMN, LAT_COLUMN, LON_COLUMN)`
- `OUTPUT_COLUMNS = POINT_COLUMNS + BAND_COLUMNS + (LULC_COLUMN,)`
- `AEF_NODATA = -128`
- `LULC_NODATA = -128`
- `AEF_DEQUANTIZATION_SCALE = 127.5`
- `RASTER_WGS84_BOUNDS_BUFFER = 1e-9`

The implementation must follow repository `datapreparation/` rules:

- Start the module with a concise Chinese comment block covering purpose, flow, references, inputs, outputs, configurable parameters, and important notes.
- Keep configurable constants uppercase and grouped after imports and before main logic.
- Include short Chinese comments for configurable constants.
- Keep the module independent and focused on Step12 point extraction.

## Inputs

The sample input is a yearly parquet:

```text
sync/step4_clean/global_<year>.parquet
```

Required sample columns:

```text
id, year, decimalLatitude, decimalLongitude
```

Masked TIFF inputs are:

```text
LargeImages/masked/<year>/**/*.tif
```

Each TIFF must have:

- exactly 65 bands;
- a CRS;
- finite, non-empty bounds;
- a valid, invertible transform.

## Outputs

Final yearly output:

```text
sync/step12_extract/global_<year>.parquet
```

Temporary parts:

```text
sync/step12_extract/_tmp_<year>/parts/part_<raster_index>.parquet
```

Final output columns are fixed:

```text
id, year, decimalLatitude, decimalLongitude, A00-A63, LULC
```

Final `A00-A63` values are floating-point dequantized and L2-normalized values. Final `LULC` values are the raw extracted class integers, excluding nodata.

## Data Flow

For each configured year:

1. Remove stale `sync/step12_extract/_tmp_<year>`.
2. Check whether `sync/step4_clean/global_<year>.parquet` exists.
3. If the sample input is missing, log an error and fail the year without writing a final parquet.
4. Read `id`, `year`, `decimalLatitude`, and `decimalLongitude`.
5. Find sorted masked TIFF paths under `LargeImages/masked/<year>/**/*.tif`.
6. If no formal TIFF exists, log an error and fail the year without writing a final parquet.
7. For each TIFF, run the point extraction flow below.
8. Write one temporary part parquet for each TIFF that produces at least one valid extracted row.
9. After all TIFFs finish, finalize the year from the parts directory.
10. Write the final yearly parquet and delete `_tmp_<year>`.

For each TIFF:

1. Open the TIFF and validate the 65-band masked raster metadata.
2. Transform raster bounds to WGS84.
3. Use a buffered WGS84 bbox to coarse-filter yearly sample points.
4. Reproject candidate point coordinates from WGS84 into the TIFF CRS.
5. Filter candidates by raster bounds and valid pixel row/column indexes.
6. Read one minimum bounding raster window covering the valid candidate pixels.
7. Index the 65-band window at each candidate pixel.
8. Drop any row where any AEF band is `AEF_NODATA`.
9. Drop any row where `LULC` is `LULC_NODATA`.
10. Write a part parquet only when at least one row remains.

This keeps the old module's efficient windowed extraction strategy while switching the raster source from AEF VRTs to Step11 masked TIFFs.

## Finalization Semantics

If no part parquet files exist after every formal TIFF completed successfully, Step12 logs
`NO_VALID_ROWS`, leaves the final parquet absent, and deletes `_tmp_<year>`.

If parts exist:

1. Read the full parts directory with `pd.read_parquet(parts_dir)`.
2. Defensively drop rows with all-empty AEF bands.
3. Drop duplicate sample ids with `drop_duplicates(subset=ID_COLUMN, keep="first")`.
4. Dequantize and L2-normalize `A00-A63` using the existing formula:

   ```python
   dequantized = ((raw / AEF_DEQUANTIZATION_SCALE) ** 2) * np.sign(raw)
   normalized = dequantized / np.linalg.norm(dequantized, axis=1)
   ```

5. Drop rows whose AEF embedding cannot be normalized to a finite positive norm.
6. Preserve `LULC` values without normalization.
7. Write `sync/step12_extract/global_<year>.parquet`.
8. Delete `_tmp_<year>`.

## Error Handling

Single-TIFF failures are collected. If one TIFF cannot be opened, validated, transformed,
extracted, or written, Step12 logs an error and continues inspecting the remaining TIFFs. Any such
failure prevents yearly publication and causes the year to fail after all TIFFs are inspected.

Year-level missing input behavior:

- Missing yearly sample input: fail the year and do not write a final parquet.
- No formal masked TIFFs for the year: fail the year and do not write a final parquet.
- Valid sample input and TIFF list, but no valid extracted rows: log `NO_VALID_ROWS` and do not write
  a final parquet.

Logs include:

- year start and finish;
- sample row count;
- masked TIFF count;
- per-TIFF extracted row count or skip warning;
- final part row count and final row count;
- temporary directory cleanup.

## Tests

Migrate and update the old point-extraction tests into `tests/test_step12_extract.py`.

Coverage should include:

- default constants, path helpers, and logging configuration;
- sorted masked TIFF discovery;
- required sample input column validation;
- empty output schema includes `LULC`;
- 65-band raster metadata validation;
- missing CRS and invalid geometry handling;
- WGS84 bbox candidate filtering;
- point reprojection and pixel row/column filtering;
- minimum-window batch extraction;
- AEF nodata row removal;
- LULC nodata row removal;
- part writing only when rows remain;
- reading the entire parts directory during finalization;
- duplicate `id` handling with first record kept;
- AEF dequantization and L2 normalization;
- `LULC` preservation as an integer class column;
- missing yearly sample input failure behavior;
- no formal masked TIFF failure behavior;
- no valid parts logs `NO_VALID_ROWS` and leaves the final parquet absent;
- `process_year()` removes stale temporary directories and deletes the temp directory after finalization.

## Verification

Run checks in the repository Conda environment:

```bash
conda run -n mapping2 pytest tests/test_step12_extract.py -q
conda run -n mapping2 ruff check datapreparation/step12_extract.py tests/test_step12_extract.py
```

These are the minimum required checks for the implementation.
