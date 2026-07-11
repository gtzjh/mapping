# Step12 Reliable Output And Failure Semantics Design

Date: 2026-07-11
Status: Approved for implementation planning

## Context

`datapreparation/step12_extract.py` currently represents both a legitimate raster with no
extractable sample rows and a technical raster failure as an empty DataFrame. This allows a
failed run to publish an empty or partial yearly parquet. Part files and final yearly files are
also written directly to their public names, so interrupted writes can leave corrupt files.

This revision defines explicit failure semantics, clean run boundaries, and atomic publication.
It also makes `sync/step4_clean` the authoritative yearly point source and removes the obsolete
test suite for the deleted `step11_extract_from_AEF` module.

## Goals

- Distinguish legitimate no-result conditions from technical failures.
- Log stable reason codes with the year, raster path, processing stage, and original error.
- Remove the previous yearly output and run artifacts before each year starts.
- Never publish an empty parquet for a legitimate year with no valid extracted rows.
- Never publish a partial yearly parquet when any raster fails.
- Publish part and yearly parquet files atomically.
- Clean the yearly temporary directory on every exit path.
- Continue processing later configured years and report all failed years at the end.
- Ignore Step11 `*.tmp.tif` files while logging any leftovers that are found.
- Align the module header, design documentation, and tests with `sync/step4_clean`.

## Non-Goals

- Do not change the one-window raster extraction strategy or optimize memory use. Production
  execution is expected to have at least 100 GB of memory.
- Do not add parallel processing, resume support, manifests, locks, or command-line arguments.
- Do not support concurrent Step11 and Step12 execution. Users run the two steps separately.
- Do not change the AEF dequantization formula, L2 normalization, LULC handling, output columns,
  or duplicate-id selection rule.
- Do not change Step11 image generation.

## Authoritative Inputs And Discovery

The yearly point input is:

```text
sync/step4_clean/global_<year>.parquet
```

Step12 reads only `id`, `year`, `decimalLatitude`, and `decimalLongitude` from this file.

Formal masked rasters are discovered under:

```text
LargeImages/masked/<year>/**/*.tif
```

Paths ending in `*.tmp.tif` are never returned as formal inputs. Step12 logs each ignored
temporary raster, or an equivalent summary containing every ignored path, at warning level.
Step11 and Step12 remain sequential, user-invoked pipeline stages.

## Result And Failure Model

`extract_raster_points()` keeps a narrow return contract:

- Return a populated DataFrame when valid rows are extracted.
- Return an empty DataFrame only for a legitimate no-result condition.
- Raise an exception for a technical failure. Do not convert technical failures to empty frames.

Legitimate no-result conditions use warning logs with stable reason codes:

- `NO_BBOX_CANDIDATES`: no yearly points intersect the raster WGS84 bounding box.
- `NO_IN_BOUNDS_POINTS`: transformed candidates do not fall within raster bounds.
- `NO_VALID_PIXELS`: candidates do not map to valid raster row and column indexes.
- `ALL_NODATA`: every extracted candidate contains AEF or LULC nodata.
- `NO_VALID_ROWS`: every formal raster completed successfully, but the year produced no parts.
- `NO_NORMALIZABLE_ROWS`: parts existed, but finalization removed every row because no AEF
  embedding had a finite positive norm.

Technical failures use error logs. Required reason codes include:

- `INPUT_MISSING`
- `NO_MASKED_TIFS`
- `INVALID_RASTER_METADATA`
- `RASTER_OPEN_FAILED`
- `COORDINATE_TRANSFORM_FAILED`
- `RASTER_READ_FAILED`
- `PART_WRITE_FAILED`
- `FINALIZE_FAILED`
- `CLEANUP_FAILED`

Each technical error log includes the year when available, the raster path when applicable, the
processing stage, and the original exception. A raster metadata error, including an invalid band
count, missing CRS, invalid geometry, or bounds transformation failure, is technical failure.

`process_year()` continues inspecting later rasters after a raster-level failure so that one run
reports all failing paths. If any raster fails, the year is failed and finalization is skipped.
The function raises a year-level exception after raster processing rather than returning a normal
result. On a non-failing year it returns a mapping with this contract:

```text
status: "success" | "no_valid_rows"
raster_count: int
no_result_rasters: int
part_rows: int
final_rows: int
```

`status="no_valid_rows"` covers both `NO_VALID_ROWS` and `NO_NORMALIZABLE_ROWS`; the specific
reason remains in the log. Neither status is a failure.

Missing yearly points and the absence of formal masked TIFFs are year-level technical failures,
not skipped years.

## Clean Run Lifecycle

For each configured year, Step12 performs these steps in order:

1. Compute the input, public output, temporary output, and `_tmp_<year>` paths.
2. Delete an existing public `global_<year>.parquet`, its temporary output, and the old yearly
   temporary directory. Log each deletion. A cleanup error fails the year.
3. Validate the yearly point file and discover formal masked TIFFs.
4. Read the point columns and process every formal TIFF.
5. Write a part only when extraction returns at least one valid row.
6. If any TIFF failed, skip finalization and fail the year.
7. If every TIFF succeeded but no parts exist, log `NO_VALID_ROWS` and leave the public output
   absent.
8. If valid parts exist, finalize them. If normalization leaves zero rows, log
   `NO_NORMALIZABLE_ROWS` and leave the public output absent; otherwise atomically publish the
   yearly parquet.
9. In a `finally` path, remove all run-specific temporary artifacts and log cleanup success or
   failure.

The user explicitly chose clean-run semantics over retaining a previous public output. Therefore,
a failed rerun leaves no yearly public parquet because the old output is removed before work starts.

## Atomic Publication

### Part Files

Each part uses a hidden non-public temporary path such as:

```text
sync/step12_extract/_tmp_<year>/parts/.part_000001.parquet.tmp
```

Step12 writes the complete parquet to the temporary path and publishes it with `os.replace()` as:

```text
sync/step12_extract/_tmp_<year>/parts/part_000001.parquet
```

The temporary path is removed after any write or replace failure. Failed part paths cannot remain
visible to directory-level parquet reads.

### Yearly Output

Finalization writes the complete result to:

```text
sync/step12_extract/global_<year>.parquet.tmp
```

Step12 validates the temporary parquet schema and a positive row count, removes `_tmp_<year>`, and
only then publishes the public output with `os.replace()`. If validation, cleanup, or replacement
fails, the year fails and temporary output is removed. This ordering guarantees that a successful
run has no yearly temporary directory and that the public output is complete.

## Multiple Years

`main()` attempts every year in `YEARS`. It catches year-level failures, logs the year and reason,
and continues. After all years finish, it logs a summary of successful, no-result, and failed years.
If any year failed, `main()` raises one summary exception so the process exits with a nonzero status.
A year with `NO_VALID_ROWS` is not a failed year.

## Logging

Logging remains on stderr through the module logger and in `LOG_FILE` when `main()` configures file
logging.

- `INFO`: start and finish, removal of old output and temporary artifacts, successful part writes,
  successful final publication, and successful cleanup.
- `WARNING`: ignored `*.tmp.tif` paths and legitimate no-result reason codes.
- `ERROR`: technical failure reason codes, cleanup failures, and the final failed-year summary.

No-result and error messages must be distinguishable by both log level and reason code.

## Documentation And Test Changes

Implementation updates are limited to:

- `datapreparation/step12_extract.py`
- `tests/test_step12_extract.py`
- deletion of `tests/test_step11_extract_from_AEF.py`
- the Step12 design documentation

The focused tests must cover:

- the default `sync/step4_clean` input contract;
- formal TIFF discovery and `*.tmp.tif` exclusion logs;
- every legitimate no-result reason without writing an empty final parquet;
- normalization removing every row without writing an empty final parquet;
- missing inputs and missing formal TIFFs as technical failures;
- raster metadata, open, transform, read, and part-write failures;
- continued raster inspection followed by yearly failure and no publication;
- deletion of old public output before work;
- atomic part and yearly publication, including partial-write cleanup;
- cleanup on success, no-result, and failure paths;
- multiple-year continuation and final nonzero failure summary;
- removal of the obsolete Step11 extraction test file.

Minimum verification uses the `mapping2` environment:

```bash
conda run -n mapping2 pytest tests/test_step12_extract.py -q
conda run -n mapping2 pytest tests/test_step11_build_images.py tests/test_step12_extract.py -q
conda run -n mapping2 ruff check datapreparation/step12_extract.py tests/test_step12_extract.py
```

A real full-data Step12 run is not required for local acceptance. The user will run production data
on a server with sufficient memory.
