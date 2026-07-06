# Step11 Raster Parallelism Design

## Summary

Parallelize `datapreparation/step11_extract_from_AEF.py` at the raster level
within each year. The yearly workflow remains serial, but each year may process
multiple AEF VRT rasters concurrently.

The accepted design favors stable and simple behavior:

- default raster concurrency is `MAX_RASTER_WORKERS = 2`;
- each child process handles one raster task and then exits;
- each raster task writes its own part parquet immediately;
- the process pool uses an explicit `spawn` multiprocessing context;
- candidate points are passed to workers through temporary parquet files, not
  through pickled pandas DataFrames;
- part file names are based on the original sorted raster index, so merge order
  remains deterministic even when tasks finish out of order.

## Context

Step11 currently processes a sorted list of annual AEF VRT files sequentially in
`process_year()`. For each raster it rewrites the VRT to point at the local TIFF,
extracts raw AEF band values for candidate points, writes a temporary part parquet
when rows are found, and finally merges all parts into the yearly output.

Recent work already changed single-raster extraction from per-point sampling to
a minimum-window read. The remaining bottleneck is that rasters are still handled
one at a time. Local 2024 data currently includes 12 AEF VRTs, and individual
TIFF files are roughly 3.4-3.6 GB, so memory release and deterministic behavior
matter more than maximizing worker count.

Because rasterio/GDAL are involved, the process pool must use `spawn` explicitly
rather than relying on the platform default start method. This prevents worker
processes from inheriting main-process GDAL state or file logging handlers.

## Requirements

- Process two or more rasters in parallel by default, with `MAX_RASTER_WORKERS = 2`.
- Allow manual fallback to serial execution by setting `MAX_RASTER_WORKERS <= 1`.
- Keep `main()` and `YEARS` behavior serial at the year level.
- After a raster task completes, write its part parquet immediately and let the
  child process exit so rasterio/GDAL, numpy, and pandas memory can be released.
- Keep child-process responsibilities small and independent.
- Do not pass large candidate DataFrames directly through the process pool.
- Do not start a child process for rasters with no WGS84 bbox candidate points.
- Continue processing other rasters if one raster fails.
- Preserve deterministic final output order across repeated runs.

## Architecture

`process_year(year)` will keep the same public role and return shape, but its
internal raster loop will become a three-stage flow.

1. **Year setup**
   - Remove any stale yearly temp directory.
   - Validate the yearly point input and annual raster list.
   - Create `_tmp_<year>`, `_tmp_<year>/vrt`, and `_tmp_<year>/candidates`.
   - Add `tmp_candidate_dir` to `year_paths()` so the candidate directory is
     exposed consistently with `tmp_vrt_dir`.
   - Read yearly points once with `read_year_points()`.

2. **Task preparation**
   - Iterate over `find_year_rasters(year)` in sorted order.
   - For each raster, call `write_local_source_vrt()` in the main process.
   - Open the temporary local-source VRT in the main process only for shared
     raster metadata validation and WGS84 bbox candidate filtering. Shared
     validation means checking the expected 64-band count, CRS presence, valid
     raster geometry, and transformable WGS84 bounds before a worker is started.
   - If the raster has no candidate points, count it as skipped and do not submit
     a worker task.
   - If the raster has candidates, write them to
     `_tmp_<year>/candidates/candidate_<raster_index>.parquet` and create a task
     with fixed input and output paths. Candidate parquet files contain only
     `POINT_COLUMNS`, not extracted AEF bands.

3. **Task execution and finalization**
   - Execute prepared tasks with `ProcessPoolExecutor`.
   - Use `max_workers=MAX_RASTER_WORKERS`, `max_tasks_per_child=1`, and
     `mp_context=multiprocessing.get_context("spawn")`.
   - Each worker reads one candidate parquet, calls the existing
     `extract_raster_points()`, writes its fixed part parquet if non-empty, and
     returns a small status object.
   - The main process collects statuses, logs skipped or failed rasters, deletes
     each candidate parquet after its task completes, and then calls
     `finalize_year()`.
   - If `MAX_RASTER_WORKERS <= 1`, execute the same task function serially in the
     main process while keeping the same candidate cleanup and status handling.

## Task Interface

Add a small top-level dataclass, for example `RasterExtractionTask`, so it is
pickleable by the process pool. It should hold only simple paths and indexes:

```python
@dataclass(frozen=True)
class RasterExtractionTask:
    raster_index: int
    raster_path: Path
    extraction_path: Path
    candidate_path: Path
    part_path: Path
```

The worker function must also be top-level and pickleable. It should do only:

1. read `candidate_path` with `pd.read_parquet()`;
2. call `extract_raster_points(extraction_path, candidate_points)`;
3. write `part_path` when the result is non-empty;
4. return a small dictionary or dataclass containing `rows` and `part_path`.

The worker must not:

- delete candidate files;
- clean the temp directory;
- update skipped counts;
- perform final yearly merging;
- decide logging policy for the yearly process.

Worker-side warnings emitted by `extract_raster_points()` may still appear on
stderr because module-level logging is configured at import time. With the
explicit `spawn` context, they should not inherit the main process `LOG_FILE`
handler, because `configure_file_logging()` is only called by `main()` in the
main process. The main process remains responsible for the authoritative
per-raster success, empty-result, and failure log messages.

## Shared Raster Validation

Add one helper for raster metadata validation and WGS84 bounds calculation, and
use it in both main-process candidate prefiltering and worker extraction. This
avoids duplicating the 64-band, CRS, geometry, and bounds checks in two places.

The helper should return a WGS84 bbox when the raster is usable and `None` when
the raster should be skipped. It should log the same warnings as the current
`extract_raster_points()` checks.

## Deterministic Ordering

Part parquet names use the original sorted raster index:

```text
part_000000.parquet
part_000003.parquet
part_000011.parquet
```

Skipped rasters may leave gaps. This is intentional. `read_part_files()` already
reads part files by sorted file name, so the final `drop_duplicates(...,
keep="first")` order remains tied to the original raster order, not to parallel
completion order.

## Error Handling

Existing year-level skip behavior remains unchanged:

- missing yearly point input returns a skipped-year result;
- missing annual raster files returns a skipped-year result.

Raster-level failures remain isolated:

- VRT rewriting, lightweight validation, or WGS84 bbox filtering failure in the
  main process logs a warning, increments `skipped_rasters`, and does not submit
  a worker.
- A raster with no candidate points logs/skips without starting a child process.
- Worker failure while reading candidates, extracting, or writing the part logs a
  warning in the main process, increments `skipped_rasters`, and does not stop
  other raster tasks.
- If a native crash or OOM-killed worker breaks the process pool, already
  successful task outputs remain valid. Any unfinished task whose candidate
  parquet still exists is retried once through the serial task runner; only
  tasks that also fail during this fallback are counted as skipped.
- A worker that extracts zero valid rows does not write a part and is counted as
  skipped, matching the current "No Step11 AEF rows extracted" behavior.
- `finalize_year()` failures still propagate and leave the temp directory in
  place for inspection.

Candidate parquet cleanup is owned by the main process. After each future
finishes, the main process removes that task's candidate parquet regardless of
success, empty result, or failure. The final yearly cleanup remains owned by
`finalize_year()`.

## Configuration And Documentation

Add a module-level user-configurable constant near the other Step11 constants:

```python
MAX_RASTER_WORKERS = 2
```

The top Chinese module comment must be updated because the processing flow
changes. It should mention:

- annual rasters are processed in parallel within each year;
- candidate point subsets are written to temporary parquet files;
- each child process handles one raster and writes one part parquet before exit;
- `MAX_RASTER_WORKERS` controls raster-level concurrency.

No CLI arguments should be added.

`MAX_RASTER_WORKERS = 2` may read up to two large raster windows concurrently.
For current AEF tiles, a worst-case window can approach the size of the whole
3.4-3.6 GB TIFF. Increasing worker count can therefore multiply peak memory and
disk I/O pressure and should be done deliberately.

## Testing

Update `tests/test_step11_extract_from_AEF.py` with focused tests for the new
coordination behavior:

- constants and path helpers expose `MAX_RASTER_WORKERS = 2` and the candidate
  temp directory;
- prepared raster tasks use stable original raster indexes for candidate and
  part file paths;
- rasters with no candidate points are skipped before worker submission;
- successful tasks write fixed part files and final output order is stable;
- worker failures do not stop other rasters and candidate parquet files are
  cleaned up;
- one integration test uses the real `ProcessPoolExecutor` with `spawn` and
  small on-disk rasters to verify dataclass pickling, child-process execution,
  and rasterio/GDAL reads in workers;
- process-pool breakage falls back to serial execution for unfinished candidate
  tasks;
- `MAX_RASTER_WORKERS <= 1` uses the serial fallback path with the same task
  boundary.

Verification commands:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py
conda run -n mapping2 ruff check datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
```

## Alternatives Considered

### Two-stage process pool with candidate parquet files

Chosen. It is stable, easy to reason about, deterministic, and gives the cleanest
memory release because each child process handles one raster and exits.

### Prepare and submit tasks incrementally

Rejected for now. It can reduce candidate parquet lifetime, but it adds more
coordination complexity and makes failure cleanup harder to test.

### ThreadPoolExecutor

Rejected. It would be a smaller code change, but it would not release rasterio,
GDAL, numpy, and pandas memory as reliably as exiting child processes, and it
does not satisfy the requirement to release child processes after each raster.

## Non-goals

- No year-level parallelism.
- No shared-memory candidate transfer.
- No dynamic worker auto-tuning.
- No changes to AEF extraction math, dequantization, normalization, or final
  output schema.
- No new command-line interface.
