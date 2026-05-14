---
name: step6-pipeline-overhaul
overview: Comprehensive refactor of `datapreparation/step6_fetch_GEE.py` and its 13 submodules under `datapreparation/utils/gee/` to fix correctness bugs, improve runtime robustness, simplify redundant code, and revisit three intentional-but-questionable design choices, with matching updates to `step6_planning.md` and test coverage.
todos:
  - id: tests-harness
    content: Set up `tests/step6/` directory with pytest configuration, fake `ee` operations API, fake clock, and helpers for seeding `progress.csv`
    status: completed
  - id: a1-partition-version
    content: "Priority A1: add `batch_size` to `compute_partition_version`, bump scheme to `p4`, update [datapreparation/utils/gee/config.py](datapreparation/utils/gee/config.py) lines 244-264, add unit test for fingerprint differentiation"
    status: completed
  - id: b2-version-strict
    content: "Priority B2: tighten `assert_partition_version_consistent` in [datapreparation/utils/gee/progress.py](datapreparation/utils/gee/progress.py) lines 164-176 to reject empty version rows; ships together with A1 because of migration semantics"
    status: completed
  - id: a5-progress-load-tolerant
    content: "Priority A5: make `ProgressStore.load` skip bad rows with warning, cap at 50 bad rows; update [datapreparation/utils/gee/progress.py](datapreparation/utils/gee/progress.py) lines 69-137; add strict flag for tests"
    status: completed
  - id: a3-transient-classifier
    content: "Priority A3: add `_is_transient_operation_error` in [datapreparation/utils/gee/operations.py](datapreparation/utils/gee/operations.py) and update scheduler exception handlers at lines 305-321 and 463-480 to not mark FAILED on transient errors; add `poll_transient_retry_limit` and `poll_transient_backoff_seconds` to RunConfig"
    status: in_progress
  - id: a4-list-operations-bounded
    content: "Priority A4: enforce `list_operations(limit=500)` in [datapreparation/utils/gee/operations.py](datapreparation/utils/gee/operations.py) lines 50-52; add per-iteration cache in scheduler `_operation_lookups`"
    status: pending
  - id: a2-orphan-scheduling
    content: "Priority A2: add `ProgressStore.in_flight_chunk_ids()`, union orphan ids with current chunks in `run_scheduler`, new `poll_orphan_in_flight_chunks`, update `all_chunks_terminal` to include orphans; update design doc §12"
    status: pending
  - id: b1-retry-backoff
    content: "Priority B1: add `next_retry_at` field to `ProgressEvent`, write it in `reschedule_failed_chunks`, skip in `submit_pending_chunks`; update [datapreparation/utils/gee/scheduler.py](datapreparation/utils/gee/scheduler.py) lines 485-529 and 532-654; update design §9, §10"
    status: pending
  - id: b3-dedup
    content: "Priority B3: deduplicate input points by `id` in [datapreparation/utils/gee/input.py](datapreparation/utils/gee/input.py) `read_input_points`; new `RunConfig.dedup_on_id`"
    status: pending
  - id: b5-coord-range
    content: "Priority B5: validate lon/lat ranges in `filter_years_and_utm_latitudes`; log dropped counts"
    status: pending
  - id: b6-description-strict
    content: "Priority B6: make `_parse_description_tokens` raise on malformed descriptions in [datapreparation/utils/gee/operations.py](datapreparation/utils/gee/operations.py) lines 185-188"
    status: pending
  - id: b7-b8-logging-fields
    content: "Priority B7 + B8: quote error messages, accept quoted values in `STEP6_LOG_FIELD_PATTERN`, remove `next_retry_count -> retry_count` rewrite and emit both fields explicitly"
    status: pending
  - id: b9-gse-band-order
    content: "Priority B9: assert GSE mosaic band count at scheduler init in [datapreparation/utils/gee/sources.py](datapreparation/utils/gee/sources.py); use `select(canonical)` before `rename`"
    status: pending
  - id: b10-b11-source-windows
    content: "Priority B10 + B11: factor `_year_window` and `_gse_year_window` helpers; document calendar semantics in docstrings and Chinese top comment"
    status: pending
  - id: b4-parse-tile-id
    content: "Priority B4: pass `tile_size_degrees` into `parse_tile_id` in [datapreparation/utils/gee/partition.py](datapreparation/utils/gee/partition.py) line 132; add round-trip test"
    status: pending
  - id: b12-client-init-guard
    content: "Priority B12: add `_initialized` guard in [datapreparation/utils/gee/client.py](datapreparation/utils/gee/client.py)"
    status: pending
  - id: c4-entry-point
    content: "Priority C4: add `datapreparation/__main__.py` shim; remove dual-import pattern in [datapreparation/step6_fetch_GEE.py](datapreparation/step6_fetch_GEE.py) lines 29-34; update design §14.1"
    status: pending
  - id: c1-c2-c3-config-logging-cleanup
    content: "Priority C1 + C2 + C3: consolidate top-level constants into `STEP6_USER_CONSTANTS`, move logger code to `datapreparation/utils/gee/_logging.py` with `Step6LoggerManager`, prune `STEP6_LOGGER_PREFIXES` to single entry"
    status: pending
  - id: c5-c6-scheduler-helpers
    content: "Priority C5 + C6: introduce `ProgressEventBuilder` in scheduler, extract shared `_get_attr` to `datapreparation/utils/gee/_helpers.py`"
    status: pending
  - id: c7-vectorize-partition
    content: "Priority C7: vectorize tile assignment in `build_chunks` using numpy; keep scalar `tile_for_lonlat` for tests"
    status: pending
  - id: c8-c9-misc
    content: "Priority C8 + C9: rename empty-frame helper; add schema-vs-sources contract test with mocked `ee.Image`"
    status: pending
  - id: d3-rename-operations
    content: "Priority D3: rename `operations.py` to `task_api.py`; update imports across [datapreparation/utils/gee/scheduler.py](datapreparation/utils/gee/scheduler.py), [datapreparation/utils/gee/__init__.py](datapreparation/utils/gee/__init__.py); update design §14"
    status: pending
  - id: d1-feature-year
    content: "Priority D1: add `year` to each feature's properties in [datapreparation/utils/gee/feature_collection.py](datapreparation/utils/gee/feature_collection.py); add `year` to selectors in [datapreparation/utils/gee/schema.py](datapreparation/utils/gee/schema.py) and [datapreparation/utils/gee/exporter.py](datapreparation/utils/gee/exporter.py); update design §7.5, §8"
    status: pending
  - id: d2-missing-data-signal
    content: "Priority D2: remove constant `unmask` fill in [datapreparation/utils/gee/sources.py](datapreparation/utils/gee/sources.py) and let null propagate (or use NaN/sentinel per band); update design §6.1"
    status: pending
  - id: validation-smoke
    content: "Re-run §16.3 smoke test: 50 points, DEM only, 1 year, `MAX_CONCURRENT_TASKS=1`; verify clean state machine progression"
    status: pending
  - id: validation-live
    content: "Run §16.6 live verification: real `data/GBIF_format` parquet, `BATCH_SIZE=5000`, 1+ hour continuous run, sustained `SUCCEEDED` appends"
    status: pending
isProject: false
---

# Step 6 GEE Pipeline: Comprehensive Refactoring Plan

This plan is the consolidation of the four parallel static reviews of [datapreparation/step6_fetch_GEE.py](datapreparation/step6_fetch_GEE.py) and the package under [datapreparation/utils/gee/](datapreparation/utils/gee/), cross-checked against the design document [step6_planning.md](step6_planning.md). Findings are split into:

- Priority A: correctness bugs that produce wrong results or unsafe resume.
- Priority B: robustness gaps that surface under bad inputs / weak network / large scale.
- Priority C: redundancy and naming cleanup.
- Priority D: three design choices that the design doc deliberately mandates but that you have asked to challenge.

Every item lists: location, current behavior, why it is wrong (or risky), proposed change with a concrete sketch, and validation. File paths and line numbers come from the source as of the review.

---

## 0. Guiding principles

- Every behavioral change ships with at least one unit test under `tests/` and, where it touches the scheduler state machine, a deterministic state-transition test using a fake operations API.
- All static checks and tests must run via `conda run -n mapping ...`, per [AGENTS.md](AGENTS.md).
- Module-top Chinese comment blocks under `datapreparation/` must be updated after each change to stay consistent with the actual flow, inputs, outputs and configurable parameters.
- The `partition_version` fingerprint scheme is bumped from `p3` to `p4` once anything in §2.A1 lands; old `progress.csv` files will refuse to resume against `p4` config (this is the intended "hard stop" per design §5).
- Design challenges (Priority D) require synchronized edits to [step6_planning.md](step6_planning.md); otherwise code drifts away from the spec.

---

## 1. Items confirmed against the design

Even though the user asked to challenge them, these were originally aligned with the design and need to be discussed before any change:

- Feature only carries `id`: [step6_planning.md](step6_planning.md) §8 pseudocode passes only `id_col/latitude_col/longitude_col` to `build_points_feature_collection`. Per-`chunk` year is already encoded in the source `image` (filtered to that year), so per-feature `year` was redundant. See Priority D1 for the challenge.
- `unmask(fill_value, False)` fallback when an image collection is empty: design §6.1 says "缺数据区域必须用 `unmask(...)` 或等价逻辑兜底, 避免点被漏采样". The current implementation uses a constant (often `0`). See Priority D2 for the challenge.
- File name `operations.py`: design §14.11 explicitly defines it as the "operations API and status translation" module. The reviewer's confusion (expecting reduceRegions to be there) is therefore a documentation concern, not a code error. See Priority D3 for the challenge.

---

## 2. Priority A: Correctness bugs (must fix)

### A1. `partition_version` does not include `batch_size`

Location: [datapreparation/utils/gee/config.py](datapreparation/utils/gee/config.py) lines 244-264 (`compute_partition_version`).

Current behavior:

```python
partition_descriptor = ":".join([
    "p3",
    "utm_x",
    f"tile={_stable_float_token(tile_size_degrees)}deg",
    f"utm_min={_stable_float_token(utm_latitude_min)}",
    f"utm_max={_stable_float_token(utm_latitude_max)}",
    f"sources={','.join(normalized_source_names)}",
])
return hashlib.sha1(partition_descriptor.encode("utf-8")).hexdigest()
```

Why it is wrong:

- `chunk_id = "{tile_id}_{year}_{source_name}_b{batch_idx:03d}"` from [datapreparation/utils/gee/partition.py](datapreparation/utils/gee/partition.py) line 238.
- A user rerunning with a different `BATCH_SIZE` produces the **same** `chunk_id` strings but with **different point membership**. Old `SUCCEEDED` events get reused as if they covered the new batch, silently skipping points that never ran. This is a false-positive resume.
- Design §5 mandates "用户改变 tile 大小、UTM 纬度范围或 tile id 规则时, version 必须变化". `batch_size` changes what each chunk contains, so it must change version. The design doc is just incomplete on this point.

Proposed change:

- Add `batch_size: int` to `compute_partition_version` and to the descriptor.
- Bump the scheme prefix to `p4` so old `progress.csv` files (carrying `p3*` versions) are rejected by `assert_partition_version_consistent` at startup, forcing a clean re-run.
- Add `batch_size` to the call site `RunConfig.partition_version` computed property.
- Update [step6_planning.md](step6_planning.md) §5 bullet list to add `BATCH_SIZE` to the list of fields that must invalidate the version.

Sketch:

```python
partition_descriptor = ":".join([
    "p4",
    "utm_x",
    f"tile={_stable_float_token(tile_size_degrees)}deg",
    f"utm_min={_stable_float_token(utm_latitude_min)}",
    f"utm_max={_stable_float_token(utm_latitude_max)}",
    f"batch={int(batch_size)}",
    f"sources={','.join(normalized_source_names)}",
])
```

Validation: unit test asserts that two configs differing only in `batch_size` produce different fingerprints, and that a fingerprint of `p3*` triggers `assert_partition_version_consistent` rejection.

### A2. Orphan in-flight tasks for chunks not in the current run

Location: [datapreparation/utils/gee/scheduler.py](datapreparation/utils/gee/scheduler.py) lines 202-261 (`run_scheduler`), 265-380 (`reconcile_in_flight_tasks`), and [datapreparation/utils/gee/progress.py](datapreparation/utils/gee/progress.py) lines 154-161 (`latest_by_chunk`).

Current behavior:

- `reconcile_in_flight_tasks` scans the **entire** progress file once at startup (line 267-269) and may write events for any chunk id present there.
- The main loop only computes `latest = progress.latest_by_chunk(chunks)` where `chunks` is this run's chunk list (line 249-251). Anything not in this run's `chunks` is invisible to subsequent `poll_in_flight_chunks`, `reschedule_failed_chunks`, and `all_chunks_terminal`.
- Result: if a previous run had `SUBMITTED`/`RUNNING` chunks that are not regenerated this run (e.g. user narrows `YEAR_LIST` or `SOURCE_NAMES`), those tasks are never polled to their terminal state. `all_chunks_terminal` returns true based only on current `chunks`, so the scheduler exits while orphan GEE tasks keep consuming quota.

Why it is wrong:

- The progress table is the source of truth for in-flight tasks; ignoring them silently leaks running tasks and corrupts `progress.csv` consistency on the next run.

Proposed change:

- Add a `ProgressStore.in_flight_chunk_ids()` helper that returns chunk ids whose latest event status is in `{SUBMITTED, RUNNING}` across the whole table (not filtered by current `chunks`).
- In `run_scheduler`, before the main loop, union `chunk_ids = set(chunk.chunk_id for chunk in chunks) | progress.in_flight_chunk_ids()` and create a "tracking set" used by both `latest_by_chunk` and `all_chunks_terminal`.
- For orphan chunk ids that have no corresponding `Chunk` object: do not attempt to `submit` or `reschedule`; only `poll` until terminal. Add a separate helper `poll_orphan_in_flight_chunks` that takes only `chunk_id` strings and walks them through `get_operation` until terminal.
- `all_chunks_terminal` is updated to require both the current chunks and the orphan set to be terminal.
- Document the new behavior in [step6_planning.md](step6_planning.md) §12.

Sketch:

```python
def run_scheduler(config):
    ...
    chunks = build_chunks(...)
    chunk_ids_current = {c.chunk_id for c in chunks}
    orphan_ids = progress.in_flight_chunk_ids() - chunk_ids_current

    reconcile_in_flight_tasks(progress=progress, config=config)

    while True:
        latest = progress.latest_by_chunk_ids(chunk_ids_current | orphan_ids)
        if all_chunks_terminal_by_ids(chunk_ids_current | orphan_ids, latest):
            break
        poll_in_flight_chunks(progress=progress, latest=latest, config=config)
        # Reschedule and submit only iterate `chunks`, not orphans.
        reschedule_failed_chunks(progress=progress, chunks=chunks, latest=latest, config=config)
        submit_pending_chunks(progress=progress, chunks=chunks, latest=latest, config=config)
        sleep(config.poll_interval_seconds)
```

Validation: unit test seeds `progress.csv` with a `SUBMITTED` row whose `chunk_id` is not produced by the current `build_chunks`, then asserts that `run_scheduler` polls it until terminal and only exits when both current chunks and the orphan are terminal.

### A3. Transient errors during poll/reconcile are written as `FAILED`

Location: [datapreparation/utils/gee/scheduler.py](datapreparation/utils/gee/scheduler.py) lines 305-321 (`reconcile_in_flight_tasks` exception path) and 463-480 (`poll_in_flight_chunks` exception path).

Current behavior:

- Any exception raised by `operations.get_operation(operation_name)` (network reset, 429 quota, transient `googleapiclient.errors.HttpError`, JSON parse failure) is caught and `status = "FAILED"` with `error_message = str(exc)` is appended to `progress.csv`.
- The next loop iteration sees the FAILED event and `reschedule_failed_chunks` increments `retry_count`. A user's retry budget can be burned by a single multi-minute network outage.

Why it is wrong:

- A long-running GEE batch task that is still queued/running on the server is not failed just because polling it failed locally. The local FAILED record is a lie, and the orphan task remains alive on the server, eventually showing up again in `list_operations`.
- Design §9 defines `FAILED` as "GEE 终态失败或提交阶段异常". Transient poll errors do not match either.

Proposed change:

- Introduce a small classifier `_is_transient_operation_error(exc) -> bool` in `operations.py`. Match by exception type and HTTP status: `socket.timeout`, `ConnectionError`, `googleapiclient.errors.HttpError` with status in `{429, 500, 502, 503, 504}`, `ee.EEException` whose message contains `"timed out"` / `"deadline exceeded"` / `"quota"`.
- On transient errors during poll/reconcile, **do not** append a FAILED row. Instead:
  - Log `phase=poll_transient_error chunk_id=... attempts=N error=...` at WARNING.
  - Sleep for a short configurable backoff (see B1) before continuing.
  - Track the consecutive transient count per `chunk_id` in memory; if it crosses a threshold (default 10), then escalate to FAILED with `error_message="poll exceeded transient retry budget: <last error>"`.
- On non-transient errors (auth failed, project not found, bad operation name), still append FAILED.
- Add a new config field `RunConfig.poll_transient_retry_limit: int = 10` and `RunConfig.poll_transient_backoff_seconds: float = 5.0`.

Validation: unit test that feeds a fake `get_operation` raising `HttpError(429)` 9 times then succeeding asserts no FAILED row is written and the final status reflects the successful poll. A test feeding 11 consecutive 429s asserts a FAILED row with the transient escalation message.

### A4. `list_operations(limit=None)` pulls the entire account history every cycle

Location: [datapreparation/utils/gee/operations.py](datapreparation/utils/gee/operations.py) lines 50-52 (`list_operations`); called from [datapreparation/utils/gee/scheduler.py](datapreparation/utils/gee/scheduler.py) lines 127-154 (`_operation_lookups`), 392-397 (`poll_in_flight_chunks`), and again in `reconcile_in_flight_tasks`.

Current behavior:

- `_operation_lookups` triggers a full account-wide `list_operations` whenever any in-flight task lacks `operation_name`. Each iteration of the main loop can re-trigger this.

Why it is wrong:

- On large accounts this is slow and counts against the GEE request quota. Combined with transient-as-FAILED above, a slow listing also lengthens the window where the scheduler does nothing useful.
- Design §12 explicitly says `ee.data.listOperations(limit=...)` with a limit. The current `limit=None` violates the design.

Proposed change:

- Change `list_operations` default to `limit=500` and require an explicit value from callers; remove `limit is None` branch.
- Cache the listing inside a single scheduler iteration: `_operation_lookups` becomes a method that takes the in-flight list and a TTL, and short-circuits if the cache is fresh (default TTL = one poll interval).
- Only call `list_operations` if at least one in-flight task is missing `operation_name`. Today the call is guarded but the cache lifetime is per call, not per iteration.
- Add config field `RunConfig.operations_list_limit: int = 500`.

Validation: unit test patches `operations.list_operations` and asserts it is called at most once per scheduler iteration even with multiple orphan tasks; asserts it is called zero times when all in-flight rows already carry `operation_name`.

### A5. `ProgressStore.load` cannot tolerate dirty rows and ambiguous integer fields

Location: [datapreparation/utils/gee/progress.py](datapreparation/utils/gee/progress.py) lines 69-111 (`_build_event_payload`, `_coerce_int`) and lines 122-137 (`load`).

Current behavior:

- `_coerce_int` raises `ValueError` if `value` is empty string or non-numeric. The schema requires int fields like `utm_epsg`, `year`, `batch_idx`, `num_points`, `retry_count`.
- If a row is partially written (process killed mid-append), its integer columns can be `""`, breaking `load`.
- `_build_event_payload` also rejects any unknown `status` string, so a corrupted final character on the last row can fail the entire load.

Why it is wrong:

- Append-only logs are supposed to be tolerant of last-row corruption. A single bad row breaks resume.
- Even the empty string for `partition_version` is later treated as missing (see B2), but the load step blows up before B2 can act.

Proposed change:

- Wrap the per-row parse in a try/except. On any parse error, log `phase=progress_skip_bad_row line_no=... error=...` at WARNING and skip the row.
- Maintain a top-level counter; if the bad-row count exceeds 1, log a summary warning at end of load. If it exceeds a small threshold (e.g. 50), raise to avoid silently dropping legitimate state.
- `_coerce_int` returns `None` for empty strings; the caller decides whether `None` is acceptable for that field.
- Add a `ProgressStore.load(..., strict: bool = False)` flag so tests can exercise the strict path.

Validation: unit test with a `progress.csv` whose final row is truncated mid-write asserts that load succeeds and emits the warning; with 60 bad rows asserts that load raises.

---

## 3. Priority B: Robustness improvements

### B1. No retry backoff between client-side reschedules

Location: [datapreparation/utils/gee/scheduler.py](datapreparation/utils/gee/scheduler.py) lines 485-529 (`reschedule_failed_chunks`) and 532-654 (`submit_pending_chunks`).

Current behavior:

- A `FAILED` event is immediately transitioned to `NEW` and resubmitted within the same scheduler iteration; the only throttle is `submit_sleep_seconds` (default 1s) between submits.
- Multiple chunks failing simultaneously on the same root cause (quota, transient network) form an immediate retry storm.

Proposed change:

- Add a new field `ProgressEvent.next_retry_at: Optional[str]` (UTC ISO). When `reschedule_failed_chunks` transitions FAILED -> NEW, write `next_retry_at = now + backoff(retry_count)`. `backoff(n) = min(submit_sleep_seconds * 2**n, 600)` capped at 10 minutes.
- `submit_pending_chunks` skips chunks whose latest event `next_retry_at` is in the future.
- Update [step6_planning.md](step6_planning.md) §9 to mention backoff and §10 to add `next_retry_at` to the schema.

Validation: fake clock test verifies that after 3 consecutive failures the chunk is not resubmitted until at least `submit_sleep_seconds * 8` seconds later.

### B2. `assert_partition_version_consistent` silently accepts empty version rows

Location: [datapreparation/utils/gee/progress.py](datapreparation/utils/gee/progress.py) lines 164-176.

Current behavior:

- Only rejects if `event.partition_version` is non-empty and unequal. Rows where `partition_version == ""` (older logs, partial writes) are tolerated.

Why it is risky:

- After A1's `p3 -> p4` bump, any row not carrying the new version becomes a silent landmine. We want hard failure to force a clean re-run.

Proposed change:

- Treat empty `partition_version` as inconsistent and raise `PartitionVersionMismatch` with a list of offending row line numbers.
- The error message must instruct the user to delete `progress.csv` and rerun, mirroring design §12.

Validation: unit test asserts that a single empty `partition_version` row blocks startup.

### B3. Duplicate `id` not deduplicated across multi-parquet inputs

Location: [datapreparation/utils/gee/input.py](datapreparation/utils/gee/input.py) `read_input_points` lines 152-184.

Current behavior:

- Multiple parquet files are concatenated without dedup. Duplicate `id` across files all enter chunking and feature collection.

Why it is risky:

- Duplicate points produce duplicate rows in Drive CSV; downstream join keys break.

Proposed change:

- After `concat`, call `df.drop_duplicates(subset=["id"], keep="first")`. Count dropped rows and log `phase=input_dedup duplicate_count=...`.
- Add config flag `RunConfig.dedup_on_id: bool = True` so the behavior can be turned off if needed.

Validation: unit test with two parquet files sharing an `id` confirms it appears once.

### B4. `parse_tile_id` hardcodes `tile_size_degrees = 1.0`

Location: [datapreparation/utils/gee/partition.py](datapreparation/utils/gee/partition.py) `parse_tile_id` line 132.

Current behavior:

- `Tile` instances reconstructed from a tile id string always carry `tile_size_degrees=DEFAULT_TILE_SIZE_DEGREES` even if the original run used a different `TILE_SIZE_DEGREES`.

Proposed change:

- Take `tile_size_degrees: float` as a required argument; callers pass `config.tile_size_degrees`.
- Add an asserting test that round-trips `(utm_epsg, lat_floor, lon_floor) -> format_tile_id -> parse_tile_id` is identity under a non-1 tile size.

### B5. Latitude/longitude range not validated

Location: [datapreparation/utils/gee/input.py](datapreparation/utils/gee/input.py) `filter_years_and_utm_latitudes` lines 139-141.

Current behavior:

- Only `lat ∈ [utm_latitude_min, utm_latitude_max]` is enforced; `lon` is unchecked.

Proposed change:

- Drop rows with `lon` outside `[-180, 180]` or `lat` outside `[-90, 90]` before the UTM filter.
- Log dropped counts per category at INFO.

### B6. `_parse_description_tokens` silently sets `retry_count=0`

Location: [datapreparation/utils/gee/operations.py](datapreparation/utils/gee/operations.py) `_parse_description_tokens` lines 185-188.

Current behavior:

- If `task_description` does not match `<chunk>_r<digits>`, `retry_count` is parsed as 0 with no warning.

Proposed change:

- Raise `ValueError("unrecognized task description: %s")` and let the caller decide. `extract_submitted_task` already validates `description`; nothing else should accept malformed descriptions.

### B7. `STEP6_LOG_FIELD_PATTERN` cannot parse fields whose values contain spaces

Location: [datapreparation/step6_fetch_GEE.py](datapreparation/step6_fetch_GEE.py) lines 41-43.

Current behavior:

```python
STEP6_LOG_FIELD_PATTERN = re.compile(
    r"(?P<key>[A-Za-z_][A-Za-z0-9_]*)=(?P<value>\S*)"
)
```

- `error_message=connection reset` is parsed as `error_message=connection`. The remainder dangles into the next field.

Proposed change:

- Make all loggers either avoid raw `key=value` for free-text fields (e.g. log `error_message_b64=...` base64 encoded) or always quote: `key="value with spaces"`.
- Update the pattern to accept quoted values: `key=(?:"([^"]*)"|(\S*))`.
- Adjust all sites emitting `error_message=` to quote.

### B8. `next_retry_count` -> `retry_count` rename is an implicit contract

Location: [datapreparation/step6_fetch_GEE.py](datapreparation/step6_fetch_GEE.py) lines 107-108 inside `_format_step6_log_message`.

Current behavior:

- Any log message that includes `next_retry_count=` gets that key rewritten to `retry_count`. Today only `reschedule_scheduled` emits it; if a new phase ever borrows the field name, the user-visible log will lie.

Proposed change:

- Replace the implicit rename with an explicit per-phase whitelist. The formatter takes a phase from the message and applies a phase-specific projection (defined as a module-level dict).
- Alternatively, simply log both `retry_count_current=` and `retry_count_next=` in `reschedule_scheduled` and remove the rewrite entirely. (Recommended; simpler.)

### B9. GSE mosaic relies on implicit band order matching `A00..A63`

Location: [datapreparation/utils/gee/sources.py](datapreparation/utils/gee/sources.py) `_build_gse_image` lines 141-148, plus the `SOURCE_OUTPUT_COLUMNS["GSE"]` definition in [datapreparation/utils/gee/schema.py](datapreparation/utils/gee/schema.py) lines 24-25.

Current behavior:

- `image = collection.mosaic().rename(list(output_bands))` assumes mosaic output bands are in the same order as `A00..A63` in `output_bands`.

Why it is risky:

- If the source collection ever publishes bands in a different order, the rename silently mismatches semantics (e.g. embedding dimension 12 ends up under name `A03`).

Proposed change:

- Call `mosaic.bandNames().size()` server-side and `getInfo()` once at scheduler startup (one-off init check) to verify it equals 64. If not, raise.
- Or, more defensively, do `mosaic.select(canonical_band_names)` where `canonical_band_names` is the documented embedding band order from the dataset, and only then rename. Capture canonical names in `sources.py` as a private constant `_GSE_NATIVE_BAND_NAMES`.
- The check itself only runs once per process to avoid extra request cost.

### B10. `filterDate` end-point semantics not asserted

Location: [datapreparation/utils/gee/sources.py](datapreparation/utils/gee/sources.py) `_build_percentile_image` lines 212-217 (year_start to year+1-01-01) and `_build_dynamic_world_image` lines 251-257.

Current behavior:

- Inclusive vs exclusive end point depends on the EE API. The current intervals (year-01-01 to year+1-01-01) read as "include the year, exclude next year's first instant". This is fine but is not documented in the code.

Proposed change:

- Add a docstring to each `_build_*` function stating the year window in plain language.
- Add a single tested helper `_year_window(year)` so all source builders share a definition. Different windows (GSE's 12-month rolling vs calendar year) get their own helpers.

### B11. GSE time window `year-1-12-01` to `year-12-01` not documented

Location: [datapreparation/utils/gee/sources.py](datapreparation/utils/gee/sources.py) `_build_gse_image` lines 141-147.

Current behavior:

- Matches design §6.2 ("上一年 12-01 至本年 12-01") but the rationale is not clear in the code.

Proposed change:

- Move the literal date construction into a `_gse_year_window(year)` helper with a docstring quoting the dataset spec.
- Cross-reference in the Chinese top comment of `sources.py`.

### B12. `client.py` does not guard against repeated `ee.Initialize`

Location: [datapreparation/utils/gee/client.py](datapreparation/utils/gee/client.py) lines 65-75 (`initialize_ee`).

Current behavior:

- `ee.Initialize(project=...)` runs unconditionally. Today only `run_scheduler` calls it once; future callers (tests, child scripts) may double-init.

Proposed change:

- Add a module-level `_initialized: bool` flag; if `True` and the project matches the last init, skip. If the project differs, raise.

---

## 4. Priority C: Code quality and redundancy cleanup

### C1. Top-level constants vs `RunConfig` fields are a 1:1 manual mapping

Location: [datapreparation/step6_fetch_GEE.py](datapreparation/step6_fetch_GEE.py) lines 50-74 (constants) and lines 195-240 (`build_config`).

Current behavior:

- 22 module-level constants are individually copied into `RunConfig` kwargs. Adding or renaming a parameter requires three edits (constant, kwarg, RunConfig field).

Proposed change:

- Replace constants with a single `STEP6_USER_CONSTANTS: dict[str, Any]` at module top with a typed schema and inline comments per AGENTS.md.
- `build_config()` becomes `RunConfig(**STEP6_USER_CONSTANTS, ...)` with only the derived fields (`progress_log_path`, `partition_version`) computed locally.

### C2. Logger helpers and handler bookkeeping can be consolidated

Location: [datapreparation/step6_fetch_GEE.py](datapreparation/step6_fetch_GEE.py) lines 77-192 (`_Step6LogFilter`, `_Step6Formatter`, `_format_step6_log_message`, `_step6_loggers`, `_remove_step6_handlers`, `configure_logging`).

Current behavior:

- Six private helpers plus two classes; handlers are tagged with `_step6_handler = True` to allow removal.

Proposed change:

- Collapse into a single `Step6LoggerManager` class with `setup()` / `teardown()` and an internal handler registry.
- Move the implementation to a new small file `datapreparation/utils/gee/_logging.py` so the entry script stays under 100 lines for the orchestration part.

### C3. `STEP6_LOGGER_PREFIXES` lists both `utils.gee` and `datapreparation.utils.gee`

Location: [datapreparation/step6_fetch_GEE.py](datapreparation/step6_fetch_GEE.py) line 38.

Current behavior:

- Dual entries exist to cover both import paths (relative inside the package and absolute when run as a script).

Proposed change:

- After C4 below makes import path deterministic, prune to a single prefix `datapreparation.utils.gee`.

### C4. Dual-import pattern `try: from .utils ... except ImportError: from utils ...`

Location: [datapreparation/step6_fetch_GEE.py](datapreparation/step6_fetch_GEE.py) lines 29-34.

Current behavior:

- The try/except imports load possibly two distinct class objects across processes, breaking `isinstance` and confusing static analysis.

Proposed change:

- Provide a `__main__.py` shim in `datapreparation/` so that `python -m datapreparation.step6_fetch_GEE` is the only entry point.
- Drop the `try/except` and always use the relative import path.
- Update [step6_planning.md](step6_planning.md) §14.1 to document the run command.

### C5. Scheduler `_event_kwargs_for_chunk` / `_event_kwargs_from_event` / `_event_log_context` / `_chunk_log_context` overlap

Location: [datapreparation/utils/gee/scheduler.py](datapreparation/utils/gee/scheduler.py) lines 44-101 and 173-198.

Current behavior:

- Four small helpers each assemble overlapping `chunk_id/year/num_points/retry_count` payloads. Some logs emit `year`, others omit it (e.g. `submit_start` at line 560-567).

Proposed change:

- Introduce a `ProgressEventBuilder` dataclass with `from_chunk(chunk)`, `with_status(new_status)`, `with_operation(task)`, `to_event()` and `to_log_kv()` methods.
- All scheduler functions go through the builder; phase-specific differences are explicit method calls.

### C6. `_get_attr` is duplicated across input/partition modules

Location: [datapreparation/utils/gee/input.py](datapreparation/utils/gee/input.py) (top-of-file helper) and [datapreparation/utils/gee/partition.py](datapreparation/utils/gee/partition.py) lines 43-48.

Current behavior:

- The same `_get_attr` is reimplemented in each module to support both Pydantic models and namespace-like objects.

Proposed change:

- Move into `datapreparation/utils/gee/_helpers.py` and import in both places. Mark `__all__` so other modules do not accidentally rely on it.

### C7. Per-row Python loop for tile assignment is slow

Location: [datapreparation/utils/gee/partition.py](datapreparation/utils/gee/partition.py) `build_chunks` lines 203-217.

Current behavior:

- For every input point, Python calls `tile_for_lonlat`, building a `dict` per row.

Proposed change:

- Vectorize: compute `lat_floor`, `lon_floor`, and `utm_epsg` columns with `numpy` (`np.floor`, `(lon + 180) // 6 + 1`, sign-of-lat branch via `np.where`), then groupby. Keep `tile_for_lonlat` for scalar callers and tests.

### C8. `_empty_points_frame` is a thin helper used twice

Location: [datapreparation/utils/gee/input.py](datapreparation/utils/gee/input.py) lines 148-150 and 178-180.

Current behavior:

- Manual creation of an empty `pd.DataFrame` with the canonical four-column dtype.

Proposed change:

- Keep but rename to `make_empty_points_frame` and put a docstring on the canonical schema.

### C9. `schema.py` does not assert `SOURCE_OUTPUT_COLUMNS` matches `sources.py`

Location: [datapreparation/utils/gee/schema.py](datapreparation/utils/gee/schema.py) lines 24-29 and [datapreparation/utils/gee/sources.py](datapreparation/utils/gee/sources.py) per-source `_build_*` functions.

Current behavior:

- Adding a band in `sources.py` without updating `schema.py` raises only when `build_source_image` runs.

Proposed change:

- Add a startup test that constructs each supported source with a sentinel year and tile geometry (mocked), gets `image.bandNames().getInfo()` only in a smoke-test path, and asserts equality with `SOURCE_OUTPUT_COLUMNS`. For the unit tests, mock `ee.Image` to return the registered bands so we can assert without hitting EE.

---

## 5. Priority D: Design challenges (require [step6_planning.md](step6_planning.md) updates)

You opted to challenge all three. Each item below requires a design doc edit before code changes.

### D1. Add `year` attribute to each Feature

Current design: [step6_planning.md](step6_planning.md) §8 pseudocode passes only `id/lat/lon`; the image is already filtered to the chunk year.

Why challenge it:

- Per-feature `year` makes Drive CSVs self-describing even without the chunk_id-encoded filename.
- Future cross-year aggregates in step7 do not need to re-parse `chunk_id` to recover the year.

Proposed change:

- [datapreparation/utils/gee/feature_collection.py](datapreparation/utils/gee/feature_collection.py) lines 43-62 (`build_points_feature_collection`): accept `year: int | None = None` and, when provided, add `"year": int(year)` to each feature's properties.
- [datapreparation/utils/gee/exporter.py](datapreparation/utils/gee/exporter.py) `build_sampled_feature_collection`: pass `year=chunk.year` and add `"year"` to `selectors`.
- [datapreparation/utils/gee/schema.py](datapreparation/utils/gee/schema.py) `selectors_for_source` becomes `["id", "year", *bands]`.
- [step6_planning.md](step6_planning.md) §7.5 and §8 updated to show `"year"` immediately after `"id"`.

Risk: increases feature payload slightly and changes CSV column order. The version bump in A1 already invalidates old `progress.csv`, so users will start from a clean state.

### D2. Replace constant `unmask` sentinel with proper missing-data signaling

Current design: [step6_planning.md](step6_planning.md) §6.1 mandates `unmask(...)` to avoid missing samples, with no preference on fill value.

Why challenge it:

- Filling with `0` conflates "no observation" with valid zero (e.g. DEM sea level, DynamicWorld water class = 0, GSE embedding component = 0). Downstream stats can be biased.

Proposed change:

- Replace `unmask(fill_value, False)` with `unmask(ee.Image.constant(NA_SENTINEL))` where `NA_SENTINEL` is a band-specific value documented in `schema.py`:
  - Floating-point bands: `NaN`.
  - Integer bands (`LAND`): a chosen sentinel (e.g. `-1`) and a parallel `LAND_valid` mask band, or store as float to retain `NaN`.
- Alternatively (preferred): drop the `unmask` step entirely and rely on `reduceRegions` allowing nulls. In Drive CSV, null cells render as empty strings, which downstream pandas reads as `NaN` naturally. The design change in §6.1 becomes "缺数据区域必须保留为空 cell (null)，下游负责区分 0 与缺失".
- Update [step6_planning.md](step6_planning.md) §6.1 accordingly.

Validation: smoke test on a tile known to be partially outside an image collection (e.g. polar tile for Landsat) confirms the resulting CSV has empty cells, not 0.

### D3. Rename `operations.py` to make its scope clearer

Current design: [step6_planning.md](step6_planning.md) §14.11 names it `operations.py` for "GEE Operations API".

Why challenge it:

- Reviewers consistently mistake this file for "GIS raster operations" (reduceRegions, UTM math). Renaming reduces onboarding friction.

Proposed change:

- Rename to `task_api.py` (preferred) or `operations_api.py`. Update all imports:
  - [datapreparation/utils/gee/scheduler.py](datapreparation/utils/gee/scheduler.py) imports.
  - [datapreparation/utils/gee/__init__.py](datapreparation/utils/gee/__init__.py) (nothing currently re-exports it, but worth checking).
- Update [step6_planning.md](step6_planning.md) §14 and the diagram in §14.

Validation: `ruff check` and a `python -m py_compile` pass after the rename; integration smoke test still runs end-to-end.

---

## 6. Implementation order

The order matters because A1 invalidates `progress.csv`, B2 enforces that invalidation strictly, and C4 changes the entry point.

1. Land Priority A in this order (each behind its own commit and PR):
   1. A1 `partition_version` includes `batch_size` + `p3 -> p4` bump.
   2. B2 strict `partition_version` (lands together with A1 because they share the migration semantics).
   3. A5 `ProgressStore.load` tolerates bad rows.
   4. A3 transient classifier.
   5. A4 bounded `list_operations` + cache.
   6. A2 orphan-aware scheduling.
2. Land Priority B fixes that touch behavior:
   1. B1 retry backoff (adds field; needs A5 already in place so the new field is gracefully tolerated by old logs).
   2. B3 dedup on id.
   3. B5 lat/lon range.
   4. B6 description token strictness.
   5. B7 logging field pattern + quoting.
   6. B8 retry rename removal.
   7. B9 GSE band order guard.
   8. B10/B11 source time-window helpers.
   9. B12 client init guard.
3. Land Priority C cleanup:
   1. C4 dual-import / `__main__.py` shim (needed before C2/C3).
   2. C1 constants dict.
   3. C2 logger consolidation.
   4. C3 prune prefixes.
   5. C5 scheduler builder.
   6. C6 shared `_get_attr`.
   7. C7 vectorized partition.
   8. C8 helper naming.
   9. C9 schema vs sources contract test.
4. Land Priority D design challenges (each requires `step6_planning.md` updates first):
   1. D3 rename (low risk; lands first to unblock further reviews).
   2. D1 add `year` to features.
   3. D2 missing-data signal.
5. Re-run validations §16.1, §16.2, §16.3 of the design doc. After everything is in, run the §16.6 long-stability validation: 1+ hour live run with the production `BATCH_SIZE=5000`.

After each step, re-check and update the Chinese top comments in `datapreparation/` modules to match the new behavior, per AGENTS.md.

---

## 7. Testing strategy

New tests, all runnable via `conda run -n mapping python -m pytest tests/`:

- `tests/step6/test_partition_version.py`: covers A1, B2.
- `tests/step6/test_progress_store.py`: covers A5, B1's new field, B2.
- `tests/step6/test_scheduler_state_machine.py`: covers A2, A3 (with fake `get_operation`), B1 backoff, B8 logging.
- `tests/step6/test_operations_classifier.py`: covers A3 transient classifier and A4 list bounding.
- `tests/step6/test_input.py`: covers B3 dedup, B5 lat/lon range.
- `tests/step6/test_partition.py`: covers B4 `parse_tile_id`, C7 vectorized output equivalence.
- `tests/step6/test_schema_sources_contract.py`: covers C9, B9 with mocked `ee.Image`.
- `tests/step6/test_feature_collection.py`: covers D1.
- `tests/step6/test_logging.py`: covers B7, B8, C1, C2.

Smoke tests still follow §16.3 of the design doc (50 points, DEM, 1 year, `MAX_CONCURRENT_TASKS = 1`).

Live verification per §16.6 stays unchanged.

---

## 8. Files touched (summary)

- [datapreparation/step6_fetch_GEE.py](datapreparation/step6_fetch_GEE.py): C1, C2, C3, C4.
- [datapreparation/utils/gee/__init__.py](datapreparation/utils/gee/__init__.py): re-exports updated after D3 rename and C2 split.
- [datapreparation/utils/gee/client.py](datapreparation/utils/gee/client.py): B12.
- [datapreparation/utils/gee/config.py](datapreparation/utils/gee/config.py): A1, A3 (new fields), A4 (new field), B1 (new field), B3 (new field).
- [datapreparation/utils/gee/models.py](datapreparation/utils/gee/models.py): B1 `next_retry_at` field.
- [datapreparation/utils/gee/schema.py](datapreparation/utils/gee/schema.py): D1 selectors, D2 sentinel constants, C9 contract test entry.
- [datapreparation/utils/gee/input.py](datapreparation/utils/gee/input.py): B3, B5, C6, C8.
- [datapreparation/utils/gee/partition.py](datapreparation/utils/gee/partition.py): B4, C6, C7.
- [datapreparation/utils/gee/feature_collection.py](datapreparation/utils/gee/feature_collection.py): D1.
- [datapreparation/utils/gee/sources.py](datapreparation/utils/gee/sources.py): B9, B10, B11, D2.
- [datapreparation/utils/gee/exporter.py](datapreparation/utils/gee/exporter.py): D1 (selectors), D2 propagation.
- [datapreparation/utils/gee/operations.py](datapreparation/utils/gee/operations.py): A3 classifier, A4 limit, B6 strictness, D3 rename to `task_api.py`.
- [datapreparation/utils/gee/progress.py](datapreparation/utils/gee/progress.py): A5, B1, B2.
- [datapreparation/utils/gee/scheduler.py](datapreparation/utils/gee/scheduler.py): A2, A3, A4 cache, B1 backoff, B8 rename removal, C5 builder.
- New: `datapreparation/utils/gee/_helpers.py` (C6), `datapreparation/utils/gee/_logging.py` (C2), `datapreparation/__main__.py` (C4).
- [step6_planning.md](step6_planning.md): §5 (A1), §6.1 (D2), §7.5 + §8 (D1), §9 (B1), §10 (`next_retry_at`), §12 (A2), §14 (D3 rename).
- `tests/step6/*`: see §7 above.

---

## 9. Open questions to confirm before coding

- The `ProgressStore.load` strict threshold (current draft: warn up to 50 bad rows, raise beyond). Acceptable to you?
- The transient retry limit (current draft: 10 consecutive transient errors per chunk before escalating to FAILED). Acceptable to you?
- The new file name for `operations.py`: `task_api.py` (preferred) vs `operations_api.py`?
- The replacement strategy for `unmask`: drop unmask entirely (CSV cells become empty) vs use `NaN` sentinel for floats and per-band sentinel for ints?