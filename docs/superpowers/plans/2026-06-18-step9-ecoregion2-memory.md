# Step9 Ecoregion2 Memory Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reduce DuckDB memory pressure in `datapreparation/step9_tag_ecoregion2.py` by avoiding the duplicate per-tile spatial join caused by pre-counting rows before parquet writes.

**Architecture:** Preserve the existing tile-based DuckDB pipeline, output schema, and zero-match behavior. Replace `COUNT(*)`-then-`COPY` with one atomic `COPY ... RETURN_STATS` call, using DuckDB's returned written row count to keep non-empty tile files and delete empty temporary output files.

**Tech Stack:** Python, DuckDB 1.5 spatial extension, Parquet, pytest, ruff, `conda run -n mapping`.

---

## File Structure

- Modify: `datapreparation/step9_tag_ecoregion2.py`
  - Keep `copy_query_to_parquet_if_non_empty()` as the public helper.
  - Keep `count_query_rows()` only if existing tests still use it; the write path must not call it.
  - Use `COPY ... (FORMAT PARQUET, RETURN_STATS)` to get the written row count.
- Modify: `tests/test_step9_tag_ecoregion2.py`
  - Add regression coverage proving the write helper no longer calls `count_query_rows()`.
  - Add or adjust empty-result coverage so zero-row temporary parquet files are deleted and stale final files are removed.

## Shared Requirements

- Do not add CLI arguments.
- Do not use pandas in the production data path.
- Do not import helpers from `datapreparation/step9_tag_ecoregion.py`.
- Do not change output columns or tile file naming.
- Preserve atomic writes through a hidden temporary parquet followed by `replace()`.
- Preserve behavior where zero-match tiles leave no output file.
- Do not commit changes; this working tree already contains user/untracked work.
- All Python checks and tests must use the `mapping` Conda environment.
- Use this command shape for checks:

```bash
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m pytest tests/test_step9_tag_ecoregion2.py'
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m ruff check datapreparation/step9_tag_ecoregion2.py tests/test_step9_tag_ecoregion2.py'
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m py_compile datapreparation/step9_tag_ecoregion2.py'
```

## Task 1: Replace Pre-Counted Tile Writes

**Files:**
- Modify: `tests/test_step9_tag_ecoregion2.py`
- Modify: `datapreparation/step9_tag_ecoregion2.py`

- [ ] **Step 1: Write the failing no-precount regression test**

Add a focused test near the existing `copy_query_to_parquet_if_non_empty()` / tile-processing tests:

```python
def test_copy_query_to_parquet_if_non_empty_does_not_precount_query(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    con = step9.create_duckdb_connection()
    try:
        output_file = tmp_path / "non_empty.parquet"

        def fail_if_called(*_args, **_kwargs):
            raise AssertionError("count_query_rows should not be called")

        monkeypatch.setattr(step9, "count_query_rows", fail_if_called)

        result = step9.copy_query_to_parquet_if_non_empty(
            con,
            'SELECT 1::INTEGER AS "id"',
            output_file,
        )

        assert result == output_file
        assert output_file.exists()
        assert con.execute(
            'SELECT "id" FROM read_parquet(?)',
            [str(output_file)],
        ).fetchall() == [(1,)]
    finally:
        con.close()
```

- [ ] **Step 2: Run the new test and confirm RED**

Run:

```bash
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m pytest tests/test_step9_tag_ecoregion2.py::test_copy_query_to_parquet_if_non_empty_does_not_precount_query -q'
```

Expected: FAIL because the current implementation calls `count_query_rows()`.

- [ ] **Step 3: Implement single-pass `COPY RETURN_STATS`**

Change `copy_query_to_parquet_if_non_empty()` so it:

1. Creates the output directory.
2. Writes to the existing hidden temporary parquet path using:

```sql
COPY (
    <query_sql>
)
TO ?
(FORMAT PARQUET, RETURN_STATS)
```

3. Reads the returned written row count from the first result row.
4. If row count is zero:
   - delete the temporary parquet if it exists;
   - delete `output_file` if a stale file exists;
   - return `None`.
5. If row count is greater than zero:
   - replace the final output path with the temporary parquet;
   - return `output_file`.
6. On exceptions, delete the temporary parquet and re-raise.

Do not call `count_query_rows()` from this function.

- [ ] **Step 4: Run focused tests**

Run:

```bash
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m pytest tests/test_step9_tag_ecoregion2.py::test_copy_query_to_parquet_if_non_empty_does_not_precount_query tests/test_step9_tag_ecoregion2.py::test_process_tile_skips_output_file_when_tile_has_no_ecoregion_match tests/test_step9_tag_ecoregion2.py::test_process_tile_writes_six_column_output_for_matches -q'
```

Expected: PASS.

- [ ] **Step 5: Run full Step9 Ecoregion2 unit checks**

Run:

```bash
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m pytest tests/test_step9_tag_ecoregion2.py'
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m ruff check datapreparation/step9_tag_ecoregion2.py tests/test_step9_tag_ecoregion2.py'
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m py_compile datapreparation/step9_tag_ecoregion2.py'
```

Expected: all commands exit 0.

## Task 2: Real 2024 Year Validation

**Files:**
- No source edits expected.
- Runtime output: `sync/step9_tagged_ecoregion/2024/`

- [ ] **Step 1: Run the real 2024 job only**

Run:

```bash
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python - <<'"'"'PY'"'"'
import datapreparation.step9_tag_ecoregion2 as step9

step9.TARGET_YEARS = (2024,)
step9.main()
PY'
```

Expected: command exits 0 and logs tile outputs under `sync/step9_tagged_ecoregion/2024/`.

- [ ] **Step 2: Audit the 2024 output directory**

Run:

```bash
find sync/step9_tagged_ecoregion/2024 -maxdepth 1 -name '*.parquet' | wc -l
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python - <<'"'"'PY'"'"'
from pathlib import Path
import duckdb
import datapreparation.step9_tag_ecoregion2 as step9

files = sorted(Path("sync/step9_tagged_ecoregion/2024").glob("*.parquet"))
print(f"files={len(files)}")
if not files:
    raise SystemExit("no 2024 output parquet files")
con = duckdb.connect(database=":memory:")
try:
    columns = con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(files[0])]).fetchall()
    names = tuple(row[0] for row in columns)
    print(f"columns={names}")
    if names != step9.OUTPUT_COLUMNS:
        raise SystemExit(f"unexpected columns: {names!r}")
finally:
    con.close()
PY'
```

Expected: at least one parquet file and output columns exactly match `step9.OUTPUT_COLUMNS`.

## Task 3: Process-Isolated Tile Chunks

**Reason:** The first real 2024 validation still failed with exit status 137 after about 12 minutes and a max RSS near 31.5 GB. A diagnostic single dense-tile run showed that `con.close()`, `gc.collect()`, and `malloc_trim(0)` did not return DuckDB native memory to the OS within the same Python process. Therefore the production run needs process isolation, not only connection recycling.

**Post-review adjustment:** Do not use forced `fork`; Python 3.12 warns that forking a multi-threaded process may deadlock, and DuckDB uses native threads. Use `forkserver` or `spawn` workers and pass picklable runtime configuration explicitly. The first reliable validation default is one tile per worker process; tune upward only after a full-year run proves the peak RSS is safe.

**Files:**
- Modify: `datapreparation/step9_tag_ecoregion2.py`
- Modify: `tests/test_step9_tag_ecoregion2.py`

- [ ] **Step 1: Add tests for tile chunking and isolated year processing**

Add a pure helper test:

```python
def test_build_tile_index_chunks_splits_indices_by_configured_size() -> None:
    tile_indices = ((1, 1), (2, 2), (3, 3), (4, 4), (5, 5))

    assert step9.build_tile_index_chunks(tile_indices, 2) == (
        ((1, 1), (2, 2)),
        ((3, 3), (4, 4)),
        ((5, 5),),
    )
```

Add validation tests:

```python
def test_validate_tiles_per_duckdb_process_rejects_invalid_value() -> None:
    with pytest.raises(ValueError, match="tiles_per_duckdb_process"):
        step9.validate_tiles_per_duckdb_process(0)
    with pytest.raises(ValueError, match="tiles_per_duckdb_process"):
        step9.validate_tiles_per_duckdb_process(1.5)
```

Add a subprocess integration test using a tiny input and synthetic ecoregion tables:

```python
def test_process_year_file_isolated_writes_outputs_across_tile_chunks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_file = tmp_path / "global_2024.parquet"
    output_dir = tmp_path / "output"
    shapefile = tmp_path / "fake_ecoregions.shp"
    shapefile.touch()

    con = step9.create_duckdb_connection()
    try:
        con.execute(
            """
            COPY (
                SELECT * FROM (
                    VALUES
                        ('row-1'::VARCHAR, 0.5::DOUBLE, 0.5::DOUBLE),
                        ('row-2'::VARCHAR, 5.5::DOUBLE, 5.5::DOUBLE)
                ) AS t("id", "decimalLongitude", "decimalLatitude")
            )
            TO ?
            (FORMAT PARQUET)
            """,
            [str(input_file)],
        )
    finally:
        con.close()

    def create_synthetic_ecoregion_tables(
        con,
        _shapefile: Path,
        simplify_tolerance_degrees: float = step9.SIMPLIFY_TOLERANCE_DEGREES,
    ) -> None:
        assert simplify_tolerance_degrees == step9.SIMPLIFY_TOLERANCE_DEGREES
        con.execute(
            """
            CREATE TEMP TABLE "ecoregion_geom" AS
            SELECT
                'eco-a'::VARCHAR AS "ECO_NAME",
                ST_GeomFromText('POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))') AS "geom"
            """
        )
        con.execute(
            """
            CREATE TEMP TABLE "ecoregion_lookup" AS
            SELECT
                'eco-a'::VARCHAR AS "ECO_NAME",
                'biome-a'::VARCHAR AS "BIOME_NAME",
                'realm-a'::VARCHAR AS "REALM"
            """
        )

    monkeypatch.setattr(step9, "ECOREGION_SHAPEFILE", shapefile)
    monkeypatch.setattr(
        step9,
        "create_ecoregion_tables_from_shapefile",
        create_synthetic_ecoregion_tables,
    )

    outputs = step9.process_year_file_isolated(
        input_file=input_file,
        year=2024,
        output_dir=output_dir,
        validate_plan=False,
        tiles_per_duckdb_process=1,
    )

    con = step9.create_duckdb_connection()
    try:
        assert _read_ids(con, outputs) == ["row-1", "row-2"]
    finally:
        con.close()
```

- [ ] **Step 2: Run the new tests and confirm RED**

Run:

```bash
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m pytest tests/test_step9_tag_ecoregion2.py::test_build_tile_index_chunks_splits_indices_by_configured_size tests/test_step9_tag_ecoregion2.py::test_validate_tiles_per_duckdb_process_rejects_invalid_value tests/test_step9_tag_ecoregion2.py::test_process_year_file_isolated_writes_outputs_across_tile_chunks -q'
```

Expected: FAIL because the chunking helpers and isolated year processor do not exist yet.

- [ ] **Step 3: Add process-isolated chunk helpers**

Implement:

```python
TILES_PER_DUCKDB_PROCESS = 1
```

near the other configurable constants, with a Chinese comment explaining that each worker process handles at most this many spatial tiles before exiting to release DuckDB native memory.

Add:

```python
def validate_tiles_per_duckdb_process(tiles_per_duckdb_process: int) -> None:
    ...
```

It must require a positive `int`.

Add:

```python
def build_tile_index_chunks(
    tile_indices: tuple[tuple[int, int], ...],
    tiles_per_duckdb_process: int = TILES_PER_DUCKDB_PROCESS,
) -> tuple[tuple[tuple[int, int], ...], ...]:
    ...
```

It must validate `tiles_per_duckdb_process` and return consecutive chunks.

Add a module-private worker target:

```python
def _process_tile_chunk_worker(
    input_file: Path,
    year_output_dir: Path,
    ecoregion_source_file: Path,
    tile_indices: tuple[tuple[int, int], ...],
    validate_plan: bool,
    tile_size_degrees: float,
    simplify_tolerance_degrees: float,
    result_queue,
) -> None:
    ...
```

The worker must:
- create its own DuckDB connection;
- call `create_ecoregion_tables_from_shapefile(con, ecoregion_source_file, ...)` inside the worker process;
- process the provided tile indices sequentially with `process_tile()`;
- validate the plan only for the first tile when `validate_plan` is true;
- put either `("ok", output_file_strings)` or `("error", traceback_text)` in the result queue;
- close the DuckDB connection in `finally`.

Add:

```python
def process_tile_chunk_isolated(
    input_file: Path,
    year_output_dir: Path,
    tile_indices: tuple[tuple[int, int], ...],
    validate_plan: bool,
    tile_size_degrees: float = TILE_SIZE_DEGREES,
    simplify_tolerance_degrees: float = SIMPLIFY_TOLERANCE_DEGREES,
    ecoregion_source_file: Path = ECOREGION_SHAPEFILE,
) -> tuple[Path, ...]:
    ...
```

It must use `multiprocessing.get_context("forkserver")` when available, otherwise `multiprocessing.get_context("spawn")` when available, and only fall back to the platform default if neither is available. Start one worker process, join it, raise `RuntimeError` if the worker exits nonzero or reports an error, and return the worker output paths.

Add:

```python
def process_year_file_isolated(
    input_file: Path,
    year: int,
    output_dir: Path = OUTPUT_DIR,
    validate_plan: bool = True,
    tile_size_degrees: float = TILE_SIZE_DEGREES,
    tiles_per_duckdb_process: int = TILES_PER_DUCKDB_PROCESS,
    ecoregion_source_file: Path = ECOREGION_SHAPEFILE,
) -> tuple[Path, ...]:
    ...
```

It must:
- validate tile size and `tiles_per_duckdb_process`;
- open a short-lived parent DuckDB connection only for parquet column validation and non-empty tile discovery;
- reset the year output directory once before any worker chunk starts;
- split tile indices into chunks;
- process chunks sequentially with `process_tile_chunk_isolated()`;
- validate the query plan only for the first tile in the first non-empty chunk;
- on any chunk failure, remove the year output directory before re-raising so downstream steps cannot consume partial-year outputs;
- return all non-empty output files in deterministic chunk order.

Update `main()` so production runs use `process_year_file_isolated()` instead of one long-lived DuckDB connection for every tile. `main()` should no longer create one ecoregion table for the entire run.

- [ ] **Step 4: Update the top Chinese comment block**

Update `datapreparation/step9_tag_ecoregion2.py` so the top block states that production year processing splits non-empty tiles into DuckDB subprocess chunks to release native memory. Add `TILES_PER_DUCKDB_PROCESS` to configurable parameters.

- [ ] **Step 5: Run focused and full checks**

Run:

```bash
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m pytest tests/test_step9_tag_ecoregion2.py::test_build_tile_index_chunks_splits_indices_by_configured_size tests/test_step9_tag_ecoregion2.py::test_validate_tiles_per_duckdb_process_rejects_invalid_value tests/test_step9_tag_ecoregion2.py::test_process_year_file_isolated_writes_outputs_across_tile_chunks -q'
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m pytest tests/test_step9_tag_ecoregion2.py'
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m ruff check datapreparation/step9_tag_ecoregion2.py tests/test_step9_tag_ecoregion2.py'
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m py_compile datapreparation/step9_tag_ecoregion2.py'
```

Expected: all commands exit 0.

## Task 4: Reuse A Disk Ecoregion Cache Across Worker Processes

**Reason:** After Task 3, one tile per worker is safe for memory but too slow if every worker rebuilds ecoregion tables from the 232 MB shapefile. A local probe confirmed DuckDB can persist `GEOMETRY` tables in an on-disk DuckDB database and read them from a read-only child connection. Build the simplified ecoregion tables once per year run, let workers read that cache, and delete it at the end.

**Files:**
- Modify: `datapreparation/step9_tag_ecoregion2.py`
- Modify: `tests/test_step9_tag_ecoregion2.py`

- [ ] **Step 1: Add tests for persistent ecoregion cache use**

Add a test that creates a tiny GeoJSON ecoregion file, calls a new cache builder, then opens a read-only DuckDB connection to the cache and proves `ecoregion_geom` and `ecoregion_lookup` are available:

```python
def test_create_ecoregion_cache_database_persists_tables(
    tmp_path: Path,
) -> None:
    ecoregion_source_file = tmp_path / "ecoregions.geojson"
    cache_file = tmp_path / "ecoregion_cache.duckdb"
    _write_ecoregion_geojson(ecoregion_source_file)

    step9.create_ecoregion_cache_database(
        cache_file,
        ecoregion_source_file=ecoregion_source_file,
    )

    con = step9.create_duckdb_connection(cache_file, read_only=True)
    try:
        assert con.execute(
            'SELECT "ECO_NAME" FROM "ecoregion_geom"'
        ).fetchall() == [("eco-a",)]
        assert con.execute(
            'SELECT "BIOME_NAME", "REALM" FROM "ecoregion_lookup"'
        ).fetchall() == [("biome-a", "realm-a")]
    finally:
        con.close()
```

Add a test that monkeypatches `create_ecoregion_cache_database()` and `process_tile_chunk_isolated()` in the parent to confirm `process_year_file_isolated()` creates one cache file, passes that cache file to chunk workers, and removes it on success:

```python
def test_process_year_file_isolated_reuses_and_removes_ecoregion_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_file = tmp_path / "global_2024.parquet"
    output_dir = tmp_path / "output"
    source_file = tmp_path / "ecoregions.geojson"
    source_file.touch()

    con = step9.create_duckdb_connection()
    try:
        con.execute(
            """
            COPY (
                SELECT
                    'point'::VARCHAR AS "id",
                    0.5::DOUBLE AS "decimalLongitude",
                    0.5::DOUBLE AS "decimalLatitude"
            )
            TO ?
            (FORMAT PARQUET)
            """,
            [str(input_file)],
        )
    finally:
        con.close()

    created_cache_files = []
    worker_cache_files = []

    def fake_create_cache(cache_file: Path, **_kwargs) -> None:
        created_cache_files.append(cache_file)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text("cache", encoding="utf-8")

    def fake_process_chunk(**kwargs) -> tuple[Path, ...]:
        worker_cache_files.append(kwargs["ecoregion_cache_file"])
        return ()

    monkeypatch.setattr(step9, "create_ecoregion_cache_database", fake_create_cache)
    monkeypatch.setattr(step9, "process_tile_chunk_isolated", fake_process_chunk)

    outputs = step9.process_year_file_isolated(
        input_file=input_file,
        year=2024,
        output_dir=output_dir,
        validate_plan=False,
        tiles_per_duckdb_process=1,
        ecoregion_source_file=source_file,
    )

    assert outputs == ()
    assert len(created_cache_files) == 1
    assert worker_cache_files == created_cache_files
    assert not created_cache_files[0].exists()
```

- [ ] **Step 2: Run new tests and confirm RED**

Run the new tests. Expected: fail because cache helpers and parameters are missing.

- [ ] **Step 3: Add cache-capable DuckDB connection**

Change:

```python
def create_duckdb_connection() -> duckdb.DuckDBPyConnection:
```

to:

```python
def create_duckdb_connection(
    database: str | Path = ":memory:",
    read_only: bool = False,
) -> duckdb.DuckDBPyConnection:
```

It should call `duckdb.connect(database=str(database), read_only=read_only)` unless `database == ":memory:"`. Preserve existing settings and spatial loading.

- [ ] **Step 4: Add cache creation helper**

Add:

```python
def create_ecoregion_cache_database(
    cache_file: Path,
    ecoregion_source_file: Path = ECOREGION_SHAPEFILE,
    simplify_tolerance_degrees: float = SIMPLIFY_TOLERANCE_DEGREES,
) -> Path:
    ...
```

It must:
- delete any stale cache file and DuckDB WAL file;
- open a DuckDB connection to `cache_file`;
- validate the source query and duplicate `ECO_NAME` mapping;
- create persistent, not temporary, `"ecoregion_geom"` and `"ecoregion_lookup"` tables;
- close the connection;
- return `cache_file`.

- [ ] **Step 5: Make isolated workers read the cache**

Change `_process_tile_chunk_worker()` and `process_tile_chunk_isolated()` so they accept `ecoregion_cache_file: Path`, connect to that file read-only with `create_duckdb_connection(ecoregion_cache_file, read_only=True)`, and do not call `create_ecoregion_tables_from_shapefile()` inside each worker.

Change `process_year_file_isolated()` so it:
- creates a unique cache path under `DUCKDB_TEMP_DIR`;
- calls `create_ecoregion_cache_database(cache_file, ecoregion_source_file, simplify_tolerance_degrees=SIMPLIFY_TOLERANCE_DEGREES)` once after year output reset and before chunk processing;
- passes `ecoregion_cache_file=cache_file` to every chunk;
- deletes cache file and any related WAL file in a `finally` block on success or failure;
- still removes the year output directory on chunk failure.

- [ ] **Step 6: Run checks**

Run:

```bash
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m pytest tests/test_step9_tag_ecoregion2.py'
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m ruff check datapreparation/step9_tag_ecoregion2.py tests/test_step9_tag_ecoregion2.py'
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m py_compile datapreparation/step9_tag_ecoregion2.py'
```

Expected: all commands exit 0.
