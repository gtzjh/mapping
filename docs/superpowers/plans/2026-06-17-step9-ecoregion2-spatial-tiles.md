# Step9 Ecoregion2 Spatial Tiles Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `datapreparation/step9_tag_ecoregion2.py` as an independent DuckDB spatial preprocessing script that tags yearly GBIF point parquet files by fixed spatial tiles.

**Architecture:** Keep Ecoregion2 as a sibling script to `step9_tag_ecoregion.py`, duplicating the small DuckDB, validation, SQL, logging, and atomic-write helpers needed for independence. The production path scans yearly parquet files through DuckDB only, discovers non-empty tile indices from longitude/latitude, then writes one six-column parquet per tile with at least one ecoregion match.

**Tech Stack:** Python, DuckDB spatial extension, Parquet, pytest, ruff, `conda run -n mapping`.

---

## File Structure

- Create: `datapreparation/step9_tag_ecoregion2.py`
  - Chinese module comment, imports, module-level constants, DuckDB setup, validation helpers, tile math, SQL builders, year orchestration, and `main()`.
  - Must not import from `datapreparation/step9_tag_ecoregion.py`.
- Create: `tests/test_step9_tag_ecoregion2.py`
  - Focused tests for tile semantics, file naming, SQL contracts, simplified geometry SQL, zero-match tile behavior, output schema, and year-directory reset.
- Reference only: `docs/superpowers/specs/2026-06-17-step9-ecoregion2-spatial-tiles-design.md`
  - Accepted spec and source of truth.

## Shared Requirements

- Use TDD: add failing tests before production implementation.
- Do not modify unrelated files.
- Do not add CLI arguments.
- Do not use pandas in the production data path.
- Do not import helpers from `datapreparation/step9_tag_ecoregion.py`.
- Keep point-side parquet projection limited to `id`, `decimalLongitude`, and `decimalLatitude`.
- Each year run deletes and recreates `sync/step9_tagged_ecoregion/<year>/`.
- Zero-match tiles must produce no output file.
- All Python checks and tests must use the `mapping` Conda environment.
- In this environment DuckDB requires Conda's C++ runtime first in `LD_LIBRARY_PATH`; use:

```bash
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m pytest tests/test_step9_tag_ecoregion2.py'
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m ruff check datapreparation/step9_tag_ecoregion2.py tests/test_step9_tag_ecoregion2.py'
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m py_compile datapreparation/step9_tag_ecoregion2.py'
```

Do not run the real full Step9 Ecoregion2 job unless the user explicitly asks.

---

### Task 1: Tile Semantics And Output Naming

**Files:**
- Create: `tests/test_step9_tag_ecoregion2.py`
- Create: `datapreparation/step9_tag_ecoregion2.py`

- [ ] **Step 1: Write failing tests for tile indices, boundaries, and file names**

Add these tests:

```python
from pathlib import Path

import pytest

import datapreparation.step9_tag_ecoregion2 as step9


def test_calculate_tile_index_clamps_global_max_boundaries() -> None:
    assert step9.calculate_tile_index(lon=180.0, lat=90.0) == (71, 35)


def test_calculate_tile_index_uses_left_closed_right_open_boundaries() -> None:
    assert step9.calculate_tile_index(lon=-25.0, lat=30.0) == (31, 24)
    assert step9.calculate_tile_index(lon=-20.0, lat=35.0) == (32, 25)


def test_tile_bounds_from_index_returns_default_five_degree_bounds() -> None:
    assert step9.tile_bounds_from_index(lon_index=31, lat_index=24) == (
        -25.0,
        -20.0,
        30.0,
        35.0,
    )


def test_build_tile_output_file_uses_signed_zero_padded_bounds(tmp_path: Path) -> None:
    output_file = step9.build_tile_output_file(
        tmp_path,
        west=-25.0,
        east=-20.0,
        south=30.0,
        north=35.0,
    )

    assert output_file == tmp_path / "tile_lon_m025_m020_lat_p030_p035.parquet"


def test_format_tile_bound_rejects_non_integer_default_filename_bounds() -> None:
    with pytest.raises(ValueError, match="integer"):
        step9.format_tile_bound(2.5)
```

- [ ] **Step 2: Run tests and confirm RED**

Run:

```bash
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m pytest tests/test_step9_tag_ecoregion2.py -q'
```

Expected: FAIL because `step9_tag_ecoregion2.py` or its tile helpers are missing.

- [ ] **Step 3: Implement minimal tile constants and helpers**

Implement these constants and helpers:

- `MIN_LONGITUDE = -180.0`, `MAX_LONGITUDE = 180.0`, `MIN_LATITUDE = -90.0`, `MAX_LATITUDE = 90.0`, and `TILE_SIZE_DEGREES = 5.0`.
- `validate_tile_size(tile_size_degrees)` raises `ValueError` unless the value is numeric, positive, and evenly divides both 360 longitude degrees and 180 latitude degrees.
- `calculate_tile_index(lon, lat, tile_size_degrees=TILE_SIZE_DEGREES)` validates the tile size, rejects coordinates outside `[-180, 180]` and `[-90, 90]`, computes integer zero-based indices with `floor((coord - min) / tile_size)`, and clamps `lon=180` / `lat=90` to the final indices.
- `tile_bounds_from_index(lon_index, lat_index, tile_size_degrees=TILE_SIZE_DEGREES)` validates index ranges and returns `(west, east, south, north)` as floats.
- `format_tile_bound(value)` requires an integer-valued degree bound and returns `mNNN` for negatives or `pNNN` for zero/positives.
- `build_tile_output_file(year_output_dir, west, east, south, north)` returns `tile_lon_<west>_<east>_lat_<south>_<north>.parquet` using `format_tile_bound()`.

- [ ] **Step 4: Run tests and confirm GREEN**

Run the same focused pytest command. Expected: PASS for Task 1 tests.

---

### Task 2: DuckDB SQL Contracts And Ecoregion Preparation

**Files:**
- Modify: `tests/test_step9_tag_ecoregion2.py`
- Modify: `datapreparation/step9_tag_ecoregion2.py`

- [ ] **Step 1: Write failing tests for query shape, output columns, projection, and simplified geometry SQL**

Add these tests and checks:

```python
def test_build_tagged_tile_query_projects_only_three_point_columns(tmp_path: Path) -> None:
    query = step9.build_tagged_tile_query(
        tmp_path / "points.parquet",
        west=-5.0,
        east=0.0,
        south=0.0,
        north=5.0,
    )

    assert '"id"' in query
    assert '"decimalLongitude"' in query
    assert '"decimalLatitude"' in query
    assert '"species"' not in query
    assert "ST_MakeEnvelope(-5.0, 0.0, 0.0, 5.0)" in query
    assert "read_parquet" in query
    assert "SELECT *" not in query.upper()


def test_build_tagged_tile_query_outputs_expected_columns(tmp_path: Path) -> None:
    con = step9.create_duckdb_connection()
    try:
        input_file = tmp_path / "points.parquet"
        con.execute(
            """
            COPY (
                SELECT
                    'p1'::VARCHAR AS "id",
                    -1.0::DOUBLE AS "decimalLongitude",
                    1.0::DOUBLE AS "decimalLatitude",
                    'unused'::VARCHAR AS "species"
            )
            TO ?
            (FORMAT PARQUET)
            """,
            [str(input_file)],
        )
        con.execute(
            """
            CREATE TEMP TABLE "ecoregion_geom" AS
            SELECT
                'eco-a'::VARCHAR AS "ECO_NAME",
                ST_GeomFromText('POLYGON ((-5 0, 0 0, 0 5, -5 5, -5 0))') AS "geom"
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
        query = step9.build_tagged_tile_query(input_file, -5.0, 0.0, 0.0, 5.0)
        step9.validate_query_columns(con, query, step9.OUTPUT_COLUMNS, "tile query")
    finally:
        con.close()


def test_create_ecoregion_tables_sql_uses_simplify_preserve_topology() -> None:
    source_query = "SELECT * FROM source_ecoregions"
    sql = step9.build_create_ecoregion_geom_sql(
        source_query,
        simplify_tolerance_degrees=0.005,
    )

    assert "ST_SimplifyPreserveTopology" in sql
    assert "0.005" in sql
```

Add projection-plan and `SPATIAL_JOIN` validation tests with these concrete cases:

- `validate_spatial_join_plan("SPATIAL_JOIN\\n  READ_PARQUET")` accepts a plan containing `SPATIAL_JOIN`.
- `validate_spatial_join_plan("NESTED_LOOP_JOIN\\n  READ_PARQUET")` raises `RuntimeError` mentioning `SPATIAL_JOIN`.
- `validate_parquet_projection_plan()` rejects a plan whose `READ_PARQUET` projections include `species`.
- A real `EXPLAIN` of `build_tagged_tile_query()` over a tiny parquet fixture validates that the parquet scan projects only `id`, `decimalLongitude`, and `decimalLatitude`.

- [ ] **Step 2: Run tests and confirm RED**

Expected: FAIL because SQL, DuckDB, and ecoregion helpers are missing.

- [ ] **Step 3: Implement DuckDB helpers and SQL builders**

Implement copied-but-independent helpers:

- `_quote_duckdb_identifier(identifier)` returns a double-quoted identifier and escapes embedded double quotes.
- `_qualified_duckdb_identifier(table_alias, identifier)` returns `"alias"."identifier"` using the identifier quote helper.
- `_quote_duckdb_string_literal(value)` returns a single-quoted DuckDB string literal and escapes embedded single quotes.
- `create_duckdb_connection()` creates an in-memory DuckDB connection, configures `threads`, `memory_limit`, `temp_directory`, `preserve_insertion_order`, and loads the spatial extension.
- `configure_logging()` installs an INFO stream handler and returns the module logger.
- `build_tagged_tile_query(input_file, west, east, south, north)` builds the CTE query described below.
- `build_create_ecoregion_geom_sql(source_query, simplify_tolerance_degrees=SIMPLIFY_TOLERANCE_DEGREES)` returns the `CREATE TEMP TABLE "ecoregion_geom"` SQL using `ST_SimplifyPreserveTopology("geom", <tolerance>)`.
- `create_ecoregion_tables(con, source_query, simplify_tolerance_degrees=SIMPLIFY_TOLERANCE_DEGREES)` validates source columns, validates unique `ECO_NAME`, drops stale temp tables, creates simplified `ecoregion_geom`, and creates `ecoregion_lookup`.
- `create_ecoregion_tables_from_shapefile(con, shapefile=ECOREGION_SHAPEFILE, simplify_tolerance_degrees=SIMPLIFY_TOLERANCE_DEGREES)` validates the shapefile exists, builds `SELECT * FROM ST_Read(...)`, logs simplification status and tolerance, and delegates to `create_ecoregion_tables()`.

Keep the final query shape:

```sql
WITH points AS (
    SELECT "id", "decimalLongitude", "decimalLatitude"
    FROM read_parquet('<input_file>')
    WHERE lon/lat tile predicate
),
candidate_ecoregions AS (
    SELECT "ECO_NAME", "geom"
    FROM "ecoregion_geom"
    WHERE ST_Intersects("geom", ST_MakeEnvelope(west, south, east, north))
),
tagged AS (
    SELECT
        p."id",
        p."decimalLongitude",
        p."decimalLatitude",
        g."ECO_NAME",
        l."BIOME_NAME",
        l."REALM"
    FROM points AS p
    INNER JOIN candidate_ecoregions AS g
        ON ST_Intersects(g."geom", ST_Point(p."decimalLongitude", p."decimalLatitude"))
    INNER JOIN "ecoregion_lookup" AS l
        ON g."ECO_NAME" = l."ECO_NAME"
)
SELECT * FROM tagged
```

Implement validation helpers for query columns, parquet columns, ecoregion columns, `ECO_NAME` uniqueness, `SPATIAL_JOIN`, and point-side parquet projection.

- [ ] **Step 4: Run tests and confirm GREEN**

Run focused pytest. Expected: PASS for Task 1 and Task 2 tests.

---

### Task 3: Non-Empty Tile Discovery And Per-Tile Writing

**Files:**
- Modify: `tests/test_step9_tag_ecoregion2.py`
- Modify: `datapreparation/step9_tag_ecoregion2.py`

- [ ] **Step 1: Write failing tests for non-empty tile discovery, zero-match no-write, and output schema**

Add tests with DuckDB-created parquet fixtures and temp `ecoregion_geom` / `ecoregion_lookup` tables:

- `test_discover_non_empty_tile_indices_from_small_parquet()` writes points in two distinct tiles plus a `lon=180`, `lat=90` point, then asserts the sorted unique tile-index tuple.
- `test_process_tile_skips_output_file_when_tile_has_no_ecoregion_match()` writes one point inside the requested tile and creates an ecoregion polygon elsewhere, then asserts `process_tile(input_file=input_file, year_output_dir=tmp_path, validate_plan=False)` returns `None` and the expected tile parquet path does not exist.
- `test_process_tile_writes_six_column_output_for_matches()` writes one matching point, creates a covering polygon plus lookup row, calls `process_tile(input_file=input_file, year_output_dir=tmp_path, validate_plan=False)`, then reads the output parquet and asserts the six output columns and one tagged row.

- [ ] **Step 2: Run tests and confirm RED**

Expected: FAIL because tile discovery and write orchestration are missing.

- [ ] **Step 3: Implement tile discovery and write helpers**

Implement:

- `discover_non_empty_tile_indices(con, input_file, tile_size_degrees=TILE_SIZE_DEGREES)` builds deterministic tile indices in DuckDB from longitude and latitude only, clamps `180` and `90`, and returns sorted unique `(lon_index, lat_index)` pairs.
- `copy_query_to_parquet_if_non_empty(con, query_sql, output_file)` counts rows from the query first; when the count is zero it returns `None` and creates no file; otherwise it writes through a hidden temporary parquet and atomically replaces the final path.
- `process_tile(con, input_file, year_output_dir, lon_index, lat_index, validate_plan=True)` derives tile bounds, builds the output path and query, validates six output columns, optionally validates the spatial join plan, and delegates to `copy_query_to_parquet_if_non_empty()`.

- [ ] **Step 4: Run tests and confirm GREEN**

Run focused pytest. Expected: PASS for Task 1 through Task 3 tests.

---

### Task 4: Year Orchestration And Main

**Files:**
- Modify: `tests/test_step9_tag_ecoregion2.py`
- Modify: `datapreparation/step9_tag_ecoregion2.py`

- [ ] **Step 1: Write failing tests for year directory reset and `main()` orchestration**

Add these tests:

- `test_process_year_file_resets_year_output_directory_before_tile_outputs()` creates stale `rows_*.parquet` and stale tile files, runs `process_year_file(input_file=input_file, year=2024, output_dir=output_dir, validate_plan=False)` on a tiny matching fixture, then asserts stale files are removed and only the new tile output remains.
- `test_main_processes_configured_year_files_into_tile_outputs()` monkeypatches `INPUT_DIR`, `OUTPUT_DIR`, `TARGET_YEARS`, and `create_ecoregion_tables_from_shapefile()` to avoid the real shapefile, then asserts `main()` writes only the configured year's tile outputs.
- `test_main_reports_missing_configured_year_file()` monkeypatches an empty input directory and asserts `main()` raises `FileNotFoundError` mentioning `global_<year>.parquet`.

- [ ] **Step 2: Run tests and confirm RED**

Expected: FAIL because year orchestration or `main()` behavior is missing.

- [ ] **Step 3: Implement orchestration**

Implement:

- `build_year_output_dir(output_dir, year)` requires `year` to be an integer and verifies the resolved output stays under `output_dir`.
- `reset_year_output_dir(year_output_dir)` removes an existing directory tree, rejects an existing non-directory path, and recreates the directory.
- `build_input_files(input_dir=INPUT_DIR, target_years=TARGET_YEARS, file_template=INPUT_FILE_TEMPLATE)` requires at least one year and returns configured `global_<year>.parquet` files without scanning unrelated files.
- `process_year_file(con, input_file, year, output_dir=OUTPUT_DIR, validate_plan=True)` validates the input file and required parquet columns, resets the year directory, discovers non-empty tiles, validates `SPATIAL_JOIN` on the first non-empty tile query for the year when `validate_plan=True`, processes each tile, and returns only paths actually written.
- `main()` configures logging, validates the input directory, builds configured input files, opens one DuckDB connection, creates ecoregion tables from the shapefile, processes each configured year, closes the connection, and returns written paths.

- [ ] **Step 4: Run tests and confirm GREEN**

Run focused pytest. Expected: all `tests/test_step9_tag_ecoregion2.py` tests pass.

---

### Task 5: Final Verification And Review

**Files:**
- Verify: `datapreparation/step9_tag_ecoregion2.py`
- Verify: `tests/test_step9_tag_ecoregion2.py`

- [ ] **Step 1: Run focused pytest**

```bash
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m pytest tests/test_step9_tag_ecoregion2.py'
```

Expected: all tests pass.

- [ ] **Step 2: Run ruff**

```bash
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m ruff check datapreparation/step9_tag_ecoregion2.py tests/test_step9_tag_ecoregion2.py'
```

Expected: exit 0.

- [ ] **Step 3: Run py_compile**

```bash
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m py_compile datapreparation/step9_tag_ecoregion2.py'
```

Expected: exit 0.

- [ ] **Step 4: Final review**

Check:

- Top Chinese comment matches actual behavior.
- The script has no pandas import and no CLI parser.
- The script does not import `datapreparation.step9_tag_ecoregion`.
- Output columns are exactly `id`, `decimalLongitude`, `decimalLatitude`, `ECO_NAME`, `BIOME_NAME`, `REALM`.
- Zero-match tiles do not write files.
- Full real Step9 Ecoregion2 job was not run.
