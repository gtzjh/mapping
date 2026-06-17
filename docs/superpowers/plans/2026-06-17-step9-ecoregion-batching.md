# Step9 Ecoregion Batching Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Change Step9 ecoregion tagging so each configured yearly GBIF parquet is processed in fixed 1-based input-row batches and written under a year-specific output directory.

**Architecture:** Keep `datapreparation/step9_tag_ecoregion.py` as one independent preprocessing script. Add small helpers for row counting, batch range generation, batch output naming, year-directory reset, and year-level orchestration; keep DuckDB as the only production data path and keep the existing six-column spatial join output contract.

**Tech Stack:** Python, DuckDB spatial extension, Parquet, pytest, ruff, `conda run -n mapping`.

---

## File Structure

- Modify: `datapreparation/step9_tag_ecoregion.py`
  - Update Chinese module comment for yearly batched outputs.
  - Add `TARGET_YEARS`, `INPUT_FILE_TEMPLATE`, and `BATCH_SIZE` configuration if absent.
  - Add batch helpers and update query construction to support `start_row` and `end_row`.
  - Replace full-file processing in `main()` with year-level batched processing.
- Modify: `tests/test_step9_tag_ecoregion.py`
  - Add helper tests for row batches, output naming, and year-input discovery.
  - Update query and processing tests for batched behavior.
  - Update `main()` expectations from one file per input to `OUTPUT_DIR/<year>/rows_*.parquet`.
- Reference: `docs/superpowers/specs/2026-06-17-step9-ecoregion-batching-design.md`
  - This is the accepted spec and must remain the source of truth.

## Shared Requirements

- Use TDD: write or update failing tests before production code.
- Do not modify unrelated files.
- Do not add CLI arguments.
- Do not use pandas in the production data path.
- Keep GBIF parquet projection limited to `id`, `decimalLongitude`, and `decimalLatitude`.
- Keep terminal logging only; do not add log files.
- All Python test/check commands must use the `mapping` Conda environment.
- In this environment, DuckDB may need Conda's C++ runtime first in `LD_LIBRARY_PATH`. Use this command shape for test and check runs:

```bash
conda run -n mapping bash -lc 'LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}" python -m pytest tests/test_step9_tag_ecoregion.py -q'
```

For ruff and py_compile, use the same `conda run -n mapping bash -lc 'LD_LIBRARY_PATH=...'` wrapper.

---

### Task 1: Add Batch Helper Tests And Implementation

**Files:**
- Modify: `tests/test_step9_tag_ecoregion.py`
- Modify: `datapreparation/step9_tag_ecoregion.py`

- [ ] **Step 1: Add failing tests for batch helpers and configured yearly input files**

Append these tests near the existing `process_file` and `main` tests in `tests/test_step9_tag_ecoregion.py`:

```python
def test_build_row_batches_uses_one_based_closed_intervals() -> None:
    assert step9.build_row_batches(total_rows=25_003, batch_size=10_000) == (
        (1, 10_000),
        (10_001, 20_000),
        (20_001, 25_003),
    )


def test_build_row_batches_returns_empty_for_empty_input() -> None:
    assert step9.build_row_batches(total_rows=0, batch_size=10_000) == ()


def test_build_row_batches_rejects_invalid_batch_size() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        step9.build_row_batches(total_rows=10, batch_size=0)


def test_build_batch_output_file_uses_zero_padded_row_range(
    tmp_path: Path,
) -> None:
    output_file = step9.build_batch_output_file(
        tmp_path / "2025",
        start_row=1,
        end_row=10_000,
    )

    assert output_file == tmp_path / "2025" / "rows_0000000001_0000010000.parquet"


def test_build_input_files_uses_configured_years_and_global_filenames(
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    for file_name in (
        "global_2020.parquet",
        "global_2022.parquet",
        "unlisted.parquet",
    ):
        (input_dir / file_name).touch()

    input_files = step9.build_input_files(
        input_dir=input_dir,
        target_years=(2020, 2022),
    )

    assert input_files == (
        input_dir / "global_2020.parquet",
        input_dir / "global_2022.parquet",
    )
```

- [ ] **Step 2: Run helper tests and verify they fail for missing APIs**

Run:

```bash
conda run -n mapping bash -lc 'LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}" python -m pytest tests/test_step9_tag_ecoregion.py -q'
```

Expected: FAIL with missing `build_row_batches`, `build_batch_output_file`, or `build_input_files`.

- [ ] **Step 3: Implement helper constants and functions**

In `datapreparation/step9_tag_ecoregion.py`:

1. Add `import shutil`.
2. Add `from collections.abc import Sequence`.
3. Replace `INPUT_FILE_PATTERN = "*.parquet"` with:

```python
TARGET_YEARS = (2025,)  # 需要处理的年份；每个年份对应一个 global_<year>.parquet。
INPUT_FILE_TEMPLATE = "global_{year}.parquet"  # 年度输入文件名模板；year 来自 TARGET_YEARS。
BATCH_SIZE = 10_000  # 每个批次读取和处理的输入行数；按 1-based 闭区间切分。
```

4. Add these helpers after `process_file()` or before it if needed:

```python
def build_row_batches(
    total_rows: int,
    batch_size: int = BATCH_SIZE,
) -> tuple[tuple[int, int], ...]:
    """Build 1-based closed row ranges for a parquet input."""
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer: {batch_size!r}")
    if total_rows < 0:
        raise ValueError(f"total_rows must be non-negative: {total_rows!r}")
    batches = []
    for start_row in range(1, total_rows + 1, batch_size):
        end_row = min(start_row + batch_size - 1, total_rows)
        batches.append((start_row, end_row))
    return tuple(batches)


def build_batch_output_file(
    year_output_dir: Path,
    start_row: int,
    end_row: int,
) -> Path:
    """Build the parquet output path for one 1-based input row range."""
    if start_row < 1 or end_row < start_row:
        raise ValueError(
            "Batch row range must be a valid 1-based closed interval: "
            f"start_row={start_row}, end_row={end_row}"
        )
    return year_output_dir / f"rows_{start_row:010d}_{end_row:010d}.parquet"


def build_input_files(
    input_dir: Path = INPUT_DIR,
    target_years: Sequence[int] = TARGET_YEARS,
    file_template: str = INPUT_FILE_TEMPLATE,
) -> tuple[Path, ...]:
    """Build configured yearly GBIF input paths without scanning the directory."""
    if not target_years:
        raise ValueError("TARGET_YEARS must contain at least one year")

    input_files = []
    for year in target_years:
        input_file = input_dir / file_template.format(year=year)
        if not input_file.is_file():
            raise FileNotFoundError(
                f"Configured Step9 input parquet file not found: {input_file}"
            )
        input_files.append(input_file)
    return tuple(input_files)
```

- [ ] **Step 4: Run helper tests and verify they pass**

Run:

```bash
conda run -n mapping bash -lc 'LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}" python -m pytest tests/test_step9_tag_ecoregion.py -q'
```

Expected: existing tests plus new helper tests pass. The old full-file output tests may still pass until Task 4 replaces their assertions with year-directory assertions.

---

### Task 2: Add Batched Query Tests And Implementation

**Files:**
- Modify: `tests/test_step9_tag_ecoregion.py`
- Modify: `datapreparation/step9_tag_ecoregion.py`

- [ ] **Step 1: Update query tests for row-number filtering**

Change `test_build_tagged_ecoregion_query_uses_three_column_point_projection()` so it calls the batch query:

```python
def test_build_tagged_ecoregion_query_uses_three_column_point_projection() -> None:
    query = step9.build_tagged_ecoregion_query(
        Path("input.parquet"),
        start_row=1,
        end_row=10_000,
    )

    assert 'SELECT\n            "id",' in query
    assert '"decimalLongitude"' in query
    assert '"decimalLatitude"' in query
    assert "SELECT *" not in query.upper()
    assert "read_parquet" in query
    assert "row_number() OVER ()" in query
    assert '"step9_row_number" BETWEEN 1 AND 10000' in query
    assert "ST_Intersects" in query
    assert "ecoregion_geom" in query
    assert "ecoregion_lookup" in query
```

Update other calls to `build_tagged_ecoregion_query(input_file)` in tests to pass `start_row=1, end_row=1`. If a test input contains multiple rows and must inspect a wider range, pass the exact range used by that fixture.

- [ ] **Step 2: Run query tests and verify they fail before implementation**

Run:

```bash
conda run -n mapping bash -lc 'LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}" python -m pytest tests/test_step9_tag_ecoregion.py -q'
```

Expected: FAIL because `build_tagged_ecoregion_query()` does not accept `start_row` and `end_row`, and the SQL does not contain row-number filtering.

- [ ] **Step 3: Update `build_tagged_ecoregion_query()`**

Change the function signature and body to:

```python
def build_tagged_ecoregion_query(
    input_file: Path,
    start_row: int,
    end_row: int,
) -> str:
    """Build the narrow Step9 ecoregion tagging query for one input row batch."""
    if start_row < 1 or end_row < start_row:
        raise ValueError(
            "Batch row range must be a valid 1-based closed interval: "
            f"start_row={start_row}, end_row={end_row}"
        )
    point_select = _build_point_select_list()
    output_select = ",\n        ".join(
        (
            f"{_qualified_duckdb_identifier('p', ID_COLUMN)} AS "
            f"{_quote_duckdb_identifier(ID_COLUMN)}",
            f"{_qualified_duckdb_identifier('p', LONGITUDE_COLUMN)} AS "
            f"{_quote_duckdb_identifier(LONGITUDE_COLUMN)}",
            f"{_qualified_duckdb_identifier('p', LATITUDE_COLUMN)} AS "
            f"{_quote_duckdb_identifier(LATITUDE_COLUMN)}",
            f"{_qualified_duckdb_identifier('g', ECO_NAME_COLUMN)} AS "
            f"{_quote_duckdb_identifier(ECO_NAME_COLUMN)}",
            f"{_qualified_duckdb_identifier('l', BIOME_NAME_COLUMN)} AS "
            f"{_quote_duckdb_identifier(BIOME_NAME_COLUMN)}",
            f"{_qualified_duckdb_identifier('l', REALM_COLUMN)} AS "
            f"{_quote_duckdb_identifier(REALM_COLUMN)}",
        )
    )
    input_literal = _quote_duckdb_string_literal(input_file.as_posix())
    row_number = _quote_duckdb_identifier("step9_row_number")
    longitude = _qualified_duckdb_identifier("p", LONGITUDE_COLUMN)
    latitude = _qualified_duckdb_identifier("p", LATITUDE_COLUMN)
    geometry = _qualified_duckdb_identifier("g", GEOMETRY_COLUMN)
    return f"""
    WITH numbered_points AS (
        SELECT
            {point_select},
            row_number() OVER () AS {row_number}
        FROM read_parquet({input_literal})
    ),
    points AS (
        SELECT
            {point_select}
        FROM numbered_points
        WHERE {row_number} BETWEEN {start_row} AND {end_row}
    )
    SELECT
        {output_select}
    FROM points AS "p"
    INNER JOIN "ecoregion_geom" AS "g"
        ON ST_Intersects({geometry}, ST_Point({longitude}, {latitude}))
    INNER JOIN "ecoregion_lookup" AS "l"
        ON {_qualified_duckdb_identifier("g", ECO_NAME_COLUMN)} = {_qualified_duckdb_identifier("l", ECO_NAME_COLUMN)}
    """
```

- [ ] **Step 4: Run query tests and verify they pass**

Run:

```bash
conda run -n mapping bash -lc 'LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}" python -m pytest tests/test_step9_tag_ecoregion.py -q'
```

Expected: PASS, unless downstream process tests still call the old signature and need updates.

---

### Task 3: Add Batch Processing And Empty-Parquet Behavior

**Files:**
- Modify: `tests/test_step9_tag_ecoregion.py`
- Modify: `datapreparation/step9_tag_ecoregion.py`

- [ ] **Step 1: Replace the old `process_file` behavior test with batch-range coverage**

Change `test_process_file_writes_tagged_points_and_drops_unmatched()` to:

```python
def test_process_file_writes_only_requested_input_row_batch(
    tmp_path: Path,
) -> None:
    con = step9.create_duckdb_connection()
    try:
        input_file = tmp_path / "points.parquet"
        output_file = tmp_path / "tagged.parquet"
        con.execute(
            """
            COPY (
                SELECT * FROM (
                    VALUES
                        ('row-1'::VARCHAR, 0.5::DOUBLE, 0.5::DOUBLE, 'unused'::VARCHAR),
                        ('row-2'::VARCHAR, 0.6::DOUBLE, 0.6::DOUBLE, 'unused'::VARCHAR),
                        ('row-3'::VARCHAR, 3.0::DOUBLE, 3.0::DOUBLE, 'unused'::VARCHAR)
                ) AS t("id", "decimalLongitude", "decimalLatitude", "species")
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
                ST_GeomFromText('POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))') AS "geom"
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

        result = step9.process_file(
            con,
            input_file=input_file,
            output_file=output_file,
            start_row=2,
            end_row=3,
            validate_plan=False,
        )

        rows = con.execute(
            """
            SELECT
                "id",
                "decimalLongitude",
                "decimalLatitude",
                "ECO_NAME",
                "BIOME_NAME",
                "REALM"
            FROM read_parquet(?)
            """,
            [str(output_file)],
        ).fetchall()
        assert result == output_file
        assert rows == [("row-2", 0.6, 0.6, "eco-a", "biome-a", "realm-a")]
    finally:
        con.close()
```

Add this test:

```python
def test_process_file_writes_empty_parquet_for_zero_match_batch(
    tmp_path: Path,
) -> None:
    con = step9.create_duckdb_connection()
    try:
        input_file = tmp_path / "points.parquet"
        output_file = tmp_path / "empty.parquet"
        con.execute(
            """
            COPY (
                SELECT
                    'outside'::VARCHAR AS "id",
                    3.0::DOUBLE AS "decimalLongitude",
                    3.0::DOUBLE AS "decimalLatitude"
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
                ST_GeomFromText('POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))') AS "geom"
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

        step9.process_file(
            con,
            input_file=input_file,
            output_file=output_file,
            start_row=1,
            end_row=1,
            validate_plan=False,
        )

        rows = con.execute(
            "SELECT * FROM read_parquet(?)",
            [str(output_file)],
        ).fetchall()
        columns = step9.get_parquet_columns(con, output_file)
        assert rows == []
        assert columns == step9.OUTPUT_COLUMNS
    finally:
        con.close()
```

Update `test_process_file_rejects_same_input_and_output()` to pass `start_row=1, end_row=1`.

- [ ] **Step 2: Run batch processing tests and verify they fail before implementation**

Run:

```bash
conda run -n mapping bash -lc 'LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}" python -m pytest tests/test_step9_tag_ecoregion.py -q'
```

Expected: FAIL because `process_file()` does not accept `start_row` and `end_row`.

- [ ] **Step 3: Update `process_file()` for one batch**

Change the function signature to:

```python
def process_file(
    con: duckdb.DuckDBPyConnection,
    input_file: Path,
    output_file: Path,
    start_row: int,
    end_row: int,
    validate_plan: bool = True,
) -> Path:
```

Change the query line inside it to:

```python
query_sql = build_tagged_ecoregion_query(
    input_file,
    start_row=start_row,
    end_row=end_row,
)
```

Change the log line to include range:

```python
LOGGER.info(
    "Wrote Step9 ecoregion tags: %s (input rows %s-%s)",
    output_file,
    start_row,
    end_row,
)
```

- [ ] **Step 4: Run batch processing tests and verify they pass**

Run:

```bash
conda run -n mapping bash -lc 'LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}" python -m pytest tests/test_step9_tag_ecoregion.py -q'
```

Expected: PASS for focused tests, with any remaining failures limited to `main()` tests not yet updated.

---

### Task 4: Add Year-Level Processing And Main Flow

**Files:**
- Modify: `tests/test_step9_tag_ecoregion.py`
- Modify: `datapreparation/step9_tag_ecoregion.py`

- [ ] **Step 1: Update `main()` tests for year directories and add stale-directory cleanup test**

Replace `test_main_processes_matching_files_with_configured_paths()` with:

```python
def test_main_processes_configured_year_files_into_batches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    shapefile = tmp_path / "fake_ecoregions.shp"

    con = step9.create_duckdb_connection()
    try:
        for year in (2024, 2025):
            input_file = input_dir / f"global_{year}.parquet"
            con.execute(
                f"""
                COPY (
                    SELECT * FROM (
                        VALUES
                            ('point-{year}-1'::VARCHAR, 0.0::DOUBLE, 0.0::DOUBLE),
                            ('point-{year}-2'::VARCHAR, 0.1::DOUBLE, 0.1::DOUBLE),
                            ('point-{year}-3'::VARCHAR, 0.2::DOUBLE, 0.2::DOUBLE)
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
    ) -> None:
        con.execute(
            """
            CREATE TEMP TABLE "ecoregion_geom" AS
            SELECT
                'eco-a'::VARCHAR AS "ECO_NAME",
                ST_GeomFromText('POLYGON ((-1 -1, 1 -1, 1 1, -1 1, -1 -1))') AS "geom"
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

    monkeypatch.setattr(step9, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step9, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(step9, "ECOREGION_SHAPEFILE", shapefile)
    monkeypatch.setattr(step9, "TARGET_YEARS", (2024,))
    monkeypatch.setattr(step9, "BATCH_SIZE", 2)
    monkeypatch.setattr(
        step9,
        "create_ecoregion_tables_from_shapefile",
        create_synthetic_ecoregion_tables,
    )
    monkeypatch.setattr(step9, "validate_query_plan", lambda *_args, **_kwargs: None)

    outputs = step9.main()

    assert outputs == [
        output_dir / "2024" / "rows_0000000001_0000000002.parquet",
        output_dir / "2024" / "rows_0000000003_0000000003.parquet",
    ]
    assert not (output_dir / "2025").exists()
    con = step9.create_duckdb_connection()
    try:
        rows = con.execute(
            """
            SELECT "id"
            FROM read_parquet(?)
            ORDER BY "id"
            """,
            [str(outputs[0])],
        ).fetchall()
        assert rows == [("point-2024-1",), ("point-2024-2",)]
    finally:
        con.close()
```

Add:

```python
def test_process_year_file_deletes_existing_year_directory_before_writing(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "global_2024.parquet"
    year_output_dir = tmp_path / "output" / "2024"
    stale_file = year_output_dir / "stale.txt"
    year_output_dir.mkdir(parents=True)
    stale_file.write_text("old", encoding="utf-8")

    con = step9.create_duckdb_connection()
    try:
        con.execute(
            """
            COPY (
                SELECT
                    'point'::VARCHAR AS "id",
                    0.0::DOUBLE AS "decimalLongitude",
                    0.0::DOUBLE AS "decimalLatitude"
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
                ST_GeomFromText('POLYGON ((-1 -1, 1 -1, 1 1, -1 1, -1 -1))') AS "geom"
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

        outputs = step9.process_year_file(
            con,
            input_file=input_file,
            year=2024,
            output_dir=tmp_path / "output",
            batch_size=1,
            validate_plan=False,
        )

        assert outputs == (
            year_output_dir / "rows_0000000001_0000000001.parquet",
        )
        assert not stale_file.exists()
    finally:
        con.close()
```

Change `test_main_ignores_directory_matches_when_no_parquet_files()` into `test_main_reports_missing_configured_year_file()`:

```python
def test_main_reports_missing_configured_year_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    (input_dir / "fake.parquet").mkdir()

    monkeypatch.setattr(step9, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step9, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(step9, "TARGET_YEARS", (2024,))

    with pytest.raises(FileNotFoundError, match="global_2024.parquet"):
        step9.main()
```

- [ ] **Step 2: Run year-level tests and verify they fail before implementation**

Run:

```bash
conda run -n mapping bash -lc 'LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}" python -m pytest tests/test_step9_tag_ecoregion.py -q'
```

Expected: FAIL because `process_year_file`, `count_parquet_rows`, and year-directory output flow are missing.

- [ ] **Step 3: Implement year-level orchestration**

Add these helpers before `main()`:

```python
def count_parquet_rows(
    con: duckdb.DuckDBPyConnection,
    input_file: Path,
) -> int:
    """Count rows in one parquet file without loading it into Python."""
    row = con.execute(
        "SELECT count(*) FROM read_parquet(?)",
        [str(input_file)],
    ).fetchone()
    if row is None:
        raise RuntimeError(f"Failed to count parquet rows: {input_file}")
    return int(row[0])


def reset_year_output_dir(year_output_dir: Path) -> None:
    """Delete and recreate one Step9 yearly output directory."""
    if year_output_dir.exists():
        if not year_output_dir.is_dir():
            raise NotADirectoryError(
                f"Step9 year output path is not a directory: {year_output_dir}"
            )
        shutil.rmtree(year_output_dir)
    year_output_dir.mkdir(parents=True, exist_ok=True)


def process_year_file(
    con: duckdb.DuckDBPyConnection,
    input_file: Path,
    year: int,
    output_dir: Path = OUTPUT_DIR,
    batch_size: int = BATCH_SIZE,
    validate_plan: bool = True,
) -> tuple[Path, ...]:
    """Tag one configured yearly GBIF parquet file in row batches."""
    year_output_dir = output_dir / str(year)
    reset_year_output_dir(year_output_dir)
    validate_parquet_columns(con, input_file, POINT_INPUT_COLUMNS)
    total_rows = count_parquet_rows(con, input_file)
    batches = build_row_batches(total_rows, batch_size)
    LOGGER.info(
        "Processing Step9 year %s: %s rows in %s batches",
        year,
        total_rows,
        len(batches),
    )
    output_files = []
    for start_row, end_row in batches:
        output_file = build_batch_output_file(
            year_output_dir,
            start_row=start_row,
            end_row=end_row,
        )
        LOGGER.info(
            "Processing Step9 year %s input rows %s-%s",
            year,
            start_row,
            end_row,
        )
        output_files.append(
            process_file(
                con,
                input_file=input_file,
                output_file=output_file,
                start_row=start_row,
                end_row=end_row,
                validate_plan=validate_plan,
            )
        )
    return tuple(output_files)
```

Update `main()`:

```python
def main() -> list[Path]:
    """Run Step9 ecoregion tagging for all configured yearly GBIF files."""
    logger = configure_logging()
    if not INPUT_DIR.is_dir():
        raise FileNotFoundError(f"Step9 input directory not found: {INPUT_DIR}")
    input_files = build_input_files(INPUT_DIR, TARGET_YEARS, INPUT_FILE_TEMPLATE)

    con = create_duckdb_connection()
    try:
        create_ecoregion_tables_from_shapefile(con, ECOREGION_SHAPEFILE)
        output_files = []
        for year, input_file in zip(TARGET_YEARS, input_files, strict=True):
            logger.info("Processing Step9 year file: %s", input_file)
            output_files.extend(
                process_year_file(
                    con,
                    input_file=input_file,
                    year=year,
                    output_dir=OUTPUT_DIR,
                    batch_size=BATCH_SIZE,
                )
            )
    finally:
        con.close()
    return output_files
```

- [ ] **Step 4: Run year-level tests and verify they pass**

Run:

```bash
conda run -n mapping bash -lc 'LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}" python -m pytest tests/test_step9_tag_ecoregion.py -q'
```

Expected: PASS.

---

### Task 5: Update Documentation Comment And Final Verification

**Files:**
- Modify: `datapreparation/step9_tag_ecoregion.py`
- Modify: `tests/test_step9_tag_ecoregion.py` if any final cleanup is needed

- [ ] **Step 1: Update the Chinese top comment block**

Update the top block in `datapreparation/step9_tag_ecoregion.py` so it says:

```python
"""
用途：
  为 GBIF_format 年度点位数据分批标注陆地生态区层级字段。
流程：
  1. 校验输入 parquet、生态区源数据和输出查询的字段契约。
  2. 从生态区 shapefile 建立 ecoregion_geom 与 ecoregion_lookup 临时窄表，并校验 ECO_NAME 映射唯一。
  3. 按 TARGET_YEARS 构造 sync/GBIF_format/global_<year>.parquet，并统计年度输入行数。
  4. 按 BATCH_SIZE 生成 1-based 输入行号闭区间，逐批只投影 id、decimalLongitude、decimalLatitude 三列。
  5. 使用 ECO_NAME 与 geom 做 DuckDB SPATIAL_JOIN，再通过 ECO_NAME 小表补充 BIOME_NAME、REALM。
  6. 每个年份开始前重建 sync/step9_tagged_ecoregion/<year>/，并将批次六列窄表写出为 rows_<start>_<end>.parquet。
参考文档：
  docs/superpowers/specs/2026-06-17-step9-ecoregion-design.md；
  docs/superpowers/specs/2026-06-17-step9-ecoregion-batching-design.md。
输入目录与命名：
  sync/GBIF_format/global_<year>.parquet，年份由 TARGET_YEARS 指定。
输出目录与命名：
  sync/step9_tagged_ecoregion/<year>/rows_<start>_<end>.parquet。
可配置参数：
  输入/输出路径、生态区 shapefile 路径、TARGET_YEARS、年度文件名模板、BATCH_SIZE、DuckDB 线程数、内存限制和临时目录。
重要说明：
  批次按当前 parquet 读取顺序编号，不额外排序；不读取 GBIF 全部列，不使用 pandas；未命中生态区的点由 inner join 丢弃，零命中批次仍写出空 parquet。
"""
```

- [ ] **Step 2: Run final focused verification**

Run:

```bash
conda run -n mapping bash -lc 'LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}" python -m pytest tests/test_step9_tag_ecoregion.py -q'
conda run -n mapping bash -lc 'LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}" python -m ruff check datapreparation/step9_tag_ecoregion.py tests/test_step9_tag_ecoregion.py'
conda run -n mapping bash -lc 'LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}" python -m py_compile datapreparation/step9_tag_ecoregion.py'
```

Expected: all commands exit 0.

- [ ] **Step 3: Inspect changed files**

Run:

```bash
git diff -- datapreparation/step9_tag_ecoregion.py tests/test_step9_tag_ecoregion.py
```

Expected: only Step9 batching and test changes are present. No unrelated files changed.

- [ ] **Step 4: Commit implementation**

Run:

```bash
git add datapreparation/step9_tag_ecoregion.py tests/test_step9_tag_ecoregion.py
git commit -m "feat: batch step9 ecoregion outputs"
```

Expected: commit succeeds.

## Plan Self-Review

- Spec coverage: covered fixed 1-based batches, year folders, full year-directory reset, zero-match empty parquet, terminal-only logging, no pandas, no CLI, DuckDB projection checks, and configured yearly inputs.
- Placeholder scan: no `TBD`, `TODO`, or "similar to" placeholders.
- Type consistency: helper signatures use `Path`, `int`, tuple row ranges, and existing DuckDB connection type consistently.
