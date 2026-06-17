# Step9 Ecoregion Tagging Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `datapreparation/step9_tag_ecoregion.py` so it tags large GBIF parquet point files with `ECO_NAME`, `BIOME_NAME`, and `REALM` using DuckDB spatial joins while reading only three point columns.

**Architecture:** The module stays as one independent preprocessing script, following nearby `datapreparation/` conventions: Chinese top comment, module-level configuration constants, DuckDB helper functions, and a no-argument `main()`. The point side streams directly from explicit three-column `read_parquet` projections into `SPATIAL_JOIN` and `COPY`, while the 847-row ecoregion shapefile is split into narrow DuckDB temp tables.

**Tech Stack:** Python, DuckDB spatial extension, Parquet, pytest, ruff, `conda run -n mapping`.

---

## File Structure

- Modify: `datapreparation/step9_tag_ecoregion.py`
  - Owns configuration constants, DuckDB connection setup, schema validation, SQL generation, `EXPLAIN` plan checks, per-file processing, and `main()`.
- Create: `tests/test_step9_tag_ecoregion.py`
  - Owns focused tests for query shape, plan validation, schema validation, and small real DuckDB spatial behavior.
- Existing reference docs:
  - `docs/superpowers/specs/2026-06-17-step9-ecoregion-design.md`
  - `AGENTS.md`

## Shared Requirements For All Tasks

- Use TDD: write the failing test first and run it with `conda run -n mapping`.
- Do not modify unrelated files, especially existing `model0/*` worktree changes.
- Do not introduce CLI argument parsing.
- Do not use pandas in the production data path.
- Do not use `SELECT *` for GBIF parquet inputs.
- Use `apply_patch` for manual file edits.
- All Python checks and tests must use `conda run -n mapping`.

---

### Task 1: Add Step9 Query And Plan-Validation Tests

**Files:**
- Create: `tests/test_step9_tag_ecoregion.py`
- Modify: `datapreparation/step9_tag_ecoregion.py`

- [ ] **Step 1: Write failing tests for SQL shape and plan validation**

Create `tests/test_step9_tag_ecoregion.py` with these tests:

```python
from pathlib import Path

import pytest

import datapreparation.step9_tag_ecoregion as step9


def test_build_tagged_ecoregion_query_uses_three_column_point_projection() -> None:
    query = step9.build_tagged_ecoregion_query(Path("input.parquet"))

    assert 'SELECT\n            "id",' in query
    assert '"decimalLongitude"' in query
    assert '"decimalLatitude"' in query
    assert "SELECT *" not in query.upper()
    assert "read_parquet" in query
    assert "ST_Intersects" in query
    assert "ecoregion_geom" in query
    assert "ecoregion_lookup" in query


def test_build_tagged_ecoregion_query_outputs_expected_columns(
    tmp_path: Path,
) -> None:
    con = step9.create_duckdb_connection()
    try:
        con.execute(
            """
            CREATE TEMP TABLE "ecoregion_geom" (
                "ECO_NAME" VARCHAR,
                "geom" GEOMETRY
            )
            """
        )
        con.execute(
            """
            CREATE TEMP TABLE "ecoregion_lookup" (
                "ECO_NAME" VARCHAR,
                "BIOME_NAME" VARCHAR,
                "REALM" VARCHAR
            )
            """
        )
        input_file = tmp_path / "points.parquet"
        con.execute(
            """
            COPY (
                SELECT
                    'p1'::VARCHAR AS "id",
                    1.0::DOUBLE AS "decimalLongitude",
                    2.0::DOUBLE AS "decimalLatitude",
                    'unused'::VARCHAR AS "species"
            )
            TO ?
            (FORMAT PARQUET)
            """,
            [str(input_file)],
        )

        query = step9.build_tagged_ecoregion_query(input_file)

        step9.validate_query_columns(
            con,
            query,
            step9.OUTPUT_COLUMNS,
            "test query",
        )
    finally:
        con.close()


def test_validate_spatial_join_plan_accepts_expected_plan() -> None:
    plan_text = """
    SPATIAL_JOIN
      READ_PARQUET
        Projections:
          decimalLongitude
          decimalLatitude
          id
    """

    step9.validate_spatial_join_plan(plan_text)


def test_validate_spatial_join_plan_rejects_missing_spatial_join() -> None:
    plan_text = """
    NESTED_LOOP_JOIN
      READ_PARQUET
        Projections:
          decimalLongitude
          decimalLatitude
          id
    """

    with pytest.raises(RuntimeError, match="SPATIAL_JOIN"):
        step9.validate_spatial_join_plan(plan_text)


def test_validate_parquet_projection_plan_rejects_unexpected_projection() -> None:
    plan_text = """
    SPATIAL_JOIN
      READ_PARQUET
        Projections:
          decimalLongitude
          decimalLatitude
          id
          species
    """

    with pytest.raises(RuntimeError, match="unexpected parquet projection"):
        step9.validate_parquet_projection_plan(
            plan_text,
            expected_columns=step9.POINT_INPUT_COLUMNS,
        )
```

- [ ] **Step 2: Run tests to verify they fail for missing Step9 API**

Run:

```bash
conda run -n mapping python -m pytest tests/test_step9_tag_ecoregion.py -v
```

Expected: FAIL because `build_tagged_ecoregion_query`, `create_duckdb_connection`, `validate_query_columns`, `validate_spatial_join_plan`, `validate_parquet_projection_plan`, `OUTPUT_COLUMNS`, and `POINT_INPUT_COLUMNS` are not implemented yet.

- [ ] **Step 3: Implement the minimal Step9 helper surface**

Replace the existing comment-only `datapreparation/step9_tag_ecoregion.py` with a module that includes:

```python
"""
用途：
  为 GBIF_format 点位数据标注陆地生态区层级字段。
流程：
  1. 逐个读取 sync/GBIF_format/*.parquet，每次只投影 id、decimalLongitude、decimalLatitude 三列。
  2. 使用 sync/GISData/Ecoregions2017.shp 的 ECO_NAME 与 geom 做 DuckDB SPATIAL_JOIN。
  3. 通过 ECO_NAME 小表补充 BIOME_NAME、REALM。
  4. 将六列窄表写出到 sync/step9_tagged_ecoregion/[原文件名].parquet，同名文件直接覆盖。
输入目录与命名：
  sync/GBIF_format/*.parquet。
输出目录与命名：
  sync/step9_tagged_ecoregion/[input_file_name].parquet。
可配置参数：
  输入/输出路径、生态区 shapefile 路径、parquet 匹配模式、DuckDB 线程数、内存限制和临时目录。
重要说明：
  不读取 GBIF 全部列，不使用 pandas，不要求保持输入顺序；未命中生态区的点由 inner join 丢弃。
"""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT_ROOT / "sync" / "GBIF_format"
OUTPUT_DIR = PROJECT_ROOT / "sync" / "step9_tagged_ecoregion"
ECOREGION_SHAPEFILE = PROJECT_ROOT / "sync" / "GISData" / "Ecoregions2017.shp"
INPUT_FILE_PATTERN = "*.parquet"

ID_COLUMN = "id"
LONGITUDE_COLUMN = "decimalLongitude"
LATITUDE_COLUMN = "decimalLatitude"
ECO_NAME_COLUMN = "ECO_NAME"
BIOME_NAME_COLUMN = "BIOME_NAME"
REALM_COLUMN = "REALM"
GEOMETRY_COLUMN = "geom"

POINT_INPUT_COLUMNS = (ID_COLUMN, LONGITUDE_COLUMN, LATITUDE_COLUMN)
OUTPUT_COLUMNS = (
    ID_COLUMN,
    LONGITUDE_COLUMN,
    LATITUDE_COLUMN,
    ECO_NAME_COLUMN,
    BIOME_NAME_COLUMN,
    REALM_COLUMN,
)
ECOREGION_ATTRIBUTE_COLUMNS = (
    ECO_NAME_COLUMN,
    BIOME_NAME_COLUMN,
    REALM_COLUMN,
)

DUCKDB_TEMP_DIR = PROJECT_ROOT / "sync" / ".duckdb_tmp"
DUCKDB_THREADS = 6
DUCKDB_MEMORY_LIMIT = "24GB"
DUCKDB_PRESERVE_INSERTION_ORDER = False

LOGGER = logging.getLogger(__name__)


def _quote_duckdb_identifier(identifier: str) -> str:
    if not isinstance(identifier, str):
        raise TypeError(f"DuckDB identifier must be str: {identifier!r}")
    return f'"{identifier.replace(chr(34), chr(34) + chr(34))}"'


def _qualified_duckdb_identifier(table_alias: str, identifier: str) -> str:
    return f"{_quote_duckdb_identifier(table_alias)}.{_quote_duckdb_identifier(identifier)}"


def _quote_duckdb_string_literal(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"DuckDB string literal must be str: {value!r}")
    return f"'{value.replace(chr(39), chr(39) + chr(39))}'"


def create_duckdb_connection() -> duckdb.DuckDBPyConnection:
    DUCKDB_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:")
    con.execute(f"SET threads = {DUCKDB_THREADS}")
    con.execute(f"SET memory_limit = {_quote_duckdb_string_literal(DUCKDB_MEMORY_LIMIT)}")
    con.execute(f"SET temp_directory = {_quote_duckdb_string_literal(str(DUCKDB_TEMP_DIR))}")
    con.execute(f"SET preserve_insertion_order = {str(DUCKDB_PRESERVE_INSERTION_ORDER).lower()}")
    try:
        con.execute("LOAD spatial")
    except duckdb.Error:
        con.execute("INSTALL spatial")
        con.execute("LOAD spatial")
    return con


def _build_point_select_list(columns: tuple[str, ...] = POINT_INPUT_COLUMNS) -> str:
    return ",\n            ".join(_quote_duckdb_identifier(column) for column in columns)


def build_tagged_ecoregion_query(input_file: Path) -> str:
    point_select = _build_point_select_list()
    output_select = ",\n        ".join(
        (
            f"{_qualified_duckdb_identifier('p', ID_COLUMN)} AS {_quote_duckdb_identifier(ID_COLUMN)}",
            f"{_qualified_duckdb_identifier('p', LONGITUDE_COLUMN)} AS {_quote_duckdb_identifier(LONGITUDE_COLUMN)}",
            f"{_qualified_duckdb_identifier('p', LATITUDE_COLUMN)} AS {_quote_duckdb_identifier(LATITUDE_COLUMN)}",
            f"{_qualified_duckdb_identifier('g', ECO_NAME_COLUMN)} AS {_quote_duckdb_identifier(ECO_NAME_COLUMN)}",
            f"{_qualified_duckdb_identifier('l', BIOME_NAME_COLUMN)} AS {_quote_duckdb_identifier(BIOME_NAME_COLUMN)}",
            f"{_qualified_duckdb_identifier('l', REALM_COLUMN)} AS {_quote_duckdb_identifier(REALM_COLUMN)}",
        )
    )
    input_literal = _quote_duckdb_string_literal(input_file.as_posix())
    lon = _qualified_duckdb_identifier("p", LONGITUDE_COLUMN)
    lat = _qualified_duckdb_identifier("p", LATITUDE_COLUMN)
    return f"""
    WITH points AS (
        SELECT
            {point_select}
        FROM read_parquet({input_literal})
    )
    SELECT
        {output_select}
    FROM points AS "p"
    INNER JOIN "ecoregion_geom" AS "g"
        ON ST_Intersects("g"."{GEOMETRY_COLUMN}", ST_Point({lon}, {lat}))
    INNER JOIN "ecoregion_lookup" AS "l"
        ON "g"."{ECO_NAME_COLUMN}" = "l"."{ECO_NAME_COLUMN}"
    """


def validate_query_columns(
    con: duckdb.DuckDBPyConnection,
    query_sql: str,
    expected_columns: tuple[str, ...],
    source_name: str,
) -> None:
    rows = con.execute(f"DESCRIBE {query_sql.strip()}").fetchall()
    actual_columns = tuple(str(row[0]) for row in rows)
    if actual_columns != expected_columns:
        raise ValueError(
            f"{source_name} columns do not match contract: "
            f"expected={expected_columns!r}, actual={actual_columns!r}"
        )


def validate_spatial_join_plan(plan_text: str) -> None:
    if "SPATIAL_JOIN" not in plan_text.upper():
        raise RuntimeError("DuckDB plan does not contain SPATIAL_JOIN")


def validate_parquet_projection_plan(
    plan_text: str,
    expected_columns: tuple[str, ...] = POINT_INPUT_COLUMNS,
) -> None:
    unexpected_columns = []
    for column in ("species", "scientificName", "countryCode", "datasetKey", "year"):
        if column in plan_text and column not in expected_columns:
            unexpected_columns.append(column)
    if unexpected_columns:
        raise RuntimeError(
            "DuckDB plan contains unexpected parquet projection columns: "
            f"{unexpected_columns}"
        )
    missing_columns = [column for column in expected_columns if column not in plan_text]
    if missing_columns:
        raise RuntimeError(
            "DuckDB plan is missing required parquet projection columns: "
            f"{missing_columns}"
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
conda run -n mapping python -m pytest tests/test_step9_tag_ecoregion.py -v
```

Expected: PASS for the initial helper tests.

- [ ] **Step 5: Commit Task 1**

Run:

```bash
git add datapreparation/step9_tag_ecoregion.py tests/test_step9_tag_ecoregion.py
git commit -m "test: add step9 ecoregion query checks"
```

Expected: commit succeeds and does not include unrelated `model0/*` files.

---

### Task 2: Complete Step9 Processing, Integration Tests, And Verification

**Files:**
- Modify: `datapreparation/step9_tag_ecoregion.py`
- Modify: `tests/test_step9_tag_ecoregion.py`

- [ ] **Step 1: Add failing integration and validation tests**

Append these tests to `tests/test_step9_tag_ecoregion.py`:

```python
def test_process_file_writes_tagged_points_and_drops_unmatched(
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
                        ('inside'::VARCHAR, 0.5::DOUBLE, 0.5::DOUBLE, 'unused'::VARCHAR),
                        ('outside'::VARCHAR, 3.0::DOUBLE, 3.0::DOUBLE, 'unused'::VARCHAR)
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
        assert rows == [("inside", 0.5, 0.5, "eco-a", "biome-a", "realm-a")]
    finally:
        con.close()


def test_create_ecoregion_tables_validates_unique_eco_name(tmp_path: Path) -> None:
    con = step9.create_duckdb_connection()
    try:
        con.execute(
            """
            CREATE TEMP TABLE "source_ecoregions" AS
            SELECT
                'eco-a'::VARCHAR AS "ECO_NAME",
                'biome-a'::VARCHAR AS "BIOME_NAME",
                'realm-a'::VARCHAR AS "REALM",
                ST_GeomFromText('POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))') AS "geom"
            UNION ALL
            SELECT
                'eco-a'::VARCHAR AS "ECO_NAME",
                'biome-b'::VARCHAR AS "BIOME_NAME",
                'realm-b'::VARCHAR AS "REALM",
                ST_GeomFromText('POLYGON ((2 2, 3 2, 3 3, 2 3, 2 2))') AS "geom"
            """
        )

        with pytest.raises(ValueError, match="ECO_NAME"):
            step9.create_ecoregion_tables(
                con,
                source_query='SELECT * FROM "source_ecoregions"',
            )
    finally:
        con.close()


def test_validate_parquet_columns_reports_missing_required_column(
    tmp_path: Path,
) -> None:
    con = step9.create_duckdb_connection()
    try:
        input_file = tmp_path / "missing_id.parquet"
        con.execute(
            """
            COPY (
                SELECT
                    1.0::DOUBLE AS "decimalLongitude",
                    2.0::DOUBLE AS "decimalLatitude"
            )
            TO ?
            (FORMAT PARQUET)
            """,
            [str(input_file)],
        )

        with pytest.raises(ValueError, match="id"):
            step9.validate_parquet_columns(con, input_file, step9.POINT_INPUT_COLUMNS)
    finally:
        con.close()


def test_main_processes_matching_files_with_configured_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    shapefile = Path("sync/GISData/Ecoregions2017.shp")
    if not shapefile.is_file():
        pytest.skip("repository ecoregion shapefile is unavailable")

    con = step9.create_duckdb_connection()
    try:
        input_file = input_dir / "global_test.parquet"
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
    finally:
        con.close()

    monkeypatch.setattr(step9, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step9, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(step9, "ECOREGION_SHAPEFILE", shapefile)
    monkeypatch.setattr(step9, "INPUT_FILE_PATTERN", "*.parquet")
    monkeypatch.setattr(step9, "validate_query_plan", lambda *_args, **_kwargs: None)

    outputs = step9.main()

    assert outputs == [output_dir / "global_test.parquet"]
    assert outputs[0].is_file()
```

- [ ] **Step 2: Run tests to verify new tests fail for missing processing API**

Run:

```bash
conda run -n mapping python -m pytest tests/test_step9_tag_ecoregion.py -v
```

Expected: FAIL because `process_file`, `create_ecoregion_tables`, `validate_parquet_columns`, `validate_query_plan`, and `main()` are incomplete or missing.

- [ ] **Step 3: Implement the remaining Step9 module behavior**

Extend `datapreparation/step9_tag_ecoregion.py` with:

```python
def configure_logging(
    log_format: str = "{asctime} {levelname} {message}",
) -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format=log_format, style="{")
    return LOGGER


def get_query_columns(
    con: duckdb.DuckDBPyConnection,
    query_sql: str,
) -> tuple[str, ...]:
    rows = con.execute(f"DESCRIBE {query_sql.strip()}").fetchall()
    return tuple(str(row[0]) for row in rows)


def get_parquet_columns(
    con: duckdb.DuckDBPyConnection,
    input_file: Path,
) -> tuple[str, ...]:
    rows = con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(input_file)]).fetchall()
    return tuple(str(row[0]) for row in rows)


def validate_parquet_columns(
    con: duckdb.DuckDBPyConnection,
    input_file: Path,
    required_columns: tuple[str, ...],
) -> None:
    actual_columns = set(get_parquet_columns(con, input_file))
    missing_columns = [column for column in required_columns if column not in actual_columns]
    if missing_columns:
        raise ValueError(
            f"Input parquet is missing required columns: {missing_columns}; "
            f"file={input_file}"
        )


def validate_ecoregion_columns(
    con: duckdb.DuckDBPyConnection,
    source_query: str,
) -> None:
    rows = con.execute(f"DESCRIBE {source_query}").fetchall()
    actual_columns = {str(row[0]) for row in rows}
    required_columns = {*ECOREGION_ATTRIBUTE_COLUMNS, GEOMETRY_COLUMN}
    missing_columns = sorted(required_columns - actual_columns)
    if missing_columns:
        raise ValueError(f"Ecoregion source is missing required columns: {missing_columns}")


def create_ecoregion_tables(
    con: duckdb.DuckDBPyConnection,
    source_query: str,
) -> None:
    validate_ecoregion_columns(con, source_query)
    con.execute('DROP TABLE IF EXISTS "ecoregion_geom"')
    con.execute('DROP TABLE IF EXISTS "ecoregion_lookup"')
    con.execute(
        f"""
        CREATE TEMP TABLE "ecoregion_geom" AS
        SELECT
            {_quote_duckdb_identifier(ECO_NAME_COLUMN)} AS {_quote_duckdb_identifier(ECO_NAME_COLUMN)},
            {_quote_duckdb_identifier(GEOMETRY_COLUMN)} AS {_quote_duckdb_identifier(GEOMETRY_COLUMN)}
        FROM ({source_query}) AS "source"
        """
    )
    con.execute(
        f"""
        CREATE TEMP TABLE "ecoregion_lookup" AS
        SELECT DISTINCT
            {_quote_duckdb_identifier(ECO_NAME_COLUMN)} AS {_quote_duckdb_identifier(ECO_NAME_COLUMN)},
            {_quote_duckdb_identifier(BIOME_NAME_COLUMN)} AS {_quote_duckdb_identifier(BIOME_NAME_COLUMN)},
            {_quote_duckdb_identifier(REALM_COLUMN)} AS {_quote_duckdb_identifier(REALM_COLUMN)}
        FROM ({source_query}) AS "source"
        """
    )
    duplicate_row = con.execute(
        f"""
        SELECT {_quote_duckdb_identifier(ECO_NAME_COLUMN)}
        FROM "ecoregion_lookup"
        GROUP BY {_quote_duckdb_identifier(ECO_NAME_COLUMN)}
        HAVING COUNT(*) > 1
        LIMIT 1
        """
    ).fetchone()
    if duplicate_row is not None:
        raise ValueError(
            f"ECO_NAME must map to one BIOME_NAME and REALM; duplicate={duplicate_row[0]!r}"
        )


def create_ecoregion_tables_from_shapefile(
    con: duckdb.DuckDBPyConnection,
    shapefile: Path = ECOREGION_SHAPEFILE,
) -> None:
    if not shapefile.is_file():
        raise FileNotFoundError(f"Ecoregion shapefile does not exist: {shapefile}")
    source_query = (
        "SELECT * FROM ST_Read("
        f"{_quote_duckdb_string_literal(shapefile.as_posix())}"
        ")"
    )
    create_ecoregion_tables(con, source_query=source_query)


def explain_query(
    con: duckdb.DuckDBPyConnection,
    query_sql: str,
) -> str:
    rows = con.execute(f"EXPLAIN {query_sql.strip()}").fetchall()
    return "\n".join(" ".join(str(value) for value in row) for row in rows)


def validate_query_plan(
    con: duckdb.DuckDBPyConnection,
    query_sql: str,
) -> None:
    plan_text = explain_query(con, query_sql)
    validate_spatial_join_plan(plan_text)
    validate_parquet_projection_plan(plan_text)


def copy_query_to_parquet(
    con: duckdb.DuckDBPyConnection,
    query_sql: str,
    output_file: Path,
) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"""
        COPY (
            {query_sql}
        )
        TO {_quote_duckdb_string_literal(output_file.as_posix())}
        (FORMAT PARQUET)
        """
    )


def process_file(
    con: duckdb.DuckDBPyConnection,
    input_file: Path,
    output_file: Path,
    validate_plan: bool = True,
) -> Path:
    if not input_file.is_file():
        raise FileNotFoundError(f"Input parquet file does not exist: {input_file}")
    validate_parquet_columns(con, input_file, POINT_INPUT_COLUMNS)
    query_sql = build_tagged_ecoregion_query(input_file)
    validate_query_columns(con, query_sql, OUTPUT_COLUMNS, f"step9 output {input_file.name}")
    if validate_plan:
        validate_query_plan(con, query_sql)
    copy_query_to_parquet(con, query_sql=query_sql, output_file=output_file)
    return output_file


def main() -> list[Path]:
    logger = configure_logging()
    if not INPUT_DIR.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {INPUT_DIR}")
    input_files = sorted(path for path in INPUT_DIR.glob(INPUT_FILE_PATTERN) if path.is_file())
    if not input_files:
        raise ValueError(f"No input files matched {INPUT_FILE_PATTERN} in {INPUT_DIR}")

    con = create_duckdb_connection()
    output_paths: list[Path] = []
    try:
        create_ecoregion_tables_from_shapefile(con, ECOREGION_SHAPEFILE)
        for input_file in input_files:
            output_file = OUTPUT_DIR / input_file.name
            logger.info("开始标注生态区: input=%s output=%s", input_file, output_file)
            output_paths.append(process_file(con, input_file, output_file))
            logger.info("生态区标注完成: output=%s", output_file)
    finally:
        con.close()
    return output_paths


if __name__ == "__main__":
    main()
```

After inserting this code, remove duplicate `DESCRIBE` logic by making `validate_query_columns()` call `get_query_columns()` if that is cleaner. Keep behavior unchanged.

- [ ] **Step 4: Run focused tests to verify they pass**

Run:

```bash
conda run -n mapping python -m pytest tests/test_step9_tag_ecoregion.py -v
```

Expected: all Step9 tests pass.

- [ ] **Step 5: Run required static and compile checks**

Run:

```bash
conda run -n mapping python -m ruff check datapreparation/step9_tag_ecoregion.py tests/test_step9_tag_ecoregion.py
conda run -n mapping python -m py_compile datapreparation/step9_tag_ecoregion.py
```

Expected: both commands exit 0.

- [ ] **Step 6: Commit Task 2**

Run:

```bash
git add datapreparation/step9_tag_ecoregion.py tests/test_step9_tag_ecoregion.py
git commit -m "feat: implement step9 ecoregion tagging"
```

Expected: commit succeeds and does not include unrelated `model0/*` files.

---

## Final Verification

After both tasks and review loops pass, run:

```bash
conda run -n mapping python -m pytest tests/test_step9_tag_ecoregion.py -v
conda run -n mapping python -m ruff check datapreparation/step9_tag_ecoregion.py tests/test_step9_tag_ecoregion.py
conda run -n mapping python -m py_compile datapreparation/step9_tag_ecoregion.py
```

Expected: all commands exit 0.

Do not run the full real Step9 job unless the user explicitly asks for it.
