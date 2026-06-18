# Step9 Ecoregion3 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement `datapreparation/step9_tag_ecoregion3.py` as an independent DuckDB spatial preprocessing script that iterates grouped `ECO_NAME` geometries and writes one four-column parquet per ecoregion.

**Architecture:** The module follows existing `datapreparation/` script style: Chinese top comment, module-level configuration, DuckDB helper functions, and no CLI arguments. Each year creates a three-column valid-coordinate points temp table and a grouped `ECO_NAME` ecoregion temp table, then iterates ecoregions and writes `<safe_ECO_NAME>.parquet` outputs. Tests drive behavior from filename sanitization through the year-level `main()` workflow.

**Tech Stack:** Python, DuckDB 1.5 spatial extension, Parquet, pytest, ruff, `conda run -n mapping`.

---

## File Structure

- Modify: `datapreparation/step9_tag_ecoregion3.py`
  - Replace the current requirements-only docstring with a complete independent preprocessing script.
  - Do not import helpers from `datapreparation.step9_tag_ecoregion` or `datapreparation.step9_tag_ecoregion2`.
  - Do not modify `datapreparation/step9_tag_ecoregion.py` or `datapreparation/step9_tag_ecoregion2.py`.
- Create: `tests/test_step9_tag_ecoregion3.py`
  - Focused tests for the new third implementation only.
  - Use tiny synthetic DuckDB-created parquet fixtures and DuckDB spatial `ST_GeomFromText` geometries.

## Shared Requirements

- Use TDD: write a failing test first, run it to confirm RED, implement the minimum code, then rerun to confirm GREEN.
- All Python checks and tests must use `conda run -n mapping`.
- Use this command prefix for pytest, ruff, and py_compile:

```bash
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; <command>'
```

- Do not add CLI arguments.
- Do not use pandas or GeoPandas in the production path.
- Output columns must be exactly `id`, `decimalLongitude`, `decimalLatitude`, `ECO_NAME`.
- Use `ST_Within(ST_Point(decimalLongitude, decimalLatitude), geom)` for the final point-in-polygon predicate.
- Do not add a per-ecoregion bbox prefilter.
- Do not simplify ecoregion geometry.
- Directly overwrite per-ecoregion parquet files; zero-row results must leave no final parquet.
- Preserve unrelated existing changes and untracked files.

---

## Task 1: Module Skeleton, DuckDB Setup, Paths, And Filename Rules

**Files:**
- Modify: `datapreparation/step9_tag_ecoregion3.py`
- Create: `tests/test_step9_tag_ecoregion3.py`

- [ ] **Step 1: Write failing tests for filename rules and path builders**

Create `tests/test_step9_tag_ecoregion3.py` with these imports and tests:

```python
from pathlib import Path

import pytest

import datapreparation.step9_tag_ecoregion3 as step9


def test_safe_ecoregion_filename_sanitizes_common_punctuation() -> None:
    assert (
        step9.safe_ecoregion_filename("A/B (test), zone")
        == "A_B_test_zone.parquet"
    )
    assert (
        step9.safe_ecoregion_filename("Eastern Arc Forests")
        == "Eastern_Arc_Forests.parquet"
    )


def test_safe_ecoregion_filename_rejects_empty_stem() -> None:
    with pytest.raises(ValueError, match="ECO_NAME"):
        step9.safe_ecoregion_filename("///")


def test_validate_ecoregion_filenames_rejects_collisions() -> None:
    with pytest.raises(ValueError, match="filename"):
        step9.validate_ecoregion_filenames(("A/B", "A B"))


def test_build_input_files_uses_configured_years_and_global_filenames(
    tmp_path: Path,
) -> None:
    assert step9.build_input_files(
        input_dir=tmp_path,
        target_years=(2020, 2024),
        input_file_template="global_{year}.parquet",
    ) == {
        2020: tmp_path / "global_2020.parquet",
        2024: tmp_path / "global_2024.parquet",
    }


def test_build_year_output_dir_rejects_path_like_year(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="year"):
        step9.build_year_output_dir(tmp_path, "../2024")
```

- [ ] **Step 2: Run tests and confirm RED**

Run:

```bash
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m pytest tests/test_step9_tag_ecoregion3.py::test_safe_ecoregion_filename_sanitizes_common_punctuation tests/test_step9_tag_ecoregion3.py::test_safe_ecoregion_filename_rejects_empty_stem tests/test_step9_tag_ecoregion3.py::test_validate_ecoregion_filenames_rejects_collisions tests/test_step9_tag_ecoregion3.py::test_build_input_files_uses_configured_years_and_global_filenames tests/test_step9_tag_ecoregion3.py::test_build_year_output_dir_rejects_path_like_year -q'
```

Expected: FAIL because the functions are not implemented.

- [ ] **Step 3: Implement module skeleton and helpers**

Replace `datapreparation/step9_tag_ecoregion3.py` with a Python module containing:

```python
"""
用途：
  按 Ecoregions2017 的 ECO_NAME 分组，为 GBIF_format 年度点位数据标注生态区名称。
流程：
  1. 每个年份重建输出目录，并只读取 id、decimalLongitude、decimalLatitude 三列。
  2. 过滤缺失或越界坐标，创建年度临时点表。
  3. 每年从 Ecoregions2017.shp 按 ECO_NAME 聚合原始几何，不做 bbox 预筛或几何简化。
  4. 逐个 ECO_NAME 使用 ST_Within(ST_Point(...), geom) 判断点是否位于生态区内。
  5. 有命中的生态区写出 <safe_ECO_NAME>.parquet，空结果不保留文件。
参考文档：
  docs/superpowers/specs/2026-06-18-step9-ecoregion3-design.md。
输入目录与命名：
  sync/GBIF_format/global_<year>.parquet，年份由 TARGET_YEARS 指定。
输出目录与命名：
  sync/step9_tagged_ecoregion/<year>/<safe_ECO_NAME>.parquet。
可配置参数：
  输入/输出路径、生态区 shapefile 路径、TARGET_YEARS、年度文件名模板、DuckDB 线程数、内存限制和临时目录。
重要说明：
  不使用 pandas/GeoPandas；不使用 bbox 预筛；边界点按 ST_Within 语义不标注；
  不同生态区重叠时，同一个 id 可以出现在多个生态区文件中。
"""

from __future__ import annotations

import logging
import re
import shutil
from collections.abc import Iterable, Sequence
from pathlib import Path

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT_ROOT / "sync" / "GBIF_format"
OUTPUT_DIR = PROJECT_ROOT / "sync" / "step9_tagged_ecoregion"
ECOREGION_SHAPEFILE = PROJECT_ROOT / "sync" / "GISData" / "Ecoregions2017.shp"
TARGET_YEARS = (2024,)
INPUT_FILE_TEMPLATE = "global_{year}.parquet"
DUCKDB_TEMP_DIR = PROJECT_ROOT / "sync" / ".duckdb_tmp"
DUCKDB_THREADS = 6
DUCKDB_MEMORY_LIMIT = "24GB"
DUCKDB_PRESERVE_INSERTION_ORDER = False

ID_COLUMN = "id"
LONGITUDE_COLUMN = "decimalLongitude"
LATITUDE_COLUMN = "decimalLatitude"
ECO_NAME_COLUMN = "ECO_NAME"
GEOMETRY_COLUMN = "geom"
POINT_INPUT_COLUMNS = (ID_COLUMN, LONGITUDE_COLUMN, LATITUDE_COLUMN)
OUTPUT_COLUMNS = (
    ID_COLUMN,
    LONGITUDE_COLUMN,
    LATITUDE_COLUMN,
    ECO_NAME_COLUMN,
)

POINT_TABLE = "step9_ecoregion3_points"
ECOREGION_TABLE = "step9_ecoregion3_ecoregions"
MIN_LONGITUDE = -180.0
MAX_LONGITUDE = 180.0
MIN_LATITUDE = -90.0
MAX_LATITUDE = 90.0

LOGGER = logging.getLogger(__name__)


def _quote_duckdb_identifier(identifier: str) -> str:
    if not isinstance(identifier, str):
        raise TypeError(f"DuckDB identifier must be str: {identifier!r}")
    return f'"{identifier.replace(chr(34), chr(34) + chr(34))}"'


def _qualified_duckdb_identifier(table_alias: str, identifier: str) -> str:
    return (
        f"{_quote_duckdb_identifier(table_alias)}."
        f"{_quote_duckdb_identifier(identifier)}"
    )


def _quote_duckdb_string_literal(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"DuckDB string literal must be str: {value!r}")
    return f"'{value.replace(chr(39), chr(39) + chr(39))}'"


def create_duckdb_connection() -> duckdb.DuckDBPyConnection:
    DUCKDB_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"SET threads = {DUCKDB_THREADS}")
        con.execute(
            "SET memory_limit = "
            f"{_quote_duckdb_string_literal(DUCKDB_MEMORY_LIMIT)}"
        )
        con.execute(
            "SET temp_directory = "
            f"{_quote_duckdb_string_literal(str(DUCKDB_TEMP_DIR))}"
        )
        con.execute(
            "SET preserve_insertion_order = "
            f"{str(DUCKDB_PRESERVE_INSERTION_ORDER).lower()}"
        )
        try:
            con.execute("LOAD spatial")
        except duckdb.Error:
            con.execute("INSTALL spatial")
            con.execute("LOAD spatial")
    except Exception:
        con.close()
        raise
    return con


def configure_logging(
    log_format: str = "{asctime} {levelname} {message}",
) -> logging.Logger:
    logger = logging.getLogger(__name__)
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter(
        log_format,
        datefmt="%Y-%m-%d %H:%M:%S",
        style="{",
    )
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def safe_ecoregion_filename(eco_name: str) -> str:
    if not isinstance(eco_name, str):
        raise TypeError(f"ECO_NAME must be str: {eco_name!r}")
    stem = re.sub(r"[^0-9A-Za-z]+", "_", eco_name).strip("_")
    if not stem:
        raise ValueError(f"ECO_NAME does not produce a safe filename: {eco_name!r}")
    return f"{stem}.parquet"


def validate_ecoregion_filenames(eco_names: Iterable[str]) -> None:
    seen: dict[str, str] = {}
    for eco_name in eco_names:
        filename = safe_ecoregion_filename(eco_name)
        existing = seen.get(filename)
        if existing is not None and existing != eco_name:
            raise ValueError(
                "ECO_NAME values produce the same output filename: "
                f"{existing!r}, {eco_name!r} -> {filename!r}"
            )
        seen[filename] = eco_name


def build_year_output_dir(output_dir: Path, year: int) -> Path:
    if not isinstance(year, int):
        raise ValueError(f"year must be an int: {year!r}")
    return Path(output_dir) / str(year)


def build_input_files(
    input_dir: Path = INPUT_DIR,
    target_years: Sequence[int] = TARGET_YEARS,
    input_file_template: str = INPUT_FILE_TEMPLATE,
) -> dict[int, Path]:
    files: dict[int, Path] = {}
    for year in target_years:
        if not isinstance(year, int):
            raise ValueError(f"target year must be an int: {year!r}")
        files[year] = Path(input_dir) / input_file_template.format(year=year)
    return files


def reset_year_output_dir(year_output_dir: Path) -> None:
    if year_output_dir.exists():
        if not year_output_dir.is_dir():
            raise NotADirectoryError(
                f"Step9 Ecoregion3 year output path is not a directory: {year_output_dir}"
            )
        shutil.rmtree(year_output_dir)
    year_output_dir.mkdir(parents=True, exist_ok=True)
```

- [ ] **Step 4: Run tests and confirm GREEN**

Run the same focused pytest command from Step 2.

Expected: PASS.

- [ ] **Step 5: Commit Task 1**

Run:

```bash
git add datapreparation/step9_tag_ecoregion3.py tests/test_step9_tag_ecoregion3.py
git commit -m "feat: add step9 ecoregion3 skeleton"
```

---

## Task 2: Temporary Points And Grouped Ecoregion Tables

**Files:**
- Modify: `datapreparation/step9_tag_ecoregion3.py`
- Modify: `tests/test_step9_tag_ecoregion3.py`

- [ ] **Step 1: Add failing tests for point filtering and ecoregion grouping**

Append these helpers and tests to `tests/test_step9_tag_ecoregion3.py`:

```python
def test_create_year_points_table_projects_three_columns_and_filters_coordinates(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "points.parquet"
    con = step9.create_duckdb_connection()
    try:
        con.execute(
            """
            COPY (
                SELECT *
                FROM (
                    VALUES
                        ('inside', 0.5, 0.5, 'unused'),
                        ('null-lon', NULL, 0.5, 'unused'),
                        ('bad-lon', 181.0, 0.5, 'unused'),
                        ('bad-lat', 0.5, -91.0, 'unused')
                ) AS t("id", "decimalLongitude", "decimalLatitude", "extra")
            )
            TO ?
            (FORMAT PARQUET)
            """,
            [str(input_file)],
        )

        row_count = step9.create_year_points_table(con, input_file)

        assert row_count == 1
        assert con.execute(
            f'DESCRIBE SELECT * FROM "{step9.POINT_TABLE}"'
        ).fetchall() == [
            ("id", "VARCHAR", "YES", None, None, None),
            ("decimalLongitude", "DOUBLE", "YES", None, None, None),
            ("decimalLatitude", "DOUBLE", "YES", None, None, None),
        ]
        assert con.execute(
            f'SELECT "id" FROM "{step9.POINT_TABLE}"'
        ).fetchall() == [("inside",)]
    finally:
        con.close()


def test_create_year_points_table_reports_missing_required_column(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "missing.parquet"
    con = step9.create_duckdb_connection()
    try:
        con.execute(
            """
            COPY (
                SELECT 'p1'::VARCHAR AS "id", 0.5::DOUBLE AS "decimalLongitude"
            )
            TO ?
            (FORMAT PARQUET)
            """,
            [str(input_file)],
        )

        with pytest.raises(ValueError, match="decimalLatitude"):
            step9.create_year_points_table(con, input_file)
    finally:
        con.close()


def test_create_year_ecoregion_table_groups_same_eco_name_geometries() -> None:
    con = step9.create_duckdb_connection()
    try:
        source_query = """
            SELECT
                'eco-a'::VARCHAR AS "ECO_NAME",
                ST_GeomFromText('POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))') AS "geom"
            UNION ALL
            SELECT
                'eco-a'::VARCHAR AS "ECO_NAME",
                ST_GeomFromText('POLYGON ((2 0, 3 0, 3 1, 2 1, 2 0))') AS "geom"
            UNION ALL
            SELECT
                'eco-b'::VARCHAR AS "ECO_NAME",
                ST_GeomFromText('POLYGON ((10 10, 11 10, 11 11, 10 11, 10 10))') AS "geom"
        """

        row_count = step9.create_year_ecoregion_table(
            con,
            source_query=source_query,
        )

        assert row_count == 2
        assert step9.iter_ecoregion_names(con) == ("eco-a", "eco-b")
        assert con.execute(
            f"""
            SELECT ST_Within(
                ST_Point(2.5, 0.5),
                "geom"
            )
            FROM "{step9.ECOREGION_TABLE}"
            WHERE "ECO_NAME" = 'eco-a'
            """
        ).fetchone() == (True,)
    finally:
        con.close()
```

- [ ] **Step 2: Run tests and confirm RED**

Run:

```bash
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m pytest tests/test_step9_tag_ecoregion3.py::test_create_year_points_table_projects_three_columns_and_filters_coordinates tests/test_step9_tag_ecoregion3.py::test_create_year_points_table_reports_missing_required_column tests/test_step9_tag_ecoregion3.py::test_create_year_ecoregion_table_groups_same_eco_name_geometries -q'
```

Expected: FAIL because table helpers are not implemented.

- [ ] **Step 3: Implement table validation and creation helpers**

Add these functions to `datapreparation/step9_tag_ecoregion3.py`:

```python
def _get_query_columns(
    con: duckdb.DuckDBPyConnection,
    query_sql: str,
) -> tuple[str, ...]:
    description = con.execute(f"DESCRIBE ({query_sql})").fetchall()
    return tuple(row[0] for row in description)


def validate_query_columns(
    con: duckdb.DuckDBPyConnection,
    query_sql: str,
    required_columns: Sequence[str],
    context: str,
) -> None:
    columns = set(_get_query_columns(con, query_sql))
    missing = tuple(column for column in required_columns if column not in columns)
    if missing:
        raise ValueError(f"{context} missing required columns: {missing!r}")


def get_parquet_columns(
    con: duckdb.DuckDBPyConnection,
    input_file: Path,
) -> tuple[str, ...]:
    input_literal = _quote_duckdb_string_literal(input_file.as_posix())
    return _get_query_columns(con, f"SELECT * FROM read_parquet({input_literal})")


def validate_parquet_columns(
    con: duckdb.DuckDBPyConnection,
    input_file: Path,
    required_columns: Sequence[str] = POINT_INPUT_COLUMNS,
) -> None:
    columns = set(get_parquet_columns(con, input_file))
    missing = tuple(column for column in required_columns if column not in columns)
    if missing:
        raise ValueError(f"Input parquet missing required columns: {missing!r}")


def create_year_points_table(
    con: duckdb.DuckDBPyConnection,
    input_file: Path,
) -> int:
    if not input_file.is_file():
        raise FileNotFoundError(f"Input parquet file not found: {input_file}")
    validate_parquet_columns(con, input_file)
    input_literal = _quote_duckdb_string_literal(input_file.as_posix())
    point_table = _quote_duckdb_identifier(POINT_TABLE)
    con.execute(f"DROP TABLE IF EXISTS {point_table}")
    con.execute(
        f"""
        CREATE TEMP TABLE {point_table} AS
        SELECT
            {_quote_duckdb_identifier(ID_COLUMN)},
            {_quote_duckdb_identifier(LONGITUDE_COLUMN)},
            {_quote_duckdb_identifier(LATITUDE_COLUMN)}
        FROM read_parquet({input_literal})
        WHERE {_quote_duckdb_identifier(LONGITUDE_COLUMN)} IS NOT NULL
          AND {_quote_duckdb_identifier(LATITUDE_COLUMN)} IS NOT NULL
          AND {_quote_duckdb_identifier(LONGITUDE_COLUMN)}
              BETWEEN {MIN_LONGITUDE} AND {MAX_LONGITUDE}
          AND {_quote_duckdb_identifier(LATITUDE_COLUMN)}
              BETWEEN {MIN_LATITUDE} AND {MAX_LATITUDE}
        """
    )
    return con.execute(f"SELECT COUNT(*) FROM {point_table}").fetchone()[0]


def create_year_ecoregion_table(
    con: duckdb.DuckDBPyConnection,
    shapefile: Path = ECOREGION_SHAPEFILE,
    source_query: str | None = None,
) -> int:
    if source_query is None:
        if not shapefile.is_file():
            raise FileNotFoundError(f"Ecoregion shapefile not found: {shapefile}")
        source_literal = _quote_duckdb_string_literal(shapefile.as_posix())
        source_query = f"SELECT * FROM ST_Read({source_literal})"
    validate_query_columns(
        con,
        source_query,
        (ECO_NAME_COLUMN, GEOMETRY_COLUMN),
        "Ecoregion source",
    )
    ecoregion_table = _quote_duckdb_identifier(ECOREGION_TABLE)
    con.execute(f"DROP TABLE IF EXISTS {ecoregion_table}")
    con.execute(
        f"""
        CREATE TEMP TABLE {ecoregion_table} AS
        WITH source AS (
            {source_query.strip()}
        )
        SELECT
            {_quote_duckdb_identifier(ECO_NAME_COLUMN)},
            ST_Union_Agg({_quote_duckdb_identifier(GEOMETRY_COLUMN)})
                AS {_quote_duckdb_identifier(GEOMETRY_COLUMN)}
        FROM source
        GROUP BY {_quote_duckdb_identifier(ECO_NAME_COLUMN)}
        """
    )
    return con.execute(f"SELECT COUNT(*) FROM {ecoregion_table}").fetchone()[0]


def iter_ecoregion_names(
    con: duckdb.DuckDBPyConnection,
) -> tuple[str, ...]:
    return tuple(
        row[0]
        for row in con.execute(
            f"""
            SELECT {_quote_duckdb_identifier(ECO_NAME_COLUMN)}
            FROM {_quote_duckdb_identifier(ECOREGION_TABLE)}
            ORDER BY {_quote_duckdb_identifier(ECO_NAME_COLUMN)}
            """
        ).fetchall()
    )
```

- [ ] **Step 4: Run tests and confirm GREEN**

Run the same focused pytest command from Step 2.

Expected: PASS.

- [ ] **Step 5: Commit Task 2**

Run:

```bash
git add datapreparation/step9_tag_ecoregion3.py tests/test_step9_tag_ecoregion3.py
git commit -m "feat: build step9 ecoregion3 temp tables"
```

---

## Task 3: Per-Ecoregion Query And Parquet Writes

**Files:**
- Modify: `datapreparation/step9_tag_ecoregion3.py`
- Modify: `tests/test_step9_tag_ecoregion3.py`

- [ ] **Step 1: Add failing tests for ST_Within output and zero-match behavior**

Append these tests to `tests/test_step9_tag_ecoregion3.py`:

```python
def test_process_ecoregion_writes_four_columns_and_excludes_boundary(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "points.parquet"
    output_dir = tmp_path / "out"
    con = step9.create_duckdb_connection()
    try:
        con.execute(
            """
            COPY (
                SELECT *
                FROM (
                    VALUES
                        ('inside', 0.5, 0.5),
                        ('boundary', 0.0, 0.5),
                        ('outside', 2.0, 2.0)
                ) AS t("id", "decimalLongitude", "decimalLatitude")
            )
            TO ?
            (FORMAT PARQUET)
            """,
            [str(input_file)],
        )
        step9.create_year_points_table(con, input_file)
        step9.create_year_ecoregion_table(
            con,
            source_query="""
                SELECT
                    'eco-a'::VARCHAR AS "ECO_NAME",
                    ST_GeomFromText('POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))') AS "geom"
            """,
        )

        output_file = step9.process_ecoregion(con, "eco-a", output_dir)

        assert output_file == output_dir / "eco_a.parquet"
        assert output_file.exists()
        assert con.execute(
            "DESCRIBE SELECT * FROM read_parquet(?)",
            [str(output_file)],
        ).fetchall() == [
            ("id", "VARCHAR", "YES", None, None, None),
            ("decimalLongitude", "DOUBLE", "YES", None, None, None),
            ("decimalLatitude", "DOUBLE", "YES", None, None, None),
            ("ECO_NAME", "VARCHAR", "YES", None, None, None),
        ]
        assert con.execute(
            'SELECT "id", "ECO_NAME" FROM read_parquet(?)',
            [str(output_file)],
        ).fetchall() == [("inside", "eco-a")]
    finally:
        con.close()


def test_process_ecoregion_removes_zero_match_output(tmp_path: Path) -> None:
    input_file = tmp_path / "points.parquet"
    output_dir = tmp_path / "out"
    stale_output = output_dir / "eco_a.parquet"
    output_dir.mkdir()
    stale_output.write_text("stale", encoding="utf-8")
    con = step9.create_duckdb_connection()
    try:
        con.execute(
            """
            COPY (
                SELECT 'outside'::VARCHAR AS "id",
                       10.0::DOUBLE AS "decimalLongitude",
                       10.0::DOUBLE AS "decimalLatitude"
            )
            TO ?
            (FORMAT PARQUET)
            """,
            [str(input_file)],
        )
        step9.create_year_points_table(con, input_file)
        step9.create_year_ecoregion_table(
            con,
            source_query="""
                SELECT
                    'eco-a'::VARCHAR AS "ECO_NAME",
                    ST_GeomFromText('POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))') AS "geom"
            """,
        )

        output_file = step9.process_ecoregion(con, "eco-a", output_dir)

        assert output_file is None
        assert not stale_output.exists()
    finally:
        con.close()
```

- [ ] **Step 2: Run tests and confirm RED**

Run:

```bash
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m pytest tests/test_step9_tag_ecoregion3.py::test_process_ecoregion_writes_four_columns_and_excludes_boundary tests/test_step9_tag_ecoregion3.py::test_process_ecoregion_removes_zero_match_output -q'
```

Expected: FAIL because per-ecoregion query and write helpers are not implemented.

- [ ] **Step 3: Implement per-ecoregion query and direct writes**

Add these functions to `datapreparation/step9_tag_ecoregion3.py`:

```python
def build_ecoregion_output_file(year_output_dir: Path, eco_name: str) -> Path:
    return Path(year_output_dir) / safe_ecoregion_filename(eco_name)


def build_tagged_ecoregion_query(eco_name: str) -> str:
    eco_literal = _quote_duckdb_string_literal(eco_name)
    point_table = _quote_duckdb_identifier(POINT_TABLE)
    ecoregion_table = _quote_duckdb_identifier(ECOREGION_TABLE)
    longitude = _qualified_duckdb_identifier("p", LONGITUDE_COLUMN)
    latitude = _qualified_duckdb_identifier("p", LATITUDE_COLUMN)
    geometry = _qualified_duckdb_identifier("e", GEOMETRY_COLUMN)
    return f"""
    SELECT
        {_qualified_duckdb_identifier("p", ID_COLUMN)} AS {_quote_duckdb_identifier(ID_COLUMN)},
        {_qualified_duckdb_identifier("p", LONGITUDE_COLUMN)} AS {_quote_duckdb_identifier(LONGITUDE_COLUMN)},
        {_qualified_duckdb_identifier("p", LATITUDE_COLUMN)} AS {_quote_duckdb_identifier(LATITUDE_COLUMN)},
        {_qualified_duckdb_identifier("e", ECO_NAME_COLUMN)} AS {_quote_duckdb_identifier(ECO_NAME_COLUMN)}
    FROM {point_table} AS "p"
    INNER JOIN {ecoregion_table} AS "e"
        ON {_qualified_duckdb_identifier("e", ECO_NAME_COLUMN)} = {eco_literal}
       AND ST_Within(ST_Point({longitude}, {latitude}), {geometry})
    """


def get_query_columns(
    con: duckdb.DuckDBPyConnection,
    query_sql: str,
) -> tuple[str, ...]:
    return _get_query_columns(con, query_sql)


def count_query_rows(con: duckdb.DuckDBPyConnection, query_sql: str) -> int:
    return con.execute(f"SELECT COUNT(*) FROM ({query_sql})").fetchone()[0]


def copy_ecoregion_result(
    con: duckdb.DuckDBPyConnection,
    query_sql: str,
    output_file: Path,
) -> Path | None:
    validate_query_columns(
        con,
        query_sql,
        OUTPUT_COLUMNS,
        f"Step9 Ecoregion3 output query for {output_file}",
    )
    row_count = count_query_rows(con, query_sql)
    if row_count == 0:
        output_file.unlink(missing_ok=True)
        return None
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_literal = _quote_duckdb_string_literal(output_file.as_posix())
    con.execute(
        f"""
        COPY (
            {query_sql}
        )
        TO {output_literal}
        (FORMAT PARQUET)
        """
    )
    return output_file


def process_ecoregion(
    con: duckdb.DuckDBPyConnection,
    eco_name: str,
    year_output_dir: Path,
) -> Path | None:
    output_file = build_ecoregion_output_file(year_output_dir, eco_name)
    query_sql = build_tagged_ecoregion_query(eco_name)
    result = copy_ecoregion_result(con, query_sql, output_file)
    if result is None:
        LOGGER.info("Skipped Step9 Ecoregion3 ecoregion with zero matches: %s", eco_name)
        return None
    row_count = count_query_rows(con, f"SELECT * FROM read_parquet({_quote_duckdb_string_literal(result.as_posix())})")
    LOGGER.info(
        "Wrote Step9 Ecoregion3 ecoregion tags: %s (%s rows)",
        result,
        row_count,
    )
    return result
```

- [ ] **Step 4: Run tests and confirm GREEN**

Run the same focused pytest command from Step 2.

Expected: PASS.

- [ ] **Step 5: Commit Task 3**

Run:

```bash
git add datapreparation/step9_tag_ecoregion3.py tests/test_step9_tag_ecoregion3.py
git commit -m "feat: write step9 ecoregion3 outputs"
```

---

## Task 4: Year/Main Orchestration And Full Verification

**Files:**
- Modify: `datapreparation/step9_tag_ecoregion3.py`
- Modify: `tests/test_step9_tag_ecoregion3.py`

- [ ] **Step 1: Add failing tests for year orchestration and main**

Append these tests to `tests/test_step9_tag_ecoregion3.py`:

```python
def test_process_year_file_resets_output_dir_and_writes_ecoregion_files(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "global_2024.parquet"
    output_dir = tmp_path / "output"
    stale_dir = output_dir / "2024"
    stale_dir.mkdir(parents=True)
    (stale_dir / "rows_000001_000010.parquet").write_text("stale", encoding="utf-8")
    con = step9.create_duckdb_connection()
    try:
        con.execute(
            """
            COPY (
                SELECT *
                FROM (
                    VALUES
                        ('inside-a', 0.5, 0.5),
                        ('inside-b', 2.5, 0.5),
                        ('outside', 10.0, 10.0)
                ) AS t("id", "decimalLongitude", "decimalLatitude")
            )
            TO ?
            (FORMAT PARQUET)
            """,
            [str(input_file)],
        )

        output_files = step9.process_year_file(
            con,
            input_file=input_file,
            year=2024,
            output_dir=output_dir,
            ecoregion_source_query="""
                SELECT
                    'eco-a'::VARCHAR AS "ECO_NAME",
                    ST_GeomFromText('POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))') AS "geom"
                UNION ALL
                SELECT
                    'eco-b'::VARCHAR AS "ECO_NAME",
                    ST_GeomFromText('POLYGON ((2 0, 3 0, 3 1, 2 1, 2 0))') AS "geom"
            """,
        )

        assert tuple(path.name for path in output_files) == (
            "eco_a.parquet",
            "eco_b.parquet",
        )
        assert not (stale_dir / "rows_000001_000010.parquet").exists()
        assert con.execute(
            'SELECT "id" FROM read_parquet(?)',
            [str(stale_dir / "eco_a.parquet")],
        ).fetchall() == [("inside-a",)]
    finally:
        con.close()


def test_main_processes_configured_year_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    ecoregion_file = tmp_path / "ecoregions.geojson"
    input_dir.mkdir()
    ecoregion_file.write_text(
        """
        {
          "type": "FeatureCollection",
          "features": [
            {
              "type": "Feature",
              "properties": {"ECO_NAME": "eco-a"},
              "geometry": {
                "type": "Polygon",
                "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]
              }
            }
          ]
        }
        """,
        encoding="utf-8",
    )
    con = step9.create_duckdb_connection()
    try:
        con.execute(
            """
            COPY (
                SELECT 'inside'::VARCHAR AS "id",
                       0.5::DOUBLE AS "decimalLongitude",
                       0.5::DOUBLE AS "decimalLatitude"
            )
            TO ?
            (FORMAT PARQUET)
            """,
            [str(input_dir / "global_2024.parquet")],
        )
    finally:
        con.close()

    monkeypatch.setattr(step9, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step9, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(step9, "ECOREGION_SHAPEFILE", ecoregion_file)
    monkeypatch.setattr(step9, "TARGET_YEARS", (2024,))

    output_files = step9.main()

    assert output_files == [output_dir / "2024" / "eco_a.parquet"]
```

- [ ] **Step 2: Run tests and confirm RED**

Run:

```bash
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m pytest tests/test_step9_tag_ecoregion3.py::test_process_year_file_resets_output_dir_and_writes_ecoregion_files tests/test_step9_tag_ecoregion3.py::test_main_processes_configured_year_files -q'
```

Expected: FAIL because `process_year_file()` and `main()` are not implemented.

- [ ] **Step 3: Implement orchestration**

Add these functions to `datapreparation/step9_tag_ecoregion3.py`:

```python
def process_year_file(
    con: duckdb.DuckDBPyConnection,
    input_file: Path,
    year: int,
    output_dir: Path = OUTPUT_DIR,
    ecoregion_shapefile: Path = ECOREGION_SHAPEFILE,
    ecoregion_source_query: str | None = None,
) -> tuple[Path, ...]:
    year_output_dir = build_year_output_dir(output_dir, year)
    if not input_file.is_file():
        raise FileNotFoundError(f"Input parquet file not found: {input_file}")
    reset_year_output_dir(year_output_dir)
    raw_count = con.execute(
        "SELECT COUNT(*) FROM read_parquet(?)",
        [str(input_file)],
    ).fetchone()[0]
    valid_count = create_year_points_table(con, input_file)
    ecoregion_count = create_year_ecoregion_table(
        con,
        shapefile=ecoregion_shapefile,
        source_query=ecoregion_source_query,
    )
    eco_names = iter_ecoregion_names(con)
    validate_ecoregion_filenames(eco_names)
    LOGGER.info(
        "Processing Step9 Ecoregion3 year %s: %s raw points, %s valid points, %s ecoregions",
        year,
        raw_count,
        valid_count,
        ecoregion_count,
    )
    output_files = []
    for eco_name in eco_names:
        output_file = process_ecoregion(con, eco_name, year_output_dir)
        if output_file is not None:
            output_files.append(output_file)
    LOGGER.info(
        "Finished Step9 Ecoregion3 year %s: %s output files",
        year,
        len(output_files),
    )
    return tuple(output_files)


def main() -> list[Path]:
    configure_logging()
    if not INPUT_DIR.is_dir():
        raise FileNotFoundError(f"Input directory not found: {INPUT_DIR}")
    if not ECOREGION_SHAPEFILE.is_file():
        raise FileNotFoundError(f"Ecoregion shapefile not found: {ECOREGION_SHAPEFILE}")
    input_files = build_input_files()
    missing = tuple(path for path in input_files.values() if not path.is_file())
    if missing:
        raise FileNotFoundError(f"Configured input parquet files not found: {missing!r}")

    con = create_duckdb_connection()
    output_files: list[Path] = []
    try:
        for year, input_file in input_files.items():
            output_files.extend(
                process_year_file(
                    con,
                    input_file=input_file,
                    year=year,
                    output_dir=OUTPUT_DIR,
                    ecoregion_shapefile=ECOREGION_SHAPEFILE,
                )
            )
    finally:
        con.close()
    return output_files


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run focused tests and confirm GREEN**

Run the same focused pytest command from Step 2.

Expected: PASS.

- [ ] **Step 5: Run all Step9 Ecoregion3 tests**

Run:

```bash
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m pytest tests/test_step9_tag_ecoregion3.py'
```

Expected: PASS.

- [ ] **Step 6: Run ruff and py_compile**

Run:

```bash
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m ruff check datapreparation/step9_tag_ecoregion3.py tests/test_step9_tag_ecoregion3.py'
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m py_compile datapreparation/step9_tag_ecoregion3.py'
```

Expected: both commands exit 0.

- [ ] **Step 7: Commit Task 4**

Run:

```bash
git add datapreparation/step9_tag_ecoregion3.py tests/test_step9_tag_ecoregion3.py
git commit -m "feat: orchestrate step9 ecoregion3 processing"
```

---

## Final Acceptance Checklist

After all implementation tasks are complete, the orchestrator must independently verify:

- `datapreparation/step9_tag_ecoregion3.py` begins with an up-to-date Chinese top comment block.
- Module-level configuration constants are at the top after imports.
- No CLI argument parsing was added.
- No pandas or GeoPandas import exists in production code.
- No helper import from `step9_tag_ecoregion.py` or `step9_tag_ecoregion2.py` exists.
- The final point-in-polygon query uses `ST_Within(ST_Point(...), geom)`.
- There is no per-ecoregion bbox predicate or `ST_MakeEnvelope` prefilter in Ecoregion3.
- Output columns are exactly `OUTPUT_COLUMNS`.
- Full verification commands pass:

```bash
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m pytest tests/test_step9_tag_ecoregion3.py'
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m ruff check datapreparation/step9_tag_ecoregion3.py tests/test_step9_tag_ecoregion3.py'
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m py_compile datapreparation/step9_tag_ecoregion3.py'
```
