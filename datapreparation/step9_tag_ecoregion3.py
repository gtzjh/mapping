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
  输入/输出路径、生态区 shapefile 路径、TARGET_YEARS、年度文件名模板、
  DuckDB 线程数、内存限制和临时目录。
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


# Project root used to resolve default sync/ input and output paths.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Directory containing yearly GBIF parquet files named by INPUT_FILE_TEMPLATE.
INPUT_DIR = PROJECT_ROOT / "sync" / "GBIF_format"
# Directory where per-year ecoregion parquet folders are recreated.
OUTPUT_DIR = PROJECT_ROOT / "sync" / "step9_tagged_ecoregion"
# Source Ecoregions2017 shapefile; must contain ECO_NAME geometries.
ECOREGION_SHAPEFILE = PROJECT_ROOT / "sync" / "GISData" / "Ecoregions2017.shp"
# Years to process; defaults to the 2024 global GBIF file.
TARGET_YEARS = (2024,)
# Yearly input filename pattern; must include the {year} placeholder.
INPUT_FILE_TEMPLATE = "global_{year}.parquet"
# DuckDB spill/temp directory for spatial processing intermediates.
DUCKDB_TEMP_DIR = PROJECT_ROOT / "sync" / ".duckdb_tmp"
# DuckDB worker thread count for this preprocessing script.
DUCKDB_THREADS = 6
# DuckDB memory limit string, using DuckDB units such as GB.
DUCKDB_MEMORY_LIMIT = "24GB"
# Disable insertion-order preservation to reduce DuckDB memory pressure.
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
    if "{year}" not in input_file_template:
        raise ValueError("input_file_template must include {year}")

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
                "Step9 Ecoregion3 year output path is not a directory: "
                f"{year_output_dir}"
            )
        shutil.rmtree(year_output_dir)
    year_output_dir.mkdir(parents=True, exist_ok=True)


def _get_query_columns(
    con: duckdb.DuckDBPyConnection,
    query_sql: str,
) -> tuple[str, ...]:
    query_sql = query_sql.strip().removesuffix(";")
    rows = con.execute(
        f"""
        DESCRIBE SELECT *
        FROM ({query_sql}) AS "step9_schema_source"
        """
    ).fetchall()
    return tuple(row[0] for row in rows)


def validate_query_columns(
    con: duckdb.DuckDBPyConnection,
    query_sql: str,
    required_columns: Sequence[str],
    context: str,
) -> None:
    columns = set(_get_query_columns(con, query_sql))
    missing_columns = tuple(
        column for column in required_columns if column not in columns
    )
    if missing_columns:
        raise ValueError(
            f"{context} is missing required columns: "
            f"{', '.join(missing_columns)}"
        )


def get_parquet_columns(
    con: duckdb.DuckDBPyConnection,
    input_file: Path,
) -> tuple[str, ...]:
    query_sql = (
        "SELECT * FROM read_parquet("
        f"{_quote_duckdb_string_literal(str(input_file))}"
        ")"
    )
    return _get_query_columns(con, query_sql)


def validate_parquet_columns(
    con: duckdb.DuckDBPyConnection,
    input_file: Path,
    required_columns: Sequence[str] = POINT_INPUT_COLUMNS,
) -> None:
    columns = set(get_parquet_columns(con, input_file))
    missing_columns = tuple(
        column for column in required_columns if column not in columns
    )
    if missing_columns:
        raise ValueError(
            f"Parquet file {input_file} is missing required columns: "
            f"{', '.join(missing_columns)}"
        )


def create_year_points_table(
    con: duckdb.DuckDBPyConnection,
    input_file: Path,
) -> int:
    validate_parquet_columns(con, input_file)
    source_sql = (
        "read_parquet("
        f"{_quote_duckdb_string_literal(str(input_file))}"
        ")"
    )

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {_quote_duckdb_identifier(POINT_TABLE)} AS
        SELECT
            {_quote_duckdb_identifier(ID_COLUMN)},
            {_quote_duckdb_identifier(LONGITUDE_COLUMN)}::DOUBLE
                AS {_quote_duckdb_identifier(LONGITUDE_COLUMN)},
            {_quote_duckdb_identifier(LATITUDE_COLUMN)}::DOUBLE
                AS {_quote_duckdb_identifier(LATITUDE_COLUMN)}
        FROM {source_sql}
        WHERE
            {_quote_duckdb_identifier(LONGITUDE_COLUMN)} IS NOT NULL
            AND {_quote_duckdb_identifier(LATITUDE_COLUMN)} IS NOT NULL
            AND {_quote_duckdb_identifier(LONGITUDE_COLUMN)}
                BETWEEN {MIN_LONGITUDE} AND {MAX_LONGITUDE}
            AND {_quote_duckdb_identifier(LATITUDE_COLUMN)}
                BETWEEN {MIN_LATITUDE} AND {MAX_LATITUDE}
        """
    )
    return con.execute(
        f"SELECT COUNT(*) FROM {_quote_duckdb_identifier(POINT_TABLE)}"
    ).fetchone()[0]


def create_year_ecoregion_table(
    con: duckdb.DuckDBPyConnection,
    shapefile: Path = ECOREGION_SHAPEFILE,
    source_query: str | None = None,
) -> int:
    if source_query is None:
        source_query = (
            "SELECT * FROM ST_Read("
            f"{_quote_duckdb_string_literal(str(shapefile))}"
            ")"
        )
    source_query = source_query.strip().removesuffix(";")
    validate_query_columns(
        con,
        source_query,
        (ECO_NAME_COLUMN, GEOMETRY_COLUMN),
        "Ecoregion source",
    )

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {_quote_duckdb_identifier(ECOREGION_TABLE)}
        AS
        SELECT
            {_quote_duckdb_identifier(ECO_NAME_COLUMN)},
            ST_Union_Agg({_quote_duckdb_identifier(GEOMETRY_COLUMN)})
                AS {_quote_duckdb_identifier(GEOMETRY_COLUMN)}
        FROM ({source_query}) AS "source_ecoregions"
        GROUP BY {_quote_duckdb_identifier(ECO_NAME_COLUMN)}
        """
    )
    return con.execute(
        f"SELECT COUNT(*) FROM {_quote_duckdb_identifier(ECOREGION_TABLE)}"
    ).fetchone()[0]


def iter_ecoregion_names(
    con: duckdb.DuckDBPyConnection,
) -> tuple[str, ...]:
    rows = con.execute(
        f"""
        SELECT {_quote_duckdb_identifier(ECO_NAME_COLUMN)}
        FROM {_quote_duckdb_identifier(ECOREGION_TABLE)}
        ORDER BY {_quote_duckdb_identifier(ECO_NAME_COLUMN)}
        """
    ).fetchall()
    return tuple(row[0] for row in rows)
