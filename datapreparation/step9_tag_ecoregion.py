"""
用途：
  为 GBIF_format 点位数据标注陆地生态区层级字段。
流程：
  1. 逐个读取 sync/GBIF_format/*.parquet，每次只投影 id、decimalLongitude、decimalLatitude 三列。
  2. 使用 sync/GISData/Ecoregions2017.shp 的 ECO_NAME 与 geom 做 DuckDB SPATIAL_JOIN。
  3. 通过 ECO_NAME 小表补充 BIOME_NAME、REALM。
  4. 将六列窄表写出到 sync/step9_tagged_ecoregion/[原文件名].parquet，同名文件直接覆盖。
参考文档：
  docs/superpowers/specs/2026-06-17-step9-ecoregion-design.md。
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


# 项目根目录；用于拼接默认输入输出路径。
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# GBIF_format parquet 输入目录。
INPUT_DIR = PROJECT_ROOT / "sync" / "GBIF_format"

# 生态区标注结果输出目录。
OUTPUT_DIR = PROJECT_ROOT / "sync" / "step9_tagged_ecoregion"

# 生态区 shapefile；需包含 ECO_NAME、BIOME_NAME、REALM、geom。
ECOREGION_SHAPEFILE = PROJECT_ROOT / "sync" / "GISData" / "Ecoregions2017.shp"

# 输入目录中需要处理的 parquet 文件匹配模式。
INPUT_FILE_PATTERN = "*.parquet"

# 样点稳定标识列名。
ID_COLUMN = "id"

# 样点经度列名。
LONGITUDE_COLUMN = "decimalLongitude"

# 样点纬度列名。
LATITUDE_COLUMN = "decimalLatitude"

# 生态区名称列名。
ECO_NAME_COLUMN = "ECO_NAME"

# 生物群系名称列名。
BIOME_NAME_COLUMN = "BIOME_NAME"

# 生物地理界列名。
REALM_COLUMN = "REALM"

# DuckDB spatial 读取 shapefile 后的几何列名。
GEOMETRY_COLUMN = "geom"

# GBIF parquet 输入只允许读取的窄表列。
POINT_INPUT_COLUMNS = (ID_COLUMN, LONGITUDE_COLUMN, LATITUDE_COLUMN)

# Step9 输出 parquet 的列名和顺序。
OUTPUT_COLUMNS = (
    ID_COLUMN,
    LONGITUDE_COLUMN,
    LATITUDE_COLUMN,
    ECO_NAME_COLUMN,
    BIOME_NAME_COLUMN,
    REALM_COLUMN,
)

# 生态区属性表需要保留的非几何字段。
ECOREGION_ATTRIBUTE_COLUMNS = (
    ECO_NAME_COLUMN,
    BIOME_NAME_COLUMN,
    REALM_COLUMN,
)

# DuckDB 临时文件目录。
DUCKDB_TEMP_DIR = PROJECT_ROOT / "sync" / ".duckdb_tmp"

# DuckDB 可使用线程数。
DUCKDB_THREADS = 6

# DuckDB 内存限制。
DUCKDB_MEMORY_LIMIT = "24GB"

# DuckDB 是否保留插入顺序；关闭可降低大数据处理开销。
DUCKDB_PRESERVE_INSERTION_ORDER = False

LOGGER = logging.getLogger(__name__)


def _quote_duckdb_identifier(identifier: str) -> str:
    """Return a safely quoted DuckDB identifier."""
    if not isinstance(identifier, str):
        raise TypeError(f"DuckDB identifier must be str: {identifier!r}")
    return f'"{identifier.replace(chr(34), chr(34) + chr(34))}"'


def _qualified_duckdb_identifier(table_alias: str, identifier: str) -> str:
    """Return a safely quoted DuckDB identifier qualified by table alias."""
    return (
        f"{_quote_duckdb_identifier(table_alias)}."
        f"{_quote_duckdb_identifier(identifier)}"
    )


def _quote_duckdb_string_literal(value: str) -> str:
    """Return a safely quoted DuckDB string literal."""
    if not isinstance(value, str):
        raise TypeError(f"DuckDB string literal must be str: {value!r}")
    return f"'{value.replace(chr(39), chr(39) + chr(39))}'"


def create_duckdb_connection() -> duckdb.DuckDBPyConnection:
    """Create an in-memory DuckDB connection configured for Step9 queries."""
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


def _build_point_select_list(
    columns: tuple[str, ...] = POINT_INPUT_COLUMNS,
) -> str:
    """Build the explicit GBIF point projection used by read_parquet."""
    return ",\n            ".join(
        _quote_duckdb_identifier(column) for column in columns
    )


def build_tagged_ecoregion_query(input_file: Path) -> str:
    """Build the narrow Step9 ecoregion tagging query for one parquet file."""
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
    longitude = _qualified_duckdb_identifier("p", LONGITUDE_COLUMN)
    latitude = _qualified_duckdb_identifier("p", LATITUDE_COLUMN)
    geometry = _qualified_duckdb_identifier("g", GEOMETRY_COLUMN)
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
        ON ST_Intersects({geometry}, ST_Point({longitude}, {latitude}))
    INNER JOIN "ecoregion_lookup" AS "l"
        ON {_qualified_duckdb_identifier("g", ECO_NAME_COLUMN)} = {_qualified_duckdb_identifier("l", ECO_NAME_COLUMN)}
    """


def validate_query_columns(
    con: duckdb.DuckDBPyConnection,
    query_sql: str,
    expected_columns: tuple[str, ...],
    source_name: str,
) -> None:
    """Validate that a query returns exactly the expected column contract."""
    rows = con.execute(f"DESCRIBE {query_sql.strip()}").fetchall()
    actual_columns = tuple(str(row[0]) for row in rows)
    if actual_columns != expected_columns:
        raise ValueError(
            f"{source_name} columns do not match contract: "
            f"expected={expected_columns!r}, actual={actual_columns!r}"
        )


def validate_spatial_join_plan(plan_text: str) -> None:
    """Require DuckDB's physical plan to include a spatial join."""
    if "SPATIAL_JOIN" not in plan_text.upper():
        raise RuntimeError("DuckDB plan does not contain SPATIAL_JOIN")


def _clean_plan_line(line: str) -> str:
    """Return a readable DuckDB plan line without box-drawing clutter."""
    return line.strip().strip("|").strip("│").strip()


def _split_duckdb_plan_cells(line: str) -> tuple[str, ...]:
    """Split one DuckDB box-rendered plan row into side-by-side cells."""
    if "│" not in line:
        return ()
    parts = line.split("│")[1:-1]
    return tuple(part.strip() for part in parts if part != "")


def _extract_parquet_projection_columns(plan_text: str) -> tuple[str, ...]:
    """Extract projected parquet columns from the first READ_PARQUET plan block."""
    read_parquet_cell_index = None
    projections_seen = False
    projection_columns = []

    for line in plan_text.splitlines():
        cells = _split_duckdb_plan_cells(line)
        if cells:
            if read_parquet_cell_index is None:
                for index, cell in enumerate(cells):
                    if "READ_PARQUET" in cell.upper():
                        read_parquet_cell_index = index
                        break
                continue

            if read_parquet_cell_index >= len(cells):
                if projections_seen and projection_columns:
                    break
                continue
            plan_entry = cells[read_parquet_cell_index]
        else:
            plan_entry = _clean_plan_line(line)

        if read_parquet_cell_index is None:
            read_parquet_seen = "READ_PARQUET" in plan_entry.upper()
            if read_parquet_seen:
                read_parquet_cell_index = 0
            continue

        upper_entry = plan_entry.upper()
        if not projections_seen:
            if "PROJECTIONS:" not in upper_entry:
                continue
            projections_seen = True
            after_label = plan_entry.split(":", maxsplit=1)[1].strip()
            if after_label:
                projection_columns.extend(
                    column.strip()
                    for column in after_label.split(",")
                    if column.strip()
                )
            continue

        if not plan_entry:
            break
        if ":" in plan_entry or plan_entry.startswith("~"):
            break
        if upper_entry in {"READ_PARQUET", "SPATIAL_JOIN"}:
            break
        projection_columns.append(plan_entry)

    return tuple(projection_columns)


def validate_parquet_projection_plan(
    plan_text: str,
    expected_columns: tuple[str, ...] = POINT_INPUT_COLUMNS,
) -> None:
    """Validate that the parquet scan projects only expected point columns."""
    projection_columns = _extract_parquet_projection_columns(plan_text)
    unexpected_columns = [
        column for column in projection_columns if column not in expected_columns
    ]
    if unexpected_columns:
        raise RuntimeError(
            "DuckDB plan contains unexpected parquet projection columns: "
            f"{unexpected_columns}"
        )

    missing_columns = [
        column for column in expected_columns if column not in projection_columns
    ]
    if missing_columns:
        raise RuntimeError(
            "DuckDB plan is missing required parquet projection columns: "
            f"{missing_columns}"
        )
