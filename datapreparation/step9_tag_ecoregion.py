"""
用途：
  为 GBIF_format 点位数据标注陆地生态区层级字段。
流程：
  1. 校验输入 parquet、生态区源数据和输出查询的字段契约。
  2. 从生态区 shapefile 建立 ecoregion_geom 与 ecoregion_lookup 临时窄表，并校验 ECO_NAME 映射唯一。
  3. 逐个读取 sync/GBIF_format/*.parquet，每次只投影 id、decimalLongitude、decimalLatitude 三列。
  4. 使用 ECO_NAME 与 geom 做 DuckDB SPATIAL_JOIN，再通过 ECO_NAME 小表补充 BIOME_NAME、REALM。
  5. 校验查询计划只投影三列 GBIF 输入，将六列窄表写出到 sync/step9_tagged_ecoregion/[原文件名].parquet。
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


def configure_logging(
    log_format: str = "{asctime} {levelname} {message}",
) -> logging.Logger:
    """Configure and return the Step9 logger."""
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


def get_query_columns(
    con: duckdb.DuckDBPyConnection,
    query_sql: str,
) -> tuple[str, ...]:
    """Return the output column names for a DuckDB query."""
    rows = con.execute(f"DESCRIBE {query_sql.strip()}").fetchall()
    return tuple(str(row[0]) for row in rows)


def get_parquet_columns(
    con: duckdb.DuckDBPyConnection,
    input_file: Path,
) -> tuple[str, ...]:
    """Return parquet column names from file metadata without reading rows."""
    rows = con.execute(
        """
        SELECT "name"
        FROM parquet_schema(?)
        WHERE "column_id" IS NOT NULL
          AND "column_id" > 0
        ORDER BY "column_id"
        """,
        [str(input_file)],
    ).fetchall()
    return tuple(str(row[0]) for row in rows)


def validate_parquet_columns(
    con: duckdb.DuckDBPyConnection,
    input_file: Path,
    required_columns: tuple[str, ...],
) -> None:
    """Validate that a parquet file contains all required columns."""
    actual_columns = get_parquet_columns(con, input_file)
    missing_columns = [
        column for column in required_columns if column not in actual_columns
    ]
    if missing_columns:
        raise ValueError(
            f"Parquet file is missing required columns: {missing_columns}; "
            f"input_file={input_file}"
        )


def validate_ecoregion_columns(
    con: duckdb.DuckDBPyConnection,
    source_query: str,
) -> None:
    """Validate the ecoregion source query column contract."""
    required_columns = (*ECOREGION_ATTRIBUTE_COLUMNS, GEOMETRY_COLUMN)
    actual_columns = get_query_columns(con, source_query)
    missing_columns = [
        column for column in required_columns if column not in actual_columns
    ]
    if missing_columns:
        raise ValueError(
            "Ecoregion source is missing required columns: "
            f"{missing_columns}; actual={actual_columns!r}"
        )


def create_ecoregion_tables(
    con: duckdb.DuckDBPyConnection,
    source_query: str,
) -> None:
    """Create narrow ecoregion geometry and lookup tables for tagging."""
    validate_ecoregion_columns(con, source_query)

    source_sql = source_query.strip()
    eco_name = _quote_duckdb_identifier(ECO_NAME_COLUMN)
    biome_name = _quote_duckdb_identifier(BIOME_NAME_COLUMN)
    realm = _quote_duckdb_identifier(REALM_COLUMN)
    geom = _quote_duckdb_identifier(GEOMETRY_COLUMN)
    duplicate_rows = con.execute(
        f"""
        WITH source AS (
            {source_sql}
        ),
        distinct_lookup AS (
            SELECT
                {eco_name},
                {biome_name},
                {realm}
            FROM source
            GROUP BY
                {eco_name},
                {biome_name},
                {realm}
        )
        SELECT
            {eco_name},
            COUNT(*) AS mapping_count
        FROM distinct_lookup
        GROUP BY {eco_name}
        HAVING COUNT(*) > 1
        LIMIT 5
        """
    ).fetchall()
    if duplicate_rows:
        raise ValueError(
            "ECO_NAME must map to a single BIOME_NAME/REALM combination: "
            f"{duplicate_rows!r}"
        )

    con.execute('DROP TABLE IF EXISTS "ecoregion_geom"')
    con.execute('DROP TABLE IF EXISTS "ecoregion_lookup"')
    con.execute(
        f"""
        CREATE TEMP TABLE "ecoregion_geom" AS
        WITH source AS (
            {source_sql}
        )
        SELECT
            {eco_name},
            {geom}
        FROM source
        """
    )
    con.execute(
        f"""
        CREATE TEMP TABLE "ecoregion_lookup" AS
        WITH source AS (
            {source_sql}
        )
        SELECT DISTINCT
            {eco_name},
            {biome_name},
            {realm}
        FROM source
        """
    )


def create_ecoregion_tables_from_shapefile(
    con: duckdb.DuckDBPyConnection,
    shapefile: Path = ECOREGION_SHAPEFILE,
) -> None:
    """Create ecoregion tables from the configured ecoregion shapefile."""
    if not shapefile.is_file():
        raise FileNotFoundError(f"Ecoregion shapefile not found: {shapefile}")
    shapefile_literal = _quote_duckdb_string_literal(shapefile.as_posix())
    source_query = f"""
    SELECT
        {_quote_duckdb_identifier(ECO_NAME_COLUMN)},
        {_quote_duckdb_identifier(BIOME_NAME_COLUMN)},
        {_quote_duckdb_identifier(REALM_COLUMN)},
        {_quote_duckdb_identifier(GEOMETRY_COLUMN)}
    FROM ST_Read({shapefile_literal})
    """
    create_ecoregion_tables(con, source_query)


def explain_query(
    con: duckdb.DuckDBPyConnection,
    query_sql: str,
) -> str:
    """Return DuckDB's textual EXPLAIN output for a query."""
    rows = con.execute(f"EXPLAIN {query_sql.strip()}").fetchall()
    return "\n".join(str(value) for row in rows for value in row)


def validate_query_plan(
    con: duckdb.DuckDBPyConnection,
    query_sql: str,
) -> None:
    """Validate Step9 query plan contracts."""
    plan_text = explain_query(con, query_sql)
    validate_spatial_join_plan(plan_text)
    validate_parquet_projection_plan(
        plan_text,
        expected_columns=POINT_INPUT_COLUMNS,
    )


def copy_query_to_parquet(
    con: duckdb.DuckDBPyConnection,
    query_sql: str,
    output_file: Path,
) -> None:
    """Write a query result to parquet, replacing any existing output file."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    if output_file.exists():
        output_file.unlink()
    con.execute(
        f"""
        COPY (
            {query_sql.strip()}
        )
        TO ?
        (FORMAT PARQUET)
        """,
        [str(output_file)],
    )


def process_file(
    con: duckdb.DuckDBPyConnection,
    input_file: Path,
    output_file: Path,
    validate_plan: bool = True,
) -> Path:
    """Tag one GBIF parquet file with ecoregion attributes."""
    if not input_file.is_file():
        raise FileNotFoundError(f"Input parquet file not found: {input_file}")
    validate_parquet_columns(con, input_file, POINT_INPUT_COLUMNS)

    query_sql = build_tagged_ecoregion_query(input_file)
    validate_query_columns(
        con,
        query_sql,
        OUTPUT_COLUMNS,
        f"Step9 output query for {input_file}",
    )
    if validate_plan:
        validate_query_plan(con, query_sql)
    copy_query_to_parquet(con, query_sql, output_file)
    LOGGER.info("Wrote Step9 ecoregion tags: %s", output_file)
    return output_file


def main() -> list[Path]:
    """Run Step9 ecoregion tagging for all configured GBIF parquet files."""
    logger = configure_logging()
    if not INPUT_DIR.is_dir():
        raise FileNotFoundError(f"Step9 input directory not found: {INPUT_DIR}")
    input_files = sorted(INPUT_DIR.glob(INPUT_FILE_PATTERN))
    if not input_files:
        raise FileNotFoundError(
            "No Step9 input parquet files matched "
            f"{INPUT_DIR / INPUT_FILE_PATTERN}"
        )

    con = create_duckdb_connection()
    try:
        create_ecoregion_tables_from_shapefile(con, ECOREGION_SHAPEFILE)
        output_files = []
        for input_file in input_files:
            output_file = OUTPUT_DIR / input_file.name
            logger.info("Processing Step9 file: %s", input_file)
            output_files.append(
                process_file(
                    con,
                    input_file=input_file,
                    output_file=output_file,
                )
            )
    finally:
        con.close()
    return output_files


if __name__ == "__main__":
    main()
