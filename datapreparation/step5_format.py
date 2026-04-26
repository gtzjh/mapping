# =============================================================================
# 模块目的：逐个格式化 GBIF parquet 文件，并按国家/地区边界过滤样点。
# 核心流程：遍历 INPUT_DIR 下的 parquet 文件；每个文件单独打开 DuckDB 连接；
#   用 DuckDB 校验输入列、转换输出类型、执行空间链接和 countryCode 校验；
#   基于行内容生成稳定 UUID；最后用 DuckDB COPY 直接写出 parquet。
# 参考文档：DuckDB read_parquet/COPY、DuckDB CAST/UUID、DuckDB spatial ST_Read/ST_Intersects。
# 输入目录与命名：默认读取 data/GBIF_clean/*.parquet。
# 空间数据输入：默认读取 data/GISData/regions/ISO3166A2_4326.shp，并使用 ISO_A2_EH 字段。
# 输出目录与命名：默认写入 data/GBIF_format/[input_name].parquet，与输入文件一一对应。
# 可配置参数：INPUT_DIR、OUTPUT_DIR、INPUT_FILE_PATTERN、DATA_SCHEMA、ID_COLUMN、
#   ID_HASH_FUNCTION、REGION_SHAPEFILE、COUNTRY_CODE_COLUMN、REGION_COUNTRY_CODE_FIELD、
#   LONGITUDE_COLUMN、LATITUDE_COLUMN。
# 重要说明：DATA_SCHEMA 的 key 决定输出列和顺序；不在 key 中的列会被丢弃；
#   id 由 DuckDB 生成；"NA" 是 Namibia 国家代码，不是缺失值。
# =============================================================================

"""逐个格式化 GBIF parquet 文件，按国家/地区边界过滤样点，并生成稳定 UUID。"""

import logging
from pathlib import Path

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 输入 parquet 文件目录；默认处理 step4 生成的清洗结果。
INPUT_DIR = PROJECT_ROOT / "data" / "GBIF_clean"

# 输出 parquet 文件目录；输出文件名与输入文件名一一对应。
OUTPUT_DIR = PROJECT_ROOT / "data" / "GBIF_format"

# 输入目录中需要处理的文件匹配模式。
INPUT_FILE_PATTERN = "*.parquet"

# 稳定记录标识列名。
ID_COLUMN = "id"

# DuckDB 中用于把行内容映射为 32 位十六进制摘要的函数名。
ID_HASH_FUNCTION = "md5"

# 用于空间链接和国家/地区代码校验的边界面文件。
REGION_SHAPEFILE = PROJECT_ROOT / "data" / "GISData" / "regions" / "ISO3166A2_4326.shp"

# 样点国家/地区代码列名；上游由 GBIF countrycode 标准化为 countryCode。
COUNTRY_CODE_COLUMN = "countryCode"

# 边界面属性表中用于对比样点国家/地区代码的字段名。
REGION_COUNTRY_CODE_FIELD = "ISO_A2_EH"

# 样点经度列名。
LONGITUDE_COLUMN = "decimalLongitude"

# 样点纬度列名。
LATITUDE_COLUMN = "decimalLatitude"

# DuckDB 空间扩展名称。
DUCKDB_SPATIAL_EXTENSION = "spatial"

# DuckDB 查询中临时使用的原始行号列名。
REGION_FILTER_ROW_ID_COLUMN = "_step5_region_filter_row_id"

# DuckDB 查询中临时使用的行内容摘要列名。
ROW_HASH_COLUMN = "_step5_row_hash"

# 输出列与 DuckDB SQL 类型的统一定义；这些类型决定最终 parquet schema。
DATA_SCHEMA = {
    "specieskey": "INTEGER",
    "countryCode": "VARCHAR",
    "decimalLatitude": "DOUBLE",
    "decimalLongitude": "DOUBLE",
    "coordinateUncertaintyInMeters": "DOUBLE",
    "datasetKey": "VARCHAR",
    "phylum": "VARCHAR",
    "class": "VARCHAR",
    "order": "VARCHAR",
    "family": "VARCHAR",
    "genus": "VARCHAR",
    "species": "VARCHAR",
    "scientificName": "VARCHAR",
    "year": "SMALLINT",
    ID_COLUMN: "UUID",
}

# 允许在 DATA_SCHEMA 中直接使用的 DuckDB 基础类型。
ALLOWED_DUCKDB_TYPES = {
    "BOOLEAN",
    "TINYINT",
    "SMALLINT",
    "INTEGER",
    "INT",
    "BIGINT",
    "UBIGINT",
    "FLOAT",
    "REAL",
    "DOUBLE",
    "DECIMAL",
    "VARCHAR",
    "STRING",
    "DATE",
    "TIME",
    "TIMESTAMP",
    "TIMESTAMP_TZ",
    "UUID",
}

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def quote_duckdb_identifier(identifier: str) -> str:
    """将列名或表名转义为 DuckDB SQL identifier。"""
    return f'"{identifier.replace(chr(34), chr(34) + chr(34))}"'


def quote_duckdb_string_literal(value: str) -> str:
    """将 Python 字符串转义为 DuckDB SQL string literal。"""
    return f"'{value.replace(chr(39), chr(39) + chr(39))}'"


def qualified_duckdb_identifier(table_alias: str, identifier: str) -> str:
    """返回带表别名的 DuckDB SQL identifier。"""
    return (
        f"{quote_duckdb_identifier(table_alias)}."
        f"{quote_duckdb_identifier(identifier)}"
    )


def normalize_duckdb_type(
    duckdb_type: object,
    allowed_duckdb_types: set[str] = ALLOWED_DUCKDB_TYPES,
) -> str:
    """校验并规范化 DATA_SCHEMA 中的 DuckDB 类型名。"""
    normalized_type = str(duckdb_type).strip().upper()
    base_type = normalized_type.split("(", maxsplit=1)[0].strip()
    assert base_type in allowed_duckdb_types, (
        "DATA_SCHEMA contains an unsupported DuckDB type: "
        f"{duckdb_type}"
    )
    return normalized_type


def load_duckdb_spatial_extension(
    con: duckdb.DuckDBPyConnection,
    spatial_extension: str = DUCKDB_SPATIAL_EXTENSION,
) -> None:
    """加载 DuckDB spatial 扩展；本地未安装时先安装再加载。"""
    assert spatial_extension.isidentifier(), (
        "DuckDB extension name must be a simple identifier: "
        f"{spatial_extension}"
    )

    try:
        con.execute(f"LOAD {spatial_extension}")
    except duckdb.Error:
        try:
            con.execute(f"INSTALL {spatial_extension}")
            con.execute(f"LOAD {spatial_extension}")
        except duckdb.Error as install_error:
            raise RuntimeError(
                "Failed to load DuckDB spatial extension. Install it once with "
                "`INSTALL spatial` in an environment with network access."
            ) from install_error


def create_duckdb_connection(
    spatial_extension: str = DUCKDB_SPATIAL_EXTENSION,
) -> duckdb.DuckDBPyConnection:
    """创建已加载 spatial 扩展的 DuckDB 内存连接。"""
    con = duckdb.connect(database=":memory:")
    try:
        load_duckdb_spatial_extension(con, spatial_extension=spatial_extension)
    except Exception:
        con.close()
        raise
    return con


def get_input_schema_columns(
    data_schema: dict[str, object] = DATA_SCHEMA,
    id_column: str = ID_COLUMN,
) -> list[str]:
    """返回输入 parquet 中需要读取的 schema 列，不包含后续生成的 id 列。"""
    assert id_column in data_schema, (
        f"DATA_SCHEMA must include the id column: {id_column}"
    )
    return [column for column in data_schema.keys() if column != id_column]


def validate_data_schema(
    data_schema: dict[str, object] = DATA_SCHEMA,
    id_column: str = ID_COLUMN,
    allowed_duckdb_types: set[str] = ALLOWED_DUCKDB_TYPES,
) -> None:
    """校验输出 schema 具备 id 列且所有 DuckDB 类型可用。"""
    assert id_column in data_schema, (
        f"DATA_SCHEMA must include the id column: {id_column}"
    )
    for column, duckdb_type in data_schema.items():
        assert column, "DATA_SCHEMA contains an empty column name"
        normalize_duckdb_type(
            duckdb_type,
            allowed_duckdb_types=allowed_duckdb_types,
        )


def duckdb_type_for_column(
    column: str,
    data_schema: dict[str, object] = DATA_SCHEMA,
) -> str:
    """返回 DATA_SCHEMA 中列对应的 DuckDB 类型。"""
    assert column in data_schema, f"DATA_SCHEMA is missing column: {column}"
    return normalize_duckdb_type(data_schema[column])


def build_duckdb_select_expressions(
    data_schema: dict[str, object] = DATA_SCHEMA,
    id_column: str = ID_COLUMN,
) -> list[str]:
    """按 DATA_SCHEMA 顺序构造 DuckDB SELECT cast 表达式。"""
    select_expressions = []
    for column in get_input_schema_columns(data_schema, id_column=id_column):
        quoted_column = quote_duckdb_identifier(column)
        duckdb_type = duckdb_type_for_column(column, data_schema=data_schema)
        select_expressions.append(
            f"CAST({quoted_column} AS {duckdb_type}) AS {quoted_column}"
        )
    return select_expressions


def build_duckdb_row_json_expression(
    columns: list[str],
    table_alias: str,
) -> str:
    """用 schema 列顺序构造 DuckDB JSON 行内容表达式。"""
    assert columns, "At least one column is required to build a row id"

    json_arguments = []
    for column in columns:
        json_arguments.append(quote_duckdb_string_literal(column))
        json_arguments.append(qualified_duckdb_identifier(table_alias, column))
    return f"json_object({', '.join(json_arguments)})"


def build_duckdb_row_hash_expression(
    columns: list[str],
    table_alias: str,
    id_hash_function: str = ID_HASH_FUNCTION,
) -> str:
    """构造基于行内容的 DuckDB 十六进制摘要表达式。"""
    assert id_hash_function.isidentifier(), (
        "DuckDB ID hash function must be a simple identifier: "
        f"{id_hash_function}"
    )
    row_json_expression = build_duckdb_row_json_expression(
        columns=columns,
        table_alias=table_alias,
    )
    return f"{id_hash_function}(CAST({row_json_expression} AS VARCHAR))"


def build_duckdb_uuid_from_hash_expression(
    row_hash_expression: str,
    id_column: str = ID_COLUMN,
    id_type: str = DATA_SCHEMA[ID_COLUMN],
) -> str:
    """把 32 位十六进制摘要格式化为 DuckDB UUID 输出列。"""
    assert normalize_duckdb_type(id_type) == "UUID", (
        "The DuckDB-only step5 id generator currently expects UUID id type"
    )
    uuid_text_expression = (
        f"substr({row_hash_expression}, 1, 8) || '-' || "
        f"substr({row_hash_expression}, 9, 4) || '-' || "
        f"substr({row_hash_expression}, 13, 4) || '-' || "
        f"substr({row_hash_expression}, 17, 4) || '-' || "
        f"substr({row_hash_expression}, 21, 12)"
    )
    return (
        f"CAST({uuid_text_expression} AS UUID) "
        f"AS {quote_duckdb_identifier(id_column)}"
    )


def count_parquet_rows(
    con: duckdb.DuckDBPyConnection,
    parquet_file: Path,
) -> int:
    """使用 DuckDB 统计 parquet 行数。"""
    assert parquet_file.is_file(), f"Parquet file does not exist: {parquet_file}"
    return con.execute(
        "SELECT count(*) FROM read_parquet(?)",
        [parquet_file.as_posix()],
    ).fetchone()[0]


def validate_parquet_columns(
    con: duckdb.DuckDBPyConnection,
    input_file: Path,
    required_columns: list[str],
) -> None:
    """使用 DuckDB 读取 parquet 元数据并校验必需列。"""
    available_columns = {
        row[0]
        for row in con.execute(
            "DESCRIBE SELECT * FROM read_parquet(?)",
            [input_file.as_posix()],
        ).fetchall()
    }
    missing_columns = [
        column for column in required_columns if column not in available_columns
    ]
    assert not missing_columns, (
        "Input parquet is missing required columns: "
        + ", ".join(missing_columns)
    )


def validate_region_columns(
    con: duckdb.DuckDBPyConnection,
    region_shapefile: Path,
    required_columns: list[str],
) -> None:
    """使用 DuckDB 读取 shapefile 元数据并校验必需属性字段。"""
    available_columns = {
        row[0]
        for row in con.execute(
            "DESCRIBE SELECT * FROM ST_Read(?)",
            [region_shapefile.as_posix()],
        ).fetchall()
    }
    missing_columns = [
        column for column in required_columns if column not in available_columns
    ]
    assert not missing_columns, (
        "Region shapefile is missing required columns: "
        + ", ".join(missing_columns)
    )


def validate_region_filter_schema(
    data_schema: dict[str, object] = DATA_SCHEMA,
    id_column: str = ID_COLUMN,
    country_code_col: str = COUNTRY_CODE_COLUMN,
    longitude_col: str = LONGITUDE_COLUMN,
    latitude_col: str = LATITUDE_COLUMN,
) -> None:
    """校验 DATA_SCHEMA 包含空间过滤所需输入列。"""
    input_columns = get_input_schema_columns(data_schema, id_column=id_column)
    missing_filter_columns = [
        column
        for column in (country_code_col, longitude_col, latitude_col)
        if column not in input_columns
    ]
    assert not missing_filter_columns, (
        "DATA_SCHEMA is missing region filter columns: "
        + ", ".join(missing_filter_columns)
    )


def build_formatted_parquet_query(
    input_file: Path,
    region_shapefile: Path,
    data_schema: dict[str, object] = DATA_SCHEMA,
    id_column: str = ID_COLUMN,
    country_code_col: str = COUNTRY_CODE_COLUMN,
    region_country_code_field: str = REGION_COUNTRY_CODE_FIELD,
    longitude_col: str = LONGITUDE_COLUMN,
    latitude_col: str = LATITUDE_COLUMN,
    row_id_column: str = REGION_FILTER_ROW_ID_COLUMN,
    row_hash_column: str = ROW_HASH_COLUMN,
    id_hash_function: str = ID_HASH_FUNCTION,
) -> str:
    """构造 DuckDB 查询，完成类型转换、空间过滤和稳定 UUID 生成。"""
    input_columns = get_input_schema_columns(data_schema, id_column=id_column)
    formatted_alias = "formatted"
    filtered_alias = "filtered"
    hashed_alias = "hashed"
    quoted_row_id = quote_duckdb_identifier(row_id_column)
    quoted_row_hash = quote_duckdb_identifier(row_hash_column)
    quoted_country_code = quote_duckdb_identifier(country_code_col)
    quoted_region_country_code = quote_duckdb_identifier(region_country_code_field)
    quoted_longitude = quote_duckdb_identifier(longitude_col)
    quoted_latitude = quote_duckdb_identifier(latitude_col)
    select_sql = ",\n                ".join(
        build_duckdb_select_expressions(
            data_schema=data_schema,
            id_column=id_column,
        )
    )
    formatted_columns = ",\n                ".join(
        qualified_duckdb_identifier(formatted_alias, column)
        for column in input_columns
    )
    filtered_columns = ",\n                ".join(
        qualified_duckdb_identifier(filtered_alias, column)
        for column in input_columns
    )
    output_columns = ",\n            ".join(
        qualified_duckdb_identifier(hashed_alias, column)
        for column in input_columns
    )
    row_hash_expression = build_duckdb_row_hash_expression(
        columns=input_columns,
        table_alias=filtered_alias,
        id_hash_function=id_hash_function,
    )
    id_expression = build_duckdb_uuid_from_hash_expression(
        row_hash_expression=qualified_duckdb_identifier(
            hashed_alias,
            row_hash_column,
        ),
        id_column=id_column,
        id_type=duckdb_type_for_column(id_column, data_schema=data_schema),
    )

    return f"""
        WITH formatted AS (
            SELECT
                {select_sql},
                row_number() OVER () - 1 AS {quoted_row_id}
            FROM read_parquet({quote_duckdb_string_literal(input_file.as_posix())})
        ),
        region_matches AS (
            SELECT DISTINCT formatted.{quoted_row_id}
            FROM formatted
            INNER JOIN ST_Read({quote_duckdb_string_literal(region_shapefile.as_posix())}) AS regions
                ON formatted.{quoted_longitude} IS NOT NULL
               AND formatted.{quoted_latitude} IS NOT NULL
               AND formatted.{quoted_country_code} IS NOT NULL
               AND regions.{quoted_region_country_code} IS NOT NULL
               AND formatted.{quoted_country_code} = regions.{quoted_region_country_code}
               AND ST_Intersects(
                    regions.geom,
                    ST_Point(
                        CAST(formatted.{quoted_longitude} AS DOUBLE),
                        CAST(formatted.{quoted_latitude} AS DOUBLE)
                    )
               )
        ),
        filtered AS (
            SELECT
                {formatted_columns},
                formatted.{quoted_row_id}
            FROM formatted
            INNER JOIN region_matches
                ON formatted.{quoted_row_id} = region_matches.{quoted_row_id}
        ),
        hashed AS (
            SELECT
                {filtered_columns},
                filtered.{quoted_row_id},
                {row_hash_expression} AS {quoted_row_hash}
            FROM filtered
        )
        SELECT
            {output_columns},
            {id_expression}
        FROM hashed
        ORDER BY hashed.{quoted_row_id}
    """


def copy_query_to_parquet(
    con: duckdb.DuckDBPyConnection,
    query_sql: str,
    output_file: Path,
) -> None:
    """用 DuckDB COPY 将查询结果直接写出为 parquet。"""
    con.execute(
        f"""
        COPY (
            {query_sql}
        )
        TO {quote_duckdb_string_literal(output_file.as_posix())}
        (FORMAT PARQUET)
        """
    )


def process_file(
    input_file: Path,
    output_file: Path,
    data_schema: dict[str, object] = DATA_SCHEMA,
    id_column: str = ID_COLUMN,
    region_shapefile: Path = REGION_SHAPEFILE,
    country_code_col: str = COUNTRY_CODE_COLUMN,
    region_country_code_field: str = REGION_COUNTRY_CODE_FIELD,
    longitude_col: str = LONGITUDE_COLUMN,
    latitude_col: str = LATITUDE_COLUMN,
    id_hash_function: str = ID_HASH_FUNCTION,
) -> Path:
    """处理一个 parquet 文件并写出 DuckDB 生成的 parquet。"""
    assert input_file.is_file(), f"Input parquet file does not exist: {input_file}"
    assert region_shapefile.is_file(), (
        f"Region shapefile does not exist: {region_shapefile}"
    )
    validate_data_schema(data_schema=data_schema, id_column=id_column)
    validate_region_filter_schema(
        data_schema=data_schema,
        id_column=id_column,
        country_code_col=country_code_col,
        longitude_col=longitude_col,
        latitude_col=latitude_col,
    )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    con = create_duckdb_connection()
    try:
        input_columns = get_input_schema_columns(data_schema, id_column=id_column)
        input_rows = count_parquet_rows(con, input_file)
        validate_parquet_columns(con, input_file, input_columns)
        validate_region_columns(con, region_shapefile, [region_country_code_field])
        query_sql = build_formatted_parquet_query(
            input_file=input_file,
            region_shapefile=region_shapefile,
            data_schema=data_schema,
            id_column=id_column,
            country_code_col=country_code_col,
            region_country_code_field=region_country_code_field,
            longitude_col=longitude_col,
            latitude_col=latitude_col,
            id_hash_function=id_hash_function,
        )
        copy_query_to_parquet(con, query_sql=query_sql, output_file=output_file)
        output_rows = count_parquet_rows(con, output_file)
    finally:
        con.close()

    assert output_rows <= input_rows, (
        "Region filter output rows cannot exceed input rows: "
        f"input={input_rows}, output={output_rows}"
    )
    removed_ratio = (input_rows - output_rows) / input_rows if input_rows else 0.0
    LOGGER.info(
        "Region filter for %s: input rows=%s, output rows=%s, removed ratio=%.2f%%",
        input_file,
        input_rows,
        output_rows,
        removed_ratio * 100,
    )
    LOGGER.info("Wrote %s rows to %s", output_rows, output_file)
    return output_file


def process_directory(
    input_dir: Path = INPUT_DIR,
    output_dir: Path = OUTPUT_DIR,
    input_file_pattern: str = INPUT_FILE_PATTERN,
    data_schema: dict[str, object] = DATA_SCHEMA,
    id_column: str = ID_COLUMN,
    region_shapefile: Path = REGION_SHAPEFILE,
    country_code_col: str = COUNTRY_CODE_COLUMN,
    region_country_code_field: str = REGION_COUNTRY_CODE_FIELD,
    longitude_col: str = LONGITUDE_COLUMN,
    latitude_col: str = LATITUDE_COLUMN,
    id_hash_function: str = ID_HASH_FUNCTION,
) -> list[Path]:
    """遍历输入目录，按文件逐个调用单文件 DuckDB 处理流程。"""
    assert input_dir.is_dir(), f"Input directory does not exist: {input_dir}"

    output_paths: list[Path] = []
    for input_file in sorted(input_dir.glob(input_file_pattern)):
        if not input_file.is_file():
            continue

        output_paths.append(
            process_file(
                input_file=input_file,
                output_file=output_dir / input_file.name,
                data_schema=data_schema,
                id_column=id_column,
                region_shapefile=region_shapefile,
                country_code_col=country_code_col,
                region_country_code_field=region_country_code_field,
                longitude_col=longitude_col,
                latitude_col=latitude_col,
                id_hash_function=id_hash_function,
            )
        )

    assert output_paths, f"No input files matched {input_file_pattern} in {input_dir}"
    LOGGER.info(
        "Finished formatting %s files from %s to %s",
        len(output_paths),
        input_dir,
        output_dir,
    )
    return output_paths


def main(
    input_dir: Path = INPUT_DIR,
    output_dir: Path = OUTPUT_DIR,
    input_file_pattern: str = INPUT_FILE_PATTERN,
    data_schema: dict[str, object] = DATA_SCHEMA,
    id_column: str = ID_COLUMN,
    region_shapefile: Path = REGION_SHAPEFILE,
    country_code_col: str = COUNTRY_CODE_COLUMN,
    region_country_code_field: str = REGION_COUNTRY_CODE_FIELD,
    longitude_col: str = LONGITUDE_COLUMN,
    latitude_col: str = LATITUDE_COLUMN,
    id_hash_function: str = ID_HASH_FUNCTION,
) -> None:
    """使用模块顶部配置的输入目录和输出目录运行。"""
    process_directory(
        input_dir=input_dir,
        output_dir=output_dir,
        input_file_pattern=input_file_pattern,
        data_schema=data_schema,
        id_column=id_column,
        region_shapefile=region_shapefile,
        country_code_col=country_code_col,
        region_country_code_field=region_country_code_field,
        longitude_col=longitude_col,
        latitude_col=latitude_col,
        id_hash_function=id_hash_function,
    )


if __name__ == "__main__":
    main()
