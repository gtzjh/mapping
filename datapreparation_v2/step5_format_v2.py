# =============================================================================
# 用途
#   格式化 GBIF 清洗结果，按国家/地区边界过滤样点，并生成稳定文本 ID。
#
# 流程
#   1. 遍历 data/GBIF_clean/*.parquet，每个文件单独打开 DuckDB 连接。
#   2. 校验输入列，按 DATA_SCHEMA 指定的输出列名、顺序和类型转换。
#   3. 用 data/GISData/regions/ISO3166A2_4326.shp 做空间匹配，提出不在陆地范围内的点，并提出国家代码与实际所在国家不符的点
#   4. 基于行内容生成字符串 id，再用 DuckDB COPY 写入 data/GBIF_format/[input_name].parquet。
#
# 注意
#   DATA_SCHEMA 之外的列会被丢弃；id 是 为每一条数据构建唯一的字符串索引；
#   "NA" 是 Namibia 国家代码，不是缺失值。
# =============================================================================


import logging
from pathlib import Path

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 输入 parquet 文件目录；默认处理 step4 生成的清洗结果。
INPUT_DIR = PROJECT_ROOT / "data" / "GBIF_clean_v2"

# 输出 parquet 文件目录；输出文件名与输入文件名一一对应。
OUTPUT_DIR = PROJECT_ROOT / "data" / "GBIF_format_v2"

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

# 稳定 ID 允许使用的 DuckDB 文本类型；输出 parquet 应保持 pandas 直接可读。
ID_TEXT_DUCKDB_TYPES = {"STRING", "VARCHAR"}

# 输出列与 DuckDB SQL 类型的统一定义；这些类型决定最终 parquet schema。
DATA_SCHEMA = {
    "specieskey": "INTEGER",
    "countryCode": "STRING",
    "decimalLatitude": "DOUBLE",
    "decimalLongitude": "DOUBLE",
    "coordinateUncertaintyInMeters": "DOUBLE",
    "datasetKey": "STRING",
    "phylum": "STRING",
    "class": "STRING",
    "order": "STRING",
    "family": "STRING",
    "genus": "STRING",
    "species": "STRING",
    "scientificName": "STRING",
    "year": "SMALLINT",
    ID_COLUMN: "STRING",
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


def normalize_duckdb_type(duckdb_type: object) -> str:
    """规范化 DATA_SCHEMA 中用户指定的 DuckDB 类型名。"""
    return str(duckdb_type).strip().upper()


def load_duckdb_spatial_extension(
    con: duckdb.DuckDBPyConnection,
    spatial_extension: str = DUCKDB_SPATIAL_EXTENSION,
) -> None:
    """加载 DuckDB spatial 扩展；本地未安装时先安装再加载。"""
    # 先校验扩展名格式，避免拼接 SQL 时出现非法标识符。
    assert spatial_extension.isidentifier(), (
        "DuckDB extension name must be a simple identifier: "
        f"{spatial_extension}"
    )

    # 优先直接加载已安装的扩展。
    try:
        con.execute(f"LOAD {spatial_extension}")
    except duckdb.Error:
        # 加载失败时尝试安装后再加载。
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
    # 创建内存连接，避免落地临时数据库文件。
    con = duckdb.connect(database=":memory:")
    try:
        # 连接初始化时确保 spatial 扩展可用。
        load_duckdb_spatial_extension(con, spatial_extension=spatial_extension)
    except Exception:
        # 初始化失败时主动关闭连接，避免资源泄漏。
        con.close()
        raise
    return con


def get_input_schema_columns(
    data_schema: dict[str, object] = DATA_SCHEMA,
    id_column: str = ID_COLUMN,
) -> list[str]:
    """返回输入 parquet 中需要读取的 schema 列，不包含后续生成的 id 列。"""
    # 校验 DATA_SCHEMA 必须包含后续写出的 id 列。
    assert id_column in data_schema, (
        f"DATA_SCHEMA must include the id column: {id_column}"
    )
    # 输入阶段只读取非 id 列，id 在后续步骤生成。
    return [column for column in data_schema.keys() if column != id_column]


def validate_data_schema(
    data_schema: dict[str, object] = DATA_SCHEMA,
    id_column: str = ID_COLUMN,
) -> None:
    """校验输出 schema 具备 id 列且列名非空。"""
    # 校验 schema 中存在输出 id 列。
    assert id_column in data_schema, (
        f"DATA_SCHEMA must include the id column: {id_column}"
    )
    # 校验所有列名非空，避免生成非法 SQL。
    for column in data_schema:
        assert column, "DATA_SCHEMA contains an empty column name"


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
    # 逐列按 schema 类型生成 CAST 语句，保持列顺序稳定。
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
    # 按列顺序拼接 JSON 键值参数，保证同一行内容哈希稳定。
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
    # 限制哈希函数名为标识符，避免拼接 SQL 时注入风险。
    assert id_hash_function.isidentifier(), (
        "DuckDB ID hash function must be a simple identifier: "
        f"{id_hash_function}"
    )
    # 先构造行 JSON，再统一转文本参与哈希。
    row_json_expression = build_duckdb_row_json_expression(
        columns=columns,
        table_alias=table_alias,
    )
    return f"{id_hash_function}(CAST({row_json_expression} AS VARCHAR))"


def build_duckdb_text_id_from_hash_expression(
    row_hash_expression: str,
    id_column: str = ID_COLUMN,
    id_type: str = DATA_SCHEMA[ID_COLUMN],
    id_text_duckdb_types: set[str] = ID_TEXT_DUCKDB_TYPES,
) -> str:
    """把 32 位十六进制摘要格式化为普通文本 ID 输出列。"""
    normalized_id_type = normalize_duckdb_type(id_type)
    # 限制 id 输出类型为文本，确保 pandas 读取行为稳定。
    assert normalized_id_type in id_text_duckdb_types, (
        "The step5 id generator expects a pandas-readable text id type: "
        f"{id_type}"
    )
    # 将 32 位哈希切分为 UUID 风格的文本格式。
    text_id_expression = (
        f"substr({row_hash_expression}, 1, 8) || '-' || "
        f"substr({row_hash_expression}, 9, 4) || '-' || "
        f"substr({row_hash_expression}, 13, 4) || '-' || "
        f"substr({row_hash_expression}, 17, 4) || '-' || "
        f"substr({row_hash_expression}, 21, 12)"
    )
    return (
        f"CAST({text_id_expression} AS {normalized_id_type}) "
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
    # 读取输入 parquet 的实际列集合。
    available_columns = {
        row[0]
        for row in con.execute(
            "DESCRIBE SELECT * FROM read_parquet(?)",
            [input_file.as_posix()],
        ).fetchall()
    }
    # 对比缺失列并给出明确报错。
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
    # 读取边界文件属性字段集合。
    available_columns = {
        row[0]
        for row in con.execute(
            "DESCRIBE SELECT * FROM ST_Read(?)",
            [region_shapefile.as_posix()],
        ).fetchall()
    }
    # 对比缺失字段并直接中断流程。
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
    # 获取参与输入读取的列集合。
    input_columns = get_input_schema_columns(data_schema, id_column=id_column)
    # 校验空间过滤依赖的经纬度和国家代码列是否齐全。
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
    """构造 DuckDB 查询，完成类型转换、空间过滤和稳定文本 ID 生成。"""
    # 预先定义查询中反复使用的输入列和别名。
    input_columns = get_input_schema_columns(data_schema, id_column=id_column)
    formatted_alias = "formatted"
    filtered_alias = "filtered"
    hashed_alias = "hashed"
    # 统一转义标识符，避免列名中的特殊字符影响 SQL。
    quoted_row_id = quote_duckdb_identifier(row_id_column)
    quoted_row_hash = quote_duckdb_identifier(row_hash_column)
    quoted_country_code = quote_duckdb_identifier(country_code_col)
    quoted_region_country_code = quote_duckdb_identifier(region_country_code_field)
    quoted_longitude = quote_duckdb_identifier(longitude_col)
    quoted_latitude = quote_duckdb_identifier(latitude_col)
    # 构造各阶段 SELECT 片段，保持 schema 顺序稳定。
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
    # 构造行哈希表达式与最终文本 id 表达式。
    row_hash_expression = build_duckdb_row_hash_expression(
        columns=input_columns,
        table_alias=filtered_alias,
        id_hash_function=id_hash_function,
    )
    id_expression = build_duckdb_text_id_from_hash_expression(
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
    # 先做输入文件与核心 schema 的前置校验。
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

    # 初始化输出目录和 DuckDB 连接，并执行主处理流程。
    output_file.parent.mkdir(parents=True, exist_ok=True)
    con = create_duckdb_connection()
    try:
        # 读取数据
        input_columns = get_input_schema_columns(data_schema, id_column=id_column)
        input_rows = count_parquet_rows(con, input_file)
        LOGGER.info(f"Read {input_rows} rows from {input_file}")
        
        # 校验读取的数据
        validate_parquet_columns(con, input_file, input_columns)
        validate_region_columns(con, region_shapefile, [region_country_code_field])

        # 构建数据查询SQL表达式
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

        # 输出数据
        copy_query_to_parquet(con, query_sql=query_sql, output_file=output_file)
        output_rows = count_parquet_rows(con, output_file)
    finally:
        # 无论成功失败都关闭连接。
        con.close()

    # 校验过滤后行数关系并记录统计日志。
    assert output_rows <= input_rows, (
        "Region filter output rows cannot exceed input rows: "
        f"input={input_rows}, output={output_rows}"
    )
    removed_rows = input_rows - output_rows
    removed_ratio = removed_rows / input_rows if input_rows else 0.0
    LOGGER.info(
        f"Input rows={input_rows}, "
        f"output rows={output_rows}, removed rows={removed_rows}, "
        f"removed ratio={removed_ratio * 100:.2f}%"
    )
    return output_file


def main() -> list[Path]:
    """使用模块顶部配置遍历输入目录，并逐个格式化 parquet 文件。"""
    # 启动前确认输入目录存在。
    assert INPUT_DIR.is_dir(), f"Input directory does not exist: {INPUT_DIR}"

    # 遍历匹配文件并逐个写出对应结果。
    output_paths: list[Path] = []
    for input_file in sorted(INPUT_DIR.glob(INPUT_FILE_PATTERN)):
        if not input_file.is_file():
            continue

        output_paths.append(
            process_file(
                input_file=input_file,
                output_file=OUTPUT_DIR / input_file.name,
                data_schema=DATA_SCHEMA,
                id_column=ID_COLUMN,
                region_shapefile=REGION_SHAPEFILE,
                country_code_col=COUNTRY_CODE_COLUMN,
                region_country_code_field=REGION_COUNTRY_CODE_FIELD,
                longitude_col=LONGITUDE_COLUMN,
                latitude_col=LATITUDE_COLUMN,
                id_hash_function=ID_HASH_FUNCTION,
            )
        )

    # 校验至少处理了一个文件并输出汇总信息。
    assert output_paths, f"No input files matched {INPUT_FILE_PATTERN} in {INPUT_DIR}"
    LOGGER.info(
        f"Finished formatting {len(output_paths)} files "
        f"from {INPUT_DIR} to {OUTPUT_DIR}"
    )
    return output_paths


if __name__ == "__main__":
    main()
