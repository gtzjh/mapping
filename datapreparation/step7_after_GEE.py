# 用途：
#   将 GEE 特征与 GBIF_format 样点按 id 连接，并补充 continent、URBAN 字段，
#   最终按 year 输出 Step7 parquet。
# 流程：
#   1. 读取 data/GEE/*.parquet schema，按全列质量过滤、LAND/EVI 筛选规则生成每年需要的 GEE 特征。
#   2. 读取 data/GBIF_format/*.parquet 与 data/ISO_3166-1_alpha-2.csv，按 YEAR_LIST 指定年份生成窄表。
#   3. 每年只用 id、decimalLongitude、decimalLatitude 做 URBAN 空间标注。
#   4. 按 id 连接 GBIF、GEE 特征和 URBAN 标注结果，直接写出 data/GBIF_after_GEE/global_<year>.parquet。
#   5. 仅处理 YEAR_LIST 指定年份；若某年 GBIF 为空或 GEE 匹配后为空，则记录 WARNING 并跳过。
# 输入目录与命名：
#   1. data/GEE/*.parquet
#   2. data/GBIF_format/*.parquet
#   3. data/ISO_3166-1_alpha-2.csv
#   4. data/GISData/UrbanBoundary/GUB_Global_2020.shp
# 输出目录与命名：
#   1. data/GBIF_after_GEE/global_<year>.parquet
# 重要说明：
#   1. id 是全局唯一样点标识，空间标注阶段直接按 id 回连，不额外生成临时行号。
#   2. 城市标注保留所有样点，未命中的样点 URBAN 为 FALSE。
#   3. 年度结果直接写到最终 parquet 路径，不再生成临时输出或统一发布。
#   4. YEAR_LIST 中若某年没有 GBIF 记录，或存在 GBIF 但没有 GEE 匹配结果，会记录 WARNING 并跳过。
#   5. 最终输出列顺序由 FINAL_OUTPUT_COLUMNS 固定控制，写出前会做运行时校验。


from __future__ import annotations

import logging
from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # 项目根目录；用于拼接默认输入输出路径。

# =================================================================================================
# 用户需要关心的配置
# =================================================================================================
# 输入输出路径
GEE_INPUT_DIR = PROJECT_ROOT / "data" / "GEE"  # GEE parquet 输入目录；默认读取目录内所有匹配文件。
GBIF_INPUT_DIR = PROJECT_ROOT / "data" / "GBIF_format"  # GBIF_format parquet 输入目录。
COUNTRY_CONTINENT_CSV = PROJECT_ROOT / "data" / "ISO_3166-1_alpha-2.csv"  # ISO 国家码到大洲的映射表。
OUTPUT_DIR = PROJECT_ROOT / "data" / "GBIF_after_GEE"  # 最终按年份输出的目录。
URBAN_BOUNDARY_SHP = (  # 城市建成区边界 shapefile；WGS84；用于空间判断 URBAN 字段。
    PROJECT_ROOT / "data" / "GISData" / "UrbanBoundary" / "GUB_Global_2020.shp"
)
# 处理年份
YEAR_LIST = [2024, ]  # 需要处理并输出的年份列表；仅遍历这些年份。
# 文件匹配、日志与输出格式
PARQUET_FILE_PATTERN = "*.parquet"  # GEE 和 GBIF 输入 parquet 文件匹配模式。
PARQUET_COMPRESSION = "ZSTD"  # DuckDB 输出 parquet 压缩格式。
# DuckDB 运行参数
DUCKDB_TEMP_DIR = PROJECT_ROOT / "data" / ".duckdb_tmp"  # DuckDB 临时文件目录。
DUCKDB_THREADS = 6  # DuckDB 可使用线程数；默认使用当前机器可见 CPU 数。
DUCKDB_MEMORY_LIMIT = "24GB"  # DuckDB 内存限制；可按机器内存调整。
DUCKDB_PRESERVE_INSERTION_ORDER = False  # DuckDB 是否保留插入顺序；关闭可减少额外开销。
# 业务筛选参数
LAND_ALLOWED_VALUES = (1, 2, 4, 5, 6)  # LAND 允许保留的取值。
# GBIF 输出字段
GBIF_SELECTED_COLUMNS = (  # GBIF_format 只读取并输出这些列，保持此顺序。
    "countryCode",
    "decimalLatitude",
    "decimalLongitude",
    "phylum",
    "class",
    "order",
    "family",
    "genus",
    "species",
    "year",
    "id",
)

# =================================================================================================
# 用户通常不需要关心的固定契约和内部常量
# =================================================================================================
# 输入输出字段契约
ID_COLUMN = "id"  # 稳定样点标识列名。
YEAR_COLUMN = "year"  # 年份列名；最终按 GBIF 数据中的此列拆分输出。
COUNTRY_CODE_COLUMN = "countryCode"  # GBIF 国家码列名。
DECIMAL_LATITUDE_COLUMN = "decimalLatitude"  # GBIF 纬度列名。
DECIMAL_LONGITUDE_COLUMN = "decimalLongitude"  # GBIF 经度列名。
CONTINENT_COLUMN = "continent"  # 根据 ISO 国家码表新增的大洲字段。
URBAN_COLUMN = "URBAN"  # 城市建成区标记列名；TRUE 表示样点落在建成区内。
LAND_COLUMN = "LAND"  # GEE 土地覆盖列名。
EVI_COLUMN = "EVI"  # GEE EVI 列名。
GEE_FEATURE_COLUMNS = tuple(f"A{i:02d}" for i in range(64))  # 最终追加到 GBIF 数据中的 GEE 特征列。
GEE_REQUIRED_COLUMNS = (  # GEE 输入必须包含的字段；包含质量过滤和最终输出需要的列。
    ID_COLUMN,
    YEAR_COLUMN,
    LAND_COLUMN,
    EVI_COLUMN,
    *GEE_FEATURE_COLUMNS,
    "BAI",
    "DEM",
    "SLOPE",
    "ASPECT",
)
GBIF_OUTPUT_COLUMNS = (
    COUNTRY_CODE_COLUMN,
    CONTINENT_COLUMN,
    URBAN_COLUMN,
    DECIMAL_LATITUDE_COLUMN,
    DECIMAL_LONGITUDE_COLUMN,
    "phylum",
    "class",
    "order",
    "family",
    "genus",
    "species",
    YEAR_COLUMN,
    ID_COLUMN,
)
FINAL_OUTPUT_COLUMNS = (
    *GBIF_OUTPUT_COLUMNS,
    *GEE_FEATURE_COLUMNS,
)

_GEE_NUMERIC_TYPE_PREFIXES = (  # GEE 数值列类型前缀；用于识别需要过滤 NaN/Inf/-9999 的字段。
    "TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT",
    "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "UHUGEINT",
    "FLOAT", "DOUBLE", "REAL", "DECIMAL",
)


def _normalize_year_value(year_value: object) -> int:
    """将配置中的 year 规范化为整数。"""
    if isinstance(year_value, bool):
        raise ValueError(f"year 不能是 bool: {year_value!r}")
    if isinstance(year_value, int):
        return year_value
    if isinstance(year_value, float) and year_value.is_integer():
        return int(year_value)
    raise ValueError(f"year 必须是整数年份: {year_value!r}")


def validate() -> None:
    """校验用户可配置值和关键字段契约。"""
    for p in (GEE_INPUT_DIR, GBIF_INPUT_DIR, COUNTRY_CONTINENT_CSV,
              OUTPUT_DIR, DUCKDB_TEMP_DIR, URBAN_BOUNDARY_SHP):
        if not isinstance(p, Path):
            raise TypeError(f"路径配置必须是 Path: {p!r}")
    for v in (PARQUET_FILE_PATTERN, DUCKDB_MEMORY_LIMIT):
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"字符串配置必须是非空字符串: {v!r}")
    if not isinstance(DUCKDB_THREADS, int) or isinstance(DUCKDB_THREADS, bool) or DUCKDB_THREADS <= 0:
        raise ValueError(f"DUCKDB_THREADS 必须是正整数: {DUCKDB_THREADS!r}")
    if not isinstance(DUCKDB_PRESERVE_INSERTION_ORDER, bool):
        raise TypeError(f"DUCKDB_PRESERVE_INSERTION_ORDER 必须是 bool: {DUCKDB_PRESERVE_INSERTION_ORDER!r}")
    if PARQUET_COMPRESSION not in ("UNCOMPRESSED", "SNAPPY", "GZIP", "ZSTD"):
        raise ValueError(f"PARQUET_COMPRESSION 必须是有效格式: {PARQUET_COMPRESSION!r}")
    if not isinstance(YEAR_LIST, (list, tuple)) or not YEAR_LIST:
        raise ValueError(f"YEAR_LIST 必须是非空 list/tuple: {YEAR_LIST!r}")
    normalized_years = [_normalize_year_value(year_value) for year_value in YEAR_LIST]
    if len(set(normalized_years)) != len(normalized_years):
        raise ValueError(f"YEAR_LIST 不能包含重复年份: {YEAR_LIST!r}")
    for name, cols in (("GBIF_SELECTED_COLUMNS", GBIF_SELECTED_COLUMNS),
                       ("GBIF_OUTPUT_COLUMNS", GBIF_OUTPUT_COLUMNS),
                       ("FINAL_OUTPUT_COLUMNS", FINAL_OUTPUT_COLUMNS)):
        if not cols:
            raise ValueError(f"{name} 不能为空")
        if len(set(cols)) != len(cols):
            raise ValueError(f"{name} 不能包含重复项: {cols!r}")
    if (not isinstance(LAND_ALLOWED_VALUES, tuple) or not LAND_ALLOWED_VALUES
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   for v in LAND_ALLOWED_VALUES)
            or len(set(LAND_ALLOWED_VALUES)) != len(LAND_ALLOWED_VALUES)):
        raise ValueError(f"LAND_ALLOWED_VALUES 必须是唯一数字 tuple: {LAND_ALLOWED_VALUES!r}")
    expected_gbif = (
        COUNTRY_CODE_COLUMN, DECIMAL_LATITUDE_COLUMN, DECIMAL_LONGITUDE_COLUMN,
        "phylum", "class", "order", "family", "genus", "species", YEAR_COLUMN, ID_COLUMN,
    )
    if GBIF_SELECTED_COLUMNS != expected_gbif:
        raise ValueError(f"GBIF_SELECTED_COLUMNS 与列契约不一致: {GBIF_SELECTED_COLUMNS!r}")


def _quote_duckdb_identifier(identifier: str) -> str:
    """转义 DuckDB SQL identifier。"""
    if not isinstance(identifier, str):
        raise TypeError(f"DuckDB identifier 必须是字符串: {identifier!r}")
    return f'"{identifier.replace(chr(34), chr(34) + chr(34))}"'


def _qualified_duckdb_identifier(table_alias: str, identifier: str) -> str:
    """转义 DuckDB qualified identifier。"""
    return f"{_quote_duckdb_identifier(table_alias)}.{_quote_duckdb_identifier(identifier)}"


def _quote_duckdb_string_literal(value: str) -> str:
    """转义 DuckDB SQL string literal。"""
    if not isinstance(value, str):
        raise TypeError(f"DuckDB string literal 必须是字符串: {value!r}")
    return f"'{value.replace(chr(39), chr(39) + chr(39))}'"


def configure_logging(
    log_format: str = "{asctime} {levelname} {message}",
    log_date_format: str = "%Y-%m-%d %H:%M:%S",
) -> logging.Logger:
    """配置终端日志。"""
    logger = logging.getLogger(__name__)
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter(log_format, datefmt=log_date_format, style="{")
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def create_duckdb_connection() -> duckdb.DuckDBPyConnection:
    """创建全脚本唯一 DuckDB connection 并设置运行参数。"""
    DUCKDB_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:")
    temp_dir_literal = _quote_duckdb_string_literal(str(DUCKDB_TEMP_DIR))
    memory_limit_literal = _quote_duckdb_string_literal(DUCKDB_MEMORY_LIMIT)
    preserve_order = str(DUCKDB_PRESERVE_INSERTION_ORDER).lower()
    con.execute(f"SET threads = {DUCKDB_THREADS}")
    con.execute(f"SET memory_limit = {memory_limit_literal}")
    con.execute(f"SET temp_directory = {temp_dir_literal}")
    con.execute(f"SET preserve_insertion_order = {preserve_order}")
    con.execute("LOAD spatial")
    return con


def get_parquet_schema(
    con: duckdb.DuckDBPyConnection,
    input_glob: str,
) -> dict[str, str]:
    """读取 parquet schema，不把数据加载到 Python 内存。"""
    rows = con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [input_glob]).fetchall()
    return {str(row[0]): str(row[1]) for row in rows}


def validate_required_columns(
    schema: dict[str, str],
    required_columns: tuple[str, ...],
    source_name: str,
) -> None:
    """校验输入数据包含必要字段。"""
    if not required_columns:
        raise ValueError("required_columns 不能为空")
    missing_columns = sorted(set(required_columns) - set(schema))
    if missing_columns:
        raise ValueError(f"{source_name} 缺少必要字段: {', '.join(missing_columns)}")


def _count_table_rows(con: duckdb.DuckDBPyConnection, table_name: str) -> int:
    """统计 DuckDB 表行数。"""
    table_identifier = _quote_duckdb_identifier(table_name)
    row = con.execute(f"SELECT COUNT(*) FROM {table_identifier}").fetchone()
    if row is None:
        raise RuntimeError(f"无法统计 DuckDB 表行数: {table_name}")
    return int(row[0])


def drop_table_if_exists(con: duckdb.DuckDBPyConnection, table_name: str) -> None:
    """删除不再需要的临时表。"""
    table_identifier = _quote_duckdb_identifier(table_name)
    con.execute(f"DROP TABLE IF EXISTS {table_identifier}")


def log_filter_stats(
    logger: logging.Logger,
    step_name: str,
    input_rows: int,
    output_rows: int,
    year_text: str,
) -> None:
    """记录筛选前、筛选后和删除行数。"""
    if input_rows < output_rows or output_rows < 0:
        raise ValueError(
            f"过滤计数异常: input_rows={input_rows:,}, output_rows={output_rows:,}"
        )
    deleted_rows = input_rows - output_rows
    logger.info(
        f"{step_name}: year={year_text}, input_rows={input_rows:,}, "
        f"output_rows={output_rows:,}, deleted_rows={deleted_rows:,}"
    )


def _build_quality_filter_condition(
    gee_schema: dict[str, str],
    table_alias: str | None = None,
) -> str:
    """构造 GEE 全列质量过滤条件。"""
    conditions = []
    for column_name, duckdb_type in gee_schema.items():
        column_identifier = (
            _qualified_duckdb_identifier(table_alias, column_name)
            if table_alias
            else _quote_duckdb_identifier(column_name)
        )
        conditions.append(f"{column_identifier} IS NOT NULL")

        if column_name == ID_COLUMN:
            conditions.append(
                f"LENGTH(TRIM(CAST({column_identifier} AS VARCHAR))) > 0"
            )

        # 只对数值列过滤 NaN、Inf 与 -9999 哨兵值。
        if not isinstance(duckdb_type, str):
            raise TypeError(f"DuckDB 类型必须是字符串: {duckdb_type!r}")
        if duckdb_type.strip().upper().startswith(_GEE_NUMERIC_TYPE_PREFIXES):
            numeric_value = f"TRY_CAST({column_identifier} AS DOUBLE)"
            conditions.append(f"isfinite({numeric_value})")
            conditions.append(f"{numeric_value} <> -9999.0")

    return "\n    AND ".join(conditions)


def _build_select_list(columns: tuple[str, ...], table_alias: str | None = None) -> str:
    """按给定列顺序构造 SELECT 列表。"""
    select_items = []
    for column in columns:
        column_identifier = _quote_duckdb_identifier(column)
        if table_alias:
            alias_identifier = _quote_duckdb_identifier(table_alias)
            select_items.append(
                f"{alias_identifier}.{column_identifier} AS {column_identifier}"
            )
        else:
            select_items.append(column_identifier)
    return ",\n        ".join(select_items)


def count_gee_quality_filter_rows(
    con: duckdb.DuckDBPyConnection,
    gee_schema: dict[str, str],
    gee_input_glob: str,
) -> tuple[int, int]:
    """统计当前 gbif_year 匹配 GEE 后，质量过滤前后的行数。"""
    quality_condition = _build_quality_filter_condition(gee_schema, table_alias="gee")
    row = con.execute(
        f"""
        SELECT
            COUNT(*) AS input_rows,
            COUNT(*) FILTER (WHERE {quality_condition}) AS output_rows
        FROM read_parquet(?) AS "gee"
        INNER JOIN "gbif_year" AS "gbif"
            ON "gee"."id" = "gbif"."id"
        """,
        [gee_input_glob],
    ).fetchone()
    if row is None:
        raise RuntimeError("无法统计 GEE 质量过滤前后行数")
    return int(row[0]), int(row[1])


def create_country_continents_table(
    con: duckdb.DuckDBPyConnection,
    country_continent_csv: Path = COUNTRY_CONTINENT_CSV,
) -> int:
    """读取 ISO 国家码表到临时表，并保留 NA 作为 Namibia 国家码。"""
    if not country_continent_csv.is_file():
        raise FileNotFoundError(f"国家码表不存在或不是文件: {country_continent_csv}")
    # all_varchar 避免国家码被类型推断或缺失值规则意外改写。
    con.execute(
        """
        CREATE TEMP TABLE "country_continents" AS
        SELECT TRIM(CAST("Code" AS VARCHAR)) AS "countryCode",
               TRIM(CAST("Continent" AS VARCHAR)) AS "continent"
        FROM read_csv_auto(?, all_varchar = true, header = true)
        """,
        [str(country_continent_csv)],
    )
    return _count_table_rows(con, "country_continents")


def validate_country_continents_table(con: duckdb.DuckDBPyConnection) -> None:
    """校验国家码表非空、国家码唯一，并且没有空 code/continent。"""
    code = _quote_duckdb_identifier(COUNTRY_CODE_COLUMN)
    cont = _quote_duckdb_identifier(CONTINENT_COLUMN)
    row = con.execute(
        f"""
        SELECT COUNT(*), COUNT(DISTINCT {code}),
               COUNT(*) FILTER (WHERE {code} IS NULL OR TRIM({code}) = ''),
               COUNT(*) FILTER (WHERE {cont} IS NULL OR TRIM({cont}) = '')
        FROM country_continents
        """
    ).fetchone()
    if row is None:
        raise RuntimeError("无法读取国家码表统计结果")
    total, distinct, bad_codes, bad_conts = int(row[0]), int(row[1]), int(row[2]), int(row[3])
    if total <= 0:
        raise ValueError("国家码表为空，无法生成 continent")
    if bad_codes != 0:
        raise ValueError(f"国家码表存在空 countryCode: count={bad_codes:,}")
    if bad_conts != 0:
        raise ValueError(f"国家码表存在空 continent: count={bad_conts:,}")

    # 如果 code 不唯一，输出前 10 个重复示例，避免 continent join 放大。
    if total != distinct:
        dupes = con.execute(
            f"""SELECT {code}, COUNT(*) AS n FROM country_continents
            GROUP BY {code} HAVING COUNT(*) > 1
            ORDER BY n DESC, {code} LIMIT 10"""
        ).fetchall()
        raise ValueError(
            f"国家码表存在重复 countryCode: total_rows={total:,}, "
            f"distinct_codes={distinct:,}, 示例={dupes}"
        )


def validate_no_missing_continents(
    con: duckdb.DuckDBPyConnection,
    table_name: str = "gbif_year",
) -> None:
    """确保所有 GBIF 记录都成功匹配 continent。"""
    table_identifier = _quote_duckdb_identifier(table_name)
    code = _quote_duckdb_identifier(COUNTRY_CODE_COLUMN)
    cont = _quote_duckdb_identifier(CONTINENT_COLUMN)
    row = con.execute(
        f"SELECT COUNT(*) FROM {table_identifier} WHERE {cont} IS NULL OR TRIM({cont}) = ''"
    ).fetchone()
    if row is None:
        raise RuntimeError("无法统计 continent 未匹配行数")
    missing = int(row[0])
    if missing == 0:
        return
    examples = con.execute(
        f"""
        SELECT {code}, COUNT(*) AS n FROM {table_identifier}
        WHERE {cont} IS NULL OR TRIM({cont}) = ''
        GROUP BY {code} ORDER BY n DESC, {code} LIMIT 10
        """
    ).fetchall()
    raise ValueError(
        f"存在无法匹配 continent 的 GBIF 记录: rows={missing:,}, 示例={examples}"
    )


def format_output_year(year_value: object) -> str:
    """将 year 值转为输出文件名中的文本。"""
    return str(_normalize_year_value(year_value))


def create_gbif_year_table(
    con: duckdb.DuckDBPyConnection,
    gbif_input_glob: str,
    year_value: object,
) -> int:
    """读取单年 GBIF，并追加 continent；保留后续输出需要的非空间字段。"""
    tail = _build_select_list(GBIF_SELECTED_COLUMNS[1:], table_alias="gbif")
    year_identifier = _qualified_duckdb_identifier("gbif", YEAR_COLUMN)
    normalized_year_value = _normalize_year_value(year_value)
    con.execute(
        f"""
        CREATE TEMP TABLE "gbif_year" AS
        SELECT
            "gbif"."countryCode" AS "countryCode",
            "country"."continent" AS "continent",
            {tail}
        FROM read_parquet(?) AS "gbif"
        LEFT JOIN "country_continents" AS "country"
            ON "gbif"."countryCode" = "country"."countryCode"
        WHERE TRY_CAST({year_identifier} AS BIGINT) = ?
        """,
        [gbif_input_glob, normalized_year_value],
    )
    return _count_table_rows(con, "gbif_year")


def create_gee_features_year_table(
    con: duckdb.DuckDBPyConnection,
    gee_schema: dict[str, str],
    gee_input_glob: str,
) -> int:
    """为当前 gbif_year 构建匹配的 GEE 特征表。"""
    land_identifier = _qualified_duckdb_identifier("gee", LAND_COLUMN)
    evi_identifier = _qualified_duckdb_identifier("gee", EVI_COLUMN)
    land_allowed = ", ".join(f"{float(value):.1f}" for value in LAND_ALLOWED_VALUES)
    feature_select = ",\n            ".join(
        f'{_qualified_duckdb_identifier("gee", column)} AS {_quote_duckdb_identifier(column)}'
        for column in (ID_COLUMN, *GEE_FEATURE_COLUMNS)
    )
    quality_condition = _build_quality_filter_condition(gee_schema, table_alias="gee")
    con.execute(
        f"""
        CREATE TEMP TABLE "gee_features_year" AS
        SELECT
            {feature_select}
        FROM read_parquet(?) AS "gee"
        INNER JOIN "gbif_year" AS "gbif"
            ON "gee"."id" = "gbif"."id"
        WHERE
            {quality_condition}
            AND TRY_CAST({land_identifier} AS DOUBLE) IN ({land_allowed})
            AND TRY_CAST({evi_identifier} AS DOUBLE) > 0.0
        """,
        [gee_input_glob],
    )
    return _count_table_rows(con, "gee_features_year")


def create_points_year_table(con: duckdb.DuckDBPyConnection) -> int:
    """创建当前 year 的空间标注窄表：id、经度、纬度。"""
    con.execute(
        """
        CREATE TEMP TABLE "points_year" AS
        SELECT
            "gbif"."id" AS "id",
            "gbif"."decimalLongitude" AS "decimalLongitude",
            "gbif"."decimalLatitude" AS "decimalLatitude"
        FROM "gbif_year" AS "gbif"
        INNER JOIN "gee_features_year" AS "gee"
            ON "gbif"."id" = "gee"."id"
        """
    )
    return _count_table_rows(con, "points_year")


def create_urban_boundaries_table(
    con: duckdb.DuckDBPyConnection,
    shp_path: Path = URBAN_BOUNDARY_SHP,
) -> int:
    """读取城市建成区边界 shapefile 到临时表，只保留 geom 列。"""
    if not shp_path.is_file():
        raise FileNotFoundError(f"城市建成区 shapefile 不存在或不是文件: {shp_path}")
    shp_lit = _quote_duckdb_string_literal(str(shp_path))
    con.execute(
        f'CREATE TEMP TABLE "urban_boundaries" AS SELECT geom FROM ST_Read({shp_lit})'
    )
    return _count_table_rows(con, "urban_boundaries")


def create_urban_year_table(con: duckdb.DuckDBPyConnection) -> int:
    """只基于 points_year 为当前 year 生成 id -> URBAN。"""
    lon = _quote_duckdb_identifier(DECIMAL_LONGITUDE_COLUMN)
    lat = _quote_duckdb_identifier(DECIMAL_LATITUDE_COLUMN)
    urban = _quote_duckdb_identifier(URBAN_COLUMN)
    con.execute(
        f"""
        CREATE TEMP TABLE "urban_year" AS
        SELECT
            "p"."id" AS "id",
            EXISTS (
                SELECT 1
                FROM "urban_boundaries" AS "ub"
                WHERE ST_Within(ST_Point("p".{lon}, "p".{lat}), "ub"."geom")
            ) AS {urban}
        FROM "points_year" AS "p"
        """
    )
    return _count_table_rows(con, "urban_year")


def build_final_year_query() -> str:
    """构造当前 year 最终输出 SELECT，列顺序必须匹配 FINAL_OUTPUT_COLUMNS。"""
    gbif_prefix = [
        f'{_qualified_duckdb_identifier("gbif", COUNTRY_CODE_COLUMN)} AS {_quote_duckdb_identifier(COUNTRY_CODE_COLUMN)}',
        f'{_qualified_duckdb_identifier("gbif", CONTINENT_COLUMN)} AS {_quote_duckdb_identifier(CONTINENT_COLUMN)}',
        f'COALESCE({_qualified_duckdb_identifier("urban", URBAN_COLUMN)}, false) AS {_quote_duckdb_identifier(URBAN_COLUMN)}',
    ]
    gbif_tail_columns = (
        DECIMAL_LATITUDE_COLUMN,
        DECIMAL_LONGITUDE_COLUMN,
        "phylum",
        "class",
        "order",
        "family",
        "genus",
        "species",
        YEAR_COLUMN,
        ID_COLUMN,
    )
    gbif_tail = [
        f'{_qualified_duckdb_identifier("gbif", column)} AS {_quote_duckdb_identifier(column)}'
        for column in gbif_tail_columns
    ]
    gee_features = [
        f'{_qualified_duckdb_identifier("gee", column)} AS {_quote_duckdb_identifier(column)}'
        for column in GEE_FEATURE_COLUMNS
    ]
    select_list = ",\n            ".join((*gbif_prefix, *gbif_tail, *gee_features))
    return f"""
        SELECT
            {select_list}
        FROM "gbif_year" AS "gbif"
        INNER JOIN "gee_features_year" AS "gee"
            ON "gbif"."id" = "gee"."id"
        LEFT JOIN "urban_year" AS "urban"
            ON "gbif"."id" = "urban"."id"
        """


def validate_query_columns(
    con: duckdb.DuckDBPyConnection,
    query_sql: str,
    expected_columns: tuple[str, ...],
    source_name: str,
) -> None:
    """校验 SELECT 查询的输出列顺序与期望完全一致。"""
    rows = con.execute(f"DESCRIBE {query_sql.strip()}").fetchall()
    actual_columns = tuple(str(row[0]) for row in rows)
    if actual_columns != expected_columns:
        raise ValueError(
            f"{source_name} 列顺序或列名与契约不一致: "
            f"expected={expected_columns!r}, actual={actual_columns!r}"
        )


def write_year_output(
    con: duckdb.DuckDBPyConnection,
    logger: logging.Logger,
    year_value: object,
    row_count: int,
    output_dir: Path = OUTPUT_DIR,
    parquet_compression: str = PARQUET_COMPRESSION,
) -> Path:
    """将当前 year 的最终查询直接写入最终 parquet，并返回输出路径。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    year_text = format_output_year(year_value)
    output_path = output_dir / f"global_{year_text}.parquet"
    output_literal = _quote_duckdb_string_literal(str(output_path))
    compression_literal = _quote_duckdb_string_literal(parquet_compression)
    final_query = build_final_year_query()
    validate_query_columns(con, final_query, FINAL_OUTPUT_COLUMNS, f"最终输出 year={year_text}")
    con.execute(
        f"""
        COPY (
            {final_query}
        )
        TO {output_literal}
        (FORMAT PARQUET, COMPRESSION {compression_literal})
        """
    )
    logger.info(f"年份直接输出完成: year={year_text}, rows={row_count:,}, file={output_path}")
    return output_path


def main() -> None:
    validate()

    logger = configure_logging()
    logger.info("开始执行 step7_after_GEE")

    con = create_duckdb_connection()
    try:
        logger.info(f"DuckDB 配置: threads={DUCKDB_THREADS}, memory_limit={DUCKDB_MEMORY_LIMIT}, temp_directory={DUCKDB_TEMP_DIR}")

        # 读取并校验国家码到大洲映射表。
        country_continents_count = create_country_continents_table(con, COUNTRY_CONTINENT_CSV)
        validate_country_continents_table(con)
        logger.info(f"国家码 continent 映射表读取完成: rows={country_continents_count:,}, file={COUNTRY_CONTINENT_CSV}")

        # 读取并校验 GEE 输入。
        gee_file_count = len(list(GEE_INPUT_DIR.glob(PARQUET_FILE_PATTERN)))
        if gee_file_count <= 0:
            raise FileNotFoundError(f"GEE 输入目录中没有 parquet 文件: {GEE_INPUT_DIR}")
        gee_input_glob = str(GEE_INPUT_DIR / PARQUET_FILE_PATTERN)
        gee_schema = get_parquet_schema(con, gee_input_glob)
        validate_required_columns(gee_schema, GEE_REQUIRED_COLUMNS, source_name="GEE 数据")
        logger.info(f"GEE parquet 文件数量: {gee_file_count:,}")

        # 读取、校验并连接 GBIF 输入。
        gbif_file_count = len(list(GBIF_INPUT_DIR.glob(PARQUET_FILE_PATTERN)))
        if gbif_file_count <= 0:
            raise FileNotFoundError(f"GBIF_format 输入目录中没有 parquet 文件: {GBIF_INPUT_DIR}")
        gbif_input_glob = str(GBIF_INPUT_DIR / PARQUET_FILE_PATTERN)
        gbif_schema = get_parquet_schema(con, gbif_input_glob)
        # 校验 GBIF 输入字段与 GEE 特征字段不冲突。
        validate_required_columns(gbif_schema, GBIF_SELECTED_COLUMNS, source_name="GBIF_format 数据")
        if conflicts := sorted(set(GEE_FEATURE_COLUMNS) & set(GBIF_SELECTED_COLUMNS)):
            raise ValueError(f"GBIF_format 目标字段已包含 GEE 特征字段，无法追加: {', '.join(conflicts)}")
        logger.info(f"GBIF_format parquet 文件数量: {gbif_file_count:,}")

        # 读取城市建成区边界并做空间判断，为数据添加 URBAN 字段。
        urban_boundaries_count = create_urban_boundaries_table(con, URBAN_BOUNDARY_SHP)
        logger.info(f"城市建成区边界读取完成: rows={urban_boundaries_count:,}, file={URBAN_BOUNDARY_SHP}")
        total_output_rows = 0
        urban_identifier = _quote_duckdb_identifier(URBAN_COLUMN)
        yearly_temp_tables = (
            "gbif_year",
            "gee_features_year",
            "points_year",
            "urban_year",
        )
        for year_value in YEAR_LIST:
            year_text = format_output_year(year_value)
            logger.info(f"开始处理年份: year={year_text}")
            for table_name in yearly_temp_tables:
                drop_table_if_exists(con, table_name)

            gbif_year_count = create_gbif_year_table(con, gbif_input_glob, year_value)
            if gbif_year_count <= 0:
                logger.warning(f"GBIF 年份为空，跳过输出: year={year_text}")
                for table_name in yearly_temp_tables:
                    drop_table_if_exists(con, table_name)
                continue
            validate_no_missing_continents(con, table_name="gbif_year")
            logger.info(f"GBIF 年份表完成: year={year_text}, rows={gbif_year_count:,}")

            quality_input_count, quality_output_count = count_gee_quality_filter_rows(
                con, gee_schema, gee_input_glob
            )
            log_filter_stats(
                logger,
                "GEE 全列质量过滤",
                quality_input_count,
                quality_output_count,
                year_text,
            )

            gee_features_year_count = create_gee_features_year_table(con, gee_schema, gee_input_glob)
            if gee_features_year_count <= 0:
                logger.warning(f"GEE 匹配结果为空，跳过输出: year={year_text}")
                for table_name in yearly_temp_tables:
                    drop_table_if_exists(con, table_name)
                continue
            logger.info(f"GEE 年份特征表完成: year={year_text}, rows={gee_features_year_count:,}")

            points_year_count = create_points_year_table(con)
            if points_year_count != gee_features_year_count:
                raise RuntimeError(
                    f"年份空间点表行数异常: year={year_text}, "
                    f"gee_rows={gee_features_year_count:,}, points_rows={points_year_count:,}"
                )

            urban_year_count = create_urban_year_table(con)
            if urban_year_count != points_year_count:
                raise RuntimeError(
                    f"URBAN 标注行数变化: year={year_text}, "
                    f"input_rows={points_year_count:,}, output_rows={urban_year_count:,}"
                )
            urban_true_row = con.execute(
                f'SELECT COUNT(*) FROM "urban_year" WHERE {urban_identifier} = true'
            ).fetchone()
            if urban_true_row is None:
                raise RuntimeError(f"无法统计 URBAN=True 行数: year={year_text}")
            urban_true_count = int(urban_true_row[0])
            logger.info(
                f"URBAN 字段标注完成: year={year_text}, rows={urban_year_count:,}, "
                f"urban_true={urban_true_count:,}, urban_false={urban_year_count - urban_true_count:,}"
            )

            write_year_output(con, logger, year_value, points_year_count)
            total_output_rows += points_year_count
            for table_name in yearly_temp_tables:
                drop_table_if_exists(con, table_name)

        if total_output_rows <= 0:
            logger.warning("YEAR_LIST 指定年份均未产出结果，脚本正常结束")

        drop_table_if_exists(con, "urban_boundaries")
        drop_table_if_exists(con, "country_continents")
        logger.info(f"step7_after_GEE 执行完成: total_rows={total_output_rows:,}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
