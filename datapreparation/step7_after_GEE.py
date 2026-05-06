# =================================================================================================
# 模块说明
# =================================================================================================
# 用途：
#   对 step6 从 GEE 下载的 parquet 结果做质量筛选，并把合格样点的 A00-A63 特征
#   追加到 GBIF_format 数据中，同时根据 countryCode 补充 continent，根据坐标
#   空间判断补充 URBAN（是否落在城市建成区内）。
#
# 流程：
#   1. 使用 assert 校验脚本配置、输入字段、GEE 特征列与质量过滤列契约。
#   2. 使用同一个 DuckDB connection 读取 data/GEE/*.parquet，并记录文件数与行数。
#   3. 基于 GEE 全部列删除 SQL NULL、空 id、-9999、NaN 与 Inf 记录。
#   4. 继续按 LAND in (1, 2, 4, 5, 6) 和 EVI > 0 筛选。
#   5. 从筛选后的 GEE 数据中仅保留 id 和 A00-A63，并校验 id 唯一。
#   6. 读取 GBIF_format 的指定 11 列，并按 countryCode 连接 ISO 表生成 continent。
#   7. 按 id 连接 GBIF/continent 与 GEE 特征，输出指定 GBIF 字段、continent 和 A00-A63。
#   8. 读取城市建成区边界 shapefile，用 ST_Within EXISTS 子查询为每条记录添加 URBAN 字段。
#   9. 按 GBIF year 字段写出 data/GBIF_after_GEE/global_<year>.parquet。
#
# 参考文档/数据：
#   国家码表：data/ISO_3166-1_alpha-2.csv，"NA" 是 Namibia，不是缺失值。
#   城市建成区：data/GISData/UrbanBoundary/GUB_Global_2020.shp，WGS84，121,251 个多边形。
#
# 默认输入：
#   GEE 输入目录：data/GEE/，文件名匹配 *.parquet
#   GBIF 输入目录：data/GBIF_format/，文件名匹配 *.parquet
#   国家码表：data/ISO_3166-1_alpha-2.csv
#   城市建成区：data/GISData/UrbanBoundary/GUB_Global_2020.shp
#
# 默认输出：
#   输出目录：data/GBIF_after_GEE/
#   输出文件：global_<year>.parquet，同名文件原子替换
#   日志文件：data/.logs/step7_after_GEE.log
#
# 可配置参数：
#   输入/输出路径、城市建成区 shapefile 路径、parquet 匹配模式、DuckDB 线程数、
#   内存限制、临时目录、LAND 允许值、GBIF 保留字段、日志路径和日志写入模式。
#
# 重要说明：
#   本模块只创建一次 DuckDB connection，并在连接时加载 spatial 扩展。
#   GEE 全列质量过滤包含 BAI、DEM、SLOPE、ASPECT 等不写入最终结果的字段。
#   年度 parquet 先写入同目录临时文件，校验行数后再原子替换正式输出文件。
#   URBAN 空间判断使用 EXISTS 子查询，避免样点与多个多边形重叠时行数被放大。
# =================================================================================================

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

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
LOG_FILE = PROJECT_ROOT / "data" / ".logs" / "step7_after_GEE.log"  # 日志文件路径。
URBAN_BOUNDARY_SHP = (  # 城市建成区边界 shapefile；WGS84；用于空间判断 URBAN 字段。
    PROJECT_ROOT / "data" / "GISData" / "UrbanBoundary" / "GUB_Global_2020.shp"
)
# 文件匹配、日志与输出格式
PARQUET_FILE_PATTERN = "*.parquet"  # GEE 和 GBIF 输入 parquet 文件匹配模式。
LOG_FILE_MODE = "w"  # 日志写入模式；"w" 表示每次运行生成新的日志文件。
PARQUET_COMPRESSION = "ZSTD"  # DuckDB 输出 parquet 压缩格式。
# DuckDB 运行参数
DUCKDB_TEMP_DIR = PROJECT_ROOT / "data" / ".duckdb_tmp"  # DuckDB 临时文件目录。
DUCKDB_THREADS = 12  # DuckDB 可使用线程数；默认使用当前机器可见 CPU 数。
DUCKDB_MEMORY_LIMIT = "16GB"  # DuckDB 内存限制；可按机器内存调整。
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
EXPECTED_GEE_FEATURE_COLUMNS = tuple(f"A{i:02d}" for i in range(64))  # 固定 GEE 特征列契约。
EXPECTED_GEE_QUALITY_COLUMNS = ("BAI", "DEM", "SLOPE", "ASPECT")  # 固定 GEE 质量过滤列契约。
GEE_FEATURE_COLUMNS = EXPECTED_GEE_FEATURE_COLUMNS  # 最终追加到 GBIF 数据中的 GEE 特征列。
GEE_QUALITY_COLUMNS = EXPECTED_GEE_QUALITY_COLUMNS  # 参与 GEE 全列质量过滤、但不写入最终结果的质量列。
# ISO 字段契约
COUNTRY_CONTINENT_SOURCE_COLUMNS = ("Name", "Code", "Continent")  # ISO CSV 源字段。
COUNTRY_CONTINENT_REQUIRED_COLUMNS = ("Code", "Continent")  # ISO CSV 必需源字段。
# 派生字段集合
GEE_WORK_COLUMNS = (
    ID_COLUMN,
    YEAR_COLUMN,
    LAND_COLUMN,
    EVI_COLUMN,
    *GEE_FEATURE_COLUMNS,
)
GEE_REQUIRED_COLUMNS = (
    *GEE_WORK_COLUMNS,
    *GEE_QUALITY_COLUMNS,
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
# DuckDB 与日志内部常量
PARQUET_COMPRESSION_ALLOWED_VALUES = ("UNCOMPRESSED", "SNAPPY", "GZIP", "ZSTD")  # 压缩格式白名单。
LOG_FORMAT = "{asctime} {levelname} {message}"  # 日志格式。
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"  # 日志时间格式。
DUCKDB_NUMERIC_TYPE_PREFIXES = (
    "TINYINT",
    "SMALLINT",
    "INTEGER",
    "BIGINT",
    "HUGEINT",
    "UTINYINT",
    "USMALLINT",
    "UINTEGER",
    "UBIGINT",
    "UHUGEINT",
    "FLOAT",
    "DOUBLE",
    "REAL",
    "DECIMAL",
)


def _validate_static_contracts() -> None:
    """校验模块级配置和固定字段契约。"""
    # 校验路径、文本和 DuckDB 参数配置。
    path_values = (
        GEE_INPUT_DIR,
        GBIF_INPUT_DIR,
        COUNTRY_CONTINENT_CSV,
        OUTPUT_DIR,
        LOG_FILE,
        DUCKDB_TEMP_DIR,
        URBAN_BOUNDARY_SHP,
    )
    for path_value in path_values:
        assert isinstance(path_value, Path), f"路径配置必须是 Path: {path_value!r}"
    for text_value in (PARQUET_FILE_PATTERN, DUCKDB_MEMORY_LIMIT, LOG_FILE_MODE):
        assert isinstance(text_value, str), f"文本配置必须是字符串: {text_value!r}"
        assert text_value.strip(), f"文本配置不能为空字符串: {text_value!r}"
    assert isinstance(DUCKDB_THREADS, int) and DUCKDB_THREADS > 0, (
        f"DUCKDB_THREADS 必须是正整数: {DUCKDB_THREADS!r}"
    )
    assert isinstance(DUCKDB_PRESERVE_INSERTION_ORDER, bool), (
        "DUCKDB_PRESERVE_INSERTION_ORDER 必须是 bool: "
        f"{DUCKDB_PRESERVE_INSERTION_ORDER!r}"
    )
    assert PARQUET_COMPRESSION in PARQUET_COMPRESSION_ALLOWED_VALUES, (
        f"不支持的 parquet 压缩格式: {PARQUET_COMPRESSION!r}"
    )

    # 校验业务列名互斥和 LAND 允许值。
    core_columns = (
        ID_COLUMN,
        YEAR_COLUMN,
        COUNTRY_CODE_COLUMN,
        DECIMAL_LATITUDE_COLUMN,
        DECIMAL_LONGITUDE_COLUMN,
        CONTINENT_COLUMN,
        URBAN_COLUMN,
        LAND_COLUMN,
        EVI_COLUMN,
    )
    assert all(isinstance(column, str) and column.strip() for column in core_columns), (
        f"核心列名必须是非空字符串: {core_columns}"
    )
    assert len(set(core_columns)) == len(core_columns), (
        f"核心列名必须互不相同: {core_columns}"
    )
    assert isinstance(LAND_ALLOWED_VALUES, tuple) and LAND_ALLOWED_VALUES, (
        f"LAND_ALLOWED_VALUES 必须是非空 tuple: {LAND_ALLOWED_VALUES!r}"
    )
    assert len(set(LAND_ALLOWED_VALUES)) == len(LAND_ALLOWED_VALUES), (
        f"LAND_ALLOWED_VALUES 不能重复: {LAND_ALLOWED_VALUES}"
    )
    assert all(
        isinstance(land_value, (int, float)) and not isinstance(land_value, bool)
        for land_value in LAND_ALLOWED_VALUES
    ), f"LAND_ALLOWED_VALUES 只能包含数字: {LAND_ALLOWED_VALUES!r}"

    # 校验 GBIF 与 ISO 输出列契约。
    assert GBIF_SELECTED_COLUMNS == (
        COUNTRY_CODE_COLUMN,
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
    ), f"GBIF_SELECTED_COLUMNS 与列配置不一致: {GBIF_SELECTED_COLUMNS}"
    assert len(set(GBIF_SELECTED_COLUMNS)) == len(GBIF_SELECTED_COLUMNS), (
        f"GBIF_SELECTED_COLUMNS 不能重复: {GBIF_SELECTED_COLUMNS}"
    )
    assert COUNTRY_CONTINENT_SOURCE_COLUMNS == ("Name", "Code", "Continent"), (
        f"COUNTRY_CONTINENT_SOURCE_COLUMNS 不符合 ISO CSV: "
        f"{COUNTRY_CONTINENT_SOURCE_COLUMNS}"
    )
    assert COUNTRY_CONTINENT_REQUIRED_COLUMNS == ("Code", "Continent"), (
        f"COUNTRY_CONTINENT_REQUIRED_COLUMNS 不符合 ISO CSV: "
        f"{COUNTRY_CONTINENT_REQUIRED_COLUMNS}"
    )

    # 校验 GEE 特征列、质量列和必需列契约。
    assert GEE_FEATURE_COLUMNS == EXPECTED_GEE_FEATURE_COLUMNS, (
        f"GEE 特征列必须严格为 A00-A63: {GEE_FEATURE_COLUMNS}"
    )
    assert GEE_QUALITY_COLUMNS == EXPECTED_GEE_QUALITY_COLUMNS, (
        f"GEE 质量过滤列必须严格为 {EXPECTED_GEE_QUALITY_COLUMNS}: "
        f"{GEE_QUALITY_COLUMNS}"
    )
    assert GEE_WORK_COLUMNS == (
        ID_COLUMN,
        YEAR_COLUMN,
        LAND_COLUMN,
        EVI_COLUMN,
        *GEE_FEATURE_COLUMNS,
    ), f"GEE_WORK_COLUMNS 与列配置不一致: {GEE_WORK_COLUMNS}"
    assert GEE_REQUIRED_COLUMNS == (*GEE_WORK_COLUMNS, *GEE_QUALITY_COLUMNS), (
        f"GEE_REQUIRED_COLUMNS 与工作列/质量列不一致: {GEE_REQUIRED_COLUMNS}"
    )
    assert GBIF_OUTPUT_COLUMNS == (
        COUNTRY_CODE_COLUMN,
        CONTINENT_COLUMN,
        URBAN_COLUMN,
        *GBIF_SELECTED_COLUMNS[1:],
    ), f"GBIF_OUTPUT_COLUMNS 与 GBIF/continent/urban 配置不一致: {GBIF_OUTPUT_COLUMNS}"
    assert FINAL_OUTPUT_COLUMNS == (
        *GBIF_OUTPUT_COLUMNS,
        *GEE_FEATURE_COLUMNS,
    ), f"FINAL_OUTPUT_COLUMNS 与输出字段配置不一致: {FINAL_OUTPUT_COLUMNS}"
    assert len(set(FINAL_OUTPUT_COLUMNS)) == len(FINAL_OUTPUT_COLUMNS), (
        f"FINAL_OUTPUT_COLUMNS 不能重复: {FINAL_OUTPUT_COLUMNS}"
    )
    assert DUCKDB_NUMERIC_TYPE_PREFIXES, "DUCKDB_NUMERIC_TYPE_PREFIXES 不能为空"


_validate_static_contracts()


def _quote_duckdb_identifier(identifier: str) -> str:
    """转义 DuckDB SQL identifier。"""
    assert isinstance(identifier, str), (
        f"DuckDB identifier 必须是字符串: {identifier!r}"
    )
    return f'"{identifier.replace(chr(34), chr(34) + chr(34))}"'


def _quote_duckdb_string_literal(value: str) -> str:
    """转义 DuckDB SQL string literal。"""
    assert isinstance(value, str), f"DuckDB string literal 必须是字符串: {value!r}"
    return f"'{value.replace(chr(39), chr(39) + chr(39))}'"


def parquet_glob(input_dir: Path, file_pattern: str = PARQUET_FILE_PATTERN) -> str:
    """返回 DuckDB read_parquet 可读取的 glob 路径。"""
    assert isinstance(input_dir, Path), f"input_dir 必须是 Path: {input_dir!r}"
    assert isinstance(file_pattern, str), f"file_pattern 必须是字符串: {file_pattern!r}"
    return str(input_dir / file_pattern)


def count_parquet_files(
    input_dir: Path,
    file_pattern: str = PARQUET_FILE_PATTERN,
) -> int:
    """统计目录内 parquet 文件数量，不读取文件内容。"""
    assert input_dir.exists() and input_dir.is_dir(), (
        f"输入目录不存在或不是目录: {input_dir}"
    )
    return len(list(input_dir.glob(file_pattern)))


def configure_logging(
    log_file: Path = LOG_FILE,
    log_file_mode: str = LOG_FILE_MODE,
) -> logging.Logger:
    """配置终端与文件日志。"""
    # 确保日志目录存在，并避免重复添加 handler。
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(__name__)
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # 使用同一个 formatter 保持终端与文件日志一致。
    formatter = logging.Formatter(
        LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
        style="{",
    )

    file_handler = logging.FileHandler(
        log_file,
        mode=log_file_mode,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def create_duckdb_connection() -> duckdb.DuckDBPyConnection:
    """创建全脚本唯一 DuckDB connection 并设置运行参数。"""
    # 先创建 DuckDB 临时目录，保证大中间结果可溢写。
    DUCKDB_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:")

    # 所有 PRAGMA/SET 都在同一个连接上生效。
    temp_dir_literal = _quote_duckdb_string_literal(str(DUCKDB_TEMP_DIR))
    memory_limit_literal = _quote_duckdb_string_literal(DUCKDB_MEMORY_LIMIT)
    preserve_order = str(DUCKDB_PRESERVE_INSERTION_ORDER).lower()
    con.execute(f"SET threads = {DUCKDB_THREADS}")
    con.execute(f"SET memory_limit = {memory_limit_literal}")
    con.execute(f"SET temp_directory = {temp_dir_literal}")
    con.execute(f"SET preserve_insertion_order = {preserve_order}")
    con.execute("LOAD spatial")
    return con


def _duckdb_type_is_numeric(duckdb_type: str) -> bool:
    """判断 DuckDB 类型是否为数值类型。"""
    assert isinstance(duckdb_type, str), f"DuckDB 类型必须是字符串: {duckdb_type!r}"
    normalized_type = duckdb_type.strip().upper()
    return normalized_type.startswith(DUCKDB_NUMERIC_TYPE_PREFIXES)


def get_parquet_schema(
    con: duckdb.DuckDBPyConnection,
    input_glob: str,
) -> dict[str, str]:
    """读取 parquet schema，不把数据加载到 Python 内存。"""
    rows = con.execute(
        "DESCRIBE SELECT * FROM read_parquet(?)",
        [input_glob],
    ).fetchall()
    return {str(row[0]): str(row[1]) for row in rows}


def validate_required_columns(
    schema: dict[str, str],
    required_columns: tuple[str, ...],
    source_name: str,
) -> None:
    """校验输入数据包含必要字段。"""
    assert required_columns, "required_columns 不能为空"
    missing_columns = sorted(set(required_columns) - set(schema))
    missing_text = ", ".join(missing_columns)
    assert not missing_columns, f"{source_name} 缺少必要字段: {missing_text}"


def _count_table_rows(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
) -> int:
    """统计 DuckDB 表行数。"""
    table_identifier = _quote_duckdb_identifier(table_name)
    row = con.execute(f"SELECT COUNT(*) FROM {table_identifier}").fetchone()
    assert row is not None, f"无法统计 DuckDB 表行数: {table_name}"
    return int(row[0])


def _get_table_column_names(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
) -> tuple[str, ...]:
    """返回 DuckDB 表的字段名顺序。"""
    table_identifier = _quote_duckdb_identifier(table_name)
    rows = con.execute(f"DESCRIBE SELECT * FROM {table_identifier}").fetchall()
    return tuple(str(row[0]) for row in rows)


def drop_table_if_exists(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
) -> None:
    """删除不再需要的临时表。"""
    table_identifier = _quote_duckdb_identifier(table_name)
    con.execute(f"DROP TABLE IF EXISTS {table_identifier}")


def log_filter_stats(
    logger: logging.Logger,
    step_name: str,
    input_rows: int,
    output_rows: int,
) -> None:
    """记录筛选步骤的输入、输出、删除数量和删除比例。"""
    assert input_rows >= output_rows >= 0, (
        f"过滤计数不满足 input_rows >= output_rows >= 0: "
        f"input_rows={input_rows}, output_rows={output_rows}"
    )
    deleted_rows = input_rows - output_rows
    deleted_ratio = (deleted_rows / input_rows * 100.0) if input_rows else 0.0
    logger.info(
        f"{step_name}: 输入数据行数={input_rows:,}, "
        f"输出数据行数={output_rows:,}, "
        f"被删除的行数={deleted_rows:,}, "
        f"被删除的比例={deleted_ratio:.2f}%"
    )


def _build_quality_filter_condition(gee_schema: dict[str, str]) -> str:
    """构造 GEE 全列质量过滤条件。"""
    conditions = []

    # 所有列都必须不是 SQL NULL。
    for column_name, duckdb_type in gee_schema.items():
        column_identifier = _quote_duckdb_identifier(column_name)
        conditions.append(f"{column_identifier} IS NOT NULL")

        if column_name == ID_COLUMN:
            conditions.append(
                f"LENGTH(TRIM(CAST({column_identifier} AS VARCHAR))) > 0"
            )

        if _duckdb_type_is_numeric(duckdb_type):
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


def create_gee_raw_table(
    con: duckdb.DuckDBPyConnection,
    gee_glob: str,
) -> int:
    """读取 GEE parquet 到临时表并返回行数。"""
    con.execute(
        """
        CREATE TEMP TABLE gee_raw AS
        SELECT *
        FROM read_parquet(?)
        """,
        [gee_glob],
    )
    return _count_table_rows(con, "gee_raw")


def create_gee_quality_table(
    con: duckdb.DuckDBPyConnection,
    gee_schema: dict[str, str],
) -> int:
    """基于 GEE 全部列质量规则筛选，并只保留后续需要的工作列。"""
    # 过滤条件覆盖 GEE 全部列，SELECT 则尽早裁剪为后续所需字段。
    quality_condition = _build_quality_filter_condition(gee_schema)
    work_columns = _build_select_list(GEE_WORK_COLUMNS)
    con.execute(
        f"""
        CREATE TEMP TABLE gee_quality_filtered AS
        SELECT
            {work_columns}
        FROM gee_raw
        WHERE
            {quality_condition}
        """
    )
    return _count_table_rows(con, "gee_quality_filtered")


def create_gee_land_table(con: duckdb.DuckDBPyConnection) -> int:
    """按 LAND 允许值筛选 GEE 数据。"""
    land_identifier = _quote_duckdb_identifier(LAND_COLUMN)
    land_allowed = ", ".join(f"{float(value):.1f}" for value in LAND_ALLOWED_VALUES)
    con.execute(
        f"""
        CREATE TEMP TABLE gee_land_filtered AS
        SELECT *
        FROM gee_quality_filtered
        WHERE TRY_CAST({land_identifier} AS DOUBLE) IN ({land_allowed})
        """
    )
    return _count_table_rows(con, "gee_land_filtered")


def create_gee_evi_table(con: duckdb.DuckDBPyConnection) -> int:
    """按 EVI 大于 0 筛选 GEE 数据。"""
    evi_identifier = _quote_duckdb_identifier(EVI_COLUMN)
    con.execute(
        f"""
        CREATE TEMP TABLE gee_evi_filtered AS
        SELECT *
        FROM gee_land_filtered
        WHERE TRY_CAST({evi_identifier} AS DOUBLE) > 0.0
        """
    )
    return _count_table_rows(con, "gee_evi_filtered")


def create_gee_features_table(con: duckdb.DuckDBPyConnection) -> int:
    """构建最终参与 join 的 GEE 特征表。"""
    feature_columns = (ID_COLUMN, *GEE_FEATURE_COLUMNS)
    feature_select_list = _build_select_list(feature_columns)
    con.execute(
        f"""
        CREATE TEMP TABLE gee_features AS
        SELECT
            {feature_select_list}
        FROM gee_evi_filtered
        """
    )
    return _count_table_rows(con, "gee_features")


def validate_unique_gee_ids(con: duckdb.DuckDBPyConnection) -> None:
    """确保 GEE 特征表中的 id 唯一，避免 join 放大 GBIF 记录。"""
    id_identifier = _quote_duckdb_identifier(ID_COLUMN)
    row = con.execute(
        f"""
        SELECT COUNT(*) AS total_rows, COUNT(DISTINCT {id_identifier}) AS distinct_ids
        FROM gee_features
        """
    ).fetchone()
    assert row is not None, "无法读取 GEE 特征表 id 统计结果"
    total_rows, distinct_ids = row
    assert int(total_rows) >= int(distinct_ids) >= 0, (
        f"GEE id 计数不满足 total_rows >= distinct_ids >= 0: "
        f"total_rows={total_rows}, distinct_ids={distinct_ids}"
    )

    duplicate_examples = []
    if int(total_rows) != int(distinct_ids):
        duplicate_examples = con.execute(
            f"""
            SELECT {id_identifier} AS duplicate_id, COUNT(*) AS duplicate_count
            FROM gee_features
            GROUP BY {id_identifier}
            HAVING COUNT(*) > 1
            ORDER BY duplicate_count DESC, duplicate_id
            LIMIT 10
            """
        ).fetchall()
    assert int(total_rows) == int(distinct_ids), (
        f"GEE 特征表存在重复 id: total_rows={int(total_rows):,}, "
        f"distinct_ids={int(distinct_ids):,}, 示例={duplicate_examples}"
    )


def create_country_continents_table(
    con: duckdb.DuckDBPyConnection,
    country_continent_csv: Path = COUNTRY_CONTINENT_CSV,
) -> int:
    """读取 ISO 国家码表到临时表，并保留 NA 作为 Namibia 国家码。"""
    assert country_continent_csv.exists() and country_continent_csv.is_file(), (
        f"国家码表不存在或不是文件: {country_continent_csv}"
    )
    code_identifier = _quote_duckdb_identifier("Code")
    continent_identifier = _quote_duckdb_identifier("Continent")
    output_code_identifier = _quote_duckdb_identifier(COUNTRY_CODE_COLUMN)
    output_continent_identifier = _quote_duckdb_identifier(CONTINENT_COLUMN)

    # all_varchar 避免国家码被类型推断或缺失值规则意外改写。
    con.execute(
        f"""
        CREATE TEMP TABLE country_continents AS
        SELECT
            TRIM(CAST({code_identifier} AS VARCHAR)) AS {output_code_identifier},
            TRIM(CAST({continent_identifier} AS VARCHAR)) AS {output_continent_identifier}
        FROM read_csv_auto(?, all_varchar = true, header = true)
        """,
        [str(country_continent_csv)],
    )
    return _count_table_rows(con, "country_continents")


def validate_country_continents_table(con: duckdb.DuckDBPyConnection) -> None:
    """校验国家码表非空、国家码唯一，并且没有空 code/continent。"""
    code_identifier = _quote_duckdb_identifier(COUNTRY_CODE_COLUMN)
    continent_identifier = _quote_duckdb_identifier(CONTINENT_COLUMN)

    # 先统计全表质量，再按需提取重复 code 示例。
    row = con.execute(
        f"""
        SELECT
            COUNT(*) AS total_rows,
            COUNT(DISTINCT {code_identifier}) AS distinct_codes,
            COUNT(*) FILTER (
                WHERE {code_identifier} IS NULL OR TRIM({code_identifier}) = ''
            ) AS invalid_codes,
            COUNT(*) FILTER (
                WHERE {continent_identifier} IS NULL OR TRIM({continent_identifier}) = ''
            ) AS invalid_continents
        FROM country_continents
        """
    ).fetchone()
    assert row is not None, "无法读取国家码表统计结果"
    total_rows, distinct_codes, invalid_codes, invalid_continents = row
    assert int(total_rows) > 0, "国家码表为空，无法生成 continent"
    assert int(invalid_codes) == 0, (
        f"国家码表存在空 countryCode: count={int(invalid_codes):,}"
    )
    assert int(invalid_continents) == 0, (
        f"国家码表存在空 continent: count={int(invalid_continents):,}"
    )

    # 如果 code 不唯一，输出前 10 个重复示例，避免 continent join 放大。
    duplicate_examples = []
    if int(total_rows) != int(distinct_codes):
        duplicate_examples = con.execute(
            f"""
            SELECT {code_identifier} AS duplicate_code, COUNT(*) AS duplicate_count
            FROM country_continents
            GROUP BY {code_identifier}
            HAVING COUNT(*) > 1
            ORDER BY duplicate_count DESC, duplicate_code
            LIMIT 10
            """
        ).fetchall()
    assert int(total_rows) == int(distinct_codes), (
        f"国家码表存在重复 countryCode: total_rows={int(total_rows):,}, "
        f"distinct_codes={int(distinct_codes):,}, 示例={duplicate_examples}"
    )


def create_gbif_raw_table(
    con: duckdb.DuckDBPyConnection,
    gbif_glob: str,
) -> int:
    """只读取 GBIF_format 的目标字段到临时表并返回行数。"""
    selected_columns = _build_select_list(GBIF_SELECTED_COLUMNS)
    con.execute(
        f"""
        CREATE TEMP TABLE gbif_raw AS
        SELECT
            {selected_columns}
        FROM read_parquet(?)
        """,
        [gbif_glob],
    )
    return _count_table_rows(con, "gbif_raw")


def validate_gbif_schema(gbif_schema: dict[str, str]) -> None:
    """校验 GBIF 输入字段与最终追加字段不存在冲突。"""
    # GBIF 必须包含用户指定的全部输出字段。
    validate_required_columns(
        gbif_schema,
        GBIF_SELECTED_COLUMNS,
        source_name="GBIF_format 数据",
    )
    feature_conflicts = sorted(set(GEE_FEATURE_COLUMNS) & set(GBIF_SELECTED_COLUMNS))
    conflict_text = ", ".join(feature_conflicts)
    assert not feature_conflicts, (
        f"GBIF_format 目标输出字段已包含 GEE 特征字段，无法追加: {conflict_text}"
    )


def create_gbif_with_continent_table(con: duckdb.DuckDBPyConnection) -> int:
    """按 countryCode 为 GBIF 数据新增 continent。"""
    gbif_alias = _quote_duckdb_identifier("gbif")
    country_alias = _quote_duckdb_identifier("country")
    country_code_identifier = _quote_duckdb_identifier(COUNTRY_CODE_COLUMN)
    continent_identifier = _quote_duckdb_identifier(CONTINENT_COLUMN)
    gbif_tail_select_list = _build_select_list(
        GBIF_SELECTED_COLUMNS[1:],
        table_alias="gbif",
    )

    # LEFT JOIN 保留 GBIF 行，后续校验 continent 是否全部匹配。
    con.execute(
        f"""
        CREATE TEMP TABLE gbif_with_continent AS
        SELECT
            {gbif_alias}.{country_code_identifier} AS {country_code_identifier},
            {country_alias}.{continent_identifier} AS {continent_identifier},
            {gbif_tail_select_list}
        FROM gbif_raw AS {gbif_alias}
        LEFT JOIN country_continents AS {country_alias}
            ON {gbif_alias}.{country_code_identifier}
            = {country_alias}.{country_code_identifier}
        """
    )
    return _count_table_rows(con, "gbif_with_continent")


def validate_no_missing_continents(con: duckdb.DuckDBPyConnection) -> None:
    """确保所有 GBIF 记录都成功匹配 continent。"""
    country_code_identifier = _quote_duckdb_identifier(COUNTRY_CODE_COLUMN)
    continent_identifier = _quote_duckdb_identifier(CONTINENT_COLUMN)

    # 统计未匹配记录，并在失败时输出 countryCode 聚合示例。
    row = con.execute(
        f"""
        SELECT COUNT(*)
        FROM gbif_with_continent
        WHERE {continent_identifier} IS NULL OR TRIM({continent_identifier}) = ''
        """
    ).fetchone()
    assert row is not None, "无法统计 continent 未匹配行数"
    missing_count = int(row[0])
    missing_examples = []
    if missing_count:
        missing_examples = con.execute(
            f"""
            SELECT {country_code_identifier} AS unmatched_country_code, COUNT(*) AS row_count
            FROM gbif_with_continent
            WHERE {continent_identifier} IS NULL OR TRIM({continent_identifier}) = ''
            GROUP BY {country_code_identifier}
            ORDER BY row_count DESC, unmatched_country_code
            LIMIT 10
            """
        ).fetchall()
    assert missing_count == 0, (
        f"存在无法匹配 continent 的 GBIF 记录: rows={missing_count:,}, "
        f"示例={missing_examples}"
    )


def create_final_joined_table(con: duckdb.DuckDBPyConnection) -> int:
    """按 id 连接 GBIF/continent 与 GEE A00-A63 特征。

    此步骤不包含 URBAN 列；URBAN 由后续空间判断步骤追加。
    """
    gbif_alias = _quote_duckdb_identifier("gbif")
    gee_alias = _quote_duckdb_identifier("gee")
    id_identifier = _quote_duckdb_identifier(ID_COLUMN)
    # URBAN 由空间步骤后续追加，此处 attribute join 只选取 gbif_with_continent 中已有的列。
    gbif_columns_for_join = tuple(c for c in GBIF_OUTPUT_COLUMNS if c != URBAN_COLUMN)
    gbif_select_list = _build_select_list(gbif_columns_for_join, table_alias="gbif")
    feature_select_list = _build_select_list(GEE_FEATURE_COLUMNS, table_alias="gee")

    # 字段顺序在这里集中控制，确保最终 parquet schema 稳定。
    con.execute(
        f"""
        CREATE TEMP TABLE final_joined AS
        SELECT
            {gbif_select_list},
            {feature_select_list}
        FROM gbif_with_continent AS {gbif_alias}
        INNER JOIN gee_features AS {gee_alias}
            ON {gbif_alias}.{id_identifier} = {gee_alias}.{id_identifier}
        """
    )
    return _count_table_rows(con, "final_joined")


def validate_final_output_schema(con: duckdb.DuckDBPyConnection) -> None:
    """校验最终输出字段和顺序与模块契约一致。"""
    actual_columns = _get_table_column_names(con, "final_joined")
    assert actual_columns == FINAL_OUTPUT_COLUMNS, (
        f"最终输出字段顺序不符合预期: actual={actual_columns}, "
        f"expected={FINAL_OUTPUT_COLUMNS}"
    )


def create_urban_boundaries_table(
    con: duckdb.DuckDBPyConnection,
    shp_path: Path = URBAN_BOUNDARY_SHP,
) -> int:
    """读取城市建成区边界 shapefile 到临时表，只保留 geom 列。"""
    assert shp_path.exists() and shp_path.is_file(), (
        f"城市建成区 shapefile 不存在或不是文件: {shp_path}"
    )
    shp_literal = _quote_duckdb_string_literal(str(shp_path))
    con.execute(
        f"""
        CREATE TEMP TABLE urban_boundaries AS
        SELECT geom
        FROM ST_Read({shp_literal})
        """
    )
    return _count_table_rows(con, "urban_boundaries")


def add_urban_column_to_final_table(con: duckdb.DuckDBPyConnection) -> int:
    """用 EXISTS 空间判断为 final_joined 追加 URBAN 列，然后原地替换该表。

    使用 EXISTS 子查询而非 LEFT JOIN，避免样点与多个多边形重叠时产生重复行。
    ST_Point(longitude, latitude) 与 GUB shapefile 同为 WGS84，无需坐标系转换。
    """
    urban_idx = GBIF_OUTPUT_COLUMNS.index(URBAN_COLUMN)
    cols_before_urban = GBIF_OUTPUT_COLUMNS[:urban_idx]
    cols_after_urban = (*GBIF_OUTPUT_COLUMNS[urban_idx + 1 :], *GEE_FEATURE_COLUMNS)

    fj_alias = _quote_duckdb_identifier("fj")
    urban_identifier = _quote_duckdb_identifier(URBAN_COLUMN)
    lon_identifier = _quote_duckdb_identifier(DECIMAL_LONGITUDE_COLUMN)
    lat_identifier = _quote_duckdb_identifier(DECIMAL_LATITUDE_COLUMN)
    before_select = _build_select_list(cols_before_urban, table_alias="fj")
    after_select = _build_select_list(cols_after_urban, table_alias="fj")

    input_count = _count_table_rows(con, "final_joined")
    con.execute(
        f"""
        CREATE TEMP TABLE final_with_urban AS
        SELECT
            {before_select},
            EXISTS (
                SELECT 1 FROM urban_boundaries AS ub
                WHERE ST_Within(
                    ST_Point({fj_alias}.{lon_identifier}, {fj_alias}.{lat_identifier}),
                    ub.geom
                )
            ) AS {urban_identifier},
            {after_select}
        FROM final_joined AS {fj_alias}
        """
    )
    output_count = _count_table_rows(con, "final_with_urban")
    assert output_count == input_count, (
        f"空间标注后行数变化: input_rows={input_count:,}, output_rows={output_count:,}"
    )
    con.execute("DROP TABLE final_joined")
    con.execute("ALTER TABLE final_with_urban RENAME TO final_joined")
    return output_count


def _get_year_counts(con: duckdb.DuckDBPyConnection) -> list[tuple[Any, int]]:
    """统计最终结果中每个年份的输出行数。"""
    year_identifier = _quote_duckdb_identifier(YEAR_COLUMN)
    rows = con.execute(
        f"""
        SELECT {year_identifier} AS output_year, COUNT(*) AS row_count
        FROM final_joined
        GROUP BY {year_identifier}
        ORDER BY {year_identifier}
        """
    ).fetchall()
    return [(row[0], int(row[1])) for row in rows]


def _normalize_year_for_filename(year_value: Any) -> str:
    """将 year 值转换为输出文件名中的年份文本。"""
    assert year_value is not None, "最终结果中存在 year=NULL，无法按年份输出"

    if isinstance(year_value, float):
        assert year_value.is_integer(), (
            f"year 不是整数值，无法用于文件名: {year_value!r}"
        )
        return str(int(year_value))

    year_text = str(year_value).strip()
    assert year_text, "最终结果中存在空 year，无法按年份输出"
    return year_text


def _build_temporary_output_path(output_path: Path) -> Path:
    """构造与正式输出同目录的临时 parquet 路径。"""
    assert isinstance(output_path, Path), f"output_path 必须是 Path: {output_path!r}"
    return output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}")


def _count_parquet_rows(
    con: duckdb.DuckDBPyConnection,
    parquet_path: Path,
) -> int:
    """统计单个 parquet 文件行数。"""
    row = con.execute(
        "SELECT COUNT(*) FROM read_parquet(?)",
        [str(parquet_path)],
    ).fetchone()
    assert row is not None, f"无法统计 parquet 行数: {parquet_path}"
    return int(row[0])


def _write_year_to_parquet_atomically(
    con: duckdb.DuckDBPyConnection,
    year_value: Any,
    row_count: int,
    output_path: Path,
    year_identifier: str,
    compression_literal: str,
) -> None:
    """先写临时 parquet，校验后原子替换正式输出。"""
    temp_path = _build_temporary_output_path(output_path)
    assert temp_path.parent == output_path.parent, (
        f"临时文件必须与正式输出位于同一目录: {temp_path} vs {output_path}"
    )

    # 清理同进程可能残留的临时文件，避免 DuckDB COPY 命中已存在路径。
    if temp_path.exists():
        temp_path.unlink()

    try:
        # 所有数据先写到临时文件，正式文件在 COPY 成功前不受影响。
        temp_literal = _quote_duckdb_string_literal(str(temp_path))
        con.execute(
            f"""
            COPY (
                SELECT *
                FROM final_joined
                WHERE {year_identifier} = ?
            )
            TO {temp_literal}
            (FORMAT PARQUET, COMPRESSION {compression_literal})
            """,
            [year_value],
        )

        # 校验临时文件行数后，再通过同目录原子替换发布结果。
        written_rows = _count_parquet_rows(con, temp_path)
        assert written_rows == row_count, (
            f"年度输出行数不一致: expected={row_count:,}, "
            f"written={written_rows:,}, file={temp_path}"
        )
        os.replace(temp_path, output_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def write_yearly_outputs(
    con: duckdb.DuckDBPyConnection,
    logger: logging.Logger,
    output_dir: Path = OUTPUT_DIR,
    parquet_compression: str = PARQUET_COMPRESSION,
) -> None:
    """将最终结果按年份覆盖写出为 parquet。"""
    # 先一次性统计每个年份行数，再逐年 COPY 输出。
    output_dir.mkdir(parents=True, exist_ok=True)
    year_counts = _get_year_counts(con)
    assert year_counts, "最终结果为空，无法按年份输出"

    year_identifier = _quote_duckdb_identifier(YEAR_COLUMN)
    compression_literal = _quote_duckdb_string_literal(parquet_compression)
    for year_value, row_count in year_counts:
        year_text = _normalize_year_for_filename(year_value)
        output_path = output_dir / f"global_{year_text}.parquet"
        _write_year_to_parquet_atomically(
            con,
            year_value,
            row_count,
            output_path,
            year_identifier,
            compression_literal,
        )
        logger.info(
            f"年份输出完成: year={year_text}, rows={row_count:,}, file={output_path}"
        )


def ensure_non_empty(stage_name: str, row_count: int) -> None:
    """确保关键阶段结果非空。"""
    assert row_count > 0, f"{stage_name} 结果为空，无法继续处理"


def main() -> None:
    """执行 step7 GEE 后处理主流程。"""
    logger = configure_logging(LOG_FILE, LOG_FILE_MODE)
    logger.info("开始执行 step7_after_GEE")
    logger.info(f"日志文件: {LOG_FILE}")

    # 全流程只创建一次 DuckDB connection。
    con = create_duckdb_connection()
    try:
        logger.info(
            f"DuckDB 配置: threads={DUCKDB_THREADS}, "
            f"memory_limit={DUCKDB_MEMORY_LIMIT}, "
            f"temp_directory={DUCKDB_TEMP_DIR}"
        )

        # 读取并校验国家码到大洲映射表。
        country_continents_count = create_country_continents_table(
            con,
            COUNTRY_CONTINENT_CSV,
        )
        validate_country_continents_table(con)
        logger.info(
            f"国家码 continent 映射表读取完成: rows={country_continents_count:,}, "
            f"file={COUNTRY_CONTINENT_CSV}"
        )

        # 读取并校验 GEE 输入。
        gee_file_count = count_parquet_files(
            GEE_INPUT_DIR,
            PARQUET_FILE_PATTERN,
        )
        assert gee_file_count > 0, (
            f"GEE 输入目录中没有 parquet 文件: {GEE_INPUT_DIR}"
        )
        gee_input_glob = parquet_glob(
            GEE_INPUT_DIR,
            PARQUET_FILE_PATTERN,
        )
        gee_schema = get_parquet_schema(con, gee_input_glob)
        validate_required_columns(
            gee_schema,
            GEE_REQUIRED_COLUMNS,
            source_name="GEE 数据",
        )
        logger.info(f"GEE parquet 文件数量: {gee_file_count:,}")

        gee_raw_count = create_gee_raw_table(con, gee_input_glob)
        logger.info(f"GEE parquet 读取完成: rows={gee_raw_count:,}")
        ensure_non_empty("GEE 原始读取", gee_raw_count)

        # 执行 GEE 全列质量过滤，并尽早裁剪到工作列。
        gee_quality_count = create_gee_quality_table(con, gee_schema)
        log_filter_stats(
            logger,
            "GEE 全列质量过滤",
            gee_raw_count,
            gee_quality_count,
        )
        ensure_non_empty("GEE 全列质量过滤", gee_quality_count)
        drop_table_if_exists(con, "gee_raw")

        # 执行 LAND 与 EVI 筛选。
        gee_land_count = create_gee_land_table(con)
        log_filter_stats(logger, "LAND 筛选", gee_quality_count, gee_land_count)
        ensure_non_empty("LAND 筛选", gee_land_count)
        drop_table_if_exists(con, "gee_quality_filtered")

        gee_evi_count = create_gee_evi_table(con)
        log_filter_stats(logger, "EVI 筛选", gee_land_count, gee_evi_count)
        ensure_non_empty("EVI 筛选", gee_evi_count)
        drop_table_if_exists(con, "gee_land_filtered")

        # 构建 GEE 特征表并防止重复 id 放大 join。
        gee_features_count = create_gee_features_table(con)
        validate_unique_gee_ids(con)
        logger.info(f"GEE 特征表构建完成: unique_id_rows={gee_features_count:,}")
        drop_table_if_exists(con, "gee_evi_filtered")

        # 读取、校验并连接 GBIF 输入。
        gbif_file_count = count_parquet_files(
            GBIF_INPUT_DIR,
            PARQUET_FILE_PATTERN,
        )
        assert gbif_file_count > 0, (
            f"GBIF_format 输入目录中没有 parquet 文件: {GBIF_INPUT_DIR}"
        )
        gbif_input_glob = parquet_glob(
            GBIF_INPUT_DIR,
            PARQUET_FILE_PATTERN,
        )
        gbif_schema = get_parquet_schema(con, gbif_input_glob)
        validate_gbif_schema(gbif_schema)
        logger.info(f"GBIF_format parquet 文件数量: {gbif_file_count:,}")

        gbif_raw_count = create_gbif_raw_table(con, gbif_input_glob)
        logger.info(
            f"GBIF_format parquet 指定列读取完成: rows={gbif_raw_count:,}, "
            f"columns={len(GBIF_SELECTED_COLUMNS)}"
        )
        ensure_non_empty("GBIF_format 原始读取", gbif_raw_count)

        gbif_continent_count = create_gbif_with_continent_table(con)
        validate_no_missing_continents(con)
        assert gbif_continent_count == gbif_raw_count, (
            f"continent join 后行数变化: input_rows={gbif_raw_count:,}, "
            f"output_rows={gbif_continent_count:,}"
        )
        logger.info(
            f"GBIF continent 连接完成: rows={gbif_continent_count:,}, "
            f"continent_column={CONTINENT_COLUMN}"
        )
        drop_table_if_exists(con, "gbif_raw")
        drop_table_if_exists(con, "country_continents")

        final_joined_count = create_final_joined_table(con)
        logger.info(
            f"GBIF 与 GEE 特征连接完成: input_gbif_rows={gbif_continent_count:,}, "
            f"matched_rows={final_joined_count:,}"
        )
        ensure_non_empty("GBIF 与 GEE 特征连接", final_joined_count)
        drop_table_if_exists(con, "gbif_with_continent")
        drop_table_if_exists(con, "gee_features")

        # 读取城市建成区边界并做空间判断，为数据添加 URBAN 字段。
        urban_boundaries_count = create_urban_boundaries_table(con, URBAN_BOUNDARY_SHP)
        logger.info(
            f"城市建成区边界读取完成: rows={urban_boundaries_count:,}, "
            f"file={URBAN_BOUNDARY_SHP}"
        )
        urban_annotated_count = add_urban_column_to_final_table(con)
        drop_table_if_exists(con, "urban_boundaries")
        urban_true_count = con.execute(
            f'SELECT COUNT(*) FROM final_joined WHERE "{URBAN_COLUMN}" = true'
        ).fetchone()[0]  # type: ignore[index]
        urban_false_count = urban_annotated_count - urban_true_count
        logger.info(
            f"URBAN 字段标注完成: rows={urban_annotated_count:,}, "
            f"urban_true={urban_true_count:,}, urban_false={urban_false_count:,}"
        )

        validate_final_output_schema(con)
        logger.info(
            f"最终结果表构建完成: rows={final_joined_count:,}, "
            f"columns={len(FINAL_OUTPUT_COLUMNS)}"
        )

        # 按 GBIF year 字段输出最终 parquet。
        write_yearly_outputs(
            con,
            logger,
            output_dir=OUTPUT_DIR,
            parquet_compression=PARQUET_COMPRESSION,
        )
        logger.info("step7_after_GEE 执行完成")
    finally:
        con.close()


if __name__ == "__main__":
    main()
