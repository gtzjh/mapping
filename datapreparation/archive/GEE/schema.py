# 本模块用于集中管理 step6 GEE 输出 schema。
# 核心流程：规范化用户配置的输出字段类型，构造 PyArrow schema，并校验 DataFrame/parquet schema 一致性。
# 参考文档：PyArrow schema、ParquetFile metadata、pandas DataFrame 列校验。
# 输入：step6_fetch_GEE.py 中用户定义的 OUTPUT_SCHEMA，以及待写出的 DataFrame 或已有 parquet 文件。
# 输出：规范化后的字段类型映射、PyArrow schema、字段一致性校验结果。
# 可配置参数：SUPPORTED_OUTPUT_TYPE_ALIASES、schema 参数和 parquet 文件路径。
# 注意：本模块只处理 schema 契约，不负责 GEE 采样、progress 记录或业务路径默认值。

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


SUPPORTED_OUTPUT_TYPE_ALIASES: dict[str, str] = {
    "str": "string",
    "string": "string",
    "varchar": "string",
    "utf8": "string",
    "int8": "int8",
    "tinyint": "int8",
    "int16": "int16",
    "smallint": "int16",
    "int32": "int32",
    "int": "int32",
    "integer": "int32",
    "int64": "int64",
    "bigint": "int64",
    "float": "float32",
    "float32": "float32",
    "real": "float32",
    "double": "float64",
    "float64": "float64",
    "bool": "bool",
    "boolean": "bool",
}

OUTPUT_TYPE_TO_ARROW: dict[str, pa.DataType] = {
    "string": pa.string(),
    "int8": pa.int8(),
    "int16": pa.int16(),
    "int32": pa.int32(),
    "int64": pa.int64(),
    "float32": pa.float32(),
    "float64": pa.float64(),
    "bool": pa.bool_(),
}


def normalize_output_type(type_name: object) -> str:
    """将用户配置的输出类型规范为内部类型名。"""
    normalized_type = str(type_name).strip().lower()
    assert normalized_type, "输出 schema 类型不能为空"
    supported_types = ", ".join(sorted(SUPPORTED_OUTPUT_TYPE_ALIASES))
    assert normalized_type in SUPPORTED_OUTPUT_TYPE_ALIASES, (
        f"不支持的输出 schema 类型: {type_name!r}; 支持类型: {supported_types}"
    )
    return SUPPORTED_OUTPUT_TYPE_ALIASES[normalized_type]


def normalize_output_schema(output_schema: Mapping[str, object]) -> dict[str, str]:
    """规范化输出 schema，并保留用户定义的字段顺序。"""
    assert isinstance(output_schema, Mapping), "output_schema 必须是字段名到类型名的 mapping"
    assert output_schema, "output_schema 不能为空"

    normalized_schema: dict[str, str] = {}
    for column_name, type_name in output_schema.items():
        assert isinstance(column_name, str), (
            f"output_schema 字段名必须是字符串: {column_name!r}"
        )
        normalized_column_name = column_name.strip()
        assert normalized_column_name, "output_schema 包含空字段名"
        assert normalized_column_name not in normalized_schema, (
            f"output_schema 包含重复字段名: {normalized_column_name}"
        )
        normalized_schema[normalized_column_name] = normalize_output_type(type_name)
    return normalized_schema


def build_arrow_schema(output_schema: Mapping[str, object]) -> pa.Schema:
    """基于输出 schema 构造 PyArrow schema。"""
    normalized_schema = normalize_output_schema(output_schema)
    fields = [
        pa.field(column_name, OUTPUT_TYPE_TO_ARROW[type_name])
        for column_name, type_name in normalized_schema.items()
    ]
    return pa.schema(fields)


def validate_required_schema_columns(
    output_schema: Mapping[str, object],
    required_columns: list[str] | tuple[str, ...],
) -> None:
    """校验输出 schema 覆盖指定必需列。"""
    normalized_schema = normalize_output_schema(output_schema)
    missing_columns = [
        column_name for column_name in required_columns if column_name not in normalized_schema
    ]
    assert not missing_columns, (
        "output_schema 缺少必需字段: "
        + ", ".join(repr(column_name) for column_name in missing_columns)
    )


def validate_dataframe_schema_columns(
    df: pd.DataFrame,
    output_schema: Mapping[str, object],
) -> None:
    """校验 DataFrame 字段集合与输出 schema 完全一致。"""
    expected_columns = list(normalize_output_schema(output_schema))
    actual_columns = list(df.columns)
    missing_columns = [
        column_name for column_name in expected_columns if column_name not in actual_columns
    ]
    extra_columns = [
        column_name for column_name in actual_columns if column_name not in expected_columns
    ]
    assert not missing_columns and not extra_columns, (
        "DataFrame 输出字段与 output_schema 不一致: "
        f"missing={missing_columns}, extra={extra_columns}"
    )


def prepare_dataframe_for_output_schema(
    df: pd.DataFrame,
    output_schema: Mapping[str, object],
) -> pd.DataFrame:
    """按输出 schema 校验并重排 DataFrame 字段。"""
    normalized_schema = normalize_output_schema(output_schema)
    validate_dataframe_schema_columns(df, normalized_schema)
    return df.loc[:, list(normalized_schema)].copy()


def dataframe_to_arrow_table(
    df: pd.DataFrame,
    output_schema: Mapping[str, object],
) -> pa.Table:
    """用 PyArrow schema 将 DataFrame 转成可写出的 Table。"""
    prepared_df = prepare_dataframe_for_output_schema(df, output_schema)
    arrow_schema = build_arrow_schema(output_schema)
    return pa.Table.from_pandas(
        prepared_df,
        schema=arrow_schema,
        preserve_index=False,
        safe=True,
    )


def dataframe_to_arrow_ipc_bytes(
    df: pd.DataFrame,
    output_schema: Mapping[str, object],
) -> bytes:
    """按输出 schema 将 DataFrame 序列化为稳定的 Arrow IPC 字节。"""
    table = dataframe_to_arrow_table(df, output_schema)
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return sink.getvalue().to_pybytes()


def write_dataframe_to_parquet(
    df: pd.DataFrame,
    output_path: Path,
    output_schema: Mapping[str, object],
) -> None:
    """按输出 schema 写出 parquet 文件。"""
    table = dataframe_to_arrow_table(df, output_schema)
    pq.write_table(table, output_path)


def parquet_schema_matches(
    parquet_file: Path,
    output_schema: Mapping[str, object],
) -> bool:
    """判断已有 parquet 文件 schema 是否与输出 schema 完全一致。"""
    if not parquet_file.is_file() or parquet_file.stat().st_size == 0:
        return False
    expected_schema = build_arrow_schema(output_schema)
    actual_schema = pq.ParquetFile(parquet_file).schema_arrow.remove_metadata()
    return actual_schema.equals(expected_schema, check_metadata=False)


def validate_existing_parquet_schemas(
    output_dir: Path,
    output_schema: Mapping[str, object],
    parquet_pattern: str = "*.parquet",
) -> None:
    """校验输出目录中已有 parquet 文件都匹配当前输出 schema。"""
    if not output_dir.exists():
        return

    mismatched_files = [
        parquet_file
        for parquet_file in sorted(output_dir.glob(parquet_pattern))
        if not parquet_schema_matches(parquet_file, output_schema)
    ]
    preview_files = ", ".join(path.name for path in mismatched_files[:5])
    assert not mismatched_files, (
        "输出目录存在与当前 OUTPUT_SCHEMA 不兼容的 parquet 文件: "
        f"{preview_files}; 请清理旧输出或使用新的 OUTPUT_DIR"
    )
