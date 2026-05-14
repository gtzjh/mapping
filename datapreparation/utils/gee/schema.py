# 用途：
#   集中管理 Step6 支持的 GEE source 名称、单源/多源输出列顺序和 CSV selectors。
# 流程：
#   1. 在本文件登记 source -> output columns 契约。
#   2. 校验 source_names，并按配置顺序拼接 composite 导出列。
#   3. 检查 composite band 名是否冲突，供导出层一次性导出多源 CSV。
#   4. 统一维护导出前置属性列顺序：id、year，然后才是各 source band。
# 参考文档：
#   1. step6_new.md
# 输入目录与命名：
#   1. 不直接读取文件；只接收 source_name / source_names。
# 输出目录与命名：
#   1. 不直接写文件；仅返回列名 tuple/list。
# 用户可配置参数：
#   1. source_names 需从本文件支持名单中选择，且组合后 band 名不能重复。
# 重要说明：
#   1. 本模块不构造 ee.Image，只维护静态 schema 契约。

from __future__ import annotations

from collections.abc import Mapping, Sequence

ID_COLUMN = "id"
YEAR_COLUMN = "year"

SOURCE_OUTPUT_COLUMNS: Mapping[str, tuple[str, ...]] = {
    "GSE": tuple(f"A{i:02d}" for i in range(64)),
    "LandsatEVI": ("EVI",),
    "LandsatBAI": ("BAI",),
    "DynamicWorld": ("LAND",),
    "DEM": ("DEM", "SLOPE", "ASPECT"),
}


def list_supported_sources() -> tuple[str, ...]:
    """Return supported Step6 source names in stable order."""

    return tuple(SOURCE_OUTPUT_COLUMNS)


def output_columns_for_source(source_name: str) -> tuple[str, ...]:
    """Return output columns for a validated source name."""

    normalized_name = _normalize_source_name(source_name)
    if normalized_name not in SOURCE_OUTPUT_COLUMNS:
        raise ValueError(f"unsupported source_name: {source_name!r}")
    return SOURCE_OUTPUT_COLUMNS[normalized_name]


def selectors_for_source(source_name: str) -> list[str]:
    """Return Drive CSV selectors for one source."""

    return [ID_COLUMN, YEAR_COLUMN, *output_columns_for_source(source_name)]


def output_columns_for_sources(source_names: Sequence[str]) -> tuple[str, ...]:
    """Return composite output columns for validated source names."""

    normalized_names = validate_source_names(source_names)
    combined_columns: list[str] = []
    seen_columns: set[str] = set()
    duplicate_columns: list[str] = []

    for source_name in normalized_names:
        for column_name in output_columns_for_source(source_name):
            if column_name in seen_columns and column_name not in duplicate_columns:
                duplicate_columns.append(column_name)
            combined_columns.append(column_name)
            seen_columns.add(column_name)

    if duplicate_columns:
        duplicate_labels = ", ".join(duplicate_columns)
        raise ValueError(f"duplicate output band names: {duplicate_labels}")
    return tuple(combined_columns)


def selectors_for_sources(source_names: Sequence[str]) -> list[str]:
    """Return Drive CSV selectors for a composite export."""

    return [ID_COLUMN, YEAR_COLUMN, *output_columns_for_sources(source_names)]


def validate_source_names(source_names: Sequence[str]) -> tuple[str, ...]:
    """Validate user-configured source names and preserve their order."""

    if isinstance(source_names, str) or not isinstance(source_names, Sequence):
        raise ValueError("source_names must be a non-empty sequence of strings")
    if not source_names:
        raise ValueError("source_names must not be empty")

    normalized_names: list[str] = []
    seen_names: set[str] = set()
    for source_name in source_names:
        normalized_name = _normalize_source_name(source_name)
        if normalized_name in seen_names:
            raise ValueError(f"duplicate source_name: {normalized_name!r}")
        if normalized_name not in SOURCE_OUTPUT_COLUMNS:
            raise ValueError(f"unsupported source_name: {normalized_name!r}")
        normalized_names.append(normalized_name)
        seen_names.add(normalized_name)
    return tuple(normalized_names)


def _normalize_source_name(source_name: str) -> str:
    """Normalize one source name from user input."""

    if not isinstance(source_name, str):
        raise ValueError(f"source_name must be a string: {source_name!r}")
    normalized_name = source_name.strip()
    if not normalized_name:
        raise ValueError("source_name must be a non-empty string")
    return normalized_name


__all__ = [
    "ID_COLUMN",
    "SOURCE_OUTPUT_COLUMNS",
    "YEAR_COLUMN",
    "list_supported_sources",
    "output_columns_for_source",
    "output_columns_for_sources",
    "selectors_for_source",
    "selectors_for_sources",
    "validate_source_names",
]
