# 本模块用于集中定义 step6 GEE 运行配置模型。
# 核心流程：校验输入列名、输出 schema、输入路径、parquet 匹配模式、年份列表、chunk 参数和 UTM 纬度范围。
# 参考文档：Pydantic BaseModel、field_validator、model_validator。
# 输入：step6_fetch_GEE.py 根据脚本顶部默认参数构造的配置字段。
# 输出：冻结的 ColumnConfig 与 RunConfig 实例，供 DuckDB 读取、chunk 构造和 GEE 采样主流程使用。
# 可配置参数：RunConfig 的路径、列名、输出 schema、年份列表、chunk_size、batch_flush_chunks、max_workers、tile_scale、lat_bin_degrees 和 UTM 纬度边界。
# 注意：本模块只保存配置结构和校验规则，不保存具体 pipeline 的默认输入输出路径。

from __future__ import annotations

from numbers import Integral
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .schema import normalize_output_schema, validate_required_schema_columns


class ColumnConfig(BaseModel):
    """输入表使用的列名配置。"""

    model_config = ConfigDict(frozen=True)

    index_col: str
    year_col: str
    latitude_col: str
    longitude_col: str

    @field_validator("index_col", "year_col", "latitude_col", "longitude_col", mode="before")
    @classmethod
    def normalize_column_name(cls, value: Any) -> str:
        assert isinstance(value, str), "列名必须是字符串"
        normalized = value.strip()
        assert normalized, "列名不能为空字符串"
        return normalized

    @model_validator(mode="after")
    def ensure_distinct_column_names(self) -> ColumnConfig:
        configured_columns = (
            self.index_col,
            self.year_col,
            self.latitude_col,
            self.longitude_col,
        )
        assert len(set(configured_columns)) == len(configured_columns), (
            "index/year/latitude/longitude 列名必须互不相同: "
            f"{configured_columns}"
        )
        return self


class RunConfig(BaseModel):
    """step6 运行时配置。"""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    input_path: Path
    parquet_file_pattern: str
    output_dir: Path
    progress_log_path: Path
    columns: ColumnConfig
    output_schema: dict[str, str]
    year_list: tuple[int, ...]
    chunk_size: int = Field(gt=0)
    batch_flush_chunks: int = Field(gt=0)
    max_workers: int = Field(gt=0)
    tile_scale: int = Field(gt=0)
    lat_bin_degrees: float = Field(gt=0)
    utm_latitude_min: float
    utm_latitude_max: float

    @field_validator("input_path")
    @classmethod
    def validate_input_path(cls, value: Path) -> Path:
        input_path = Path(value)
        assert input_path.exists(), f"输入路径不存在: {input_path}"
        assert not input_path.is_dir() or any(input_path.iterdir()), (
            f"输入目录为空: {input_path}"
        )
        return input_path

    @field_validator("parquet_file_pattern", mode="before")
    @classmethod
    def validate_parquet_file_pattern(cls, value: Any) -> str:
        assert isinstance(value, str), "parquet_file_pattern 必须是字符串"
        normalized = value.strip()
        assert normalized, "parquet_file_pattern 不能为空字符串"
        return normalized

    @field_validator("output_schema", mode="before")
    @classmethod
    def validate_output_schema(cls, value: Any) -> dict[str, str]:
        return normalize_output_schema(value)

    @field_validator("year_list", mode="before")
    @classmethod
    def validate_year_list(cls, value: Any) -> tuple[int, ...]:
        assert isinstance(value, (list, tuple)), "year_list 必须是年份 list 或 tuple"
        assert value, "year_list 不能为空"

        normalized_years: list[int] = []
        for year in value:
            assert not isinstance(year, bool), f"year_list 包含非法年份: {year!r}"
            assert isinstance(year, Integral), f"year_list 中的年份必须是整数: {year!r}"
            normalized_years.append(int(year))

        assert len(set(normalized_years)) == len(normalized_years), (
            "year_list 不允许包含重复年份: "
            f"{normalized_years}"
        )
        return tuple(normalized_years)

    @model_validator(mode="after")
    def validate_ranges(self) -> RunConfig:
        # 校验输出 schema 至少覆盖主流程拼接需要的基础字段。
        validate_required_schema_columns(
            self.output_schema,
            (
                self.columns.index_col,
                self.columns.year_col,
                self.columns.latitude_col,
                self.columns.longitude_col,
            ),
        )

        assert self.utm_latitude_min < self.utm_latitude_max, (
            "utm_latitude_min 必须小于 utm_latitude_max: "
            f"{self.utm_latitude_min} >= {self.utm_latitude_max}"
        )

        if self.input_path.is_dir():
            parquet_files = list(self.input_path.glob(self.parquet_file_pattern))
            assert parquet_files, (
                "输入目录中没有匹配的 parquet 文件: "
                f"{self.input_path / self.parquet_file_pattern}"
            )
        return self
