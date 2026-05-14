# 用途：
#   定义 Step6 的用户配置模型，并集中做本地静态校验。
# 流程：
#   1. 校验输入路径、列名、source 名单和数值参数。
#   2. 规范化 Drive folder、代理地址和 progress 日志路径。
#   3. 基于 tile 划分配置和 source 组合计算 partition_version。
# 参考文档：
#   1. step6_new.md
#   2. Pydantic v2 validation
# 输入目录与命名：
#   1. input_path 指向 parquet 文件或目录；parquet_file_pattern 匹配文件名。
# 输出目录与命名：
#   1. progress_log_path 指向 append-only CSV 日志。
# 用户可配置参数：
#   1. ColumnConfig 与 RunConfig 全部字段。
# 重要说明：
#   1. 不使用命令行参数；本模块只验证脚本顶部常量构造出的配置。
#   2. partition_version 纳入 source_names 和 batch_size，避免不同切块契约共用同一进度日志。
#   3. poll / operations / dedup 参数由 RunConfig 显式传递给调度与输入模块。

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from fnmatch import fnmatch
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator

from .schema import validate_source_names

StrictPositiveInt = Annotated[int, Field(strict=True, gt=0)]
StrictNonNegativeInt = Annotated[int, Field(strict=True, ge=0)]
PositiveFloat = Annotated[float, Field(gt=0)]
NonNegativeFloat = Annotated[float, Field(ge=0)]

_ALLOWED_PROXY_SCHEMES = {"http", "https", "socks5", "socks5h"}


class ColumnConfig(BaseModel):
    """Validated input column names used by the Step6 pipeline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    index: str
    year: str
    latitude: str
    longitude: str

    @field_validator("index", "year", "latitude", "longitude", mode="before")
    @classmethod
    def _normalize_column_name(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("column names must be strings")
        normalized_value = value.strip()
        if not normalized_value:
            raise ValueError("column names must be non-empty strings")
        return normalized_value

    @model_validator(mode="after")
    def _validate_distinct_names(self) -> ColumnConfig:
        configured_names = (
            self.index,
            self.year,
            self.latitude,
            self.longitude,
        )
        if len(set(configured_names)) != len(configured_names):
            raise ValueError("column names must be distinct")
        return self


class RunConfig(BaseModel):
    """Validated Step6 runtime configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input_path: Path
    parquet_file_pattern: str
    columns: ColumnConfig
    year_list: tuple[int, ...]
    source_names: tuple[str, ...]
    batch_size: StrictPositiveInt
    max_concurrent_tasks: StrictPositiveInt
    poll_interval_seconds: StrictPositiveInt
    submit_sleep_seconds: StrictPositiveInt
    retry_budget: StrictNonNegativeInt
    tile_size_degrees: PositiveFloat
    utm_latitude_min: float
    utm_latitude_max: float
    sample_scale: StrictPositiveInt
    tile_scale: StrictPositiveInt
    max_pixels_per_region: StrictPositiveInt | None = None
    drive_folder: str
    export_priority: StrictNonNegativeInt
    gee_project: str
    gee_proxy: str | None = None
    progress_log_path: Path
    poll_transient_retry_limit: StrictNonNegativeInt = 10
    poll_transient_backoff_seconds: NonNegativeFloat = 5.0
    operations_list_limit: StrictPositiveInt = 500
    dedup_on_id: bool = True

    @field_validator("input_path", mode="before")
    @classmethod
    def _normalize_input_path(cls, value: Any) -> Path:
        return Path(value)

    @field_validator("input_path")
    @classmethod
    def _validate_input_path(cls, value: Path) -> Path:
        if not value.exists():
            raise ValueError(f"input_path does not exist: {value}")
        if value.is_file() and value.suffix.lower() != ".parquet":
            raise ValueError(f"input_path must point to a parquet file: {value}")
        return value

    @field_validator("parquet_file_pattern", mode="before")
    @classmethod
    def _validate_parquet_file_pattern(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("parquet_file_pattern must be a string")
        normalized_value = value.strip()
        if not normalized_value:
            raise ValueError("parquet_file_pattern must be a non-empty string")
        if "/" in normalized_value or "\\" in normalized_value:
            raise ValueError("parquet_file_pattern must not include directory separators")
        if ".parquet" not in normalized_value.lower():
            raise ValueError("parquet_file_pattern must target parquet files")
        return normalized_value

    @field_validator("year_list", mode="before")
    @classmethod
    def _validate_year_list(cls, value: Any) -> tuple[int, ...]:
        if isinstance(value, str) or not isinstance(value, Sequence):
            raise ValueError("year_list must be a non-empty sequence of integers")
        if not value:
            raise ValueError("year_list must not be empty")

        normalized_years: list[int] = []
        seen_years: set[int] = set()
        for year in value:
            if isinstance(year, bool) or not isinstance(year, int):
                raise ValueError(f"year_list contains a non-integer year: {year!r}")
            normalized_year = int(year)
            if normalized_year in seen_years:
                raise ValueError(f"year_list contains duplicate year: {normalized_year}")
            normalized_years.append(normalized_year)
            seen_years.add(normalized_year)
        return tuple(normalized_years)

    @field_validator("source_names", mode="before")
    @classmethod
    def _validate_source_names(cls, value: Any) -> tuple[str, ...]:
        return validate_source_names(value)

    @field_validator("drive_folder", "gee_project", mode="before")
    @classmethod
    def _normalize_non_empty_str(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("value must be a string")
        normalized_value = value.strip()
        if not normalized_value:
            raise ValueError("value must be a non-empty string")
        return normalized_value

    @field_validator("drive_folder")
    @classmethod
    def _validate_drive_folder(cls, value: str) -> str:
        if "/" in value or "\\" in value:
            raise ValueError("drive_folder must not include path separators")
        if value in {".", ".."}:
            raise ValueError("drive_folder must be a plain folder name")
        return value

    @field_validator("gee_proxy", mode="before")
    @classmethod
    def _normalize_proxy(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("gee_proxy must be a string or None")
        normalized_value = value.strip()
        if not normalized_value:
            raise ValueError("gee_proxy must not be empty")
        return normalized_value

    @field_validator("gee_proxy")
    @classmethod
    def _validate_proxy(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parsed = urlparse(value)
        if parsed.scheme not in _ALLOWED_PROXY_SCHEMES or not parsed.netloc:
            raise ValueError("gee_proxy must be a valid proxy URL")
        return value

    @field_validator("progress_log_path", mode="before")
    @classmethod
    def _normalize_progress_log_path(cls, value: Any) -> Path:
        return Path(value)

    @field_validator("progress_log_path")
    @classmethod
    def _validate_progress_log_path(cls, value: Path) -> Path:
        if value.name in {"", ".", ".."}:
            raise ValueError("progress_log_path must point to a CSV file")
        if value.suffix.lower() != ".csv":
            raise ValueError("progress_log_path must end with .csv")
        return value

    @model_validator(mode="after")
    def _validate_cross_field_contracts(self) -> RunConfig:
        if not -90.0 <= self.utm_latitude_min <= 90.0:
            raise ValueError("utm_latitude_min must be within [-90, 90]")
        if not -90.0 <= self.utm_latitude_max <= 90.0:
            raise ValueError("utm_latitude_max must be within [-90, 90]")
        if self.utm_latitude_min >= self.utm_latitude_max:
            raise ValueError("utm_latitude_min must be smaller than utm_latitude_max")

        if self.input_path.is_dir():
            matches = sorted(self.input_path.glob(self.parquet_file_pattern))
            if not matches:
                raise ValueError(
                    "input_path does not contain parquet files matching "
                    f"{self.parquet_file_pattern!r}"
                )
        elif not fnmatch(self.input_path.name, self.parquet_file_pattern):
            raise ValueError(
                "input_path file name does not match parquet_file_pattern: "
                f"{self.input_path.name!r}"
            )
        return self

    @computed_field(return_type=str)  # type: ignore[prop-decorator]
    @property
    def partition_version(self) -> str:
        """Compute a stable partition fingerprint from tile and source settings."""

        return compute_partition_version(
            batch_size=self.batch_size,
            tile_size_degrees=self.tile_size_degrees,
            utm_latitude_min=self.utm_latitude_min,
            utm_latitude_max=self.utm_latitude_max,
            source_names=self.source_names,
        )


def compute_partition_version(
    *,
    batch_size: int | None = None,
    tile_size_degrees: float,
    utm_latitude_min: float,
    utm_latitude_max: float,
    source_names: Sequence[str],
) -> str:
    """Compute the Step6 partition fingerprint for one composite source contract."""

    normalized_source_names = validate_source_names(source_names)
    batch_size_token = "unspecified" if batch_size is None else str(int(batch_size))
    partition_descriptor = ":".join(
        [
            "p4",
            "utm_x",
            f"tile={_stable_float_token(tile_size_degrees)}deg",
            f"utm_min={_stable_float_token(utm_latitude_min)}",
            f"utm_max={_stable_float_token(utm_latitude_max)}",
            f"batch={batch_size_token}",
            f"sources={','.join(normalized_source_names)}",
        ]
    )
    return hashlib.sha1(partition_descriptor.encode("utf-8")).hexdigest()


def _stable_float_token(value: float) -> str:
    """Format floats so equivalent numeric settings hash the same way."""

    return format(value, ".12g")


__all__ = [
    "ColumnConfig",
    "RunConfig",
    "compute_partition_version",
]
