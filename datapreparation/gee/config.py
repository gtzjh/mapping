# 用途：
#   定义通用 GEEcrawler 的运行配置模型，并集中做本地静态校验。
# 流程：
#   1. 校验外部 image_builder、crawl_name、内存输入 DataFrame、三类点位列名和数值参数。
#   2. 规范化 Drive folder、代理地址、progress/log 路径。
#   3. 基于 crawl_name 与切块参数计算 partition_version。
# 参考文档：
#   1. step6_readme.md
#   2. Pydantic v2 validation
# 输入目录与命名：
#   1. 不读取本地文件；input_df 由调用方传入。
# 输出目录与命名：
#   1. progress_log_path 指向 append-only CSV 日志；log_path 指向运行日志。
# 用户可配置参数：
#   1. ColumnConfig 与 RunConfig 全部字段。
# 重要说明：
#   1. 通用 crawler 只关心 index、latitude、longitude 三个点位字段。
#   2. 不使用命令行参数；source 影像构建由外部 image_builder 提供。
#   3. partition_version 不包含 source 列表；source 逻辑变化时调用方应更换 crawl_name。

from __future__ import annotations

from collections.abc import Callable
import hashlib
from pathlib import Path
import re
from typing import Annotated, Any, Protocol
from urllib.parse import urlparse

import ee
import pandas as pd  # type: ignore[import-untyped]
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    field_validator,
    model_validator,
)

StrictPositiveInt = Annotated[int, Field(strict=True, gt=0)]
StrictNonNegativeInt = Annotated[int, Field(strict=True, ge=0)]
PositiveFloat = Annotated[float, Field(gt=0)]
NonNegativeFloat = Annotated[float, Field(ge=0)]

_ALLOWED_PROXY_SCHEMES = {"http", "https", "socks5", "socks5h"}
_CRAWL_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")


class ImageBuilder(Protocol):
    """Callable contract used by GEEcrawler to build one source image per chunk."""

    def __call__(
        self,
        *,
        region: ee.Geometry,
        projection: ee.Projection,
    ) -> ee.Image: ...


class ColumnConfig(BaseModel):
    """Validated input column names used by the Step6 GEE crawler."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    index: str
    latitude: str
    longitude: str

    @field_validator("index", "latitude", "longitude", mode="before")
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
        configured_names = (self.index, self.latitude, self.longitude)
        if len(set(configured_names)) != len(configured_names):
            raise ValueError("column names must be distinct")
        return self


class RunConfig(BaseModel):
    """Validated runtime configuration for one GEEcrawler run."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        frozen=True,
        extra="forbid",
    )

    image_builder: Callable[..., Any]
    crawl_name: str
    input_df: pd.DataFrame
    columns: ColumnConfig
    batch_size: StrictPositiveInt
    max_concurrent_tasks: StrictPositiveInt
    poll_interval_seconds: StrictPositiveInt
    submit_sleep_seconds: StrictNonNegativeInt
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
    log_path: Path
    poll_transient_retry_limit: StrictNonNegativeInt = 10
    poll_transient_backoff_seconds: NonNegativeFloat = 5.0
    operations_list_limit: StrictPositiveInt = 500
    dedup_on_index: bool = True

    @field_validator("image_builder")
    @classmethod
    def _validate_image_builder(cls, value: Callable[..., Any]) -> Callable[..., Any]:
        if not callable(value):
            raise ValueError("image_builder must be callable")
        return value

    @field_validator("crawl_name", mode="before")
    @classmethod
    def _normalize_crawl_name(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("crawl_name must be a string")
        normalized_value = value.strip()
        if not normalized_value:
            raise ValueError("crawl_name must be non-empty")
        if _CRAWL_NAME_PATTERN.fullmatch(normalized_value) is None:
            raise ValueError(
                "crawl_name may contain only letters, digits, underscore, hyphen, and dot"
            )
        return normalized_value

    @field_validator("input_df")
    @classmethod
    def _validate_input_df(cls, value: Any) -> pd.DataFrame:
        if not isinstance(value, pd.DataFrame):
            raise ValueError("input_df must be a pandas DataFrame")
        return value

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
            return None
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

    @field_validator("progress_log_path", "log_path", mode="before")
    @classmethod
    def _normalize_log_paths(cls, value: Any) -> Path:
        return Path(value)

    @field_validator("progress_log_path")
    @classmethod
    def _validate_progress_log_path(cls, value: Path) -> Path:
        if value.name in {"", ".", ".."}:
            raise ValueError("progress_log_path must point to a CSV file")
        if value.suffix.lower() != ".csv":
            raise ValueError("progress_log_path must end with .csv")
        return value

    @field_validator("log_path")
    @classmethod
    def _validate_log_path(cls, value: Path) -> Path:
        if value.name in {"", ".", ".."}:
            raise ValueError("log_path must point to a log file")
        return value

    @model_validator(mode="after")
    def _validate_cross_field_contracts(self) -> RunConfig:
        if not -90.0 <= self.utm_latitude_min <= 90.0:
            raise ValueError("utm_latitude_min must be within [-90, 90]")
        if not -90.0 <= self.utm_latitude_max <= 90.0:
            raise ValueError("utm_latitude_max must be within [-90, 90]")
        if self.utm_latitude_min >= self.utm_latitude_max:
            raise ValueError("utm_latitude_min must be smaller than utm_latitude_max")
        return self

    @computed_field(return_type=str)  # type: ignore[prop-decorator]
    @property
    def partition_version(self) -> str:
        """Compute a stable partition fingerprint from crawl and tile settings."""

        return compute_partition_version(
            crawl_name=self.crawl_name,
            batch_size=self.batch_size,
            tile_size_degrees=self.tile_size_degrees,
            utm_latitude_min=self.utm_latitude_min,
            utm_latitude_max=self.utm_latitude_max,
        )


def compute_partition_version(
    *,
    crawl_name: str,
    batch_size: int,
    tile_size_degrees: float,
    utm_latitude_min: float,
    utm_latitude_max: float,
) -> str:
    """Compute a stable Step6 partition fingerprint."""

    partition_descriptor = ":".join(
        [
            "p5",
            f"crawl={crawl_name}",
            f"tile={_stable_float_token(tile_size_degrees)}deg",
            f"utm_min={_stable_float_token(utm_latitude_min)}",
            f"utm_max={_stable_float_token(utm_latitude_max)}",
            f"batch={int(batch_size)}",
        ]
    )
    return hashlib.sha1(partition_descriptor.encode("utf-8")).hexdigest()


def _stable_float_token(value: float) -> str:
    return format(value, ".12g")


__all__ = [
    "ColumnConfig",
    "ImageBuilder",
    "RunConfig",
    "compute_partition_version",
]
