# 用途：
#   定义通用 GEEcrawler 各模块共享的轻量运行时数据结构。
# 流程：
#   1. 调度层构造 Tile / Chunk，Chunk 代表一个 tile-batch 的导出单元。
#   2. 提交层返回 SubmittedTask。
#   3. 进度层记录 ProgressEvent，并可携带 next_retry_at 控制延迟重试。
# 参考文档：
#   1. step6_readme.md
# 输入目录与命名：
#   1. 不直接读取文件；字段由上游模块传入。
# 输出目录与命名：
#   1. 不直接写文件；供其他模块传递对象。
# 用户可配置参数：
#   1. 无；本模块只保存结构定义。
# 重要说明：
#   1. dataclass 设为 frozen，避免调度过程被意外改写。
#   2. crawl_name 是调用方提供的爬取配方版本标识。

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

TaskStatus = Literal[
    "NEW",
    "SUBMITTED",
    "RUNNING",
    "SUCCEEDED",
    "FAILED",
    "CANCELLED",
    "PERMANENT_FAILED",
]


@dataclass(frozen=True)
class Tile:
    """Spatial tile identity shared across crawler modules."""

    tile_id: str
    utm_epsg: int
    lat_floor: int
    lon_floor: int
    tile_size_degrees: float = 1.0


@dataclass(frozen=True)
class Chunk:
    """One Drive export unit keyed by tile, crawl name, and batch."""

    chunk_id: str
    tile: Tile
    crawl_name: str
    batch_idx: int
    retry_count: int
    num_points: int
    points_df: Any

    @property
    def file_name_prefix(self) -> str:
        return f"{self.chunk_id}_r{self.retry_count}"

    @property
    def task_description(self) -> str:
        return self.file_name_prefix

    @property
    def drive_filename(self) -> str:
        return f"{self.file_name_prefix}.csv"

    @property
    def tile_id(self) -> str:
        return self.tile.tile_id

    @property
    def utm_epsg(self) -> int:
        return self.tile.utm_epsg


@dataclass(frozen=True)
class SubmittedTask:
    """Identifiers returned after a Drive export is submitted."""

    chunk_id: str
    task_id: str
    operation_name: str
    task_description: str
    drive_folder: str
    drive_filename: str
    destination_uri: str
    retry_count: int


@dataclass(frozen=True)
class ProgressEvent:
    """One append-only progress row for the crawler event log."""

    chunk_id: str
    tile_id: str
    utm_epsg: int
    crawl_name: str
    batch_idx: int
    num_points: int
    task_description: str
    task_id: str | None
    operation_name: str | None
    drive_folder: str
    drive_filename: str
    destination_uri: str
    status: TaskStatus
    retry_count: int
    submitted_at: str | None
    last_polled_at: str | None
    next_retry_at: str | None
    error_message: str | None
    partition_version: str
    event_timestamp: str


__all__ = [
    "Chunk",
    "ProgressEvent",
    "SubmittedTask",
    "TaskStatus",
    "Tile",
]
