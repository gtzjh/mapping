# 用途：
#   管理 GEEcrawler 的 append-only progress CSV 事件日志，并提供最新状态查询与重试判断。
# 流程：
#   1. 从 progress CSV 读取历史事件并解析为 ProgressEvent。
#   2. 调度器每次状态切换时只追加新行，不回写旧记录。
#   3. 运行时按 chunk_id 取最后一条事件，作为当前调度状态。
# 参考文档：
#   1. step6_readme.md 中的进度表 schema 与状态机设计
#   2. Python csv / dataclasses / pathlib 标准库
# 输入目录与命名：
#   1. 本地 progress CSV；默认文件名由 step6_fetch_GEE.py 控制。
# 输出目录与命名：
#   1. 同一个 progress CSV；每次状态变化追加一行事件。
# 用户可配置参数：
#   1. progress_log_path、partition_version、retry_budget 由 RunConfig 提供。
# 重要说明：
#   1. 本模块只维护事件日志和状态判断，不负责提交 GEE 任务或轮询网络接口。
#   2. partition_version 缺失或不一致时直接报错，并提示删除 progress.csv 后重跑。

from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Any

from .models import ProgressEvent, TaskStatus

LOGGER = logging.getLogger(__name__)
MAX_SKIPPED_BAD_ROWS = 50

PROGRESS_COLUMNS = (
    "chunk_id",
    "tile_id",
    "utm_epsg",
    "crawl_name",
    "batch_idx",
    "num_points",
    "task_description",
    "task_id",
    "operation_name",
    "drive_folder",
    "drive_filename",
    "destination_uri",
    "status",
    "retry_count",
    "next_retry_at",
    "submitted_at",
    "last_polled_at",
    "error_message",
    "partition_version",
    "event_timestamp",
)

TERMINAL_STATUSES = frozenset({"SUCCEEDED", "CANCELLED", "PERMANENT_FAILED"})
VALID_STATUSES = frozenset(
    {
        "NEW",
        "SUBMITTED",
        "RUNNING",
        "SUCCEEDED",
        "FAILED",
        "CANCELLED",
        "PERMANENT_FAILED",
    }
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _coerce_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def _coerce_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or value in ("", None):
        raise ValueError(f"{field_name} 必须是整数: {value!r}")
    return int(value)


def _build_event_payload(**kwargs: Any) -> dict[str, Any]:
    payload = {column: kwargs.get(column, "") for column in PROGRESS_COLUMNS}
    payload["utm_epsg"] = _coerce_int(payload["utm_epsg"], "utm_epsg")
    payload["batch_idx"] = _coerce_int(payload["batch_idx"], "batch_idx")
    payload["num_points"] = _coerce_int(payload["num_points"], "num_points")
    payload["retry_count"] = _coerce_int(payload["retry_count"], "retry_count")
    payload["event_timestamp"] = (
        _coerce_text(payload["event_timestamp"]) or _utc_now_iso()
    )

    for field_name in PROGRESS_COLUMNS:
        if field_name in {"utm_epsg", "batch_idx", "num_points", "retry_count"}:
            continue
        payload[field_name] = _coerce_text(payload[field_name])

    if not payload["chunk_id"]:
        raise ValueError("chunk_id 不能为空")
    if payload["status"] not in VALID_STATUSES:
        raise ValueError(f"未知状态: {payload['status']!r}")
    return payload


def _event_from_row(row: dict[str, str]) -> ProgressEvent:
    return ProgressEvent(**_build_event_payload(**row))


class ProgressStore:
    """Append-only progress CSV reader and writer."""

    def __init__(self, path: Path, events: list[ProgressEvent] | None = None) -> None:
        self.path = Path(path)
        self.events = list(events or [])

    @classmethod
    def load(cls, path: Path, *, strict: bool = False) -> ProgressStore:
        progress_path = Path(path)
        if not progress_path.exists() or progress_path.stat().st_size == 0:
            LOGGER.debug("phase=progress_load path=%s event_count=0", progress_path)
            return cls(progress_path, [])

        events: list[ProgressEvent] = []
        bad_row_count = 0
        with progress_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for line_number, row in enumerate(reader, start=2):
                try:
                    events.append(_event_from_row(row))
                except (TypeError, ValueError) as exc:
                    message = f"Malformed progress row at line {line_number}: {exc}"
                    if strict:
                        raise ValueError(message) from exc

                    bad_row_count += 1
                    LOGGER.warning(
                        "phase=progress_load_skip_bad_row path=%s line_number=%s bad_row_count=%s error=%s",
                        progress_path,
                        line_number,
                        bad_row_count,
                        exc,
                    )
                    if bad_row_count > MAX_SKIPPED_BAD_ROWS:
                        raise ValueError(
                            "Encountered more than "
                            f"{MAX_SKIPPED_BAD_ROWS} malformed progress rows while loading "
                            f"{progress_path}; delete progress.csv and rerun."
                        ) from exc
        LOGGER.debug(
            "phase=progress_load path=%s event_count=%s skipped_bad_rows=%s",
            progress_path,
            len(events),
            bad_row_count,
        )
        return cls(progress_path, events)

    def append_event(
        self, event: ProgressEvent | None = None, **kwargs: Any
    ) -> ProgressEvent:
        progress_event = event or ProgressEvent(**_build_event_payload(**kwargs))
        self.path.parent.mkdir(parents=True, exist_ok=True)

        file_exists = self.path.exists() and self.path.stat().st_size > 0
        with self.path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=PROGRESS_COLUMNS)
            if not file_exists:
                writer.writeheader()
            writer.writerow(asdict(progress_event))

        self.events.append(progress_event)
        return progress_event

    def latest_by_chunk(
        self, chunks: list[Any] | tuple[Any, ...] | Any
    ) -> dict[str, ProgressEvent]:
        chunk_ids = {getattr(chunk, "chunk_id", chunk) for chunk in chunks}
        latest: dict[str, ProgressEvent] = {}
        for event in self.events:
            if event.chunk_id in chunk_ids:
                latest[event.chunk_id] = event
        return latest

    def latest_by_chunk_ids(
        self, chunk_ids: set[str] | list[str] | tuple[str, ...]
    ) -> dict[str, ProgressEvent]:
        return self.latest_by_chunk(tuple(chunk_ids))

    def in_flight_chunk_ids(self) -> set[str]:
        latest: dict[str, ProgressEvent] = {}
        for event in self.events:
            latest[event.chunk_id] = event
        return {
            chunk_id
            for chunk_id, event in latest.items()
            if event.status in {"SUBMITTED", "RUNNING"}
        }

    def assert_partition_version_consistent(self, partition_version: str) -> None:
        for event in self.events:
            if not event.partition_version:
                raise ValueError(
                    "progress partition_version is missing; delete progress.csv and rerun. "
                    f"expected={partition_version!r}"
                )
            if event.partition_version != partition_version:
                raise ValueError(
                    "progress partition_version mismatch; delete progress.csv and rerun. "
                    f"actual={event.partition_version!r} expected={partition_version!r}"
                )


def is_terminal(status: TaskStatus) -> bool:
    """Return whether a chunk status is terminal."""

    return status in TERMINAL_STATUSES


def should_retry(event: ProgressEvent, config: Any) -> bool:
    """Return whether a failed event remains within retry budget."""

    return event.status == "FAILED" and event.retry_count < getattr(
        config, "retry_budget"
    )


__all__ = [
    "PROGRESS_COLUMNS",
    "ProgressStore",
    "is_terminal",
    "should_retry",
]
