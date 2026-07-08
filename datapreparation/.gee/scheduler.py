# 用途：
#   负责 GEEcrawler 的单进程调度主循环：提交 chunk、轮询任务状态、失败重试、启动时对账。
# 流程：
#   1. 初始化 Earth Engine，清洗内存输入并构造 chunk 列表。
#   2. 从 progress CSV 恢复最新状态，并校验 partition_version。
#   3. 输出当前 chunk 总数、已完成数、剩余数的人类可读日志。
#   4. 每轮先对账与轮询，再按并发槽位提交待处理 chunk。
#   5. 记录 chunk 提交和 SUCCEEDED 进度日志。
#   6. 所有当前 chunk 与 orphan in-flight 任务处理完后输出摘要日志。
# 参考文档：
#   1. docs/dev/datapreparation_step6.md 中的调度主循环、重试预算和 orphan task 对账设计
#   2. Python logging / time 标准库
# 输入目录与命名：
#   1. input_df 由 RunConfig 提供；progress CSV 由 progress.py 维护。
# 输出目录与命名：
#   1. 本地 progress CSV 追加事件；GEE Drive 导出由 exporter.py 提交。
#   2. Step6 普通日志记录关键运行摘要和 chunk 进度。
# 用户可配置参数：
#   1. max_concurrent_tasks、poll_interval_seconds、submit_sleep_seconds、retry_budget。
#   2. poll_transient_retry_limit、poll_transient_backoff_seconds、operations_list_limit。
# 重要说明：
#   1. 本模块保持单线程调度，不直接调用 ee.batch.Export.table.toDrive。
#   2. orphan chunk 只轮询不重提，避免重复提交历史 in-flight 任务。

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import logging
import time
from typing import Any

from .client import initialize_ee
from .exporter import submit_drive_export
from .input import clean_input_points
from .models import Chunk, ProgressEvent
from .partition import build_chunks
from .progress import ProgressStore, is_terminal, should_retry
from .task_api import (
    DEFAULT_OPERATIONS_LIST_LIMIT,
    _is_transient_operation_error,
    get_operation,
    list_operations,
    translate_operation_status,
)

LOGGER = logging.getLogger(__name__)
DEFAULT_POLL_TRANSIENT_RETRY_LIMIT = 10
DEFAULT_POLL_TRANSIENT_BACKOFF_SECONDS = 5.0
MAX_RETRY_BACKOFF_SECONDS = 600
IN_FLIGHT_STATUSES = frozenset({"SUBMITTED", "RUNNING"})
TERMINAL_PROGRESS_STATUSES = frozenset(
    {"SUCCEEDED", "CANCELLED", "PERMANENT_FAILED"}
)
SUMMARY_STATUSES = (
    "NEW",
    "SUBMITTED",
    "RUNNING",
    "SUCCEEDED",
    "FAILED",
    "CANCELLED",
    "PERMANENT_FAILED",
)
TRANSIENT_ERROR_STATE_ATTR = "_step6_transient_operation_failures"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _utc_now() -> datetime:
    return datetime.fromisoformat(_utc_now_iso())


def _event_kwargs_for_chunk(
    chunk: Chunk, config: Any, *, retry_count: int
) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "tile_id": chunk.tile_id,
        "utm_epsg": chunk.utm_epsg,
        "batch_idx": chunk.batch_idx,
        "num_points": chunk.num_points,
        "task_description": chunk.task_description,
        "task_id": "",
        "operation_name": "",
        "drive_folder": getattr(config, "drive_folder", ""),
        "drive_filename": chunk.drive_filename,
        "destination_uri": "",
        "status": "NEW",
        "retry_count": retry_count,
        "submitted_at": "",
        "last_polled_at": "",
        "next_retry_at": "",
        "error_message": "",
        "partition_version": getattr(config, "partition_version", ""),
        "event_timestamp": _utc_now_iso(),
    }


def _event_kwargs_from_event(
    event: ProgressEvent,
    *,
    status: str,
    retry_count: int | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    payload = {
        "chunk_id": event.chunk_id,
        "tile_id": event.tile_id,
        "utm_epsg": event.utm_epsg,
        "batch_idx": event.batch_idx,
        "num_points": event.num_points,
        "task_description": event.task_description,
        "task_id": event.task_id,
        "operation_name": event.operation_name,
        "drive_folder": event.drive_folder,
        "drive_filename": event.drive_filename,
        "destination_uri": event.destination_uri,
        "status": status,
        "retry_count": event.retry_count if retry_count is None else retry_count,
        "submitted_at": event.submitted_at,
        "last_polled_at": event.last_polled_at,
        "next_retry_at": event.next_retry_at,
        "error_message": event.error_message,
        "partition_version": event.partition_version,
        "event_timestamp": _utc_now_iso(),
    }
    payload.update(overrides)
    return payload


def _event_log_context(event: ProgressEvent) -> tuple[Any, ...]:
    return (
        event.chunk_id,
        event.tile_id,
        event.num_points,
        event.retry_count,
        event.operation_name or "",
    )


def _chunk_log_context(
    chunk: Chunk, *, retry_count: int, operation_name: str = ""
) -> tuple[Any, ...]:
    return (
        chunk.chunk_id,
        chunk.tile_id,
        chunk.num_points,
        retry_count,
        operation_name,
    )


def _latest_counts_for_chunks(
    *, progress: ProgressStore, chunks: Sequence[Chunk]
) -> tuple[dict[str, ProgressEvent], Counter[str]]:
    """Return latest current-chunk events and their status counts."""

    latest = progress.latest_by_chunk(chunks)
    return latest, Counter(event.status for event in latest.values())


def _completed_chunk_count(counts: Counter[str]) -> int:
    """Count current chunks that already reached terminal statuses."""

    return sum(counts.get(status, 0) for status in TERMINAL_PROGRESS_STATUSES)


def _log_chunk_plan(*, progress: ProgressStore, chunks: Sequence[Chunk]) -> None:
    """Log total, completed, and remaining current chunks."""

    _, counts = _latest_counts_for_chunks(progress=progress, chunks=chunks)
    total_chunks = len(chunks)
    completed_chunks = _completed_chunk_count(counts)
    LOGGER.info(
        "phase=chunk_plan total_chunks=%s completed_chunks=%s remaining_chunks=%s",
        total_chunks,
        completed_chunks,
        total_chunks - completed_chunks,
    )


def _log_succeeded_chunk(event: ProgressEvent) -> None:
    """Log a compact human-readable SUCCEEDED chunk line."""

    LOGGER.info(
        "status=SUCCEEDED chunk_id=%s num_points=%s attempt=%s",
        event.chunk_id,
        event.num_points,
        event.retry_count + 1,
    )


def _operation_description(operation: Mapping[str, Any]) -> str:
    metadata = operation.get("metadata")
    if isinstance(metadata, Mapping):
        for key in ("description", "taskDescription"):
            value = metadata.get(key)
            if value:
                return str(value)

    for key in ("description", "taskDescription"):
        value = operation.get(key)
        if value:
            return str(value)
    return ""


def _operation_task_id(operation: Mapping[str, Any]) -> str:
    for key in ("task_id", "taskId", "id"):
        value = operation.get(key)
        if value:
            return str(value)
    return ""


def _operations_list_limit(config: Any) -> int:
    return int(getattr(config, "operations_list_limit", DEFAULT_OPERATIONS_LIST_LIMIT))


def _poll_transient_retry_limit(config: Any) -> int:
    return int(
        getattr(
            config, "poll_transient_retry_limit", DEFAULT_POLL_TRANSIENT_RETRY_LIMIT
        )
    )


def _poll_transient_backoff_seconds(config: Any) -> float:
    return float(
        getattr(
            config,
            "poll_transient_backoff_seconds",
            DEFAULT_POLL_TRANSIENT_BACKOFF_SECONDS,
        )
    )


def _transient_error_counts(progress: Any) -> dict[str, int]:
    counts = getattr(progress, TRANSIENT_ERROR_STATE_ATTR, None)
    if not isinstance(counts, dict):
        counts = {}
        setattr(progress, TRANSIENT_ERROR_STATE_ATTR, counts)
    return counts


def _clear_transient_error_count(progress: Any, chunk_id: str) -> None:
    _transient_error_counts(progress).pop(chunk_id, None)


def _handle_transient_operation_error(
    *,
    progress: ProgressStore,
    event: ProgressEvent,
    config: Any,
    phase: str,
    source_status: str,
    exc: Exception,
) -> bool:
    if not _is_transient_operation_error(exc):
        return False

    counts = _transient_error_counts(progress)
    attempts = counts.get(event.chunk_id, 0) + 1
    counts[event.chunk_id] = attempts
    retry_limit = _poll_transient_retry_limit(config)
    if attempts > retry_limit:
        _clear_transient_error_count(progress, event.chunk_id)
        progress.append_event(
            **_event_kwargs_from_event(
                event,
                status="FAILED",
                last_polled_at=_utc_now_iso(),
                next_retry_at="",
                error_message=f"poll exceeded transient retry budget: {exc}",
            )
        )
        return True

    LOGGER.warning(
        "phase=%s chunk_id=%s tile_id=%s num_points=%s retry_count=%s "
        "operation_name=%s from_status=%s attempts=%s error=%s",
        phase,
        *_event_log_context(event),
        source_status,
        attempts,
        exc,
    )
    time.sleep(_poll_transient_backoff_seconds(config))
    return True


def _operation_lookups(
    events: Sequence[ProgressEvent],
    *,
    config: Any,
) -> tuple[dict[str, Mapping[str, Any]], dict[str, Mapping[str, Any]], set[str]]:
    unresolved = [event for event in events if not event.operation_name]
    if not unresolved:
        return {}, {}, set()

    operations = list_operations(limit=_operations_list_limit(config))
    operations_by_task_id: dict[str, Mapping[str, Any]] = {}
    operations_by_description: dict[str, Mapping[str, Any]] = {}
    duplicate_descriptions: set[str] = set()

    for operation in operations:
        task_id = _operation_task_id(operation)
        if task_id:
            operations_by_task_id[task_id] = operation

        description = _operation_description(operation)
        if not description:
            continue
        if description in operations_by_description:
            duplicate_descriptions.add(description)
            continue
        operations_by_description[description] = operation

    for description in duplicate_descriptions:
        operations_by_description.pop(description, None)
    return operations_by_task_id, operations_by_description, duplicate_descriptions


def _operation_lookups_or_retry_transient(
    events: Sequence[ProgressEvent],
    *,
    progress: ProgressStore,
    config: Any,
    phase: str,
) -> tuple[dict[str, Mapping[str, Any]], dict[str, Mapping[str, Any]], set[str]] | None:
    try:
        return _operation_lookups(events, config=config)
    except Exception as exc:
        handled_transient = False
        for event in (event for event in events if not event.operation_name):
            handled_transient = (
                _handle_transient_operation_error(
                    progress=progress,
                    event=event,
                    config=config,
                    phase=phase,
                    source_status=event.status,
                    exc=exc,
                )
                or handled_transient
            )
        if handled_transient:
            return None
        raise


def _operation_for_event(
    event: ProgressEvent,
    operation_lookups: tuple[
        dict[str, Mapping[str, Any]], dict[str, Mapping[str, Any]], set[str]
    ],
) -> tuple[Mapping[str, Any] | None, str]:
    operations_by_task_id, operations_by_description, duplicate_descriptions = (
        operation_lookups
    )
    task_id = str(event.task_id or "").strip()
    if task_id and task_id in operations_by_task_id:
        return operations_by_task_id[task_id], ""
    if event.task_description in duplicate_descriptions:
        return None, "ambiguous"
    operation = operations_by_description.get(event.task_description)
    if operation is None:
        return None, "missing"
    return operation, ""


def _log_unresolved_operation(
    *,
    event: ProgressEvent,
    phase: str,
    lookup_result: str,
) -> None:
    reason = (
        f"operation_description_ambiguous_during_{phase}"
        if lookup_result == "ambiguous"
        else f"operation_not_found_during_{phase}"
    )
    LOGGER.warning(
        "phase=%s_operation_missing chunk_id=%s tile_id=%s num_points=%s "
        "retry_count=%s operation_name=%s task_description=%s from_status=%s to_status=%s reason=%s",
        phase,
        *_event_log_context(event),
        event.task_description,
        event.status,
        event.status,
        reason,
    )


def _latest_by_chunk_ids(
    progress: ProgressStore, chunk_ids: set[str]
) -> dict[str, ProgressEvent]:
    if hasattr(progress, "latest_by_chunk_ids"):
        return progress.latest_by_chunk_ids(chunk_ids)
    return progress.latest_by_chunk(tuple(chunk_ids))


def _in_flight_chunk_ids(progress: ProgressStore) -> set[str]:
    if hasattr(progress, "in_flight_chunk_ids"):
        return progress.in_flight_chunk_ids()

    latest_by_chunk: dict[str, ProgressEvent] = {}
    for event in progress.events:
        latest_by_chunk[event.chunk_id] = event
    return {
        chunk_id
        for chunk_id, event in latest_by_chunk.items()
        if event.status in IN_FLIGHT_STATUSES
    }


def _required_chunk_ids(
    chunks: Sequence[Chunk], orphan_chunk_ids: set[str] | None = None
) -> set[str]:
    chunk_ids = {chunk.chunk_id for chunk in chunks}
    if orphan_chunk_ids:
        chunk_ids.update(orphan_chunk_ids)
    return chunk_ids


def _refresh_orphan_chunk_ids(
    *,
    orphan_chunk_ids: set[str],
    latest: Mapping[str, ProgressEvent],
) -> set[str]:
    return {
        chunk_id
        for chunk_id in orphan_chunk_ids
        if latest.get(chunk_id) is not None
        and latest[chunk_id].status in IN_FLIGHT_STATUSES
    }


def finalize_failed_orphan_chunks(
    *,
    progress: ProgressStore,
    orphan_chunk_ids: set[str],
    latest: Mapping[str, ProgressEvent],
) -> None:
    """Mark failed orphan tasks permanent because they are not resubmitted."""

    for chunk_id in orphan_chunk_ids:
        event = latest.get(chunk_id)
        if event is None or event.status != "FAILED":
            continue
        progress.append_event(
            **_event_kwargs_from_event(
                event,
                status="PERMANENT_FAILED",
                last_polled_at=_utc_now_iso(),
            )
        )


def _retry_is_ready(event: ProgressEvent) -> bool:
    next_retry_at = str(event.next_retry_at or "").strip()
    if not next_retry_at:
        return True
    return datetime.fromisoformat(next_retry_at) <= _utc_now()


def _next_retry_at(event: ProgressEvent, config: Any) -> str:
    next_retry_count = event.retry_count + 1
    backoff_seconds = min(
        getattr(config, "submit_sleep_seconds", 0) * (2**next_retry_count),
        MAX_RETRY_BACKOFF_SECONDS,
    )
    return (_utc_now() + timedelta(seconds=backoff_seconds)).isoformat(
        timespec="seconds"
    )


def run_scheduler(config: Any) -> None:
    """Run the single-threaded crawler scheduler."""

    LOGGER.info(
        "phase=scheduler_init partition_version=%s max_concurrent_tasks=%s retry_budget=%s progress_log_path=%s",
        getattr(config, "partition_version", ""),
        getattr(config, "max_concurrent_tasks", ""),
        getattr(config, "retry_budget", ""),
        getattr(config, "progress_log_path", ""),
    )
    initialize_ee(config)
    progress = ProgressStore.load(config.progress_log_path)
    progress.assert_partition_version_consistent(config.partition_version)

    points_df = clean_input_points(config.input_df, config)
    if points_df.empty:
        LOGGER.warning("phase=input_empty_after_cleaning total_rows=0")
    chunks = build_chunks(points_df=points_df, config=config)
    current_chunk_ids = {chunk.chunk_id for chunk in chunks}

    startup_in_flight_chunk_ids = _in_flight_chunk_ids(progress)
    reconcile_in_flight_tasks(progress=progress, config=config)
    orphan_chunk_ids = (
        startup_in_flight_chunk_ids | _in_flight_chunk_ids(progress)
    ) - current_chunk_ids
    _log_chunk_plan(progress=progress, chunks=chunks)

    while True:
        latest = _latest_by_chunk_ids(
            progress, _required_chunk_ids(chunks, orphan_chunk_ids)
        )
        finalize_failed_orphan_chunks(
            progress=progress,
            orphan_chunk_ids=orphan_chunk_ids,
            latest=latest,
        )
        latest = _latest_by_chunk_ids(
            progress, _required_chunk_ids(chunks, orphan_chunk_ids)
        )
        orphan_chunk_ids = _refresh_orphan_chunk_ids(
            orphan_chunk_ids=orphan_chunk_ids, latest=latest
        )
        if all_chunks_terminal(
            chunks=chunks, orphan_chunk_ids=orphan_chunk_ids, latest=latest
        ):
            break

        poll_in_flight_chunks(progress=progress, latest=latest, config=config)
        latest = _latest_by_chunk_ids(
            progress, _required_chunk_ids(chunks, orphan_chunk_ids)
        )
        finalize_failed_orphan_chunks(
            progress=progress,
            orphan_chunk_ids=orphan_chunk_ids,
            latest=latest,
        )
        latest = _latest_by_chunk_ids(
            progress, _required_chunk_ids(chunks, orphan_chunk_ids)
        )
        orphan_chunk_ids = _refresh_orphan_chunk_ids(
            orphan_chunk_ids=orphan_chunk_ids, latest=latest
        )

        current_latest = {
            chunk_id: event
            for chunk_id, event in latest.items()
            if chunk_id in current_chunk_ids
        }
        reschedule_failed_chunks(
            progress=progress, latest=current_latest, config=config
        )
        latest = _latest_by_chunk_ids(
            progress, _required_chunk_ids(chunks, orphan_chunk_ids)
        )
        submit_pending_chunks(
            progress=progress, chunks=chunks, latest=latest, config=config
        )

        latest = _latest_by_chunk_ids(
            progress, _required_chunk_ids(chunks, orphan_chunk_ids)
        )
        orphan_chunk_ids = _refresh_orphan_chunk_ids(
            orphan_chunk_ids=orphan_chunk_ids, latest=latest
        )
        if not all_chunks_terminal(
            chunks=chunks, orphan_chunk_ids=orphan_chunk_ids, latest=latest
        ):
            time.sleep(config.poll_interval_seconds)

    log_summary(progress=progress, chunks=chunks)


def reconcile_in_flight_tasks(*, progress: ProgressStore, config: Any) -> None:
    """Backfill or update in-flight tasks from existing progress rows."""

    latest_by_chunk: dict[str, ProgressEvent] = {}
    for event in progress.events:
        latest_by_chunk[event.chunk_id] = event
    in_flight = [
        event
        for event in latest_by_chunk.values()
        if event.status in IN_FLIGHT_STATUSES
    ]
    if not in_flight:
        return

    operation_lookups = _operation_lookups_or_retry_transient(
        in_flight,
        progress=progress,
        config=config,
        phase="reconcile_list_transient_error",
    )
    if operation_lookups is None:
        return

    for event in in_flight:
        if event.operation_name:
            try:
                operation = get_operation(event.operation_name)
                status, error_message = translate_operation_status(operation)
            except Exception as exc:
                if _handle_transient_operation_error(
                    progress=progress,
                    event=event,
                    config=config,
                    phase="reconcile_transient_error",
                    source_status=event.status,
                    exc=exc,
                ):
                    continue
                status = "FAILED"
                error_message = str(exc)
            else:
                _clear_transient_error_count(progress, event.chunk_id)

            if status != event.status or error_message != event.error_message:
                appended_event = progress.append_event(
                    **_event_kwargs_from_event(
                        event,
                        status=status,
                        last_polled_at=_utc_now_iso(),
                        error_message=error_message,
                    )
                )
                if appended_event.status == "SUCCEEDED":
                    _log_succeeded_chunk(appended_event)
            continue

        matched_operation, lookup_result = _operation_for_event(
            event, operation_lookups
        )
        if matched_operation is None:
            _log_unresolved_operation(
                event=event, phase="reconcile", lookup_result=lookup_result
            )
            continue

        status, error_message = translate_operation_status(matched_operation)
        appended_event = progress.append_event(
            **_event_kwargs_from_event(
                event,
                status=status,
                task_id=_operation_task_id(matched_operation) or event.task_id,
                operation_name=str(matched_operation.get("name", "")),
                last_polled_at=_utc_now_iso(),
                error_message=error_message,
            )
        )
        if appended_event.status == "SUCCEEDED":
            _log_succeeded_chunk(appended_event)


def poll_in_flight_chunks(
    *,
    progress: ProgressStore,
    latest: Mapping[str, ProgressEvent],
    config: Any,
) -> None:
    """Poll SUBMITTED/RUNNING chunks and append status transitions."""

    in_flight = [
        event for event in latest.values() if event.status in IN_FLIGHT_STATUSES
    ]
    operation_lookups = _operation_lookups_or_retry_transient(
        in_flight,
        progress=progress,
        config=config,
        phase="poll_list_transient_error",
    )
    if operation_lookups is None:
        return

    for event in in_flight:
        if not event.operation_name:
            operation, lookup_result = _operation_for_event(event, operation_lookups)
            if operation is None:
                _log_unresolved_operation(
                    event=event, phase="poll", lookup_result=lookup_result
                )
                continue
            status, error_message = translate_operation_status(operation)
            task_id = _operation_task_id(operation) or event.task_id
            operation_name = str(operation.get("name", ""))
        else:
            try:
                operation = get_operation(event.operation_name)
                status, error_message = translate_operation_status(operation)
            except Exception as exc:
                if _handle_transient_operation_error(
                    progress=progress,
                    event=event,
                    config=config,
                    phase="poll_transient_error",
                    source_status=event.status,
                    exc=exc,
                ):
                    continue
                status = "FAILED"
                error_message = str(exc)
            else:
                _clear_transient_error_count(progress, event.chunk_id)
            task_id = event.task_id
            operation_name = event.operation_name

        if (
            status != event.status
            or error_message != event.error_message
            or task_id != event.task_id
            or operation_name != event.operation_name
        ):
            appended_event = progress.append_event(
                **_event_kwargs_from_event(
                    event,
                    status=status,
                    task_id=task_id,
                    operation_name=operation_name,
                    last_polled_at=_utc_now_iso(),
                    error_message=error_message,
                )
            )
            if appended_event.status == "SUCCEEDED":
                _log_succeeded_chunk(appended_event)


def reschedule_failed_chunks(
    *,
    progress: ProgressStore,
    latest: Mapping[str, ProgressEvent],
    config: Any,
) -> None:
    """Move retryable FAILED chunks back to NEW or mark permanent failure."""

    for event in latest.values():
        if event.status != "FAILED":
            continue
        if should_retry(event, config):
            progress.append_event(
                **_event_kwargs_from_event(
                    event,
                    status="NEW",
                    retry_count=event.retry_count + 1,
                    task_id="",
                    operation_name="",
                    drive_filename="",
                    destination_uri="",
                    last_polled_at="",
                    next_retry_at=_next_retry_at(event, config),
                    error_message="",
                )
            )
            continue

        progress.append_event(
            **_event_kwargs_from_event(
                event,
                status="PERMANENT_FAILED",
                last_polled_at=_utc_now_iso(),
            )
        )


def submit_pending_chunks(
    *,
    progress: ProgressStore,
    chunks: Sequence[Chunk],
    latest: dict[str, ProgressEvent],
    config: Any,
) -> None:
    """Submit NEW chunks until the concurrency window is full."""

    active_count = sum(
        1 for event in latest.values() if event.status in IN_FLIGHT_STATUSES
    )
    remaining_slots = max(0, config.max_concurrent_tasks - active_count)
    if remaining_slots == 0:
        return

    for chunk in chunks:
        current_event = latest.get(chunk.chunk_id)
        if current_event is not None and current_event.status != "NEW":
            continue
        if current_event is not None and not _retry_is_ready(current_event):
            continue

        retry_count = current_event.retry_count if current_event is not None else 0
        export_chunk = replace(chunk, retry_count=retry_count)
        try:
            submitted_task = submit_drive_export(chunk=export_chunk, config=config)
        except Exception as exc:
            failed_kwargs = (
                _event_kwargs_from_event(
                    current_event,
                    status="FAILED",
                    last_polled_at=_utc_now_iso(),
                    next_retry_at="",
                    error_message=str(exc),
                )
                if current_event is not None
                else {
                    **_event_kwargs_for_chunk(chunk, config, retry_count=retry_count),
                    "status": "FAILED",
                    "last_polled_at": _utc_now_iso(),
                    "error_message": str(exc),
                }
            )
            progress.append_event(**failed_kwargs)
            latest[chunk.chunk_id] = progress.events[-1]
            continue

        submitted_at = _utc_now_iso()
        submitted_event = progress.append_event(
            chunk_id=chunk.chunk_id,
            tile_id=chunk.tile_id,
            utm_epsg=chunk.utm_epsg,
            batch_idx=chunk.batch_idx,
            num_points=chunk.num_points,
            task_description=submitted_task.task_description,
            task_id=submitted_task.task_id,
            operation_name=submitted_task.operation_name,
            drive_folder=config.drive_folder,
            drive_filename=submitted_task.drive_filename,
            destination_uri=submitted_task.destination_uri,
            status="SUBMITTED",
            retry_count=retry_count,
            submitted_at=submitted_at,
            last_polled_at="",
            next_retry_at="",
            error_message="",
            partition_version=config.partition_version,
            event_timestamp=submitted_at,
        )
        LOGGER.info(
            "phase=chunk_submitted chunk_id=%s num_points=%s attempt=%s",
            chunk.chunk_id,
            chunk.num_points,
            retry_count + 1,
        )
        latest[chunk.chunk_id] = submitted_event
        remaining_slots -= 1
        if remaining_slots == 0:
            break
        time.sleep(config.submit_sleep_seconds)


def all_chunks_terminal(
    *,
    chunks: Sequence[Chunk],
    latest: Mapping[str, ProgressEvent],
    orphan_chunk_ids: set[str] | None = None,
) -> bool:
    """Return whether all current and orphan chunks have terminal statuses."""

    for chunk_id in _required_chunk_ids(chunks, orphan_chunk_ids):
        event = latest.get(chunk_id)
        if event is None or not is_terminal(event.status):
            return False
    return True


def log_summary(*, progress: ProgressStore, chunks: Sequence[Chunk]) -> None:
    """Log a latest-status summary for current chunks."""

    _, counts = _latest_counts_for_chunks(progress=progress, chunks=chunks)
    total_chunks = len(chunks)
    completed_chunks = _completed_chunk_count(counts)
    parts = [
        f"total_chunks={total_chunks}",
        f"completed_chunks={completed_chunks}",
        f"remaining_chunks={total_chunks - completed_chunks}",
    ]
    for status in SUMMARY_STATUSES:
        parts.append(f"{status}={counts.get(status, 0)}")
    LOGGER.info("phase=scheduler_summary %s", " ".join(parts))


__all__ = [
    "all_chunks_terminal",
    "finalize_failed_orphan_chunks",
    "log_summary",
    "poll_in_flight_chunks",
    "reconcile_in_flight_tasks",
    "reschedule_failed_chunks",
    "run_scheduler",
    "submit_pending_chunks",
]
