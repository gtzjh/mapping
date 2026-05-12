# 用途：
#   负责 Step6 的单进程调度主循环：提交 chunk、轮询任务状态、失败重试、启动时对账。
# 流程：
#   1. 读取本地输入并构造 chunk 列表。
#   2. 从 progress CSV 恢复最新状态，并校验 partition_version。
#   3. 每轮先对账与轮询，再按并发槽位提交待处理 chunk。
#   4. 所有 chunk 到达终态后输出摘要日志。
# 参考文档：
#   1. step6_new.md 中的调度主循环、重试预算和 orphan task 对账设计
#   2. Python logging / time 标准库
# 输入目录与命名：
#   1. 本地 parquet 输入由 input.py 读取；progress CSV 由 progress.py 维护
# 输出目录与命名：
#   1. 本地 progress CSV 追加事件；GEE Drive 导出由 exporter.py 提交
# 用户可配置参数：
#   1. max_concurrent_tasks、poll_interval_seconds、submit_sleep_seconds、retry_budget
#   2. drive_folder、progress_log_path、source_names、partition_version
# 重要说明：
#   1. 本模块保持单线程调度，不直接调用 ee.batch.Export.table.toDrive。
#   2. 模块之间通过显式函数接口协作，运行配置全部来自 RunConfig。

from __future__ import annotations

import logging
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from .client import initialize_ee
from .exporter import submit_drive_export
from .input import read_input_points
from .operations import get_operation, list_operations, translate_operation_status
from .partition import build_chunks
from .progress import ProgressStore, is_terminal, should_retry

LOGGER = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _event_kwargs_for_chunk(chunk: Any, config: Any, *, retry_count: int) -> dict[str, Any]:
    task_description = getattr(chunk, "task_description", chunk.chunk_id)
    file_name_prefix = getattr(chunk, "file_name_prefix", task_description)
    return {
        "chunk_id": chunk.chunk_id,
        "tile_id": getattr(chunk, "tile_id", ""),
        "utm_epsg": getattr(chunk, "utm_epsg", 0),
        "year": getattr(chunk, "year", 0),
        "source_name": getattr(chunk, "source_name", ""),
        "batch_idx": getattr(chunk, "batch_idx", 0),
        "num_points": getattr(chunk, "num_points", 0),
        "task_description": task_description,
        "task_id": "",
        "operation_name": "",
        "drive_folder": getattr(config, "drive_folder", ""),
        "drive_filename": f"{file_name_prefix}.csv",
        "destination_uri": "",
        "status": "NEW",
        "retry_count": retry_count,
        "submitted_at": "",
        "last_polled_at": "",
        "error_message": "",
        "partition_version": getattr(config, "partition_version", ""),
        "event_timestamp": _utc_now_iso(),
    }


def _event_kwargs_from_event(
    event: Any,
    *,
    status: str,
    retry_count: int | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    payload = {
        "chunk_id": event.chunk_id,
        "tile_id": event.tile_id,
        "utm_epsg": event.utm_epsg,
        "year": event.year,
        "source_name": event.source_name,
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
        "error_message": event.error_message,
        "partition_version": event.partition_version,
        "event_timestamp": _utc_now_iso(),
    }
    payload.update(overrides)
    return payload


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


def _operation_lookups(
    events: Sequence[Any],
) -> tuple[dict[str, Mapping[str, Any]], dict[str, Mapping[str, Any]], set[str]]:
    unresolved = [event for event in events if not event.operation_name]
    if not unresolved:
        return {}, {}, set()

    operations = list_operations(limit=None)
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


def _operation_for_event(
    event: Any,
    operation_lookups: tuple[dict[str, Mapping[str, Any]], dict[str, Mapping[str, Any]], set[str]],
) -> tuple[Mapping[str, Any] | None, str]:
    operations_by_task_id, operations_by_description, duplicate_descriptions = operation_lookups
    task_id = str(event.task_id or "").strip()
    if task_id and task_id in operations_by_task_id:
        return operations_by_task_id[task_id], ""
    if event.task_description in duplicate_descriptions:
        return None, "ambiguous"
    operation = operations_by_description.get(event.task_description)
    if operation is None:
        return None, "missing"
    return operation, ""


def _event_log_context(event: Any) -> tuple[Any, ...]:
    return (
        event.chunk_id,
        event.year,
        event.source_name,
        event.tile_id,
        event.num_points,
        event.retry_count,
        event.operation_name or "",
    )


def _chunk_log_context(
    chunk: Any,
    *,
    retry_count: int,
    operation_name: str = "",
) -> tuple[Any, ...]:
    return (
        chunk.chunk_id,
        getattr(chunk, "year", 0),
        getattr(chunk, "source_name", ""),
        getattr(chunk, "tile_id", ""),
        getattr(chunk, "num_points", 0),
        retry_count,
        operation_name,
    )


def run_scheduler(config: Any) -> None:
    """运行 Step6 单线程调度主循环。"""
    LOGGER.info(
        "phase=scheduler_init partition_version=%s max_concurrent_tasks=%s retry_budget=%s progress_log_path=%s",
        getattr(config, "partition_version", ""),
        getattr(config, "max_concurrent_tasks", ""),
        getattr(config, "retry_budget", ""),
        getattr(config, "progress_log_path", ""),
    )
    initialize_ee(config)

    # 启动时恢复本地进度，并校验本次切块版本没有漂移。
    progress = ProgressStore.load(config.progress_log_path)
    progress.assert_partition_version_consistent(config.partition_version)

    # 本地输入读取与 chunk 切分由专门模块负责。
    points_df = read_input_points(config)
    chunks = build_chunks(
        points_df=points_df,
        source_names=config.source_names,
        config=config,
    )
    LOGGER.info(
        "phase=scheduler_inputs_ready point_rows=%s chunk_count=%s source_count=%s",
        len(points_df),
        len(chunks),
        len(config.source_names),
    )

    reconcile_in_flight_tasks(progress=progress, config=config)

    # 每轮先轮询和对账，再决定是否重试或补足新的提交槽位。
    iteration = 0
    while True:
        iteration += 1
        latest = progress.latest_by_chunk(chunks)
        if all_chunks_terminal(chunks=chunks, latest=latest):
            break

        LOGGER.debug(
            "phase=scheduler_cycle iteration=%s active=%s terminal=%s pending=%s",
            iteration,
            sum(1 for event in latest.values() if event.status in {"SUBMITTED", "RUNNING"}),
            sum(1 for event in latest.values() if is_terminal(event.status)),
            len(chunks) - sum(1 for event in latest.values() if is_terminal(event.status)),
        )
        poll_in_flight_chunks(progress=progress, latest=latest, config=config)
        latest = progress.latest_by_chunk(chunks)
        reschedule_failed_chunks(progress=progress, latest=latest, config=config)
        latest = progress.latest_by_chunk(chunks)
        submit_pending_chunks(progress=progress, chunks=chunks, latest=latest, config=config)

        if not all_chunks_terminal(chunks=chunks, latest=progress.latest_by_chunk(chunks)):
            LOGGER.debug(
                "phase=scheduler_sleep iteration=%s seconds=%s",
                iteration,
                config.poll_interval_seconds,
            )
            time.sleep(config.poll_interval_seconds)

    log_summary(progress=progress, chunks=chunks)


def reconcile_in_flight_tasks(*, progress: ProgressStore, config: Any) -> None:
    """对账启动前的 in-flight 任务，补齐 operation_name 或更新终态。"""
    latest_by_chunk: dict[str, Any] = {}
    for event in progress.events:
        latest_by_chunk[event.chunk_id] = event

    in_flight = [
        event
        for event in latest_by_chunk.values()
        if event.status in {"SUBMITTED", "RUNNING"}
    ]
    LOGGER.info("phase=reconcile_start inflight_count=%s", len(in_flight))
    if not in_flight:
        return

    # 对缺少 operation_name 的旧事件，尝试用 task_description 回查近期 operation。
    operation_lookups = _operation_lookups(in_flight)

    for event in in_flight:
        if event.operation_name:
            try:
                # 已有 operation_name 时，优先直接按 operation 查询真实状态。
                operation = get_operation(event.operation_name)
                status, error_message = translate_operation_status(operation)
                if status != event.status or error_message != event.error_message:
                    LOGGER.info(
                        "phase=status_change source=reconcile chunk_id=%s year=%s source_name=%s tile_id=%s num_points=%s "
                        "retry_count=%s operation_name=%s from_status=%s to_status=%s",
                        *_event_log_context(event),
                        event.status,
                        status,
                    )
                    progress.append_event(
                        **_event_kwargs_from_event(
                            event,
                            status=status,
                            last_polled_at=_utc_now_iso(),
                            error_message=error_message,
                        )
                    )
            except Exception as exc:
                LOGGER.warning(
                    "phase=reconcile_lookup_failed chunk_id=%s year=%s source_name=%s tile_id=%s num_points=%s "
                    "retry_count=%s operation_name=%s from_status=%s to_status=%s error=%s",
                    *_event_log_context(event),
                    event.status,
                    "FAILED",
                    exc,
                )
                progress.append_event(
                    **_event_kwargs_from_event(
                        event,
                        status="FAILED",
                        last_polled_at=_utc_now_iso(),
                        error_message=str(exc),
                    )
                )
            continue

        # 找不到 operation_name 时，退化为 description 匹配；仍找不到则转失败等待重试。
        orphan_operation, lookup_result = _operation_for_event(event, operation_lookups)
        if orphan_operation is None:
            reason = (
                "operation_description_ambiguous_during_reconcile"
                if lookup_result == "ambiguous"
                else "operation_not_found_during_reconcile"
            )
            error_message = (
                "ambiguous operation description during reconcile"
                if lookup_result == "ambiguous"
                else "operation not found during reconcile"
            )
            LOGGER.warning(
                "phase=reconcile_operation_missing chunk_id=%s year=%s source_name=%s tile_id=%s num_points=%s "
                "retry_count=%s operation_name=%s task_description=%s from_status=%s to_status=%s reason=%s",
                *_event_log_context(event),
                event.task_description,
                event.status,
                "FAILED",
                reason,
            )
            progress.append_event(
                **_event_kwargs_from_event(
                    event,
                    status="FAILED",
                    last_polled_at=_utc_now_iso(),
                    error_message=error_message,
                )
            )
            continue

        status, error_message = translate_operation_status(orphan_operation)
        operation_name = str(orphan_operation.get("name", ""))
        LOGGER.info(
            "phase=status_change source=reconcile_backfill chunk_id=%s year=%s source_name=%s tile_id=%s num_points=%s "
            "retry_count=%s operation_name=%s from_status=%s to_status=%s",
            event.chunk_id,
            event.year,
            event.source_name,
            event.tile_id,
            event.num_points,
            event.retry_count,
            operation_name,
            event.status,
            status,
        )
        progress.append_event(
            **_event_kwargs_from_event(
                event,
                status=status,
                task_id=_operation_task_id(orphan_operation) or event.task_id,
                operation_name=operation_name,
                last_polled_at=_utc_now_iso(),
                error_message=error_message,
            )
        )


def poll_in_flight_chunks(
    *,
    progress: ProgressStore,
    latest: Mapping[str, Any],
    config: Any,
) -> None:
    """轮询仍在 SUBMITTED/RUNNING 的 chunk，并在状态变化时追加事件。"""
    del config

    in_flight = [
        event
        for event in latest.values()
        if event.status in {"SUBMITTED", "RUNNING"}
    ]
    operation_lookups = _operation_lookups(in_flight)

    for event in in_flight:
        if not event.operation_name:
            orphan_operation, lookup_result = _operation_for_event(event, operation_lookups)
            if orphan_operation is None:
                reason = (
                    "operation_description_ambiguous_during_poll"
                    if lookup_result == "ambiguous"
                    else "operation_not_found_during_poll"
                )
                error_message = (
                    "ambiguous operation description during poll"
                    if lookup_result == "ambiguous"
                    else "operation not found during poll"
                )
                LOGGER.warning(
                    "phase=poll_operation_missing chunk_id=%s year=%s source_name=%s tile_id=%s num_points=%s "
                    "retry_count=%s operation_name=%s task_description=%s from_status=%s to_status=%s reason=%s",
                    *_event_log_context(event),
                    event.task_description,
                    event.status,
                    "FAILED",
                    reason,
                )
                progress.append_event(
                    **_event_kwargs_from_event(
                        event,
                        status="FAILED",
                        last_polled_at=_utc_now_iso(),
                        error_message=error_message,
                    )
                )
                continue

            status, error_message = translate_operation_status(orphan_operation)
            operation_name = str(orphan_operation.get("name", ""))
            task_id = _operation_task_id(orphan_operation) or event.task_id
            LOGGER.info(
                "phase=status_change source=poll_backfill chunk_id=%s year=%s source_name=%s tile_id=%s num_points=%s "
                "retry_count=%s operation_name=%s from_status=%s to_status=%s",
                event.chunk_id,
                event.year,
                event.source_name,
                event.tile_id,
                event.num_points,
                event.retry_count,
                operation_name,
                event.status,
                status,
            )
            progress.append_event(
                **_event_kwargs_from_event(
                    event,
                    status=status,
                    task_id=task_id,
                    operation_name=operation_name,
                    last_polled_at=_utc_now_iso(),
                    error_message=error_message,
                )
            )
            continue

        try:
            operation = get_operation(event.operation_name)
            status, error_message = translate_operation_status(operation)
        except Exception as exc:
            status = "FAILED"
            error_message = str(exc)

        if status != event.status or error_message != event.error_message:
            LOGGER.info(
                "phase=status_change source=poll chunk_id=%s year=%s source_name=%s tile_id=%s num_points=%s "
                "retry_count=%s operation_name=%s from_status=%s to_status=%s",
                *_event_log_context(event),
                event.status,
                status,
            )
            progress.append_event(
                **_event_kwargs_from_event(
                    event,
                    status=status,
                    last_polled_at=_utc_now_iso(),
                    error_message=error_message,
                )
            )


def reschedule_failed_chunks(*, progress: ProgressStore, latest: Mapping[str, Any], config: Any) -> None:
    """把可重试失败转回 NEW，把超出预算的失败标记为 PERMANENT_FAILED。"""
    for event in latest.values():
        if event.status != "FAILED":
            continue
        if should_retry(event, config):
            LOGGER.warning(
                "phase=retry_scheduled chunk_id=%s year=%s source_name=%s tile_id=%s num_points=%s retry_count=%s "
                "operation_name=%s from_status=%s to_status=%s next_retry_count=%s error=%s",
                *_event_log_context(event),
                event.status,
                "NEW",
                event.retry_count + 1,
                event.error_message or "",
            )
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
                    error_message="",
                )
            )
            continue

        LOGGER.error(
            "phase=permanent_failure chunk_id=%s year=%s source_name=%s tile_id=%s num_points=%s retry_count=%s "
            "operation_name=%s from_status=%s to_status=%s error=%s",
            *_event_log_context(event),
            event.status,
            "PERMANENT_FAILED",
            event.error_message or "",
        )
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
    chunks: Sequence[Any],
    latest: dict[str, Any],
    config: Any,
) -> None:
    """提交没有运行中任务的 NEW chunk，直到并发槽位用满。"""
    # 本轮可用槽位只由 SUBMITTED/RUNNING 数量决定。
    active_count = sum(
        1 for event in latest.values() if event.status in {"SUBMITTED", "RUNNING"}
    )
    remaining_slots = max(0, config.max_concurrent_tasks - active_count)
    LOGGER.debug(
        "phase=submit_window active_count=%s remaining_slots=%s max_concurrent_tasks=%s",
        active_count,
        remaining_slots,
        config.max_concurrent_tasks,
    )
    if remaining_slots == 0:
        return

    for chunk in chunks:
        current_event = latest.get(chunk.chunk_id)
        if current_event is not None and current_event.status != "NEW":
            continue

        retry_count = current_event.retry_count if current_event is not None else 0
        LOGGER.debug(
            "phase=submit_start chunk_id=%s retry_count=%s source_name=%s num_points=%s remaining_slots=%s",
            chunk.chunk_id,
            retry_count,
            getattr(chunk, "source_name", ""),
            getattr(chunk, "num_points", 0),
            remaining_slots,
        )
        try:
            # 提交异常直接写 FAILED，让下一轮重试逻辑决定是否回到 NEW。
            submitted_task = submit_drive_export(chunk=chunk, config=config)
        except Exception as exc:
            from_status = current_event.status if current_event is not None else "NEW"
            LOGGER.warning(
                "phase=submit_failure chunk_id=%s year=%s source_name=%s tile_id=%s num_points=%s retry_count=%s "
                "operation_name=%s from_status=%s to_status=%s error=%s",
                *_chunk_log_context(
                    chunk,
                    retry_count=retry_count,
                    operation_name="",
                ),
                from_status,
                "FAILED",
                exc,
            )
            failed_kwargs = (
                _event_kwargs_from_event(
                    current_event,
                    status="FAILED",
                    last_polled_at=_utc_now_iso(),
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

        # 提交成功后只追加一条 SUBMITTED 事件，不在原地改写旧行。
        task_description = getattr(
            submitted_task,
            "task_description",
            getattr(chunk, "task_description", chunk.chunk_id),
        )
        drive_filename = getattr(
            submitted_task,
            "drive_filename",
            f"{getattr(chunk, 'file_name_prefix', task_description)}.csv",
        )
        submitted_at = _utc_now_iso()
        progress.append_event(
            chunk_id=chunk.chunk_id,
            tile_id=getattr(chunk, "tile_id", ""),
            utm_epsg=getattr(chunk, "utm_epsg", 0),
            year=getattr(chunk, "year", 0),
            source_name=getattr(chunk, "source_name", ""),
            batch_idx=getattr(chunk, "batch_idx", 0),
            num_points=getattr(chunk, "num_points", 0),
            task_description=task_description,
            task_id=getattr(submitted_task, "task_id", ""),
            operation_name=getattr(submitted_task, "operation_name", ""),
            drive_folder=getattr(config, "drive_folder", ""),
            drive_filename=drive_filename,
            destination_uri=getattr(submitted_task, "destination_uri", ""),
            status="SUBMITTED",
            retry_count=retry_count,
            submitted_at=submitted_at,
            last_polled_at="",
            error_message="",
            partition_version=getattr(config, "partition_version", ""),
            event_timestamp=submitted_at,
        )
        LOGGER.info(
            "phase=submit_success chunk_id=%s year=%s source_name=%s tile_id=%s num_points=%s retry_count=%s "
            "operation_name=%s from_status=%s to_status=%s drive_filename=%s",
            *_chunk_log_context(
                chunk,
                retry_count=retry_count,
                operation_name=getattr(submitted_task, "operation_name", ""),
            ),
            "NEW",
            "SUBMITTED",
            drive_filename,
        )
        latest[chunk.chunk_id] = progress.events[-1]
        remaining_slots -= 1
        if remaining_slots == 0:
            break
        time.sleep(config.submit_sleep_seconds)


def all_chunks_terminal(*, chunks: Sequence[Any], latest: Mapping[str, Any]) -> bool:
    """判断所有 chunk 是否都进入终态。"""
    for chunk in chunks:
        event = latest.get(chunk.chunk_id)
        if event is None or not is_terminal(event.status):
            return False
    return True


def log_summary(*, progress: ProgressStore, chunks: Sequence[Any]) -> None:
    """输出最新 chunk 状态摘要。"""
    latest = progress.latest_by_chunk(chunks)
    counts = Counter(event.status for event in latest.values())
    parts = [f"total={len(chunks)}"]
    for status in (
        "NEW",
        "SUBMITTED",
        "RUNNING",
        "SUCCEEDED",
        "FAILED",
        "CANCELLED",
        "PERMANENT_FAILED",
    ):
        parts.append(f"{status}={counts.get(status, 0)}")
    LOGGER.info("phase=scheduler_summary %s", " ".join(parts))
