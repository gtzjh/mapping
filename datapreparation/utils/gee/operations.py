# 用途：
#   封装 Step6 需要的 Earth Engine operations API 查询、状态翻译和提交结果提取。
# 流程：
#   1. 通过 ee.data.getOperation/listOperations 读取任务状态。
#   2. 把 GEE operation 状态映射到 Step6 内部 TaskStatus。
#   3. 从 ee.batch.Task 提取 task_id、operation_name 等提交结果。
# 参考文档：
#   1. step6_new.md
#   2. Google Earth Engine ee.data operations API
#   3. Google Earth Engine ee.batch.Task
# 输入目录与命名：
#   1. 不直接读取本地目录；调用方传入 operation_name、limit 或 ee.batch.Task。
# 输出目录与命名：
#   1. 无本地输出；返回 operation 字典、状态元组或 SubmittedTask。
# 用户可配置参数：
#   1. 无；本模块只处理 GEE 返回结构。
# 重要说明：
#   1. operation_name 缺失时不猜测完整路径，交由后续 reconcile 用 description + listOperations 补齐。

from __future__ import annotations

from collections.abc import Mapping
import re
from typing import Any
from urllib.parse import urlparse

import ee

from .models import SubmittedTask, TaskStatus


RETRY_SUFFIX_PATTERN = re.compile(r"^(?P<chunk_id>.+)_r(?P<retry_count>\d+)$")
SUBMITTED_STATES = frozenset({"PENDING", "READY", "SUBMITTED", "QUEUED", "UNKNOWN"})
CANCELLED_STATES = frozenset({"CANCELLING", "CANCEL_REQUESTED", "CANCELLED"})
SUCCEEDED_STATES = frozenset({"SUCCEEDED", "COMPLETED"})


def get_operation(operation_name: str) -> dict[str, object]:
    """Fetch one Earth Engine operation by its full name."""

    normalized_name = str(operation_name).strip()
    if not normalized_name:
        raise ValueError("operation_name must be a non-empty string")
    return ee.data.getOperation(normalized_name)


def list_operations(limit: int | None = None) -> list[dict[str, object]]:
    """List Earth Engine operations, optionally applying a local limit."""

    operations = list(ee.data.listOperations())
    if limit is None:
        return operations

    normalized_limit = int(limit)
    if normalized_limit <= 0:
        raise ValueError(f"limit must be positive: {limit}")
    return operations[:normalized_limit]


def translate_operation_status(operation: Mapping[str, object]) -> tuple[TaskStatus, str]:
    """Translate an Earth Engine operation payload to internal Step6 status."""

    state = _extract_operation_state(operation)
    error_message = _extract_error_message(operation)
    done = bool(operation.get("done"))

    if state in CANCELLED_STATES:
        return "CANCELLED", error_message
    if state == "RUNNING":
        return "RUNNING", error_message
    if state in SUBMITTED_STATES:
        return "SUBMITTED", error_message
    if state in SUCCEEDED_STATES:
        return "SUCCEEDED", ""
    if state == "FAILED":
        return "FAILED", error_message or "Earth Engine operation failed"
    if done and error_message:
        return "FAILED", error_message
    if done:
        return "SUCCEEDED", ""
    return "SUBMITTED", error_message


def extract_submitted_task(task: ee.batch.Task, destination_uri: str) -> SubmittedTask:
    """Extract a SubmittedTask from a started ee.batch.Task."""

    task_description = _extract_task_description(task)
    operation_name = _extract_operation_name(task)
    task_id = _extract_task_id(task, operation_name=operation_name)
    drive_folder, drive_filename = _parse_drive_destination(destination_uri)
    chunk_id, retry_count = _parse_description_tokens(task_description)

    return SubmittedTask(
        chunk_id=chunk_id,
        task_id=task_id,
        operation_name=operation_name,
        task_description=task_description,
        drive_folder=drive_folder,
        drive_filename=drive_filename,
        destination_uri=destination_uri,
        retry_count=retry_count,
    )


def _extract_operation_state(operation: Mapping[str, object]) -> str:
    metadata = operation.get("metadata")
    if isinstance(metadata, Mapping):
        state = metadata.get("state")
        if isinstance(state, str) and state.strip():
            return state.strip().upper()

    state = operation.get("state")
    if isinstance(state, str) and state.strip():
        return state.strip().upper()
    return "UNKNOWN"


def _extract_error_message(operation: Mapping[str, object]) -> str:
    error = operation.get("error")
    if isinstance(error, Mapping):
        message = error.get("message")
        if isinstance(message, str):
            return message

    metadata = operation.get("metadata")
    if isinstance(metadata, Mapping):
        message = metadata.get("errorMessage")
        if isinstance(message, str):
            return message
    return ""


def _extract_task_description(task: ee.batch.Task) -> str:
    config = getattr(task, "config", None)
    if isinstance(config, Mapping):
        description = config.get("description")
        if isinstance(description, str):
            return description
    return ""


def _extract_operation_name(task: ee.batch.Task) -> str:
    for candidate in (
        _safe_getattr(task, "operation_name"),
        _safe_getattr(task, "name"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()

    status_payload = _safe_task_status(task)
    name_from_status = status_payload.get("name")
    if isinstance(name_from_status, str) and name_from_status.strip():
        return name_from_status.strip()

    # 某些客户端版本或异常路径下，task.start() 之后也可能暂时拿不到 operation_name。
    # 这里保留空字符串，让后续 scheduler 用 description + listOperations 做 reconcile，
    # 比拼接一个可能错误的 projects/.../operations/... 路径更稳妥。
    return ""


def _extract_task_id(task: ee.batch.Task, *, operation_name: str) -> str:
    task_id = _safe_getattr(task, "id")
    if isinstance(task_id, str) and task_id.strip():
        return task_id.strip()

    status_payload = _safe_task_status(task)
    task_id_from_status = status_payload.get("id")
    if isinstance(task_id_from_status, str) and task_id_from_status.strip():
        return task_id_from_status.strip()

    if operation_name:
        return operation_name.rsplit("/", maxsplit=1)[-1]
    return ""


def _parse_drive_destination(destination_uri: str) -> tuple[str, str]:
    parsed = urlparse(destination_uri)
    if parsed.scheme != "drive":
        raise ValueError(f"Unsupported destination_uri scheme: {destination_uri}")
    drive_folder = parsed.netloc
    drive_filename = parsed.path.lstrip("/")
    return drive_folder, drive_filename


def _parse_description_tokens(task_description: str) -> tuple[str, int]:
    match = RETRY_SUFFIX_PATTERN.fullmatch(task_description)
    if match is None:
        return task_description, 0
    return match.group("chunk_id"), int(match.group("retry_count"))


def _safe_task_status(task: ee.batch.Task) -> Mapping[str, object]:
    try:
        status_payload = task.status()
    except Exception:
        return {}
    return status_payload if isinstance(status_payload, Mapping) else {}


def _safe_getattr(task: ee.batch.Task, attribute_name: str) -> Any:
    try:
        return getattr(task, attribute_name)
    except Exception:
        return None
