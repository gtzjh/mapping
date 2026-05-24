# 用途：
#   封装 Step6 需要的 Earth Engine task / operations API 查询、状态翻译和提交结果提取。
# 流程：
#   1. 通过 ee.data.getOperation 或受限的 list 调用读取任务状态。
#   2. 把 GEE operation 状态映射到 Step6 内部 TaskStatus。
#   3. 从 ee.batch.Task 提取 task_id、operation_name 等提交结果。
#   4. 识别 polling/reconcile 阶段可重试的 transient 查询异常。
# 参考文档：
#   1. docs/dev/datapreparation_step6.md
#   2. Google Earth Engine ee.data operations API
#   3. Google Earth Engine ee.batch.Task
# 输入目录与命名：
#   1. 不直接读取本地目录；调用方传入 operation_name、limit 或 ee.batch.Task。
# 输出目录与命名：
#   1. 无本地输出；返回 operation 字典、状态元组或 SubmittedTask。
# 用户可配置参数：
#   1. limit 由调度器通过 operations_list_limit 控制；默认上限 500。
# 重要说明：
#   1. operation_name 缺失时不猜测完整路径，交由后续 reconcile 用 description + listOperations 补齐。
#   2. task description 必须严格匹配 {chunk_id}_r{retry_count}，否则直接报错。

from __future__ import annotations

from collections.abc import Mapping
from http.client import HTTPException
import socket
import re
from typing import Any
from urllib.parse import urlparse

import ee

from .models import SubmittedTask, TaskStatus

try:
    from googleapiclient.errors import HttpError  # type: ignore[import-untyped]
except (
    Exception
):  # pragma: no cover - dependency is present in runtime, but keep import soft.
    HttpError = tuple()  # type: ignore[assignment]


DEFAULT_OPERATIONS_LIST_LIMIT = 500
RETRY_SUFFIX_PATTERN = re.compile(r"^(?P<chunk_id>.+)_r(?P<retry_count>\d+)$")
SUBMITTED_STATES = frozenset({"PENDING", "READY", "SUBMITTED", "QUEUED", "UNKNOWN"})
CANCELLED_STATES = frozenset({"CANCELLING", "CANCEL_REQUESTED", "CANCELLED"})
SUCCEEDED_STATES = frozenset({"SUCCEEDED", "COMPLETED"})
TRANSIENT_HTTP_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
TRANSIENT_EE_MESSAGE_TOKENS = (
    "timed out",
    "timeout",
    "deadline exceeded",
    "temporarily exceeded",
    "quota",
)


def get_operation(operation_name: str) -> dict[str, object]:
    """Fetch one Earth Engine operation by its full name."""

    normalized_name = str(operation_name).strip()
    if not normalized_name:
        raise ValueError("operation_name must be a non-empty string")
    return ee.data.getOperation(normalized_name)


def list_operations(
    limit: int = DEFAULT_OPERATIONS_LIST_LIMIT,
) -> list[dict[str, object]]:
    """List recent Earth Engine operations with a bounded response size."""

    normalized_limit = int(limit)
    if normalized_limit <= 0:
        raise ValueError(f"limit must be positive: {limit}")

    operations = _list_operations_bounded(normalized_limit)
    return operations[:normalized_limit]


def translate_operation_status(
    operation: Mapping[str, object],
) -> tuple[TaskStatus, str]:
    """Translate an Earth Engine operation payload to internal Step6 status."""

    state = _extract_operation_state(operation)
    error_message = _extract_error_message(operation)
    done = bool(operation.get("done"))

    if done and error_message:
        return "FAILED", error_message
    if done and state == "UNKNOWN":
        return "SUCCEEDED", ""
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
    if done:
        return "SUCCEEDED", ""
    return "SUBMITTED", error_message


def extract_submitted_task(task: Any, destination_uri: str) -> SubmittedTask:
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


def _is_transient_operation_error(exc: Exception) -> bool:
    if isinstance(exc, (ConnectionError, TimeoutError, socket.timeout, HTTPException)):
        return True

    if HttpError and isinstance(exc, HttpError):
        status_code = _http_status_code(exc)
        if status_code in TRANSIENT_HTTP_STATUS_CODES:
            return True

    if isinstance(exc, ee.EEException):
        message = str(exc).lower()
        return any(token in message for token in TRANSIENT_EE_MESSAGE_TOKENS)

    return False


def _list_operations_bounded(limit: int) -> list[dict[str, object]]:
    data_api = ee.data
    get_projects_path = getattr(data_api, "_get_projects_path", None)
    get_cloud_projects = getattr(data_api, "_get_cloud_projects", None)
    execute_cloud_call = getattr(data_api, "_execute_cloud_call", None)

    if (
        callable(get_projects_path)
        and callable(get_cloud_projects)
        and callable(execute_cloud_call)
    ):
        request = (
            get_cloud_projects()
            .operations()
            .list(pageSize=limit, name=get_projects_path())
        )
        response = execute_cloud_call(request)
        operations = (
            response.get("operations", []) if isinstance(response, Mapping) else []
        )
        return list(operations)

    return list(data_api.listOperations())


def _http_status_code(exc: Exception) -> int | None:
    response = getattr(exc, "resp", None)
    status = getattr(response, "status", None)
    if isinstance(status, int):
        return status
    alt_status = getattr(exc, "status_code", None)
    if isinstance(alt_status, int):
        return alt_status
    return None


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


def _extract_task_description(task: Any) -> str:
    config = getattr(task, "config", None)
    if isinstance(config, Mapping):
        description = config.get("description")
        if isinstance(description, str):
            return description
    return ""


def _extract_operation_name(task: Any) -> str:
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


def _extract_task_id(task: Any, *, operation_name: str) -> str:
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
        raise ValueError(
            "Malformed task description; expected '{chunk_id}_r{retry_count}': "
            f"{task_description!r}"
        )
    return match.group("chunk_id"), int(match.group("retry_count"))


def _safe_task_status(task: Any) -> Mapping[str, object]:
    try:
        status_payload = task.status()
    except Exception:
        return {}
    return status_payload if isinstance(status_payload, Mapping) else {}


def _safe_getattr(task: Any, attribute_name: str) -> Any:
    try:
        return getattr(task, attribute_name)
    except Exception:
        return None
