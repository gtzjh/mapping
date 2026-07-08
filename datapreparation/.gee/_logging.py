# 用途：
#   集中管理 Step6 终端/文件日志的过滤、格式化和 handler 生命周期。
# 流程：
#   1. 解析 gee 与 step6 模块发出的 key=value 日志。
#   2. 只保留用户关注的进度、summary、状态和错误字段，并对包含空格的值做安全引用。
#   3. 统一挂载与拆除 Step6 专用 handler，避免重复输出。
# 参考文档：
#   1. docs/dev/datapreparation_step6.md
# 输入目录与命名：
#   1. 接收 step6 与 datapreparation.gee.* logger 发出的原始日志消息。
# 输出目录与命名：
#   1. 调用方传入的 step6.log 文件。
# 用户可配置参数：
#   1. log_path、terminal_level、file_level 由入口脚本传入。
# 重要说明：
#   1. 兼容旧日志中的 next_retry_count，同时优先支持 retry_count_current/retry_count_next。
#   2. error/error_message 为自由文本字段，输出时会保留完整内容并在需要时自动加引号。

from __future__ import annotations

import copy
import logging
from pathlib import Path
import re

GEE_LOGGER_NAME = "datapreparation.gee"
GEE_LOGGER_PREFIXES = ("step6", "datapreparation.gee")
STEP6_LOGGER_NAME = "step6"
STEP6_LOGGER_PREFIXES = GEE_LOGGER_PREFIXES
STEP6_LOG_FORMAT = "{asctime} {levelname} {message}"
STEP6_LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
STEP6_STATUS_LOG_FIELDS = ("to_status", "status", "phase")
STEP6_ERROR_LOG_FIELDS = ("error", "error_message")
STEP6_LOG_KEY_PATTERN = re.compile(r"(?<!\S)(?P<key>[A-Za-z_][A-Za-z0-9_]*)=")


def _parse_step6_log_fields(message: str) -> dict[str, str]:
    """解析 Step6 key=value 日志，支持带引号和值中带空格的字段。"""

    fields: dict[str, str] = {}
    cursor = 0
    message_length = len(message)

    while cursor < message_length:
        match = STEP6_LOG_KEY_PATTERN.search(message, cursor)
        if match is None:
            break

        key = match.group("key")
        value_start = match.end()

        if value_start < message_length and message[value_start] == '"':
            value, cursor = _consume_quoted_value(message, value_start + 1)
            fields[key] = value
            continue

        next_match = STEP6_LOG_KEY_PATTERN.search(message, value_start)
        if next_match is None:
            fields[key] = message[value_start:].strip()
            break

        fields[key] = message[value_start : next_match.start()].rstrip()
        cursor = next_match.start()

    return fields


def _consume_quoted_value(message: str, value_start: int) -> tuple[str, int]:
    """读取一个双引号包裹的值，并处理最简单的转义引号。"""

    value_chars: list[str] = []
    cursor = value_start
    while cursor < len(message):
        current_char = message[cursor]
        if current_char == "\\" and cursor + 1 < len(message):
            cursor += 1
            value_chars.append(message[cursor])
            cursor += 1
            continue
        if current_char == '"':
            return "".join(value_chars), cursor + 1
        value_chars.append(current_char)
        cursor += 1
    return "".join(value_chars), cursor


def _quote_field_value(value: str) -> str:
    """对需要保留空格或引号的字段值做安全引用。"""

    if not value:
        return '""'
    if any(character.isspace() for character in value) or '"' in value:
        escaped_value = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped_value}"'
    return value


def format_step6_log_message(message: str) -> str:
    """返回只包含 Step6 终端/文件日志白名单字段的消息正文。"""

    fields = _parse_step6_log_fields(message)
    if "retry_count_next" not in fields and "next_retry_count" in fields:
        fields["retry_count_next"] = fields["next_retry_count"]

    parts: list[str] = []
    for field_name in ("chunk_id", "num_points", "attempt"):
        field_value = fields.get(field_name)
        if field_value:
            parts.append(f"{field_name}={field_value}")

    for field_name in ("total_chunks", "completed_chunks", "remaining_chunks"):
        field_value = fields.get(field_name)
        if field_value:
            parts.append(f"{field_name}={field_value}")

    for field_name in (
        "NEW",
        "SUBMITTED",
        "RUNNING",
        "SUCCEEDED",
        "FAILED",
        "CANCELLED",
        "PERMANENT_FAILED",
    ):
        field_value = fields.get(field_name)
        if field_value:
            parts.append(f"{field_name}={field_value}")

    retry_fields: list[str] = []
    if fields.get("retry_count_current"):
        retry_fields.append(f"retry_count_current={fields['retry_count_current']}")
    elif fields.get("retry_count"):
        retry_fields.append(f"retry_count={fields['retry_count']}")
    if fields.get("retry_count_next"):
        retry_fields.append(f"retry_count_next={fields['retry_count_next']}")
    parts.extend(retry_fields)

    for field_name in STEP6_STATUS_LOG_FIELDS:
        field_value = fields.get(field_name)
        if field_value:
            parts.append(f"status={field_value}")
            break

    for field_name in STEP6_ERROR_LOG_FIELDS:
        field_value = fields.get(field_name)
        if field_value:
            parts.append(f"error={_quote_field_value(field_value)}")
            break

    return " ".join(parts)


class _Step6LogFilter(logging.Filter):
    """只保留 Step6 入口与 gee 协作模块的日志。"""

    def filter(self, record: logging.LogRecord) -> bool:
        return any(
            record.name == prefix or record.name.startswith(f"{prefix}.")
            for prefix in STEP6_LOGGER_PREFIXES
        )


class _Step6Formatter(logging.Formatter):
    """把 Step6 key=value 日志压缩为用户关心的字段。"""

    def format(self, record: logging.LogRecord) -> str:
        formatted_record = copy.copy(record)
        formatted_record.msg = format_step6_log_message(record.getMessage())
        formatted_record.args = ()
        return super().format(formatted_record)


class Step6LoggerManager:
    """统一管理 Step6 专用 logger 的 setup/teardown。"""

    def __init__(self) -> None:
        self._formatter = _Step6Formatter(
            STEP6_LOG_FORMAT,
            datefmt=STEP6_LOG_DATE_FORMAT,
            style="{",
        )
        self._filter = _Step6LogFilter()

    def configure(
        self,
        *,
        log_path: Path,
        terminal_level: int = logging.INFO,
        file_level: int = logging.INFO,
    ) -> logging.Logger:
        """配置 Step6 终端/文件日志，并避免重复挂载 handler。"""

        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.teardown()

        stream_handler = logging.StreamHandler()
        stream_handler._step6_handler = True  # type: ignore[attr-defined]
        stream_handler.setLevel(terminal_level)
        stream_handler.setFormatter(self._formatter)
        stream_handler.addFilter(self._filter)

        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler._step6_handler = True  # type: ignore[attr-defined]
        file_handler.setLevel(file_level)
        file_handler.setFormatter(self._formatter)
        file_handler.addFilter(self._filter)

        step6_logger_level = min(terminal_level, file_level)
        for logger in self._step6_loggers():
            logger.addHandler(stream_handler)
            logger.addHandler(file_handler)
            logger.setLevel(step6_logger_level)
            logger.propagate = False

        logger = logging.getLogger(STEP6_LOGGER_NAME)
        logger.debug(
            "phase=logging_configured log_path=%s terminal_level=%s file_level=%s",
            log_path,
            terminal_level,
            file_level,
        )
        return logger

    def teardown(self) -> None:
        """移除 Step6 专用 handler，供重复配置和测试清理使用。"""

        removed_handlers: list[logging.Handler] = []
        for logger in self._step6_loggers(include_root=True):
            for handler in list(logger.handlers):
                if getattr(handler, "_step6_handler", False):
                    logger.removeHandler(handler)
                    removed_handlers.append(handler)

        closed_handler_ids: set[int] = set()
        for handler in removed_handlers:
            handler_id = id(handler)
            if handler_id in closed_handler_ids:
                continue
            handler.close()
            closed_handler_ids.add(handler_id)

    def _step6_loggers(
        self, *, include_root: bool = False
    ) -> tuple[logging.Logger, ...]:
        loggers = [logging.getLogger(name) for name in STEP6_LOGGER_PREFIXES]
        if include_root:
            loggers.insert(0, logging.getLogger())
        return tuple(loggers)


__all__ = [
    "GEE_LOGGER_NAME",
    "GEE_LOGGER_PREFIXES",
    "STEP6_LOGGER_NAME",
    "STEP6_LOGGER_PREFIXES",
    "Step6LoggerManager",
    "format_step6_log_message",
]
