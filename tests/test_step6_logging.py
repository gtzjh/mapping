from __future__ import annotations

import logging
from pathlib import Path

from datapreparation.gee._logging import (
    GEE_LOGGER_NAME,
    GEE_LOGGER_PREFIXES,
    Step6LoggerManager,
    format_step6_log_message,
)


def test_format_step6_log_message_keeps_status_retry_and_errors() -> None:
    message = (
        "phase=submit_failure chunk_id=chunk_a year=2022 crawl_name=step6_default_v1 "
        'num_points=10 retry_count=1 retry_count_next=2 error="quota exceeded today"'
    )

    assert format_step6_log_message(message) == (
        "chunk_id=chunk_a num_points=10 retry_count=1 "
        'retry_count_next=2 status=submit_failure error="quota exceeded today"'
    )


def test_logger_prefixes_are_new_generic_package() -> None:
    assert GEE_LOGGER_NAME == "datapreparation.gee"
    assert GEE_LOGGER_PREFIXES == ("step6", "datapreparation.gee")


def test_logger_manager_deduplicates_handlers_and_filters_namespace(
    tmp_path: Path,
) -> None:
    manager = Step6LoggerManager()
    log_path = tmp_path / "step6.log"

    try:
        logger = manager.configure(log_path=log_path)
        manager.configure(log_path=log_path)

        step6_logger = logging.getLogger("step6")
        gee_logger = logging.getLogger("datapreparation.gee.scheduler")
        other_logger = logging.getLogger("datapreparation.utils.gee.scheduler")

        assert (
            len(
                [
                    handler
                    for handler in step6_logger.handlers
                    if getattr(handler, "_step6_handler", False)
                ]
            )
            == 2
        )
        assert (
            len(
                [
                    handler
                    for handler in logging.getLogger("datapreparation.gee").handlers
                    if getattr(handler, "_step6_handler", False)
                ]
            )
            == 2
        )

        logger.info("phase=entry_start")
        gee_logger.warning("phase=poll_failed chunk_id=chunk_a error=timeout")
        other_logger.warning("phase=old_namespace chunk_id=old")

        for handler in step6_logger.handlers:
            handler.flush()

        log_text = log_path.read_text(encoding="utf-8")
        assert "status=entry_start" in log_text
        assert "chunk_id=chunk_a status=poll_failed error=timeout" in log_text
        assert "old_namespace" not in log_text
    finally:
        manager.teardown()
