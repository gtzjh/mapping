from __future__ import annotations

import logging
from pathlib import Path

import pytest

from datapreparation.gee._logging import (
    GEE_LOGGER_NAME,
    GEE_LOGGER_PREFIXES,
    Step6LoggerManager,
    format_step6_log_message,
)


def test_format_step6_log_message_keeps_status_retry_and_errors() -> None:
    message = (
        "phase=submit_failure chunk_id=chunk_a num_points=10 retry_count=1 "
        'retry_count_next=2 error="quota exceeded today"'
    )

    assert format_step6_log_message(message) == (
        "chunk_id=chunk_a num_points=10 retry_count=1 "
        'retry_count_next=2 status=submit_failure error="quota exceeded today"'
    )


def test_format_step6_log_message_keeps_progress_and_summary_fields() -> None:
    submitted_message = (
        "phase=chunk_submitted chunk_id=chunk_a num_points=10 attempt=2 "
        "tile_id=UTM32648_n031_e107 utm_epsg=32648"
    )
    summary_message = (
        "phase=scheduler_summary total_chunks=5 completed_chunks=3 "
        "remaining_chunks=2 NEW=0 SUBMITTED=1 RUNNING=1 SUCCEEDED=3 "
        "FAILED=0 CANCELLED=0 PERMANENT_FAILED=0"
    )

    assert format_step6_log_message(submitted_message) == (
        "chunk_id=chunk_a num_points=10 attempt=2 status=chunk_submitted"
    )
    assert format_step6_log_message(summary_message) == (
        "total_chunks=5 completed_chunks=3 remaining_chunks=2 "
        "NEW=0 SUBMITTED=1 RUNNING=1 SUCCEEDED=3 FAILED=0 "
        "CANCELLED=0 PERMANENT_FAILED=0 status=scheduler_summary"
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


def test_initialize_ee_logs_client_ready(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import dataclass

    import datapreparation.gee.client as client

    @dataclass(frozen=True)
    class Config:
        gee_project: str = "mapping-ee-project"
        gee_proxy: str | None = None

    manager = Step6LoggerManager()
    log_path = tmp_path / "step6.log"

    try:
        manager.configure(log_path=log_path)
        monkeypatch.setattr(client, "_initialized_project", None)
        monkeypatch.setattr(client.ee, "Initialize", lambda *, project: None)

        client.initialize_ee(Config())

        assert "status=gee_client_ready" in log_path.read_text(encoding="utf-8")
    finally:
        manager.teardown()
