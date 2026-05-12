from __future__ import annotations

from types import SimpleNamespace

import pytest

from datapreparation.utils.gee.progress import (
    ProgressEvent,
    ProgressStore,
    is_terminal,
    should_retry,
)
from datapreparation.utils.gee.scheduler import (
    all_chunks_terminal,
    log_summary,
    poll_in_flight_chunks,
    reconcile_in_flight_tasks,
    reschedule_failed_chunks,
    submit_pending_chunks,
)


def make_chunk(
    chunk_id: str,
    *,
    task_description: str | None = None,
    file_name_prefix: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        chunk_id=chunk_id,
        tile_id="UTM32632_n031_e107",
        utm_epsg=32632,
        year=2022,
        source_name="Composite",
        source_names=("GSE", "DEM"),
        batch_idx=0,
        num_points=12,
        task_description=task_description or f"{chunk_id}_r0",
        file_name_prefix=file_name_prefix or f"{chunk_id}_r0",
    )


def make_config(tmp_path, **overrides) -> SimpleNamespace:
    values = {
        "retry_budget": 2,
        "max_concurrent_tasks": 1,
        "submit_sleep_seconds": 0,
        "poll_interval_seconds": 0,
        "partition_version": "partition-v1",
        "progress_log_path": tmp_path / "step6_progress.csv",
        "drive_folder": "gee_step6",
        "source_names": ("GSE", "DEM"),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_progress_store_append_load_latest_and_partition_check(tmp_path):
    store = ProgressStore.load(tmp_path / "progress.csv")
    store.append_event(
        chunk_id="chunk-a",
        tile_id="tile-a",
        utm_epsg=32632,
        year=2022,
        source_name="DEM",
        batch_idx=0,
        num_points=5,
        task_description="chunk-a_r0",
        task_id="task-a",
        operation_name="operations/a",
        drive_folder="gee_step6",
        drive_filename="chunk-a_r0.csv",
        destination_uri="drive://gee_step6/chunk-a_r0.csv",
        status="SUBMITTED",
        retry_count=0,
        submitted_at="2026-05-11T00:00:00+00:00",
        last_polled_at="",
        error_message="",
        partition_version="partition-v1",
        event_timestamp="2026-05-11T00:00:00+00:00",
    )
    store.append_event(
        chunk_id="chunk-a",
        tile_id="tile-a",
        utm_epsg=32632,
        year=2022,
        source_name="DEM",
        batch_idx=0,
        num_points=5,
        task_description="chunk-a_r0",
        task_id="task-a",
        operation_name="operations/a",
        drive_folder="gee_step6",
        drive_filename="chunk-a_r0.csv",
        destination_uri="drive://gee_step6/chunk-a_r0.csv",
        status="RUNNING",
        retry_count=0,
        submitted_at="2026-05-11T00:00:00+00:00",
        last_polled_at="2026-05-11T00:01:00+00:00",
        error_message="",
        partition_version="partition-v1",
        event_timestamp="2026-05-11T00:01:00+00:00",
    )
    store.append_event(
        chunk_id="chunk-b",
        tile_id="tile-b",
        utm_epsg=32633,
        year=2023,
        source_name="GSE",
        batch_idx=1,
        num_points=8,
        task_description="chunk-b_r1",
        task_id="task-b",
        operation_name="operations/b",
        drive_folder="gee_step6",
        drive_filename="chunk-b_r1.csv",
        destination_uri="drive://gee_step6/chunk-b_r1.csv",
        status="FAILED",
        retry_count=1,
        submitted_at="2026-05-11T00:00:00+00:00",
        last_polled_at="2026-05-11T00:02:00+00:00",
        error_message="quota",
        partition_version="partition-v1",
        event_timestamp="2026-05-11T00:02:00+00:00",
    )

    reloaded = ProgressStore.load(tmp_path / "progress.csv")
    latest = reloaded.latest_by_chunk(
        [make_chunk("chunk-a"), make_chunk("chunk-b"), make_chunk("chunk-c")]
    )

    assert latest["chunk-a"].status == "RUNNING"
    assert latest["chunk-b"].error_message == "quota"
    assert "chunk-c" not in latest
    reloaded.assert_partition_version_consistent("partition-v1")

    with pytest.raises(ValueError, match="partition_version"):
        reloaded.assert_partition_version_consistent("partition-v2")


def test_status_helpers_respect_terminal_and_retry_budget(tmp_path):
    failed = ProgressEvent(
        chunk_id="chunk-a",
        tile_id="tile-a",
        utm_epsg=32632,
        year=2022,
        source_name="DEM",
        batch_idx=0,
        num_points=5,
        task_description="chunk-a_r0",
        task_id="task-a",
        operation_name="operations/a",
        drive_folder="gee_step6",
        drive_filename="chunk-a_r0.csv",
        destination_uri="drive://gee_step6/chunk-a_r0.csv",
        status="FAILED",
        retry_count=1,
        submitted_at="2026-05-11T00:00:00+00:00",
        last_polled_at="2026-05-11T00:01:00+00:00",
        error_message="quota",
        partition_version="partition-v1",
        event_timestamp="2026-05-11T00:01:00+00:00",
    )
    config = make_config(tmp_path, retry_budget=2)

    assert is_terminal("SUCCEEDED") is True
    assert is_terminal("CANCELLED") is True
    assert is_terminal("PERMANENT_FAILED") is True
    assert is_terminal("FAILED") is False
    assert should_retry(failed, config) is True
    assert should_retry(failed.__class__(**{**failed.__dict__, "retry_count": 2}), config) is False


def test_submit_pending_chunks_respects_available_slots(tmp_path, monkeypatch, caplog):
    submitted_chunk_ids: list[str] = []

    def fake_submit_drive_export(*, chunk, config):
        submitted_chunk_ids.append(chunk.chunk_id)
        return SimpleNamespace(
            task_id=f"task-{chunk.chunk_id}",
            operation_name=f"operations/{chunk.chunk_id}",
            task_description=chunk.task_description,
            drive_filename=f"{chunk.file_name_prefix}.csv",
            destination_uri=f"drive://{config.drive_folder}/{chunk.file_name_prefix}.csv",
        )

    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.submit_drive_export",
        fake_submit_drive_export,
    )
    monkeypatch.setattr("datapreparation.utils.gee.scheduler.time.sleep", lambda _seconds: None)

    config = make_config(tmp_path, max_concurrent_tasks=1)
    store = ProgressStore.load(config.progress_log_path)
    chunks = [make_chunk("chunk-a"), make_chunk("chunk-b")]
    caplog.set_level("INFO", logger="datapreparation.utils.gee.scheduler")

    submit_pending_chunks(progress=store, chunks=chunks, latest={}, config=config)
    latest = store.latest_by_chunk(chunks)

    assert submitted_chunk_ids == ["chunk-a"]
    assert latest["chunk-a"].status == "SUBMITTED"
    assert latest["chunk-a"].source_name == "Composite"
    assert "chunk-b" not in latest
    assert "phase=submit_success" in caplog.text
    assert "chunk_id=chunk-a" in caplog.text
    assert "year=2022" in caplog.text
    assert "source_name=Composite" in caplog.text
    assert "tile_id=UTM32632_n031_e107" in caplog.text
    assert "num_points=12" in caplog.text
    assert "retry_count=0" in caplog.text
    assert "operation_name=operations/chunk-a" in caplog.text
    assert "drive_filename=chunk-a_r0.csv" in caplog.text
    assert "from_status=NEW" in caplog.text
    assert "to_status=SUBMITTED" in caplog.text


def test_submit_pending_chunks_logs_submit_failure_with_chunk_context(
    tmp_path,
    monkeypatch,
    caplog,
):
    def fake_submit_drive_export(*, chunk, config):
        del chunk, config
        raise RuntimeError("quota exceeded")

    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.submit_drive_export",
        fake_submit_drive_export,
    )

    config = make_config(tmp_path, max_concurrent_tasks=1)
    store = ProgressStore.load(config.progress_log_path)
    chunk = make_chunk("chunk-a")
    caplog.set_level("WARNING", logger="datapreparation.utils.gee.scheduler")

    submit_pending_chunks(progress=store, chunks=[chunk], latest={}, config=config)

    latest = store.latest_by_chunk([chunk])
    assert latest["chunk-a"].status == "FAILED"
    assert "phase=submit_failure" in caplog.text
    assert "chunk_id=chunk-a" in caplog.text
    assert "year=2022" in caplog.text
    assert "source_name=Composite" in caplog.text
    assert "tile_id=UTM32632_n031_e107" in caplog.text
    assert "num_points=12" in caplog.text
    assert "retry_count=0" in caplog.text
    assert "operation_name=" in caplog.text
    assert "error=quota exceeded" in caplog.text
    assert "from_status=NEW" in caplog.text
    assert "to_status=FAILED" in caplog.text


def test_poll_and_reschedule_failed_chunks(tmp_path, monkeypatch, caplog):
    config = make_config(tmp_path, retry_budget=2)
    store = ProgressStore.load(config.progress_log_path)
    chunk = make_chunk("chunk-a")
    store.append_event(
        chunk_id=chunk.chunk_id,
        tile_id=chunk.tile_id,
        utm_epsg=chunk.utm_epsg,
        year=chunk.year,
        source_name=chunk.source_name,
        batch_idx=chunk.batch_idx,
        num_points=chunk.num_points,
        task_description=chunk.task_description,
        task_id="task-a",
        operation_name="operations/a",
        drive_folder=config.drive_folder,
        drive_filename=f"{chunk.file_name_prefix}.csv",
        destination_uri=f"drive://{config.drive_folder}/{chunk.file_name_prefix}.csv",
        status="SUBMITTED",
        retry_count=0,
        submitted_at="2026-05-11T00:00:00+00:00",
        last_polled_at="",
        error_message="",
        partition_version=config.partition_version,
        event_timestamp="2026-05-11T00:00:00+00:00",
    )

    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.get_operation",
        lambda operation_name: {"name": operation_name},
    )
    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.translate_operation_status",
        lambda operation: ("FAILED", "quota exceeded"),
    )
    caplog.set_level("INFO", logger="datapreparation.utils.gee.scheduler")

    latest = store.latest_by_chunk([chunk])
    poll_in_flight_chunks(progress=store, latest=latest, config=config)
    latest = store.latest_by_chunk([chunk])
    assert latest["chunk-a"].status == "FAILED"
    assert latest["chunk-a"].error_message == "quota exceeded"
    assert "phase=status_change" in caplog.text
    assert "from_status=SUBMITTED" in caplog.text
    assert "to_status=FAILED" in caplog.text
    assert "chunk_id=chunk-a" in caplog.text
    assert "year=2022" in caplog.text
    assert "source_name=Composite" in caplog.text
    assert "tile_id=UTM32632_n031_e107" in caplog.text
    assert "num_points=12" in caplog.text
    assert "retry_count=0" in caplog.text
    assert "operation_name=operations/a" in caplog.text

    caplog.clear()
    reschedule_failed_chunks(progress=store, latest=latest, config=config)
    latest = store.latest_by_chunk([chunk])
    assert latest["chunk-a"].status == "NEW"
    assert latest["chunk-a"].retry_count == 1
    assert "phase=retry_scheduled" in caplog.text
    assert "chunk_id=chunk-a" in caplog.text
    assert "retry_count=0" in caplog.text
    assert "next_retry_count=1" in caplog.text
    assert "from_status=FAILED" in caplog.text
    assert "to_status=NEW" in caplog.text


def test_poll_in_flight_chunks_backfills_missing_operation_name_with_status_change(
    tmp_path,
    monkeypatch,
    caplog,
):
    config = make_config(tmp_path)
    store = ProgressStore.load(config.progress_log_path)
    chunk = make_chunk("chunk-a", task_description="chunk-a_r0")
    store.append_event(
        chunk_id=chunk.chunk_id,
        tile_id=chunk.tile_id,
        utm_epsg=chunk.utm_epsg,
        year=chunk.year,
        source_name=chunk.source_name,
        batch_idx=chunk.batch_idx,
        num_points=chunk.num_points,
        task_description=chunk.task_description,
        task_id="",
        operation_name="",
        drive_folder=config.drive_folder,
        drive_filename=f"{chunk.file_name_prefix}.csv",
        destination_uri=f"drive://{config.drive_folder}/{chunk.file_name_prefix}.csv",
        status="SUBMITTED",
        retry_count=0,
        submitted_at="2026-05-11T00:00:00+00:00",
        last_polled_at="",
        error_message="",
        partition_version=config.partition_version,
        event_timestamp="2026-05-11T00:00:00+00:00",
    )
    list_operation_calls: list[int | None] = []

    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.list_operations",
        lambda limit: list_operation_calls.append(limit) or [
            {
                "name": "projects/test/operations/123",
                "id": "task-a",
                "metadata": {"description": "chunk-a_r0"},
            }
        ],
    )
    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.translate_operation_status",
        lambda operation: ("RUNNING", ""),
    )
    caplog.set_level("INFO", logger="datapreparation.utils.gee.scheduler")

    latest = store.latest_by_chunk([chunk])
    poll_in_flight_chunks(progress=store, latest=latest, config=config)

    latest = store.latest_by_chunk([chunk])
    assert list_operation_calls == [None]
    assert latest["chunk-a"].status == "RUNNING"
    assert latest["chunk-a"].operation_name == "projects/test/operations/123"
    assert latest["chunk-a"].task_id == "task-a"
    assert "phase=status_change" in caplog.text
    assert "chunk_id=chunk-a" in caplog.text
    assert "year=2022" in caplog.text
    assert "source_name=Composite" in caplog.text
    assert "tile_id=UTM32632_n031_e107" in caplog.text
    assert "num_points=12" in caplog.text
    assert "retry_count=0" in caplog.text
    assert "operation_name=projects/test/operations/123" in caplog.text
    assert "from_status=SUBMITTED" in caplog.text
    assert "to_status=RUNNING" in caplog.text


def test_poll_in_flight_chunks_prefers_task_id_when_descriptions_duplicate(
    tmp_path,
    monkeypatch,
    caplog,
):
    config = make_config(tmp_path)
    store = ProgressStore.load(config.progress_log_path)
    chunk = make_chunk("chunk-a", task_description="chunk-a_r0")
    store.append_event(
        chunk_id=chunk.chunk_id,
        tile_id=chunk.tile_id,
        utm_epsg=chunk.utm_epsg,
        year=chunk.year,
        source_name=chunk.source_name,
        batch_idx=chunk.batch_idx,
        num_points=chunk.num_points,
        task_description=chunk.task_description,
        task_id="task-current",
        operation_name="",
        drive_folder=config.drive_folder,
        drive_filename=f"{chunk.file_name_prefix}.csv",
        destination_uri=f"drive://{config.drive_folder}/{chunk.file_name_prefix}.csv",
        status="SUBMITTED",
        retry_count=0,
        submitted_at="2026-05-11T00:00:00+00:00",
        last_polled_at="",
        error_message="",
        partition_version=config.partition_version,
        event_timestamp="2026-05-11T00:00:00+00:00",
    )
    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.list_operations",
        lambda limit: [
            {
                "name": "projects/test/operations/old",
                "id": "task-old",
                "metadata": {"description": "chunk-a_r0"},
            },
            {
                "name": "projects/test/operations/current",
                "id": "task-current",
                "metadata": {"description": "chunk-a_r0"},
            },
        ],
    )
    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.translate_operation_status",
        lambda operation: ("RUNNING", ""),
    )
    caplog.set_level("INFO", logger="datapreparation.utils.gee.scheduler")

    poll_in_flight_chunks(
        progress=store,
        latest=store.latest_by_chunk([chunk]),
        config=config,
    )

    latest = store.latest_by_chunk([chunk])
    assert latest["chunk-a"].status == "RUNNING"
    assert latest["chunk-a"].operation_name == "projects/test/operations/current"
    assert latest["chunk-a"].task_id == "task-current"
    assert "operation_name=projects/test/operations/current" in caplog.text
    assert "from_status=SUBMITTED" in caplog.text
    assert "to_status=RUNNING" in caplog.text


def test_poll_in_flight_chunks_fails_ambiguous_description_without_task_id(
    tmp_path,
    monkeypatch,
    caplog,
):
    config = make_config(tmp_path)
    store = ProgressStore.load(config.progress_log_path)
    chunk = make_chunk("chunk-a", task_description="chunk-a_r0")
    store.append_event(
        chunk_id=chunk.chunk_id,
        tile_id=chunk.tile_id,
        utm_epsg=chunk.utm_epsg,
        year=chunk.year,
        source_name=chunk.source_name,
        batch_idx=chunk.batch_idx,
        num_points=chunk.num_points,
        task_description=chunk.task_description,
        task_id="",
        operation_name="",
        drive_folder=config.drive_folder,
        drive_filename=f"{chunk.file_name_prefix}.csv",
        destination_uri=f"drive://{config.drive_folder}/{chunk.file_name_prefix}.csv",
        status="SUBMITTED",
        retry_count=0,
        submitted_at="2026-05-11T00:00:00+00:00",
        last_polled_at="",
        error_message="",
        partition_version=config.partition_version,
        event_timestamp="2026-05-11T00:00:00+00:00",
    )
    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.list_operations",
        lambda limit: [
            {
                "name": "projects/test/operations/old",
                "id": "task-old",
                "metadata": {"description": "chunk-a_r0"},
            },
            {
                "name": "projects/test/operations/current",
                "id": "task-current",
                "metadata": {"description": "chunk-a_r0"},
            },
        ],
    )
    caplog.set_level("WARNING", logger="datapreparation.utils.gee.scheduler")

    poll_in_flight_chunks(
        progress=store,
        latest=store.latest_by_chunk([chunk]),
        config=config,
    )

    latest = store.latest_by_chunk([chunk])
    assert latest["chunk-a"].status == "FAILED"
    assert latest["chunk-a"].operation_name == ""
    assert latest["chunk-a"].error_message == "ambiguous operation description during poll"
    assert "phase=poll_operation_missing" in caplog.text
    assert "reason=operation_description_ambiguous_during_poll" in caplog.text
    assert "from_status=SUBMITTED" in caplog.text
    assert "to_status=FAILED" in caplog.text


def test_poll_in_flight_chunks_marks_missing_operation_as_failed(
    tmp_path,
    monkeypatch,
    caplog,
):
    config = make_config(tmp_path)
    store = ProgressStore.load(config.progress_log_path)
    chunk = make_chunk("chunk-a", task_description="chunk-a_r0")
    store.append_event(
        chunk_id=chunk.chunk_id,
        tile_id=chunk.tile_id,
        utm_epsg=chunk.utm_epsg,
        year=chunk.year,
        source_name=chunk.source_name,
        batch_idx=chunk.batch_idx,
        num_points=chunk.num_points,
        task_description=chunk.task_description,
        task_id="",
        operation_name="",
        drive_folder=config.drive_folder,
        drive_filename=f"{chunk.file_name_prefix}.csv",
        destination_uri=f"drive://{config.drive_folder}/{chunk.file_name_prefix}.csv",
        status="SUBMITTED",
        retry_count=0,
        submitted_at="2026-05-11T00:00:00+00:00",
        last_polled_at="",
        error_message="",
        partition_version=config.partition_version,
        event_timestamp="2026-05-11T00:00:00+00:00",
    )
    list_operation_calls: list[int | None] = []

    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.list_operations",
        lambda limit: list_operation_calls.append(limit) or [],
    )
    caplog.set_level("WARNING", logger="datapreparation.utils.gee.scheduler")

    latest = store.latest_by_chunk([chunk])
    poll_in_flight_chunks(progress=store, latest=latest, config=config)

    latest = store.latest_by_chunk([chunk])
    assert list_operation_calls == [None]
    assert latest["chunk-a"].status == "FAILED"
    assert latest["chunk-a"].error_message == "operation not found during poll"
    assert "phase=poll_operation_missing" in caplog.text
    assert "chunk_id=chunk-a" in caplog.text
    assert "year=2022" in caplog.text
    assert "source_name=Composite" in caplog.text
    assert "tile_id=UTM32632_n031_e107" in caplog.text
    assert "num_points=12" in caplog.text
    assert "retry_count=0" in caplog.text
    assert "operation_name=" in caplog.text
    assert "task_description=chunk-a_r0" in caplog.text
    assert "from_status=SUBMITTED" in caplog.text
    assert "to_status=FAILED" in caplog.text
    assert "reason=operation_not_found_during_poll" in caplog.text


def test_reconcile_in_flight_tasks_backfills_missing_operation_name(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    store = ProgressStore.load(config.progress_log_path)
    chunk = make_chunk("chunk-a", task_description="chunk-a_r0")
    store.append_event(
        chunk_id=chunk.chunk_id,
        tile_id=chunk.tile_id,
        utm_epsg=chunk.utm_epsg,
        year=chunk.year,
        source_name=chunk.source_name,
        batch_idx=chunk.batch_idx,
        num_points=chunk.num_points,
        task_description=chunk.task_description,
        task_id="task-a",
        operation_name="",
        drive_folder=config.drive_folder,
        drive_filename=f"{chunk.file_name_prefix}.csv",
        destination_uri=f"drive://{config.drive_folder}/{chunk.file_name_prefix}.csv",
        status="SUBMITTED",
        retry_count=0,
        submitted_at="2026-05-11T00:00:00+00:00",
        last_polled_at="",
        error_message="",
        partition_version=config.partition_version,
        event_timestamp="2026-05-11T00:00:00+00:00",
    )

    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.list_operations",
        lambda limit: [
            {
                "name": "projects/test/operations/123",
                "metadata": {"description": "chunk-a_r0"},
            }
        ],
    )
    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.translate_operation_status",
        lambda operation: ("RUNNING", ""),
    )

    reconcile_in_flight_tasks(progress=store, config=config)
    latest = store.latest_by_chunk([chunk])

    assert latest["chunk-a"].status == "RUNNING"
    assert latest["chunk-a"].operation_name == "projects/test/operations/123"


def test_reconcile_in_flight_tasks_logs_lookup_failure_with_chunk_context(
    tmp_path,
    monkeypatch,
    caplog,
):
    config = make_config(tmp_path)
    store = ProgressStore.load(config.progress_log_path)
    chunk = make_chunk("chunk-a")
    store.append_event(
        chunk_id=chunk.chunk_id,
        tile_id=chunk.tile_id,
        utm_epsg=chunk.utm_epsg,
        year=chunk.year,
        source_name=chunk.source_name,
        batch_idx=chunk.batch_idx,
        num_points=chunk.num_points,
        task_description=chunk.task_description,
        task_id="task-a",
        operation_name="operations/a",
        drive_folder=config.drive_folder,
        drive_filename=f"{chunk.file_name_prefix}.csv",
        destination_uri=f"drive://{config.drive_folder}/{chunk.file_name_prefix}.csv",
        status="SUBMITTED",
        retry_count=0,
        submitted_at="2026-05-11T00:00:00+00:00",
        last_polled_at="",
        error_message="",
        partition_version=config.partition_version,
        event_timestamp="2026-05-11T00:00:00+00:00",
    )
    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.get_operation",
        lambda operation_name: (_ for _ in ()).throw(RuntimeError("lookup failed")),
    )
    caplog.set_level("WARNING", logger="datapreparation.utils.gee.scheduler")

    reconcile_in_flight_tasks(progress=store, config=config)

    latest = store.latest_by_chunk([chunk])
    assert latest["chunk-a"].status == "FAILED"
    assert latest["chunk-a"].error_message == "lookup failed"
    assert "phase=reconcile_lookup_failed" in caplog.text
    assert "chunk_id=chunk-a" in caplog.text
    assert "year=2022" in caplog.text
    assert "source_name=Composite" in caplog.text
    assert "tile_id=UTM32632_n031_e107" in caplog.text
    assert "num_points=12" in caplog.text
    assert "retry_count=0" in caplog.text
    assert "operation_name=operations/a" in caplog.text
    assert "from_status=SUBMITTED" in caplog.text
    assert "to_status=FAILED" in caplog.text
    assert "error=lookup failed" in caplog.text


def test_reconcile_in_flight_tasks_logs_operation_missing_with_chunk_context(
    tmp_path,
    monkeypatch,
    caplog,
):
    config = make_config(tmp_path)
    store = ProgressStore.load(config.progress_log_path)
    chunk = make_chunk("chunk-a", task_description="chunk-a_r0")
    store.append_event(
        chunk_id=chunk.chunk_id,
        tile_id=chunk.tile_id,
        utm_epsg=chunk.utm_epsg,
        year=chunk.year,
        source_name=chunk.source_name,
        batch_idx=chunk.batch_idx,
        num_points=chunk.num_points,
        task_description=chunk.task_description,
        task_id="task-a",
        operation_name="",
        drive_folder=config.drive_folder,
        drive_filename=f"{chunk.file_name_prefix}.csv",
        destination_uri=f"drive://{config.drive_folder}/{chunk.file_name_prefix}.csv",
        status="SUBMITTED",
        retry_count=0,
        submitted_at="2026-05-11T00:00:00+00:00",
        last_polled_at="",
        error_message="",
        partition_version=config.partition_version,
        event_timestamp="2026-05-11T00:00:00+00:00",
    )
    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.list_operations",
        lambda limit: [],
    )
    caplog.set_level("WARNING", logger="datapreparation.utils.gee.scheduler")

    reconcile_in_flight_tasks(progress=store, config=config)

    latest = store.latest_by_chunk([chunk])
    assert latest["chunk-a"].status == "FAILED"
    assert latest["chunk-a"].error_message == "operation not found during reconcile"
    assert "phase=reconcile_operation_missing" in caplog.text
    assert "chunk_id=chunk-a" in caplog.text
    assert "year=2022" in caplog.text
    assert "source_name=Composite" in caplog.text
    assert "tile_id=UTM32632_n031_e107" in caplog.text
    assert "num_points=12" in caplog.text
    assert "retry_count=0" in caplog.text
    assert "operation_name=" in caplog.text
    assert "task_description=chunk-a_r0" in caplog.text
    assert "from_status=SUBMITTED" in caplog.text
    assert "to_status=FAILED" in caplog.text
    assert "reason=operation_not_found_during_reconcile" in caplog.text


def test_reschedule_failed_chunks_logs_permanent_failure_with_chunk_context(tmp_path, caplog):
    config = make_config(tmp_path, retry_budget=1)
    store = ProgressStore.load(config.progress_log_path)
    chunk = make_chunk("chunk-a")
    store.append_event(
        chunk_id=chunk.chunk_id,
        tile_id=chunk.tile_id,
        utm_epsg=chunk.utm_epsg,
        year=chunk.year,
        source_name=chunk.source_name,
        batch_idx=chunk.batch_idx,
        num_points=chunk.num_points,
        task_description=chunk.task_description,
        task_id="task-a",
        operation_name="operations/a",
        drive_folder=config.drive_folder,
        drive_filename=f"{chunk.file_name_prefix}.csv",
        destination_uri=f"drive://{config.drive_folder}/{chunk.file_name_prefix}.csv",
        status="FAILED",
        retry_count=1,
        submitted_at="2026-05-11T00:00:00+00:00",
        last_polled_at="2026-05-11T00:01:00+00:00",
        error_message="quota exceeded",
        partition_version=config.partition_version,
        event_timestamp="2026-05-11T00:01:00+00:00",
    )
    caplog.set_level("ERROR", logger="datapreparation.utils.gee.scheduler")

    reschedule_failed_chunks(
        progress=store,
        latest=store.latest_by_chunk([chunk]),
        config=config,
    )

    latest = store.latest_by_chunk([chunk])
    assert latest["chunk-a"].status == "PERMANENT_FAILED"
    assert "phase=permanent_failure" in caplog.text
    assert "chunk_id=chunk-a" in caplog.text
    assert "year=2022" in caplog.text
    assert "source_name=Composite" in caplog.text
    assert "tile_id=UTM32632_n031_e107" in caplog.text
    assert "num_points=12" in caplog.text
    assert "retry_count=1" in caplog.text
    assert "operation_name=operations/a" in caplog.text
    assert "from_status=FAILED" in caplog.text
    assert "to_status=PERMANENT_FAILED" in caplog.text


def test_progress_append_does_not_emit_business_log(tmp_path, caplog):
    store = ProgressStore.load(tmp_path / "progress.csv")
    caplog.set_level("DEBUG", logger="datapreparation.utils.gee.progress")

    store.append_event(
        chunk_id="chunk-a",
        tile_id="tile-a",
        utm_epsg=32632,
        year=2022,
        source_name="Composite",
        batch_idx=0,
        num_points=5,
        task_description="chunk-a_r0",
        task_id="task-a",
        operation_name="operations/a",
        drive_folder="gee_step6",
        drive_filename="chunk-a_r0.csv",
        destination_uri="drive://gee_step6/chunk-a_r0.csv",
        status="SUBMITTED",
        retry_count=0,
        submitted_at="2026-05-11T00:00:00+00:00",
        last_polled_at="",
        error_message="",
        partition_version="partition-v1",
        event_timestamp="2026-05-11T00:00:00+00:00",
    )

    assert "phase=progress_append" not in caplog.text


def test_all_chunks_terminal_and_log_summary(tmp_path, caplog):
    config = make_config(tmp_path)
    store = ProgressStore.load(config.progress_log_path)
    chunk_a = make_chunk("chunk-a")
    chunk_b = make_chunk("chunk-b")

    store.append_event(
        chunk_id=chunk_a.chunk_id,
        tile_id=chunk_a.tile_id,
        utm_epsg=chunk_a.utm_epsg,
        year=chunk_a.year,
        source_name=chunk_a.source_name,
        batch_idx=chunk_a.batch_idx,
        num_points=chunk_a.num_points,
        task_description=chunk_a.task_description,
        task_id="task-a",
        operation_name="operations/a",
        drive_folder=config.drive_folder,
        drive_filename=f"{chunk_a.file_name_prefix}.csv",
        destination_uri=f"drive://{config.drive_folder}/{chunk_a.file_name_prefix}.csv",
        status="SUCCEEDED",
        retry_count=0,
        submitted_at="2026-05-11T00:00:00+00:00",
        last_polled_at="2026-05-11T00:01:00+00:00",
        error_message="",
        partition_version=config.partition_version,
        event_timestamp="2026-05-11T00:01:00+00:00",
    )
    store.append_event(
        chunk_id=chunk_b.chunk_id,
        tile_id=chunk_b.tile_id,
        utm_epsg=chunk_b.utm_epsg,
        year=chunk_b.year,
        source_name=chunk_b.source_name,
        batch_idx=chunk_b.batch_idx,
        num_points=chunk_b.num_points,
        task_description=chunk_b.task_description,
        task_id="task-b",
        operation_name="operations/b",
        drive_folder=config.drive_folder,
        drive_filename=f"{chunk_b.file_name_prefix}.csv",
        destination_uri=f"drive://{config.drive_folder}/{chunk_b.file_name_prefix}.csv",
        status="PERMANENT_FAILED",
        retry_count=2,
        submitted_at="2026-05-11T00:00:00+00:00",
        last_polled_at="2026-05-11T00:01:00+00:00",
        error_message="quota",
        partition_version=config.partition_version,
        event_timestamp="2026-05-11T00:01:00+00:00",
    )

    latest = store.latest_by_chunk([chunk_a, chunk_b])
    assert all_chunks_terminal(chunks=[chunk_a, chunk_b], latest=latest) is True

    caplog.set_level("INFO")
    log_summary(progress=store, chunks=[chunk_a, chunk_b])
    assert "SUCCEEDED=1" in caplog.text
    assert "PERMANENT_FAILED=1" in caplog.text
