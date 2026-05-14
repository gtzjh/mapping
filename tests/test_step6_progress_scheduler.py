from __future__ import annotations

import csv
from types import SimpleNamespace

import pytest

from datapreparation.utils.gee.progress import (
    PROGRESS_COLUMNS,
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
    run_scheduler,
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
        "submit_sleep_seconds": 1,
        "poll_interval_seconds": 0,
        "poll_transient_retry_limit": 10,
        "poll_transient_backoff_seconds": 5.0,
        "operations_list_limit": 500,
        "partition_version": "partition-v1",
        "progress_log_path": tmp_path / "step6_progress.csv",
        "drive_folder": "gee_step6",
        "source_names": ("GSE", "DEM"),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def write_progress_csv(path, rows, *, fieldnames=PROGRESS_COLUMNS):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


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


def test_progress_store_rejects_empty_partition_version_rows(tmp_path):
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
        partition_version="",
        event_timestamp="2026-05-11T00:00:00+00:00",
    )

    reloaded = ProgressStore.load(tmp_path / "progress.csv")

    with pytest.raises(ValueError, match=r"delete progress\.csv and rerun"):
        reloaded.assert_partition_version_consistent("partition-v1")


def test_progress_store_partition_mismatch_error_is_actionable(tmp_path):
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

    with pytest.raises(ValueError, match=r"delete progress\.csv and rerun"):
        store.assert_partition_version_consistent("partition-v2")


def test_progress_store_load_skips_malformed_rows_by_default(tmp_path, caplog):
    progress_path = tmp_path / "progress.csv"
    write_progress_csv(
        progress_path,
        [
            {
                "chunk_id": "chunk-a",
                "tile_id": "tile-a",
                "utm_epsg": "32632",
                "year": "2022",
                "source_name": "DEM",
                "batch_idx": "0",
                "num_points": "5",
                "task_description": "chunk-a_r0",
                "task_id": "task-a",
                "operation_name": "operations/a",
                "drive_folder": "gee_step6",
                "drive_filename": "chunk-a_r0.csv",
                "destination_uri": "drive://gee_step6/chunk-a_r0.csv",
                "status": "SUBMITTED",
                "retry_count": "0",
                "submitted_at": "2026-05-11T00:00:00+00:00",
                "last_polled_at": "",
                "error_message": "",
                "partition_version": "partition-v1",
                "event_timestamp": "2026-05-11T00:00:00+00:00",
            },
            {
                "chunk_id": "chunk-b",
                "tile_id": "tile-b",
                "utm_epsg": "32632",
                "year": "",
                "source_name": "DEM",
                "batch_idx": "0",
                "num_points": "5",
                "task_description": "chunk-b_r0",
                "task_id": "task-b",
                "operation_name": "operations/b",
                "drive_folder": "gee_step6",
                "drive_filename": "chunk-b_r0.csv",
                "destination_uri": "drive://gee_step6/chunk-b_r0.csv",
                "status": "SUBMITTED",
                "retry_count": "0",
                "submitted_at": "2026-05-11T00:00:00+00:00",
                "last_polled_at": "",
                "error_message": "",
                "partition_version": "partition-v1",
                "event_timestamp": "2026-05-11T00:00:00+00:00",
            },
        ],
    )
    caplog.set_level("WARNING", logger="datapreparation.utils.gee.progress")

    store = ProgressStore.load(progress_path)

    assert [event.chunk_id for event in store.events] == ["chunk-a"]
    assert "phase=progress_load_skip_bad_row" in caplog.text
    assert "bad_row_count=1" in caplog.text


def test_progress_store_load_raises_on_first_malformed_row_in_strict_mode(tmp_path):
    progress_path = tmp_path / "progress.csv"
    write_progress_csv(
        progress_path,
        [
            {
                "chunk_id": "chunk-a",
                "tile_id": "tile-a",
                "utm_epsg": "32632",
                "year": "",
                "source_name": "DEM",
                "batch_idx": "0",
                "num_points": "5",
                "task_description": "chunk-a_r0",
                "task_id": "task-a",
                "operation_name": "operations/a",
                "drive_folder": "gee_step6",
                "drive_filename": "chunk-a_r0.csv",
                "destination_uri": "drive://gee_step6/chunk-a_r0.csv",
                "status": "SUBMITTED",
                "retry_count": "0",
                "submitted_at": "2026-05-11T00:00:00+00:00",
                "last_polled_at": "",
                "error_message": "",
                "partition_version": "partition-v1",
                "event_timestamp": "2026-05-11T00:00:00+00:00",
            }
        ],
    )

    with pytest.raises(ValueError, match="year"):
        ProgressStore.load(progress_path, strict=True)


def test_progress_store_load_rejects_more_than_50_bad_rows(tmp_path):
    progress_path = tmp_path / "progress.csv"
    rows = []
    for index in range(51):
        rows.append(
            {
                "chunk_id": f"chunk-{index}",
                "tile_id": "tile-a",
                "utm_epsg": "32632",
                "year": "",
                "source_name": "DEM",
                "batch_idx": "0",
                "num_points": "5",
                "task_description": f"chunk-{index}_r0",
                "task_id": f"task-{index}",
                "operation_name": f"operations/{index}",
                "drive_folder": "gee_step6",
                "drive_filename": f"chunk-{index}_r0.csv",
                "destination_uri": f"drive://gee_step6/chunk-{index}_r0.csv",
                "status": "SUBMITTED",
                "retry_count": "0",
                "submitted_at": "2026-05-11T00:00:00+00:00",
                "last_polled_at": "",
                "error_message": "",
                "partition_version": "partition-v1",
                "event_timestamp": "2026-05-11T00:00:00+00:00",
            }
        )
    write_progress_csv(progress_path, rows)

    with pytest.raises(ValueError, match="more than 50 malformed progress rows"):
        ProgressStore.load(progress_path)


def test_progress_store_load_reads_old_csv_without_next_retry_at_column(tmp_path):
    progress_path = tmp_path / "progress.csv"
    fieldnames = tuple(column for column in PROGRESS_COLUMNS if column != "next_retry_at")
    write_progress_csv(
        progress_path,
        [
            {
                "chunk_id": "chunk-a",
                "tile_id": "tile-a",
                "utm_epsg": "32632",
                "year": "2022",
                "source_name": "DEM",
                "batch_idx": "0",
                "num_points": "5",
                "task_description": "chunk-a_r0",
                "task_id": "task-a",
                "operation_name": "operations/a",
                "drive_folder": "gee_step6",
                "drive_filename": "chunk-a_r0.csv",
                "destination_uri": "drive://gee_step6/chunk-a_r0.csv",
                "status": "FAILED",
                "retry_count": "1",
                "submitted_at": "2026-05-11T00:00:00+00:00",
                "last_polled_at": "2026-05-11T00:01:00+00:00",
                "error_message": "quota",
                "partition_version": "partition-v1",
                "event_timestamp": "2026-05-11T00:01:00+00:00",
            }
        ],
        fieldnames=fieldnames,
    )

    store = ProgressStore.load(progress_path)

    assert len(store.events) == 1
    assert store.events[0].next_retry_at == ""


def test_progress_store_round_trips_next_retry_at_column(tmp_path):
    progress_path = tmp_path / "progress.csv"
    store = ProgressStore.load(progress_path)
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
        status="FAILED",
        retry_count=1,
        next_retry_at="2026-05-11T00:05:00+00:00",
        submitted_at="2026-05-11T00:00:00+00:00",
        last_polled_at="2026-05-11T00:01:00+00:00",
        error_message="quota",
        partition_version="partition-v1",
        event_timestamp="2026-05-11T00:01:00+00:00",
    )

    reloaded = ProgressStore.load(progress_path)

    assert reloaded.events[0].next_retry_at == "2026-05-11T00:05:00+00:00"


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
        next_retry_at="",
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


def test_poll_in_flight_chunks_retries_transient_errors_without_appending_failed(
    tmp_path,
    monkeypatch,
    caplog,
):
    config = make_config(
        tmp_path,
        poll_transient_retry_limit=2,
        poll_transient_backoff_seconds=0.0,
    )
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
    get_operation_attempts = {"count": 0}
    sleep_calls: list[float] = []

    def fake_get_operation(_operation_name: str) -> dict[str, str]:
        get_operation_attempts["count"] += 1
        if get_operation_attempts["count"] == 1:
            raise ConnectionError("deadline exceeded")
        return {"name": "operations/a"}

    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.get_operation",
        fake_get_operation,
    )
    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.translate_operation_status",
        lambda operation: ("RUNNING", ""),
    )
    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.time.sleep",
        lambda seconds: sleep_calls.append(seconds),
    )
    caplog.set_level("WARNING", logger="datapreparation.utils.gee.scheduler")

    latest = store.latest_by_chunk([chunk])
    poll_in_flight_chunks(progress=store, latest=latest, config=config)
    latest = store.latest_by_chunk([chunk])

    assert latest["chunk-a"].status == "SUBMITTED"
    assert len(store.events) == 1
    assert sleep_calls == [0.0]
    assert "phase=poll_transient_error" in caplog.text

    poll_in_flight_chunks(progress=store, latest=latest, config=config)
    latest = store.latest_by_chunk([chunk])

    assert latest["chunk-a"].status == "RUNNING"
    assert latest["chunk-a"].error_message == ""
    assert len(store.events) == 2


def test_poll_in_flight_chunks_escalates_after_transient_retry_budget(
    tmp_path,
    monkeypatch,
):
    config = make_config(
        tmp_path,
        poll_transient_retry_limit=2,
        poll_transient_backoff_seconds=0.0,
    )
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
        lambda _operation_name: (_ for _ in ()).throw(ConnectionError("timed out")),
    )
    monkeypatch.setattr("datapreparation.utils.gee.scheduler.time.sleep", lambda _seconds: None)

    for _ in range(3):
        poll_in_flight_chunks(
            progress=store,
            latest=store.latest_by_chunk([chunk]),
            config=config,
        )

    latest = store.latest_by_chunk([chunk])
    assert latest["chunk-a"].status == "FAILED"
    assert "poll exceeded transient retry budget" in latest["chunk-a"].error_message


def test_reconcile_in_flight_tasks_retries_transient_errors_without_appending_failed(
    tmp_path,
    monkeypatch,
):
    config = make_config(
        tmp_path,
        poll_transient_retry_limit=2,
        poll_transient_backoff_seconds=0.0,
    )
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
    get_operation_attempts = {"count": 0}

    def fake_get_operation(_operation_name: str) -> dict[str, str]:
        get_operation_attempts["count"] += 1
        if get_operation_attempts["count"] == 1:
            raise ConnectionError("quota temporarily exceeded")
        return {"name": "operations/a"}

    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.get_operation",
        fake_get_operation,
    )
    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.translate_operation_status",
        lambda operation: ("RUNNING", ""),
    )
    monkeypatch.setattr("datapreparation.utils.gee.scheduler.time.sleep", lambda _seconds: None)

    reconcile_in_flight_tasks(progress=store, config=config)
    latest = store.latest_by_chunk([chunk])
    assert latest["chunk-a"].status == "SUBMITTED"
    assert len(store.events) == 1

    reconcile_in_flight_tasks(progress=store, config=config)
    latest = store.latest_by_chunk([chunk])
    assert latest["chunk-a"].status == "RUNNING"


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
    assert list_operation_calls == [config.operations_list_limit]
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


def test_poll_in_flight_chunks_lists_operations_once_for_multiple_missing_names(
    tmp_path,
    monkeypatch,
):
    config = make_config(tmp_path, operations_list_limit=17)
    store = ProgressStore.load(config.progress_log_path)
    chunk_a = make_chunk("chunk-a", task_description="chunk-a_r0")
    chunk_b = make_chunk("chunk-b", task_description="chunk-b_r0")

    for chunk in (chunk_a, chunk_b):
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

    list_operation_calls: list[int] = []
    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.list_operations",
        lambda limit: list_operation_calls.append(limit) or [
            {
                "name": "projects/test/operations/123",
                "id": "task-a",
                "metadata": {"description": "chunk-a_r0"},
            },
            {
                "name": "projects/test/operations/456",
                "id": "task-b",
                "metadata": {"description": "chunk-b_r0"},
            },
        ],
    )
    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.translate_operation_status",
        lambda operation: ("RUNNING", ""),
    )

    poll_in_flight_chunks(
        progress=store,
        latest=store.latest_by_chunk([chunk_a, chunk_b]),
        config=config,
    )

    latest = store.latest_by_chunk([chunk_a, chunk_b])
    assert list_operation_calls == [17]
    assert latest["chunk-a"].operation_name == "projects/test/operations/123"
    assert latest["chunk-b"].operation_name == "projects/test/operations/456"


def test_poll_in_flight_chunks_keeps_ambiguous_description_in_flight(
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
    assert latest["chunk-a"].status == "SUBMITTED"
    assert latest["chunk-a"].operation_name == ""
    assert latest["chunk-a"].error_message == ""
    assert len(store.events) == 1
    assert "phase=poll_operation_missing" in caplog.text
    assert "reason=operation_description_ambiguous_during_poll" in caplog.text
    assert "from_status=SUBMITTED" in caplog.text
    assert "to_status=SUBMITTED" in caplog.text


def test_poll_in_flight_chunks_keeps_missing_operation_in_flight(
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
    assert list_operation_calls == [config.operations_list_limit]
    assert latest["chunk-a"].status == "SUBMITTED"
    assert latest["chunk-a"].operation_name == ""
    assert len(store.events) == 1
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
    assert "to_status=SUBMITTED" in caplog.text
    assert "reason=operation_not_found_during_poll" in caplog.text


def test_poll_in_flight_chunks_handles_transient_list_operations_without_crashing(
    tmp_path,
    monkeypatch,
    caplog,
):
    config = make_config(
        tmp_path,
        poll_transient_retry_limit=2,
        poll_transient_backoff_seconds=0.0,
    )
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
    list_attempts = {"count": 0}

    def fake_list_operations(*, limit):
        del limit
        list_attempts["count"] += 1
        if list_attempts["count"] == 1:
            raise ConnectionError("deadline exceeded")
        return [
            {
                "name": "projects/test/operations/123",
                "id": "task-a",
                "metadata": {"description": "chunk-a_r0"},
            }
        ]

    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.list_operations",
        fake_list_operations,
    )
    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.translate_operation_status",
        lambda operation: ("RUNNING", ""),
    )
    monkeypatch.setattr("datapreparation.utils.gee.scheduler.time.sleep", lambda _seconds: None)
    caplog.set_level("WARNING", logger="datapreparation.utils.gee.scheduler")

    poll_in_flight_chunks(progress=store, latest=store.latest_by_chunk([chunk]), config=config)
    latest = store.latest_by_chunk([chunk])
    assert latest["chunk-a"].status == "SUBMITTED"
    assert len(store.events) == 1
    assert "phase=poll_list_transient_error" in caplog.text

    poll_in_flight_chunks(progress=store, latest=store.latest_by_chunk([chunk]), config=config)
    latest = store.latest_by_chunk([chunk])
    assert latest["chunk-a"].status == "RUNNING"
    assert latest["chunk-a"].operation_name == "projects/test/operations/123"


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


def test_reconcile_in_flight_tasks_keeps_missing_operation_in_flight(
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
    assert latest["chunk-a"].status == "SUBMITTED"
    assert latest["chunk-a"].operation_name == ""
    assert len(store.events) == 1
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
    assert "to_status=SUBMITTED" in caplog.text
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


def test_reschedule_failed_chunks_sets_next_retry_at_and_submit_waits_for_backoff(
    tmp_path,
    monkeypatch,
):
    config = make_config(
        tmp_path,
        retry_budget=3,
        submit_sleep_seconds=1,
        max_concurrent_tasks=1,
    )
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
        retry_count=2,
        submitted_at="2026-05-11T00:00:00+00:00",
        last_polled_at="2026-05-11T00:01:00+00:00",
        error_message="quota exceeded",
        partition_version=config.partition_version,
        event_timestamp="2026-05-11T00:01:00+00:00",
    )
    submitted_chunk_ids: list[str] = []
    current_time = {"value": "2026-05-11T00:00:00+00:00"}

    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler._utc_now_iso",
        lambda: current_time["value"],
    )
    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.submit_drive_export",
        lambda *, chunk, config: submitted_chunk_ids.append(chunk.chunk_id)
        or SimpleNamespace(
            task_id=f"task-{chunk.chunk_id}",
            operation_name=f"operations/{chunk.chunk_id}",
            task_description=chunk.task_description,
            drive_filename=f"{chunk.file_name_prefix}.csv",
            destination_uri=f"drive://{config.drive_folder}/{chunk.file_name_prefix}.csv",
        ),
    )

    latest = store.latest_by_chunk([chunk])
    reschedule_failed_chunks(progress=store, latest=latest, config=config)
    latest = store.latest_by_chunk([chunk])

    assert latest["chunk-a"].status == "NEW"
    assert latest["chunk-a"].retry_count == 3
    assert latest["chunk-a"].next_retry_at == "2026-05-11T00:00:08+00:00"

    submit_pending_chunks(progress=store, chunks=[chunk], latest=latest, config=config)
    assert submitted_chunk_ids == []

    current_time["value"] = "2026-05-11T00:00:09+00:00"
    latest = store.latest_by_chunk([chunk])
    submit_pending_chunks(progress=store, chunks=[chunk], latest=latest, config=config)
    assert submitted_chunk_ids == ["chunk-a"]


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


def test_run_scheduler_polls_orphan_in_flight_chunks_until_terminal(
    tmp_path,
    monkeypatch,
):
    config = make_config(tmp_path, poll_interval_seconds=0, source_names=())
    store = ProgressStore.load(config.progress_log_path)
    orphan_chunk = make_chunk("orphan-a")
    store.append_event(
        chunk_id=orphan_chunk.chunk_id,
        tile_id=orphan_chunk.tile_id,
        utm_epsg=orphan_chunk.utm_epsg,
        year=orphan_chunk.year,
        source_name=orphan_chunk.source_name,
        batch_idx=orphan_chunk.batch_idx,
        num_points=orphan_chunk.num_points,
        task_description=orphan_chunk.task_description,
        task_id="task-orphan",
        operation_name="operations/orphan-a",
        drive_folder=config.drive_folder,
        drive_filename=f"{orphan_chunk.file_name_prefix}.csv",
        destination_uri=f"drive://{config.drive_folder}/{orphan_chunk.file_name_prefix}.csv",
        status="SUBMITTED",
        retry_count=0,
        submitted_at="2026-05-11T00:00:00+00:00",
        last_polled_at="",
        error_message="",
        partition_version=config.partition_version,
        event_timestamp="2026-05-11T00:00:00+00:00",
    )
    translated_statuses = iter([("RUNNING", ""), ("SUCCEEDED", "")])

    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.initialize_ee",
        lambda _config: None,
    )
    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.read_input_points",
        lambda _config: [],
    )
    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.build_chunks",
        lambda **kwargs: [],
    )
    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.ProgressStore.load",
        lambda _path: store,
    )
    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.get_operation",
        lambda operation_name: {"name": operation_name},
    )
    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.translate_operation_status",
        lambda operation: next(translated_statuses),
    )
    monkeypatch.setattr(
        "datapreparation.utils.gee.scheduler.submit_drive_export",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("orphan chunks must not submit")),
    )

    run_scheduler(config)

    latest = store.latest_by_chunk([orphan_chunk])
    assert latest["orphan-a"].status == "SUCCEEDED"
