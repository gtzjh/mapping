from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest

from datapreparation.gee._logging import Step6LoggerManager
from datapreparation.gee.models import Chunk, ProgressEvent, SubmittedTask, Tile
from datapreparation.gee.progress import (
    PROGRESS_COLUMNS,
    ProgressStore,
    is_terminal,
    should_retry,
)
import datapreparation.gee.scheduler as scheduler


@dataclass(frozen=True)
class _ColumnConfig:
    latitude: str = "decimalLatitude"
    longitude: str = "decimalLongitude"


@dataclass(frozen=True)
class _Config:
    progress_log_path: Path
    input_df: pd.DataFrame | None = None
    columns: _ColumnConfig = _ColumnConfig()
    partition_version: str = "partition-v1"
    drive_folder: str = "gee_step6"
    max_concurrent_tasks: int = 2
    poll_interval_seconds: int = 0
    submit_sleep_seconds: int = 0
    retry_budget: int = 1
    operations_list_limit: int = 500
    poll_transient_retry_limit: int = 1
    poll_transient_backoff_seconds: float = 0.0


def _chunk(chunk_id: str = "chunk_a") -> Chunk:
    tile = Tile("UTM32648_n031_e107", 32648, 31, 107, 1.0)
    return Chunk(
        chunk_id=chunk_id,
        tile=tile,
        batch_idx=0,
        retry_count=0,
        num_points=1,
        points_df=pd.DataFrame(
            [
                {
                    "gbifID": "p1",
                    "decimalLatitude": 31.1,
                    "decimalLongitude": 107.1,
                }
            ]
        ),
    )


def _event(
    *,
    chunk_id: str = "chunk_a",
    status: str = "NEW",
    retry_count: int = 0,
    partition_version: str = "partition-v1",
    operation_name: str = "",
) -> ProgressEvent:
    return ProgressEvent(
        chunk_id=chunk_id,
        tile_id="UTM32648_n031_e107",
        utm_epsg=32648,
        batch_idx=0,
        num_points=1,
        task_description=f"{chunk_id}_r{retry_count}",
        task_id="task-1" if operation_name else "",
        operation_name=operation_name,
        drive_folder="gee_step6",
        drive_filename=f"{chunk_id}.csv",
        destination_uri=f"drive://gee_step6/{chunk_id}.csv",
        status=status,  # type: ignore[arg-type]
        retry_count=retry_count,
        next_retry_at="",
        submitted_at="2026-05-19T00:00:00+00:00",
        last_polled_at="",
        error_message="",
        partition_version=partition_version,
        event_timestamp="2026-05-19T00:00:00+00:00",
    )


def test_progress_store_appends_loads_latest_and_checks_partition(
    tmp_path: Path,
) -> None:
    path = tmp_path / "progress.csv"
    store = ProgressStore.load(path)

    store.append_event(_event(status="NEW"))
    store.append_event(_event(status="SUBMITTED", operation_name="operations/op-1"))

    loaded = ProgressStore.load(path)

    assert "year" not in PROGRESS_COLUMNS
    assert "crawl_name" not in PROGRESS_COLUMNS
    assert len(loaded.events) == 2
    assert loaded.latest_by_chunk(["chunk_a"])["chunk_a"].status == "SUBMITTED"
    loaded.assert_partition_version_consistent("partition-v1")
    with pytest.raises(ValueError, match="partition_version mismatch"):
        loaded.assert_partition_version_consistent("partition-v2")


def test_progress_store_skips_malformed_rows_when_not_strict(tmp_path: Path) -> None:
    path = tmp_path / "progress.csv"
    path.write_text(
        "chunk_id,tile_id,utm_epsg,batch_idx,num_points,"
        "task_description,task_id,operation_name,drive_folder,drive_filename,"
        "destination_uri,status,retry_count,next_retry_at,submitted_at,last_polled_at,"
        "error_message,partition_version,event_timestamp\n"
        "bad,UTM,not-int,0,1,bad_r0,,,folder,file.csv,drive://x,NEW,0,,,,pv,now\n",
        encoding="utf-8",
    )

    assert ProgressStore.load(path).events == []
    with pytest.raises(ValueError, match="Malformed progress row"):
        ProgressStore.load(path, strict=True)


def test_terminal_and_retry_helpers(tmp_path: Path) -> None:
    config = _Config(progress_log_path=tmp_path / "progress.csv", retry_budget=2)

    assert is_terminal("SUCCEEDED")
    assert is_terminal("CANCELLED")
    assert is_terminal("PERMANENT_FAILED")
    assert should_retry(_event(status="FAILED", retry_count=1), config)
    assert not should_retry(_event(status="FAILED", retry_count=2), config)
    assert not should_retry(_event(status="RUNNING", retry_count=0), config)


def test_submit_pending_chunks_respects_concurrency_and_writes_submitted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    progress = ProgressStore(tmp_path / "progress.csv", [])
    chunks = [_chunk("chunk_a"), _chunk("chunk_b"), _chunk("chunk_c")]
    submitted: list[str] = []
    manager = Step6LoggerManager()
    log_path = tmp_path / "step6.log"

    def fake_submit_drive_export(*, chunk: Chunk, config: _Config) -> SubmittedTask:
        submitted.append(chunk.chunk_id)
        return SubmittedTask(
            chunk_id=chunk.chunk_id,
            task_id=f"task-{chunk.chunk_id}",
            operation_name=f"operations/{chunk.chunk_id}",
            task_description=chunk.task_description,
            drive_folder=config.drive_folder,
            drive_filename=chunk.drive_filename,
            destination_uri=f"drive://{config.drive_folder}/{chunk.drive_filename}",
            retry_count=0,
        )

    monkeypatch.setattr(scheduler, "submit_drive_export", fake_submit_drive_export)
    monkeypatch.setattr(scheduler.time, "sleep", lambda _seconds: None)

    try:
        manager.configure(log_path=log_path)
        scheduler.submit_pending_chunks(
            progress=progress,
            chunks=chunks,
            latest={},
            config=_Config(progress_log_path=progress.path, max_concurrent_tasks=2),
        )

        assert submitted == ["chunk_a", "chunk_b"]
        assert [event.status for event in progress.events] == [
            "SUBMITTED",
            "SUBMITTED",
        ]
        log_text = log_path.read_text(encoding="utf-8")
        assert (
            "chunk_id=chunk_a num_points=1 attempt=1 status=chunk_submitted"
            in log_text
        )
        assert (
            "chunk_id=chunk_b num_points=1 attempt=1 status=chunk_submitted"
            in log_text
        )
    finally:
        manager.teardown()


def test_poll_in_flight_chunks_updates_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    progress = ProgressStore(
        tmp_path / "progress.csv", [_event(status="SUBMITTED", operation_name="op")]
    )
    latest = {"chunk_a": progress.events[0]}
    manager = Step6LoggerManager()
    log_path = tmp_path / "step6.log"

    monkeypatch.setattr(
        scheduler,
        "get_operation",
        lambda operation_name: {"metadata": {"state": "SUCCEEDED"}},
    )

    try:
        manager.configure(log_path=log_path)
        scheduler.poll_in_flight_chunks(
            progress=progress,
            latest=latest,
            config=_Config(progress_log_path=progress.path),
        )

        assert progress.events[-1].status == "SUCCEEDED"
        assert (
            "chunk_id=chunk_a num_points=1 attempt=1 status=SUCCEEDED"
            in log_path.read_text(encoding="utf-8")
        )
    finally:
        manager.teardown()


def test_reconcile_in_flight_tasks_logs_succeeded_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    progress = ProgressStore(
        tmp_path / "progress.csv", [_event(status="SUBMITTED", operation_name="op")]
    )
    manager = Step6LoggerManager()
    log_path = tmp_path / "step6.log"

    monkeypatch.setattr(
        scheduler,
        "get_operation",
        lambda operation_name: {"metadata": {"state": "SUCCEEDED"}},
    )

    try:
        manager.configure(log_path=log_path)
        scheduler.reconcile_in_flight_tasks(
            progress=progress,
            config=_Config(progress_log_path=progress.path),
        )

        assert progress.events[-1].status == "SUCCEEDED"
        assert (
            "chunk_id=chunk_a num_points=1 attempt=1 status=SUCCEEDED"
            in log_path.read_text(encoding="utf-8")
        )
    finally:
        manager.teardown()


def test_reschedule_failed_chunks_marks_retry_or_permanent(tmp_path: Path) -> None:
    progress = ProgressStore(tmp_path / "progress.csv", [])

    scheduler.reschedule_failed_chunks(
        progress=progress,
        latest={"chunk_a": _event(status="FAILED", retry_count=0)},
        config=_Config(progress_log_path=progress.path, retry_budget=1),
    )
    scheduler.reschedule_failed_chunks(
        progress=progress,
        latest={"chunk_b": _event(chunk_id="chunk_b", status="FAILED", retry_count=1)},
        config=_Config(progress_log_path=progress.path, retry_budget=1),
    )

    assert progress.events[0].status == "NEW"
    assert progress.events[0].retry_count == 1
    assert progress.events[1].status == "PERMANENT_FAILED"


def test_submit_pending_chunks_keeps_retry_only_in_task_description(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    progress = ProgressStore(tmp_path / "progress.csv", [])
    chunk = _chunk("chunk_a")
    submitted_prefixes: list[str] = []

    def fake_submit_drive_export(*, chunk: Chunk, config: _Config) -> SubmittedTask:
        submitted_prefixes.append(chunk.file_name_prefix)
        return SubmittedTask(
            chunk_id=chunk.chunk_id,
            task_id=f"task-{chunk.chunk_id}",
            operation_name=f"operations/{chunk.chunk_id}",
            task_description=chunk.task_description,
            drive_folder=config.drive_folder,
            drive_filename=chunk.drive_filename,
            destination_uri=f"drive://{config.drive_folder}/{chunk.drive_filename}",
            retry_count=chunk.retry_count,
        )

    monkeypatch.setattr(scheduler, "submit_drive_export", fake_submit_drive_export)

    scheduler.submit_pending_chunks(
        progress=progress,
        chunks=[chunk],
        latest={"chunk_a": _event(status="NEW", retry_count=1)},
        config=_Config(progress_log_path=progress.path, max_concurrent_tasks=1),
    )

    assert submitted_prefixes == ["chunk_a"]
    assert progress.events[-1].task_description == "chunk_a_r1"
    assert progress.events[-1].drive_filename == "chunk_a.csv"


def test_poll_backfills_operation_name_when_status_is_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    event = _event(status="SUBMITTED", operation_name="")
    progress = ProgressStore(tmp_path / "progress.csv", [event])

    monkeypatch.setattr(
        scheduler,
        "list_operations",
        lambda limit: [
            {
                "name": "projects/test/operations/op-1",
                "id": "task-1",
                "metadata": {"description": event.task_description, "state": "PENDING"},
            }
        ],
    )

    scheduler.poll_in_flight_chunks(
        progress=progress,
        latest={"chunk_a": event},
        config=_Config(progress_log_path=progress.path),
    )

    assert len(progress.events) == 2
    assert progress.events[-1].status == "SUBMITTED"
    assert progress.events[-1].operation_name == "projects/test/operations/op-1"


def test_run_scheduler_initializes_loads_chunks_and_completes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _Config(progress_log_path=tmp_path / "progress.csv")
    chunks = [_chunk("chunk_a")]
    calls: list[str] = []
    manager = Step6LoggerManager()
    log_path = tmp_path / "step6.log"

    class FakeProgressStore(ProgressStore):
        @classmethod
        def load(cls, path: Path, *, strict: bool = False) -> FakeProgressStore:
            calls.append("load")
            return cls(path, [_event(status="SUCCEEDED")])

    monkeypatch.setattr(
        scheduler, "initialize_ee", lambda cfg: calls.append("initialize")
    )
    monkeypatch.setattr(
        scheduler,
        "clean_input_points",
        lambda input_df, cfg: pd.DataFrame([{"gbifID": "p1"}]),
    )
    monkeypatch.setattr(scheduler, "build_chunks", lambda *, points_df, config: chunks)
    monkeypatch.setattr(scheduler, "ProgressStore", FakeProgressStore)
    monkeypatch.setattr(
        scheduler,
        "reconcile_in_flight_tasks",
        lambda **kwargs: calls.append("reconcile"),
    )

    try:
        manager.configure(log_path=log_path)
        scheduler.run_scheduler(config)

        assert calls == ["initialize", "load", "reconcile"]
        log_text = log_path.read_text(encoding="utf-8")
        assert (
            "total_chunks=1 completed_chunks=1 remaining_chunks=0 status=chunk_plan"
            in log_text
        )
        assert (
            "total_chunks=1 completed_chunks=1 remaining_chunks=0 "
            "NEW=0 SUBMITTED=0 RUNNING=0 SUCCEEDED=1 FAILED=0 CANCELLED=0 "
            "PERMANENT_FAILED=0 status=scheduler_summary"
            in log_text
        )
    finally:
        manager.teardown()


def test_run_scheduler_marks_failed_orphan_chunk_permanent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orphan = _event(
        chunk_id="orphan_a",
        status="SUBMITTED",
        operation_name="operations/orphan-a",
    )
    store = ProgressStore(tmp_path / "progress.csv", [orphan])
    config = _Config(
        progress_log_path=tmp_path / "progress.csv", input_df=pd.DataFrame()
    )

    class FakeProgressStore(ProgressStore):
        @classmethod
        def load(cls, path: Path, *, strict: bool = False) -> ProgressStore:
            return store

    monkeypatch.setattr(scheduler, "initialize_ee", lambda cfg: None)
    monkeypatch.setattr(
        scheduler,
        "clean_input_points",
        lambda input_df, cfg: pd.DataFrame(
            columns=[
                "gbifID",
                "decimalLatitude",
                "decimalLongitude",
            ]
        ),
    )
    monkeypatch.setattr(scheduler, "ProgressStore", FakeProgressStore)
    monkeypatch.setattr(
        scheduler,
        "get_operation",
        lambda operation_name: {
            "name": operation_name,
            "metadata": {"state": "FAILED"},
            "error": {"message": "export failed"},
        },
    )

    scheduler.run_scheduler(config)

    latest = store.latest_by_chunk_ids({"orphan_a"})
    assert latest["orphan_a"].status == "PERMANENT_FAILED"
    assert latest["orphan_a"].error_message == "export failed"


def test_run_scheduler_with_empty_cleaned_input_does_not_submit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _Config(
        progress_log_path=tmp_path / "progress.csv", input_df=pd.DataFrame()
    )
    calls: list[str] = []

    monkeypatch.setattr(
        scheduler, "initialize_ee", lambda cfg: calls.append("initialize")
    )
    monkeypatch.setattr(
        scheduler,
        "clean_input_points",
        lambda input_df, cfg: pd.DataFrame(
            columns=[
                "gbifID",
                "decimalLatitude",
                "decimalLongitude",
            ]
        ),
    )
    monkeypatch.setattr(
        scheduler,
        "submit_drive_export",
        lambda **kwargs: calls.append("submit"),
    )

    scheduler.run_scheduler(config)

    assert calls == ["initialize"]
    assert not (tmp_path / "progress.csv").exists()
