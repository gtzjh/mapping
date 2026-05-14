from __future__ import annotations

import importlib
import importlib.util
import io
import logging
from pathlib import Path
import re
import sys

import pytest

STEP6_LOGGER_PREFIXES = ("step6", "datapreparation.utils.gee")


def assert_no_raw_prefix_fields(text: str) -> None:
    assert not re.search(r"(^|\s)ts=", text)
    assert not re.search(r"(^|\s)level=", text)
    assert not re.search(r"(^|\s)logger=", text)


def cleanup_step6_logging() -> None:
    closed_handler_ids: set[int] = set()
    for logger_name in STEP6_LOGGER_PREFIXES:
        logger = logging.getLogger(logger_name)
        for handler in list(logger.handlers):
            if getattr(handler, "_step6_handler", False):
                logger.removeHandler(handler)
                handler_id = id(handler)
                if handler_id not in closed_handler_ids:
                    handler.close()
                    closed_handler_ids.add(handler_id)
        logger.propagate = True

    root_logger = logging.getLogger()
    for handler in list(root_logger.handlers):
        if getattr(handler, "_step6_handler", False):
            root_logger.removeHandler(handler)
            handler_id = id(handler)
            if handler_id not in closed_handler_ids:
                handler.close()
                closed_handler_ids.add(handler_id)


@pytest.fixture(autouse=True)
def restore_step6_logging_state():
    original_states = {
        logger_name: (
            logging.getLogger(logger_name).level,
            logging.getLogger(logger_name).propagate,
        )
        for logger_name in STEP6_LOGGER_PREFIXES
    }
    yield
    cleanup_step6_logging()
    for logger_name, (level, propagate) in original_states.items():
        logger = logging.getLogger(logger_name)
        logger.setLevel(level)
        logger.propagate = propagate


def load_step6_module():
    module = importlib.import_module("datapreparation.step6_fetch_GEE")
    return importlib.reload(module)


def load_step6_script_module():
    module_path = Path(__file__).resolve().parents[1] / "datapreparation" / "step6_fetch_GEE.py"
    spec = importlib.util.spec_from_file_location("step6_fetch_GEE_for_logging_test", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_configure_logging_writes_info_threshold_to_terminal_and_file_without_duplicate_handlers(
    tmp_path,
    capsys,
):
    module = load_step6_module()
    log_path = tmp_path / ".logs" / "step6.log"

    module.configure_logging(log_path=log_path)
    logger = logging.getLogger("datapreparation.utils.gee.scheduler")
    logger.debug("phase=debug_only chunk_id=chunk-a")
    logger.info("phase=terminal_visible chunk_id=chunk-a")
    first_capture = capsys.readouterr()

    module.configure_logging(log_path=log_path)
    logger.info("phase=single_emit chunk_id=chunk-b")
    second_capture = capsys.readouterr()

    log_text = log_path.read_text(encoding="utf-8")
    terminal_text = first_capture.err + second_capture.err

    assert "chunk_id=chunk-a status=terminal_visible" in terminal_text
    assert "status=debug_only" not in terminal_text
    assert "status=debug_only" not in log_text
    assert "chunk_id=chunk-a status=terminal_visible" in log_text
    assert log_text.count("chunk_id=chunk-b status=single_emit") == 1
    assert_no_raw_prefix_fields(terminal_text)
    assert_no_raw_prefix_fields(log_text)


def test_configure_logging_emits_debug_when_custom_levels_allow_it(tmp_path, capsys):
    module = load_step6_module()
    log_path = tmp_path / ".logs" / "step6.log"

    module.configure_logging(
        log_path=log_path,
        terminal_level=logging.DEBUG,
        file_level=logging.DEBUG,
    )
    logger = logging.getLogger("datapreparation.utils.gee.scheduler")
    logger.debug("phase=debug_enabled chunk_id=chunk-a")
    captured = capsys.readouterr()

    log_text = log_path.read_text(encoding="utf-8")

    assert "chunk_id=chunk-a status=debug_enabled" in captured.err
    assert "chunk_id=chunk-a status=debug_enabled" in log_text


def test_configure_logging_outputs_only_step6_status_fields(tmp_path, capsys):
    module = load_step6_module()
    log_path = tmp_path / ".logs" / "step6.log"

    module.configure_logging(log_path=log_path)
    logger = logging.getLogger("datapreparation.utils.gee.scheduler")
    logger.info(
        "phase=submit_success chunk_id=%s year=%s source_name=%s tile_id=%s num_points=%s "
        "retry_count=%s operation_name=%s from_status=%s to_status=%s drive_filename=%s",
        "chunk-a",
        2023,
        "DEM",
        "tile-1",
        42,
        1,
        "operations/op-1",
        "NEW",
        "SUBMITTED",
        "chunk-a_r1.csv",
    )
    captured = capsys.readouterr()

    terminal_line = captured.err.strip()
    log_line = log_path.read_text(encoding="utf-8").strip()
    expected_suffix = "INFO chunk_id=chunk-a year=2023 num_points=42 retry_count=1 status=SUBMITTED"

    assert re.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} INFO ", terminal_line)
    assert terminal_line.endswith(expected_suffix)
    assert log_line.endswith(expected_suffix)
    assert_no_raw_prefix_fields(terminal_line)
    assert_no_raw_prefix_fields(log_line)
    for hidden_field in (
        "phase=",
        "source_name=",
        "tile_id=",
        "operation_name=",
        "from_status=",
        "to_status=",
        "drive_filename=",
    ):
        assert hidden_field not in terminal_line
        assert hidden_field not in log_line


def test_configure_logging_preserves_full_error_values_with_spaces(tmp_path, capsys):
    module = load_step6_module()
    log_path = tmp_path / ".logs" / "step6.log"

    module.configure_logging(log_path=log_path)
    logger = logging.getLogger("datapreparation.utils.gee.scheduler")
    logger.error(
        "phase=retry_scheduled chunk_id=%s year=%s num_points=%s retry_count=%s "
        "to_status=%s error=connection reset by peer",
        "chunk-a",
        2023,
        42,
        1,
        "NEW",
    )
    captured = capsys.readouterr()

    terminal_line = captured.err.strip()
    log_line = log_path.read_text(encoding="utf-8").strip()

    assert terminal_line.endswith(
        'ERROR chunk_id=chunk-a year=2023 num_points=42 retry_count=1 status=NEW '
        'error="connection reset by peer"'
    )
    assert log_line.endswith(
        'ERROR chunk_id=chunk-a year=2023 num_points=42 retry_count=1 status=NEW '
        'error="connection reset by peer"'
    )


def test_configure_logging_accepts_quoted_values_without_truncation(tmp_path, capsys):
    module = load_step6_module()
    log_path = tmp_path / ".logs" / "step6.log"

    module.configure_logging(log_path=log_path)
    logger = logging.getLogger("datapreparation.utils.gee.scheduler")
    logger.error(
        'phase=retry_scheduled chunk_id=chunk-a retry_count_current=1 '
        'retry_count_next=2 to_status=NEW error="quota exceeded for project"'
    )
    captured = capsys.readouterr()

    terminal_line = captured.err.strip()
    log_line = log_path.read_text(encoding="utf-8").strip()

    assert terminal_line.endswith(
        'ERROR chunk_id=chunk-a retry_count_current=1 retry_count_next=2 status=NEW '
        'error="quota exceeded for project"'
    )
    assert log_line.endswith(
        'ERROR chunk_id=chunk-a retry_count_current=1 retry_count_next=2 status=NEW '
        'error="quota exceeded for project"'
    )


def test_configure_logging_uses_phase_as_status_when_to_status_is_missing(
    tmp_path,
    capsys,
):
    module = load_step6_module()
    log_path = tmp_path / ".logs" / "step6.log"

    module.configure_logging(log_path=log_path)
    logger = logging.getLogger("datapreparation.utils.gee.scheduler")
    logger.info(
        "phase=submit_start chunk_id=%s retry_count=%s source_name=%s num_points=%s remaining_slots=%s",
        "chunk-a",
        2,
        "DEM",
        42,
        1,
    )
    captured = capsys.readouterr()

    terminal_line = captured.err.strip()
    log_line = log_path.read_text(encoding="utf-8").strip()
    expected_suffix = "INFO chunk_id=chunk-a num_points=42 retry_count=2 status=submit_start"

    assert terminal_line.endswith(expected_suffix)
    assert log_line.endswith(expected_suffix)
    assert "year=" not in terminal_line
    assert "source_name=" not in terminal_line
    assert "remaining_slots=" not in terminal_line


def test_configure_logging_keeps_retry_count_next_distinct_from_retry_count(
    tmp_path,
    capsys,
):
    module = load_step6_module()
    log_path = tmp_path / ".logs" / "step6.log"

    module.configure_logging(log_path=log_path)
    logger = logging.getLogger("datapreparation.utils.gee.scheduler")
    logger.warning(
        "phase=retry_scheduled chunk_id=%s retry_count=%s next_retry_count=%s to_status=%s",
        "chunk-a",
        1,
        2,
        "NEW",
    )
    captured = capsys.readouterr()

    terminal_line = captured.err.strip()
    log_line = log_path.read_text(encoding="utf-8").strip()

    assert terminal_line.endswith(
        "WARNING chunk_id=chunk-a retry_count=1 retry_count_next=2 status=NEW"
    )
    assert log_line.endswith(
        "WARNING chunk_id=chunk-a retry_count=1 retry_count_next=2 status=NEW"
    )
    assert "retry_count=2" not in terminal_line
    assert "retry_count=2" not in log_line


def test_configure_logging_outputs_phase_only_for_non_chunk_records(tmp_path, capsys):
    module = load_step6_module()
    log_path = tmp_path / ".logs" / "step6.log"

    module.configure_logging(log_path=log_path)
    logger = logging.getLogger("step6")
    logger.info("phase=build_config_start input_path=%s", "data/GBIF_format")
    captured = capsys.readouterr()

    terminal_line = captured.err.strip()
    log_line = log_path.read_text(encoding="utf-8").strip()
    expected_suffix = "INFO status=build_config_start"

    assert terminal_line.endswith(expected_suffix)
    assert log_line.endswith(expected_suffix)
    for hidden_field in ("chunk_id=", "year=", "num_points=", "retry_count=", "input_path="):
        assert hidden_field not in terminal_line
        assert hidden_field not in log_line


def test_configure_logging_does_not_emit_step6_records_to_existing_root_handlers(
    tmp_path,
):
    module = load_step6_module()
    log_path = tmp_path / ".logs" / "step6.log"
    external_stream = io.StringIO()
    external_handler = logging.StreamHandler(external_stream)
    external_handler.setLevel(logging.INFO)
    root_logger = logging.getLogger()
    root_logger.addHandler(external_handler)

    try:
        module.configure_logging(log_path=log_path)
        logger = logging.getLogger("datapreparation.utils.gee.scheduler")
        logger.info("phase=root_handler_isolated chunk_id=chunk-a")
    finally:
        root_logger.removeHandler(external_handler)
        external_handler.close()
        cleanup_step6_logging()

    log_text = log_path.read_text(encoding="utf-8")
    assert "chunk_id=chunk-a status=root_handler_isolated" in log_text
    assert "status=root_handler_isolated" not in external_stream.getvalue()


def test_logging_fixture_restores_logger_level_and_propagation():
    logger = logging.getLogger("datapreparation.utils.gee.scheduler")

    assert logger.level == logging.NOTSET
    assert logger.propagate is True


def test_main_appends_entrypoint_logs_to_step6_log(tmp_path, monkeypatch):
    module = load_step6_module()
    log_dir = tmp_path / ".logs"
    log_path = log_dir / "step6.log"

    class FakeConfig:
        partition_version = "partition-v-test"
        source_names = ("DEM", "GSE")

    monkeypatch.setattr(
        module,
        "STEP6_USER_CONSTANTS",
        {
            **module.STEP6_USER_CONSTANTS,
            "log_directory": log_dir,
        },
    )
    monkeypatch.setattr(module, "build_config", lambda: FakeConfig())
    monkeypatch.setattr(module, "run_scheduler", lambda _config: None)

    module.main()

    log_text = log_path.read_text(encoding="utf-8")
    assert "status=build_config_start" in log_text
    assert "status=build_config_complete" in log_text
    assert "status=scheduler_start" in log_text
    assert "status=scheduler_complete" in log_text


def test_main_preserves_traceback_for_entrypoint_failures(tmp_path, monkeypatch):
    module = load_step6_module()
    log_dir = tmp_path / ".logs"
    log_path = log_dir / "step6.log"

    class FakeConfig:
        partition_version = "partition-v-test"
        source_names = ("DEM",)

    def raise_runtime_error(_config):
        raise RuntimeError("scheduler boom")

    monkeypatch.setattr(
        module,
        "STEP6_USER_CONSTANTS",
        {
            **module.STEP6_USER_CONSTANTS,
            "log_directory": log_dir,
        },
    )
    monkeypatch.setattr(module, "build_config", lambda: FakeConfig())
    monkeypatch.setattr(module, "run_scheduler", raise_runtime_error)

    with pytest.raises(RuntimeError, match="scheduler boom"):
        module.main()

    log_text = log_path.read_text(encoding="utf-8")
    assert "status=step6_entrypoint_failed" in log_text
    assert "Traceback (most recent call last)" in log_text
    assert "RuntimeError: scheduler boom" in log_text


def test_build_config_reads_values_from_step6_user_constants(tmp_path, monkeypatch):
    module = load_step6_module()
    input_dir = tmp_path / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    (input_dir / "points.parquet").touch()
    log_dir = tmp_path / "logs"

    monkeypatch.setattr(
        module,
        "STEP6_USER_CONSTANTS",
        {
            **module.STEP6_USER_CONSTANTS,
            "input_path": input_dir,
            "parquet_file_pattern": "*.parquet",
            "year_list": [2020, 2021],
            "source_names": ["DEM"],
            "batch_size": 777,
            "log_directory": log_dir,
        },
    )

    config = module.build_config()

    assert config.input_path == input_dir
    assert config.year_list == (2020, 2021)
    assert config.source_names == ("DEM",)
    assert config.batch_size == 777
    assert config.progress_log_path == log_dir / "step6_progress.csv"


def test_step6_script_and_package_imports_share_the_same_run_config_class():
    package_module = load_step6_module()
    script_module = load_step6_script_module()

    assert script_module.RunConfig is package_module.RunConfig
    assert script_module.ColumnConfig is package_module.ColumnConfig


def test_datapreparation_main_shim_delegates_to_step6_main(monkeypatch):
    entrypoint = importlib.import_module("datapreparation.__main__")
    called = {"value": False}

    monkeypatch.setattr(
        entrypoint.step6_fetch_GEE,
        "main",
        lambda: called.__setitem__("value", True),
    )

    entrypoint.main()

    assert called["value"] is True


def test_step6_entrypoint_importable_as_package(monkeypatch):
    for module_name in list(sys.modules):
        if module_name == "datapreparation.step6_fetch_GEE":
            monkeypatch.delitem(sys.modules, module_name, raising=False)

    module = importlib.import_module("datapreparation.step6_fetch_GEE")

    assert module.STEP6_LOG_PATH == (
        module.PROJECT_ROOT / "data" / ".logs" / "step6.log"
    )
