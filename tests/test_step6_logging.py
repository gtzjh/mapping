from __future__ import annotations

import importlib
import importlib.util
import io
import logging
from pathlib import Path
import sys

import pytest

STEP6_LOGGER_PREFIXES = ("step6", "utils.gee", "datapreparation.utils.gee")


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
    module_path = Path(__file__).resolve().parents[1] / "datapreparation" / "step6_fetch_GEE.py"
    spec = importlib.util.spec_from_file_location("step6_fetch_GEE_for_logging_test", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(module_path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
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

    assert "phase=terminal_visible chunk_id=chunk-a" in terminal_text
    assert "phase=debug_only chunk_id=chunk-a" not in terminal_text
    assert "phase=debug_only chunk_id=chunk-a" not in log_text
    assert "phase=terminal_visible chunk_id=chunk-a" in log_text
    assert log_text.count("phase=single_emit chunk_id=chunk-b") == 1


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

    assert "phase=debug_enabled chunk_id=chunk-a" in captured.err
    assert "phase=debug_enabled chunk_id=chunk-a" in log_text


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
    assert "phase=root_handler_isolated chunk_id=chunk-a" in log_text
    assert "phase=root_handler_isolated chunk_id=chunk-a" not in external_stream.getvalue()


def test_logging_fixture_restores_logger_level_and_propagation():
    logger = logging.getLogger("datapreparation.utils.gee.scheduler")

    assert logger.level == logging.NOTSET
    assert logger.propagate is True


def test_main_appends_entrypoint_logs_to_step6_log(tmp_path, monkeypatch):
    module = load_step6_module()
    log_path = tmp_path / ".logs" / "step6.log"

    class FakeConfig:
        partition_version = "partition-v-test"
        source_names = ("DEM", "GSE")

    monkeypatch.setattr(module, "STEP6_LOG_PATH", log_path)
    monkeypatch.setattr(module, "build_config", lambda: FakeConfig())
    monkeypatch.setattr(module, "run_scheduler", lambda _config: None)

    module.main()

    log_text = log_path.read_text(encoding="utf-8")
    assert "phase=build_config_start" in log_text
    assert "phase=build_config_complete partition_version=partition-v-test" in log_text
    assert "phase=scheduler_start partition_version=partition-v-test source_count=2" in log_text
    assert "phase=scheduler_complete partition_version=partition-v-test" in log_text


def test_step6_entrypoint_importable_as_package(monkeypatch):
    for module_name in list(sys.modules):
        if module_name == "datapreparation.step6_fetch_GEE" or module_name.startswith("utils"):
            monkeypatch.delitem(sys.modules, module_name, raising=False)

    module = importlib.import_module("datapreparation.step6_fetch_GEE")

    assert module.STEP6_LOG_PATH == (
        module.PROJECT_ROOT / "data" / ".logs" / "step6.log"
    )
