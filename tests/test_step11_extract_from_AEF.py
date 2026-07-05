from __future__ import annotations

import logging
from pathlib import Path
import sys

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datapreparation import step11_extract_from_AEF as step11  # noqa: E402


def test_constants_and_path_helpers_use_configured_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(step11, "INPUT_DIR", tmp_path / "sync" / "step4_clean")
    monkeypatch.setattr(
        step11,
        "OUTPUT_DIR",
        tmp_path / "sync" / "step11_extract_from_AEF",
    )
    monkeypatch.setattr(
        step11,
        "LOG_FILE",
        tmp_path / "sync" / "step10_AEF_download" / "step11_extract_from_AEF.log",
    )

    assert step11.YEARS == (2024,)
    assert step11.year_input_path(2024) == (
        tmp_path / "sync" / "step4_clean" / "global_2024.parquet"
    )
    assert step11.year_output_path(2024) == (
        tmp_path / "sync" / "step11_extract_from_AEF" / "global_2024.parquet"
    )
    assert step11.year_tmp_dir(2024) == (
        tmp_path / "sync" / "step11_extract_from_AEF" / "_tmp_2024"
    )
    assert step11.LOG_FILE == (
        tmp_path / "sync" / "step10_AEF_download" / "step11_extract_from_AEF.log"
    )
    assert step11.BAND_COLUMNS[0] == "A00"
    assert step11.BAND_COLUMNS[-1] == "A63"
    assert len(step11.BAND_COLUMNS) == 64
    assert step11.OUTPUT_COLUMNS == step11.POINT_COLUMNS + step11.BAND_COLUMNS


def test_setup_logging_creates_log_parent_and_two_handlers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(
        step11,
        "LOG_FILE",
        tmp_path / "sync" / "step10_AEF_download" / "step11_extract_from_AEF.log",
    )
    logger = logging.getLogger("tests.step11_extract_from_AEF")
    logger.addHandler(logging.NullHandler())

    try:
        step11.setup_logging(logger)

        assert step11.LOG_FILE.parent.is_dir()
        assert len(logger.handlers) == 2
        assert logger.level == logging.INFO
        assert logger.propagate is False
        assert sum(isinstance(handler, logging.FileHandler) for handler in logger.handlers) == 1
        assert (
            sum(
                isinstance(handler, logging.StreamHandler)
                and not isinstance(handler, logging.FileHandler)
                for handler in logger.handlers
            )
            == 1
        )
    finally:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)
