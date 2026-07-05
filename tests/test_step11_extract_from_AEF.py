from __future__ import annotations

import logging
from pathlib import Path
import sys

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datapreparation import step11_extract_from_AEF as step11  # noqa: E402


def build_row(
    row_id: str,
    year: int = 2024,
    lat: float = 1.0,
    lon: float = 2.0,
    band_value: int | float | None = 7,
) -> dict[str, object]:
    row = {
        step11.ID_COLUMN: row_id,
        step11.YEAR_COLUMN: year,
        step11.LAT_COLUMN: lat,
        step11.LON_COLUMN: lon,
    }
    row.update({band_column: band_value for band_column in step11.BAND_COLUMNS})
    return row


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


def test_drop_all_empty_band_rows_keeps_partial_missing_rows() -> None:
    full_row = build_row("full")
    partial_missing_row = build_row("partial")
    partial_missing_row["A00"] = None
    all_missing_row = build_row("empty", band_value=None)
    df = pd.DataFrame(
        [full_row, partial_missing_row, all_missing_row],
        columns=step11.OUTPUT_COLUMNS,
    )

    result = step11.drop_all_empty_band_rows(df)

    assert result[step11.ID_COLUMN].tolist() == ["full", "partial"]
    assert result.columns.tolist() == list(step11.OUTPUT_COLUMNS)


def test_finalize_year_merges_parts_drops_empty_rows_and_deduplicates(tmp_path) -> None:
    tmp_dir = tmp_path / "_tmp_2024"
    tmp_dir.mkdir()
    output_path = tmp_path / "global_2024.parquet"

    first_duplicate = build_row("duplicate", band_value=11)
    second_duplicate = build_row("duplicate", band_value=22)
    partial_missing_row = build_row("partial")
    partial_missing_row["A00"] = None
    empty_band_row = build_row("empty", band_value=None)

    pd.DataFrame(
        [first_duplicate, empty_band_row],
        columns=step11.OUTPUT_COLUMNS,
    ).to_parquet(tmp_dir / "part_000000.parquet")
    pd.DataFrame(
        [second_duplicate, partial_missing_row],
        columns=step11.OUTPUT_COLUMNS,
    ).to_parquet(tmp_dir / "part_000001.parquet")

    result = step11.finalize_year(tmp_dir, 2024, output_path)

    assert result == step11.YearFinalizeResult(part_rows=4, final_rows=2)
    output = pd.read_parquet(output_path)
    assert output.columns.tolist() == list(step11.OUTPUT_COLUMNS)
    assert output[step11.ID_COLUMN].tolist() == ["duplicate", "partial"]
    assert output.loc[output[step11.ID_COLUMN] == "duplicate", "A00"].item() == 11
    assert not tmp_dir.exists()


def test_finalize_year_writes_empty_output_when_no_parts(tmp_path) -> None:
    tmp_dir = tmp_path / "_tmp_2024"
    tmp_dir.mkdir()
    output_path = tmp_path / "nested" / "global_2024.parquet"

    result = step11.finalize_year(tmp_dir, 2024, output_path)

    assert result == step11.YearFinalizeResult(part_rows=0, final_rows=0)
    output = pd.read_parquet(output_path)
    assert output.empty
    assert output.columns.tolist() == list(step11.OUTPUT_COLUMNS)
    assert not tmp_dir.exists()


def test_empty_output_parquet_can_be_read_with_non_empty_output(tmp_path) -> None:
    tmp_dir = tmp_path / "_tmp_2024"
    tmp_dir.mkdir()
    empty_path = tmp_path / "empty" / "global_2024.parquet"
    non_empty_path = tmp_path / "non_empty" / "global_2024.parquet"

    step11.finalize_year(tmp_dir, 2024, empty_path)
    non_empty_path.parent.mkdir()
    non_empty_row = build_row("present", band_value=7.0)
    pd.DataFrame([non_empty_row], columns=step11.OUTPUT_COLUMNS).to_parquet(non_empty_path)

    combined = pd.read_parquet([empty_path, non_empty_path])

    assert combined.columns.tolist() == list(step11.OUTPUT_COLUMNS)
    assert combined[step11.ID_COLUMN].tolist() == ["present"]
