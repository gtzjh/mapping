from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from datapreparation import step6_fetch_GEE as step6


def test_step6_default_paths_use_sync_step_layout() -> None:
    assert step6.INPUT_DIR == step6.PROJECT_ROOT / "sync" / "step5_format"
    assert step6.LOG_PATH == step6.PROJECT_ROOT / "sync" / "step6" / "step6.log"
    assert (
        step6.PROGRESS_PATH
        == step6.PROJECT_ROOT / "sync" / "step6" / "step6_progress.csv"
    )
    assert step6.DRIVE_FOLDER == "gee_step6"


def test_load_parquet_points_from_directory_reads_matching_three_columns_sorted(
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "gbif"
    input_dir.mkdir()
    pd.DataFrame(
        {
            "id": ["b"],
            "year": [2023],
            "decimalLatitude": [11.0],
            "decimalLongitude": [101.0],
            "ignored": ["b-extra"],
        }
    ).to_parquet(input_dir / "b.parquet", index=False)
    pd.DataFrame(
        {
            "id": ["a"],
            "year": [2022],
            "decimalLatitude": [10.0],
            "decimalLongitude": [100.0],
            "ignored": ["a-extra"],
        }
    ).to_parquet(input_dir / "a.parquet", index=False)
    pd.DataFrame(
        {
            "id": ["ignored"],
            "year": [2021],
            "decimalLatitude": [9.0],
            "decimalLongitude": [99.0],
        }
    ).to_parquet(input_dir / "ignored.other", index=False)

    points_df = step6._load_parquet_points_from_directory(
        input_dir=input_dir,
        parquet_file_pattern="*.parquet",
        columns=("id", "decimalLatitude", "decimalLongitude"),
    )

    assert list(points_df.columns) == [
        "id",
        "decimalLatitude",
        "decimalLongitude",
    ]
    assert points_df.to_dict("records") == [
        {
            "id": "a",
            "decimalLatitude": 10.0,
            "decimalLongitude": 100.0,
        },
        {
            "id": "b",
            "decimalLatitude": 11.0,
            "decimalLongitude": 101.0,
        },
    ]


def test_load_parquet_points_from_directory_raises_without_matches(
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "gbif"
    input_dir.mkdir()

    with pytest.raises(ValueError, match="No parquet files"):
        step6._load_parquet_points_from_directory(
            input_dir=input_dir,
            parquet_file_pattern="*.parquet",
            columns=("id", "decimalLatitude", "decimalLongitude"),
        )
