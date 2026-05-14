from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest
from pydantic import ValidationError

from datapreparation.utils.gee.config import (
    ColumnConfig,
    RunConfig,
    compute_partition_version,
)
from datapreparation.utils.gee.schema import (
    list_supported_sources,
    output_columns_for_source,
    output_columns_for_sources,
    selectors_for_source,
    selectors_for_sources,
    validate_source_names,
)


def _write_parquet_placeholders(input_dir: Path) -> None:
    input_dir.mkdir(parents=True, exist_ok=True)
    (input_dir / "global_2020.parquet").touch()
    (input_dir / "global_2021.parquet").touch()


def _build_run_config(tmp_path: Path, **overrides: object) -> RunConfig:
    input_dir = tmp_path / "input"
    log_dir = tmp_path / "logs"
    _write_parquet_placeholders(input_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    config_data: dict[str, object] = {
        "input_path": input_dir,
        "parquet_file_pattern": "*.parquet",
        "columns": {
            "index": "id",
            "year": "year",
            "latitude": "decimalLatitude",
            "longitude": "decimalLongitude",
        },
        "year_list": (2020, 2021),
        "source_names": ("GSE", "DEM"),
        "batch_size": 500,
        "max_concurrent_tasks": 4,
        "poll_interval_seconds": 30,
        "submit_sleep_seconds": 2,
        "retry_budget": 3,
        "tile_size_degrees": 1.0,
        "utm_latitude_min": -80.0,
        "utm_latitude_max": 84.0,
        "sample_scale": 30,
        "tile_scale": 4,
        "max_pixels_per_region": 10_000,
        "drive_folder": "gee_step6_exports",
        "export_priority": 100,
        "gee_project": "mapping-ee-project",
        "gee_proxy": None,
        "progress_log_path": log_dir / "step6_progress.csv",
        "poll_transient_retry_limit": 10,
        "poll_transient_backoff_seconds": 5.0,
        "operations_list_limit": 500,
        "dedup_on_id": True,
    }
    config_data.update(overrides)
    return RunConfig.model_validate(config_data)


def test_list_supported_sources_matches_step6_design() -> None:
    assert list_supported_sources() == (
        "GSE",
        "LandsatEVI",
        "LandsatBAI",
        "DynamicWorld",
        "DEM",
    )


def test_output_columns_and_selectors_follow_source_schema() -> None:
    assert output_columns_for_source("DEM") == ("DEM", "SLOPE", "ASPECT")
    assert output_columns_for_source("GSE")[:3] == ("A00", "A01", "A02")
    assert output_columns_for_source("GSE")[-1] == "A63"
    assert selectors_for_source("DynamicWorld") == ["id", "year", "LAND"]


def test_multi_source_output_columns_and_selectors_preserve_schema_order() -> None:
    assert output_columns_for_sources([" GSE ", "DEM"]) == (
        *(f"A{i:02d}" for i in range(64)),
        "DEM",
        "SLOPE",
        "ASPECT",
    )
    assert selectors_for_sources(["DynamicWorld", "LandsatBAI"]) == [
        "id",
        "year",
        "LAND",
        "BAI",
    ]


def test_multi_source_helpers_reject_duplicate_output_band_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "datapreparation.utils.gee.schema.SOURCE_OUTPUT_COLUMNS",
        {
            "DEM": ("DEM", "SLOPE", "ASPECT"),
            "DuplicateDEM": ("DEM",),
        },
    )

    with pytest.raises(ValueError, match="duplicate output band names"):
        output_columns_for_sources(["DEM", "DuplicateDEM"])

    with pytest.raises(ValueError, match="duplicate output band names"):
        selectors_for_sources(["DEM", "DuplicateDEM"])


def test_validate_source_names_preserves_order_and_normalizes_whitespace() -> None:
    assert validate_source_names([" GSE ", "DEM"]) == ("GSE", "DEM")


@pytest.mark.parametrize(
    "source_names",
    [
        (),
        ("GSE", "GSE"),
        ("GSE", "missing"),
        ("",),
    ],
)
def test_validate_source_names_rejects_invalid_lists(
    source_names: tuple[str, ...],
) -> None:
    with pytest.raises(ValueError):
        validate_source_names(source_names)


def test_column_config_requires_distinct_non_empty_names() -> None:
    with pytest.raises(ValidationError, match="distinct"):
        ColumnConfig.model_validate(
            {
                "index": "id",
                "year": "year",
                "latitude": "id",
                "longitude": "decimalLongitude",
            }
        )

    with pytest.raises(ValidationError, match="non-empty"):
        ColumnConfig.model_validate(
            {
                "index": "id",
                "year": " ",
                "latitude": "decimalLatitude",
                "longitude": "decimalLongitude",
            }
        )


def test_run_config_computes_partition_version_and_normalizes_source_names(
    tmp_path: Path,
) -> None:
    config = _build_run_config(tmp_path, source_names=[" GSE ", "DEM"])

    assert config.source_names == ("GSE", "DEM")
    assert config.partition_version == compute_partition_version(
        batch_size=500,
        tile_size_degrees=1.0,
        utm_latitude_min=-80.0,
        utm_latitude_max=84.0,
        source_names=("GSE", "DEM"),
    )


def test_run_config_partition_version_changes_when_source_tuple_changes(
    tmp_path: Path,
) -> None:
    baseline = _build_run_config(tmp_path, source_names=("GSE", "DEM"))
    reordered = _build_run_config(tmp_path, source_names=("DEM", "GSE"))

    assert baseline.source_names == ("GSE", "DEM")
    assert reordered.source_names == ("DEM", "GSE")
    assert baseline.partition_version != reordered.partition_version


def test_run_config_rejects_missing_input_path(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing_input"

    with pytest.raises(ValidationError, match="input_path"):
        _build_run_config(tmp_path, input_path=missing_path)


def test_run_config_rejects_empty_parquet_matches(tmp_path: Path) -> None:
    empty_input_dir = tmp_path / "empty_input"
    empty_input_dir.mkdir(parents=True, exist_ok=True)

    with pytest.raises(ValidationError, match="parquet"):
        _build_run_config(tmp_path, input_path=empty_input_dir)


def test_run_config_rejects_invalid_drive_folder_progress_log_and_proxy(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValidationError, match="drive_folder"):
        _build_run_config(tmp_path, drive_folder="gee/step6")

    with pytest.raises(ValidationError, match="progress_log_path"):
        _build_run_config(tmp_path, progress_log_path=tmp_path / "logs" / "step6_progress.txt")

    with pytest.raises(ValidationError, match="gee_proxy"):
        _build_run_config(tmp_path, gee_proxy="localhost:8080")


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("batch_size", 0),
        ("max_concurrent_tasks", 0),
        ("poll_interval_seconds", 0),
        ("submit_sleep_seconds", 0),
        ("retry_budget", -1),
        ("tile_size_degrees", 0.0),
        ("sample_scale", 0),
        ("tile_scale", 0),
        ("export_priority", -1),
        ("max_pixels_per_region", 0),
        ("operations_list_limit", 0),
        ("poll_transient_retry_limit", -1),
        ("poll_transient_backoff_seconds", -1.0),
    ],
)
def test_run_config_rejects_non_positive_numeric_settings(
    tmp_path: Path,
    field_name: str,
    value: int | float,
) -> None:
    with pytest.raises(ValidationError, match=field_name):
        _build_run_config(tmp_path, **{field_name: value})


def test_compute_partition_version_changes_when_tile_partition_changes() -> None:
    baseline = compute_partition_version(
        batch_size=500,
        tile_size_degrees=1.0,
        utm_latitude_min=-80.0,
        utm_latitude_max=84.0,
        source_names=("GSE", "DEM"),
    )
    changed = compute_partition_version(
        batch_size=500,
        tile_size_degrees=2.0,
        utm_latitude_min=-80.0,
        utm_latitude_max=84.0,
        source_names=("GSE", "DEM"),
    )

    assert baseline != changed


def test_compute_partition_version_changes_when_batch_size_changes() -> None:
    baseline = compute_partition_version(
        batch_size=500,
        tile_size_degrees=1.0,
        utm_latitude_min=-80.0,
        utm_latitude_max=84.0,
        source_names=("GSE", "DEM"),
    )
    changed = compute_partition_version(
        batch_size=1000,
        tile_size_degrees=1.0,
        utm_latitude_min=-80.0,
        utm_latitude_max=84.0,
        source_names=("GSE", "DEM"),
    )

    assert baseline != changed


def test_step6_entrypoint_defaults_use_real_gbif_input_and_dot_log_progress() -> None:
    module_path = Path(__file__).resolve().parents[1] / "datapreparation" / "step6_fetch_GEE.py"
    spec = importlib.util.spec_from_file_location("step6_fetch_GEE", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(module_path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)

    assert module.STEP6_USER_CONSTANTS["input_path"] == (
        module.PROJECT_ROOT / "data" / "GBIF_format"
    )
    assert module.STEP6_USER_CONSTANTS["dedup_on_id"] is True
    assert module.STEP6_LOG_PATH == (
        module.PROJECT_ROOT / "data" / ".logs" / "step6.log"
    )
    assert module.PROGRESS_LOG_PATH == (
        module.PROJECT_ROOT / "data" / ".logs" / "step6_progress.csv"
    )
