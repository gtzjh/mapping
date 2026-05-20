from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import cast

import ee
import pandas as pd
import pytest
from pydantic import ValidationError

from datapreparation.gee import GEEcrawler
from datapreparation.gee.config import (
    ColumnConfig,
    RunConfig,
    compute_partition_version,
)


def dummy_image_builder(
    *,
    region: ee.Geometry,
    projection: ee.Projection,
) -> ee.Image:
    return cast(ee.Image, {"region": region, "projection": projection})


def _input_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["p1"],
            "year": [2023],
            "decimalLatitude": [10.0],
            "decimalLongitude": [100.0],
            "ignored": ["not passed to crawler"],
        }
    )


def _build_config(tmp_path: Path, **overrides: object) -> RunConfig:
    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    config_data: dict[str, object] = {
        "image_builder": dummy_image_builder,
        "crawl_name": "step6_default_v1",
        "input_df": _input_df(),
        "columns": {
            "index": "id",
            "latitude": "decimalLatitude",
            "longitude": "decimalLongitude",
        },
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
        "log_path": log_dir / "step6.log",
        "poll_transient_retry_limit": 10,
        "poll_transient_backoff_seconds": 5.0,
        "operations_list_limit": 500,
        "dedup_on_index": True,
    }
    config_data.update(overrides)
    return RunConfig.model_validate(config_data)


def test_column_config_requires_distinct_non_empty_names() -> None:
    with pytest.raises(ValidationError, match="distinct"):
        ColumnConfig.model_validate(
            {
                "index": "id",
                "latitude": "id",
                "longitude": "decimalLongitude",
            }
        )

    with pytest.raises(ValidationError, match="non-empty"):
        ColumnConfig.model_validate(
            {
                "index": "id",
                "latitude": " ",
                "longitude": "decimalLongitude",
            }
        )


def test_run_config_validates_external_image_builder_and_crawl_name(
    tmp_path: Path,
) -> None:
    config = _build_config(tmp_path, crawl_name="step6.default-1")

    assert config.image_builder is dummy_image_builder
    assert config.crawl_name == "step6.default-1"
    assert config.partition_version == compute_partition_version(
        crawl_name="step6.default-1",
        batch_size=500,
        tile_size_degrees=1.0,
        utm_latitude_min=-80.0,
        utm_latitude_max=84.0,
    )

    with pytest.raises(ValidationError, match="image_builder"):
        _build_config(tmp_path, image_builder="not-callable")

    with pytest.raises(ValidationError, match="crawl_name"):
        _build_config(tmp_path, crawl_name="bad/name")


def test_partition_version_uses_crawl_name_and_partition_settings_only(
    tmp_path: Path,
) -> None:
    baseline = _build_config(tmp_path, input_df=_input_df())
    df_changed = _input_df()
    df_changed.loc[0, "id"] = "changed"
    data_changed = _build_config(tmp_path, input_df=df_changed)
    crawl_changed = _build_config(tmp_path, crawl_name="step6_default_v2")
    batch_changed = _build_config(tmp_path, batch_size=1000)

    assert baseline.partition_version == data_changed.partition_version
    assert baseline.partition_version != crawl_changed.partition_version
    assert baseline.partition_version != batch_changed.partition_version


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("batch_size", 0),
        ("max_concurrent_tasks", 0),
        ("poll_interval_seconds", 0),
        ("submit_sleep_seconds", -1),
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
def test_run_config_rejects_invalid_numeric_settings(
    tmp_path: Path,
    field_name: str,
    value: int | float,
) -> None:
    with pytest.raises(ValidationError, match=field_name):
        _build_config(tmp_path, **{field_name: value})


def test_run_config_rejects_bad_dataframe_paths_and_proxy(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="input_df"):
        _build_config(tmp_path, input_df="not-a-dataframe")
    with pytest.raises(ValidationError, match="drive_folder"):
        _build_config(tmp_path, drive_folder="gee/step6")

    with pytest.raises(ValidationError, match="gee_proxy"):
        _build_config(tmp_path, gee_proxy="localhost:8080")

    with pytest.raises(ValidationError, match="progress_log_path"):
        _build_config(tmp_path, progress_log_path=tmp_path / "progress.txt")


def test_geecrawler_run_builds_config_and_delegates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[RunConfig] = []
    input_df = _input_df()

    def fake_run_scheduler(config: RunConfig) -> None:
        calls.append(config)

    monkeypatch.setattr("datapreparation.gee.main.run_scheduler", fake_run_scheduler)

    crawler = GEEcrawler(
        image_builder=dummy_image_builder,
        crawl_name="step6_default_v1",
        input_df=input_df,
        gee_project="mapping-ee-project",
        progress_log_path=tmp_path / "logs" / "progress.csv",
        log_path=tmp_path / "logs" / "step6.log",
    )
    input_df.loc[0, "id"] = "mutated-after-construction"

    crawler.run(max_concurrent_tasks=7, tile_scale=8)

    assert len(calls) == 1
    config = calls[0]
    assert config.crawl_name == "step6_default_v1"
    assert not hasattr(config, "year_list")
    assert config.max_concurrent_tasks == 7
    assert config.tile_scale == 8
    assert config.poll_interval_seconds == 60
    assert config.submit_sleep_seconds == 1
    assert config.retry_budget == 3
    assert config.export_priority == 100
    assert config.poll_transient_retry_limit == 10
    assert config.poll_transient_backoff_seconds == 5.0
    assert config.operations_list_limit == 500
    assert config.input_df.loc[0, "id"] == "p1"
    assert list(config.input_df.columns) == [
        "id",
        "decimalLatitude",
        "decimalLongitude",
    ]


def test_geecrawler_constructor_rejects_bad_input_df(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="input_df"):
        GEEcrawler(
            image_builder=dummy_image_builder,
            crawl_name="step6_default_v1",
            input_df=cast(pd.DataFrame, "not-a-dataframe"),
            gee_project="mapping-ee-project",
            progress_log_path=tmp_path / "logs" / "progress.csv",
            log_path=tmp_path / "logs" / "step6.log",
        )

    with pytest.raises(ValueError, match="decimalLongitude"):
        GEEcrawler(
            image_builder=dummy_image_builder,
            crawl_name="step6_default_v1",
            input_df=pd.DataFrame({"id": ["p1"], "decimalLatitude": [10.0]}),
            gee_project="mapping-ee-project",
            progress_log_path=tmp_path / "logs" / "progress.csv",
            log_path=tmp_path / "logs" / "step6.log",
        )


def test_step6_script_builds_crawler_from_project_constants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datapreparation import step6_fetch_GEE as step6

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _input_df().to_parquet(input_dir / "global_2023.parquet", index=False)
    log_path = tmp_path / "logs" / "step6.log"
    progress_path = tmp_path / "logs" / "step6_progress.csv"
    monkeypatch.setattr(step6, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step6, "IMAGE_YEAR", 2023)
    monkeypatch.setattr(step6, "GEE_PROJECT", "mapping-ee-project")
    monkeypatch.setattr(step6, "LOG_PATH", log_path)
    monkeypatch.setattr(step6, "PROGRESS_PATH", progress_path)
    monkeypatch.setattr(step6, "CRAWL_NAME", "step6_test_v1")
    monkeypatch.setattr(step6, "MAX_CONCURRENT_TASKS", 3)
    monkeypatch.setattr(step6, "TILE_SCALE", 6)

    calls: list[RunConfig] = []

    def fake_run_scheduler(config: RunConfig) -> None:
        calls.append(config)

    monkeypatch.setattr("datapreparation.gee.main.run_scheduler", fake_run_scheduler)

    assert not hasattr(step6, "STEP6_USER_CONSTANTS")
    assert not hasattr(step6, "build_crawler")

    step6.main()

    assert len(calls) == 1
    assert calls[0].crawl_name == "step6_test_v1"
    assert isinstance(calls[0].image_builder, partial)
    assert calls[0].image_builder.func is step6.build_step6_image
    assert calls[0].image_builder.keywords == {"year": 2023}
    assert calls[0].progress_log_path == progress_path
    assert calls[0].log_path == log_path
    assert calls[0].max_concurrent_tasks == 3
    assert calls[0].tile_scale == 6
    assert calls[0].input_df.to_dict("records") == [
        {
            "id": "p1",
            "decimalLatitude": 10.0,
            "decimalLongitude": 100.0,
        }
    ]
