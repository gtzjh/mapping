from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]
import pytest

from datapreparation.utils.gee.config import compute_partition_version
from datapreparation.utils.gee import input as gee_input
from datapreparation.utils.gee import partition as gee_partition


@dataclass(frozen=True)
class _ColumnConfig:
    index: str = "id"
    year: str = "year"
    latitude: str = "decimalLatitude"
    longitude: str = "decimalLongitude"


@dataclass(frozen=True)
class _RunConfig:
    input_path: Path
    parquet_file_pattern: str = "*.parquet"
    columns: _ColumnConfig = _ColumnConfig()
    year_list: tuple[int, ...] = (2022,)
    utm_latitude_min: float = -80.0
    utm_latitude_max: float = 84.0
    tile_size_degrees: float = 1.0
    batch_size: int = 2


def test_read_input_points_filters_years_and_utm_latitudes(tmp_path: Path) -> None:
    """Read only required parquet columns and drop rows outside the Step6 input window."""
    input_dir = tmp_path / "gbif"
    input_dir.mkdir()

    pd.DataFrame(
        {
            "id": ["keep_a", "drop_year", "drop_lat"],
            "year": [2022, 2021, 2022],
            "decimalLatitude": [10.0, 20.0, 85.0],
            "decimalLongitude": [100.0, 101.0, 102.0],
            "ignored": ["x", "y", "z"],
        }
    ).to_parquet(input_dir / "part_a.parquet", index=False)

    pd.DataFrame(
        {
            "id": ["keep_b", "keep_c"],
            "year": [2022, 2023],
            "decimalLatitude": [11.5, -79.5],
            "decimalLongitude": [103.0, -70.0],
            "ignored": ["q", "w"],
        }
    ).to_parquet(input_dir / "part_b.parquet", index=False)

    config = _RunConfig(input_path=input_dir, year_list=(2022, 2023))
    points_df = gee_input.read_input_points(config)  # type: ignore[arg-type]

    assert list(points_df.columns) == ["id", "year", "lat", "lon"]
    assert points_df.to_dict("records") == [
        {"id": "keep_a", "year": 2022, "lat": 10.0, "lon": 100.0},
        {"id": "keep_b", "year": 2022, "lat": 11.5, "lon": 103.0},
        {"id": "keep_c", "year": 2023, "lat": -79.5, "lon": -70.0},
    ]


def test_read_input_points_deduplicates_ids_by_default_and_logs_drop_count(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Default input loading should drop duplicate ids even if config lacks dedup_on_id."""
    input_file = tmp_path / "points.parquet"
    pd.DataFrame(
        {
            "id": ["keep_first", "keep_first", "keep_second"],
            "year": [2022, 2022, 2022],
            "decimalLatitude": [10.0, 11.0, 12.0],
            "decimalLongitude": [100.0, 101.0, 102.0],
        }
    ).to_parquet(input_file, index=False)

    caplog.set_level(logging.INFO)
    points_df = gee_input.read_input_points(_RunConfig(input_path=input_file))  # type: ignore[arg-type]

    assert points_df.to_dict("records") == [
        {"id": "keep_first", "year": 2022, "lat": 10.0, "lon": 100.0},
        {"id": "keep_second", "year": 2022, "lat": 12.0, "lon": 102.0},
    ]
    assert "phase=input_deduplicated" in caplog.text
    assert "duplicate_rows_dropped=1" in caplog.text


def test_read_input_points_logs_invalid_coordinate_and_utm_drops(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Coordinate-range drops should be counted before the narrower UTM latitude filter."""
    input_file = tmp_path / "points.parquet"
    pd.DataFrame(
        {
            "id": ["keep", "drop_lat_range", "drop_lon_range", "drop_utm_only"],
            "year": [2022, 2022, 2022, 2022],
            "decimalLatitude": [10.0, 91.0, 20.0, 85.0],
            "decimalLongitude": [100.0, 101.0, 181.0, 102.0],
        }
    ).to_parquet(input_file, index=False)

    caplog.set_level(logging.INFO)
    points_df = gee_input.read_input_points(_RunConfig(input_path=input_file))  # type: ignore[arg-type]

    assert points_df.to_dict("records") == [
        {"id": "keep", "year": 2022, "lat": 10.0, "lon": 100.0},
    ]
    assert "phase=input_coordinate_filter" in caplog.text
    assert "invalid_lat_rows=1" in caplog.text
    assert "invalid_lon_rows=1" in caplog.text
    assert "phase=input_utm_filter" in caplog.text
    assert "utm_rows_dropped=1" in caplog.text


def test_validate_required_columns_rejects_missing_column() -> None:
    """Raise a clear error when the parquet input contract is incomplete."""
    df = pd.DataFrame({"id": ["a"], "year": [2022], "decimalLatitude": [1.0]})

    with pytest.raises(ValueError, match="decimalLongitude"):
        gee_input.validate_required_columns(df, _ColumnConfig())  # type: ignore[arg-type]


def test_utm_epsg_for_lonlat_uses_zone_and_hemisphere() -> None:
    """Infer EPSG:326xx/327xx from longitude zone and latitude hemisphere."""
    assert gee_partition.utm_epsg_for_lonlat(lon=7.1, lat=45.2) == 32632
    assert gee_partition.utm_epsg_for_lonlat(lon=-74.2, lat=-12.0) == 32718


def test_tile_id_round_trip_preserves_coordinates() -> None:
    """Format and parse the Step6 tile id contract without losing tile metadata."""
    tile_id = gee_partition.format_tile_id(utm_epsg=32632, lat_floor=31, lon_floor=107)

    tile = gee_partition.parse_tile_id(tile_id, tile_size_degrees=1.0)

    assert tile_id == "UTM32632_n031_e107"
    assert tile.tile_id == tile_id
    assert tile.utm_epsg == 32632
    assert tile.lat_floor == 31
    assert tile.lon_floor == 107
    assert tile.tile_size_degrees == pytest.approx(1.0)


def test_parse_tile_id_round_trip_preserves_non_unit_tile_size() -> None:
    """Tile parsing should keep the configured tile size instead of assuming 1 degree."""
    original_tile = gee_partition.tile_for_lonlat(
        lon=107.8,
        lat=31.2,
        tile_size_degrees=2.0,
    )

    parsed_tile = gee_partition.parse_tile_id(
        original_tile.tile_id,
        tile_size_degrees=2.0,
    )

    assert parsed_tile == original_tile


def test_build_chunks_creates_one_composite_chunk_per_tile_year_batch() -> None:
    """Build one composite chunk per tile-year-batch, with stable ids and filenames."""
    points_df = pd.DataFrame(
        [
            {"id": "c_id", "year": 2022, "lat": 31.2, "lon": 107.8},
            {"id": "a_id", "year": 2022, "lat": 31.1, "lon": 107.4},
            {"id": "b_id", "year": 2022, "lat": 31.3, "lon": 107.2},
            {"id": "d_id", "year": 2023, "lat": 31.4, "lon": 107.6},
            {"id": "e_id", "year": 2022, "lat": 31.1, "lon": 108.2},
        ]
    )

    chunks = gee_partition.build_chunks(
        points_df=points_df,
        source_names=("GSE", "DEM"),
        config=_RunConfig(input_path=Path("unused"), batch_size=2),
    )

    assert [chunk.chunk_id for chunk in chunks] == [
        "UTM32648_n031_e107_2022_Composite_b000",
        "UTM32648_n031_e107_2022_Composite_b001",
        "UTM32648_n031_e107_2023_Composite_b000",
        "UTM32649_n031_e108_2022_Composite_b000",
    ]
    assert [chunk.source_name for chunk in chunks] == ["Composite"] * 4
    assert [chunk.source_names for chunk in chunks] == [("GSE", "DEM")] * 4
    assert [chunk.file_name_prefix for chunk in chunks] == [
        "UTM32648_n031_e107_2022_Composite_b000_r0",
        "UTM32648_n031_e107_2022_Composite_b001_r0",
        "UTM32648_n031_e107_2023_Composite_b000_r0",
        "UTM32649_n031_e108_2022_Composite_b000_r0",
    ]
    assert [chunk.task_description for chunk in chunks] == [
        "UTM32648_n031_e107_2022_Composite_b000_r0",
        "UTM32648_n031_e107_2022_Composite_b001_r0",
        "UTM32648_n031_e107_2023_Composite_b000_r0",
        "UTM32649_n031_e108_2022_Composite_b000_r0",
    ]
    assert [chunk.drive_filename for chunk in chunks] == [
        "UTM32648_n031_e107_2022_Composite_b000_r0.csv",
        "UTM32648_n031_e107_2022_Composite_b001_r0.csv",
        "UTM32648_n031_e107_2023_Composite_b000_r0.csv",
        "UTM32649_n031_e108_2022_Composite_b000_r0.csv",
    ]
    assert chunks[0].points_df["id"].tolist() == ["a_id", "b_id"]
    assert chunks[1].points_df["id"].tolist() == ["c_id"]
    assert chunks[2].points_df["id"].tolist() == ["d_id"]
    assert chunks[3].points_df["id"].tolist() == ["e_id"]


def test_compute_partition_version_changes_when_source_tuple_changes() -> None:
    """Include composite source configuration in the partition fingerprint."""
    baseline = compute_partition_version(
        tile_size_degrees=1.0,
        utm_latitude_min=-80.0,
        utm_latitude_max=84.0,
        source_names=("GSE", "DEM"),
    )
    changed = compute_partition_version(
        tile_size_degrees=1.0,
        utm_latitude_min=-80.0,
        utm_latitude_max=84.0,
        source_names=("GSE",),
    )

    assert baseline != changed
