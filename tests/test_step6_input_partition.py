from __future__ import annotations

from dataclasses import dataclass
import pandas as pd
import pytest

from datapreparation.gee import input as gee_input
from datapreparation.gee import partition as gee_partition


@dataclass(frozen=True)
class _ColumnConfig:
    latitude: str = "decimalLatitude"
    longitude: str = "decimalLongitude"


@dataclass(frozen=True)
class _RunConfig:
    columns: _ColumnConfig = _ColumnConfig()
    utm_latitude_min: float = -80.0
    utm_latitude_max: float = 84.0
    tile_size_degrees: float = 1.0
    batch_size: int = 2


def test_clean_input_points_filters_coordinates_and_preserves_names() -> None:
    input_df = pd.DataFrame(
        {
            "gbifID": [" keep_a ", " ", "drop_year", "drop_lat", "drop_lon", "NA"],
            "eventYear": [2022, 2022, 2021, 2022, 2022, 2023],
            "decimalLatitude": [10.0, 11.0, 20.0, 85.0, 20.0, -79.5],
            "decimalLongitude": [100.0, 101.0, 102.0, 103.0, 181.0, -70.0],
            "ignored": ["x", "y", "z", "q", "w", "v"],
        }
    ).set_index("gbifID")

    points_df = gee_input.clean_input_points(input_df, _RunConfig())

    assert list(points_df.columns) == [
        "gbifID",
        "decimalLatitude",
        "decimalLongitude",
    ]
    assert points_df.to_dict("records") == [
        {
            "gbifID": "keep_a",
            "decimalLatitude": 10.0,
            "decimalLongitude": 100.0,
        },
        {
            "gbifID": "drop_year",
            "decimalLatitude": 20.0,
            "decimalLongitude": 102.0,
        },
        {
            "gbifID": "NA",
            "decimalLatitude": -79.5,
            "decimalLongitude": -70.0,
        },
    ]


def test_copy_input_point_columns_rejects_missing_columns_and_copies_only_three() -> (
    None
):
    with pytest.raises(ValueError, match="decimalLongitude"):
        gee_input.validate_required_columns(
            pd.DataFrame(
                {"decimalLatitude": [1.0]},
                index=pd.Index(["a"], name="gbifID"),
            ),
            _ColumnConfig(),
        )

    raw_df = pd.DataFrame(
        {
            "gbifID": ["a"],
            "eventYear": [2022],
            "decimalLatitude": [10.0],
            "decimalLongitude": [100.0],
            "extra": ["ignored"],
        }
    ).set_index("gbifID")

    copied_df = gee_input.copy_input_point_columns(raw_df, _ColumnConfig())
    raw_df.index = pd.Index(["mutated"], name="gbifID")

    assert list(copied_df.columns) == [
        "gbifID",
        "decimalLatitude",
        "decimalLongitude",
    ]
    assert copied_df.iloc[0]["gbifID"] == "a"


def test_clean_input_points_does_not_require_or_filter_year_like_columns() -> None:
    input_df = pd.DataFrame(
        {
            "gbifID": ["fraction_year", "keep"],
            "eventYear": [2022.5, "not-a-year"],
            "decimalLatitude": [10.0, 11.0],
            "decimalLongitude": [100.0, 101.0],
        }
    ).set_index("gbifID")

    points_df = gee_input.clean_input_points(input_df, _RunConfig())
    assert points_df.to_dict("records") == [
        {
            "gbifID": "fraction_year",
            "decimalLatitude": 10.0,
            "decimalLongitude": 100.0,
        },
        {
            "gbifID": "keep",
            "decimalLatitude": 11.0,
            "decimalLongitude": 101.0,
        },
    ]


def test_clean_input_points_rejects_duplicate_named_index_after_filtering() -> None:
    input_df = pd.DataFrame(
        {
            "gbifID": ["duplicate", "duplicate"],
            "decimalLatitude": [10.0, 11.0],
            "decimalLongitude": [100.0, 101.0],
        }
    ).set_index("gbifID")

    with pytest.raises(ValueError, match="index values must be unique"):
        gee_input.clean_input_points(input_df, _RunConfig())


def test_utm_epsg_tile_id_and_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    rectangles: list[tuple[list[float], bool]] = []

    class FakeGeometry:
        @staticmethod
        def Rectangle(
            bounds: list[float], *, geodesic: bool
        ) -> tuple[list[float], bool]:
            rectangles.append((bounds, geodesic))
            return bounds, geodesic

    monkeypatch.setattr(
        gee_partition, "ee", type("FakeEe", (), {"Geometry": FakeGeometry})
    )

    assert gee_partition.utm_epsg_for_lonlat(lon=7.1, lat=45.2) == 32632
    assert gee_partition.utm_epsg_for_lonlat(lon=-74.2, lat=-12.0) == 32718

    tile = gee_partition.tile_for_lonlat(lon=107.8, lat=31.2, tile_size_degrees=1.0)
    parsed = gee_partition.parse_tile_id(tile.tile_id, tile_size_degrees=1.0)
    geometry = gee_partition.build_tile_geometry(tile)

    assert tile.tile_id == "UTM32648_n031_e107"
    assert parsed == tile
    assert geometry == ([107.0, 31.0, 108.0, 32.0], False)
    assert rectangles == [([107.0, 31.0, 108.0, 32.0], False)]


def test_tile_id_rejects_non_integer_degree_lower_bounds() -> None:
    with pytest.raises(ValueError, match="整数度"):
        gee_partition.tile_for_lonlat(lon=107.8, lat=31.2, tile_size_degrees=0.25)


def test_build_chunks_uses_point_only_hash_and_stable_batch_order() -> None:
    points_df = pd.DataFrame(
        [
            {
                "gbifID": "c_id",
                "eventYear": 2022,
                "decimalLatitude": 31.2,
                "decimalLongitude": 107.8,
            },
            {
                "gbifID": "a_id",
                "eventYear": 2022,
                "decimalLatitude": 31.1,
                "decimalLongitude": 107.4,
            },
            {
                "gbifID": "b_id",
                "eventYear": 2022,
                "decimalLatitude": 31.3,
                "decimalLongitude": 107.2,
            },
            {
                "gbifID": "d_id",
                "eventYear": 2023,
                "decimalLatitude": 31.4,
                "decimalLongitude": 107.6,
            },
            {
                "gbifID": "e_id",
                "eventYear": 2022,
                "decimalLatitude": 31.1,
                "decimalLongitude": 108.2,
            },
        ]
    )

    chunks = gee_partition.build_chunks(
        points_df=points_df,
        config=_RunConfig(batch_size=2),
    )

    assert chunks[0].chunk_id.startswith("UTM32648_n031_e107_")
    assert chunks[1].chunk_id.startswith("UTM32648_n031_e107_")
    assert chunks[2].chunk_id.startswith("UTM32649_n031_e108_")
    assert [chunk.drive_filename for chunk in chunks] == [
        f"{chunk.chunk_id}.csv" for chunk in chunks
    ]
    assert [chunk.task_description for chunk in chunks] == [
        f"{chunk.chunk_id}_r0" for chunk in chunks
    ]
    assert len({chunk.chunk_id for chunk in chunks}) == 3
    assert chunks[0].points_df["gbifID"].tolist() == ["a_id", "b_id"]
    assert chunks[1].points_df["gbifID"].tolist() == ["c_id", "d_id"]
    assert chunks[2].points_df["gbifID"].tolist() == ["e_id"]
    assert list(chunks[0].points_df.columns) == [
        "gbifID",
        "decimalLatitude",
        "decimalLongitude",
    ]
    assert not hasattr(chunks[0], "year")


def test_build_chunks_hash_is_stable_across_runs_and_changes_with_point_data() -> (
    None
):
    points_df = pd.DataFrame(
        [
            {
                "gbifID": "a_id",
                "decimalLatitude": 31.1,
                "decimalLongitude": 107.4,
            }
        ]
    )

    first = gee_partition.build_chunks(points_df=points_df, config=_RunConfig())[0]
    repeated = gee_partition.build_chunks(points_df=points_df, config=_RunConfig())[0]

    id_changed_df = points_df.copy()
    id_changed_df.loc[0, "gbifID"] = "changed_id"
    lat_changed_df = points_df.copy()
    lat_changed_df.loc[0, "decimalLatitude"] = 31.2

    id_changed = gee_partition.build_chunks(
        points_df=id_changed_df,
        config=_RunConfig(),
    )[0]
    lat_changed = gee_partition.build_chunks(
        points_df=lat_changed_df,
        config=_RunConfig(),
    )[0]

    assert first.chunk_id == repeated.chunk_id
    assert first.chunk_id != id_changed.chunk_id
    assert first.chunk_id != lat_changed.chunk_id


def test_build_chunks_hash_changes_with_point_column_names() -> None:
    points_df = pd.DataFrame(
        [
            {
                "point_id": "a_id",
                "lat": 31.1,
                "lon": 107.4,
            }
        ]
    )

    @dataclass(frozen=True)
    class CustomColumnConfig:
        latitude: str = "lat"
        longitude: str = "lon"

    @dataclass(frozen=True)
    class CustomRunConfig:
        columns: CustomColumnConfig = CustomColumnConfig()
        utm_latitude_min: float = -80.0
        utm_latitude_max: float = 84.0
        tile_size_degrees: float = 1.0
        batch_size: int = 2

    default_named = pd.DataFrame(
        [
            {
                "gbifID": "a_id",
                "decimalLatitude": 31.1,
                "decimalLongitude": 107.4,
            }
        ]
    )

    first = gee_partition.build_chunks(
        points_df=default_named,
        config=_RunConfig(),
    )[0]
    renamed = gee_partition.build_chunks(
        points_df=points_df,
        config=CustomRunConfig(),
    )[0]

    assert first.chunk_id != renamed.chunk_id
