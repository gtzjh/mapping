from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast
import importlib.util

import pandas as pd
import pytest

import datapreparation.gee.exporter as exporter
import datapreparation.gee.feature_collection as feature_collection
import datapreparation.gee.task_api as task_api
from datapreparation.gee.models import Chunk, Tile


class FakeProjection:
    def __init__(self, code: str) -> None:
        self.code = code
        self.scale: int | None = None

    def atScale(self, scale: int) -> FakeProjection:
        self.scale = scale
        return self


class FakeReducer:
    @staticmethod
    def first() -> str:
        return "first-reducer"


class FakeImage:
    def __init__(self) -> None:
        self.reduce_regions_kwargs: dict[str, object] | None = None

    def bandNames(self) -> object:
        raise AssertionError("crawler must not inspect image band schema")

    def reduceRegions(self, **kwargs: object) -> str:
        self.reduce_regions_kwargs = kwargs
        return "sampled-feature-collection"


class FakeTask:
    def __init__(
        self, description: str, operation_name: str = "projects/p/operations/op-1"
    ) -> None:
        self.config = {"description": description}
        self.operation_name = operation_name
        self.id = "task-1"
        self.started = False

    def start(self) -> None:
        self.started = True

    def status(self) -> dict[str, str]:
        return {"id": self.id, "name": self.operation_name}


class FakeExportTable:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.tasks: list[FakeTask] = []

    def toDrive(self, **kwargs: object) -> FakeTask:
        self.calls.append(kwargs)
        task = FakeTask(str(kwargs["description"]))
        self.tasks.append(task)
        return task


@dataclass(frozen=True)
class _ColumnConfig:
    latitude: str = "decimalLatitude"
    longitude: str = "decimalLongitude"


@dataclass(frozen=True)
class _Config:
    image_builder: Any
    columns: _ColumnConfig = _ColumnConfig()
    sample_scale: int = 30
    tile_scale: int = 4
    max_pixels_per_region: int | None = None
    drive_folder: str = "gee_step6"
    export_priority: int = 100


def _chunk() -> Chunk:
    tile = Tile(
        tile_id="UTM32648_n031_e107",
        utm_epsg=32648,
        lat_floor=31,
        lon_floor=107,
        tile_size_degrees=1.0,
    )
    return Chunk(
        chunk_id="UTM32648_n031_e107_0123456789abcdef",
        tile=tile,
        batch_idx=0,
        retry_count=0,
        num_points=2,
        points_df=pd.DataFrame(
            [
                {
                    "gbifID": "p1",
                    "decimalLatitude": 31.1,
                    "decimalLongitude": 107.1,
                },
                {
                    "gbifID": "p2",
                    "decimalLatitude": 31.2,
                    "decimalLongitude": 107.2,
                },
            ]
        ),
    )


def test_build_points_feature_collection_includes_only_configured_point_properties(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        feature_collection,
        "ee",
        SimpleNamespace(FeatureCollection=lambda geojson: geojson),
    )

    geojson = cast(
        dict[str, object],
        feature_collection.build_points_feature_collection(
            pd.DataFrame(
                [
                    {
                        "gbifID": "p1",
                        "eventYear": 2022,
                        "decimalLatitude": 10.0,
                        "decimalLongitude": 100.0,
                        "ignored": "x",
                    },
                    {
                        "gbifID": "p2",
                        "eventYear": 2022,
                        "decimalLatitude": 11.0,
                        "decimalLongitude": 101.0,
                        "ignored": "y",
                    },
                ]
            ),
            index_column="gbifID",
            latitude_column="decimalLatitude",
            longitude_column="decimalLongitude",
        ),
    )

    features = cast(list[dict[str, object]], geojson["features"])
    assert geojson["type"] == "FeatureCollection"
    assert features[0]["properties"] == {
        "gbifID": "p1",
        "decimalLatitude": 10.0,
        "decimalLongitude": 100.0,
    }
    assert features[1]["geometry"] == {"type": "Point", "coordinates": [101.0, 11.0]}


def test_exporter_calls_external_image_builder_and_reduce_regions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunk = _chunk()
    source_image = FakeImage()
    builder_calls: list[dict[str, object]] = []

    def image_builder(*, region: object, projection: object) -> FakeImage:
        builder_calls.append({"region": region, "projection": projection})
        return source_image

    monkeypatch.setattr(
        exporter, "build_points_feature_collection", lambda *args, **kwargs: "points"
    )
    monkeypatch.setattr(exporter, "build_tile_geometry", lambda tile: "tile-region")
    monkeypatch.setattr(
        exporter,
        "ee",
        SimpleNamespace(Projection=FakeProjection, Reducer=FakeReducer),
    )

    sampled = exporter.build_sampled_feature_collection(
        chunk=chunk,
        config=_Config(image_builder=image_builder, max_pixels_per_region=1000),
    )

    projection = cast(FakeProjection, builder_calls[0]["projection"])
    assert sampled == "sampled-feature-collection"
    assert "year" not in builder_calls[0]
    assert builder_calls[0]["region"] == "tile-region"
    assert projection.code == "EPSG:32648"
    assert projection.scale == 30
    assert source_image.reduce_regions_kwargs == {
        "collection": "points",
        "reducer": "first-reducer",
        "scale": 30,
        "crs": "EPSG:32648",
        "tileScale": 4,
        "maxPixelsPerRegion": 1000,
    }


def test_submit_drive_export_never_passes_selectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    export_table = FakeExportTable()
    fake_ee = SimpleNamespace(
        batch=SimpleNamespace(Export=SimpleNamespace(table=export_table))
    )
    monkeypatch.setattr(exporter, "ee", fake_ee)
    monkeypatch.setattr(
        exporter, "build_sampled_feature_collection", lambda **kwargs: "sampled"
    )

    chunk = _chunk()
    task = exporter.submit_drive_export(
        chunk=chunk, config=_Config(image_builder=lambda **kwargs: FakeImage())
    )

    assert "selectors" not in export_table.calls[0]
    assert export_table.tasks[0].started is True
    assert task.chunk_id == chunk.chunk_id
    assert task.drive_filename == f"{chunk.chunk_id}.csv"
    assert export_table.calls[0]["description"] == f"{chunk.chunk_id}_r0"
    assert export_table.calls[0]["fileNamePrefix"] == chunk.chunk_id


@pytest.mark.parametrize(
    ("operation", "expected_status"),
    [
        ({"metadata": {"state": "PENDING"}}, "SUBMITTED"),
        ({"metadata": {"state": "RUNNING"}}, "RUNNING"),
        ({"metadata": {"state": "SUCCEEDED"}}, "SUCCEEDED"),
        ({"metadata": {"state": "FAILED"}, "error": {"message": "boom"}}, "FAILED"),
        ({"metadata": {"state": "CANCELLED"}}, "CANCELLED"),
        ({"done": True}, "SUCCEEDED"),
    ],
)
def test_translate_operation_status(
    operation: dict[str, object], expected_status: str
) -> None:
    status, _message = task_api.translate_operation_status(operation)

    assert status == expected_status


def test_extract_submitted_task_and_malformed_description() -> None:
    task = FakeTask("chunk_a_r2", operation_name="projects/p/operations/op-2")

    submitted = task_api.extract_submitted_task(
        task,
        destination_uri="drive://gee_step6/chunk_a.csv",
    )

    assert submitted.chunk_id == "chunk_a"
    assert submitted.retry_count == 2
    assert submitted.task_id == "task-1"
    assert submitted.operation_name == "projects/p/operations/op-2"
    assert submitted.drive_folder == "gee_step6"
    assert submitted.drive_filename == "chunk_a.csv"

    with pytest.raises(ValueError, match="Malformed task description"):
        task_api.extract_submitted_task(
            FakeTask("missing-retry"),
            destination_uri="drive://gee_step6/missing-retry.csv",
        )


def test_no_generic_sources_module_exists() -> None:
    assert importlib.util.find_spec("datapreparation.gee.sources") is None


def test_project_source_builder_is_outside_generic_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import datapreparation.step6_gee_sources as step6_sources

    calls: list[dict[str, object]] = []

    def fake_build_source_image(
        source_name: str, *, year: int, region: object, projection: object
    ) -> str:
        calls.append(
            {
                "source_name": source_name,
                "year": year,
                "region": region,
                "projection": projection,
            }
        )
        return f"image-{source_name}"

    class FakeEeImage:
        @staticmethod
        def cat(images: list[str]) -> tuple[str, tuple[str, ...]]:
            return "cat", tuple(images)

    monkeypatch.setattr(step6_sources, "_build_source_image", fake_build_source_image)
    monkeypatch.setattr(step6_sources, "ee", SimpleNamespace(Image=FakeEeImage))

    image = step6_sources.build_step6_image(
        year=2022,
        region=cast(Any, "tile-region"),
        projection=cast(Any, "utm-projection"),
        source_names=("LandsatEVI", "DynamicWorld"),
    )

    assert image == ("cat", ("image-LandsatEVI", "image-DynamicWorld"))
    assert calls == [
        {
            "source_name": "LandsatEVI",
            "year": 2022,
            "region": "tile-region",
            "projection": "utm-projection",
        },
        {
            "source_name": "DynamicWorld",
            "year": 2022,
            "region": "tile-region",
            "projection": "utm-projection",
        },
    ]
