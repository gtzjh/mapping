from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast

import pytest

import datapreparation.utils.gee.exporter as exporter
import datapreparation.utils.gee.operations as operations
import datapreparation.utils.gee.sources as sources


@dataclass(frozen=True)
class FakeSubmittedTask:
    task_id: str
    operation_name: str
    task_description: str
    destination_uri: str
    status: str


class FakeImage:
    def __init__(self, source: object, band_names: list[str] | None = None) -> None:
        self.source = source
        self.band_names = list(band_names or [])
        self.reprojected_to: object | None = None
        self.unmask_value: object | None = None
        self.clip_geometry: object | None = None
        self.projection: object | None = None
        self.cast: str | None = None

    def select(
        self,
        band_names: str | list[str],
        new_names: list[str] | None = None,
    ) -> FakeImage:
        selected_names = [band_names] if isinstance(band_names, str) else list(band_names)
        self.band_names = list(new_names or selected_names)
        return self

    def rename(self, band_names: str | list[str]) -> FakeImage:
        self.band_names = [band_names] if isinstance(band_names, str) else list(band_names)
        return self

    def reproject(self, projection: object) -> FakeImage:
        self.reprojected_to = projection
        return self

    def addBands(self, other: FakeImage) -> FakeImage:
        merged = FakeImage(self.source, [*self.band_names, *other.band_names])
        merged.reprojected_to = self.reprojected_to or other.reprojected_to
        return merged

    def unmask(self, value: object, same_footprint: bool = False) -> FakeImage:
        self.unmask_value = (value, same_footprint)
        return self

    def clip(self, geometry: object) -> FakeImage:
        self.clip_geometry = geometry
        return self

    def toFloat(self) -> FakeImage:
        self.cast = "float"
        return self

    def toInt16(self) -> FakeImage:
        self.cast = "int16"
        return self

    def setDefaultProjection(self, projection: object) -> FakeImage:
        self.projection = projection
        return self


class FakeTerrain:
    def __init__(self) -> None:
        self.last_input: FakeImage | None = None

    def products(self, image: FakeImage) -> FakeImage:
        self.last_input = image
        return FakeImage("terrain", ["slope", "aspect"])


def test_build_source_image_for_dem_uses_schema_band_names(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_terrain = FakeTerrain()
    fake_ee = SimpleNamespace(
        Image=lambda source: FakeImage(source),
        Terrain=fake_terrain,
    )

    monkeypatch.setattr(
        sources,
        "output_columns_for_source",
        lambda name: ("DEM", "SLOPE", "ASPECT"),
    )
    monkeypatch.setattr(sources, "ee", fake_ee)

    result = cast(
        FakeImage,
        sources.build_source_image(
            "DEM",
            year=2022,
            tile_geometry=cast(Any, "tile-geometry"),
            projection=cast(Any, "utm-projection"),
        ),
    )

    assert result.band_names == ["DEM", "SLOPE", "ASPECT"]
    assert result.clip_geometry == "tile-geometry"
    assert result.projection == "utm-projection"
    assert result.cast == "float"
    assert fake_terrain.last_input is not None
    assert fake_terrain.last_input.reprojected_to == "utm-projection"


def test_build_source_image_rejects_unknown_source() -> None:
    with pytest.raises(ValueError, match="Unsupported source"):
        sources.build_source_image(
            "NotARealSource",
            year=2022,
            tile_geometry=cast(Any, "tile-geometry"),
            projection=cast(Any, "utm-projection"),
        )


def test_build_composite_image_adds_bands_in_configured_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_calls: list[dict[str, object]] = []

    def fake_build_source_image(
        source_name: str,
        *,
        year: int,
        tile_geometry: object,
        projection: object,
    ) -> FakeImage:
        recorded_calls.append(
            {
                "source_name": source_name,
                "year": year,
                "tile_geometry": tile_geometry,
                "projection": projection,
            }
        )
        band_names = {
            "DynamicWorld": ["LAND"],
            "DEM": ["DEM", "SLOPE", "ASPECT"],
        }[source_name]
        return FakeImage(source_name, band_names)

    monkeypatch.setattr(
        sources,
        "validate_source_names",
        lambda source_names: tuple(name.strip() for name in source_names),
    )
    monkeypatch.setattr(sources, "build_source_image", fake_build_source_image)

    result = cast(
        FakeImage,
        sources.build_composite_image(
            [" DynamicWorld ", "DEM"],
            year=2022,
            tile_geometry=cast(Any, "tile-geometry"),
            projection=cast(Any, "utm-projection"),
        ),
    )

    assert recorded_calls == [
        {
            "source_name": "DynamicWorld",
            "year": 2022,
            "tile_geometry": "tile-geometry",
            "projection": "utm-projection",
        },
        {
            "source_name": "DEM",
            "year": 2022,
            "tile_geometry": "tile-geometry",
            "projection": "utm-projection",
        },
    ]
    assert result.band_names == ["LAND", "DEM", "SLOPE", "ASPECT"]


def test_translate_operation_status_maps_common_states() -> None:
    submitted_status, submitted_error = operations.translate_operation_status(
        {"metadata": {"state": "PENDING"}}
    )
    running_status, running_error = operations.translate_operation_status(
        {"metadata": {"state": "RUNNING"}}
    )
    succeeded_status, succeeded_error = operations.translate_operation_status(
        {"done": True, "metadata": {"state": "SUCCEEDED"}}
    )
    cancelled_status, cancelled_error = operations.translate_operation_status(
        {"done": True, "metadata": {"state": "CANCELLED"}}
    )
    failed_status, failed_error = operations.translate_operation_status(
        {
            "done": True,
            "metadata": {"state": "FAILED"},
            "error": {"message": "quota exceeded"},
        }
    )

    assert (submitted_status, submitted_error) == ("SUBMITTED", "")
    assert (running_status, running_error) == ("RUNNING", "")
    assert (succeeded_status, succeeded_error) == ("SUCCEEDED", "")
    assert (cancelled_status, cancelled_error) == ("CANCELLED", "")
    assert (failed_status, failed_error) == ("FAILED", "quota exceeded")


def test_get_and_list_operations_use_ee_data(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: dict[str, object] = {}
    fake_ee = SimpleNamespace(
        data=SimpleNamespace(
            getOperation=lambda operation_name: {"name": operation_name},
            listOperations=lambda: [
                {"name": "op-1"},
                {"name": "op-2"},
                {"name": "op-3"},
            ],
        )
    )

    monkeypatch.setattr(operations, "ee", fake_ee)

    assert operations.get_operation("projects/test/operations/op-1") == {
        "name": "projects/test/operations/op-1"
    }
    assert operations.list_operations() == [
        {"name": "op-1"},
        {"name": "op-2"},
        {"name": "op-3"},
    ]
    assert operations.list_operations(2) == [{"name": "op-1"}, {"name": "op-2"}]
    assert recorded == {}


def test_extract_submitted_task_uses_status_name_fallback() -> None:
    class FakeTask:
        id = "task-123"
        name = None
        config = {"description": "chunk-desc"}

        @property
        def operation_name(self) -> None:
            return None

        def status(self) -> dict[str, str]:
            return {"name": "projects/test/operations/op-123"}

    submitted = operations.extract_submitted_task(
        cast(Any, FakeTask()),
        destination_uri="drive://gee_step6/chunk-desc.csv",
    )

    assert submitted.chunk_id == "chunk-desc"
    assert submitted.task_id == "task-123"
    assert submitted.operation_name == "projects/test/operations/op-123"
    assert submitted.task_description == "chunk-desc"
    assert submitted.drive_folder == "gee_step6"
    assert submitted.drive_filename == "chunk-desc.csv"
    assert submitted.destination_uri == "drive://gee_step6/chunk-desc.csv"
    assert submitted.retry_count == 0


def test_build_sampled_feature_collection_wires_reduce_regions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: dict[str, object] = {}

    class FakeProjection:
        def __init__(self, crs: str) -> None:
            self.crs = crs

        def atScale(self, scale: int) -> str:
            return f"{self.crs}@{scale}"

    class FakeReduceImage:
        def reduceRegions(self, **kwargs: object) -> dict[str, object]:
            recorded["reduceRegions"] = kwargs
            return {"kind": "sampled-feature-collection", **kwargs}

    fake_ee = SimpleNamespace(
        Projection=FakeProjection,
        Reducer=SimpleNamespace(first=lambda: "FIRST"),
    )

    def fake_build_composite_image(
        source_names: tuple[str, ...],
        *,
        year: int,
        tile_geometry: object,
        projection: object,
    ) -> FakeReduceImage:
        recorded["composite_call"] = {
            "source_names": source_names,
            "year": year,
            "tile_geometry": tile_geometry,
            "projection": projection,
        }
        return FakeReduceImage()

    monkeypatch.setattr(
        exporter,
        "build_points_feature_collection",
        lambda points_df, **kwargs: (
            recorded.setdefault("points_df", points_df),
            recorded.setdefault("point_kwargs", kwargs),
            "points-feature-collection",
        )[-1],
    )
    monkeypatch.setattr(exporter, "build_tile_geometry", lambda tile: f"geom:{tile.tile_id}")
    monkeypatch.setattr(exporter, "build_composite_image", fake_build_composite_image)
    monkeypatch.setattr(
        exporter,
        "selectors_for_sources",
        lambda source_names: ["id", "LAND", "DEM", "SLOPE", "ASPECT"],
    )
    monkeypatch.setattr(exporter, "ee", fake_ee)

    chunk = SimpleNamespace(
        year=2022,
        source_name="DynamicWorld+DEM",
        source_names=("DynamicWorld", "DEM"),
        tile=SimpleNamespace(tile_id="UTM32648_n031_e107", utm_epsg=32648),
        points_df="chunk-points",
    )
    config = SimpleNamespace(sample_scale=30, tile_scale=4, max_pixels_per_region=12345)

    sampled = cast(
        dict[str, object],
        exporter.build_sampled_feature_collection(
            chunk=cast(Any, chunk),
            config=cast(Any, config),
        ),
    )

    assert recorded["composite_call"] == {
        "source_names": ("DynamicWorld", "DEM"),
        "year": 2022,
        "tile_geometry": "geom:UTM32648_n031_e107",
        "projection": "EPSG:32648@30",
    }
    assert recorded["point_kwargs"] == {
        "id_col": "id",
        "latitude_col": "lat",
        "longitude_col": "lon",
    }
    assert recorded["reduceRegions"] == {
        "collection": "points-feature-collection",
        "reducer": "FIRST",
        "scale": 30,
        "crs": "EPSG:32648",
        "tileScale": 4,
        "maxPixelsPerRegion": 12345,
    }
    assert sampled["kind"] == "sampled-feature-collection"


def test_submit_drive_export_uses_drive_export_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: dict[str, object] = {}

    class FakeTask:
        def __init__(self) -> None:
            self.started = False
            self.id = "task-123"
            self.name = "projects/test/operations/op-123"
            self.config = {"description": "chunk-desc"}

        @property
        def operation_name(self) -> str:
            return self.name

        def start(self) -> None:
            self.started = True

    fake_task = FakeTask()
    fake_ee = SimpleNamespace(
        batch=SimpleNamespace(
            Export=SimpleNamespace(
                table=SimpleNamespace(
                    toDrive=lambda **kwargs: (
                        recorded.setdefault("toDrive_kwargs", kwargs),
                        fake_task,
                    )[-1]
                )
            )
        )
    )

    monkeypatch.setattr(
        exporter,
        "selectors_for_sources",
        lambda source_names: ["id", "LAND", "DEM", "SLOPE", "ASPECT"],
    )
    monkeypatch.setattr(
        exporter,
        "extract_submitted_task",
        lambda task, destination_uri: (
            recorded.setdefault("submitted_task_call", (task, destination_uri)),
            FakeSubmittedTask(
                task_id=task.id,
                operation_name=task.operation_name,
                task_description=task.config["description"],
                destination_uri=destination_uri,
                status="SUBMITTED",
            ),
        )[-1],
    )
    monkeypatch.setattr(exporter, "build_sampled_feature_collection", lambda **kwargs: "sampled-fc")
    monkeypatch.setattr(exporter, "ee", fake_ee)

    chunk = SimpleNamespace(
        source_name="DynamicWorld+DEM",
        source_names=("DynamicWorld", "DEM"),
        task_description="chunk-desc",
        file_name_prefix="chunk-desc",
        drive_filename="chunk-desc.csv",
    )
    config = SimpleNamespace(drive_folder="gee_step6", export_priority=100)

    submitted = exporter.submit_drive_export(
        chunk=cast(Any, chunk),
        config=cast(Any, config),
    )

    assert fake_task.started is True
    assert recorded["toDrive_kwargs"] == {
        "collection": "sampled-fc",
        "description": "chunk-desc",
        "folder": "gee_step6",
        "fileNamePrefix": "chunk-desc",
        "fileFormat": "CSV",
        "selectors": ["id", "LAND", "DEM", "SLOPE", "ASPECT"],
        "priority": 100,
    }
    assert recorded["submitted_task_call"] == (
        fake_task,
        "drive://gee_step6/chunk-desc.csv",
    )
    assert submitted == FakeSubmittedTask(
        task_id="task-123",
        operation_name="projects/test/operations/op-123",
        task_description="chunk-desc",
        destination_uri="drive://gee_step6/chunk-desc.csv",
        status="SUBMITTED",
    )
