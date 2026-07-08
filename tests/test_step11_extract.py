from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import logging
from pathlib import Path
import sys

import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datapreparation import step11_extract as step11  # noqa: E402


@contextmanager
def capture_step11_logs(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    old_handlers = list(step11.logger.handlers)
    old_propagate = step11.logger.propagate
    for handler in old_handlers:
        step11.logger.removeHandler(handler)
    step11.logger.addHandler(caplog.handler)
    step11.logger.propagate = False
    try:
        yield
    finally:
        step11.logger.removeHandler(caplog.handler)
        for handler in old_handlers:
            step11.logger.addHandler(handler)
        step11.logger.propagate = old_propagate


def write_test_raster(
    path: Path,
    data: np.ndarray,
    *,
    transform: Affine | None = None,
    crs: str = "EPSG:4326",
    nodata: int | float | None = None,
    dtype: str | None = None,
    descriptions: tuple[str | None, ...] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raster_dtype = dtype if dtype is not None else str(data.dtype)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=data.shape[0],
        dtype=raster_dtype,
        crs=crs,
        transform=transform if transform is not None else from_origin(0.0, 2.0, 1.0, 1.0),
        nodata=nodata,
    ) as dataset:
        dataset.write(data.astype(raster_dtype, copy=False))
        if descriptions is not None:
            dataset.descriptions = descriptions


def aef_descriptions(count: int = 64) -> tuple[str, ...]:
    return tuple(f"A{i:02d}" for i in range(count))


def write_aef_simple_vrt(vrt_path: Path, source_path: str) -> None:
    band_xml = "\n".join(
        f"""  <VRTRasterBand dataType="Int8" band="{band_index + 1}">
    <Description>A{band_index:02d}</Description>
    <NoDataValue>-128</NoDataValue>
    <SimpleSource>
      <SourceFilename relativeToVRT="0">{source_path}</SourceFilename>
      <SourceBand>{band_index + 1}</SourceBand>
    </SimpleSource>
  </VRTRasterBand>"""
        for band_index in range(64)
    )
    vrt_path.write_text(
        f"""<VRTDataset rasterXSize="2" rasterYSize="2">
  <SRS>EPSG:4326</SRS>
  <GeoTransform>0, 1, 0, 2, 0, -1</GeoTransform>
{band_xml}
  <GDALWarpOptions>
    <SourceDataset relativeToVRT="0">{source_path}</SourceDataset>
  </GDALWarpOptions>
</VRTDataset>
""",
        encoding="utf-8",
    )


def make_aef_tile(tmp_path: Path, name: str = "tile") -> tuple[Path, Path]:
    aef_dir = tmp_path / "AEF" / "v1" / "annual" / "2024" / "30N"
    tiff_path = aef_dir / f"{name}.tiff"
    vrt_path = aef_dir / f"{name}.vrt"
    data = np.zeros((64, 2, 2), dtype=np.int8)
    for band_index in range(64):
        data[band_index, :, :] = band_index
    data[0, 0, 0] = step11.AEF_NODATA
    write_test_raster(
        tiff_path,
        data,
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=step11.AEF_NODATA,
        descriptions=aef_descriptions(),
    )
    write_aef_simple_vrt(vrt_path, f"/vsis3/bucket/{name}.tiff")
    return vrt_path, tiff_path


def test_constants_and_year_paths_follow_spec(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert step11.OUTPUT_DIR == Path("LargeImages/masked")

    monkeypatch.setattr(step11, "OUTPUT_DIR", tmp_path / "LargeImages" / "masked")

    paths = step11.year_paths(2024)

    assert step11.YEARS == (2024,)
    assert step11.AEF_DIR == Path("LargeImages/AEF/v1/annual")
    assert step11.LULC_DIR == Path("LargeImages/LULC")
    assert step11.TMP_DIR_TEMPLATE == "_tmp_{year}"
    assert step11.OUTPUT_BLOCK_SIZE == 512
    assert step11.AEF_NODATA == -128
    assert step11.LULC_SOURCE_NODATA == 0
    assert step11.OUTPUT_NODATA == -128
    assert step11.OUTPUT_DTYPE == "int8"
    assert step11.LULC_RETAINED_CLASSES == (2, 11)
    assert step11.OUTPUT_COMPRESSION == "deflate"
    assert step11.OUTPUT_PREDICTOR == 2
    assert step11.OUTPUT_ZLEVEL is None
    assert step11.OUTPUT_ZSTD_LEVEL is None
    assert step11.OUTPUT_NUM_THREADS is None
    assert step11.BUILD_OVERVIEWS is True
    assert step11.OVERVIEW_LEVELS == (2, 4, 8, 16, 32)
    assert step11.OVERVIEW_RESAMPLING == rasterio.enums.Resampling.nearest
    assert paths == {
        "output_year_dir": tmp_path / "LargeImages" / "masked" / "2024",
        "tmp_dir": tmp_path / "LargeImages" / "masked" / "_tmp_2024",
        "tmp_vrt_dir": tmp_path / "LargeImages" / "masked" / "_tmp_2024" / "vrt",
    }


def test_find_year_aef_vrts_and_lulc_rasters_return_sorted_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    lulc_dir = tmp_path / "LULC"
    for path in (
        aef_dir / "2024" / "30N" / "b.vrt",
        aef_dir / "2024" / "30N" / "a.vrt",
        aef_dir / "2024" / "30N" / "a.tiff",
        aef_dir / "2023" / "30N" / "old.vrt",
        lulc_dir / "31T_2024.tif",
        lulc_dir / "30T_2024.tif",
        lulc_dir / "30T_2023.tif",
        lulc_dir / "notes.txt",
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "LULC_DIR", lulc_dir)

    assert step11.find_year_aef_vrts(2024) == [
        aef_dir / "2024" / "30N" / "a.vrt",
        aef_dir / "2024" / "30N" / "b.vrt",
    ]
    assert step11.find_year_lulc_rasters(2024) == [
        lulc_dir / "30T_2024.tif",
        lulc_dir / "31T_2024.tif",
    ]


def test_output_path_for_aef_vrt_preserves_year_relative_structure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    aef_dir = tmp_path / "LargeImages" / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path = aef_dir / "2024" / "30N" / "tile-name.vrt"

    assert step11.output_path_for_aef_vrt(vrt_path, 2024) == (
        output_dir / "2024" / "30N" / "tile-name.tif"
    )


def test_configure_file_logging_adds_single_root_file_handler(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "step11_extract.log"
    root_logger = logging.getLogger()
    old_handlers = list(root_logger.handlers)
    try:
        for handler in old_handlers:
            root_logger.removeHandler(handler)

        step11.configure_file_logging(log_file)
        step11.configure_file_logging(log_file)

        file_handlers = [
            handler
            for handler in root_logger.handlers
            if isinstance(handler, logging.FileHandler)
            and Path(handler.baseFilename).resolve() == log_file.resolve()
        ]
        assert log_file.parent.is_dir()
        assert len(file_handlers) == 1
        assert file_handlers[0].level == logging.INFO
    finally:
        for handler in list(root_logger.handlers):
            handler.close()
            root_logger.removeHandler(handler)
        for handler in old_handlers:
            root_logger.addHandler(handler)


def test_write_local_source_vrt_rewrites_source_dataset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    source_dir = aef_dir / "2024" / "30N"
    source_dir.mkdir(parents=True)
    vrt_path = source_dir / "tile.vrt"
    local_tiff = source_dir / "tile.tiff"
    local_tiff.touch()
    vrt_path.write_text(
        """<VRTDataset rasterXSize="2" rasterYSize="2" subClass="VRTWarpedDataset">
  <GDALWarpOptions>
    <SourceDataset relativeToVRT="0">/vsis3/bucket/tile.tiff</SourceDataset>
  </GDALWarpOptions>
</VRTDataset>
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)

    rewritten_path = step11.write_local_source_vrt(vrt_path, tmp_path / "tmp_vrt")

    assert rewritten_path == tmp_path / "tmp_vrt" / "2024" / "30N" / "tile.vrt"
    text = rewritten_path.read_text(encoding="utf-8")
    assert str(local_tiff) in text
    assert "/vsis3/" not in text


def test_write_local_source_vrt_rewrites_sources_and_rewritten_vrt_opens(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    source_dir = aef_dir / "2024" / "30N"
    tiff_path = source_dir / "tile.tiff"
    vrt_path = source_dir / "tile.vrt"
    data = np.zeros((64, 2, 2), dtype=np.int8)
    for band_index in range(64):
        data[band_index, :, :] = band_index
    data[0, 0, 0] = step11.AEF_NODATA
    write_test_raster(
        tiff_path,
        data,
        crs="EPSG:4326",
        nodata=step11.AEF_NODATA,
        descriptions=aef_descriptions(),
    )
    write_aef_simple_vrt(vrt_path, "/vsis3/bucket/tile.tiff")
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)

    rewritten_path = step11.write_local_source_vrt(vrt_path, tmp_path / "tmp_vrt")

    text = rewritten_path.read_text(encoding="utf-8")
    assert str(tiff_path) in text
    assert "/vsis3/" not in text
    with rasterio.open(rewritten_path) as dataset:
        assert dataset.count == 64
        assert dataset.descriptions[:3] == ("A00", "A01", "A02")
        assert dataset.dtypes[0] == "int8"
        assert dataset.read(1).tolist() == [[-128, 0], [0, 0]]
        assert dataset.read(6).tolist() == [[5, 5], [5, 5]]


def test_checked_aef_dataset_rejects_bad_band_count(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    raster_path = tmp_path / "bad.tif"
    data = np.zeros((1, 2, 2), dtype=np.int8)
    write_test_raster(
        raster_path,
        data,
        crs="EPSG:4326",
        nodata=step11.AEF_NODATA,
        descriptions=("A00",),
    )

    with rasterio.open(raster_path) as dataset:
        with capture_step11_logs(caplog), caplog.at_level(logging.WARNING, logger=step11.logger.name):
            result = step11.checked_aef_dataset(dataset)

    assert result is False
    assert "expected 64 bands" in caplog.text


def test_checked_aef_dataset_accepts_valid_aef(tmp_path: Path) -> None:
    raster_path = tmp_path / "valid.tif"
    data = np.zeros((64, 2, 2), dtype=np.int8)
    write_test_raster(
        raster_path,
        data,
        crs="EPSG:4326",
        nodata=step11.AEF_NODATA,
        descriptions=aef_descriptions(),
    )

    with rasterio.open(raster_path) as dataset:
        assert step11.checked_aef_dataset(dataset) is True


def test_raster_wgs84_bounds_returns_dataset_bounds_in_lonlat(tmp_path: Path) -> None:
    raster_path = tmp_path / "bounds.tif"
    data = np.zeros((64, 2, 2), dtype=np.int8)
    write_test_raster(
        raster_path,
        data,
        crs="EPSG:4326",
        nodata=step11.AEF_NODATA,
        descriptions=aef_descriptions(),
    )

    with rasterio.open(raster_path) as dataset:
        bounds = step11.raster_wgs84_bounds(dataset)

    assert bounds == pytest.approx((0.0, 0.0, 2.0, 2.0))


def test_bboxes_intersect_handles_touching_and_disjoint_boxes() -> None:
    assert step11.bboxes_intersect((0.0, 0.0, 2.0, 2.0), (1.0, 1.0, 3.0, 3.0))
    assert step11.bboxes_intersect((0.0, 0.0, 2.0, 2.0), (2.0, 1.0, 3.0, 3.0))
    assert not step11.bboxes_intersect((0.0, 0.0, 2.0, 2.0), (2.1, 1.0, 3.0, 3.0))


def test_find_lulc_candidates_uses_wgs84_bounds_sorted(tmp_path: Path) -> None:
    aef_path = tmp_path / "aef.tif"
    inside_lulc = tmp_path / "b_inside_2024.tif"
    outside_lulc = tmp_path / "a_outside_2024.tif"
    data_aef = np.zeros((64, 2, 2), dtype=np.int8)
    data_lulc = np.ones((1, 2, 2), dtype=np.uint8)
    write_test_raster(
        aef_path,
        data_aef,
        crs="EPSG:4326",
        nodata=step11.AEF_NODATA,
        descriptions=aef_descriptions(),
    )
    write_test_raster(
        inside_lulc,
        data_lulc,
        transform=from_origin(1.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=step11.LULC_SOURCE_NODATA,
    )
    write_test_raster(
        outside_lulc,
        data_lulc,
        transform=from_origin(10.0, 12.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=step11.LULC_SOURCE_NODATA,
    )

    with rasterio.open(aef_path) as aef_dataset:
        candidates = step11.find_lulc_candidates(aef_dataset, [outside_lulc, inside_lulc])

    assert candidates == [inside_lulc]


def test_destination_windows_use_fixed_block_size_and_clip_edges() -> None:
    windows = list(step11.destination_windows(width=5, height=4, block_size=3))

    assert [(window.col_off, window.row_off, window.width, window.height) for window in windows] == [
        (0, 0, 3, 3),
        (3, 0, 2, 3),
        (0, 3, 3, 1),
        (3, 3, 2, 1),
    ]


def test_temporary_output_path_stays_in_same_dir_with_tmp_before_suffix(tmp_path: Path) -> None:
    output_path = tmp_path / "tile.tif"

    assert step11.temporary_output_path(output_path) == tmp_path / "tile.tmp.tif"


def test_build_output_profile_and_band_descriptions_round_trip(tmp_path: Path) -> None:
    aef_path = tmp_path / "aef.tif"
    output_path = tmp_path / "out.tif"
    data = np.zeros((64, 4, 4), dtype=np.int8)
    write_test_raster(
        aef_path,
        data,
        crs="EPSG:4326",
        nodata=step11.AEF_NODATA,
        descriptions=aef_descriptions(),
    )

    with rasterio.open(aef_path) as aef_dataset:
        profile = step11.build_output_profile(aef_dataset)
        with rasterio.open(output_path, "w", **profile) as output:
            step11.set_output_band_descriptions(output, aef_dataset)
            output_data = np.zeros((65, 4, 4), dtype=np.int8)
            output_data[0, 0, 0] = step11.OUTPUT_NODATA
            output.write(output_data)

    with rasterio.open(output_path) as result:
        assert result.count == 65
        assert result.crs.to_string() == "EPSG:4326"
        assert result.nodata == step11.OUTPUT_NODATA
        assert result.descriptions[:3] == ("A00", "A01", "A02")
        assert result.descriptions[63] == "A63"
        assert result.descriptions[64] == step11.LULC_BAND_NAME
        assert result.dtypes[0] == "int8"
        assert result.read(1)[0, 0] == step11.OUTPUT_NODATA


def test_build_output_profile_uses_configurable_compression(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    aef_path = tmp_path / "aef.tif"
    write_test_raster(
        aef_path,
        np.zeros((64, 2, 2), dtype=np.int8),
        nodata=step11.AEF_NODATA,
        descriptions=aef_descriptions(),
    )

    with rasterio.open(aef_path) as aef_dataset:
        default_profile = step11.build_output_profile(aef_dataset)

        monkeypatch.setattr(step11, "OUTPUT_COMPRESSION", "zstd")
        monkeypatch.setattr(step11, "OUTPUT_ZSTD_LEVEL", 9)
        monkeypatch.setattr(step11, "OUTPUT_NUM_THREADS", "ALL_CPUS")
        zstd_profile = step11.build_output_profile(aef_dataset)

    assert default_profile["compress"] == "deflate"
    assert default_profile["predictor"] == 2
    assert "zlevel" not in default_profile
    assert "zstd_level" not in default_profile
    assert "num_threads" not in default_profile
    assert zstd_profile["compress"] == "zstd"
    assert zstd_profile["predictor"] == 2
    assert zstd_profile["zstd_level"] == 9
    assert zstd_profile["num_threads"] == "ALL_CPUS"
    assert "zlevel" not in zstd_profile


def test_build_output_overviews_filters_duplicate_dimensions_for_small_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    aef_path = tmp_path / "aef.tif"
    output_path = tmp_path / "out.tif"
    write_test_raster(
        aef_path,
        np.zeros((64, 2, 2), dtype=np.int8),
        nodata=step11.AEF_NODATA,
        descriptions=aef_descriptions(),
    )
    monkeypatch.setattr(step11, "BUILD_OVERVIEWS", True)
    monkeypatch.setattr(step11, "OVERVIEW_LEVELS", (2, 4, 8, 16, 32))

    with rasterio.open(aef_path) as aef_dataset:
        profile = step11.build_output_profile(aef_dataset)
        with rasterio.open(output_path, "w", **profile) as output:
            output.write(np.zeros((65, 2, 2), dtype=np.int8))
            step11.build_output_overviews(output)

    with rasterio.open(output_path) as output:
        assert output.overviews(1) == [2]
        assert output.tags(ns="rio_overview")["resampling"] == "nearest"


def test_build_output_overviews_skips_when_no_valid_levels_remain(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    aef_path = tmp_path / "aef.tif"
    output_path = tmp_path / "out.tif"
    write_test_raster(
        aef_path,
        np.zeros((64, 1, 1), dtype=np.int8),
        nodata=step11.AEF_NODATA,
        descriptions=aef_descriptions(),
    )
    monkeypatch.setattr(step11, "BUILD_OVERVIEWS", True)
    monkeypatch.setattr(step11, "OVERVIEW_LEVELS", (1, 2, 4))

    with rasterio.open(aef_path) as aef_dataset:
        profile = step11.build_output_profile(aef_dataset)
        with rasterio.open(output_path, "w", **profile) as output:
            output.write(np.zeros((65, 1, 1), dtype=np.int8))
            step11.build_output_overviews(output)

    with rasterio.open(output_path) as output:
        assert output.overviews(1) == []
        assert output.tags(ns="rio_overview") == {}


def test_read_lulc_mosaic_same_grid_nearest_and_nodata_conversion(tmp_path: Path) -> None:
    aef_path = tmp_path / "aef.tif"
    lulc_path = tmp_path / "lulc_2024.tif"
    aef_data = np.zeros((64, 2, 2), dtype=np.int8)
    lulc_data = np.array([[[1, 0], [2, 3]]], dtype=np.uint8)
    transform = from_origin(0.0, 2.0, 1.0, 1.0)
    write_test_raster(
        aef_path,
        aef_data,
        transform=transform,
        crs="EPSG:4326",
        nodata=-128,
        descriptions=aef_descriptions(),
    )
    write_test_raster(lulc_path, lulc_data, transform=transform, crs="EPSG:4326", nodata=0)

    with rasterio.open(aef_path) as aef_dataset:
        with step11.open_lulc_vrts([lulc_path], aef_dataset) as lulc_vrts:
            result = step11.read_lulc_mosaic(lulc_vrts, rasterio.windows.Window(0, 0, 2, 2))

    assert result.tolist() == [[1, -128], [2, 3]]


def test_read_lulc_mosaic_later_valid_overrides_but_later_nodata_does_not(
    tmp_path: Path,
) -> None:
    aef_path = tmp_path / "aef.tif"
    first_path = tmp_path / "a_first_2024.tif"
    second_path = tmp_path / "b_second_2024.tif"
    transform = from_origin(0.0, 2.0, 1.0, 1.0)
    write_test_raster(
        aef_path,
        np.zeros((64, 2, 2), dtype=np.int8),
        transform=transform,
        crs="EPSG:4326",
        nodata=-128,
        descriptions=aef_descriptions(),
    )
    write_test_raster(
        first_path,
        np.array([[[1, 2], [3, 4]]], dtype=np.uint8),
        transform=transform,
        crs="EPSG:4326",
        nodata=0,
    )
    write_test_raster(
        second_path,
        np.array([[[9, 0], [0, 8]]], dtype=np.uint8),
        transform=transform,
        crs="EPSG:4326",
        nodata=0,
    )

    with rasterio.open(aef_path) as aef_dataset:
        with step11.open_lulc_vrts([second_path, first_path], aef_dataset) as lulc_vrts:
            result = step11.read_lulc_mosaic(lulc_vrts, rasterio.windows.Window(0, 0, 2, 2))

    assert result.tolist() == [[9, 2], [3, 8]]


def test_read_lulc_mosaic_reprojects_offset_grid_with_nearest(tmp_path: Path) -> None:
    aef_path = tmp_path / "aef.tif"
    lulc_path = tmp_path / "offset_2024.tif"
    aef_transform = from_origin(0.0, 2.0, 1.0, 1.0)
    lulc_transform = from_origin(-0.5, 2.5, 1.0, 1.0)
    write_test_raster(
        aef_path,
        np.zeros((64, 2, 2), dtype=np.int8),
        transform=aef_transform,
        crs="EPSG:4326",
        nodata=-128,
        descriptions=aef_descriptions(),
    )
    write_test_raster(
        lulc_path,
        np.array([[[5, 6], [7, 8]]], dtype=np.uint8),
        transform=lulc_transform,
        crs="EPSG:4326",
        nodata=0,
    )

    with rasterio.open(aef_path) as aef_dataset:
        with step11.open_lulc_vrts([lulc_path], aef_dataset) as lulc_vrts:
            result = step11.read_lulc_mosaic(lulc_vrts, rasterio.windows.Window(0, 0, 2, 2))

    assert result.tolist() == [[8, -128], [-128, -128]]


def test_read_lulc_mosaic_reprojects_different_crs_with_nearest(tmp_path: Path) -> None:
    aef_path = tmp_path / "aef.tif"
    lulc_path = tmp_path / "mercator_2024.tif"
    aef_transform = from_origin(0.0, 2.0, 1.0, 1.0)
    left, bottom, right, top = transform_bounds(
        "EPSG:4326",
        "EPSG:3857",
        0.0,
        0.0,
        2.0,
        2.0,
        densify_pts=21,
    )
    lulc_transform = from_origin(left, top, (right - left) / 2, (top - bottom) / 2)
    write_test_raster(
        aef_path,
        np.zeros((64, 2, 2), dtype=np.int8),
        transform=aef_transform,
        crs="EPSG:4326",
        nodata=-128,
        descriptions=aef_descriptions(),
    )
    write_test_raster(
        lulc_path,
        np.array([[[11, 12], [13, 14]]], dtype=np.uint8),
        transform=lulc_transform,
        crs="EPSG:3857",
        nodata=0,
    )

    with rasterio.open(aef_path) as aef_dataset:
        with step11.open_lulc_vrts([lulc_path], aef_dataset) as lulc_vrts:
            result = step11.read_lulc_mosaic(lulc_vrts, rasterio.windows.Window(0, 0, 2, 2))

    assert result.tolist() == [[11, 12], [13, 14]]


def test_read_lulc_mosaic_rejects_values_outside_int8_class_range(tmp_path: Path) -> None:
    aef_path = tmp_path / "aef.tif"
    lulc_path = tmp_path / "bad_2024.tif"
    transform = from_origin(0.0, 2.0, 1.0, 1.0)
    write_test_raster(
        aef_path,
        np.zeros((64, 2, 2), dtype=np.int8),
        transform=transform,
        crs="EPSG:4326",
        nodata=-128,
        descriptions=aef_descriptions(),
    )
    write_test_raster(
        lulc_path,
        np.array([[[1, 128], [2, 3]]], dtype=np.uint8),
        transform=transform,
        crs="EPSG:4326",
        nodata=0,
    )

    with rasterio.open(aef_path) as aef_dataset:
        with step11.open_lulc_vrts([lulc_path], aef_dataset) as lulc_vrts:
            result = step11.read_lulc_mosaic(lulc_vrts, rasterio.windows.Window(0, 0, 2, 2))

    with pytest.raises(ValueError, match="outside valid int8 LULC class range"):
        step11.validate_lulc_class_range(result)


def test_mask_output_with_retained_lulc_classes_masks_lulc_and_aef() -> None:
    aef_window = np.array(
        [
            [[10, 10, 10], [10, 10, 10]],
            [[20, 20, 20], [20, 20, step11.AEF_NODATA]],
        ],
        dtype=np.int16,
    )
    lulc_window = np.array(
        [
            [2, 11, 3],
            [0, 128, 11],
        ],
        dtype=np.int16,
    )

    masked_aef, masked_lulc = step11.mask_output_with_retained_lulc_classes(
        aef_window,
        lulc_window,
    )

    assert masked_lulc.tolist() == [
        [2, 11, step11.OUTPUT_NODATA],
        [step11.OUTPUT_NODATA, step11.OUTPUT_NODATA, step11.OUTPUT_NODATA],
    ]
    assert masked_aef.tolist() == [
        [
            [10, 10, step11.OUTPUT_NODATA],
            [step11.OUTPUT_NODATA, step11.OUTPUT_NODATA, step11.OUTPUT_NODATA],
        ],
        [
            [20, 20, step11.OUTPUT_NODATA],
            [step11.OUTPUT_NODATA, step11.OUTPUT_NODATA, step11.OUTPUT_NODATA],
        ],
    ]


def test_validate_lulc_class_range_allows_non_retained_values_after_mask() -> None:
    aef_window = np.ones((64, 2, 2), dtype=np.int16)
    lulc_window = np.array([[2, 128], [11, 3]], dtype=np.int16)

    _, masked_lulc = step11.mask_output_with_retained_lulc_classes(
        aef_window,
        lulc_window,
    )

    step11.validate_lulc_class_range(masked_lulc)


def test_process_aef_tile_writes_retained_class_masked_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path, tiff_path = make_aef_tile(tmp_path)
    monkeypatch.setattr(step11, "write_local_source_vrt", lambda path, tmp_vrt_dir: tiff_path)
    lulc_path = tmp_path / "LULC" / "30T_2024.tif"
    write_test_raster(
        lulc_path,
        np.array([[[2, 11], [0, 4]]], dtype=np.uint8),
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=0,
    )
    assert tiff_path.is_file()

    result = step11.process_aef_tile(
        aef_vrt_path=vrt_path,
        year=2024,
        lulc_paths=[lulc_path],
        tmp_vrt_dir=tmp_path / "tmp_vrt",
    )

    assert result.written is True
    assert result.output_path == output_dir / "2024" / "30N" / "tile.tif"
    with rasterio.open(result.output_path) as output:
        assert output.count == 65
        assert output.descriptions[0] == "A00"
        assert output.descriptions[63] == "A63"
        assert output.descriptions[64] == "LULC"
        assert output.read(1).tolist() == [[-128, 0], [-128, -128]]
        assert output.read(6).tolist() == [[-128, 5], [-128, -128]]
        assert output.read(65).tolist() == [[-128, 11], [-128, -128]]


def test_process_aef_tile_builds_internal_overviews(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(step11, "BUILD_OVERVIEWS", True)
    vrt_path, tiff_path = make_aef_tile(tmp_path)
    monkeypatch.setattr(step11, "write_local_source_vrt", lambda path, tmp_vrt_dir: tiff_path)
    lulc_path = tmp_path / "LULC" / "30T_2024.tif"
    write_test_raster(
        lulc_path,
        np.array([[[2, 11], [11, 2]]], dtype=np.uint8),
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=0,
    )

    result = step11.process_aef_tile(vrt_path, 2024, [lulc_path], tmp_path / "tmp_vrt")

    assert result.written is True
    with rasterio.open(result.output_path) as output:
        assert output.overviews(1) == [2]
        assert output.tags(ns="rio_overview")["resampling"] == "nearest"


def test_process_aef_tile_cleans_outputs_when_overview_building_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path, tiff_path = make_aef_tile(tmp_path)
    monkeypatch.setattr(step11, "write_local_source_vrt", lambda path, tmp_vrt_dir: tiff_path)
    lulc_path = tmp_path / "LULC" / "30T_2024.tif"
    write_test_raster(
        lulc_path,
        np.array([[[2, 11], [11, 2]]], dtype=np.uint8),
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=0,
    )

    def raise_overview_error(output: rasterio.io.DatasetWriter) -> None:
        raise rasterio.errors.RasterioError("overview failed")

    monkeypatch.setattr(step11, "build_output_overviews", raise_overview_error)

    with capture_step11_logs(caplog), caplog.at_level(logging.WARNING, logger=step11.logger.name):
        result = step11.process_aef_tile(vrt_path, 2024, [lulc_path], tmp_path / "tmp_vrt")

    assert result.written is False
    assert "overview failed" in result.reason
    assert "overview failed" in caplog.text
    assert not result.output_path.exists()
    assert not step11.temporary_output_path(result.output_path).exists()


def test_process_aef_tile_skips_overviews_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(step11, "OVERVIEW_LEVELS", (2,))
    monkeypatch.setattr(step11, "BUILD_OVERVIEWS", False)
    vrt_path, tiff_path = make_aef_tile(tmp_path)
    monkeypatch.setattr(step11, "write_local_source_vrt", lambda path, tmp_vrt_dir: tiff_path)
    lulc_path = tmp_path / "LULC" / "30T_2024.tif"
    write_test_raster(
        lulc_path,
        np.array([[[2, 11], [11, 2]]], dtype=np.uint8),
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=0,
    )

    result = step11.process_aef_tile(vrt_path, 2024, [lulc_path], tmp_path / "tmp_vrt")

    assert result.written is True
    with rasterio.open(result.output_path) as output:
        assert output.overviews(1) == []
        assert output.tags(ns="rio_overview") == {}


def test_process_aef_tile_uses_rewritten_vrt_and_logs_candidate_count(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path, _ = make_aef_tile(tmp_path)
    lulc_path = tmp_path / "LULC" / "30T_2024.tif"
    write_test_raster(
        lulc_path,
        np.array([[[2, 11], [3, 4]]], dtype=np.uint8),
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=0,
    )

    with capture_step11_logs(caplog), caplog.at_level(logging.INFO, logger=step11.logger.name):
        result = step11.process_aef_tile(vrt_path, 2024, [lulc_path], tmp_path / "tmp_vrt")

    assert result.written is True
    assert "LULC candidate count for AEF tile" in caplog.text
    assert "candidate_count=1" in caplog.text
    with rasterio.open(result.output_path) as output:
        assert output.read(65).tolist() == [[-128, 11], [-128, -128]]


def test_process_aef_tile_writes_when_invalid_lulc_is_masked_by_aef_nodata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path, tiff_path = make_aef_tile(tmp_path)
    monkeypatch.setattr(step11, "write_local_source_vrt", lambda path, tmp_vrt_dir: tiff_path)
    lulc_path = tmp_path / "LULC" / "30T_2024.tif"
    write_test_raster(
        lulc_path,
        np.array([[[128, 2], [11, 4]]], dtype=np.uint8),
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=0,
    )

    result = step11.process_aef_tile(vrt_path, 2024, [lulc_path], tmp_path / "tmp_vrt")

    assert result.written is True
    with rasterio.open(result.output_path) as output:
        assert output.read(65).tolist() == [[-128, 2], [11, -128]]
        assert output.read(1).tolist() == [[-128, 0], [0, -128]]


def test_process_aef_tile_skips_without_lulc_candidates_and_removes_stale_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path, _ = make_aef_tile(tmp_path)
    monkeypatch.setattr(
        step11,
        "write_local_source_vrt",
        lambda path, tmp_vrt_dir: vrt_path.with_suffix(".tiff"),
    )
    stale_output = output_dir / "2024" / "30N" / "tile.tif"
    stale_output.parent.mkdir(parents=True)
    stale_output.write_bytes(b"stale")

    with capture_step11_logs(caplog), caplog.at_level(logging.WARNING, logger=step11.logger.name):
        result = step11.process_aef_tile(vrt_path, 2024, [], tmp_path / "tmp_vrt")

    assert result.written is False
    assert not stale_output.exists()
    assert "No LULC candidates" in caplog.text


def test_process_aef_tile_skips_when_lulc_is_all_source_nodata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path, _ = make_aef_tile(tmp_path)
    monkeypatch.setattr(
        step11,
        "write_local_source_vrt",
        lambda path, tmp_vrt_dir: vrt_path.with_suffix(".tiff"),
    )
    lulc_path = tmp_path / "LULC" / "30T_2024.tif"
    write_test_raster(
        lulc_path,
        np.zeros((1, 2, 2), dtype=np.uint8),
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=0,
    )

    with capture_step11_logs(caplog), caplog.at_level(logging.WARNING, logger=step11.logger.name):
        result = step11.process_aef_tile(vrt_path, 2024, [lulc_path], tmp_path / "tmp_vrt")

    assert result.written is False
    assert not result.output_path.exists()
    assert "No retained LULC values" in caplog.text


def test_process_aef_tile_skips_when_no_retained_lulc_after_masks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path, _ = make_aef_tile(tmp_path)
    monkeypatch.setattr(
        step11,
        "write_local_source_vrt",
        lambda path, tmp_vrt_dir: vrt_path.with_suffix(".tiff"),
    )
    lulc_path = tmp_path / "LULC" / "30T_2024.tif"
    write_test_raster(
        lulc_path,
        np.array([[[1, 3], [4, 5]]], dtype=np.uint8),
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=0,
    )

    with capture_step11_logs(caplog), caplog.at_level(logging.WARNING, logger=step11.logger.name):
        result = step11.process_aef_tile(vrt_path, 2024, [lulc_path], tmp_path / "tmp_vrt")

    assert result.written is False
    assert not result.output_path.exists()
    assert "No retained LULC values" in caplog.text


def test_process_aef_tile_allows_non_retained_lulc_value_ge_128(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path, tiff_path = make_aef_tile(tmp_path)
    with rasterio.open(tiff_path, "r+") as aef_dataset:
        aef_dataset.write(
            np.zeros((2, 2), dtype=np.int8),
            indexes=1,
        )
    monkeypatch.setattr(
        step11,
        "write_local_source_vrt",
        lambda path, tmp_vrt_dir: vrt_path.with_suffix(".tiff"),
    )
    lulc_path = tmp_path / "LULC" / "30T_2024.tif"
    write_test_raster(
        lulc_path,
        np.array([[[2, 128], [11, 3]]], dtype=np.uint8),
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=0,
    )

    with capture_step11_logs(caplog), caplog.at_level(logging.WARNING, logger=step11.logger.name):
        result = step11.process_aef_tile(vrt_path, 2024, [lulc_path], tmp_path / "tmp_vrt")

    assert result.written is True
    assert result.output_path.exists()
    assert "outside valid int8 LULC class range" not in caplog.text
    with rasterio.open(result.output_path) as output:
        assert output.read(65).tolist() == [[2, -128], [11, -128]]


def test_process_aef_tile_isolates_stale_output_removal_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path, _ = make_aef_tile(tmp_path)

    def raise_remove_error(output_path: Path) -> None:
        raise OSError("cannot remove stale output")

    monkeypatch.setattr(step11, "remove_existing_output", raise_remove_error)

    with capture_step11_logs(caplog), caplog.at_level(logging.WARNING, logger=step11.logger.name):
        result = step11.process_aef_tile(vrt_path, 2024, [], tmp_path / "tmp_vrt")

    assert result.written is False
    assert "cannot remove stale output" in caplog.text


def test_validate_global_inputs_requires_aef_and_lulc_dirs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(step11, "AEF_DIR", tmp_path / "missing_aef")
    monkeypatch.setattr(step11, "LULC_DIR", tmp_path / "missing_lulc")

    with pytest.raises(FileNotFoundError, match="AEF_DIR"):
        step11.validate_global_inputs()


def test_process_year_cleans_tmp_and_summarizes_results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    lulc_dir = tmp_path / "LULC"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "LULC_DIR", lulc_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    aef_vrt = aef_dir / "2024" / "30N" / "tile.vrt"
    lulc = lulc_dir / "30T_2024.tif"
    aef_vrt.parent.mkdir(parents=True)
    lulc.parent.mkdir(parents=True)
    aef_vrt.touch()
    lulc.touch()
    stale_tmp = output_dir / "_tmp_2024" / "stale.txt"
    stale_tmp.parent.mkdir(parents=True)
    stale_tmp.write_text("old", encoding="utf-8")
    calls: list[tuple[Path, int, list[Path], Path]] = []

    def fake_process_aef_tile(
        aef_vrt_path: Path,
        year: int,
        lulc_paths: list[Path],
        tmp_vrt_dir: Path,
    ) -> step11.TileProcessResult:
        calls.append((aef_vrt_path, year, lulc_paths, tmp_vrt_dir))
        return step11.TileProcessResult(
            aef_vrt_path=aef_vrt_path,
            output_path=output_dir / "2024" / "30N" / "tile.tif",
            written=True,
            reason="written",
        )

    monkeypatch.setattr(step11, "process_aef_tile", fake_process_aef_tile)

    result = step11.process_year(2024)

    assert result == {"aef_tiles": 1, "lulc_rasters": 1, "written": 1, "skipped": 0}
    assert not stale_tmp.exists()
    assert calls == [(aef_vrt, 2024, [lulc], output_dir / "_tmp_2024" / "vrt")]


def test_process_year_warns_when_no_aef_tiles(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(step11, "AEF_DIR", tmp_path / "AEF" / "v1" / "annual")
    monkeypatch.setattr(step11, "LULC_DIR", tmp_path / "LULC")
    monkeypatch.setattr(step11, "OUTPUT_DIR", tmp_path / "LargeImages" / "masked")
    (step11.AEF_DIR / "2024").mkdir(parents=True)
    step11.LULC_DIR.mkdir(parents=True)

    with capture_step11_logs(caplog), caplog.at_level(logging.WARNING, logger=step11.logger.name):
        result = step11.process_year(2024)

    assert result["aef_tiles"] == 0
    assert result["written"] == 0
    assert "No AEF VRT files found" in caplog.text
