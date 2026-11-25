"""Tests for AEF and LULC image preparation."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import FrozenInstanceError
import logging
from pathlib import Path
import threading
import time
from types import SimpleNamespace

from affine import Affine
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds

from datapreparation import step11_build_images as step11


@contextmanager
def capture_step11_logs(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    """Capture logs from the step 11 logger."""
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
    nodata: float | None = None,
    descriptions: tuple[str | None, ...] | None = None,
) -> None:
    """Write a raster fixture with the supplied metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raster_dtype = str(data.dtype)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=data.shape[0],
        dtype=raster_dtype,
        crs=crs,
        transform=transform
        if transform is not None
        else from_origin(0.0, 2.0, 1.0, 1.0),
        nodata=nodata,
    ) as dataset:
        dataset.write(data.astype(raster_dtype, copy=False))
        if descriptions is not None:
            dataset.descriptions = descriptions


def aef_descriptions(count: int = 64) -> tuple[str, ...]:
    """Return AEF band descriptions for a raster fixture."""
    return tuple(f"A{i:02d}" for i in range(count))


def write_aef_simple_vrt(vrt_path: Path, source_path: str) -> None:
    """Write an AEF VRT fixture referencing a source."""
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
    """Create a minimal AEF raster tile and its VRT."""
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


def test_constants_and_year_paths_follow_spec(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify constants and year paths follow spec."""
    assert Path("LargeImages/masked") == step11.OUTPUT_DIR

    monkeypatch.setattr(
        step11, "OUTPUT_DIR", tmp_path / "LargeImages" / "masked"
    )

    paths = step11.year_paths(2024)

    assert Path("LargeImages/AEF/v1/annual") == step11.AEF_DIR
    assert Path("LargeImages/LULC") == step11.LULC_DIR
    assert step11.TMP_DIR_TEMPLATE == "_tmp_{year}"
    assert step11.OUTPUT_BLOCK_SIZE == 1024
    assert step11.AEF_NODATA == -128
    assert step11.LULC_SOURCE_NODATA == 0
    assert step11.OUTPUT_NODATA == -128
    assert step11.OUTPUT_DTYPE == "int8"
    assert step11.LULC_RETAINED_CLASSES == (2, 11)
    assert step11.OUTPUT_COMPRESSION == "zstd"
    assert step11.OUTPUT_PREDICTOR == 2
    assert step11.OUTPUT_ZLEVEL is None
    assert step11.OUTPUT_ZSTD_LEVEL == 3
    assert paths == {
        "output_year_dir": tmp_path / "LargeImages" / "masked" / "2024",
        "tmp_dir": tmp_path / "LargeImages" / "masked" / "_tmp_2024",
        "tmp_vrt_dir": tmp_path
        / "LargeImages"
        / "masked"
        / "_tmp_2024"
        / "vrt",
    }


def test_find_year_aef_vrts_and_lulc_rasters_return_sorted_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify year-specific AEF and LULC paths are sorted."""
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
    """Verify output paths preserve year-relative structure."""
    aef_dir = tmp_path / "LargeImages" / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path = aef_dir / "2024" / "30N" / "tile-name.vrt"

    assert step11.output_path_for_aef_vrt(vrt_path, 2024) == (
        output_dir / "2024" / "30N" / "tile-name.tif"
    )


@contextmanager
def isolated_root_handlers() -> Iterator[logging.Logger]:
    """Temporarily isolate the root logger handlers."""
    root_logger = logging.getLogger()
    old_handlers = list(root_logger.handlers)
    try:
        for handler in old_handlers:
            root_logger.removeHandler(handler)
        yield root_logger
    finally:
        for handler in list(root_logger.handlers):
            handler.close()
            root_logger.removeHandler(handler)
        for handler in old_handlers:
            root_logger.addHandler(handler)


def test_configure_file_logging_adds_single_root_file_handler(
    tmp_path: Path,
) -> None:
    """Verify configure file logging adds single root file handler."""
    log_file = tmp_path / "logs" / "step11_build_images.log"
    with isolated_root_handlers() as root_logger:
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


def test_write_local_source_vrt_rewrites_source_dataset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify write local source VRT rewrites source dataset."""
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    source_dir = aef_dir / "2024" / "30N"
    source_dir.mkdir(parents=True)
    vrt_path = source_dir / "tile.vrt"
    local_tiff = source_dir / "tile.tiff"
    local_tiff.touch()
    vrt_path.write_text(
        '<VRTDataset rasterXSize="2" rasterYSize="2" '
        'subClass="VRTWarpedDataset">\n'
        """  <GDALWarpOptions>
    <SourceDataset relativeToVRT="0">/vsis3/bucket/tile.tiff</SourceDataset>
  </GDALWarpOptions>
</VRTDataset>
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)

    rewritten_path = step11.write_local_source_vrt(
        vrt_path, tmp_path / "tmp_vrt"
    )

    assert rewritten_path == tmp_path / "tmp_vrt" / "2024" / "30N" / "tile.vrt"
    text = rewritten_path.read_text(encoding="utf-8")
    assert str(local_tiff) in text
    assert "/vsis3/" not in text


def test_write_local_source_vrt_rewrites_sources_and_rewritten_vrt_opens(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify rewritten VRT sources open successfully."""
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

    rewritten_path = step11.write_local_source_vrt(
        vrt_path, tmp_path / "tmp_vrt"
    )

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
    """Verify checked AEF dataset rejects bad band count."""
    raster_path = tmp_path / "bad.tif"
    data = np.zeros((1, 2, 2), dtype=np.int8)
    write_test_raster(
        raster_path,
        data,
        crs="EPSG:4326",
        nodata=step11.AEF_NODATA,
        descriptions=("A00",),
    )

    with (
        rasterio.open(raster_path) as dataset,
        capture_step11_logs(caplog),
        caplog.at_level(logging.WARNING, logger=step11.logger.name),
    ):
        result = step11.checked_aef_dataset(dataset)

    assert result is False
    assert "expected 64 bands" in caplog.text


def test_checked_aef_dataset_accepts_valid_aef(tmp_path: Path) -> None:
    """Verify checked AEF dataset accepts valid AEF."""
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


def test_raster_wgs84_bounds_returns_dataset_bounds_in_lonlat(
    tmp_path: Path,
) -> None:
    """Verify raster wgs84 bounds returns dataset bounds in lonlat."""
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
    """Verify bboxes intersect handles touching and disjoint boxes."""
    assert step11.bboxes_intersect((0.0, 0.0, 2.0, 2.0), (1.0, 1.0, 3.0, 3.0))
    assert step11.bboxes_intersect((0.0, 0.0, 2.0, 2.0), (2.0, 1.0, 3.0, 3.0))
    assert not step11.bboxes_intersect(
        (0.0, 0.0, 2.0, 2.0), (2.1, 1.0, 3.0, 3.0)
    )


def test_find_lulc_candidates_uses_wgs84_bounds_sorted(tmp_path: Path) -> None:
    """Verify find LULC candidates uses wgs84 bounds sorted."""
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
        candidates = step11.find_lulc_candidates(
            aef_dataset, [outside_lulc, inside_lulc]
        )

    assert candidates == [inside_lulc]


def test_destination_windows_use_fixed_block_size_and_clip_edges() -> None:
    """Verify fixed-size windows are clipped at raster edges."""
    windows = list(step11.destination_windows(width=5, height=4, block_size=3))

    assert [
        (window.col_off, window.row_off, window.width, window.height)
        for window in windows
    ] == [
        (0, 0, 3, 3),
        (3, 0, 2, 3),
        (0, 3, 3, 1),
        (3, 3, 2, 1),
    ]


def test_temporary_output_path_stays_in_same_dir_with_tmp_before_suffix(
    tmp_path: Path,
) -> None:
    """Verify temporary output naming and location."""
    output_path = tmp_path / "tile.tif"

    assert (
        step11.temporary_output_path(output_path) == tmp_path / "tile.tmp.tif"
    )


def test_build_output_profile_and_band_descriptions_round_trip(
    tmp_path: Path,
) -> None:
    """Verify build output profile and band descriptions round trip."""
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
        profile = step11.build_output_profile(aef_dataset, 1)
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
    """Verify build output profile uses configurable compression."""
    aef_path = tmp_path / "aef.tif"
    write_test_raster(
        aef_path,
        np.zeros((64, 2, 2), dtype=np.int8),
        nodata=step11.AEF_NODATA,
        descriptions=aef_descriptions(),
    )

    with rasterio.open(aef_path) as aef_dataset:
        default_profile = step11.build_output_profile(aef_dataset, 1)

        monkeypatch.setattr(step11, "OUTPUT_COMPRESSION", "zstd")
        monkeypatch.setattr(step11, "OUTPUT_ZSTD_LEVEL", 9)
        zstd_profile = step11.build_output_profile(aef_dataset, 3)

    assert default_profile["compress"] == "zstd"
    assert default_profile["predictor"] == 2
    assert default_profile["zstd_level"] == 3
    assert default_profile["num_threads"] == 1
    assert "zlevel" not in default_profile
    assert zstd_profile["compress"] == "zstd"
    assert zstd_profile["predictor"] == 2
    assert zstd_profile["zstd_level"] == 9
    assert zstd_profile["num_threads"] == 3
    assert "zlevel" not in zstd_profile


def test_read_lulc_mosaic_same_grid_nearest_and_nodata_conversion(
    tmp_path: Path,
) -> None:
    """Verify nearest-grid mosaic and nodata conversion."""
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
    write_test_raster(
        lulc_path, lulc_data, transform=transform, crs="EPSG:4326", nodata=0
    )

    with rasterio.open(aef_path) as aef_dataset:
        with step11.open_lulc_vrts([lulc_path], aef_dataset) as lulc_vrts:
            result = step11.read_lulc_mosaic(
                lulc_vrts, rasterio.windows.Window(0, 0, 2, 2)
            )

    assert result.tolist() == [[1, -128], [2, 3]]


def test_read_lulc_mosaic_later_valid_overrides_but_later_nodata_does_not(
    tmp_path: Path,
) -> None:
    """Verify later valid mosaic cells override earlier cells."""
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

    with (
        rasterio.open(aef_path) as aef_dataset,
        step11.open_lulc_vrts(
            [second_path, first_path], aef_dataset
        ) as lulc_vrts,
    ):
        result = step11.read_lulc_mosaic(
            lulc_vrts, rasterio.windows.Window(0, 0, 2, 2)
        )

    assert result.tolist() == [[9, 2], [3, 8]]


def test_read_lulc_mosaic_reprojects_offset_grid_with_nearest(
    tmp_path: Path,
) -> None:
    """Verify read LULC mosaic reprojects offset grid with nearest."""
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
            result = step11.read_lulc_mosaic(
                lulc_vrts, rasterio.windows.Window(0, 0, 2, 2)
            )

    assert result.tolist() == [[8, -128], [-128, -128]]


def test_read_lulc_mosaic_reprojects_different_crs_with_nearest(
    tmp_path: Path,
) -> None:
    """Verify nearest-neighbor reprojection across CRSs."""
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
    lulc_transform = from_origin(
        left, top, (right - left) / 2, (top - bottom) / 2
    )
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
            result = step11.read_lulc_mosaic(
                lulc_vrts, rasterio.windows.Window(0, 0, 2, 2)
            )

    assert result.tolist() == [[11, 12], [13, 14]]


def test_read_lulc_mosaic_rejects_values_outside_int8_class_range(
    tmp_path: Path,
) -> None:
    """Reject LULC classes outside the int8 range."""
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
            result = step11.read_lulc_mosaic(
                lulc_vrts, rasterio.windows.Window(0, 0, 2, 2)
            )

    with pytest.raises(
        ValueError, match="outside valid int8 LULC class range"
    ):
        step11.validate_lulc_class_range(result)


def test_retained_lulc_mask_keeps_only_configured_classes() -> None:
    """Verify retained LULC mask keeps only configured classes."""
    lulc_window = np.array(
        [
            [0, 1, 2],
            [3, 11, 128],
        ],
        dtype=np.int16,
    )

    result = step11.retained_lulc_mask(lulc_window)

    assert result.dtype == np.bool_
    assert result.tolist() == [
        [False, False, True],
        [False, True, False],
    ]


def test_final_keep_mask_requires_retained_lulc_and_all_aef_bands_valid() -> (
    None
):
    """Require valid AEF bands and a retained LULC class."""
    aef_window = np.array(
        [
            [[1, 1, step11.AEF_NODATA], [1, 1, 1]],
            [[2, step11.AEF_NODATA, 2], [2, 2, 2]],
        ],
        dtype=np.int16,
    )
    retained_lulc = np.array(
        [
            [True, True, True],
            [False, True, True],
        ],
        dtype=bool,
    )

    result = step11.final_keep_mask(aef_window, retained_lulc)

    assert result.dtype == np.bool_
    assert result.tolist() == [
        [True, False, False],
        [False, True, True],
    ]


def test_mask_output_with_retained_lulc_classes_masks_lulc_and_aef() -> None:
    """Verify retained-class masking covers LULC and AEF."""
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


def test_validate_lulc_class_range_allows_non_retained_values_after_mask() -> (
    None
):
    """Allow non-retained LULC values after masking."""
    aef_window = np.ones((64, 2, 2), dtype=np.int16)
    lulc_window = np.array([[2, 128], [11, 3]], dtype=np.int16)

    _, masked_lulc = step11.mask_output_with_retained_lulc_classes(
        aef_window,
        lulc_window,
    )

    step11.validate_lulc_class_range(masked_lulc)


def test_process_output_window_skips_aef_read_without_retained_lulc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skip AEF reads when no LULC classes are retained."""
    window = rasterio.windows.Window(0, 0, 2, 2)

    monkeypatch.setattr(
        step11,
        "read_lulc_mosaic",
        lambda *_args, **_kwargs: np.array([[1, 3], [0, 4]], dtype=np.int16),
    )

    class AefDataset:
        def read(self, **_kwargs: object) -> np.ndarray:
            raise AssertionError("AEF read should be skipped")

    class Output:
        def write(
            self,
            *_args: object,
            **_kwargs: object,
        ) -> None:
            raise AssertionError("output write should be skipped")

    result = step11.process_output_window(AefDataset(), [], Output(), window)

    assert result is False


def test_process_output_window_skips_write_when_aef_masks_retained_pixels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skip writing when AEF masks retained pixels."""
    window = rasterio.windows.Window(0, 0, 2, 2)

    monkeypatch.setattr(
        step11,
        "read_lulc_mosaic",
        lambda *_args, **_kwargs: np.array([[2, 11], [2, 11]], dtype=np.int16),
    )

    class AefDataset:
        def __init__(self) -> None:
            self.read_calls = 0

        def read(self, **_kwargs: object) -> np.ndarray:
            self.read_calls += 1
            return np.full((64, 2, 2), step11.AEF_NODATA, dtype=np.int16)

    class Output:
        def write(
            self,
            *_args: object,
            **_kwargs: object,
        ) -> None:
            raise AssertionError("output write should be skipped")

    aef_dataset = AefDataset()

    result = step11.process_output_window(aef_dataset, [], Output(), window)

    assert result is False
    assert aef_dataset.read_calls == 1


def test_process_output_window_writes_masked_data_when_final_keep_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Write masked data when a final pixel is retained."""
    window = rasterio.windows.Window(0, 0, 2, 2)

    monkeypatch.setattr(
        step11,
        "read_lulc_mosaic",
        lambda *_args, **_kwargs: np.array([[2, 3], [11, 0]], dtype=np.int16),
    )

    class AefDataset:
        def read(self, **_kwargs: object) -> np.ndarray:
            data = np.zeros((64, 2, 2), dtype=np.int16)
            data[:, 1, 0] = 5
            return data

    class Output:
        def __init__(self) -> None:
            self.writes: list[
                tuple[np.ndarray, int | list[int], rasterio.windows.Window]
            ] = []

        def write(
            self,
            data: np.ndarray,
            indexes: int | list[int],
            window: rasterio.windows.Window,
        ) -> None:
            self.writes.append((data.copy(), indexes, window))

    output = Output()

    result = step11.process_output_window(AefDataset(), [], output, window)

    assert result is True
    assert len(output.writes) == 2
    masked_aef, aef_indexes, aef_window = output.writes[0]
    masked_lulc, lulc_index, lulc_window = output.writes[1]
    assert aef_indexes == list(range(1, 65))
    assert lulc_index == 65
    assert aef_window == window
    assert lulc_window == window
    assert masked_aef.dtype == np.dtype(step11.OUTPUT_DTYPE)
    assert masked_lulc.dtype == np.dtype(step11.OUTPUT_DTYPE)
    assert masked_aef[0].tolist() == [
        [0, step11.OUTPUT_NODATA],
        [5, step11.OUTPUT_NODATA],
    ]
    assert masked_lulc.tolist() == [
        [2, step11.OUTPUT_NODATA],
        [11, step11.OUTPUT_NODATA],
    ]


def test_process_aef_tile_writes_retained_class_masked_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify process AEF tile writes retained class masked output."""
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path, tiff_path = make_aef_tile(tmp_path)
    monkeypatch.setattr(
        step11, "write_local_source_vrt", lambda *_args, **_kwargs: tiff_path
    )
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


def test_process_aef_tile_skipped_windows_reopen_as_output_nodata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify skipped windows reopen as output nodata."""
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path, tiff_path = make_aef_tile(tmp_path)
    monkeypatch.setattr(
        step11, "write_local_source_vrt", lambda *_args, **_kwargs: tiff_path
    )
    lulc_path = tmp_path / "LULC" / "30T_2024.tif"
    write_test_raster(
        lulc_path,
        np.array([[[2, 3], [11, 4]]], dtype=np.uint8),
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=0,
    )

    def two_column_windows(
        *,
        width: int,
        height: int,
        **_kwargs: object,
    ) -> Iterator[rasterio.windows.Window]:
        assert width == 2
        assert height == 2
        yield rasterio.windows.Window(0, 0, 1, 2)
        yield rasterio.windows.Window(1, 0, 1, 2)

    monkeypatch.setattr(step11, "destination_windows", two_column_windows)

    result = step11.process_aef_tile(
        vrt_path, 2024, [lulc_path], tmp_path / "tmp_vrt"
    )

    assert result.written is True
    with rasterio.open(result.output_path) as output:
        assert output.read(65).tolist() == [
            [step11.OUTPUT_NODATA, step11.OUTPUT_NODATA],
            [11, step11.OUTPUT_NODATA],
        ]
        all_aef_bands = output.read(indexes=list(range(1, 65)))
        assert (all_aef_bands[:, :, 1] == step11.OUTPUT_NODATA).all()


def test_process_aef_tile_writes_no_overviews(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify process AEF tile writes no overviews."""
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path, tiff_path = make_aef_tile(tmp_path)
    monkeypatch.setattr(
        step11, "write_local_source_vrt", lambda *_args, **_kwargs: tiff_path
    )
    lulc_path = tmp_path / "LULC" / "30T_2024.tif"
    write_test_raster(
        lulc_path,
        np.array([[[2, 11], [11, 2]]], dtype=np.uint8),
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=0,
    )

    result = step11.process_aef_tile(
        vrt_path, 2024, [lulc_path], tmp_path / "tmp_vrt"
    )

    assert result.written is True
    with rasterio.open(result.output_path) as output:
        assert output.overviews(1) == []
        assert output.tags(ns="rio_overview") == {}


def test_process_aef_tile_uses_rewritten_vrt_and_logs_candidate_count(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Use the rewritten VRT and log the candidate count."""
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

    with (
        capture_step11_logs(caplog),
        caplog.at_level(logging.INFO, logger=step11.logger.name),
    ):
        result = step11.process_aef_tile(
            vrt_path, 2024, [lulc_path], tmp_path / "tmp_vrt"
        )

    assert result.written is True
    assert "LULC candidate count for AEF tile" in caplog.text
    assert "candidate_count=1" in caplog.text
    with rasterio.open(result.output_path) as output:
        assert output.read(65).tolist() == [[-128, 11], [-128, -128]]


def test_process_aef_tile_delegates_each_window_to_output_window_processor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Delegate each tile window to the window processor."""
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path, tiff_path = make_aef_tile(tmp_path)
    monkeypatch.setattr(
        step11, "write_local_source_vrt", lambda *_args, **_kwargs: tiff_path
    )
    lulc_path = tmp_path / "LULC" / "30T_2024.tif"
    write_test_raster(
        lulc_path,
        np.array([[[2, 11], [11, 2]]], dtype=np.uint8),
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=0,
    )
    windows = [
        rasterio.windows.Window(0, 0, 1, 2),
        rasterio.windows.Window(1, 0, 1, 2),
    ]

    def fake_destination_windows(
        *,
        width: int,
        height: int,
        **_kwargs: object,
    ) -> Iterator[rasterio.windows.Window]:
        assert width == 2
        assert height == 2
        yield from windows

    calls: list[tuple[int, int, rasterio.windows.Window]] = []

    def fake_process_output_window(
        aef_dataset: rasterio.io.DatasetReader,
        lulc_vrts: list[rasterio.vrt.WarpedVRT],
        _output: rasterio.io.DatasetWriter,
        window: rasterio.windows.Window,
    ) -> bool:
        calls.append((aef_dataset.width, len(lulc_vrts), window))
        return len(calls) == 1

    monkeypatch.setattr(
        step11, "destination_windows", fake_destination_windows
    )
    monkeypatch.setattr(
        step11, "process_output_window", fake_process_output_window
    )

    result = step11.process_aef_tile(
        vrt_path, 2024, [lulc_path], tmp_path / "tmp_vrt"
    )

    assert result.written is True
    assert calls == [
        (2, 1, windows[0]),
        (2, 1, windows[1]),
    ]


def test_process_aef_tile_writes_when_invalid_lulc_is_masked_by_aef_nodata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Write when AEF nodata masks invalid LULC values."""
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path, tiff_path = make_aef_tile(tmp_path)
    monkeypatch.setattr(
        step11, "write_local_source_vrt", lambda *_args, **_kwargs: tiff_path
    )
    lulc_path = tmp_path / "LULC" / "30T_2024.tif"
    write_test_raster(
        lulc_path,
        np.array([[[128, 2], [11, 4]]], dtype=np.uint8),
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=0,
    )

    result = step11.process_aef_tile(
        vrt_path, 2024, [lulc_path], tmp_path / "tmp_vrt"
    )

    assert result.written is True
    with rasterio.open(result.output_path) as output:
        assert output.read(65).tolist() == [[-128, 2], [11, -128]]
        assert output.read(1).tolist() == [[-128, 0], [0, -128]]


def test_process_aef_tile_skips_without_lulc_and_removes_stale_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Skip missing LULC tiles and remove stale output."""
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path, _ = make_aef_tile(tmp_path)
    monkeypatch.setattr(
        step11,
        "write_local_source_vrt",
        lambda *_args, **_kwargs: vrt_path.with_suffix(".tiff"),
    )
    stale_output = output_dir / "2024" / "30N" / "tile.tif"
    stale_output.parent.mkdir(parents=True)
    stale_output.write_bytes(b"stale")

    with (
        capture_step11_logs(caplog),
        caplog.at_level(logging.WARNING, logger=step11.logger.name),
    ):
        result = step11.process_aef_tile(
            vrt_path, 2024, [], tmp_path / "tmp_vrt"
        )

    assert result.written is False
    assert not stale_output.exists()
    assert "No LULC candidates" in caplog.text


def test_process_aef_tile_skips_when_lulc_is_all_source_nodata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify process AEF tile skips when LULC is all source nodata."""
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path, _ = make_aef_tile(tmp_path)
    monkeypatch.setattr(
        step11,
        "write_local_source_vrt",
        lambda *_args, **_kwargs: vrt_path.with_suffix(".tiff"),
    )
    lulc_path = tmp_path / "LULC" / "30T_2024.tif"
    write_test_raster(
        lulc_path,
        np.zeros((1, 2, 2), dtype=np.uint8),
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=0,
    )

    with (
        capture_step11_logs(caplog),
        caplog.at_level(logging.WARNING, logger=step11.logger.name),
    ):
        result = step11.process_aef_tile(
            vrt_path, 2024, [lulc_path], tmp_path / "tmp_vrt"
        )

    assert result.written is False
    assert not result.output_path.exists()
    assert "No retained LULC values" in caplog.text


def test_process_aef_tile_skips_when_no_retained_lulc_after_masks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Skip tiles without retained LULC after masking."""
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path, _ = make_aef_tile(tmp_path)
    monkeypatch.setattr(
        step11,
        "write_local_source_vrt",
        lambda *_args, **_kwargs: vrt_path.with_suffix(".tiff"),
    )
    lulc_path = tmp_path / "LULC" / "30T_2024.tif"
    write_test_raster(
        lulc_path,
        np.array([[[1, 3], [4, 5]]], dtype=np.uint8),
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=0,
    )

    with (
        capture_step11_logs(caplog),
        caplog.at_level(logging.WARNING, logger=step11.logger.name),
    ):
        result = step11.process_aef_tile(
            vrt_path, 2024, [lulc_path], tmp_path / "tmp_vrt"
        )

    assert result.written is False
    assert not result.output_path.exists()
    assert "No retained LULC values" in caplog.text


def test_process_aef_tile_allows_non_retained_lulc_value_ge_128(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Allow non-retained LULC values at or above 128."""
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
        lambda *_args, **_kwargs: vrt_path.with_suffix(".tiff"),
    )
    lulc_path = tmp_path / "LULC" / "30T_2024.tif"
    write_test_raster(
        lulc_path,
        np.array([[[2, 128], [11, 3]]], dtype=np.uint8),
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=0,
    )

    with (
        capture_step11_logs(caplog),
        caplog.at_level(logging.WARNING, logger=step11.logger.name),
    ):
        result = step11.process_aef_tile(
            vrt_path, 2024, [lulc_path], tmp_path / "tmp_vrt"
        )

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
    """Verify process AEF tile isolates stale output removal errors."""
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path, _ = make_aef_tile(tmp_path)

    def raise_remove_error(_output_path: Path) -> None:
        raise OSError("cannot remove stale output")

    monkeypatch.setattr(step11, "remove_existing_output", raise_remove_error)

    with (
        capture_step11_logs(caplog),
        caplog.at_level(logging.WARNING, logger=step11.logger.name),
    ):
        result = step11.process_aef_tile(
            vrt_path, 2024, [], tmp_path / "tmp_vrt"
        )

    assert result.written is False
    assert "cannot remove stale output" in caplog.text


def test_validate_global_inputs_requires_aef_and_lulc_dirs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify validate global inputs requires AEF and LULC dirs."""
    monkeypatch.setattr(step11, "AEF_DIR", tmp_path / "missing_aef")
    monkeypatch.setattr(step11, "LULC_DIR", tmp_path / "missing_lulc")

    with pytest.raises(FileNotFoundError, match="AEF_DIR"):
        step11.validate_global_inputs()


def test_process_year_cleans_tmp_and_summarizes_results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify process year cleans temporary and summarizes results."""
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
    calls: list[
        tuple[
            Path,
            int,
            list[Path],
            Path,
            dict[Path, tuple[float, float, float, float]] | None,
        ]
    ] = []

    def fake_process_aef_tile(
        aef_vrt_path: Path,
        *,
        year: int,
        lulc_paths: list[Path],
        tmp_vrt_dir: Path,
        lulc_bounds_index: step11.LulcBoundsIndex | None = None,
        **_kwargs: object,
    ) -> SimpleNamespace:
        calls.append(
            (aef_vrt_path, year, lulc_paths, tmp_vrt_dir, lulc_bounds_index)
        )
        return SimpleNamespace(
            aef_vrt_path=aef_vrt_path,
            output_path=output_dir / "2024" / "30N" / "tile.tif",
            written=True,
            reason="written",
        )

    monkeypatch.setattr(
        step11,
        "raster_path_wgs84_bounds",
        lambda *_args, **_kwargs: (0.0, 0.0, 0.0, 0.0),
    )
    monkeypatch.setattr(step11, "process_aef_tile", fake_process_aef_tile)

    result = step11.process_year(2024)

    assert result == {
        "aef_tiles": 1,
        "lulc_rasters": 1,
        "written": 1,
        "skipped": 0,
    }
    assert not stale_tmp.exists()
    assert calls == [
        (
            aef_vrt,
            2024,
            [lulc],
            output_dir / "_tmp_2024" / "vrt",
            {lulc: pytest.approx((0.0, 0.0, 0.0, 0.0))},
        )
    ]


def test_process_year_builds_lulc_bounds_index_once_for_all_tiles(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Build the LULC bounds index once for all tiles."""
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    lulc_dir = tmp_path / "LULC"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "LULC_DIR", lulc_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)

    aef_paths = [
        aef_dir / "2024" / "30N" / "a.vrt",
        aef_dir / "2024" / "30N" / "b.vrt",
    ]
    lulc_paths = [
        lulc_dir / "30T_2024.tif",
        lulc_dir / "31T_2024.tif",
    ]
    for path in aef_paths + lulc_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    bounds_calls: list[Path] = []

    def fake_raster_path_wgs84_bounds(
        path: Path,
    ) -> tuple[float, float, float, float]:
        bounds_calls.append(path)
        offset = float(len(bounds_calls))
        return (offset, offset, offset + 1.0, offset + 1.0)

    received_indexes: list[
        dict[Path, tuple[float, float, float, float]] | None
    ] = []

    def fake_process_aef_tile(
        aef_vrt_path: Path,
        *,
        year: int,
        lulc_bounds_index: step11.LulcBoundsIndex | None = None,
        **_kwargs: object,
    ) -> SimpleNamespace:
        received_indexes.append(lulc_bounds_index)
        return SimpleNamespace(
            aef_vrt_path=aef_vrt_path,
            output_path=output_dir / str(year) / f"{aef_vrt_path.stem}.tif",
            written=True,
            reason="written",
        )

    monkeypatch.setattr(
        step11, "raster_path_wgs84_bounds", fake_raster_path_wgs84_bounds
    )
    monkeypatch.setattr(step11, "process_aef_tile", fake_process_aef_tile)

    result = step11.process_year(2024)

    assert result == {
        "aef_tiles": 2,
        "lulc_rasters": 2,
        "written": 2,
        "skipped": 0,
    }
    assert bounds_calls == lulc_paths
    assert received_indexes == [
        {
            lulc_paths[0]: pytest.approx((1.0, 1.0, 2.0, 2.0)),
            lulc_paths[1]: pytest.approx((2.0, 2.0, 3.0, 3.0)),
        },
        {
            lulc_paths[0]: pytest.approx((1.0, 1.0, 2.0, 2.0)),
            lulc_paths[1]: pytest.approx((2.0, 2.0, 3.0, 3.0)),
        },
    ]


def test_process_year_warns_when_no_aef_tiles(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify process year warns when no AEF tiles."""
    monkeypatch.setattr(step11, "AEF_DIR", tmp_path / "AEF" / "v1" / "annual")
    monkeypatch.setattr(step11, "LULC_DIR", tmp_path / "LULC")
    monkeypatch.setattr(
        step11, "OUTPUT_DIR", tmp_path / "LargeImages" / "masked"
    )
    (step11.AEF_DIR / "2024").mkdir(parents=True)
    step11.LULC_DIR.mkdir(parents=True)

    with (
        capture_step11_logs(caplog),
        caplog.at_level(logging.WARNING, logger=step11.logger.name),
    ):
        result = step11.process_year(2024)

    assert result["aef_tiles"] == 0
    assert result["written"] == 0
    assert "No AEF VRT files found" in caplog.text


def test_resolve_concurrency_plan_uses_immutable_default_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use an immutable default concurrency configuration."""
    monkeypatch.setattr(step11, "MAX_CONCURRENT_TILES", 3)
    monkeypatch.setattr(step11, "GDAL_NUM_THREADS", 7)
    plan = step11.resolve_concurrency_plan()

    assert plan == step11.ConcurrencyPlan(tile_workers=3, gdal_threads=7)
    with pytest.raises(FrozenInstanceError):
        plan.tile_workers = 9  # type: ignore[misc]


def test_resolve_concurrency_plan_does_not_clamp_or_warn_for_large_values(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Do not clamp or warn for large concurrency values."""
    with (
        capture_step11_logs(caplog),
        caplog.at_level(logging.WARNING, logger=step11.logger.name),
    ):
        plan = step11.resolve_concurrency_plan(10_000, 20_000)

    assert plan == step11.ConcurrencyPlan(
        tile_workers=10_000, gdal_threads=20_000
    )
    assert caplog.text == ""


def test_process_year_runs_three_tiles_concurrently_and_preserves_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Run three tiles concurrently and preserve the summary."""
    output_dir = tmp_path / "LargeImages" / "masked"
    aef_paths = [tmp_path / f"{name}.vrt" for name in ("a", "b", "c")]
    barrier = threading.Barrier(3)
    active_workers = 0
    peak_workers = 0
    lock = threading.Lock()
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(
        step11, "find_year_aef_vrts", lambda *_args, **_kwargs: aef_paths
    )
    monkeypatch.setattr(
        step11, "find_year_lulc_rasters", lambda *_args, **_kwargs: []
    )
    monkeypatch.setattr(
        step11, "build_lulc_bounds_index", lambda *_args, **_kwargs: {}
    )

    def fake_process_aef_tile(
        aef_vrt_path: Path, *, gdal_threads: int = 1, **_kwargs: object
    ) -> SimpleNamespace:
        nonlocal active_workers, peak_workers
        assert gdal_threads == 9
        assert rasterio.env.get_gdal_config("GDAL_NUM_THREADS") == 9
        with lock:
            active_workers += 1
            peak_workers = max(peak_workers, active_workers)
        barrier.wait(timeout=5)
        time.sleep({"a": 0.06, "b": 0.03, "c": 0.0}[aef_vrt_path.stem])
        with lock:
            active_workers -= 1
        return SimpleNamespace(
            aef_vrt_path=aef_vrt_path,
            output_path=output_dir / f"{aef_vrt_path.stem}.tif",
            written=aef_vrt_path.stem != "b",
            reason="done",
        )

    monkeypatch.setattr(step11, "process_aef_tile", fake_process_aef_tile)
    previous_gdal_threads = rasterio.env.get_gdal_config("GDAL_NUM_THREADS")
    result = step11.process_year(
        2024, step11.ConcurrencyPlan(tile_workers=3, gdal_threads=9)
    )

    assert peak_workers == 3
    assert (
        rasterio.env.get_gdal_config("GDAL_NUM_THREADS")
        == previous_gdal_threads
    )
    assert result == {
        "aef_tiles": 3,
        "lulc_rasters": 0,
        "written": 2,
        "skipped": 1,
    }


def test_process_year_joins_workers_and_cleans_tmp_after_unexpected_exception(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Join workers and clean temporary files after failure."""
    output_dir = tmp_path / "LargeImages" / "masked"
    tmp_dir = output_dir / "_tmp_2024"
    aef_paths = [tmp_path / "raises.vrt", tmp_path / "finishes.vrt"]
    barrier = threading.Barrier(2)
    second_worker_finished = threading.Event()
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(
        step11, "find_year_aef_vrts", lambda *_args, **_kwargs: aef_paths
    )
    monkeypatch.setattr(
        step11, "find_year_lulc_rasters", lambda *_args, **_kwargs: []
    )
    monkeypatch.setattr(
        step11, "build_lulc_bounds_index", lambda *_args, **_kwargs: {}
    )

    def fake_process_aef_tile(
        aef_vrt_path: Path, **_kwargs: object
    ) -> SimpleNamespace:
        barrier.wait(timeout=5)
        if aef_vrt_path.stem == "raises":
            raise KeyError("unexpected worker failure")
        time.sleep(0.05)
        assert tmp_dir.is_dir()
        second_worker_finished.set()
        return SimpleNamespace(
            aef_vrt_path=aef_vrt_path,
            output_path=tmp_path / "unused.tif",
            written=True,
            reason="written",
        )

    monkeypatch.setattr(step11, "process_aef_tile", fake_process_aef_tile)
    with pytest.raises(KeyError, match="unexpected worker failure"):
        step11.process_year(
            2024, step11.ConcurrencyPlan(tile_workers=2, gdal_threads=1)
        )
    assert second_worker_finished.is_set()
    assert not tmp_dir.exists()


def test_process_year_logs_resolved_concurrency_plan(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify process year logs resolved concurrency plan."""
    monkeypatch.setattr(
        step11, "OUTPUT_DIR", tmp_path / "LargeImages" / "masked"
    )
    monkeypatch.setattr(
        step11, "find_year_aef_vrts", lambda *_args, **_kwargs: []
    )
    monkeypatch.setattr(
        step11, "find_year_lulc_rasters", lambda *_args, **_kwargs: []
    )
    monkeypatch.setattr(
        step11, "build_lulc_bounds_index", lambda *_args, **_kwargs: {}
    )
    with (
        capture_step11_logs(caplog),
        caplog.at_level(logging.INFO, logger=step11.logger.name),
    ):
        step11.process_year(
            2024, step11.ConcurrencyPlan(tile_workers=3, gdal_threads=7)
        )
    assert "tile_workers=3" in caplog.text
    assert "gdal_threads=7" in caplog.text


def test_paths_use_shared_output_and_temporary_directory() -> None:
    """Verify paths use shared output and temporary directory."""
    assert Path("LargeImages/masked") == step11.OUTPUT_DIR
    assert step11.LOG_FILE == step11.OUTPUT_DIR / "step11_build_images.log"
    assert step11.TMP_DIR_TEMPLATE == "_tmp_{year}"


def test_main_resolves_one_plan_and_reuses_it_for_all_years(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify main resolves one plan and reuses it for all years."""
    plan = step11.ConcurrencyPlan(tile_workers=8, gdal_threads=8)
    received: list[tuple[int, step11.ConcurrencyPlan]] = []
    resolve_calls = 0

    def fake_resolve_concurrency_plan() -> step11.ConcurrencyPlan:
        nonlocal resolve_calls
        resolve_calls += 1
        return plan

    monkeypatch.setattr(step11, "YEARS", (2021, 2022, 2023))
    monkeypatch.setattr(
        step11, "configure_file_logging", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(step11, "validate_global_inputs", lambda: None)
    monkeypatch.setattr(
        step11, "resolve_concurrency_plan", fake_resolve_concurrency_plan
    )
    monkeypatch.setattr(
        step11,
        "process_year",
        lambda year, concurrency_plan: received.append(
            (year, concurrency_plan)
        ),
    )
    step11.main()
    assert resolve_calls == 1
    assert [year for year, _ in received] == [2021, 2022, 2023]
    assert all(received_plan is plan for _, received_plan in received)
