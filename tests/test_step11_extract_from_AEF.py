from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import logging
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pytest
import rasterio
from affine import Affine
from rasterio.transform import from_origin


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datapreparation import step11_extract_from_AEF as step11  # noqa: E402


@contextmanager
def capture_step11_logs(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    old_propagate = step11.LOGGER.propagate
    for handler in list(step11.LOGGER.handlers):
        handler.close()
        step11.LOGGER.removeHandler(handler)
    step11.LOGGER.addHandler(caplog.handler)
    step11.LOGGER.propagate = False
    try:
        yield
    finally:
        step11.LOGGER.removeHandler(caplog.handler)
        step11.LOGGER.propagate = old_propagate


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


def build_point_row(
    row_id: str,
    year: int = 2024,
    lat: float = 1.0,
    lon: float = 2.0,
) -> dict[str, object]:
    return {
        step11.ID_COLUMN: row_id,
        step11.YEAR_COLUMN: year,
        step11.LAT_COLUMN: lat,
        step11.LON_COLUMN: lon,
    }


def dequantized(raw_value: int | float) -> float:
    return ((raw_value / 127.5) ** 2) * np.sign(raw_value)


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
        assert sum(isinstance(handler, step11.FlushingFileHandler) for handler in logger.handlers) == 1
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


def test_dequantize_aef_band_values_converts_raw_values_and_preserves_missing() -> None:
    raw = pd.DataFrame(
        [
            {
                **build_point_row("sample"),
                **{band_column: 1 for band_column in step11.BAND_COLUMNS},
                "A00": 127,
                "A01": -127,
                "A02": 0,
                "A03": np.nan,
            },
        ],
        columns=step11.OUTPUT_COLUMNS,
    )
    original = raw.copy(deep=True)

    result = step11.dequantize_aef_band_values(raw)

    assert np.isclose(result.loc[0, "A00"], dequantized(127))
    assert np.isclose(result.loc[0, "A01"], dequantized(-127))
    assert result.loc[0, "A02"] == 0.0
    assert pd.isna(result.loc[0, "A03"])
    assert raw.equals(original)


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
    assert np.isclose(
        output.loc[output[step11.ID_COLUMN] == "duplicate", "A00"].item(),
        dequantized(11),
    )
    assert not tmp_dir.exists()


def test_finalize_year_dequantizes_after_deduplication_and_preserves_missing(tmp_path) -> None:
    tmp_dir = tmp_path / "_tmp_2024"
    tmp_dir.mkdir()
    output_path = tmp_path / "global_2024.parquet"

    first_duplicate = build_row("duplicate", band_value=127)
    second_duplicate = build_row("duplicate", band_value=-127)
    partial_missing_row = build_row("partial", band_value=0)
    partial_missing_row["A00"] = None

    pd.DataFrame(
        [first_duplicate, second_duplicate, partial_missing_row],
        columns=step11.OUTPUT_COLUMNS,
    ).to_parquet(tmp_dir / "part_000000.parquet")

    result = step11.finalize_year(tmp_dir, 2024, output_path)

    assert result == step11.YearFinalizeResult(part_rows=3, final_rows=2)
    output = pd.read_parquet(output_path)
    assert output[step11.ID_COLUMN].tolist() == ["duplicate", "partial"]
    duplicate = output.loc[output[step11.ID_COLUMN] == "duplicate"].iloc[0]
    partial = output.loc[output[step11.ID_COLUMN] == "partial"].iloc[0]
    assert np.isclose(duplicate["A00"], dequantized(127))
    assert np.isclose(duplicate["A63"], dequantized(127))
    assert pd.isna(partial["A00"])
    assert partial["A01"] == 0.0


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


def test_find_year_rasters_returns_sorted_vrts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    aef_dir = tmp_path / "AEF"
    year_dir = aef_dir / "2024"
    (year_dir / "nested").mkdir(parents=True)
    for path in (
        year_dir / "b.vrt",
        year_dir / "a.vrt",
        year_dir / "a.tiff",
        year_dir / "nested" / "c.vrt",
        year_dir / "nested" / "c.tiff",
    ):
        path.touch()
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)

    assert step11.find_year_rasters(2024) == [
        year_dir / "a.vrt",
        year_dir / "b.vrt",
        year_dir / "nested" / "c.vrt",
    ]


def test_year_tmp_vrt_dir_uses_year_tmp_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(step11, "OUTPUT_DIR", tmp_path / "step11")

    assert step11.year_tmp_vrt_dir(2024) == tmp_path / "step11" / "_tmp_2024" / "vrt"


def test_local_tiff_for_vrt_returns_paired_tiff_path(tmp_path) -> None:
    vrt_path = tmp_path / "30N" / "tile.vrt"

    assert step11.local_tiff_for_vrt(vrt_path) == tmp_path / "30N" / "tile.tiff"


def test_write_local_source_vrt_rewrites_vsis3_source_to_local_tiff(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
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
    <SourceDataset relativeToVRT="0">/vsis3/us-west-2.opendata.source.coop/tge-labs/aef/v1/annual/2024/30N/tile.tiff</SourceDataset>
  </GDALWarpOptions>
</VRTDataset>
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    tmp_vrt_dir = tmp_path / "step11" / "_tmp_2024" / "vrt"

    rewritten_path = step11.write_local_source_vrt(vrt_path, tmp_vrt_dir)

    assert rewritten_path == tmp_vrt_dir / "2024" / "30N" / "tile.vrt"
    root = ET.parse(rewritten_path).getroot()
    source = root.find(".//SourceDataset")
    assert source is not None
    assert source.text == str(local_tiff)
    assert source.attrib["relativeToVRT"] == "0"
    assert "/vsis3/" not in rewritten_path.read_text(encoding="utf-8")


def test_read_year_points_reports_missing_required_columns(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    input_dir = tmp_path / "step4"
    input_dir.mkdir()
    pd.DataFrame(
        [
            {
                step11.ID_COLUMN: "id-1",
                step11.YEAR_COLUMN: 2024,
                step11.LAT_COLUMN: 1.0,
            },
        ],
    ).to_parquet(input_dir / "global_2024.parquet")
    monkeypatch.setattr(step11, "INPUT_DIR", input_dir)

    with pytest.raises(ValueError, match="missing columns.*decimalLongitude"):
        step11.read_year_points(2024)


def test_process_year_warns_and_skips_missing_step4(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    output_dir = tmp_path / "step11"
    log_file = tmp_path / "logs" / "step11_extract_from_AEF.log"
    stale_tmp_dir = output_dir / "_tmp_2024"
    stale_tmp_dir.mkdir(parents=True)
    (stale_tmp_dir / "part_000000.parquet").touch()

    monkeypatch.setattr(step11, "INPUT_DIR", tmp_path / "step4")
    monkeypatch.setattr(step11, "AEF_DIR", tmp_path / "AEF")
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(step11, "LOG_FILE", log_file)

    result = step11.process_year(2024)

    assert result == step11.YearProcessResult(
        skipped=True,
        raster_count=0,
        skipped_rasters=0,
        part_rows=0,
        final_rows=0,
    )
    assert "Missing Step4 input" in log_file.read_text(encoding="utf-8")
    assert not stale_tmp_dir.exists()


def test_process_year_direct_call_configures_file_logging(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    input_dir = tmp_path / "step4"
    output_dir = tmp_path / "step11"
    log_file = tmp_path / "logs" / "step11_extract_from_AEF.log"

    monkeypatch.setattr(step11, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step11, "AEF_DIR", tmp_path / "AEF")
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(step11, "LOG_FILE", log_file)

    for handler in list(step11.LOGGER.handlers):
        handler.close()
        step11.LOGGER.removeHandler(handler)
    step11.LOGGER.addHandler(logging.NullHandler())
    step11.LOGGER.propagate = False

    result = step11.process_year(2024)

    assert result.skipped is True
    assert log_file.is_file()
    assert "Missing Step4 input" in log_file.read_text(encoding="utf-8")


def test_process_year_warns_and_skips_missing_rasters(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    input_dir = tmp_path / "step4"
    log_file = tmp_path / "logs" / "step11_extract_from_AEF.log"
    input_dir.mkdir()
    pd.DataFrame([build_point_row("id-1")], columns=step11.POINT_COLUMNS).to_parquet(
        input_dir / "global_2024.parquet",
    )
    monkeypatch.setattr(step11, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step11, "AEF_DIR", tmp_path / "AEF")
    monkeypatch.setattr(step11, "OUTPUT_DIR", tmp_path / "step11")
    monkeypatch.setattr(step11, "LOG_FILE", log_file)

    result = step11.process_year(2024)

    assert result == step11.YearProcessResult(
        skipped=True,
        raster_count=0,
        skipped_rasters=0,
        part_rows=0,
        final_rows=0,
    )
    assert "No AEF VRT files found" in log_file.read_text(encoding="utf-8")


def test_process_year_writes_parts_from_temporary_vrts_finalizes_and_removes_tmp(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    input_dir = tmp_path / "step4"
    aef_dir = tmp_path / "AEF"
    output_dir = tmp_path / "step11"
    input_dir.mkdir()
    year_aef_dir = aef_dir / "2024"
    year_aef_dir.mkdir(parents=True)
    first_raster = year_aef_dir / "a.vrt"
    second_raster = year_aef_dir / "b.vrt"
    first_raster.touch()
    second_raster.touch()
    pd.DataFrame(
        [build_point_row("id-1"), build_point_row("id-2")],
        columns=step11.POINT_COLUMNS,
    ).to_parquet(input_dir / "global_2024.parquet")
    monkeypatch.setattr(step11, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)

    extraction_paths: list[Path] = []

    def fake_write_local_source_vrt(vrt_path: Path, tmp_vrt_dir: Path) -> Path:
        assert tmp_vrt_dir == output_dir / "_tmp_2024" / "vrt"
        rewritten_path = tmp_vrt_dir / vrt_path.name
        rewritten_path.parent.mkdir(parents=True, exist_ok=True)
        rewritten_path.touch()
        return rewritten_path

    def fake_extract_raster_points(raster_path: Path, points: pd.DataFrame) -> pd.DataFrame:
        assert points.columns.tolist() == list(step11.POINT_COLUMNS)
        extraction_paths.append(raster_path)
        assert raster_path.suffix == ".vrt"
        assert raster_path.parent == output_dir / "_tmp_2024" / "vrt"
        if raster_path.name == first_raster.name:
            return pd.DataFrame([build_row("id-1", band_value=1)], columns=step11.OUTPUT_COLUMNS)
        return pd.DataFrame(
            [build_row("id-1", band_value=2), build_row("id-2", band_value=3)],
            columns=step11.OUTPUT_COLUMNS,
        )

    monkeypatch.setattr(step11, "write_local_source_vrt", fake_write_local_source_vrt)
    monkeypatch.setattr(step11, "extract_raster_points", fake_extract_raster_points)

    result = step11.process_year(2024)

    output = pd.read_parquet(output_dir / "global_2024.parquet")
    assert output[step11.ID_COLUMN].tolist() == ["id-1", "id-2"]
    assert np.isclose(
        output.loc[output[step11.ID_COLUMN] == "id-1", "A00"].item(),
        dequantized(1),
    )
    assert extraction_paths == [
        output_dir / "_tmp_2024" / "vrt" / "a.vrt",
        output_dir / "_tmp_2024" / "vrt" / "b.vrt",
    ]
    assert result == step11.YearProcessResult(
        skipped=False,
        raster_count=2,
        skipped_rasters=0,
        part_rows=3,
        final_rows=2,
    )
    assert not (output_dir / "_tmp_2024").exists()


def test_process_year_keeps_tmp_dir_on_unexpected_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    input_dir = tmp_path / "step4"
    aef_dir = tmp_path / "AEF"
    output_dir = tmp_path / "step11"
    input_dir.mkdir()
    year_aef_dir = aef_dir / "2024"
    year_aef_dir.mkdir(parents=True)
    raster_path = year_aef_dir / "a.vrt"
    raster_path.touch()
    pd.DataFrame([build_point_row("id-1")], columns=step11.POINT_COLUMNS).to_parquet(
        input_dir / "global_2024.parquet",
    )
    monkeypatch.setattr(step11, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)

    def fake_extract_raster_points(raster_path: Path, points: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame([build_row("id-1")], columns=step11.OUTPUT_COLUMNS)

    def fail_finalize_year(tmp_dir: Path, year: int, output_path: Path) -> step11.YearFinalizeResult:
        raise RuntimeError("final output failed")

    monkeypatch.setattr(step11, "write_local_source_vrt", lambda vrt_path, tmp_vrt_dir: vrt_path)
    monkeypatch.setattr(step11, "extract_raster_points", fake_extract_raster_points)
    monkeypatch.setattr(step11, "finalize_year", fail_finalize_year)

    with pytest.raises(RuntimeError, match="final output failed"):
        step11.process_year(2024)

    assert (output_dir / "_tmp_2024").is_dir()


def test_wgs84_candidate_mask_uses_normal_longitude_bounds() -> None:
    points = pd.DataFrame(
        [
            build_point_row("west", lat=0.0, lon=-2.0),
            build_point_row("inside", lat=0.0, lon=1.0),
            build_point_row("east", lat=0.0, lon=4.0),
            build_point_row("north", lat=3.0, lon=1.0),
        ],
        columns=step11.POINT_COLUMNS,
    )

    mask = step11.wgs84_candidate_mask(
        points,
        lon_min=0.0,
        lat_min=-1.0,
        lon_max=2.0,
        lat_max=1.0,
        buffer=0.0,
    )

    assert points.loc[mask, step11.ID_COLUMN].tolist() == ["inside"]


def test_wgs84_candidate_mask_handles_antimeridian_bounds() -> None:
    points = pd.DataFrame(
        [
            build_point_row("west-edge", lat=0.0, lon=-179.5),
            build_point_row("east-edge", lat=0.0, lon=179.5),
            build_point_row("middle", lat=0.0, lon=0.0),
            build_point_row("north", lat=5.0, lon=179.5),
        ],
        columns=step11.POINT_COLUMNS,
    )

    mask = step11.wgs84_candidate_mask(
        points,
        lon_min=179.0,
        lat_min=-1.0,
        lon_max=-179.0,
        lat_max=1.0,
        buffer=0.0,
    )

    assert points.loc[mask, step11.ID_COLUMN].tolist() == ["west-edge", "east-edge"]


def test_wgs84_candidate_mask_wraps_unbounded_antimeridian_bounds() -> None:
    points = pd.DataFrame(
        [
            build_point_row("west-edge", lat=0.0, lon=-179.5),
            build_point_row("east-edge", lat=0.0, lon=179.5),
            build_point_row("middle", lat=0.0, lon=0.0),
        ],
        columns=step11.POINT_COLUMNS,
    )

    mask = step11.wgs84_candidate_mask(
        points,
        lon_min=179.0,
        lat_min=-1.0,
        lon_max=181.0,
        lat_max=1.0,
        buffer=0.0,
    )

    assert points.loc[mask, step11.ID_COLUMN].tolist() == ["west-edge", "east-edge"]


def write_test_raster(
    path: Path,
    data: np.ndarray,
    nodata: int = -128,
    transform: Affine | None = None,
    crs: str = "EPSG:4326",
) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=data.shape[0],
        dtype="int16",
        crs=crs,
        transform=transform if transform is not None else from_origin(0.0, 2.0, 1.0, 1.0),
        nodata=nodata,
    ) as dataset:
        dataset.write(data)
        dataset.descriptions = tuple(f"A{i:02d}" for i in range(data.shape[0]))


def test_extract_raster_points_reads_pixel_values_and_converts_nodata(tmp_path) -> None:
    raster_path = tmp_path / "a.tiff"
    data = np.zeros((64, 2, 2), dtype=np.int16)
    for band_index in range(64):
        data[band_index, :, :] = band_index
    data[0, 0, 0] = step11.AEF_NODATA
    write_test_raster(raster_path, data)
    points = pd.DataFrame(
        [
            build_point_row("inside", lat=1.5, lon=0.5),
            build_point_row("outside", lat=9.0, lon=9.0),
        ],
        columns=step11.POINT_COLUMNS,
    )

    result = step11.extract_raster_points(raster_path, points)

    assert result.columns.tolist() == list(step11.OUTPUT_COLUMNS)
    assert result[step11.ID_COLUMN].tolist() == ["inside"]
    assert pd.isna(result.loc[0, "A00"])
    assert result.loc[0, "A01"] == 1
    assert result.loc[0, "A63"] == 63


def test_extract_raster_points_keeps_top_boundary_for_pixel_validation(tmp_path) -> None:
    raster_path = tmp_path / "top_boundary.tiff"
    data = np.zeros((64, 2, 2), dtype=np.int16)
    for band_index in range(64):
        data[band_index, :, :] = band_index
    data[5, 0, 0] = 55
    write_test_raster(raster_path, data)
    points = pd.DataFrame(
        [
            build_point_row("top-left", lat=2.0, lon=0.5),
            build_point_row("right-edge", lat=1.5, lon=2.0),
            build_point_row("bottom-edge", lat=0.0, lon=0.5),
        ],
        columns=step11.POINT_COLUMNS,
    )

    result = step11.extract_raster_points(raster_path, points)

    assert result[step11.ID_COLUMN].tolist() == ["top-left"]
    assert result.loc[0, "A05"] == 55


def test_extract_raster_points_handles_positive_y_pixel_size(tmp_path) -> None:
    raster_path = tmp_path / "positive_y.tiff"
    data = np.zeros((64, 2, 2), dtype=np.int16)
    for band_index in range(64):
        data[band_index, :, :] = band_index
    data[7, 0, 0] = 77
    write_test_raster(
        raster_path,
        data,
        transform=Affine.translation(10.0, 20.0) * Affine.scale(0.1, 0.1),
    )
    points = pd.DataFrame(
        [
            build_point_row("inside", lat=20.05, lon=10.05),
            build_point_row("outside", lat=9.0, lon=9.0),
        ],
        columns=step11.POINT_COLUMNS,
    )

    result = step11.extract_raster_points(raster_path, points)

    assert result[step11.ID_COLUMN].tolist() == ["inside"]
    assert result.loc[0, "A07"] == 77


def test_extract_raster_points_prefilters_before_projected_reprojection(tmp_path) -> None:
    raster_path = tmp_path / "utm30n.tiff"
    data = np.zeros((64, 2, 2), dtype=np.int16)
    for band_index in range(64):
        data[band_index, :, :] = band_index
    data[3, 0, 0] = 33
    write_test_raster(
        raster_path,
        data,
        transform=Affine.translation(500000.0, 4259840.0) * Affine.scale(10.0, 10.0),
        crs="EPSG:32630",
    )
    points = pd.DataFrame(
        [
            build_point_row("inside", lat=38.486947, lon=-2.999943),
            build_point_row("outside-domain", lat=-55.0, lon=150.0),
        ],
        columns=step11.POINT_COLUMNS,
    )

    result = step11.extract_raster_points(raster_path, points)

    assert result[step11.ID_COLUMN].tolist() == ["inside"]
    assert result.loc[0, "A03"] == 33


def test_extract_raster_points_drops_all_nodata_rows(tmp_path) -> None:
    raster_path = tmp_path / "nodata.tiff"
    data = np.full((64, 2, 2), step11.AEF_NODATA, dtype=np.int16)
    write_test_raster(raster_path, data)
    points = pd.DataFrame(
        [build_point_row("all-empty", lat=1.5, lon=0.5)],
        columns=step11.POINT_COLUMNS,
    )

    result = step11.extract_raster_points(raster_path, points)

    assert result.empty
    assert result.columns.tolist() == list(step11.OUTPUT_COLUMNS)


def test_extract_raster_points_warns_and_returns_empty_for_bad_band_count(
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    raster_path = tmp_path / "bad.tiff"
    data = np.zeros((1, 2, 2), dtype=np.int16)
    write_test_raster(raster_path, data)
    points = pd.DataFrame(
        [build_point_row("inside", lat=1.5, lon=0.5)],
        columns=step11.POINT_COLUMNS,
    )

    with capture_step11_logs(caplog), caplog.at_level(logging.WARNING, logger=step11.LOGGER.name):
        result = step11.extract_raster_points(raster_path, points)

    assert result.empty
    assert result.columns.tolist() == list(step11.OUTPUT_COLUMNS)
    assert "expected 64 bands" in caplog.text


def test_process_year_warns_and_skips_bad_raster_but_continues(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    input_dir = tmp_path / "step4"
    aef_dir = tmp_path / "AEF"
    output_dir = tmp_path / "step11"
    log_file = tmp_path / "logs" / "step11_extract_from_AEF.log"
    input_dir.mkdir()
    year_aef_dir = aef_dir / "2024"
    year_aef_dir.mkdir(parents=True)
    bad_raster = year_aef_dir / "bad.vrt"
    good_raster = year_aef_dir / "good.vrt"
    bad_raster.touch()
    good_raster.touch()
    pd.DataFrame([build_point_row("id-1")], columns=step11.POINT_COLUMNS).to_parquet(
        input_dir / "global_2024.parquet",
    )
    monkeypatch.setattr(step11, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(step11, "LOG_FILE", log_file)

    def fake_extract_raster_points(raster_path: Path, points: pd.DataFrame) -> pd.DataFrame:
        if raster_path == bad_raster:
            raise RuntimeError("bad raster")
        return pd.DataFrame([build_row("id-1", band_value=5)], columns=step11.OUTPUT_COLUMNS)

    monkeypatch.setattr(step11, "write_local_source_vrt", lambda vrt_path, tmp_vrt_dir: vrt_path)
    monkeypatch.setattr(step11, "extract_raster_points", fake_extract_raster_points)

    result = step11.process_year(2024)

    output = pd.read_parquet(output_dir / "global_2024.parquet")
    assert result == step11.YearProcessResult(
        skipped=False,
        raster_count=2,
        skipped_rasters=1,
        part_rows=1,
        final_rows=1,
    )
    assert np.isclose(output.loc[0, "A00"], dequantized(5))
    assert "Skipping raster after extraction error" in log_file.read_text(encoding="utf-8")
