"""Test extraction of point records from masked raster data."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import logging
from pathlib import Path

from affine import Affine
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.errors import TransformError
from rasterio.errors import WarpOperationError
from rasterio.transform import from_origin

from datapreparation import step12_extract as step12


@contextmanager
def capture_step12_logs(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    """Capture the step 12 logger output in the pytest log fixture."""
    old_handlers = list(step12.logger.handlers)
    old_propagate = step12.logger.propagate
    for handler in old_handlers:
        step12.logger.removeHandler(handler)
    step12.logger.addHandler(caplog.handler)
    step12.logger.propagate = False
    try:
        yield
    finally:
        step12.logger.removeHandler(caplog.handler)
        for handler in old_handlers:
            step12.logger.addHandler(handler)
        step12.logger.propagate = old_propagate


def build_point_row(
    row_id: str,
    year: int = 2024,
    lat: float = 1.0,
    lon: float = 2.0,
) -> dict[str, object]:
    """Build a point record using the configured output column names."""
    return {
        step12.ID_COLUMN: row_id,
        step12.YEAR_COLUMN: year,
        step12.LAT_COLUMN: lat,
        step12.LON_COLUMN: lon,
    }


def build_row(
    row_id: str,
    year: int = 2024,
    lat: float = 1.0,
    lon: float = 2.0,
    *,
    band_value: float | None = 7,
    lulc_value: float | None = 2,
) -> dict[str, object]:
    """Build an extracted point record with AEF and LULC values."""
    row = build_point_row(row_id, year=year, lat=lat, lon=lon)
    row.update(dict.fromkeys(step12.BAND_COLUMNS, band_value))
    row[step12.LULC_COLUMN] = lulc_value
    return row


def normalized_dequantized(raw_values: list[int | float]) -> np.ndarray:
    """Dequantize and normalize the given AEF values."""
    values = np.asarray(raw_values, dtype="float64")
    dequantized_values = (
        (values / step12.AEF_DEQUANTIZATION_SCALE) ** 2
    ) * np.sign(values)
    norm = np.linalg.norm(dequantized_values)
    return dequantized_values / norm


def write_test_raster(
    path: Path,
    data: np.ndarray,
    *,
    transform: Affine | None = None,
    crs: str | None = "EPSG:4326",
    nodata: float | None = None,
    dtype: str | None = None,
) -> None:
    """Write an array as a test raster with the requested metadata."""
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
        transform=transform
        if transform is not None
        else from_origin(0.0, 2.0, 1.0, 1.0),
        nodata=nodata,
    ) as dataset:
        dataset.write(data.astype(raster_dtype, copy=False))


def masked_raster_data(
    *,
    width: int = 2,
    height: int = 2,
    band_value: int = 7,
    lulc_value: int = 2,
) -> np.ndarray:
    """Create an AEF and LULC raster array for tests."""
    data = np.full((65, height, width), band_value, dtype=np.int8)
    data[64, :, :] = lulc_value
    return data


def test_constants_and_path_helpers_use_configured_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Check constants and path helpers use configured paths."""
    assert step12.INPUT_DIR == step12.PROJECT_ROOT / "sync" / "step4_clean"
    monkeypatch.setattr(step12, "INPUT_DIR", tmp_path / "sync" / "step4_clean")
    monkeypatch.setattr(
        step12, "MASKED_TIF_DIR", tmp_path / "LargeImages" / "masked"
    )
    monkeypatch.setattr(
        step12, "OUTPUT_DIR", tmp_path / "sync" / "step12_extract"
    )

    assert tmp_path / "LargeImages" / "masked" == step12.MASKED_TIF_DIR
    assert step12.year_paths(2024) == {
        "input_path": tmp_path
        / "sync"
        / "step4_clean"
        / "global_2024.parquet",
        "output_path": tmp_path
        / "sync"
        / "step12_extract"
        / "global_2024.parquet",
        "tmp_dir": tmp_path / "sync" / "step12_extract" / "_tmp_2024",
        "parts_dir": tmp_path
        / "sync"
        / "step12_extract"
        / "_tmp_2024"
        / "parts",
    }
    assert step12.BAND_COLUMNS[0] == "A00"
    assert step12.BAND_COLUMNS[-1] == "A63"
    assert len(step12.BAND_COLUMNS) == 64
    assert step12.LULC_COLUMN == "LULC"
    assert (
        step12.OUTPUT_COLUMNS
        == step12.POINT_COLUMNS + step12.BAND_COLUMNS + (step12.LULC_COLUMN,)
    )


@contextmanager
def isolated_root_handlers() -> Iterator[logging.Logger]:
    """Restore root logger handlers after each logging test."""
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
    """Check configure file logging adds single root file handler."""
    log_file = tmp_path / "logs" / "step12.log"
    with isolated_root_handlers() as root_logger:
        step12.configure_file_logging(log_file)
        step12.configure_file_logging(log_file)

        file_handlers = [
            handler
            for handler in root_logger.handlers
            if isinstance(handler, logging.FileHandler)
            and Path(handler.baseFilename).resolve() == log_file.resolve()
        ]
        assert log_file.parent.is_dir()
        assert len(file_handlers) == 1
        assert file_handlers[0].level == logging.INFO


def test_read_year_points_reads_only_required_point_columns(
    tmp_path: Path,
) -> None:
    """Check read year points reads only required point columns."""
    input_path = tmp_path / "global_2024.parquet"
    row = {
        **build_point_row("id-1"),
        "A00": 99,
        "unused": "ignored",
    }
    pd.DataFrame([row]).to_parquet(input_path)

    result = step12.read_year_points(input_path, 2024)

    assert result.columns.tolist() == list(step12.POINT_COLUMNS)
    assert result[step12.ID_COLUMN].tolist() == ["id-1"]
    assert "A00" not in result.columns


def test_read_year_points_reports_missing_required_columns(
    tmp_path: Path,
) -> None:
    """Check read year points reports missing required columns."""
    input_path = tmp_path / "global_2024.parquet"
    pd.DataFrame(
        [
            {
                step12.ID_COLUMN: "id-1",
                step12.YEAR_COLUMN: 2024,
                step12.LAT_COLUMN: 1.0,
            },
        ],
    ).to_parquet(input_path)

    with pytest.raises(
        ValueError,
        match="Year point input.*missing columns.*decimalLongitude",
    ):
        step12.read_year_points(input_path, 2024)


def test_find_year_masked_tifs_returns_formal_and_logs_temporary_tifs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Check TIFF discovery returns final files and logs temps."""
    masked_dir = tmp_path / "LargeImages" / "masked"
    formal_a = masked_dir / "2024" / "30N" / "a.tif"
    formal_b = masked_dir / "2024" / "30N" / "b.tif"
    temporary = masked_dir / "2024" / "30N" / "b.tmp.tif"
    for path in (
        formal_b,
        formal_a,
        temporary,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(step12, "MASKED_TIF_DIR", masked_dir)

    with (
        capture_step12_logs(caplog),
        caplog.at_level(
            logging.WARNING,
            logger=step12.logger.name,
        ),
    ):
        result = step12.find_year_masked_tifs(2024)

    assert result == [formal_a, formal_b]
    assert "IGNORED_TEMP_TIF" in caplog.text
    assert str(temporary) in caplog.text


def test_checked_raster_wgs84_bounds_raises_for_invalid_metadata(
    tmp_path: Path,
) -> None:
    """Check invalid raster metadata raises an error."""
    raster_path = tmp_path / "bad_count.tif"
    write_test_raster(raster_path, np.zeros((64, 2, 2), dtype=np.int8))

    with rasterio.open(raster_path) as dataset:
        with pytest.raises(step12.RasterProcessingError) as error:
            step12.checked_raster_wgs84_bounds(dataset)

    assert error.value.reason == "INVALID_RASTER_METADATA"


def test_checked_raster_wgs84_bounds_raises_for_missing_crs(
    tmp_path: Path,
) -> None:
    """Check raster metadata without a CRS raises an error."""
    raster_path = tmp_path / "missing_crs.tif"
    write_test_raster(raster_path, masked_raster_data(), crs=None)

    with rasterio.open(raster_path) as dataset:
        with pytest.raises(step12.RasterProcessingError) as error:
            step12.checked_raster_wgs84_bounds(dataset)

    assert error.value.reason == "INVALID_RASTER_METADATA"


def test_checked_raster_wgs84_bounds_wraps_rasterio_transform_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Check Rasterio bounds transform failures are wrapped."""
    raster_path = tmp_path / "masked.tif"
    write_test_raster(raster_path, masked_raster_data())

    def fail_bounds(
        *_args: object, **_kwargs: object
    ) -> tuple[float, float, float, float]:
        raise WarpOperationError("simulated bounds failure")

    monkeypatch.setattr(step12, "raster_wgs84_bounds", fail_bounds)
    with rasterio.open(raster_path) as dataset:
        with pytest.raises(step12.RasterProcessingError) as error:
            step12.checked_raster_wgs84_bounds(dataset)

    assert error.value.raster_path == raster_path
    assert error.value.reason == "INVALID_RASTER_METADATA"
    assert (
        error.value.detail
        == "bounds transform failed: simulated bounds failure"
    )


def test_empty_output_frame_includes_lulc_column() -> None:
    """Check empty output frame includes lulc column."""
    result = step12.empty_output_frame()

    assert result.empty
    assert result.columns.tolist() == list(step12.OUTPUT_COLUMNS)
    assert str(result[step12.LULC_COLUMN].dtype) == "Int16"


def test_drop_all_empty_band_rows_keeps_partial_missing_rows_and_lulc() -> (
    None
):
    """Check partially empty AEF rows and LULC values are retained."""
    full_row = build_row("full", lulc_value=2)
    partial_missing_row = build_row("partial", lulc_value=11)
    partial_missing_row["A00"] = None
    all_missing_row = build_row("empty", band_value=None, lulc_value=2)
    df = pd.DataFrame(
        [full_row, partial_missing_row, all_missing_row],
        columns=step12.OUTPUT_COLUMNS,
    )

    result = step12.drop_all_empty_band_rows(df)

    assert result[step12.ID_COLUMN].tolist() == ["full", "partial"]
    assert result[step12.LULC_COLUMN].tolist() == [2, 11]
    assert result.columns.tolist() == list(step12.OUTPUT_COLUMNS)


def test_prepare_aef_embeddings_normalizes_and_preserves_lulc() -> None:
    """Check prepare aef embeddings normalizes and preserves lulc."""
    raw_band_values = dict.fromkeys(step12.BAND_COLUMNS, 1)
    raw_band_values.update({"A00": 127, "A01": -127, "A02": 0})
    raw = pd.DataFrame(
        [
            {
                **build_point_row("sample"),
                **raw_band_values,
                step12.LULC_COLUMN: 11,
            },
        ],
        columns=step12.OUTPUT_COLUMNS,
    )

    result = step12.prepare_aef_embeddings(raw)

    expected = normalized_dequantized(
        [raw_band_values[band_column] for band_column in step12.BAND_COLUMNS],
    )
    assert result[step12.LULC_COLUMN].tolist() == [11]
    np.testing.assert_allclose(
        result.loc[0, list(step12.BAND_COLUMNS)].to_numpy(dtype="float64"),
        expected,
    )


def test_finalize_year_reads_parts_deduplicates_normalizes_and_cleans_tmp(
    tmp_path: Path,
) -> None:
    """Check finalization deduplicates, normalizes, and cleans up."""
    tmp_dir = tmp_path / "_tmp_2024"
    parts_dir = tmp_dir / "parts"
    parts_dir.mkdir(parents=True)
    output_path = tmp_path / "global_2024.parquet"

    first_duplicate = build_row("duplicate", band_value=11, lulc_value=2)
    second_duplicate = build_row("duplicate", band_value=22, lulc_value=11)
    present = build_row("present", band_value=7, lulc_value=11)
    pd.DataFrame(
        [first_duplicate],
        columns=step12.OUTPUT_COLUMNS,
    ).to_parquet(parts_dir / "part_000000.parquet")
    pd.DataFrame(
        [second_duplicate, present],
        columns=step12.OUTPUT_COLUMNS,
    ).to_parquet(parts_dir / "part_000001.parquet")

    result = step12.finalize_year(tmp_dir, parts_dir, 2024, output_path)

    output = pd.read_parquet(output_path)
    assert result == {"status": "success", "part_rows": 3, "final_rows": 2}
    assert output[step12.ID_COLUMN].tolist() == ["duplicate", "present"]
    assert output[step12.LULC_COLUMN].tolist() == [2, 11]
    np.testing.assert_allclose(
        output.loc[0, list(step12.BAND_COLUMNS)].to_numpy(dtype="float64"),
        normalized_dequantized([11] * len(step12.BAND_COLUMNS)),
    )
    assert not tmp_dir.exists()


def test_finalize_year_reads_whole_parts_directory_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Check finalize year reads whole parts directory once."""
    tmp_dir = tmp_path / "_tmp_2024"
    parts_dir = tmp_dir / "parts"
    parts_dir.mkdir(parents=True)
    output_path = tmp_path / "global_2024.parquet"
    pd.DataFrame(
        [build_row("id-1", band_value=11, lulc_value=2)],
        columns=step12.OUTPUT_COLUMNS,
    ).to_parquet(parts_dir / "part_000000.parquet")

    real_read_parquet = pd.read_parquet
    recorded_read_paths: list[Path] = []

    def recording_read_parquet(
        path: object, *args: object, **kwargs: object
    ) -> pd.DataFrame:
        if isinstance(path, str | Path):
            recorded_read_paths.append(Path(path))
        return real_read_parquet(path, *args, **kwargs)

    monkeypatch.setattr(step12.pd, "read_parquet", recording_read_parquet)

    result = step12.finalize_year(tmp_dir, parts_dir, 2024, output_path)

    assert result == {"status": "success", "part_rows": 1, "final_rows": 1}
    assert recorded_read_paths.count(parts_dir) == 1


def test_finalize_year_returns_no_valid_rows_without_writing_empty_output(
    tmp_path: Path,
) -> None:
    """Check finalization does not write an empty output."""
    tmp_dir = tmp_path / "_tmp_2024"
    parts_dir = tmp_dir / "parts"
    parts_dir.mkdir(parents=True)
    output_path = tmp_path / "global_2024.parquet"

    result = step12.finalize_year(tmp_dir, parts_dir, 2024, output_path)

    assert result == {
        "status": "no_valid_rows",
        "part_rows": 0,
        "final_rows": 0,
    }
    assert not output_path.exists()
    assert not step12.temporary_output_path(output_path).exists()
    assert not tmp_dir.exists()


def test_finalize_year_does_not_publish_when_no_embedding_can_be_normalized(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Check finalization skips unnormalizable embeddings."""
    tmp_dir = tmp_path / "_tmp_2024"
    parts_dir = tmp_dir / "parts"
    parts_dir.mkdir(parents=True)
    output_path = tmp_path / "global_2024.parquet"
    pd.DataFrame(
        [build_row("zero", band_value=0, lulc_value=2)],
        columns=step12.OUTPUT_COLUMNS,
    ).to_parquet(parts_dir / "part_000000.parquet")

    with (
        capture_step12_logs(caplog),
        caplog.at_level(
            logging.WARNING,
            logger=step12.logger.name,
        ),
    ):
        result = step12.finalize_year(tmp_dir, parts_dir, 2024, output_path)

    assert result == {
        "status": "no_valid_rows",
        "part_rows": 1,
        "final_rows": 0,
    }
    assert "NO_NORMALIZABLE_ROWS" in caplog.text
    assert not output_path.exists()
    assert not tmp_dir.exists()


def test_finalize_year_cleanup_failure_prevents_publication(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Check finalize year cleanup failure prevents publication."""
    tmp_dir = tmp_path / "_tmp_2024"
    parts_dir = tmp_dir / "parts"
    parts_dir.mkdir(parents=True)
    output_path = tmp_path / "global_2024.parquet"
    pd.DataFrame(
        [build_row("id-1", band_value=7, lulc_value=2)],
        columns=step12.OUTPUT_COLUMNS,
    ).to_parquet(parts_dir / "part_000000.parquet")

    monkeypatch.setattr(
        step12.shutil,
        "rmtree",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            OSError("cleanup denied")
        ),
    )

    with pytest.raises(OSError, match="cleanup denied"):
        step12.finalize_year(tmp_dir, parts_dir, 2024, output_path)

    assert not output_path.exists()
    assert not step12.temporary_output_path(output_path).exists()


def test_finalize_year_removes_partial_temporary_output_on_write_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Check failed output writes remove the temporary file."""
    tmp_dir = tmp_path / "_tmp_2024"
    parts_dir = tmp_dir / "parts"
    parts_dir.mkdir(parents=True)
    output_path = tmp_path / "global_2024.parquet"
    pd.DataFrame(
        [build_row("id-1", band_value=7, lulc_value=2)],
        columns=step12.OUTPUT_COLUMNS,
    ).to_parquet(parts_dir / "part_000000.parquet")

    def fail_to_parquet(
        _self: pd.DataFrame, path: Path, **_kwargs: object
    ) -> None:
        Path(path).write_bytes(b"partial yearly parquet")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_to_parquet)

    with pytest.raises(OSError, match="disk full"):
        step12.finalize_year(tmp_dir, parts_dir, 2024, output_path)

    assert not output_path.exists()
    assert not step12.temporary_output_path(output_path).exists()


def test_finalize_year_replace_failure_cleans_tmp_and_preserves_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Check failed final replacement preserves the prior output."""
    tmp_dir = tmp_path / "_tmp_2024"
    parts_dir = tmp_dir / "parts"
    parts_dir.mkdir(parents=True)
    output_path = tmp_path / "global_2024.parquet"
    original_output = b"previous published output"
    output_path.write_bytes(original_output)
    pd.DataFrame(
        [build_row("id-1", band_value=7, lulc_value=2)],
        columns=step12.OUTPUT_COLUMNS,
    ).to_parquet(parts_dir / "part_000000.parquet")

    original_replace = Path.replace

    def fail_final_replace(source: Path, target: Path) -> Path:
        if source == step12.temporary_output_path(output_path) and (
            target == output_path
        ):
            assert source.exists()
            raise OSError("replace denied")
        return original_replace(source, target)

    monkeypatch.setattr(Path, "replace", fail_final_replace)

    with pytest.raises(OSError, match="replace denied"):
        step12.finalize_year(tmp_dir, parts_dir, 2024, output_path)

    assert output_path.read_bytes() == original_output
    assert not step12.temporary_output_path(output_path).exists()


def test_finalize_year_writes_stable_schema_from_mixed_raw_part_dtypes(
    tmp_path: Path,
) -> None:
    """Check mixed input types produce a stable output schema."""
    tmp_dir = tmp_path / "_tmp_2024"
    parts_dir = tmp_dir / "parts"
    parts_dir.mkdir(parents=True)
    output_path = tmp_path / "global_2024.parquet"
    raw_part = pd.DataFrame(
        {
            step12.ID_COLUMN: pd.Series(["id-1"], dtype="object"),
            step12.YEAR_COLUMN: pd.Series([2024], dtype="int16"),
            step12.LAT_COLUMN: pd.Series([1], dtype="int32"),
            step12.LON_COLUMN: pd.Series([2], dtype="int32"),
            **{
                band_column: pd.Series([7], dtype="int8")
                for band_column in step12.BAND_COLUMNS
            },
            step12.LULC_COLUMN: pd.Series([11], dtype="int8"),
        },
        columns=step12.OUTPUT_COLUMNS,
    )
    raw_part.to_parquet(parts_dir / "part_000000.parquet")

    step12.finalize_year(tmp_dir, parts_dir, 2024, output_path)

    output = pd.read_parquet(output_path)
    assert pd.api.types.is_string_dtype(output[step12.ID_COLUMN])
    assert output[step12.YEAR_COLUMN].dtype == "int64"
    assert output[step12.LAT_COLUMN].dtype == "float64"
    assert output[step12.LON_COLUMN].dtype == "float64"
    assert all(
        output[band_column].dtype == "float64"
        for band_column in step12.BAND_COLUMNS
    )
    assert str(output[step12.LULC_COLUMN].dtype) == "Int16"
    assert output[step12.LULC_COLUMN].tolist() == [11]


def test_extract_raster_points_extracts_65_bands_and_drops_aef_and_lulc_nodata(
    tmp_path: Path,
) -> None:
    """Check all bands are extracted and nodata rows are dropped."""
    raster_path = tmp_path / "masked.tif"
    data = masked_raster_data(width=3, height=2, band_value=5, lulc_value=2)
    data[:, 0, 0] = 9
    data[64, 0, 0] = 11
    data[0, 0, 1] = step12.AEF_NODATA
    data[64, 1, 0] = step12.LULC_NODATA
    write_test_raster(
        raster_path,
        data,
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=step12.AEF_NODATA,
    )
    points = pd.DataFrame(
        [
            build_point_row("valid", lat=1.5, lon=0.5),
            build_point_row("aef_nodata", lat=1.5, lon=1.5),
            build_point_row("lulc_nodata", lat=0.5, lon=0.5),
            build_point_row("outside", lat=10.0, lon=10.0),
        ],
        columns=step12.POINT_COLUMNS,
    )

    result = step12.extract_raster_points(raster_path, points)

    assert result[step12.ID_COLUMN].tolist() == ["valid"]
    assert result.loc[0, "A00"] == 9
    assert result.loc[0, "A63"] == 9
    assert result.loc[0, step12.LULC_COLUMN] == 11
    assert result.columns.tolist() == list(step12.OUTPUT_COLUMNS)


def test_extract_raster_points_reads_one_minimum_window_not_sample(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Check extraction reads a minimal window instead of samples."""
    raster_path = tmp_path / "masked.tif"
    data = masked_raster_data(width=4, height=4, band_value=5, lulc_value=2)
    data[0, 1, 1] = 21
    data[64, 1, 1] = 11
    data[0, 3, 2] = 31
    data[64, 3, 2] = 12
    write_test_raster(
        raster_path,
        data,
        transform=from_origin(0.0, 4.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=step12.AEF_NODATA,
    )
    points = pd.DataFrame(
        [
            build_point_row("upper", lat=2.5, lon=1.5),
            build_point_row("lower", lat=0.5, lon=2.5),
        ],
        columns=step12.POINT_COLUMNS,
    )
    real_open = rasterio.open
    recorded_windows: list[object] = []

    class RecordingDataset:
        def __init__(self, dataset: object) -> None:
            self._dataset = dataset

        def __enter__(self) -> RecordingDataset:
            self._dataset.__enter__()
            return self

        def __exit__(
            self, exc_type: object, exc: object, traceback: object
        ) -> object:
            return self._dataset.__exit__(exc_type, exc, traceback)

        def __getattr__(self, name: str) -> object:
            return getattr(self._dataset, name)

        def read(self, *args: object, **kwargs: object) -> object:
            window = kwargs.get("window")
            if window is None and len(args) >= 3:
                window = args[2]
            if window is None:
                raise AssertionError("read must use a window")
            recorded_windows.append(window)
            return self._dataset.read(*args, **kwargs)

        def sample(self, *_args: object, **_kwargs: object) -> object:
            raise AssertionError("sample must not be used")

    def recording_open(*args: object, **kwargs: object) -> RecordingDataset:
        return RecordingDataset(real_open(*args, **kwargs))

    monkeypatch.setattr(step12.rasterio, "open", recording_open)

    result = step12.extract_raster_points(raster_path, points)

    assert result[step12.ID_COLUMN].tolist() == ["upper", "lower"]
    assert result["A00"].tolist() == [21, 31]
    assert result[step12.LULC_COLUMN].tolist() == [11, 12]
    assert len(recorded_windows) == 1
    window = recorded_windows[0]
    assert int(window.row_off) == 1
    assert int(window.col_off) == 1
    assert int(window.height) == 3
    assert int(window.width) == 2


def test_extract_raster_points_reprojects_wgs84_points_to_raster_crs(
    tmp_path: Path,
) -> None:
    """Check extraction reprojects WGS84 points to the raster CRS."""
    raster_path = tmp_path / "masked_mercator.tif"
    data = masked_raster_data(width=2, height=2, band_value=3, lulc_value=2)
    write_test_raster(
        raster_path,
        data,
        transform=from_origin(0.0, 222684.0, 111342.0, 111342.0),
        crs="EPSG:3857",
        nodata=step12.AEF_NODATA,
    )
    points = pd.DataFrame(
        [
            build_point_row("inside", lat=0.5, lon=0.5),
            build_point_row("outside", lat=5.0, lon=5.0),
        ],
        columns=step12.POINT_COLUMNS,
    )

    result = step12.extract_raster_points(raster_path, points)

    assert result[step12.ID_COLUMN].tolist() == ["inside"]
    assert result.loc[0, "A00"] == 3
    assert result.loc[0, step12.LULC_COLUMN] == 2


def test_extract_raster_points_logs_no_bbox_candidates(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Check extract raster points logs no bbox candidates."""
    raster_path = tmp_path / "masked.tif"
    write_test_raster(raster_path, masked_raster_data())
    points = pd.DataFrame(
        [build_point_row("outside", lat=20.0, lon=20.0)],
        columns=step12.POINT_COLUMNS,
    )

    with (
        capture_step12_logs(caplog),
        caplog.at_level(
            logging.WARNING,
            logger=step12.logger.name,
        ),
    ):
        result = step12.extract_raster_points(raster_path, points, year=2024)

    assert result.empty
    assert "NO_BBOX_CANDIDATES" in caplog.text
    assert "year=2024" in caplog.text
    assert str(raster_path) in caplog.text


def test_extract_raster_points_logs_all_nodata(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Check extract raster points logs all nodata."""
    raster_path = tmp_path / "masked.tif"
    data = np.full((65, 2, 2), step12.AEF_NODATA, dtype=np.int8)
    write_test_raster(raster_path, data, nodata=step12.AEF_NODATA)
    points = pd.DataFrame(
        [build_point_row("nodata", lat=1.5, lon=0.5)],
        columns=step12.POINT_COLUMNS,
    )

    with (
        capture_step12_logs(caplog),
        caplog.at_level(
            logging.WARNING,
            logger=step12.logger.name,
        ),
    ):
        result = step12.extract_raster_points(raster_path, points, year=2024)

    assert result.empty
    assert "ALL_NODATA" in caplog.text
    assert "year=2024" in caplog.text
    assert str(raster_path) in caplog.text


def test_extract_raster_points_logs_no_in_bounds_points(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Check extract raster points logs no in bounds points."""
    raster_path = tmp_path / "masked.tif"
    write_test_raster(raster_path, masked_raster_data())
    points = pd.DataFrame(
        [build_point_row("id-1")], columns=step12.POINT_COLUMNS
    )
    monkeypatch.setattr(
        step12,
        "transform_coordinates",
        lambda *_args, **_kwargs: ([100.0], [100.0]),
    )

    with (
        capture_step12_logs(caplog),
        caplog.at_level(
            logging.WARNING,
            logger=step12.logger.name,
        ),
    ):
        result = step12.extract_raster_points(raster_path, points, year=2024)

    assert result.empty
    assert "NO_IN_BOUNDS_POINTS" in caplog.text
    assert "year=2024" in caplog.text
    assert str(raster_path) in caplog.text


def test_extract_raster_points_logs_no_valid_pixels(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Check extract raster points logs no valid pixels."""
    raster_path = tmp_path / "masked.tif"
    write_test_raster(raster_path, masked_raster_data())
    points = pd.DataFrame(
        [build_point_row("id-1")], columns=step12.POINT_COLUMNS
    )
    monkeypatch.setattr(
        step12.rasterio.transform,
        "rowcol",
        lambda *_args, **_kwargs: ([99], [99]),
    )

    with (
        capture_step12_logs(caplog),
        caplog.at_level(
            logging.WARNING,
            logger=step12.logger.name,
        ),
    ):
        result = step12.extract_raster_points(raster_path, points, year=2024)

    assert result.empty
    assert "NO_VALID_PIXELS" in caplog.text
    assert "year=2024" in caplog.text
    assert str(raster_path) in caplog.text


def test_extract_raster_points_raises_for_open_failure(tmp_path: Path) -> None:
    """Check extract raster points raises for open failure."""
    raster_path = tmp_path / "corrupt.tif"
    raster_path.write_bytes(b"not a tif")
    points = pd.DataFrame(
        [build_point_row("id-1")], columns=step12.POINT_COLUMNS
    )

    with pytest.raises(step12.RasterProcessingError) as error:
        step12.extract_raster_points(raster_path, points, year=2024)

    assert error.value.raster_path == raster_path
    assert error.value.reason == "RASTER_OPEN_FAILED"
    assert error.value.detail
    assert str(error.value) == (
        f"RASTER_OPEN_FAILED raster={raster_path} detail={error.value.detail}"
    )


def test_extract_raster_points_raises_for_coordinate_transform_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Check extraction raises on coordinate transform failure."""
    raster_path = tmp_path / "masked.tif"
    write_test_raster(raster_path, masked_raster_data())
    points = pd.DataFrame(
        [build_point_row("id-1")], columns=step12.POINT_COLUMNS
    )

    def fail_transform(
        *_args: object, **_kwargs: object
    ) -> tuple[list[float], list[float]]:
        raise RuntimeError("projection unavailable")

    monkeypatch.setattr(step12, "transform_coordinates", fail_transform)
    with pytest.raises(step12.RasterProcessingError) as error:
        step12.extract_raster_points(raster_path, points, year=2024)

    assert error.value.reason == "COORDINATE_TRANSFORM_FAILED"


def test_extract_raster_points_wraps_rasterio_coordinate_transform_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Check Rasterio coordinate transform failures are wrapped."""
    raster_path = tmp_path / "masked.tif"
    write_test_raster(raster_path, masked_raster_data())
    points = pd.DataFrame(
        [build_point_row("id-1")], columns=step12.POINT_COLUMNS
    )

    def fail_transform(
        *_args: object, **_kwargs: object
    ) -> tuple[list[float], list[float]]:
        raise TransformError("simulated coordinate failure")

    monkeypatch.setattr(step12, "transform_coordinates", fail_transform)
    with pytest.raises(step12.RasterProcessingError) as error:
        step12.extract_raster_points(raster_path, points, year=2024)

    assert error.value.raster_path == raster_path
    assert error.value.reason == "COORDINATE_TRANSFORM_FAILED"
    assert error.value.detail == "simulated coordinate failure"


def test_extract_raster_points_wraps_rasterio_pixel_index_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Check extraction wraps Rasterio pixel index failures."""
    raster_path = tmp_path / "masked.tif"
    write_test_raster(raster_path, masked_raster_data())
    points = pd.DataFrame(
        [build_point_row("id-1")], columns=step12.POINT_COLUMNS
    )

    def fail_rowcol(
        *_args: object, **_kwargs: object
    ) -> tuple[list[int], list[int]]:
        raise TransformError("simulated pixel index failure")

    monkeypatch.setattr(step12.rasterio.transform, "rowcol", fail_rowcol)
    with pytest.raises(step12.RasterProcessingError) as error:
        step12.extract_raster_points(raster_path, points, year=2024)

    assert error.value.raster_path == raster_path
    assert error.value.reason == "COORDINATE_TRANSFORM_FAILED"
    assert (
        error.value.detail
        == "pixel index conversion failed: simulated pixel index failure"
    )


def test_extract_raster_points_raises_for_raster_read_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Check extract raster points raises for raster read failure."""
    raster_path = tmp_path / "masked.tif"
    write_test_raster(raster_path, masked_raster_data())
    points = pd.DataFrame(
        [build_point_row("id-1", lat=1.5, lon=0.5)],
        columns=step12.POINT_COLUMNS,
    )
    real_open = rasterio.open

    class FailingReadDataset:
        def __init__(self, dataset: object) -> None:
            self._dataset = dataset

        def __enter__(self) -> FailingReadDataset:
            self._dataset.__enter__()
            return self

        def __exit__(
            self, exc_type: object, exc: object, traceback: object
        ) -> object:
            return self._dataset.__exit__(exc_type, exc, traceback)

        def __getattr__(self, name: str) -> object:
            return getattr(self._dataset, name)

        def read(self, *_args: object, **_kwargs: object) -> np.ndarray:
            raise RasterioIOError("simulated read failure")

    monkeypatch.setattr(
        step12.rasterio,
        "open",
        lambda *args, **kwargs: FailingReadDataset(real_open(*args, **kwargs)),
    )

    with pytest.raises(step12.RasterProcessingError) as error:
        step12.extract_raster_points(raster_path, points, year=2024)

    assert error.value.reason == "RASTER_READ_FAILED"


def test_write_part_writes_to_parts_directory(tmp_path: Path) -> None:
    """Check write part writes to parts directory."""
    parts_dir = tmp_path / "parts"
    part_df = pd.DataFrame([build_row("id-1")], columns=step12.OUTPUT_COLUMNS)

    part_path = step12.write_part(part_df, parts_dir, 3)

    assert part_path == parts_dir / "part_000003.parquet"
    output = pd.read_parquet(part_path)
    assert output[step12.ID_COLUMN].tolist() == ["id-1"]


def test_write_part_removes_partial_temporary_file_on_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Check write part removes partial temporary file on failure."""
    parts_dir = tmp_path / "parts"
    part_df = pd.DataFrame([build_row("id-1")], columns=step12.OUTPUT_COLUMNS)
    part_path = parts_dir / "part_000003.parquet"
    temporary_path = step12.temporary_part_path(part_path)

    def fail_to_parquet(
        _self: pd.DataFrame, path: Path, **_kwargs: object
    ) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(b"partial parquet")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_to_parquet)

    with pytest.raises(OSError, match="disk full"):
        step12.write_part(part_df, parts_dir, 3)

    assert not temporary_path.exists()
    assert not part_path.exists()


def test_write_part_replace_failure_cleans_tmp_and_preserves_existing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Check failed part replacement preserves the existing file."""
    parts_dir = tmp_path / "parts"
    parts_dir.mkdir()
    part_df = pd.DataFrame([build_row("id-1")], columns=step12.OUTPUT_COLUMNS)
    part_path = parts_dir / "part_000003.parquet"
    temporary_path = step12.temporary_part_path(part_path)
    original_part = b"previous part"
    part_path.write_bytes(original_part)
    original_replace = Path.replace

    def fail_part_replace(source: Path, target: Path) -> Path:
        if source == temporary_path and target == part_path:
            assert source.exists()
            raise OSError("replace denied")
        return original_replace(source, target)

    monkeypatch.setattr(Path, "replace", fail_part_replace)

    with pytest.raises(OSError, match="replace denied"):
        step12.write_part(part_df, parts_dir, 3)

    assert part_path.read_bytes() == original_part
    assert not temporary_path.exists()


def test_process_year_writes_parts_finalizes_and_removes_tmp(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Check process year writes parts finalizes and removes tmp."""
    input_dir = tmp_path / "sync" / "step4_clean"
    masked_dir = tmp_path / "LargeImages" / "masked"
    output_dir = tmp_path / "sync" / "step12_extract"
    input_dir.mkdir(parents=True)
    pd.DataFrame(
        [build_point_row("id-1"), build_point_row("id-2")],
        columns=step12.POINT_COLUMNS,
    ).to_parquet(input_dir / "global_2024.parquet")
    raster_a = masked_dir / "2024" / "30N" / "a.tif"
    raster_b = masked_dir / "2024" / "30N" / "b.tif"
    raster_a.parent.mkdir(parents=True)
    raster_a.touch()
    raster_b.touch()
    stale_tmp = output_dir / "_tmp_2024"
    stale_tmp.mkdir(parents=True)
    (stale_tmp / "stale.txt").write_text("stale", encoding="utf-8")

    monkeypatch.setattr(step12, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step12, "MASKED_TIF_DIR", masked_dir)
    monkeypatch.setattr(step12, "OUTPUT_DIR", output_dir)

    def fake_extract_raster_points(
        raster_path: Path,
        _points: pd.DataFrame,
        **_kwargs: object,
    ) -> pd.DataFrame:
        if raster_path == raster_a:
            return pd.DataFrame(
                [build_row("id-1", band_value=1, lulc_value=2)],
                columns=step12.OUTPUT_COLUMNS,
            )
        return pd.DataFrame(
            [
                build_row("id-1", band_value=2, lulc_value=11),
                build_row("id-2", band_value=3, lulc_value=11),
            ],
            columns=step12.OUTPUT_COLUMNS,
        )

    monkeypatch.setattr(
        step12, "extract_raster_points", fake_extract_raster_points
    )

    result = step12.process_year(2024)

    output = pd.read_parquet(output_dir / "global_2024.parquet")
    assert result == {
        "status": "success",
        "raster_count": 2,
        "no_result_rasters": 0,
        "part_rows": 3,
        "final_rows": 2,
    }
    assert output[step12.ID_COLUMN].tolist() == ["id-1", "id-2"]
    assert output[step12.LULC_COLUMN].tolist() == [2, 11]
    assert not (output_dir / "_tmp_2024").exists()


def test_process_year_part_write_failure_blocks_publication_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Check failed part writes prevent publication and clean up."""
    input_dir = tmp_path / "sync" / "step4_clean"
    masked_dir = tmp_path / "LargeImages" / "masked"
    output_dir = tmp_path / "sync" / "step12_extract"
    input_dir.mkdir(parents=True)
    pd.DataFrame(
        [build_point_row("id-1")],
        columns=step12.POINT_COLUMNS,
    ).to_parquet(input_dir / "global_2024.parquet")
    raster_a = masked_dir / "2024" / "30N" / "a.tif"
    raster_b = masked_dir / "2024" / "30N" / "b.tif"
    raster_a.parent.mkdir(parents=True)
    raster_a.touch()
    raster_b.touch()

    monkeypatch.setattr(step12, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step12, "MASKED_TIF_DIR", masked_dir)
    monkeypatch.setattr(step12, "OUTPUT_DIR", output_dir)
    processed: list[Path] = []

    def fake_extract_raster_points(
        raster_path: Path,
        _points: pd.DataFrame,
        **_kwargs: object,
    ) -> pd.DataFrame:
        processed.append(raster_path)
        row_id = "first" if raster_path == raster_a else "second"
        band_value = 1 if raster_path == raster_a else 2
        return pd.DataFrame(
            [build_row(row_id, band_value=band_value, lulc_value=11)],
            columns=step12.OUTPUT_COLUMNS,
        )

    real_write_part = step12.write_part

    def fake_write_part(
        part_df: pd.DataFrame, parts_dir: Path, part_index: int
    ) -> Path:
        if part_index == 0:
            raise OSError("disk full")
        return real_write_part(part_df, parts_dir, part_index)

    monkeypatch.setattr(
        step12, "extract_raster_points", fake_extract_raster_points
    )
    monkeypatch.setattr(step12, "write_part", fake_write_part)

    with (
        capture_step12_logs(caplog),
        caplog.at_level(logging.ERROR, logger=step12.logger.name),
    ):
        with pytest.raises(step12.YearProcessingError) as error:
            step12.process_year(2024)

    output_path = output_dir / "global_2024.parquet"
    assert processed == [raster_a, raster_b]
    assert any(
        "PART_WRITE_FAILED" in failure for failure in error.value.failures
    )
    assert "PART_WRITE_FAILED" in caplog.text
    assert not output_path.exists()
    assert not (output_dir / "_tmp_2024").exists()


def test_process_year_returns_no_valid_rows_without_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Check process year returns no valid rows without output."""
    input_dir = tmp_path / "sync" / "step4_clean"
    masked_dir = tmp_path / "LargeImages" / "masked"
    output_dir = tmp_path / "sync" / "step12_extract"
    input_dir.mkdir(parents=True)
    pd.DataFrame(
        [build_point_row("id-1")],
        columns=step12.POINT_COLUMNS,
    ).to_parquet(input_dir / "global_2024.parquet")
    raster_a = masked_dir / "2024" / "30N" / "a.tif"
    raster_b = masked_dir / "2024" / "30N" / "b.tif"
    raster_a.parent.mkdir(parents=True)
    raster_a.touch()
    raster_b.touch()

    monkeypatch.setattr(step12, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step12, "MASKED_TIF_DIR", masked_dir)
    monkeypatch.setattr(step12, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(
        step12,
        "extract_raster_points",
        lambda *_args, **_kwargs: step12.empty_output_frame(),
    )

    with (
        capture_step12_logs(caplog),
        caplog.at_level(logging.WARNING, logger=step12.logger.name),
    ):
        result = step12.process_year(2024)

    output_path = output_dir / "global_2024.parquet"
    assert result == {
        "status": "no_valid_rows",
        "raster_count": 2,
        "no_result_rasters": 2,
        "part_rows": 0,
        "final_rows": 0,
    }
    assert "NO_VALID_ROWS" in caplog.text
    assert not output_path.exists()
    assert not (output_dir / "_tmp_2024").exists()


def test_process_year_deletes_old_output_then_fails_for_missing_input(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Check missing input removes old output and fails the year."""
    output_dir = tmp_path / "step12"
    output_dir.mkdir()
    output_path = output_dir / "global_2024.parquet"
    pd.DataFrame(
        [build_row("stale")], columns=step12.OUTPUT_COLUMNS
    ).to_parquet(output_path)
    stale_tmp_dir = output_dir / "_tmp_2024"
    stale_tmp_dir.mkdir()
    (stale_tmp_dir / "stale.txt").write_text("stale", encoding="utf-8")
    monkeypatch.setattr(step12, "INPUT_DIR", tmp_path / "missing_input")
    monkeypatch.setattr(step12, "MASKED_TIF_DIR", tmp_path / "masked")
    monkeypatch.setattr(step12, "OUTPUT_DIR", output_dir)

    with (
        capture_step12_logs(caplog),
        caplog.at_level(logging.INFO, logger=step12.logger.name),
    ):
        with pytest.raises(step12.YearProcessingError) as error:
            step12.process_year(2024)

    assert error.value.year == 2024
    assert any("INPUT_MISSING" in failure for failure in error.value.failures)
    assert "RESET_REMOVED_OUTPUT" in caplog.text
    assert "INPUT_MISSING" in caplog.text
    assert not output_path.exists()
    assert not stale_tmp_dir.exists()


def test_process_year_reset_cleanup_failure_stops_before_extraction(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Check cleanup failure stops extraction before it starts."""
    output_dir = tmp_path / "output"
    monkeypatch.setattr(step12, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(
        step12,
        "reset_year_run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            OSError("reset cleanup denied")
        ),
    )
    monkeypatch.setattr(
        step12,
        "extract_raster_points",
        lambda *_args, **_kwargs: pytest.fail("extraction must not start"),
    )

    with (
        capture_step12_logs(caplog),
        caplog.at_level(logging.ERROR, logger=step12.logger.name),
    ):
        with pytest.raises(step12.YearProcessingError) as error:
            step12.process_year(2024)

    assert error.value.failures == (
        "CLEANUP_FAILED stage=reset: reset cleanup denied",
    )
    assert (
        "CLEANUP_FAILED year=2024 stage=reset error=reset cleanup denied"
        in caplog.text
    )


def test_process_year_fails_when_only_temporary_tifs_exist(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Check process year fails when only temporary tifs exist."""
    input_dir = tmp_path / "sync" / "step4_clean"
    input_dir.mkdir(parents=True)
    pd.DataFrame(
        [build_point_row("id-1")], columns=step12.POINT_COLUMNS
    ).to_parquet(input_dir / "global_2024.parquet")
    masked_dir = tmp_path / "masked"
    temporary = masked_dir / "2024" / "tile.tmp.tif"
    temporary.parent.mkdir(parents=True)
    temporary.touch()
    monkeypatch.setattr(step12, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step12, "MASKED_TIF_DIR", masked_dir)
    monkeypatch.setattr(step12, "OUTPUT_DIR", tmp_path / "output")

    with pytest.raises(step12.YearProcessingError) as error:
        step12.process_year(2024)

    assert any("NO_MASKED_TIFS" in failure for failure in error.value.failures)


def test_process_year_continues_rasters_but_does_not_publish_after_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Check raster failures prevent publication for the year."""
    input_dir = tmp_path / "sync" / "step4_clean"
    masked_dir = tmp_path / "masked"
    output_dir = tmp_path / "output"
    input_dir.mkdir(parents=True)
    pd.DataFrame(
        [build_point_row("id-1")], columns=step12.POINT_COLUMNS
    ).to_parquet(input_dir / "global_2024.parquet")
    raster_a = masked_dir / "2024" / "a.tif"
    raster_b = masked_dir / "2024" / "b.tif"
    raster_a.parent.mkdir(parents=True)
    raster_a.touch()
    raster_b.touch()
    monkeypatch.setattr(step12, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step12, "MASKED_TIF_DIR", masked_dir)
    monkeypatch.setattr(step12, "OUTPUT_DIR", output_dir)
    processed: list[Path] = []

    def fake_extract(
        raster_path: Path,
        _points: pd.DataFrame,
        **_kwargs: object,
    ) -> pd.DataFrame:
        processed.append(raster_path)
        if raster_path == raster_a:
            raise step12.RasterProcessingError(
                raster_path, "RASTER_READ_FAILED", "broken"
            )
        return pd.DataFrame([build_row("id-1")], columns=step12.OUTPUT_COLUMNS)

    monkeypatch.setattr(step12, "extract_raster_points", fake_extract)

    with (
        capture_step12_logs(caplog),
        caplog.at_level(logging.ERROR, logger=step12.logger.name),
    ):
        with pytest.raises(step12.YearProcessingError) as error:
            step12.process_year(2024)

    assert processed == [raster_a, raster_b]
    assert any(
        "RASTER_READ_FAILED" in failure for failure in error.value.failures
    )
    assert "RASTER_READ_FAILED" in caplog.text
    assert not (output_dir / "global_2024.parquet").exists()
    assert not (output_dir / "_tmp_2024").exists()


@pytest.mark.parametrize(
    "failure_kind", ["invalid_geometry", "bounds_transform"]
)
def test_process_year_logs_invalid_raster_metadata_only_as_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    failure_kind: str,
) -> None:
    """Check process year logs invalid raster metadata only as error."""
    input_dir = tmp_path / "sync" / "step4_clean"
    masked_dir = tmp_path / "masked"
    output_dir = tmp_path / "output"
    input_dir.mkdir(parents=True)
    pd.DataFrame(
        [build_point_row("id-1")], columns=step12.POINT_COLUMNS
    ).to_parquet(input_dir / "global_2024.parquet")
    raster_path = masked_dir / "2024" / "a.tif"
    write_test_raster(raster_path, masked_raster_data())
    monkeypatch.setattr(step12, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step12, "MASKED_TIF_DIR", masked_dir)
    monkeypatch.setattr(step12, "OUTPUT_DIR", output_dir)

    if failure_kind == "invalid_geometry":
        real_open = rasterio.open

        class InvalidGeometryDataset:
            def __init__(self, dataset: object) -> None:
                self._dataset = dataset
                self.transform = Affine(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

            def __enter__(self) -> InvalidGeometryDataset:
                self._dataset.__enter__()
                return self

            def __exit__(
                self, exc_type: object, exc: object, traceback: object
            ) -> object:
                return self._dataset.__exit__(exc_type, exc, traceback)

            def __getattr__(self, name: str) -> object:
                return getattr(self._dataset, name)

        monkeypatch.setattr(
            step12.rasterio,
            "open",
            lambda *args, **kwargs: InvalidGeometryDataset(
                real_open(*args, **kwargs)
            ),
        )
    else:
        monkeypatch.setattr(
            step12,
            "raster_wgs84_bounds",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                WarpOperationError("simulated bounds failure")
            ),
        )

    with (
        capture_step12_logs(caplog),
        caplog.at_level(
            logging.WARNING,
            logger=step12.logger.name,
        ),
        pytest.raises(step12.YearProcessingError) as error,
    ):
        step12.process_year(2024)

    assert any(
        "INVALID_RASTER_METADATA" in failure
        for failure in error.value.failures
    )
    error_messages = [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.ERROR
    ]
    warning_messages = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
    ]
    assert any(
        "INVALID_RASTER_METADATA" in message for message in error_messages
    )
    assert not any(
        message.startswith("Skipping ") for message in warning_messages
    )


def test_process_year_cleanup_failure_is_a_year_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Check process year cleanup failure is a year failure."""
    input_dir = tmp_path / "sync" / "step4_clean"
    masked_dir = tmp_path / "masked"
    output_dir = tmp_path / "output"
    input_dir.mkdir(parents=True)
    pd.DataFrame(
        [build_point_row("id-1")], columns=step12.POINT_COLUMNS
    ).to_parquet(input_dir / "global_2024.parquet")
    raster_path = masked_dir / "2024" / "a.tif"
    raster_path.parent.mkdir(parents=True)
    raster_path.touch()
    monkeypatch.setattr(step12, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step12, "MASKED_TIF_DIR", masked_dir)
    monkeypatch.setattr(step12, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(
        step12,
        "extract_raster_points",
        lambda *_args, **_kwargs: step12.empty_output_frame(),
    )
    monkeypatch.setattr(
        step12,
        "cleanup_year_artifacts",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            OSError("cleanup denied")
        ),
    )

    with (
        capture_step12_logs(caplog),
        caplog.at_level(logging.ERROR, logger=step12.logger.name),
    ):
        with pytest.raises(step12.YearProcessingError) as error:
            step12.process_year(2024)

    assert any("CLEANUP_FAILED" in failure for failure in error.value.failures)
    assert "CLEANUP_FAILED" in caplog.text
    assert not (output_dir / "global_2024.parquet").exists()


def test_process_year_cleanup_failure_removes_published_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Check process year cleanup failure removes published output."""
    input_dir = tmp_path / "sync" / "step4_clean"
    masked_dir = tmp_path / "masked"
    output_dir = tmp_path / "output"
    input_dir.mkdir(parents=True)
    pd.DataFrame(
        [build_point_row("id-1")], columns=step12.POINT_COLUMNS
    ).to_parquet(input_dir / "global_2024.parquet")
    raster_path = masked_dir / "2024" / "a.tif"
    raster_path.parent.mkdir(parents=True)
    raster_path.touch()
    monkeypatch.setattr(step12, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step12, "MASKED_TIF_DIR", masked_dir)
    monkeypatch.setattr(step12, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(
        step12,
        "extract_raster_points",
        lambda *_args, **_kwargs: pd.DataFrame(
            [build_row("id-1")],
            columns=step12.OUTPUT_COLUMNS,
        ),
    )
    monkeypatch.setattr(
        step12,
        "cleanup_year_artifacts",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            OSError("cleanup denied")
        ),
    )

    with (
        capture_step12_logs(caplog),
        caplog.at_level(logging.ERROR, logger=step12.logger.name),
    ):
        with pytest.raises(step12.YearProcessingError) as error:
            step12.process_year(2024)

    assert any("CLEANUP_FAILED" in failure for failure in error.value.failures)
    assert "CLEANUP_FAILED" in caplog.text
    assert not (output_dir / "global_2024.parquet").exists()


def test_process_year_preserves_failures_when_cleanup_output_retraction_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Check cleanup preserves failures when retraction fails."""
    input_dir = tmp_path / "sync" / "step4_clean"
    masked_dir = tmp_path / "masked"
    output_dir = tmp_path / "output"
    input_dir.mkdir(parents=True)
    pd.DataFrame(
        [build_point_row("id-1")], columns=step12.POINT_COLUMNS
    ).to_parquet(input_dir / "global_2024.parquet")
    raster_path = masked_dir / "2024" / "a.tif"
    raster_path.parent.mkdir(parents=True)
    raster_path.touch()
    output_path = output_dir / "global_2024.parquet"
    monkeypatch.setattr(step12, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step12, "MASKED_TIF_DIR", masked_dir)
    monkeypatch.setattr(step12, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(
        step12,
        "extract_raster_points",
        lambda raster_path, *_args, **_kwargs: (_ for _ in ()).throw(
            step12.RasterProcessingError(
                raster_path, "RASTER_READ_FAILED", "broken"
            )
        ),
    )
    monkeypatch.setattr(
        step12,
        "cleanup_year_artifacts",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            OSError("cleanup denied")
        ),
    )
    real_unlink = Path.unlink

    def fail_output_retraction(
        path: Path, *args: object, **kwargs: object
    ) -> None:
        if path == output_path:
            raise OSError("retraction denied")
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_output_retraction)

    with (
        capture_step12_logs(caplog),
        caplog.at_level(logging.ERROR, logger=step12.logger.name),
    ):
        with pytest.raises(step12.YearProcessingError) as error:
            step12.process_year(2024)

    assert [failure.split()[0] for failure in error.value.failures] == [
        "RASTER_READ_FAILED",
        "CLEANUP_FAILED",
        "OUTPUT_REMOVAL_FAILED",
    ]
    assert "CLEANUP_FAILED" in caplog.text
    assert "OUTPUT_REMOVAL_FAILED" in caplog.text


def test_main_continues_all_years_and_raises_failed_year_summary(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    """Check main continues all years and raises failed year summary."""
    processed: list[int] = []
    monkeypatch.setattr(step12, "YEARS", (2024, 2023, 2021, 2022))
    monkeypatch.setattr(step12, "LOG_FILE", tmp_path / "step12.log")
    monkeypatch.setattr(
        step12, "configure_file_logging", lambda *_args, **_kwargs: None
    )

    def fake_process_year(year: int) -> dict[str, int | str]:
        processed.append(year)
        if year in (2022, 2023):
            raise step12.YearProcessingError(
                year,
                [f"RASTER_READ_FAILED raster=broken-{year}.tif"],
            )
        status = "no_valid_rows" if year == 2024 else "success"
        final_rows = 0 if year == 2024 else 1
        return {
            "status": status,
            "raster_count": 1,
            "no_result_rasters": int(year == 2024),
            "part_rows": final_rows,
            "final_rows": final_rows,
        }

    monkeypatch.setattr(step12, "process_year", fake_process_year)

    with (
        capture_step12_logs(caplog),
        caplog.at_level(
            logging.INFO,
            logger=step12.logger.name,
        ),
        pytest.raises(RuntimeError, match="failed years: 2022, 2023"),
    ):
        step12.main()

    assert processed == [2024, 2023, 2021, 2022]
    assert "YEAR_FAILED year=2022" in caplog.text
    assert "YEAR_FAILED year=2023" in caplog.text
    assert (
        "STEP12_SUMMARY successful_years=[2021] no_result_years=[2024] "
        "failed_years=[2022, 2023]"
    ) in caplog.text


def test_main_exits_normally_for_success_and_no_valid_rows(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    """Check main exits normally for success and no valid rows."""
    monkeypatch.setattr(step12, "YEARS", (2023, 2024))
    monkeypatch.setattr(step12, "LOG_FILE", tmp_path / "step12.log")
    monkeypatch.setattr(
        step12, "configure_file_logging", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        step12,
        "process_year",
        lambda year: {
            "status": "success" if year == 2023 else "no_valid_rows",
            "raster_count": 1,
            "no_result_rasters": int(year == 2024),
            "part_rows": int(year == 2023),
            "final_rows": int(year == 2023),
        },
    )

    with (
        capture_step12_logs(caplog),
        caplog.at_level(
            logging.INFO,
            logger=step12.logger.name,
        ),
    ):
        step12.main()

    assert (
        "STEP12_SUMMARY successful_years=[2023] "
        "no_result_years=[2024] failed_years=[]"
    ) in caplog.text
