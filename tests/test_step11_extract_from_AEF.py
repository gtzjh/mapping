from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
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


def normalized_dequantized(raw_values: list[int | float]) -> np.ndarray:
    values = np.asarray(raw_values, dtype="float64")
    dequantized_values = (
        (values / step11.AEF_DEQUANTIZATION_SCALE) ** 2
    ) * np.sign(values)
    norm = np.linalg.norm(dequantized_values)
    return dequantized_values / norm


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
    assert step11.MAX_RASTER_WORKERS == 2
    assert step11.AEF_DIR == Path("LargeImages/AEF/v1/annual")
    assert step11.year_paths(2024) == {
        "input_path": tmp_path / "sync" / "step4_clean" / "global_2024.parquet",
        "output_path": tmp_path / "sync" / "step11_extract_from_AEF" / "global_2024.parquet",
        "tmp_dir": tmp_path / "sync" / "step11_extract_from_AEF" / "_tmp_2024",
        "tmp_vrt_dir": tmp_path / "sync" / "step11_extract_from_AEF" / "_tmp_2024" / "vrt",
        "tmp_candidate_dir": (
            tmp_path / "sync" / "step11_extract_from_AEF" / "_tmp_2024" / "candidates"
        ),
    }
    assert step11.LOG_FILE == (
        tmp_path / "sync" / "step10_AEF_download" / "step11_extract_from_AEF.log"
    )
    assert step11.BAND_COLUMNS[0] == "A00"
    assert step11.BAND_COLUMNS[-1] == "A63"
    assert len(step11.BAND_COLUMNS) == 64
    assert step11.OUTPUT_COLUMNS == step11.POINT_COLUMNS + step11.BAND_COLUMNS


def test_module_logging_uses_basic_configured_logger() -> None:
    assert step11.logger.name == step11.__name__
    assert step11.logger.level == logging.NOTSET
    assert step11.logger.propagate is True
    assert step11.logger.handlers == []


def test_configure_file_logging_adds_single_root_file_handler(tmp_path) -> None:
    log_file = tmp_path / "logs" / "step11_extract_from_AEF.log"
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


def test_prepare_aef_embeddings_dequantizes_normalizes_and_preserves_input() -> None:
    raw_band_values = {band_column: 1 for band_column in step11.BAND_COLUMNS}
    raw_band_values.update({"A00": 127, "A01": -127, "A02": 0})
    raw = pd.DataFrame(
        [
            {
                **build_point_row("sample"),
                **raw_band_values,
            },
        ],
        columns=step11.OUTPUT_COLUMNS,
    )
    original = raw.copy(deep=True)

    result = step11.prepare_aef_embeddings(raw)

    expected = normalized_dequantized(
        [raw_band_values[band_column] for band_column in step11.BAND_COLUMNS],
    )
    assert result.columns.tolist() == list(step11.OUTPUT_COLUMNS)
    assert result[step11.ID_COLUMN].tolist() == ["sample"]
    np.testing.assert_allclose(
        result.loc[0, list(step11.BAND_COLUMNS)].to_numpy(dtype="float64"),
        expected,
    )
    assert np.isclose(
        np.linalg.norm(result.loc[0, list(step11.BAND_COLUMNS)].to_numpy(dtype="float64")),
        1.0,
    )
    assert raw.equals(original)


def test_prepare_aef_embeddings_drops_non_normalizable_rows() -> None:
    valid_raw = {band_column: 1 for band_column in step11.BAND_COLUMNS}
    zero_raw = {band_column: 0 for band_column in step11.BAND_COLUMNS}
    raw = pd.DataFrame(
        [
            {**build_point_row("valid"), **valid_raw},
            {**build_point_row("zero"), **zero_raw},
        ],
        columns=step11.OUTPUT_COLUMNS,
    )

    result = step11.prepare_aef_embeddings(raw)

    assert result[step11.ID_COLUMN].tolist() == ["valid"]
    valid_values = result.loc[0, list(step11.BAND_COLUMNS)].to_numpy(dtype="float64")
    assert np.isclose(np.linalg.norm(valid_values), 1.0)


def test_finalize_year_merges_parts_drops_empty_rows_and_deduplicates(tmp_path) -> None:
    tmp_dir = tmp_path / "_tmp_2024"
    tmp_dir.mkdir()
    output_path = tmp_path / "global_2024.parquet"

    first_duplicate = build_row("duplicate", band_value=11)
    second_duplicate = build_row("duplicate", band_value=22)
    empty_band_row = build_row("empty", band_value=None)

    pd.DataFrame(
        [first_duplicate, empty_band_row],
        columns=step11.OUTPUT_COLUMNS,
    ).to_parquet(tmp_dir / "part_000000.parquet")
    pd.DataFrame(
        [second_duplicate],
        columns=step11.OUTPUT_COLUMNS,
    ).to_parquet(tmp_dir / "part_000001.parquet")

    result = step11.finalize_year(tmp_dir, 2024, output_path)

    assert result == {"part_rows": 3, "final_rows": 1}
    output = pd.read_parquet(output_path)
    assert output.columns.tolist() == list(step11.OUTPUT_COLUMNS)
    assert output[step11.ID_COLUMN].tolist() == ["duplicate"]
    expected = normalized_dequantized([11] * len(step11.BAND_COLUMNS))
    np.testing.assert_allclose(
        output.loc[0, list(step11.BAND_COLUMNS)].to_numpy(dtype="float64"),
        expected,
    )
    assert not tmp_dir.exists()


def test_finalize_year_normalizes_after_deduplication(tmp_path) -> None:
    tmp_dir = tmp_path / "_tmp_2024"
    tmp_dir.mkdir()
    output_path = tmp_path / "global_2024.parquet"

    first_duplicate = build_row("duplicate", band_value=127)
    second_duplicate = build_row("duplicate", band_value=-127)
    mixed_row = build_row("mixed", band_value=1)
    mixed_row["A00"] = 127
    mixed_row["A01"] = -127
    mixed_row["A02"] = 0

    pd.DataFrame(
        [first_duplicate, second_duplicate, mixed_row],
        columns=step11.OUTPUT_COLUMNS,
    ).to_parquet(tmp_dir / "part_000000.parquet")

    result = step11.finalize_year(tmp_dir, 2024, output_path)

    assert result == {"part_rows": 3, "final_rows": 2}
    output = pd.read_parquet(output_path)
    assert output[step11.ID_COLUMN].tolist() == ["duplicate", "mixed"]
    duplicate = output.loc[output[step11.ID_COLUMN] == "duplicate"].iloc[0]
    mixed = output.loc[output[step11.ID_COLUMN] == "mixed"].iloc[0]
    np.testing.assert_allclose(
        duplicate.loc[list(step11.BAND_COLUMNS)].to_numpy(dtype="float64"),
        normalized_dequantized([127] * len(step11.BAND_COLUMNS)),
    )
    mixed_expected_raw = [mixed_row[band_column] for band_column in step11.BAND_COLUMNS]
    np.testing.assert_allclose(
        mixed.loc[list(step11.BAND_COLUMNS)].to_numpy(dtype="float64"),
        normalized_dequantized(mixed_expected_raw),
    )


def test_finalize_year_logs_invalid_norm_rows(
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    tmp_dir = tmp_path / "_tmp_2024"
    tmp_dir.mkdir()
    output_path = tmp_path / "global_2024.parquet"
    valid_row = build_row("valid", band_value=1)
    zero_row = build_row("zero", band_value=0)
    pd.DataFrame(
        [valid_row, zero_row],
        columns=step11.OUTPUT_COLUMNS,
    ).to_parquet(tmp_dir / "part_000000.parquet")

    with capture_step11_logs(caplog), caplog.at_level(logging.WARNING, logger=step11.logger.name):
        result = step11.finalize_year(tmp_dir, 2024, output_path)

    output = pd.read_parquet(output_path)
    assert result == {"part_rows": 2, "final_rows": 1}
    assert output[step11.ID_COLUMN].tolist() == ["valid"]
    assert "Dropped 1 Step11 AEF rows with non-normalizable embeddings" in caplog.text


def test_finalize_year_writes_empty_output_when_no_parts(tmp_path) -> None:
    tmp_dir = tmp_path / "_tmp_2024"
    tmp_dir.mkdir()
    output_path = tmp_path / "nested" / "global_2024.parquet"

    result = step11.finalize_year(tmp_dir, 2024, output_path)

    assert result == {"part_rows": 0, "final_rows": 0}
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


def test_run_raster_extraction_task_writes_fixed_part_and_keeps_candidate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    candidate_path = tmp_path / "candidates" / "candidate_000003.parquet"
    candidate_path.parent.mkdir()
    candidate_points = pd.DataFrame(
        [build_point_row("id-1")],
        columns=step11.POINT_COLUMNS,
    )
    candidate_points.to_parquet(candidate_path)
    part_path = tmp_path / "part_000003.parquet"
    extraction_path = tmp_path / "vrt" / "a.vrt"
    raster_path = tmp_path / "a.vrt"
    task = step11.RasterExtractionTask(
        raster_index=3,
        raster_path=raster_path,
        extraction_path=extraction_path,
        candidate_path=candidate_path,
        part_path=part_path,
    )

    def fake_extract_raster_points(raster_path: Path, points: pd.DataFrame) -> pd.DataFrame:
        assert raster_path == extraction_path
        assert points[step11.ID_COLUMN].tolist() == ["id-1"]
        return pd.DataFrame([build_row("id-1", band_value=9)], columns=step11.OUTPUT_COLUMNS)

    monkeypatch.setattr(step11, "extract_raster_points", fake_extract_raster_points)

    result = step11.run_raster_extraction_task(task)

    assert result == step11.RasterExtractionResult(
        raster_index=3,
        raster_path=raster_path,
        part_path=part_path,
        rows=1,
    )
    assert candidate_path.is_file()
    output = pd.read_parquet(part_path)
    assert output[step11.ID_COLUMN].tolist() == ["id-1"]
    assert output.loc[0, "A00"] == 9


def test_run_raster_extraction_task_writes_no_part_for_empty_result(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    candidate_path = tmp_path / "candidates" / "candidate_000004.parquet"
    candidate_path.parent.mkdir()
    pd.DataFrame([build_point_row("id-1")], columns=step11.POINT_COLUMNS).to_parquet(
        candidate_path,
    )
    part_path = tmp_path / "part_000004.parquet"
    task = step11.RasterExtractionTask(
        raster_index=4,
        raster_path=tmp_path / "a.vrt",
        extraction_path=tmp_path / "vrt" / "a.vrt",
        candidate_path=candidate_path,
        part_path=part_path,
    )

    monkeypatch.setattr(
        step11,
        "extract_raster_points",
        lambda raster_path, points: step11.empty_output_frame(),
    )

    result = step11.run_raster_extraction_task(task)

    assert result.rows == 0
    assert not part_path.exists()
    assert candidate_path.is_file()


def test_checked_raster_wgs84_bounds_returns_none_for_bad_band_count(
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    raster_path = tmp_path / "bad_band_count.tiff"
    data = np.zeros((1, 2, 2), dtype=np.int16)
    write_test_raster(raster_path, data)

    with rasterio.open(raster_path) as dataset:
        with capture_step11_logs(caplog), caplog.at_level(
            logging.WARNING,
            logger=step11.logger.name,
        ):
            result = step11.checked_raster_wgs84_bounds(dataset)

    assert result is None
    assert "expected 64 bands" in caplog.text


def test_checked_raster_wgs84_bounds_returns_valid_bounds(tmp_path) -> None:
    raster_path = tmp_path / "valid.tiff"
    data = np.zeros((64, 2, 2), dtype=np.int16)
    write_test_raster(raster_path, data)

    with rasterio.open(raster_path) as dataset:
        bounds = step11.checked_raster_wgs84_bounds(dataset)

    assert bounds == pytest.approx((0.0, 0.0, 2.0, 2.0))


def test_prepare_raster_extraction_task_writes_candidate_subset_with_stable_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    tmp_dir = tmp_path / "_tmp_2024"
    tmp_vrt_dir = tmp_dir / "vrt"
    tmp_candidate_dir = tmp_dir / "candidates"
    raster_path = tmp_path / "source" / "tile.vrt"
    extraction_path = tmp_vrt_dir / "tile.vrt"
    points = pd.DataFrame(
        [build_point_row("outside"), build_point_row("inside")],
        columns=step11.POINT_COLUMNS,
    )

    monkeypatch.setattr(step11, "write_local_source_vrt", lambda path, vrt_dir: extraction_path)
    monkeypatch.setattr(
        step11,
        "prefilter_raster_candidates",
        lambda path, point_df: point_df.loc[[1], step11.POINT_COLUMNS].copy(),
    )

    task = step11.prepare_raster_extraction_task(
        raster_path=raster_path,
        raster_index=3,
        points=points,
        tmp_dir=tmp_dir,
        tmp_vrt_dir=tmp_vrt_dir,
        tmp_candidate_dir=tmp_candidate_dir,
    )

    assert task == step11.RasterExtractionTask(
        raster_index=3,
        raster_path=raster_path,
        extraction_path=extraction_path,
        candidate_path=tmp_candidate_dir / "candidate_000003.parquet",
        part_path=tmp_dir / "part_000003.parquet",
    )
    candidate = pd.read_parquet(task.candidate_path)
    assert candidate.columns.tolist() == list(step11.POINT_COLUMNS)
    assert candidate[step11.ID_COLUMN].tolist() == ["inside"]


def test_prepare_raster_extraction_task_returns_none_for_empty_candidates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    tmp_dir = tmp_path / "_tmp_2024"
    tmp_vrt_dir = tmp_dir / "vrt"
    tmp_candidate_dir = tmp_dir / "candidates"
    raster_path = tmp_path / "source" / "tile.vrt"
    points = pd.DataFrame([build_point_row("outside")], columns=step11.POINT_COLUMNS)

    monkeypatch.setattr(
        step11,
        "write_local_source_vrt",
        lambda path, vrt_dir: tmp_vrt_dir / "tile.vrt",
    )
    monkeypatch.setattr(
        step11,
        "prefilter_raster_candidates",
        lambda path, point_df: point_df.iloc[0:0].loc[:, step11.POINT_COLUMNS].copy(),
    )

    task = step11.prepare_raster_extraction_task(
        raster_path=raster_path,
        raster_index=5,
        points=points,
        tmp_dir=tmp_dir,
        tmp_vrt_dir=tmp_vrt_dir,
        tmp_candidate_dir=tmp_candidate_dir,
    )

    assert task is None
    assert not (tmp_candidate_dir / "candidate_000005.parquet").exists()


def build_task(tmp_path: Path, index: int, name: str) -> step11.RasterExtractionTask:
    candidate_path = tmp_path / "candidates" / f"candidate_{index:06d}.parquet"
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([build_point_row(f"id-{index}")], columns=step11.POINT_COLUMNS).to_parquet(
        candidate_path,
    )
    return step11.RasterExtractionTask(
        raster_index=index,
        raster_path=tmp_path / f"{name}.vrt",
        extraction_path=tmp_path / "vrt" / f"{name}.vrt",
        candidate_path=candidate_path,
        part_path=tmp_path / f"part_{index:06d}.parquet",
    )


def test_run_raster_extraction_tasks_serial_cleans_candidates_and_reports_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    good_task = build_task(tmp_path, 0, "good")
    bad_task = build_task(tmp_path, 1, "bad")

    def fake_run(task: step11.RasterExtractionTask) -> step11.RasterExtractionResult:
        if task.raster_path.name == "bad.vrt":
            raise RuntimeError("bad worker")
        return step11.RasterExtractionResult(
            raster_index=task.raster_index,
            raster_path=task.raster_path,
            part_path=task.part_path,
            rows=7,
        )

    monkeypatch.setattr(step11, "MAX_RASTER_WORKERS", 1)
    monkeypatch.setattr(step11, "run_raster_extraction_task", fake_run)

    results = list(step11.run_raster_extraction_tasks([good_task, bad_task]))

    assert results[0] == (
        good_task,
        step11.RasterExtractionResult(
            raster_index=0,
            raster_path=good_task.raster_path,
            part_path=good_task.part_path,
            rows=7,
        ),
        None,
    )
    assert results[1][0] == bad_task
    assert results[1][1] is None
    assert isinstance(results[1][2], RuntimeError)
    assert not good_task.candidate_path.exists()
    assert not bad_task.candidate_path.exists()


def test_run_raster_extraction_tasks_uses_process_pool_and_cleans_candidates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    tasks = [build_task(tmp_path, 0, "a"), build_task(tmp_path, 1, "b")]
    executors: list[object] = []

    class FakeProcessPoolExecutor:
        def __init__(
            self,
            *,
            max_workers: int,
            max_tasks_per_child: int,
            mp_context,
        ) -> None:
            self.max_workers = max_workers
            self.max_tasks_per_child = max_tasks_per_child
            self.mp_context = mp_context
            self.submitted: list[step11.RasterExtractionTask] = []
            executors.append(self)

        def __enter__(self) -> "FakeProcessPoolExecutor":
            return self

        def __exit__(self, exc_type, exc, traceback) -> bool:
            return False

        def submit(self, fn, task: step11.RasterExtractionTask) -> Future:
            self.submitted.append(task)
            future: Future = Future()
            try:
                future.set_result(fn(task))
            except Exception as exc:
                future.set_exception(exc)
            return future

    def fake_run(task: step11.RasterExtractionTask) -> step11.RasterExtractionResult:
        return step11.RasterExtractionResult(
            raster_index=task.raster_index,
            raster_path=task.raster_path,
            part_path=task.part_path,
            rows=task.raster_index + 1,
        )

    monkeypatch.setattr(step11, "MAX_RASTER_WORKERS", 2)
    monkeypatch.setattr(step11, "ProcessPoolExecutor", FakeProcessPoolExecutor)
    monkeypatch.setattr(step11, "run_raster_extraction_task", fake_run)

    results = list(step11.run_raster_extraction_tasks(tasks))

    assert len(executors) == 1
    executor = executors[0]
    assert executor.max_workers == 2
    assert executor.max_tasks_per_child == 1
    assert executor.mp_context.get_start_method() == "spawn"
    assert executor.submitted == tasks
    assert sorted(result.rows for _, result, error in results if error is None) == [1, 2]
    assert all(error is None for _, _, error in results)
    assert not tasks[0].candidate_path.exists()
    assert not tasks[1].candidate_path.exists()


def test_run_raster_extraction_tasks_retries_unfinished_after_broken_pool(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    tasks = [build_task(tmp_path, 0, "a"), build_task(tmp_path, 1, "b")]

    class FakeProcessPoolExecutor:
        def __init__(
            self,
            *,
            max_workers: int,
            max_tasks_per_child: int,
            mp_context,
        ) -> None:
            self.submitted: list[step11.RasterExtractionTask] = []

        def __enter__(self) -> "FakeProcessPoolExecutor":
            return self

        def __exit__(self, exc_type, exc, traceback) -> bool:
            return False

        def submit(self, fn, task: step11.RasterExtractionTask) -> Future:
            self.submitted.append(task)
            future: Future = Future()
            if task.raster_index == 0:
                future.set_result(
                    step11.RasterExtractionResult(
                        raster_index=task.raster_index,
                        raster_path=task.raster_path,
                        part_path=task.part_path,
                        rows=1,
                    ),
                )
            else:
                future.set_exception(BrokenProcessPool("worker died"))
            return future

    fallback_calls: list[int] = []

    def fake_run(task: step11.RasterExtractionTask) -> step11.RasterExtractionResult:
        fallback_calls.append(task.raster_index)
        return step11.RasterExtractionResult(
            raster_index=task.raster_index,
            raster_path=task.raster_path,
            part_path=task.part_path,
            rows=10 + task.raster_index,
        )

    monkeypatch.setattr(step11, "MAX_RASTER_WORKERS", 2)
    monkeypatch.setattr(step11, "ProcessPoolExecutor", FakeProcessPoolExecutor)
    monkeypatch.setattr(step11, "run_raster_extraction_task", fake_run)
    monkeypatch.setattr(step11, "as_completed", lambda futures: list(futures))

    results = list(step11.run_raster_extraction_tasks(tasks))

    successful = {
        task.raster_index: result.rows
        for task, result, error in results
        if result is not None and error is None
    }
    assert successful == {0: 1, 1: 11}
    assert fallback_calls == [1]
    assert not tasks[0].candidate_path.exists()
    assert not tasks[1].candidate_path.exists()


def test_run_raster_extraction_tasks_does_not_retry_done_success_after_broken_pool(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    tasks = [build_task(tmp_path, 0, "a"), build_task(tmp_path, 1, "b")]
    ordered_futures: list[Future] = []

    class FakeProcessPoolExecutor:
        def __init__(
            self,
            *,
            max_workers: int,
            max_tasks_per_child: int,
            mp_context,
        ) -> None:
            self.submitted: list[step11.RasterExtractionTask] = []

        def __enter__(self) -> "FakeProcessPoolExecutor":
            return self

        def __exit__(self, exc_type, exc, traceback) -> bool:
            return False

        def submit(self, fn, task: step11.RasterExtractionTask) -> Future:
            self.submitted.append(task)
            future: Future = Future()
            if task.raster_index == 0:
                future.set_result(
                    step11.RasterExtractionResult(
                        raster_index=task.raster_index,
                        raster_path=task.raster_path,
                        part_path=task.part_path,
                        rows=1,
                    ),
                )
            else:
                future.set_exception(BrokenProcessPool("worker died"))
            ordered_futures.append(future)
            return future

    fallback_calls: list[int] = []

    def fake_run(task: step11.RasterExtractionTask) -> step11.RasterExtractionResult:
        fallback_calls.append(task.raster_index)
        return step11.RasterExtractionResult(
            raster_index=task.raster_index,
            raster_path=task.raster_path,
            part_path=task.part_path,
            rows=10 + task.raster_index,
        )

    monkeypatch.setattr(step11, "MAX_RASTER_WORKERS", 2)
    monkeypatch.setattr(step11, "ProcessPoolExecutor", FakeProcessPoolExecutor)
    monkeypatch.setattr(step11, "run_raster_extraction_task", fake_run)
    monkeypatch.setattr(
        step11,
        "as_completed",
        lambda futures: [ordered_futures[1], ordered_futures[0]],
    )

    results = list(step11.run_raster_extraction_tasks(tasks))

    successful = {
        task.raster_index: result.rows
        for task, result, error in results
        if result is not None and error is None
    }
    assert successful == {0: 1, 1: 11}
    assert fallback_calls == [1]
    assert not tasks[0].candidate_path.exists()
    assert not tasks[1].candidate_path.exists()


def test_run_raster_extraction_tasks_preserves_submitted_future_after_submit_break(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    tasks = [build_task(tmp_path, 0, "a"), build_task(tmp_path, 1, "b")]

    class FakeProcessPoolExecutor:
        def __init__(
            self,
            *,
            max_workers: int,
            max_tasks_per_child: int,
            mp_context,
        ) -> None:
            self.submitted: list[step11.RasterExtractionTask] = []

        def __enter__(self) -> "FakeProcessPoolExecutor":
            return self

        def __exit__(self, exc_type, exc, traceback) -> bool:
            return False

        def submit(self, fn, task: step11.RasterExtractionTask) -> Future:
            self.submitted.append(task)
            if task.raster_index == 1:
                raise BrokenProcessPool("submit failed")
            future: Future = Future()
            future.set_result(
                step11.RasterExtractionResult(
                    raster_index=task.raster_index,
                    raster_path=task.raster_path,
                    part_path=task.part_path,
                    rows=1,
                ),
            )
            return future

    fallback_calls: list[int] = []

    def fake_run(task: step11.RasterExtractionTask) -> step11.RasterExtractionResult:
        fallback_calls.append(task.raster_index)
        return step11.RasterExtractionResult(
            raster_index=task.raster_index,
            raster_path=task.raster_path,
            part_path=task.part_path,
            rows=10 + task.raster_index,
        )

    monkeypatch.setattr(step11, "MAX_RASTER_WORKERS", 2)
    monkeypatch.setattr(step11, "ProcessPoolExecutor", FakeProcessPoolExecutor)
    monkeypatch.setattr(step11, "run_raster_extraction_task", fake_run)

    results = list(step11.run_raster_extraction_tasks(tasks))

    successful = {
        task.raster_index: result.rows
        for task, result, error in results
        if result is not None and error is None
    }
    assert successful == {0: 1, 1: 11}
    assert fallback_calls == [1]
    assert not tasks[0].candidate_path.exists()
    assert not tasks[1].candidate_path.exists()


def test_run_raster_extraction_tasks_real_spawn_pool_reads_small_rasters(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(step11, "MAX_RASTER_WORKERS", 2)
    tasks: list[step11.RasterExtractionTask] = []

    for raster_index, band_value in enumerate((11, 22)):
        raster_path = tmp_path / f"raster_{raster_index}.tiff"
        data = np.full((64, 2, 2), band_value, dtype=np.int16)
        write_test_raster(raster_path, data)
        candidate_path = tmp_path / "candidates" / f"candidate_{raster_index:06d}.parquet"
        candidate_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [build_point_row(f"id-{raster_index}", lat=1.5, lon=0.5)],
            columns=step11.POINT_COLUMNS,
        ).to_parquet(candidate_path)
        tasks.append(
            step11.RasterExtractionTask(
                raster_index=raster_index,
                raster_path=raster_path,
                extraction_path=raster_path,
                candidate_path=candidate_path,
                part_path=tmp_path / f"part_{raster_index:06d}.parquet",
            ),
        )

    results = list(step11.run_raster_extraction_tasks(tasks))

    assert all(error is None for _, _, error in results)
    assert {task.raster_index: result.rows for task, result, _ in results} == {0: 1, 1: 1}
    for task, _, _ in results:
        output = pd.read_parquet(task.part_path)
        assert output[step11.ID_COLUMN].tolist() == [f"id-{task.raster_index}"]
        assert output.loc[0, "A00"] == (11 if task.raster_index == 0 else 22)
        assert not task.candidate_path.exists()


def test_read_year_points_reports_missing_required_columns(
    tmp_path,
) -> None:
    input_dir = tmp_path / "step4"
    input_dir.mkdir()
    input_path = input_dir / "global_2024.parquet"
    pd.DataFrame(
        [
            {
                step11.ID_COLUMN: "id-1",
                step11.YEAR_COLUMN: 2024,
                step11.LAT_COLUMN: 1.0,
            },
        ],
    ).to_parquet(input_path)

    with pytest.raises(
        ValueError,
        match="Year point input.*missing columns.*decimalLongitude",
    ):
        step11.read_year_points(input_path, 2024)


def test_process_year_warns_and_skips_missing_yearly_points(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    output_dir = tmp_path / "step11"
    stale_tmp_dir = output_dir / "_tmp_2024"
    stale_tmp_dir.mkdir(parents=True)
    (stale_tmp_dir / "part_000000.parquet").touch()

    monkeypatch.setattr(step11, "INPUT_DIR", tmp_path / "step4")
    monkeypatch.setattr(step11, "AEF_DIR", tmp_path / "AEF")
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)

    with capture_step11_logs(caplog), caplog.at_level(logging.WARNING, logger=step11.logger.name):
        result = step11.process_year(2024)

    assert result == {
        "skipped": True,
        "raster_count": 0,
        "skipped_rasters": 0,
        "part_rows": 0,
        "final_rows": 0,
    }
    assert "Missing yearly point input" in caplog.text
    assert not stale_tmp_dir.exists()


def test_process_year_direct_call_logs_with_module_logger(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    input_dir = tmp_path / "step4"
    output_dir = tmp_path / "step11"

    monkeypatch.setattr(step11, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step11, "AEF_DIR", tmp_path / "AEF")
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)

    with capture_step11_logs(caplog), caplog.at_level(logging.WARNING, logger=step11.logger.name):
        result = step11.process_year(2024)

    assert result["skipped"] is True
    assert "Missing yearly point input" in caplog.text


def test_process_year_warns_and_skips_missing_rasters(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    input_dir = tmp_path / "step4"
    input_dir.mkdir()
    pd.DataFrame([build_point_row("id-1")], columns=step11.POINT_COLUMNS).to_parquet(
        input_dir / "global_2024.parquet",
    )
    monkeypatch.setattr(step11, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step11, "AEF_DIR", tmp_path / "AEF")
    monkeypatch.setattr(step11, "OUTPUT_DIR", tmp_path / "step11")

    with capture_step11_logs(caplog), caplog.at_level(logging.WARNING, logger=step11.logger.name):
        result = step11.process_year(2024)

    assert result == {
        "skipped": True,
        "raster_count": 0,
        "skipped_rasters": 0,
        "part_rows": 0,
        "final_rows": 0,
    }
    assert "No AEF VRT files found" in caplog.text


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
    monkeypatch.setattr(step11, "MAX_RASTER_WORKERS", 1)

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

    def fake_prefilter_raster_candidates(
        extraction_path: Path,
        points: pd.DataFrame,
    ) -> pd.DataFrame:
        assert points.columns.tolist() == list(step11.POINT_COLUMNS)
        return points.copy()

    monkeypatch.setattr(step11, "write_local_source_vrt", fake_write_local_source_vrt)
    monkeypatch.setattr(step11, "prefilter_raster_candidates", fake_prefilter_raster_candidates)
    monkeypatch.setattr(step11, "extract_raster_points", fake_extract_raster_points)

    result = step11.process_year(2024)

    output = pd.read_parquet(output_dir / "global_2024.parquet")
    assert output[step11.ID_COLUMN].tolist() == ["id-1", "id-2"]
    np.testing.assert_allclose(
        output.loc[output[step11.ID_COLUMN] == "id-1", list(step11.BAND_COLUMNS)]
        .iloc[0]
        .to_numpy(dtype="float64"),
        normalized_dequantized([1] * len(step11.BAND_COLUMNS)),
    )
    assert extraction_paths == [
        output_dir / "_tmp_2024" / "vrt" / "a.vrt",
        output_dir / "_tmp_2024" / "vrt" / "b.vrt",
    ]
    assert result == {
        "skipped": False,
        "raster_count": 2,
        "skipped_rasters": 0,
        "part_rows": 3,
        "final_rows": 2,
    }
    assert not (output_dir / "_tmp_2024" / "candidates").exists()
    assert not (output_dir / "_tmp_2024").exists()


def test_process_year_skips_raster_without_prefilter_candidates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    input_dir = tmp_path / "step4"
    aef_dir = tmp_path / "AEF"
    output_dir = tmp_path / "step11"
    input_dir.mkdir()
    year_aef_dir = aef_dir / "2024"
    year_aef_dir.mkdir(parents=True)
    raster_path = year_aef_dir / "empty.vrt"
    raster_path.touch()
    pd.DataFrame([build_point_row("id-1")], columns=step11.POINT_COLUMNS).to_parquet(
        input_dir / "global_2024.parquet",
    )
    monkeypatch.setattr(step11, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(step11, "MAX_RASTER_WORKERS", 1)
    monkeypatch.setattr(step11, "write_local_source_vrt", lambda path, vrt_dir: vrt_dir / path.name)
    monkeypatch.setattr(
        step11,
        "prefilter_raster_candidates",
        lambda path, points: points.iloc[0:0].loc[:, step11.POINT_COLUMNS].copy(),
    )

    with capture_step11_logs(caplog), caplog.at_level(logging.WARNING, logger=step11.logger.name):
        result = step11.process_year(2024)

    output = pd.read_parquet(output_dir / "global_2024.parquet")
    assert result == {
        "skipped": False,
        "raster_count": 1,
        "skipped_rasters": 1,
        "part_rows": 0,
        "final_rows": 0,
    }
    assert output.empty
    assert "No Step11 AEF candidate rows" in caplog.text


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
    monkeypatch.setattr(step11, "MAX_RASTER_WORKERS", 1)

    def fake_extract_raster_points(raster_path: Path, points: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame([build_row("id-1")], columns=step11.OUTPUT_COLUMNS)

    def fail_finalize_year(tmp_dir: Path, year: int, output_path: Path) -> dict[str, int]:
        raise RuntimeError("final output failed")

    monkeypatch.setattr(step11, "write_local_source_vrt", lambda vrt_path, tmp_vrt_dir: vrt_path)
    monkeypatch.setattr(
        step11,
        "prefilter_raster_candidates",
        lambda path, points: points.copy(),
    )
    monkeypatch.setattr(step11, "extract_raster_points", fake_extract_raster_points)
    monkeypatch.setattr(step11, "finalize_year", fail_finalize_year)

    with pytest.raises(RuntimeError, match="final output failed"):
        step11.process_year(2024)

    assert (output_dir / "_tmp_2024").is_dir()
    assert (output_dir / "_tmp_2024" / "part_000000.parquet").is_file()


def test_wgs84_candidate_mask_uses_buffered_longitude_latitude_bounds() -> None:
    points = pd.DataFrame(
        [
            build_point_row("west-buffer", lat=0.0, lon=-0.5),
            build_point_row("inside", lat=0.0, lon=1.0),
            build_point_row("east-outside", lat=0.0, lon=4.0),
            build_point_row("north-buffer", lat=1.5, lon=1.0),
            build_point_row("north-outside", lat=2.0, lon=1.0),
        ],
        columns=step11.POINT_COLUMNS,
    )

    mask = step11.wgs84_candidate_mask(
        points,
        lon_min=0.0,
        lat_min=-1.0,
        lon_max=2.0,
        lat_max=1.0,
        buffer=0.5,
    )

    assert points.loc[mask, step11.ID_COLUMN].tolist() == [
        "west-buffer",
        "inside",
        "north-buffer",
    ]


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


def test_extract_raster_points_reads_pixel_values_and_drops_any_nodata_pixel(tmp_path) -> None:
    raster_path = tmp_path / "a.tiff"
    data = np.zeros((64, 2, 2), dtype=np.int16)
    for band_index in range(64):
        data[band_index, :, :] = band_index
    data[0, 0, 0] = step11.AEF_NODATA
    data[5, 0, 1] = 55
    write_test_raster(raster_path, data)
    points = pd.DataFrame(
        [
            build_point_row("nodata", lat=1.5, lon=0.5),
            build_point_row("inside", lat=1.5, lon=1.5),
            build_point_row("outside", lat=9.0, lon=9.0),
        ],
        columns=step11.POINT_COLUMNS,
    )

    result = step11.extract_raster_points(raster_path, points)

    assert result.columns.tolist() == list(step11.OUTPUT_COLUMNS)
    assert result[step11.ID_COLUMN].tolist() == ["inside"]
    assert not result.loc[:, step11.BAND_COLUMNS].isna().any().any()
    assert result.loc[0, "A05"] == 55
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

    with capture_step11_logs(caplog), caplog.at_level(logging.WARNING, logger=step11.logger.name):
        result = step11.extract_raster_points(raster_path, points)

    assert result.empty
    assert result.columns.tolist() == list(step11.OUTPUT_COLUMNS)
    assert "expected 64 bands" in caplog.text


def test_process_year_warns_and_skips_bad_raster_but_continues(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    input_dir = tmp_path / "step4"
    aef_dir = tmp_path / "AEF"
    output_dir = tmp_path / "step11"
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
    monkeypatch.setattr(step11, "MAX_RASTER_WORKERS", 1)

    def fake_extract_raster_points(raster_path: Path, points: pd.DataFrame) -> pd.DataFrame:
        if raster_path.name == bad_raster.name:
            raise RuntimeError("bad raster")
        return pd.DataFrame([build_row("id-1", band_value=5)], columns=step11.OUTPUT_COLUMNS)

    monkeypatch.setattr(
        step11,
        "write_local_source_vrt",
        lambda vrt_path, tmp_vrt_dir: tmp_vrt_dir / vrt_path.name,
    )
    monkeypatch.setattr(
        step11,
        "prefilter_raster_candidates",
        lambda path, points: points.copy(),
    )
    monkeypatch.setattr(step11, "extract_raster_points", fake_extract_raster_points)

    with capture_step11_logs(caplog), caplog.at_level(logging.WARNING, logger=step11.logger.name):
        result = step11.process_year(2024)

    output = pd.read_parquet(output_dir / "global_2024.parquet")
    assert result == {
        "skipped": False,
        "raster_count": 2,
        "skipped_rasters": 1,
        "part_rows": 1,
        "final_rows": 1,
    }
    np.testing.assert_allclose(
        output.loc[0, list(step11.BAND_COLUMNS)].to_numpy(dtype="float64"),
        normalized_dequantized([5] * len(step11.BAND_COLUMNS)),
    )
    assert "Skipping raster after extraction error" in caplog.text
