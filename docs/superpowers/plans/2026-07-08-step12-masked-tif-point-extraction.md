# Step12 Masked TIFF Point Extraction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `datapreparation/step12_extract.py` so it extracts sample-point AEF embeddings and LULC classes from Step11 masked 65-band TIFFs, writes yearly parquet output, and validates against the old Step7 AEF values.

**Architecture:** Migrate the old `step11_extract_from_AEF_LULC.py` point-extraction logic to a new independent Step12 module. Replace AEF VRT/candidate-parquet/process-pool behavior with sorted masked TIFF iteration, direct parts-directory writes, directory-level part reads, and a final parquet containing normalized `A00-A63` plus raw `LULC`.

**Tech Stack:** Python 3.12, pandas, NumPy, PyArrow parquet, Rasterio, pytest, Ruff, Conda environment `mapping2`.

---

## File Structure

- Create `datapreparation/step12_extract.py`
  - Owns all Step12 configuration, point input reading, masked TIFF discovery, raster metadata checks, bbox filtering, windowed point extraction, part writing, finalization, logging, and `main()`.
  - Does not import from `datapreparation/step11_extract.py`.
- Create `tests/test_step12_extract.py`
  - Migrates focused coverage from `tests/test_step11_extract_from_AEF.py` and adapts it to masked 65-band TIFFs plus `LULC`.
- Delete `datapreparation/step11_extract_from_AEF_LULC.py`
  - The old entry point is intentionally removed; there is no compatibility wrapper.
- Modify `validate_step11.py`
  - Only during final acceptance, change exactly two file path constants:
    - `STEP11_PATH`
    - `STEP7_PATH`
  - Do not modify any other line in this file.

## Task 1: Step12 Tests

**Files:**
- Create: `tests/test_step12_extract.py`
- Reference: `tests/test_step11_extract_from_AEF.py`
- Reference: `docs/superpowers/specs/2026-07-08-step12-masked-tif-point-extraction-design.md`

- [ ] **Step 1: Create the Step12 test module with helpers and import target**

Create `tests/test_step12_extract.py` with imports that target the new module:

```python
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import rasterio
from affine import Affine
from rasterio.transform import from_origin


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datapreparation import step12_extract as step12  # noqa: E402


@contextmanager
def capture_step12_logs(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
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
    band_value: int | float | None = 7,
    lulc_value: int | float | None = 2,
) -> dict[str, object]:
    row = build_point_row(row_id, year=year, lat=lat, lon=lon)
    row.update({band_column: band_value for band_column in step12.BAND_COLUMNS})
    row[step12.LULC_COLUMN] = lulc_value
    return row


def normalized_dequantized(raw_values: list[int | float]) -> np.ndarray:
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
    nodata: int | float | None = None,
    dtype: str | None = None,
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


def masked_raster_data(
    *,
    width: int = 2,
    height: int = 2,
    band_value: int = 7,
    lulc_value: int = 2,
) -> np.ndarray:
    data = np.full((65, height, width), band_value, dtype=np.int8)
    data[64, :, :] = lulc_value
    return data
```

- [ ] **Step 2: Add tests for constants, paths, logging, and input schema**

Add:

```python
def test_constants_and_path_helpers_use_configured_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(step12, "INPUT_DIR", tmp_path / "sync" / "step7_after_GEE")
    monkeypatch.setattr(step12, "MASKED_TIF_DIR", tmp_path / "LargeImages" / "masked")
    monkeypatch.setattr(step12, "OUTPUT_DIR", tmp_path / "sync" / "step12_extract")

    assert step12.YEARS == (2024,)
    assert step12.MASKED_TIF_DIR == tmp_path / "LargeImages" / "masked"
    assert step12.year_paths(2024) == {
        "input_path": tmp_path / "sync" / "step7_after_GEE" / "global_2024.parquet",
        "output_path": tmp_path / "sync" / "step12_extract" / "global_2024.parquet",
        "tmp_dir": tmp_path / "sync" / "step12_extract" / "_tmp_2024",
        "parts_dir": tmp_path / "sync" / "step12_extract" / "_tmp_2024" / "parts",
    }
    assert step12.BAND_COLUMNS[0] == "A00"
    assert step12.BAND_COLUMNS[-1] == "A63"
    assert len(step12.BAND_COLUMNS) == 64
    assert step12.LULC_COLUMN == "LULC"
    assert step12.OUTPUT_COLUMNS == step12.POINT_COLUMNS + step12.BAND_COLUMNS + (
        step12.LULC_COLUMN,
    )


def test_configure_file_logging_adds_single_root_file_handler(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "step12.log"
    root_logger = logging.getLogger()
    old_handlers = list(root_logger.handlers)
    try:
        for handler in old_handlers:
            root_logger.removeHandler(handler)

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
    finally:
        for handler in list(root_logger.handlers):
            handler.close()
            root_logger.removeHandler(handler)
        for handler in old_handlers:
            root_logger.addHandler(handler)


def test_read_year_points_reads_only_required_point_columns(tmp_path: Path) -> None:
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


def test_read_year_points_reports_missing_required_columns(tmp_path: Path) -> None:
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
```

- [ ] **Step 3: Add tests for masked TIFF discovery and metadata checks**

Add:

```python
def test_find_year_masked_tifs_returns_sorted_tifs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    masked_dir = tmp_path / "LargeImages" / "masked"
    for path in (
        masked_dir / "2024" / "30N" / "b.tif",
        masked_dir / "2024" / "30N" / "a.tif",
        masked_dir / "2024" / "30N" / "ignore.tiff",
        masked_dir / "2023" / "30N" / "old.tif",
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(step12, "MASKED_TIF_DIR", masked_dir)

    assert step12.find_year_masked_tifs(2024) == [
        masked_dir / "2024" / "30N" / "a.tif",
        masked_dir / "2024" / "30N" / "b.tif",
    ]


def test_checked_raster_wgs84_bounds_requires_65_bands(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    raster_path = tmp_path / "bad_count.tif"
    write_test_raster(
        raster_path,
        np.zeros((64, 2, 2), dtype=np.int8),
        nodata=step12.AEF_NODATA,
    )

    with rasterio.open(raster_path) as dataset:
        with capture_step12_logs(caplog), caplog.at_level(
            logging.WARNING,
            logger=step12.logger.name,
        ):
            result = step12.checked_raster_wgs84_bounds(dataset)

    assert result is None
    assert "expected 65 bands" in caplog.text


def test_checked_raster_wgs84_bounds_requires_crs(tmp_path: Path) -> None:
    raster_path = tmp_path / "missing_crs.tif"
    write_test_raster(
        raster_path,
        masked_raster_data(),
        crs=None,
        nodata=step12.AEF_NODATA,
    )

    with rasterio.open(raster_path) as dataset:
        assert step12.checked_raster_wgs84_bounds(dataset) is None
```

- [ ] **Step 4: Add tests for helpers and finalization**

Add:

```python
def test_empty_output_frame_includes_lulc_column() -> None:
    result = step12.empty_output_frame()

    assert result.empty
    assert result.columns.tolist() == list(step12.OUTPUT_COLUMNS)
    assert str(result[step12.LULC_COLUMN].dtype) == "Int16"


def test_drop_all_empty_band_rows_keeps_partial_missing_rows_and_lulc() -> None:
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
    raw_band_values = {band_column: 1 for band_column in step12.BAND_COLUMNS}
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


def test_finalize_year_reads_parts_directory_deduplicates_normalizes_and_removes_tmp(
    tmp_path: Path,
) -> None:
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
    assert result == {"part_rows": 3, "final_rows": 2}
    assert output[step12.ID_COLUMN].tolist() == ["duplicate", "present"]
    assert output[step12.LULC_COLUMN].tolist() == [2, 11]
    np.testing.assert_allclose(
        output.loc[0, list(step12.BAND_COLUMNS)].to_numpy(dtype="float64"),
        normalized_dequantized([11] * len(step12.BAND_COLUMNS)),
    )
    assert not tmp_dir.exists()


def test_finalize_year_writes_empty_output_when_no_parts(tmp_path: Path) -> None:
    tmp_dir = tmp_path / "_tmp_2024"
    parts_dir = tmp_dir / "parts"
    parts_dir.mkdir(parents=True)
    output_path = tmp_path / "nested" / "global_2024.parquet"

    result = step12.finalize_year(tmp_dir, parts_dir, 2024, output_path)

    output = pd.read_parquet(output_path)
    assert result == {"part_rows": 0, "final_rows": 0}
    assert output.empty
    assert output.columns.tolist() == list(step12.OUTPUT_COLUMNS)
    assert not tmp_dir.exists()
```

- [ ] **Step 5: Add tests for extraction and process_year**

Add:

```python
def test_extract_raster_points_extracts_65_bands_and_drops_aef_and_lulc_nodata(
    tmp_path: Path,
) -> None:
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


def test_extract_raster_points_reprojects_wgs84_points_to_raster_crs(
    tmp_path: Path,
) -> None:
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


def test_write_part_writes_to_parts_directory(tmp_path: Path) -> None:
    parts_dir = tmp_path / "parts"
    part_df = pd.DataFrame([build_row("id-1")], columns=step12.OUTPUT_COLUMNS)

    part_path = step12.write_part(part_df, parts_dir, 3)

    assert part_path == parts_dir / "part_000003.parquet"
    output = pd.read_parquet(part_path)
    assert output[step12.ID_COLUMN].tolist() == ["id-1"]


def test_process_year_writes_parts_finalizes_and_removes_tmp(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "sync" / "step7_after_GEE"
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

    def fake_extract_raster_points(raster_path: Path, points: pd.DataFrame) -> pd.DataFrame:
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

    monkeypatch.setattr(step12, "extract_raster_points", fake_extract_raster_points)

    result = step12.process_year(2024)

    output = pd.read_parquet(output_dir / "global_2024.parquet")
    assert result == {
        "skipped": False,
        "raster_count": 2,
        "skipped_rasters": 0,
        "part_rows": 3,
        "final_rows": 2,
    }
    assert output[step12.ID_COLUMN].tolist() == ["id-1", "id-2"]
    assert output[step12.LULC_COLUMN].tolist() == [2, 11]
    assert not (output_dir / "_tmp_2024").exists()


def test_process_year_warns_and_skips_missing_yearly_points(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    output_dir = tmp_path / "step12"
    stale_tmp_dir = output_dir / "_tmp_2024"
    stale_tmp_dir.mkdir(parents=True)
    (stale_tmp_dir / "part_000000.parquet").touch()
    monkeypatch.setattr(step12, "INPUT_DIR", tmp_path / "missing_input")
    monkeypatch.setattr(step12, "MASKED_TIF_DIR", tmp_path / "masked")
    monkeypatch.setattr(step12, "OUTPUT_DIR", output_dir)

    with capture_step12_logs(caplog), caplog.at_level(logging.WARNING, logger=step12.logger.name):
        result = step12.process_year(2024)

    assert result["skipped"] is True
    assert "Missing yearly point input" in caplog.text
    assert not stale_tmp_dir.exists()


def test_process_year_warns_and_skips_missing_masked_tifs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    pd.DataFrame([build_point_row("id-1")], columns=step12.POINT_COLUMNS).to_parquet(
        input_dir / "global_2024.parquet",
    )
    monkeypatch.setattr(step12, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step12, "MASKED_TIF_DIR", tmp_path / "missing_masked")
    monkeypatch.setattr(step12, "OUTPUT_DIR", tmp_path / "output")

    with capture_step12_logs(caplog), caplog.at_level(logging.WARNING, logger=step12.logger.name):
        result = step12.process_year(2024)

    assert result["skipped"] is True
    assert "No masked TIFF files found" in caplog.text
```

- [ ] **Step 6: Run focused tests and verify RED**

Run:

```bash
conda run -n mapping2 pytest tests/test_step12_extract.py -q
```

Expected: FAIL during collection with `ImportError` or `ModuleNotFoundError` because `datapreparation.step12_extract` does not exist yet.

- [ ] **Step 7: Commit the failing tests**

Run:

```bash
git add tests/test_step12_extract.py
git commit -m "test: define step12 masked tif extraction behavior"
```

## Task 2: Step12 Module Implementation

**Files:**
- Create: `datapreparation/step12_extract.py`
- Delete: `datapreparation/step11_extract_from_AEF_LULC.py`
- Test: `tests/test_step12_extract.py`
- Reference: `datapreparation/step11_extract_from_AEF_LULC.py`

- [ ] **Step 1: Create `datapreparation/step12_extract.py` with header, imports, constants, and data classes**

Use the old module as the source for common behavior, but remove VRT rewriting, candidate parquet, multiprocessing, and XML imports. The file must begin with this Chinese comment block and top-level configuration:

```python
"""
用途：
  从 Step11 生成的 masked 65 波段 GeoTIFF 中为年度样点抽取 64 个 AEF 波段和 LULC 类别。
核心流程：
  1. 按 YEARS 逐年处理；每年读取 sync/step7_after_GEE/global_<year>.parquet 的样点坐标。
  2. 按路径排序迭代 LargeImages/masked/<year>/**/*.tif，用每个 tif 的 WGS84 bbox 粗筛候选样点。
  3. 将候选样点重投影到 tif CRS，按 bounds 和像元行列号再次过滤后，用最小包围窗口批量读取 65 个波段。
  4. 任一 AEF 波段为 AEF_NODATA 或 LULC 为 LULC_NODATA 的样点会被移除；每个 tif 的有效结果写入临时 part parquet。
  5. 所有 tif 完成后一次性读取 parts 目录，按 id 保留首条记录，将 AEF 波段反量化并 L2 归一化，保留原始 LULC 类别，写出年度 parquet 并删除临时目录。
参考文档：
  AEF README：https://source.coop/tge-labs/aef/README.md；
  Step11 masked GeoTIFF：LargeImages/masked/<year>/**/*.tif；
  设计文档：docs/superpowers/specs/2026-07-08-step12-masked-tif-point-extraction-design.md。
输入目录与命名：
  sync/step7_after_GEE/global_<year>.parquet；
  LargeImages/masked/<year>/**/*.tif。
输出目录与命名：
  sync/step12_extract/global_<year>.parquet；
  sync/step12_extract/_tmp_<year>/parts/part_<raster_index>.parquet。
可配置参数：
  YEARS、INPUT_DIR、MASKED_TIF_DIR、OUTPUT_DIR、LOG_FILE、AEF_NODATA、LULC_NODATA、AEF_DEQUANTIZATION_SCALE、RASTER_WGS84_BOUNDS_BUFFER 及输入输出字段常量。
重要说明：
  1. 年度结果按 OUTPUT_COLUMNS 固定字段顺序写出；有输入 tif 但没有有效 part 时写出显式字段类型的空 parquet。
  2. masked tif 必须包含 65 个波段、CRS 和有效几何元数据；不满足条件或抽取失败的 tif 会记录 warning 并跳过。
  3. 栅格抽取通过最小包围窗口一次读入覆盖区域，再按像元行列号索引点值，不做插值。
  4. 临时 part 保存 raw AEF 整数值和 raw LULC 类别；最终年度 parquet 保存归一化后的 AEF 值和未归一化的 LULC 类别。
  5. 模块导入时配置 stderr 日志；直接运行 main() 时额外向 LOG_FILE 追加文件日志。
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.warp import transform as transform_coordinates
from rasterio.warp import transform_bounds


# 项目根目录；用于拼接默认输入输出路径。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 需要处理的年份；默认处理 2024 年数据。
YEARS = (2024,)
# 年度样点输入目录。
INPUT_DIR = PROJECT_ROOT / "sync" / "step7_after_GEE"
# Step11 masked 65 波段 GeoTIFF 根目录，格式为 <year>/**/*.tif。
MASKED_TIF_DIR = Path("LargeImages/masked")
# Step12 年度 parquet 输出目录。
OUTPUT_DIR = PROJECT_ROOT / "sync" / "step12_extract"
# Step12 日志文件路径；直接运行脚本时追加写入。
LOG_FILE = OUTPUT_DIR / "step12.log"

# 输入输出字段契约。
ID_COLUMN = "id"
YEAR_COLUMN = "year"
LAT_COLUMN = "decimalLatitude"
LON_COLUMN = "decimalLongitude"
POINT_COLUMNS = (ID_COLUMN, YEAR_COLUMN, LAT_COLUMN, LON_COLUMN)
BAND_COLUMNS = tuple(f"A{i:02d}" for i in range(64))
LULC_COLUMN = "LULC"
OUTPUT_COLUMNS = POINT_COLUMNS + BAND_COLUMNS + (LULC_COLUMN,)

# AEF masked tif 中的 nodata 值。
AEF_NODATA = -128
# LULC masked tif 中的 nodata 值。
LULC_NODATA = -128
# AEF 原始整数波段值反量化使用的缩放常数。
AEF_DEQUANTIZATION_SCALE = 127.5
# WGS84 bbox 粗筛缓冲（度）；最终是否入栅格仍由栅格 CRS 判断。
RASTER_WGS84_BOUNDS_BUFFER = 1e-9


LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
logging.basicConfig(
    level=logging.INFO,
    format=LOG_FORMAT,
    datefmt=LOG_DATE_FORMAT,
    force=True,
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RasterExtractionResult:
    """单个 masked tif 抽取任务的最小返回状态。"""

    raster_index: int
    raster_path: Path
    part_path: Path
    rows: int
```

- [ ] **Step 2: Add path, logging, input, and empty-frame helpers**

Implement:

```python
def configure_file_logging(log_file: Path) -> None:
    """为当前脚本添加一个追加写入的文件日志 handler。"""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    resolved_log_file = log_file.resolve()
    root_logger = logging.getLogger()
    for handler in root_logger.handlers:
        if not isinstance(handler, logging.FileHandler):
            continue
        if Path(handler.baseFilename).resolve() == resolved_log_file:
            return

    file_handler = logging.FileHandler(resolved_log_file, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root_logger.addHandler(file_handler)
    logger.info("Logging to file: %s", resolved_log_file)


def year_paths(year: int) -> dict[str, Path]:
    """返回指定年份的 Step12 输入、输出和临时路径。"""
    tmp_dir = OUTPUT_DIR / f"_tmp_{year}"
    return {
        "input_path": INPUT_DIR / f"global_{year}.parquet",
        "output_path": OUTPUT_DIR / f"global_{year}.parquet",
        "tmp_dir": tmp_dir,
        "parts_dir": tmp_dir / "parts",
    }


def find_year_masked_tifs(year: int) -> list[Path]:
    """返回指定年份 masked GeoTIFF，按路径排序。"""
    year_dir = MASKED_TIF_DIR / str(year)
    if not year_dir.is_dir():
        return []
    return sorted(year_dir.rglob("*.tif"))


def read_year_points(input_path: Path, year: int) -> pd.DataFrame:
    """读取指定年份样点，并只保留点位字段。"""
    schema_columns = set(pq.read_schema(input_path).names)
    missing_columns = set(POINT_COLUMNS) - schema_columns
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Year point input for year={year} has missing columns: {missing}")
    points = pd.read_parquet(input_path, columns=list(POINT_COLUMNS))
    return points.loc[:, POINT_COLUMNS].copy()


def empty_output_frame() -> pd.DataFrame:
    """返回符合 Step12 输出字段契约的空表。"""
    columns = {
        ID_COLUMN: pd.Series(dtype="string"),
        YEAR_COLUMN: pd.Series(dtype="int64"),
        LAT_COLUMN: pd.Series(dtype="float64"),
        LON_COLUMN: pd.Series(dtype="float64"),
    }
    columns.update({band_column: pd.Series(dtype="float64") for band_column in BAND_COLUMNS})
    columns[LULC_COLUMN] = pd.Series(dtype="Int16")
    return pd.DataFrame(columns, columns=OUTPUT_COLUMNS)
```

- [ ] **Step 3: Add finalization helpers that preserve LULC**

Implement:

```python
def drop_all_empty_band_rows(df: pd.DataFrame) -> pd.DataFrame:
    """移除所有 AEF 波段均缺失的记录，并保持输出字段顺序。"""
    has_any_band_value = df.loc[:, BAND_COLUMNS].notna().any(axis=1)
    return df.loc[has_any_band_value, OUTPUT_COLUMNS].copy()


def prepare_aef_embeddings(df: pd.DataFrame) -> pd.DataFrame:
    """将 AEF 原始整数波段值反量化并按行 L2 归一化，保留 LULC 类别。"""
    raw_values = df.loc[:, BAND_COLUMNS].astype("float64")
    dequantized_values = ((raw_values / AEF_DEQUANTIZATION_SCALE) ** 2) * np.sign(raw_values)
    value_array = dequantized_values.to_numpy(dtype="float64")
    norms = np.linalg.norm(value_array, axis=1, keepdims=True)
    valid_norms = pd.Series(
        np.isfinite(norms[:, 0]) & (norms[:, 0] > 0),
        index=df.index,
    )
    valid_norm_array = valid_norms.to_numpy()

    normalized_values = pd.DataFrame(
        value_array[valid_norm_array] / norms[valid_norm_array],
        columns=BAND_COLUMNS,
        index=df.index[valid_norm_array],
    )
    result = pd.concat(
        [
            df.loc[valid_norms, POINT_COLUMNS].copy(),
            normalized_values,
            df.loc[valid_norms, [LULC_COLUMN]].copy(),
        ],
        axis=1,
    )
    return result.loc[:, OUTPUT_COLUMNS].reset_index(drop=True)


def read_part_files(parts_dir: Path) -> pd.DataFrame:
    """一次性读取年度 parts 目录；目录为空时返回空表。"""
    if not parts_dir.is_dir() or not any(parts_dir.glob("*.parquet")):
        return empty_output_frame()
    return pd.read_parquet(parts_dir).loc[:, OUTPUT_COLUMNS]


def write_part_file(part_df: pd.DataFrame, part_path: Path) -> Path:
    """将单个栅格抽取结果写入固定路径的临时 part parquet。"""
    part_path.parent.mkdir(parents=True, exist_ok=True)
    part_df.loc[:, OUTPUT_COLUMNS].to_parquet(part_path, index=False)
    return part_path


def write_part(part_df: pd.DataFrame, parts_dir: Path, part_index: int) -> Path:
    """将单个栅格抽取结果写入年度 parts 目录。"""
    return write_part_file(part_df, parts_dir / f"part_{part_index:06d}.parquet")
```

- [ ] **Step 4: Add raster bounds and candidate filtering helpers**

Implement:

```python
def wgs84_candidate_mask(
    points: pd.DataFrame,
    lon_min: float,
    lat_min: float,
    lon_max: float,
    lat_max: float,
    buffer: float = RASTER_WGS84_BOUNDS_BUFFER,
) -> pd.Series:
    """返回栅格 WGS84 bbox 的粗筛样点掩膜。"""
    lon_min -= buffer
    lon_max += buffer
    lat_min -= buffer
    lat_max += buffer

    latitudes = points[LAT_COLUMN]
    longitudes = points[LON_COLUMN]
    return (
        (latitudes >= lat_min)
        & (latitudes <= lat_max)
        & (longitudes >= lon_min)
        & (longitudes <= lon_max)
    )


def raster_wgs84_bounds(dataset: rasterio.io.DatasetReader) -> tuple[float, float, float, float]:
    """返回栅格 WGS84 bbox，顺序为 lon_min、lat_min、lon_max、lat_max。"""
    bounds = dataset.bounds
    x_min = min(bounds.left, bounds.right)
    x_max = max(bounds.left, bounds.right)
    y_min = min(bounds.bottom, bounds.top)
    y_max = max(bounds.bottom, bounds.top)
    return transform_bounds(
        dataset.crs,
        "EPSG:4326",
        x_min,
        y_min,
        x_max,
        y_max,
        densify_pts=21,
    )


def raster_geometry_is_valid(dataset: rasterio.io.DatasetReader) -> bool:
    """检查栅格几何元数据是否足以进行点位像元抽取。"""
    bounds = dataset.bounds
    bounds_values = (bounds.left, bounds.right, bounds.bottom, bounds.top)
    if not all(np.isfinite(value) for value in bounds_values):
        logger.warning("Skipping %s: raster bounds contain non-finite values", dataset.name)
        return False

    x_min = min(bounds.left, bounds.right)
    x_max = max(bounds.left, bounds.right)
    y_min = min(bounds.bottom, bounds.top)
    y_max = max(bounds.bottom, bounds.top)
    if x_min >= x_max or y_min >= y_max:
        logger.warning("Skipping %s: raster bounds are invalid: %s", dataset.name, bounds)
        return False

    transform = dataset.transform
    determinant = (transform.a * transform.e) - (transform.b * transform.d)
    if not np.isfinite(determinant) or determinant == 0:
        logger.warning("Skipping %s: raster transform is invalid: %s", dataset.name, transform)
        return False

    return True


def checked_raster_wgs84_bounds(
    dataset: rasterio.io.DatasetReader,
) -> tuple[float, float, float, float] | None:
    """检查 masked tif 元数据，并返回可用栅格的 WGS84 bbox。"""
    if dataset.count != len(BAND_COLUMNS) + 1:
        logger.warning(
            "Skipping %s: expected 65 bands, found %s",
            dataset.name,
            dataset.count,
        )
        return None

    if dataset.crs is None:
        logger.warning("Skipping %s: raster CRS is missing", dataset.name)
        return None

    if not raster_geometry_is_valid(dataset):
        return None

    return raster_wgs84_bounds(dataset)
```

- [ ] **Step 5: Add windowed masked TIFF point extraction**

Implement:

```python
def extract_raster_points(raster_path: Path, points: pd.DataFrame) -> pd.DataFrame:
    """按样点从单个 masked tif 抽取 AEF 波段和 LULC。"""
    try:
        with rasterio.open(raster_path) as dataset:
            raster_bounds = checked_raster_wgs84_bounds(dataset)
            if raster_bounds is None:
                return empty_output_frame()

            lon_min, lat_min, lon_max, lat_max = raster_bounds
            candidate_mask = wgs84_candidate_mask(points, lon_min, lat_min, lon_max, lat_max)
            if not candidate_mask.any():
                return empty_output_frame()

            candidate_points = points.loc[candidate_mask].reset_index(drop=True)
            xs, ys = transform_coordinates(
                "EPSG:4326",
                dataset.crs,
                candidate_points[LON_COLUMN].to_numpy(),
                candidate_points[LAT_COLUMN].to_numpy(),
            )
            xs_array = np.asarray(xs)
            ys_array = np.asarray(ys)
            bounds = dataset.bounds
            x_min, x_max = sorted((bounds.left, bounds.right))
            y_min, y_max = sorted((bounds.bottom, bounds.top))
            in_bounds = (
                (xs_array >= x_min)
                & (xs_array <= x_max)
                & (ys_array >= y_min)
                & (ys_array <= y_max)
            )

            if not in_bounds.any():
                return empty_output_frame()

            candidate_points = candidate_points.loc[in_bounds].reset_index(drop=True)
            candidate_xs = xs_array[in_bounds]
            candidate_ys = ys_array[in_bounds]
            rows, cols = rasterio.transform.rowcol(
                dataset.transform,
                candidate_xs,
                candidate_ys,
                op=np.floor,
            )
            row_array = np.asarray(rows, dtype=int)
            col_array = np.asarray(cols, dtype=int)
            valid_pixels = (
                (row_array >= 0)
                & (row_array < dataset.height)
                & (col_array >= 0)
                & (col_array < dataset.width)
            )

            if not valid_pixels.any():
                return empty_output_frame()

            candidate_points = candidate_points.loc[valid_pixels].reset_index(drop=True)
            valid_rows = row_array[valid_pixels]
            valid_cols = col_array[valid_pixels]
            row_min, row_max = valid_rows.min(), valid_rows.max()
            col_min, col_max = valid_cols.min(), valid_cols.max()
            window = rasterio.windows.Window(
                col_off=col_min,
                row_off=row_min,
                width=col_max - col_min + 1,
                height=row_max - row_min + 1,
            )
            window_data = dataset.read(window=window)
            values = window_data[:, valid_rows - row_min, valid_cols - col_min].T
    except (RasterioIOError, ValueError, RuntimeError) as exc:
        logger.warning("Skipping %s: raster extraction failed: %s", raster_path, exc)
        return empty_output_frame()

    band_values = values[:, : len(BAND_COLUMNS)]
    lulc_values = values[:, len(BAND_COLUMNS)]
    valid_aef_mask = ~(band_values == AEF_NODATA).any(axis=1)
    valid_lulc_mask = lulc_values != LULC_NODATA
    valid_mask = valid_aef_mask & valid_lulc_mask
    if not valid_mask.any():
        return empty_output_frame()

    candidate_points = candidate_points.loc[valid_mask].reset_index(drop=True)
    band_values = band_values[valid_mask]
    lulc_values = lulc_values[valid_mask]
    band_df = pd.DataFrame(band_values, columns=BAND_COLUMNS)
    lulc_df = pd.DataFrame({LULC_COLUMN: lulc_values})
    result = pd.concat(
        [
            candidate_points.loc[:, POINT_COLUMNS].reset_index(drop=True),
            band_df.reset_index(drop=True),
            lulc_df.reset_index(drop=True),
        ],
        axis=1,
    )
    return result.loc[:, OUTPUT_COLUMNS]
```

- [ ] **Step 6: Add finalization, year processing, and main**

Implement:

```python
def finalize_year(
    tmp_dir: Path,
    parts_dir: Path,
    year: int,
    output_path: Path,
) -> dict[str, int]:
    """合并并清理指定年份的临时 part parquet，写出最终年度结果。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined = read_part_files(parts_dir)

    if combined.empty:
        logger.warning("No Step12 part files found for year=%s in %s", year, parts_dir)
        empty_output_frame().to_parquet(output_path, index=False)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return {"part_rows": 0, "final_rows": 0}

    part_rows = len(combined)
    final = (
        drop_all_empty_band_rows(combined)
        .drop_duplicates(subset=ID_COLUMN, keep="first")
        .loc[:, OUTPUT_COLUMNS]
        .reset_index(drop=True)
    )
    pre_normalization_rows = len(final)
    final = prepare_aef_embeddings(final)
    invalid_norm_rows = pre_normalization_rows - len(final)
    if invalid_norm_rows:
        logger.warning(
            "Dropped %s Step12 rows with non-normalizable embeddings for year=%s",
            invalid_norm_rows,
            year,
        )
    final.to_parquet(output_path, index=False)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    logger.info(
        "Finalized Step12 year=%s from part_rows=%s to final_rows=%s at %s",
        year,
        part_rows,
        len(final),
        output_path,
    )
    return {"part_rows": part_rows, "final_rows": len(final)}


def process_year(year: int) -> dict[str, int | bool]:
    """处理单个年份：查找 masked tif、写出 part，并合并为年度结果。"""
    paths = year_paths(year)
    tmp_dir = paths["tmp_dir"]
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    input_path = paths["input_path"]
    if not input_path.is_file():
        logger.warning("Missing yearly point input for year=%s at %s; skipping", year, input_path)
        return {
            "skipped": True,
            "raster_count": 0,
            "skipped_rasters": 0,
            "part_rows": 0,
            "final_rows": 0,
        }

    rasters = find_year_masked_tifs(year)
    if not rasters:
        logger.warning(
            "No masked TIFF files found for year=%s in %s; skipping",
            year,
            MASKED_TIF_DIR / str(year),
        )
        return {
            "skipped": True,
            "raster_count": 0,
            "skipped_rasters": 0,
            "part_rows": 0,
            "final_rows": 0,
        }

    parts_dir = paths["parts_dir"]
    parts_dir.mkdir(parents=True)
    points = read_year_points(input_path, year)
    logger.info(
        "Starting Step12 year=%s with point_rows=%s raster_count=%s",
        year,
        len(points),
        len(rasters),
    )

    skipped_rasters = 0
    for raster_index, raster_path in enumerate(rasters):
        try:
            part_df = extract_raster_points(raster_path, points)
            if part_df.empty:
                skipped_rasters += 1
                logger.warning(
                    "No Step12 rows extracted for year=%s raster=%s",
                    year,
                    raster_path,
                )
                continue

            part_path = write_part(part_df, parts_dir, raster_index)
        except Exception as exc:
            skipped_rasters += 1
            logger.warning(
                "Skipping raster after extraction error: %s; error=%s",
                raster_path,
                exc,
            )
            continue

        logger.info(
            "Wrote Step12 part for year=%s raster=%s rows=%s path=%s",
            year,
            raster_path,
            len(part_df),
            part_path,
        )

    finalize_result = finalize_year(tmp_dir, parts_dir, year, paths["output_path"])
    return {
        "skipped": False,
        "raster_count": len(rasters),
        "skipped_rasters": skipped_rasters,
        "part_rows": finalize_result["part_rows"],
        "final_rows": finalize_result["final_rows"],
    }


def main() -> None:
    """运行 Step12 masked tif 点位抽取入口。"""
    configure_file_logging(LOG_FILE)
    logger.info("Starting Step12 extraction for years=%s", YEARS)
    for year in YEARS:
        process_year(year)


if __name__ == "__main__":
    main()
```

- [ ] **Step 7: Delete the old Step11 point extraction module**

Run:

```bash
git rm datapreparation/step11_extract_from_AEF_LULC.py
```

- [ ] **Step 8: Run focused tests and fix failures**

Run:

```bash
conda run -n mapping2 pytest tests/test_step12_extract.py -q
```

Expected: PASS.

- [ ] **Step 9: Run Ruff on changed Python files and fix failures**

Run:

```bash
conda run -n mapping2 ruff check datapreparation/step12_extract.py tests/test_step12_extract.py
```

Expected: PASS.

- [ ] **Step 10: Python completion review**

Review `datapreparation/step12_extract.py` and `tests/test_step12_extract.py` against the Python skill checklist:

- imports are minimal and sorted by Ruff;
- top Chinese comment block matches actual behavior;
- configurable constants are uppercase and grouped near the top;
- no CLI args were added;
- no import from `step11_extract.py`;
- `LULC` is preserved and not normalized;
- empty output schema includes `LULC`;
- all tests use `conda run -n mapping2`.

- [ ] **Step 11: Commit implementation**

Run:

```bash
git add datapreparation/step12_extract.py tests/test_step12_extract.py
git add -u datapreparation/step11_extract_from_AEF_LULC.py
git commit -m "feat: add step12 masked tif point extraction"
```

## Task 3: Required Verification And Real Data Acceptance

**Files:**
- Modify: `validate_step11.py` exactly two path constant lines only
- Use: `datapreparation/step12_extract.py`
- Use generated data: `sync/step12_extract/global_2024.parquet`

- [ ] **Step 1: Run the required focused test suite**

Run:

```bash
conda run -n mapping2 pytest tests/test_step12_extract.py -q
```

Expected: PASS.

- [ ] **Step 2: Run required Ruff check**

Run:

```bash
conda run -n mapping2 ruff check datapreparation/step12_extract.py tests/test_step12_extract.py
```

Expected: PASS.

- [ ] **Step 3: Run Step12 on real data**

Run:

```bash
conda run -n mapping2 python datapreparation/step12_extract.py
```

Expected:

- command exits successfully;
- `sync/step12_extract/global_2024.parquet` exists;
- `sync/step12_extract/_tmp_2024` is deleted after finalization;
- logs report `final_rows > 0`.

- [ ] **Step 4: Inspect the real Step12 output schema and row count**

Run:

```bash
conda run -n mapping2 python -c "from pathlib import Path; import pandas as pd; path=Path('sync/step12_extract/global_2024.parquet'); df=pd.read_parquet(path); print(path, path.exists()); print(df.shape); print(df.columns[:5].tolist(), df.columns[-5:].tolist()); print(df['LULC'].value_counts(dropna=False).sort_index().to_dict())"
```

Expected:

- output path exists;
- columns include `id`, `year`, `decimalLatitude`, `decimalLongitude`, `A00-A63`, `LULC`;
- row count is greater than zero.

- [ ] **Step 5: Modify `validate_step11.py` only on the two input path lines**

Change only:

```python
STEP11_PATH = Path("sync/step12_extract/global_2024.parquet")
STEP7_PATH = Path("sync/step7_after_GEE/global_2024.parquet")
```

Do not modify the algorithm, threshold, output text, imports, constants other than these two paths, or any comparison logic.

- [ ] **Step 6: Prove only the two allowed validate paths changed**

Run:

```bash
git diff -- validate_step11.py
```

Expected: the diff contains only the two path constant lines.

- [ ] **Step 7: Run the validation script**

Run:

```bash
conda run -n mapping2 python validate_step11.py
```

Expected: output reports maximum row absolute difference at or below `1e-6`, and zero rows above threshold.

- [ ] **Step 8: Commit validation path update only if useful for reproducibility**

If the repository should retain validation against Step12, commit only the two path-line changes:

```bash
git add validate_step11.py
git commit -m "chore: point validation script at step12 output"
```

If the path update should not remain committed, leave it uncommitted and report that only two path lines changed for the acceptance run.

## Self-Review Checklist

- Spec coverage: Tasks cover module rename, old entry deletion, Step7 point input, masked TIFF iteration, 65-band extraction, `LULC`, parts directory, directory-level read, duplicate id handling, final parquet output, temp cleanup, skip behavior, no parallel processing, no `rasterio.sample()`, tests, real data run, and `validate_step11.py` acceptance.
- Placeholder scan: No task uses open-ended placeholders; every code step includes concrete snippets or commands.
- Type consistency: The plan consistently uses `step12`, `MASKED_TIF_DIR`, `LULC_COLUMN`, `OUTPUT_COLUMNS`, `parts_dir`, and `sync/step12_extract/global_2024.parquet`.
