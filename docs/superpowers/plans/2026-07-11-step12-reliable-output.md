# Step12 Reliable Output Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Step12 distinguish legitimate no-result rasters from technical failures, clean every run, and publish only complete non-empty yearly parquet files atomically.

**Architecture:** Keep `extract_raster_points()` DataFrame-based: empty means a logged legitimate no-result condition, while technical problems raise a stage-labelled exception. `process_year()` collects raster failures, refuses yearly publication after any failure, and always cleans run artifacts; `main()` continues later years and raises one summary error at the end. Part and yearly parquet files are written to temporary paths and published with `os.replace()`.

**Tech Stack:** Python 3.12, pandas, NumPy, PyArrow, Rasterio, pytest, Ruff, local Conda environment `mapping2`.

## Global Constraints

- Follow `/home/junhong/mapping/AGENTS.md` and the Python skill.
- Run every Python check with `conda run -n mapping2` from `/home/junhong/mapping`.
- The authoritative point input is `sync/step4_clean/global_<year>.parquet`.
- Do not change the one-window extraction strategy or optimize memory use; production has at least 100 GB RAM.
- Do not add parallelism, resume state, manifests, locks, CLI arguments, or dependencies.
- Step11 and Step12 remain separately invoked, sequential stages.
- Do not change AEF dequantization, L2 normalization, LULC handling, output columns, or duplicate-id ordering.
- Keep the Step12 Chinese module header synchronized with actual behavior.
- Use test-driven development and commit after each independently passing task.

---

### Task 1: Align Input Contract And Exclude Temporary TIFFs

**Files:**
- Modify: `datapreparation/step12_extract.py:1-51,119-125`
- Modify: `tests/test_step12_extract.py:116-139,204-223,567-766`

**Interfaces:**
- Consumes: existing constants `PROJECT_ROOT`, `INPUT_DIR`, `MASKED_TIF_DIR`.
- Produces: `find_year_masked_tifs(year: int) -> list[Path]`, returning sorted formal TIFFs only and logging `IGNORED_TEMP_TIF` for every `*.tmp.tif`.

- [ ] **Step 1: Update the path test and add a failing temporary-TIFF discovery test**

Replace the path test setup and expected input path with `step4_clean`, including this direct assertion:

```python
def test_constants_and_path_helpers_use_configured_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    assert step12.INPUT_DIR == step12.PROJECT_ROOT / "sync" / "step4_clean"
    monkeypatch.setattr(step12, "INPUT_DIR", tmp_path / "sync" / "step4_clean")
    monkeypatch.setattr(step12, "MASKED_TIF_DIR", tmp_path / "LargeImages" / "masked")
    monkeypatch.setattr(step12, "OUTPUT_DIR", tmp_path / "sync" / "step12_extract")

    assert step12.year_paths(2024)["input_path"] == (
        tmp_path / "sync" / "step4_clean" / "global_2024.parquet"
    )
```

Keep the existing assertions for `YEARS`, output paths, band names, `LULC`, and `OUTPUT_COLUMNS`. Change every remaining test fixture directory named `step7_after_GEE` to `step4_clean`.

Replace the TIFF discovery test with:

```python
def test_find_year_masked_tifs_returns_formal_tifs_and_logs_ignored_temporary_tifs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    masked_dir = tmp_path / "LargeImages" / "masked"
    formal_a = masked_dir / "2024" / "30N" / "a.tif"
    formal_b = masked_dir / "2024" / "30N" / "b.tif"
    temporary = masked_dir / "2024" / "30N" / "b.tmp.tif"
    for path in (formal_b, formal_a, temporary):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(step12, "MASKED_TIF_DIR", masked_dir)

    with capture_step12_logs(caplog), caplog.at_level(
        logging.WARNING,
        logger=step12.logger.name,
    ):
        result = step12.find_year_masked_tifs(2024)

    assert result == [formal_a, formal_b]
    assert "IGNORED_TEMP_TIF" in caplog.text
    assert str(temporary) in caplog.text
```

- [ ] **Step 2: Run the two tests and verify the discovery test fails**

```bash
conda run -n mapping2 pytest \
  tests/test_step12_extract.py::test_constants_and_path_helpers_use_configured_paths \
  tests/test_step12_extract.py::test_find_year_masked_tifs_returns_formal_tifs_and_logs_ignored_temporary_tifs \
  -q
```

Expected: the default-path assertion passes; discovery fails because the current code returns `b.tmp.tif` and emits no `IGNORED_TEMP_TIF` warning.

- [ ] **Step 3: Implement formal TIFF filtering and update the Chinese header**

Replace `find_year_masked_tifs()` with:

```python
def find_year_masked_tifs(year: int) -> list[Path]:
    """返回指定年份正式 masked TIFF，忽略并记录 Step11 临时 TIFF。"""
    year_dir = MASKED_TIF_DIR / str(year)
    if not year_dir.is_dir():
        return []

    formal_paths: list[Path] = []
    for raster_path in sorted(year_dir.rglob("*.tif")):
        if raster_path.name.endswith(".tmp.tif"):
            logger.warning("IGNORED_TEMP_TIF year=%s raster=%s", year, raster_path)
            continue
        formal_paths.append(raster_path)
    return formal_paths
```

Change the header's workflow input from `sync/step_clean` to `sync/step4_clean` and state that
`*.tmp.tif` files are ignored. Do not describe the later failure/publication behavior until Task 5,
so the header remains accurate after every intermediate commit.

- [ ] **Step 4: Run focused and complete Step12 tests**

```bash
conda run -n mapping2 pytest \
  tests/test_step12_extract.py::test_constants_and_path_helpers_use_configured_paths \
  tests/test_step12_extract.py::test_find_year_masked_tifs_returns_formal_tifs_and_logs_ignored_temporary_tifs \
  -q
conda run -n mapping2 pytest tests/test_step12_extract.py -q
```

Expected: both focused tests and the complete Step12 suite pass.

- [ ] **Step 5: Commit**

```bash
git add datapreparation/step12_extract.py tests/test_step12_extract.py
git commit -m "fix: align step12 inputs and ignore temporary rasters"
```

---

### Task 2: Separate No-Result Conditions From Raster Failures

**Files:**
- Modify: `datapreparation/step12_extract.py:225-382`
- Modify: `tests/test_step12_extract.py:225-555`

**Interfaces:**
- Produces: `RasterProcessingError(raster_path: Path, reason: str, detail: str)` with attributes `raster_path`, `reason`, and `detail`.
- Produces: `extract_raster_points(raster_path: Path, points: pd.DataFrame, *, year: int | None = None) -> pd.DataFrame`.
- Contract: empty DataFrame only for a logged no-result reason; technical failures raise `RasterProcessingError`.

- [ ] **Step 1: Add failing no-result logging tests**

Add tests for all four extraction exits. The bbox and nodata cases use real test rasters:

```python
def test_extract_raster_points_logs_no_bbox_candidates(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    raster_path = tmp_path / "masked.tif"
    write_test_raster(raster_path, masked_raster_data())
    points = pd.DataFrame(
        [build_point_row("outside", lat=20.0, lon=20.0)],
        columns=step12.POINT_COLUMNS,
    )

    with capture_step12_logs(caplog), caplog.at_level(logging.WARNING, logger=step12.logger.name):
        result = step12.extract_raster_points(raster_path, points, year=2024)

    assert result.empty
    assert "NO_BBOX_CANDIDATES" in caplog.text
    assert "year=2024" in caplog.text
    assert str(raster_path) in caplog.text


def test_extract_raster_points_logs_all_nodata(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    raster_path = tmp_path / "masked.tif"
    data = np.full((65, 2, 2), step12.AEF_NODATA, dtype=np.int8)
    write_test_raster(raster_path, data, nodata=step12.AEF_NODATA)
    points = pd.DataFrame(
        [build_point_row("nodata", lat=1.5, lon=0.5)],
        columns=step12.POINT_COLUMNS,
    )

    with capture_step12_logs(caplog), caplog.at_level(logging.WARNING, logger=step12.logger.name):
        result = step12.extract_raster_points(raster_path, points, year=2024)

    assert result.empty
    assert "ALL_NODATA" in caplog.text
```

Use monkeypatches for the two geometric exits:

```python
def test_extract_raster_points_logs_no_in_bounds_points(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    raster_path = tmp_path / "masked.tif"
    write_test_raster(raster_path, masked_raster_data())
    points = pd.DataFrame([build_point_row("id-1")], columns=step12.POINT_COLUMNS)
    monkeypatch.setattr(
        step12,
        "transform_coordinates",
        lambda source_crs, target_crs, xs, ys: ([100.0], [100.0]),
    )

    with capture_step12_logs(caplog), caplog.at_level(logging.WARNING, logger=step12.logger.name):
        result = step12.extract_raster_points(raster_path, points, year=2024)

    assert result.empty
    assert "NO_IN_BOUNDS_POINTS" in caplog.text


def test_extract_raster_points_logs_no_valid_pixels(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    raster_path = tmp_path / "masked.tif"
    write_test_raster(raster_path, masked_raster_data())
    points = pd.DataFrame([build_point_row("id-1")], columns=step12.POINT_COLUMNS)
    monkeypatch.setattr(step12.rasterio.transform, "rowcol", lambda *args, **kwargs: ([99], [99]))

    with capture_step12_logs(caplog), caplog.at_level(logging.WARNING, logger=step12.logger.name):
        result = step12.extract_raster_points(raster_path, points, year=2024)

    assert result.empty
    assert "NO_VALID_PIXELS" in caplog.text
```

- [ ] **Step 2: Add failing technical-error tests**

Replace invalid metadata tests that expect `None` and add open/transform/read failures:

```python
def test_checked_raster_wgs84_bounds_raises_for_invalid_metadata(tmp_path: Path) -> None:
    raster_path = tmp_path / "bad_count.tif"
    write_test_raster(raster_path, np.zeros((64, 2, 2), dtype=np.int8))

    with rasterio.open(raster_path) as dataset:
        with pytest.raises(step12.RasterProcessingError) as error:
            step12.checked_raster_wgs84_bounds(dataset)

    assert error.value.reason == "INVALID_RASTER_METADATA"


def test_checked_raster_wgs84_bounds_raises_for_missing_crs(tmp_path: Path) -> None:
    raster_path = tmp_path / "missing_crs.tif"
    write_test_raster(raster_path, masked_raster_data(), crs=None)

    with rasterio.open(raster_path) as dataset:
        with pytest.raises(step12.RasterProcessingError) as error:
            step12.checked_raster_wgs84_bounds(dataset)

    assert error.value.reason == "INVALID_RASTER_METADATA"


def test_extract_raster_points_raises_for_open_failure(tmp_path: Path) -> None:
    raster_path = tmp_path / "corrupt.tif"
    raster_path.write_bytes(b"not a tif")
    points = pd.DataFrame([build_point_row("id-1")], columns=step12.POINT_COLUMNS)

    with pytest.raises(step12.RasterProcessingError) as error:
        step12.extract_raster_points(raster_path, points, year=2024)

    assert error.value.reason == "RASTER_OPEN_FAILED"


def test_extract_raster_points_raises_for_coordinate_transform_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    raster_path = tmp_path / "masked.tif"
    write_test_raster(raster_path, masked_raster_data())
    points = pd.DataFrame([build_point_row("id-1")], columns=step12.POINT_COLUMNS)

    def fail_transform(*args: object, **kwargs: object) -> tuple[list[float], list[float]]:
        raise RuntimeError("projection unavailable")

    monkeypatch.setattr(step12, "transform_coordinates", fail_transform)
    with pytest.raises(step12.RasterProcessingError) as error:
        step12.extract_raster_points(raster_path, points, year=2024)

    assert error.value.reason == "COORDINATE_TRANSFORM_FAILED"
```

Add this `RASTER_READ_FAILED` test:

```python
def test_extract_raster_points_raises_for_raster_read_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    raster_path = tmp_path / "masked.tif"
    write_test_raster(raster_path, masked_raster_data())
    points = pd.DataFrame([build_point_row("id-1")], columns=step12.POINT_COLUMNS)
    real_open = rasterio.open

    class FailingReadDataset:
        def __init__(self, dataset: object) -> None:
            self._dataset = dataset

        def __enter__(self) -> FailingReadDataset:
            self._dataset.__enter__()
            return self

        def __exit__(self, exc_type: object, exc: object, traceback: object) -> object:
            return self._dataset.__exit__(exc_type, exc, traceback)

        def __getattr__(self, name: str) -> object:
            return getattr(self._dataset, name)

        def read(self, *args: object, **kwargs: object) -> np.ndarray:
            raise RasterioIOError("simulated read failure")

    monkeypatch.setattr(
        step12.rasterio,
        "open",
        lambda *args, **kwargs: FailingReadDataset(real_open(*args, **kwargs)),
    )

    with pytest.raises(step12.RasterProcessingError) as error:
        step12.extract_raster_points(raster_path, points, year=2024)

    assert error.value.reason == "RASTER_READ_FAILED"
```

- [ ] **Step 3: Run new tests and confirm the old empty-frame contract fails**

```bash
conda run -n mapping2 pytest tests/test_step12_extract.py -k \
  "no_bbox_candidates or all_nodata or no_in_bounds_points or no_valid_pixels or invalid_metadata or open_failure or coordinate_transform_failure or raster_read_failure" \
  -q
```

Expected: missing reason logs and missing `RasterProcessingError` cause failures.

- [ ] **Step 4: Add exception and no-result helpers**

Add after logger initialization:

```python
class RasterProcessingError(RuntimeError):
    """带栅格路径和处理阶段原因码的技术失败。"""

    def __init__(self, raster_path: Path, reason: str, detail: str) -> None:
        self.raster_path = raster_path
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason} raster={raster_path} detail={detail}")


def log_no_raster_rows(reason: str, raster_path: Path, year: int | None) -> pd.DataFrame:
    """记录正常无结果原因并返回固定 schema 空表。"""
    logger.warning(
        "%s year=%s raster=%s",
        reason,
        year if year is not None else "unknown",
        raster_path,
    )
    return empty_output_frame()
```

- [ ] **Step 5: Make metadata validation raise**

Replace `checked_raster_wgs84_bounds()` with:

```python
def checked_raster_wgs84_bounds(
    dataset: rasterio.io.DatasetReader,
) -> tuple[float, float, float, float]:
    """校验 masked TIFF 元数据并返回 WGS84 bbox。"""
    raster_path = Path(dataset.name)
    if dataset.count != 65:
        raise RasterProcessingError(
            raster_path,
            "INVALID_RASTER_METADATA",
            f"expected 65 bands, found {dataset.count}",
        )
    if dataset.crs is None:
        raise RasterProcessingError(raster_path, "INVALID_RASTER_METADATA", "missing CRS")
    if not raster_geometry_is_valid(dataset):
        raise RasterProcessingError(raster_path, "INVALID_RASTER_METADATA", "invalid geometry")
    try:
        return raster_wgs84_bounds(dataset)
    except (ValueError, RuntimeError) as exc:
        raise RasterProcessingError(
            raster_path,
            "INVALID_RASTER_METADATA",
            f"bounds transform failed: {exc}",
        ) from exc
```

- [ ] **Step 6: Refactor extraction branches**

Replace the complete function with:

```python
def extract_raster_points(
    raster_path: Path,
    points: pd.DataFrame,
    *,
    year: int | None = None,
) -> pd.DataFrame:
    """按样点抽取 AEF 和 LULC；正常无结果返回空表，技术失败抛异常。"""
    try:
        dataset_context = rasterio.open(raster_path)
    except (RasterioIOError, ValueError, RuntimeError) as exc:
        raise RasterProcessingError(raster_path, "RASTER_OPEN_FAILED", str(exc)) from exc

    with dataset_context as dataset:
        raster_bounds = checked_raster_wgs84_bounds(dataset)
        candidate_mask = wgs84_candidate_mask(points, *raster_bounds)
        if not candidate_mask.any():
            return log_no_raster_rows("NO_BBOX_CANDIDATES", raster_path, year)

        candidate_points = points.loc[candidate_mask, POINT_COLUMNS].reset_index(drop=True)
        try:
            xs, ys = transform_coordinates(
                "EPSG:4326",
                dataset.crs,
                candidate_points[LON_COLUMN].to_numpy(),
                candidate_points[LAT_COLUMN].to_numpy(),
            )
        except (ValueError, RuntimeError) as exc:
            raise RasterProcessingError(
                raster_path,
                "COORDINATE_TRANSFORM_FAILED",
                str(exc),
            ) from exc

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
            return log_no_raster_rows("NO_IN_BOUNDS_POINTS", raster_path, year)

        candidate_points = candidate_points.loc[in_bounds].reset_index(drop=True)
        candidate_xs = xs_array[in_bounds]
        candidate_ys = ys_array[in_bounds]
        try:
            rows, cols = rasterio.transform.rowcol(
                dataset.transform,
                candidate_xs,
                candidate_ys,
                op=np.floor,
            )
        except (ValueError, RuntimeError) as exc:
            raise RasterProcessingError(
                raster_path,
                "COORDINATE_TRANSFORM_FAILED",
                f"pixel index conversion failed: {exc}",
            ) from exc

        row_array = np.asarray(rows, dtype=int)
        col_array = np.asarray(cols, dtype=int)
        valid_pixels = (
            (row_array >= 0)
            & (row_array < dataset.height)
            & (col_array >= 0)
            & (col_array < dataset.width)
        )
        if not valid_pixels.any():
            return log_no_raster_rows("NO_VALID_PIXELS", raster_path, year)

        candidate_points = candidate_points.loc[valid_pixels].reset_index(drop=True)
        valid_rows = row_array[valid_pixels]
        valid_cols = col_array[valid_pixels]
        row_min, row_max = valid_rows.min(), valid_rows.max()
        col_min, col_max = valid_cols.min(), valid_cols.max()
        window = Window(
            col_off=col_min,
            row_off=row_min,
            width=col_max - col_min + 1,
            height=row_max - row_min + 1,
        )
        try:
            window_data = dataset.read(window=window)
        except (RasterioIOError, ValueError, RuntimeError) as exc:
            raise RasterProcessingError(raster_path, "RASTER_READ_FAILED", str(exc)) from exc
        extracted_values = window_data[:, valid_rows - row_min, valid_cols - col_min].T

    aef_values = extracted_values[:, : len(BAND_COLUMNS)]
    lulc_values = extracted_values[:, len(BAND_COLUMNS)]
    valid_data = ~((aef_values == AEF_NODATA).any(axis=1) | (lulc_values == LULC_NODATA))
    if not valid_data.any():
        return log_no_raster_rows("ALL_NODATA", raster_path, year)

    candidate_points = candidate_points.loc[valid_data].reset_index(drop=True)
    band_df = pd.DataFrame(aef_values[valid_data], columns=BAND_COLUMNS)
    lulc_df = pd.DataFrame({LULC_COLUMN: lulc_values[valid_data]})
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

- [ ] **Step 7: Run extraction tests and Ruff**

Before running checks, update the Chinese header to distinguish logged normal no-result rasters
from technical raster exceptions. Keep its description of yearly publication aligned with the
still-current `process_year()` behavior until Task 4.

```bash
conda run -n mapping2 pytest tests/test_step12_extract.py -k \
  "checked_raster or extract_raster_points" \
  -q
conda run -n mapping2 pytest tests/test_step12_extract.py -q
conda run -n mapping2 ruff check datapreparation/step12_extract.py tests/test_step12_extract.py
```

Expected: all selected and full Step12 tests pass; Ruff reports `All checks passed!`.

- [ ] **Step 8: Commit**

```bash
git add datapreparation/step12_extract.py tests/test_step12_extract.py
git commit -m "fix: distinguish step12 no-result rasters from failures"
```

---

### Task 3: Add Atomic Part And Yearly Publication

**Files:**
- Modify: `datapreparation/step12_extract.py:27-38,193-198,385-430`
- Modify: `tests/test_step12_extract.py:311-420,556-565,623-680`

**Interfaces:**
- Produces: `temporary_part_path(part_path: Path) -> Path`.
- Produces: `temporary_output_path(output_path: Path) -> Path`.
- Produces: `validate_year_output(path: Path) -> int`, returning a positive row count.
- Changes: `finalize_year(...) -> dict[str, int | str]` with `status`, `part_rows`, and `final_rows`.

- [ ] **Step 1: Add failing atomic part coverage**

Keep the successful `write_part` test and add:

```python
def test_write_part_removes_partial_temporary_file_on_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    parts_dir = tmp_path / "parts"
    part_df = pd.DataFrame([build_row("id-1")], columns=step12.OUTPUT_COLUMNS)
    part_path = parts_dir / "part_000003.parquet"
    temporary_path = step12.temporary_part_path(part_path)

    def fail_to_parquet(self: pd.DataFrame, path: Path, **kwargs: object) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(b"partial parquet")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_to_parquet)

    with pytest.raises(OSError, match="disk full"):
        step12.write_part(part_df, parts_dir, 3)

    assert not temporary_path.exists()
    assert not part_path.exists()
```

- [ ] **Step 2: Replace empty-final coverage and add zero-normalization coverage**

```python
def test_finalize_year_returns_no_valid_rows_without_writing_empty_output(
    tmp_path: Path,
) -> None:
    tmp_dir = tmp_path / "_tmp_2024"
    parts_dir = tmp_dir / "parts"
    parts_dir.mkdir(parents=True)
    output_path = tmp_path / "global_2024.parquet"

    result = step12.finalize_year(tmp_dir, parts_dir, 2024, output_path)

    assert result == {"status": "no_valid_rows", "part_rows": 0, "final_rows": 0}
    assert not output_path.exists()
    assert not step12.temporary_output_path(output_path).exists()
    assert not tmp_dir.exists()


def test_finalize_year_does_not_publish_when_no_embedding_can_be_normalized(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    tmp_dir = tmp_path / "_tmp_2024"
    parts_dir = tmp_dir / "parts"
    parts_dir.mkdir(parents=True)
    output_path = tmp_path / "global_2024.parquet"
    pd.DataFrame(
        [build_row("zero", band_value=0, lulc_value=2)],
        columns=step12.OUTPUT_COLUMNS,
    ).to_parquet(parts_dir / "part_000000.parquet")

    with capture_step12_logs(caplog), caplog.at_level(logging.WARNING, logger=step12.logger.name):
        result = step12.finalize_year(tmp_dir, parts_dir, 2024, output_path)

    assert result == {"status": "no_valid_rows", "part_rows": 1, "final_rows": 0}
    assert "NO_NORMALIZABLE_ROWS" in caplog.text
    assert not output_path.exists()
    assert not tmp_dir.exists()
```

- [ ] **Step 3: Add failing cleanup-before-publication coverage**

```python
def test_finalize_year_cleanup_failure_prevents_publication(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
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
        lambda path, *args, **kwargs: (_ for _ in ()).throw(OSError("cleanup denied")),
    )

    with pytest.raises(OSError, match="cleanup denied"):
        step12.finalize_year(tmp_dir, parts_dir, 2024, output_path)

    assert not output_path.exists()
    assert not step12.temporary_output_path(output_path).exists()


def test_finalize_year_removes_partial_temporary_output_on_write_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    tmp_dir = tmp_path / "_tmp_2024"
    parts_dir = tmp_dir / "parts"
    parts_dir.mkdir(parents=True)
    output_path = tmp_path / "global_2024.parquet"
    pd.DataFrame(
        [build_row("id-1", band_value=7, lulc_value=2)],
        columns=step12.OUTPUT_COLUMNS,
    ).to_parquet(parts_dir / "part_000000.parquet")

    def fail_to_parquet(self: pd.DataFrame, path: Path, **kwargs: object) -> None:
        Path(path).write_bytes(b"partial yearly parquet")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_to_parquet)

    with pytest.raises(OSError, match="disk full"):
        step12.finalize_year(tmp_dir, parts_dir, 2024, output_path)

    assert not output_path.exists()
    assert not step12.temporary_output_path(output_path).exists()
```

- [ ] **Step 4: Run writer/finalizer tests and verify they fail**

```bash
conda run -n mapping2 pytest tests/test_step12_extract.py -k \
  "write_part or finalize_year" \
  -q
```

Expected: failures show missing temporary helpers, direct writes, empty output publication, and publication before cleanup.

- [ ] **Step 5: Implement atomic part helpers and writing**

Add `import os` to standard-library imports and add:

```python
def temporary_part_path(part_path: Path) -> Path:
    """返回不会被 part glob 或 parquet dataset 读取的隐藏临时路径。"""
    return part_path.with_name(f".{part_path.name}.tmp")


def temporary_output_path(output_path: Path) -> Path:
    """返回年度 parquet 的同目录临时发布路径。"""
    return output_path.with_suffix(output_path.suffix + ".tmp")


def write_part(part_df: pd.DataFrame, parts_dir: Path, part_index: int) -> Path:
    """原子写入单个栅格抽取 part。"""
    part_path = parts_dir / f"part_{part_index:06d}.parquet"
    temporary_path = temporary_part_path(part_path)
    part_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path.unlink(missing_ok=True)
    try:
        part_df.loc[:, OUTPUT_COLUMNS].to_parquet(temporary_path, index=False)
        os.replace(temporary_path, part_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return part_path
```

- [ ] **Step 6: Implement temporary output validation and atomic finalization**

Add:

```python
def validate_year_output(output_path: Path) -> int:
    """校验年度临时 parquet 的字段顺序和正行数。"""
    parquet_file = pq.ParquetFile(output_path)
    if tuple(parquet_file.schema_arrow.names) != OUTPUT_COLUMNS:
        raise ValueError(
            f"Unexpected Step12 output columns at {output_path}: "
            f"{parquet_file.schema_arrow.names}"
        )
    row_count = parquet_file.metadata.num_rows
    if row_count <= 0:
        raise ValueError(f"Step12 output must contain rows: {output_path}")
    return row_count
```

Replace `finalize_year()` with:

```python
def finalize_year(
    tmp_dir: Path,
    parts_dir: Path,
    year: int,
    output_path: Path,
) -> dict[str, int | str]:
    """合并 parts；仅原子发布包含有效行的年度 parquet。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    part_paths = sorted(parts_dir.glob("part_*.parquet")) if parts_dir.is_dir() else []
    if not part_paths:
        logger.warning("NO_VALID_ROWS year=%s parts_dir=%s", year, parts_dir)
        shutil.rmtree(tmp_dir, ignore_errors=False)
        return {"status": "no_valid_rows", "part_rows": 0, "final_rows": 0}

    combined = pd.read_parquet(parts_dir).loc[:, OUTPUT_COLUMNS].copy()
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
            "DROPPED_NON_NORMALIZABLE_ROWS year=%s rows=%s",
            year,
            invalid_norm_rows,
        )
    if final.empty:
        logger.warning("NO_NORMALIZABLE_ROWS year=%s part_rows=%s", year, part_rows)
        shutil.rmtree(tmp_dir, ignore_errors=False)
        return {"status": "no_valid_rows", "part_rows": part_rows, "final_rows": 0}

    final = coerce_output_schema(final)
    temporary_path = temporary_output_path(output_path)
    temporary_path.unlink(missing_ok=True)
    try:
        final.to_parquet(temporary_path, index=False)
        final_rows = validate_year_output(temporary_path)
        shutil.rmtree(tmp_dir, ignore_errors=False)
        logger.info("CLEANUP_COMPLETE year=%s path=%s", year, tmp_dir)
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    logger.info(
        "Finalized Step12 year=%s from part_rows=%s to final_rows=%s at %s",
        year,
        part_rows,
        final_rows,
        output_path,
    )
    return {"status": "success", "part_rows": part_rows, "final_rows": final_rows}
```

- [ ] **Step 7: Update affected assertions, run the full Step12 suite, and commit**

Add `"status": "success"` to successful direct-finalization expectations. In the existing
Rename `test_process_year_writes_empty_output_when_all_rasters_extract_no_rows` to
`test_process_year_writes_no_output_when_all_rasters_extract_no_rows`, and change only its output
assertions to require that `global_2024.parquet` does not exist. Keep its current result mapping
until Task 4 replaces the `process_year()` public result contract.

Update the Chinese header to state that finalization does not write an empty yearly parquet when
there are no valid or normalizable rows.

Run:

```bash
conda run -n mapping2 pytest tests/test_step12_extract.py -k \
  "write_part or finalize_year" \
  -q
conda run -n mapping2 pytest tests/test_step12_extract.py -q
conda run -n mapping2 ruff check datapreparation/step12_extract.py tests/test_step12_extract.py
```

Expected: all selected and full Step12 tests pass; Ruff reports `All checks passed!`.

```bash
git add datapreparation/step12_extract.py tests/test_step12_extract.py
git commit -m "fix: publish step12 parquet outputs atomically"
```

---

### Task 4: Enforce Clean Year Runs And All-Or-Nothing Publication

**Files:**
- Modify: `datapreparation/step12_extract.py:108-116,433-507`
- Modify: `tests/test_step12_extract.py:567-766`

**Interfaces:**
- Produces: `YearProcessingError(year: int, failures: list[str] | tuple[str, ...])` with attributes `year` and `failures`.
- Produces: `reset_year_run(year: int, tmp_dir: Path, output_path: Path) -> None`.
- Produces: `cleanup_year_artifacts(year: int, tmp_dir: Path, output_path: Path) -> None`.
- Changes: `process_year(year: int) -> dict[str, int | str]`; any technical failure raises `YearProcessingError`.

- [ ] **Step 1: Replace missing-input skip coverage with clean-run failure coverage**

```python
def test_process_year_deletes_old_output_then_fails_for_missing_input(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    output_dir = tmp_path / "step12"
    output_dir.mkdir()
    output_path = output_dir / "global_2024.parquet"
    pd.DataFrame([build_row("stale")], columns=step12.OUTPUT_COLUMNS).to_parquet(output_path)
    stale_tmp_dir = output_dir / "_tmp_2024"
    stale_tmp_dir.mkdir()
    (stale_tmp_dir / "stale.txt").write_text("stale", encoding="utf-8")
    monkeypatch.setattr(step12, "INPUT_DIR", tmp_path / "missing_input")
    monkeypatch.setattr(step12, "MASKED_TIF_DIR", tmp_path / "masked")
    monkeypatch.setattr(step12, "OUTPUT_DIR", output_dir)

    with capture_step12_logs(caplog), caplog.at_level(logging.INFO, logger=step12.logger.name):
        with pytest.raises(step12.YearProcessingError) as error:
            step12.process_year(2024)

    assert error.value.year == 2024
    assert any("INPUT_MISSING" in failure for failure in error.value.failures)
    assert "RESET_REMOVED_OUTPUT" in caplog.text
    assert "INPUT_MISSING" in caplog.text
    assert not output_path.exists()
    assert not stale_tmp_dir.exists()
```

- [ ] **Step 2: Replace old skip/empty-output tests with no-formal-TIFF and legitimate-zero-row tests**

Replace `test_process_year_warns_and_skips_missing_masked_tifs` with the first test below. Replace
the renamed `test_process_year_writes_no_output_when_all_rasters_extract_no_rows` from Task 3 with
the second test below.

```python
def test_process_year_fails_when_only_temporary_tifs_exist(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "sync" / "step4_clean"
    input_dir.mkdir(parents=True)
    pd.DataFrame([build_point_row("id-1")], columns=step12.POINT_COLUMNS).to_parquet(
        input_dir / "global_2024.parquet"
    )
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


def test_process_year_returns_no_valid_rows_without_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    input_dir = tmp_path / "sync" / "step4_clean"
    masked_dir = tmp_path / "masked"
    output_dir = tmp_path / "output"
    input_dir.mkdir(parents=True)
    pd.DataFrame([build_point_row("id-1")], columns=step12.POINT_COLUMNS).to_parquet(
        input_dir / "global_2024.parquet"
    )
    for name in ("a.tif", "b.tif"):
        path = masked_dir / "2024" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(step12, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step12, "MASKED_TIF_DIR", masked_dir)
    monkeypatch.setattr(step12, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(
        step12,
        "extract_raster_points",
        lambda raster_path, points, *, year: step12.empty_output_frame(),
    )

    with capture_step12_logs(caplog), caplog.at_level(logging.WARNING, logger=step12.logger.name):
        result = step12.process_year(2024)

    assert result == {
        "status": "no_valid_rows",
        "raster_count": 2,
        "no_result_rasters": 2,
        "part_rows": 0,
        "final_rows": 0,
    }
    assert "NO_VALID_ROWS" in caplog.text
    assert not (output_dir / "global_2024.parquet").exists()
    assert not (output_dir / "_tmp_2024").exists()
```

- [ ] **Step 3: Add an all-or-nothing raster failure test**

```python
def test_process_year_continues_rasters_but_does_not_publish_after_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    input_dir = tmp_path / "sync" / "step4_clean"
    masked_dir = tmp_path / "masked"
    output_dir = tmp_path / "output"
    input_dir.mkdir(parents=True)
    pd.DataFrame([build_point_row("id-1")], columns=step12.POINT_COLUMNS).to_parquet(
        input_dir / "global_2024.parquet"
    )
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
        points: pd.DataFrame,
        *,
        year: int,
    ) -> pd.DataFrame:
        processed.append(raster_path)
        if raster_path == raster_a:
            raise step12.RasterProcessingError(raster_path, "RASTER_READ_FAILED", "broken")
        return pd.DataFrame([build_row("id-1")], columns=step12.OUTPUT_COLUMNS)

    monkeypatch.setattr(step12, "extract_raster_points", fake_extract)

    with capture_step12_logs(caplog), caplog.at_level(logging.ERROR, logger=step12.logger.name):
        with pytest.raises(step12.YearProcessingError) as error:
            step12.process_year(2024)

    assert processed == [raster_a, raster_b]
    assert any("RASTER_READ_FAILED" in failure for failure in error.value.failures)
    assert "RASTER_READ_FAILED" in caplog.text
    assert not (output_dir / "global_2024.parquet").exists()
    assert not (output_dir / "_tmp_2024").exists()


def test_process_year_cleanup_failure_is_a_year_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    input_dir = tmp_path / "sync" / "step4_clean"
    masked_dir = tmp_path / "masked"
    output_dir = tmp_path / "output"
    input_dir.mkdir(parents=True)
    pd.DataFrame([build_point_row("id-1")], columns=step12.POINT_COLUMNS).to_parquet(
        input_dir / "global_2024.parquet"
    )
    raster_path = masked_dir / "2024" / "a.tif"
    raster_path.parent.mkdir(parents=True)
    raster_path.touch()
    monkeypatch.setattr(step12, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step12, "MASKED_TIF_DIR", masked_dir)
    monkeypatch.setattr(step12, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(
        step12,
        "extract_raster_points",
        lambda raster_path, points, *, year: step12.empty_output_frame(),
    )
    monkeypatch.setattr(
        step12,
        "cleanup_year_artifacts",
        lambda year, tmp_dir, output_path: (_ for _ in ()).throw(OSError("cleanup denied")),
    )

    with capture_step12_logs(caplog), caplog.at_level(logging.ERROR, logger=step12.logger.name):
        with pytest.raises(step12.YearProcessingError) as error:
            step12.process_year(2024)

    assert any("CLEANUP_FAILED" in failure for failure in error.value.failures)
    assert "CLEANUP_FAILED" in caplog.text
    assert not (output_dir / "global_2024.parquet").exists()
```

Rename the existing part-write test to
`test_process_year_part_write_failure_blocks_publication_and_cleans_up`. Keep its two-raster setup
and `fake_write_part()` implementation, but replace its execution and assertions with:

```python
with capture_step12_logs(caplog), caplog.at_level(logging.ERROR, logger=step12.logger.name):
    with pytest.raises(step12.YearProcessingError) as error:
        step12.process_year(2024)

assert any("PART_WRITE_FAILED" in failure for failure in error.value.failures)
assert "PART_WRITE_FAILED" in caplog.text
assert not (output_dir / "global_2024.parquet").exists()
assert not (output_dir / "_tmp_2024").exists()
```

- [ ] **Step 4: Run process tests and verify old behavior fails**

```bash
conda run -n mapping2 pytest tests/test_step12_extract.py -k "process_year" -q
```

Expected: missing `YearProcessingError`, retained skip behavior, empty output, and partial publication cause failures.

- [ ] **Step 5: Add year exception and clean-run helpers**

```python
class YearProcessingError(RuntimeError):
    """汇总单年度全部技术失败。"""

    def __init__(self, year: int, failures: list[str] | tuple[str, ...]) -> None:
        self.year = year
        self.failures = tuple(failures)
        super().__init__(f"Step12 year={year} failed: {'; '.join(self.failures)}")


def reset_year_run(year: int, tmp_dir: Path, output_path: Path) -> None:
    """在读取输入前删除旧正式输出和旧运行产物。"""
    for path, reason in (
        (output_path, "RESET_REMOVED_OUTPUT"),
        (temporary_output_path(output_path), "RESET_REMOVED_TEMP_OUTPUT"),
    ):
        if path.exists():
            path.unlink()
            logger.info("%s year=%s path=%s", reason, year, path)
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
        logger.info("RESET_REMOVED_TMP_DIR year=%s path=%s", year, tmp_dir)


def cleanup_year_artifacts(year: int, tmp_dir: Path, output_path: Path) -> None:
    """清理本次运行临时文件；无法清理时抛出错误。"""
    failures: list[str] = []
    temporary_path = temporary_output_path(output_path)
    try:
        if temporary_path.exists():
            temporary_path.unlink()
            logger.info("CLEANUP_REMOVED_TEMP_OUTPUT year=%s path=%s", year, temporary_path)
    except OSError as exc:
        failures.append(f"temporary output {temporary_path}: {exc}")
    try:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
            logger.info("CLEANUP_REMOVED_TMP_DIR year=%s path=%s", year, tmp_dir)
    except OSError as exc:
        failures.append(f"temporary directory {tmp_dir}: {exc}")
    if failures:
        raise OSError("; ".join(failures))
    logger.info("CLEANUP_COMPLETE year=%s", year)
```

- [ ] **Step 6: Replace `process_year()` with failure aggregation and unconditional cleanup**

```python
def process_year(year: int) -> dict[str, int | str]:
    """处理单年；技术失败不发布结果，正常无结果不写空 parquet。"""
    paths = year_paths(year)
    tmp_dir = paths["tmp_dir"]
    parts_dir = paths["parts_dir"]
    output_path = paths["output_path"]
    result: dict[str, int | str] | None = None
    run_error: YearProcessingError | None = None

    try:
        try:
            reset_year_run(year, tmp_dir, output_path)
        except OSError as exc:
            logger.error("CLEANUP_FAILED year=%s stage=reset error=%s", year, exc)
            raise YearProcessingError(year, [f"CLEANUP_FAILED stage=reset: {exc}"]) from exc

        input_path = paths["input_path"]
        if not input_path.is_file():
            logger.error("INPUT_MISSING year=%s path=%s", year, input_path)
            raise YearProcessingError(year, [f"INPUT_MISSING path={input_path}"])

        raster_paths = find_year_masked_tifs(year)
        if not raster_paths:
            raster_dir = MASKED_TIF_DIR / str(year)
            logger.error("NO_MASKED_TIFS year=%s path=%s", year, raster_dir)
            raise YearProcessingError(year, [f"NO_MASKED_TIFS path={raster_dir}"])

        points = read_year_points(input_path, year)
        parts_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Starting Step12 year=%s with point_rows=%s raster_count=%s",
            year,
            len(points),
            len(raster_paths),
        )

        raster_failures: list[str] = []
        no_result_rasters = 0
        for raster_index, raster_path in enumerate(raster_paths):
            try:
                part_df = extract_raster_points(raster_path, points, year=year)
            except RasterProcessingError as exc:
                failure = f"{exc.reason} raster={raster_path}: {exc.detail}"
                raster_failures.append(failure)
                logger.error(
                    "%s year=%s raster=%s stage=extract error=%s",
                    exc.reason,
                    year,
                    raster_path,
                    exc.detail,
                )
                continue
            except Exception as exc:
                failure = f"RASTER_PROCESSING_FAILED raster={raster_path}: {exc}"
                raster_failures.append(failure)
                logger.error(
                    "RASTER_PROCESSING_FAILED year=%s raster=%s stage=extract error=%s",
                    year,
                    raster_path,
                    exc,
                )
                continue

            if part_df.empty:
                no_result_rasters += 1
                continue

            try:
                part_path = write_part(part_df, parts_dir, raster_index)
            except Exception as exc:
                failure = f"PART_WRITE_FAILED raster={raster_path}: {exc}"
                raster_failures.append(failure)
                logger.error(
                    "PART_WRITE_FAILED year=%s raster=%s stage=part_write error=%s",
                    year,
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

        if raster_failures:
            raise YearProcessingError(year, raster_failures)

        try:
            finalize_result = finalize_year(tmp_dir, parts_dir, year, output_path)
        except Exception as exc:
            logger.error("FINALIZE_FAILED year=%s stage=finalize error=%s", year, exc)
            raise YearProcessingError(year, [f"FINALIZE_FAILED: {exc}"]) from exc

        result = {
            "status": finalize_result["status"],
            "raster_count": len(raster_paths),
            "no_result_rasters": no_result_rasters,
            "part_rows": finalize_result["part_rows"],
            "final_rows": finalize_result["final_rows"],
        }
    except YearProcessingError as exc:
        run_error = exc
    except Exception as exc:
        logger.error("YEAR_PROCESSING_FAILED year=%s error=%s", year, exc)
        run_error = YearProcessingError(year, [f"YEAR_PROCESSING_FAILED: {exc}"])
    finally:
        try:
            cleanup_year_artifacts(year, tmp_dir, output_path)
        except OSError as exc:
            logger.error("CLEANUP_FAILED year=%s stage=final error=%s", year, exc)
            cleanup_failure = f"CLEANUP_FAILED stage=final: {exc}"
            prior_failures = () if run_error is None else run_error.failures
            run_error = YearProcessingError(year, [*prior_failures, cleanup_failure])

    if run_error is not None:
        raise run_error
    assert result is not None, "successful Step12 year must produce a result summary"
    return result
```

- [ ] **Step 7: Update process expectations, run tests, and commit**

In `test_process_year_writes_parts_finalizes_and_removes_tmp`, use this exact result expectation:

```python
assert result == {
    "status": "success",
    "raster_count": 2,
    "no_result_rasters": 0,
    "part_rows": 3,
    "final_rows": 2,
}
```

Remove every `skipped` and `skipped_rasters` assertion. Make every fake extractor used by a process
test accept keyword-only `year`.

Update the Chinese header to state that old output is removed before processing, any technical
failure blocks yearly publication, and run-specific temporary artifacts are always cleaned.

```bash
conda run -n mapping2 pytest tests/test_step12_extract.py -k "process_year" -q
conda run -n mapping2 pytest tests/test_step12_extract.py -q
conda run -n mapping2 ruff check datapreparation/step12_extract.py tests/test_step12_extract.py
```

Expected: all Step12 tests pass; Ruff reports no errors.

```bash
git add datapreparation/step12_extract.py tests/test_step12_extract.py
git commit -m "fix: enforce all-or-nothing step12 year processing"
```

---

### Task 5: Continue Multiple Years, Remove Obsolete Tests, And Verify

**Files:**
- Modify: `datapreparation/step12_extract.py:1-23,510-519`
- Modify: `tests/test_step12_extract.py`
- Delete: `tests/test_step11_extract_from_AEF.py`
- Reference: `docs/superpowers/specs/2026-07-11-step12-reliable-output-design.md`

**Interfaces:**
- Consumes: `process_year(year: int) -> dict[str, int | str]` and `YearProcessingError`.
- Changes: `main() -> None` attempts every configured year and raises `RuntimeError` after the loop when any year failed.

- [ ] **Step 1: Add failing main orchestration tests**

```python
def test_main_continues_all_years_and_raises_failed_year_summary(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    processed: list[int] = []
    monkeypatch.setattr(step12, "YEARS", (2022, 2023, 2024))
    monkeypatch.setattr(step12, "LOG_FILE", tmp_path / "step12.log")
    monkeypatch.setattr(step12, "configure_file_logging", lambda log_file: None)

    def fake_process_year(year: int) -> dict[str, int | str]:
        processed.append(year)
        if year == 2023:
            raise step12.YearProcessingError(year, ["RASTER_READ_FAILED raster=broken.tif"])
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

    with capture_step12_logs(caplog), caplog.at_level(logging.INFO, logger=step12.logger.name):
        with pytest.raises(RuntimeError, match="failed years: 2023"):
            step12.main()

    assert processed == [2022, 2023, 2024]
    assert "YEAR_FAILED year=2023" in caplog.text
    assert "STEP12_SUMMARY" in caplog.text
    assert "failed_years=[2023]" in caplog.text


def test_main_exits_normally_for_success_and_no_valid_rows(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(step12, "YEARS", (2023, 2024))
    monkeypatch.setattr(step12, "LOG_FILE", tmp_path / "step12.log")
    monkeypatch.setattr(step12, "configure_file_logging", lambda log_file: None)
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

    step12.main()
```

- [ ] **Step 2: Run main tests and verify current main fails the contract**

```bash
conda run -n mapping2 pytest tests/test_step12_extract.py -k "main_" -q
```

Expected: the failed-year case shows that current `main()` stops at the first exception and emits no aggregate summary.

- [ ] **Step 3: Implement multi-year aggregation**

Replace `main()` with:

```python
def main() -> None:
    """处理全部配置年份，并在末尾汇总技术失败。"""
    configure_file_logging(LOG_FILE)
    logger.info("Starting Step12 masked TIFF point extraction for years=%s", YEARS)
    successful_years: list[int] = []
    no_result_years: list[int] = []
    failed_years: dict[int, tuple[str, ...]] = {}

    for year in YEARS:
        try:
            result = process_year(year)
        except YearProcessingError as exc:
            failed_years[year] = exc.failures
            logger.error("YEAR_FAILED year=%s reasons=%s", year, exc.failures)
            continue
        if result["status"] == "no_valid_rows":
            no_result_years.append(year)
        else:
            successful_years.append(year)

    logger.info(
        "STEP12_SUMMARY successful_years=%s no_result_years=%s failed_years=%s",
        successful_years,
        no_result_years,
        sorted(failed_years),
    )
    if failed_years:
        failed_label = ", ".join(map(str, sorted(failed_years)))
        logger.error("STEP12_FAILED_YEARS years=%s", failed_label)
        raise RuntimeError(f"Step12 failed years: {failed_label}")
```

- [ ] **Step 4: Finalize the Chinese module header**

Keep it within 50 lines and state all accepted behavior: `sync/step4_clean` input, pre-run deletion of old output and temporary artifacts, ignored `*.tmp.tif`, no empty parquet for normal zero rows, no yearly publication after technical failure, atomic part/year publication, unconditional cleanup, and continuation of later configured years.

- [ ] **Step 5: Delete the obsolete test module**

```bash
git rm tests/test_step11_extract_from_AEF.py
test ! -e tests/test_step11_extract_from_AEF.py
```

Expected: `git status --short` shows `D  tests/test_step11_extract_from_AEF.py` before the task commit.

- [ ] **Step 6: Run focused and relevant integration tests**

```bash
conda run -n mapping2 pytest tests/test_step12_extract.py -q
conda run -n mapping2 pytest tests/test_step11_build_images.py tests/test_step12_extract.py -q
```

Expected: both commands pass; no collected test imports `step11_extract_from_AEF`.

- [ ] **Step 7: Run Ruff, diff checks, and the Python completion review**

```bash
conda run -n mapping2 ruff check datapreparation/step12_extract.py tests/test_step12_extract.py
git diff --check
rg -n "writes_empty_output|skipped_rasters|step7_after_GEE" \
  datapreparation/step12_extract.py tests/test_step12_extract.py
```

Expected: Ruff reports `All checks passed!`; `git diff --check` exits 0; `rg` exits 1 with no matches.

Review only the changed Python files against the Python skill checklist. Confirm imports, public signatures, call sites, docstrings, exception paths, top Chinese comments, output schema, and log reason codes. If review changes code, rerun Steps 6-7.

- [ ] **Step 8: Commit final orchestration and test deletion**

```bash
git add datapreparation/step12_extract.py tests/test_step12_extract.py
git add -u tests/test_step11_extract_from_AEF.py
git commit -m "fix: report step12 yearly failures after all years"
```

## Final Acceptance Checklist

- [ ] `sync/step4_clean` is the only default point input documented and tested for Step12.
- [ ] `*.tmp.tif` files are logged and excluded.
- [ ] Every legitimate no-result branch logs a stable warning reason and returns an empty frame.
- [ ] Technical raster failures raise and are logged as errors.
- [ ] Any technical raster failure blocks yearly publication.
- [ ] A normal zero-row year produces no parquet.
- [ ] Old yearly output is removed before inputs are validated.
- [ ] Part and yearly outputs use same-directory atomic replacement.
- [ ] `_tmp_<year>` and temporary yearly output are cleaned on success, no-result, and failure.
- [ ] Later years continue after earlier year failures.
- [ ] Any failed year produces a final nonzero process exit.
- [ ] `tests/test_step11_extract_from_AEF.py` is deleted.
- [ ] Focused pytest, relevant Step11/Step12 pytest, Ruff, and `git diff --check` pass in `mapping2`.
- [ ] A full production-data run is not performed locally; the user runs it on a server with at least 100 GB RAM.
