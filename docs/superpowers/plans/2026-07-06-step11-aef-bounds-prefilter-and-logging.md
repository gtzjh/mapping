# Step11 AEF Bounds Prefilter And Logging Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix Step11 AEF extraction so projected rasters prefilter points in WGS84 before raster-CRS reprojection, and ensure Step11 logs reliably flush to the configured file.

**Architecture:** Keep `datapreparation/step11_extract_from_AEF.py` as the single Step11 preprocessing module. Add small module-local helpers for logging setup state, WGS84 raster bounds conversion, and antimeridian-aware candidate masking; then use them inside the existing `extract_raster_points()` and `process_year()` flow without changing output columns or final deduplication.

**Tech Stack:** Python, pandas, numpy, rasterio, pyarrow parquet, pytest, ruff, Conda environment `mapping2`.

---

## File Structure

- Modify: `datapreparation/step11_extract_from_AEF.py`
  - Add `RASTER_WGS84_BOUNDS_BUFFER`.
  - Add `FlushingFileHandler`.
  - Add idempotent `ensure_logging_configured()`.
  - Add WGS84 bounds and candidate-mask helpers.
  - Update `extract_raster_points()` to prefilter WGS84 candidates before `transform_coordinates()`.
  - Update the top Chinese comment block to mention WGS84 prefiltering and log-file flushing.
- Modify: `tests/test_step11_extract_from_AEF.py`
  - Add tests for direct `process_year()` logging setup.
  - Add tests for antimeridian-aware masking.
  - Add regression test for projected raster prefiltering before reprojection.
- Read-only reference: `docs/superpowers/specs/2026-07-06-step11-aef-bounds-prefilter-and-logging-design.md`.

Before starting implementation, run:

```bash
git status --short
```

Expected current context includes pre-existing dirty changes in:

```text
datapreparation/step11_extract_from_AEF.py
tests/test_step11_extract_from_AEF.py
```

Preserve those changes and build on them. Do not revert unrelated dirty files.

---

### Task 1: Make Step11 Logging Idempotent And File-Flushed

**Files:**
- Modify: `datapreparation/step11_extract_from_AEF.py`
- Test: `tests/test_step11_extract_from_AEF.py`

- [ ] **Step 1: Write the failing test for direct `process_year()` logging**

Add this test near the existing `process_year` skip tests in `tests/test_step11_extract_from_AEF.py`:

```python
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
    step11.LOGGER.propagate = False

    result = step11.process_year(2024)

    assert result.skipped is True
    assert log_file.is_file()
    assert "Missing Step4 input" in log_file.read_text(encoding="utf-8")
```

- [ ] **Step 2: Run the focused logging test and verify it fails**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py::test_process_year_direct_call_configures_file_logging -q
```

Expected: FAIL because `process_year()` currently emits warnings before any direct-call logging setup.

- [ ] **Step 3: Implement flushed file logging and direct-call setup**

In `datapreparation/step11_extract_from_AEF.py`, add this class near the logging constants:

```python
class FlushingFileHandler(logging.FileHandler):
    """File handler that flushes each Step11 log record promptly."""

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()
```

Change `setup_logging()` so it uses `FlushingFileHandler`:

```python
    file_handler = FlushingFileHandler(LOG_FILE, encoding="utf-8")
```

Add this helper after `setup_logging()`:

```python
def ensure_logging_configured(logger: logging.Logger = LOGGER) -> None:
    """Ensure Step11 logging is available for direct function calls."""
    if not logger.handlers:
        setup_logging(logger)
```

At the start of `process_year()`, before the first log-producing branch, add:

```python
    ensure_logging_configured()
```

Leave `main()` calling `setup_logging()` so script execution still resets handlers cleanly at startup.

- [ ] **Step 4: Run the focused logging test and verify it passes**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py::test_process_year_direct_call_configures_file_logging -q
```

Expected: PASS.

- [ ] **Step 5: Run nearby logging/path tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py::test_setup_logging_creates_log_parent_and_two_handlers tests/test_step11_extract_from_AEF.py::test_process_year_warns_and_skips_missing_step4 -q
```

Expected: PASS.

- [ ] **Step 6: Commit Task 1**

Only commit if this repository workflow is allowing commits for implementation tasks. Do not include unrelated dirty files.

```bash
git add datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
git commit -m "fix: ensure step11 file logging"
```

---

### Task 2: Add WGS84 Bounds Helpers And Antimeridian Masking

**Files:**
- Modify: `datapreparation/step11_extract_from_AEF.py`
- Test: `tests/test_step11_extract_from_AEF.py`

- [ ] **Step 1: Write focused tests for WGS84 candidate masking**

Add these tests near other small helper tests in `tests/test_step11_extract_from_AEF.py`:

```python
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
```

- [ ] **Step 2: Run the candidate-mask tests and verify they fail**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py::test_wgs84_candidate_mask_uses_normal_longitude_bounds tests/test_step11_extract_from_AEF.py::test_wgs84_candidate_mask_handles_antimeridian_bounds -q
```

Expected: FAIL because `wgs84_candidate_mask()` does not exist yet.

- [ ] **Step 3: Add imports and module constant**

In `datapreparation/step11_extract_from_AEF.py`, change the rasterio warp import to:

```python
from rasterio.warp import transform as transform_coordinates
from rasterio.warp import transform_bounds
```

Near `AEF_NODATA`, add:

```python
# WGS84 bbox coarse-filter buffer in degrees; final inclusion still uses raster CRS.
RASTER_WGS84_BOUNDS_BUFFER = 1e-9
```

- [ ] **Step 4: Implement the WGS84 candidate mask helper**

Add this helper after `empty_extraction_frame()` and before `raster_geometry_is_valid()`:

```python
def wgs84_candidate_mask(
    points: pd.DataFrame,
    lon_min: float,
    lat_min: float,
    lon_max: float,
    lat_max: float,
    buffer: float = RASTER_WGS84_BOUNDS_BUFFER,
) -> pd.Series:
    """Return a coarse WGS84 mask, including antimeridian-crossing bounds."""
    lon_min -= buffer
    lon_max += buffer
    lat_min -= buffer
    lat_max += buffer

    latitudes = points[LAT_COLUMN]
    longitudes = points[LON_COLUMN]
    lat_mask = (latitudes >= lat_min) & (latitudes <= lat_max)
    if lon_min <= lon_max:
        lon_mask = (longitudes >= lon_min) & (longitudes <= lon_max)
    else:
        lon_mask = (longitudes >= lon_min) | (longitudes <= lon_max)
    return lat_mask & lon_mask
```

- [ ] **Step 5: Add raster-bounds conversion helper**

Add this helper after `wgs84_candidate_mask()`:

```python
def raster_wgs84_bounds(dataset: rasterio.io.DatasetReader) -> tuple[float, float, float, float]:
    """Return raster bounds as a WGS84 bbox: lon_min, lat_min, lon_max, lat_max."""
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
```

- [ ] **Step 6: Run the candidate-mask tests and verify they pass**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py::test_wgs84_candidate_mask_uses_normal_longitude_bounds tests/test_step11_extract_from_AEF.py::test_wgs84_candidate_mask_handles_antimeridian_bounds -q
```

Expected: PASS.

- [ ] **Step 7: Commit Task 2**

Only commit if commits are desired for implementation tasks.

```bash
git add datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
git commit -m "feat: add step11 WGS84 candidate filtering"
```

---

### Task 3: Use WGS84 Prefilter Before Raster Reprojection

**Files:**
- Modify: `datapreparation/step11_extract_from_AEF.py`
- Test: `tests/test_step11_extract_from_AEF.py`

- [ ] **Step 1: Extend the test raster helper to support CRS**

If not already present, update `write_test_raster()` in `tests/test_step11_extract_from_AEF.py` to accept a CRS parameter:

```python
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
```

- [ ] **Step 2: Write the regression test for projected raster prefiltering**

Add this test near the other `extract_raster_points` tests:

```python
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
```

- [ ] **Step 3: Run the projected-raster regression test and verify it fails**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py::test_extract_raster_points_prefilters_before_projected_reprojection -q
```

Expected: FAIL with the old full-reprojection path, or fail because the implementation does not yet use the helper.

- [ ] **Step 4: Update `extract_raster_points()` to prefilter candidates**

In `datapreparation/step11_extract_from_AEF.py`, inside `extract_raster_points()` after `raster_geometry_is_valid(dataset)` succeeds and before `transform_coordinates()`, add:

```python
            lon_min, lat_min, lon_max, lat_max = raster_wgs84_bounds(dataset)
            candidate_mask = wgs84_candidate_mask(
                points,
                lon_min,
                lat_min,
                lon_max,
                lat_max,
            )
            if not candidate_mask.any():
                return empty_extraction_frame()

            candidate_points = points.loc[candidate_mask].reset_index(drop=True)
```

Then change the `transform_coordinates()` call so it uses `candidate_points`, not all `points`:

```python
            xs, ys = transform_coordinates(
                "EPSG:4326",
                dataset.crs,
                candidate_points[LON_COLUMN].to_numpy(),
                candidate_points[LAT_COLUMN].to_numpy(),
            )
```

Keep the existing projected `in_bounds` calculation. Remove the old assignment that rebuilt `candidate_points` from `points.loc[in_bounds]`, and replace it with:

```python
            candidate_points = candidate_points.loc[in_bounds].reset_index(drop=True)
```

The rest of the row/col validation and sampling flow should stay unchanged.

- [ ] **Step 5: Keep WGS84 conversion failures as per-raster skips**

Ensure the existing `except (RasterioIOError, ValueError, RuntimeError) as exc:` around `extract_raster_points()` still covers failures from `raster_wgs84_bounds()` and logs:

```python
        LOGGER.warning("Skipping %s: raster extraction failed: %s", raster_path, exc)
        return empty_extraction_frame()
```

Do not introduce a new exception path that aborts the year.

- [ ] **Step 6: Run the projected-raster regression test and verify it passes**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py::test_extract_raster_points_prefilters_before_projected_reprojection -q
```

Expected: PASS.

- [ ] **Step 7: Run all extraction-focused tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py::test_extract_raster_points_reads_pixel_values_and_converts_nodata tests/test_step11_extract_from_AEF.py::test_extract_raster_points_handles_positive_y_pixel_size tests/test_step11_extract_from_AEF.py::test_extract_raster_points_drops_all_nodata_rows tests/test_step11_extract_from_AEF.py::test_extract_raster_points_warns_and_returns_empty_for_bad_band_count tests/test_step11_extract_from_AEF.py::test_extract_raster_points_prefilters_before_projected_reprojection -q
```

Expected: PASS.

- [ ] **Step 8: Commit Task 3**

Only commit if commits are desired for implementation tasks.

```bash
git add datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
git commit -m "fix: prefilter step11 AEF points in WGS84"
```

---

### Task 4: Update Module Comment And Run Final Verification

**Files:**
- Modify: `datapreparation/step11_extract_from_AEF.py`
- Verify: `tests/test_step11_extract_from_AEF.py`

- [ ] **Step 1: Update the top Chinese module comment**

In `datapreparation/step11_extract_from_AEF.py`, update the top comment block so the core flow and important notes mention:

```text
  3. 从 Step4 清洗结果读取年度样点；每张 AEF 栅格先把 bounds 反算到 WGS84，经纬度粗筛候选点，再重投影候选点并抽值到临时 part parquet。
```

Also update important notes to mention:

```text
  3. 栅格抽取先用 WGS84 bbox 粗筛候选点，再用栅格 CRS bounds 和像元行列号做最终判断，避免全球点直接进入分区投影。
  4. 日志同时输出到 stderr 和 LOG_FILE；直接调用 process_year() 时也会初始化文件日志并及时 flush。
```

Keep the comment block concise and under 50 lines.

- [ ] **Step 2: Run the full Step11 test file**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py -q
```

Expected: PASS.

- [ ] **Step 3: Run ruff on changed Python files**

Run:

```bash
conda run -n mapping2 python -m ruff check datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
```

Expected: PASS.

- [ ] **Step 4: Optional real-data smoke check on the reported TIFF**

Run this command to confirm the reported raster no longer fails from full global reprojection:

```bash
conda run -n mapping2 python -c "import pandas as pd; from pathlib import Path; from datapreparation import step11_extract_from_AEF as s; points = pd.read_parquet(s.year_input_path(2024), columns=list(s.POINT_COLUMNS)); result = s.extract_raster_points(Path('/mnt/d/AEF/v1/annual/2024/30N/x49ek87jlt683ddud-0000000000-0000000000.tiff'), points); print(len(result)); print(result.columns.tolist()[:4]);"
```

Expected: command exits 0 and prints a non-error row count plus the first four output columns:

```text
['id', 'year', 'decimalLatitude', 'decimalLongitude']
```

The row count may be `0` if all candidate pixels are NoData, but the reprojection-domain error must not occur.

- [ ] **Step 5: Review changed files**

Run:

```bash
git diff -- datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
```

Expected: diff only contains Step11 WGS84 prefiltering, logging setup/flush behavior, top comment updates, and tests.

- [ ] **Step 6: Commit Task 4**

Only commit if commits are desired for implementation tasks.

```bash
git add datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
git commit -m "test: verify step11 AEF prefiltering and logging"
```

---

## Final Acceptance Checklist

- [ ] `extract_raster_points()` computes WGS84 raster bounds before transforming point coordinates into the raster CRS.
- [ ] Only WGS84-prefiltered candidates are passed to `transform_coordinates()`.
- [ ] Antimeridian-crossing WGS84 bounds are supported.
- [ ] Projected raster regression test passes without triggering GDAL/PROJ domain errors.
- [ ] `process_year()` direct calls configure file logging.
- [ ] Step11 file logs flush promptly after each emitted record.
- [ ] Output columns and final deduplication behavior remain unchanged.
- [ ] `conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py -q` passes.
- [ ] `conda run -n mapping2 python -m ruff check datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py` passes.

## Self-Review Notes

- Spec coverage: WGS84 prefiltering, buffer, antimeridian handling, per-raster skip behavior, file logging, direct `process_year()` logging, tests, and verification are all mapped to tasks.
- Completeness scan: no marker text or unspecified implementation steps remain.
- Type consistency: helper names used in tests and implementation are `wgs84_candidate_mask()` and `raster_wgs84_bounds()` throughout; logging helper is `ensure_logging_configured()`.
