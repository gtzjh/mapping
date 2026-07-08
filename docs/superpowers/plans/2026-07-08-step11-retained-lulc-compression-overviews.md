# Step11 Retained LULC Compression Overviews Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Step11 outputs retain only tree (`2`) and rangeland (`11`) LULC pixels, mask all AEF bands outside those pixels, expose compression settings, and build internal GeoTIFF overviews.

**Architecture:** Keep all behavior in the existing independent Step11 module. Add top-level constants, a small output-profile helper, a small retained-class mask helper, and an overview helper; wire them into the existing per-window temporary-file write path.

**Tech Stack:** Python 3.12, NumPy, Rasterio/GDAL, pytest, Ruff, Conda environment `mapping2`.

---

## File Structure

- Modify: `datapreparation/step11_extract.py`
  - Update the top Chinese module comment so it documents retained LULC classes, compression, and overviews.
  - Add module-level constants for retained LULC classes, compression options, and overview options.
  - Update `build_output_profile()` to use compression constants.
  - Add helpers for applying the final retained-class mask and building overviews.
  - Update `process_aef_tile()` to write masked AEF/LULC windows, treat retained pixels as tile validity, and build overviews before `os.replace()`.
- Modify: `tests/test_step11_extract.py`
  - Update constants/profile tests.
  - Add helper-level tests for retained-class masking.
  - Update existing end-to-end expectations for the new required mask.
  - Add end-to-end overview-on and overview-off tests.
  - Update the non-retained `128` behavior test.

Do not create new source modules. This keeps Step11 independent and follows the current single-module pattern.

---

### Task 1: Add Compression And Overview Profile Tests

**Files:**
- Modify: `tests/test_step11_extract.py`
- Later modify: `datapreparation/step11_extract.py`

- [ ] **Step 1: Write failing tests for constants and profile options**

Update `test_constants_and_year_paths_follow_spec()` in `tests/test_step11_extract.py` by adding these assertions after the existing `OUTPUT_DTYPE` assertion:

```python
    assert step11.LULC_RETAINED_CLASSES == (2, 11)
    assert step11.OUTPUT_COMPRESSION == "deflate"
    assert step11.OUTPUT_PREDICTOR == 2
    assert step11.OUTPUT_ZLEVEL is None
    assert step11.OUTPUT_ZSTD_LEVEL is None
    assert step11.OUTPUT_NUM_THREADS is None
    assert step11.BUILD_OVERVIEWS is True
    assert step11.OVERVIEW_LEVELS == (2, 4, 8, 16, 32)
    assert step11.OVERVIEW_RESAMPLING == rasterio.enums.Resampling.nearest
```

Add this new test near `test_build_output_profile_and_band_descriptions_round_trip()`:

```python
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
```

- [ ] **Step 2: Run the focused tests and verify they fail**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_constants_and_year_paths_follow_spec \
  tests/test_step11_extract.py::test_build_output_profile_uses_configurable_compression \
  -q
```

Expected: FAIL because `LULC_RETAINED_CLASSES`, compression constants, and overview constants do not exist yet.

- [ ] **Step 3: Add module constants and configurable profile implementation**

In `datapreparation/step11_extract.py`, update the top Chinese comment block line that lists configurable parameters so it includes:

```text
LULC_RETAINED_CLASSES、OUTPUT_COMPRESSION、OUTPUT_PREDICTOR、OUTPUT_ZLEVEL、OUTPUT_ZSTD_LEVEL、OUTPUT_NUM_THREADS、BUILD_OVERVIEWS、OVERVIEW_LEVELS、OVERVIEW_RESAMPLING
```

Add these constants after `LULC_BAND_NAME`:

```python
# 最终保留的 LULC 类别；2=tree，11=rangeland。
LULC_RETAINED_CLASSES = (2, 11)
# 输出 GeoTIFF 压缩方式；默认 deflate，支持 GDAL GTiff 可用压缩方式。
OUTPUT_COMPRESSION = "deflate"
# 输出 GeoTIFF predictor；默认 2 保持当前水平差分行为。
OUTPUT_PREDICTOR = 2
# DEFLATE 压缩等级；None 表示使用 GDAL 默认值。
OUTPUT_ZLEVEL = None
# ZSTD 压缩等级；None 表示使用 GDAL 默认值。
OUTPUT_ZSTD_LEVEL = None
# 压缩线程数；None 表示不显式设置，可设为 "ALL_CPUS"。
OUTPUT_NUM_THREADS = None
# 是否为输出 GeoTIFF 构建内建影像金字塔。
BUILD_OVERVIEWS = True
# 影像金字塔降采样倍率。
OVERVIEW_LEVELS = (2, 4, 8, 16, 32)
# 影像金字塔重采样方式；分类 LULC 使用 nearest。
OVERVIEW_RESAMPLING = Resampling.nearest
```

Replace `build_output_profile()` with:

```python
def build_output_profile(aef_dataset: rasterio.io.DatasetReader) -> dict[str, object]:
    """基于 AEF VRT 元数据构造 65 波段输出 GeoTIFF profile。"""
    profile = aef_dataset.profile.copy()
    profile.update(
        driver="GTiff",
        count=65,
        dtype=OUTPUT_DTYPE,
        nodata=OUTPUT_NODATA,
        width=aef_dataset.width,
        height=aef_dataset.height,
        crs=aef_dataset.crs,
        transform=aef_dataset.transform,
        tiled=True,
        blockxsize=OUTPUT_BLOCK_SIZE,
        blockysize=OUTPUT_BLOCK_SIZE,
        compress=OUTPUT_COMPRESSION,
        predictor=OUTPUT_PREDICTOR,
        BIGTIFF="IF_SAFER",
    )
    if OUTPUT_COMPRESSION.lower() == "deflate" and OUTPUT_ZLEVEL is not None:
        profile["zlevel"] = OUTPUT_ZLEVEL
    if OUTPUT_COMPRESSION.lower() == "zstd" and OUTPUT_ZSTD_LEVEL is not None:
        profile["zstd_level"] = OUTPUT_ZSTD_LEVEL
    if OUTPUT_NUM_THREADS is not None:
        profile["num_threads"] = OUTPUT_NUM_THREADS
    return profile
```

- [ ] **Step 4: Run the focused tests and verify they pass**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_constants_and_year_paths_follow_spec \
  tests/test_step11_extract.py::test_build_output_profile_uses_configurable_compression \
  -q
```

Expected: PASS.

- [ ] **Step 5: Commit Task 1**

Run:

```bash
git add datapreparation/step11_extract.py tests/test_step11_extract.py
git commit -m "feat: configure step11 output compression"
```

---

### Task 2: Add Retained-Class Mask Helper

**Files:**
- Modify: `tests/test_step11_extract.py`
- Modify: `datapreparation/step11_extract.py`

- [ ] **Step 1: Write failing helper-level mask tests**

Add these tests near `test_read_lulc_mosaic_rejects_values_outside_int8_class_range()`:

```python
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
```

- [ ] **Step 2: Run helper tests and verify they fail**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_mask_output_with_retained_lulc_classes_masks_lulc_and_aef \
  tests/test_step11_extract.py::test_validate_lulc_class_range_allows_non_retained_values_after_mask \
  -q
```

Expected: FAIL because `mask_output_with_retained_lulc_classes()` does not exist.

- [ ] **Step 3: Implement the retained-class mask helper**

In `datapreparation/step11_extract.py`, replace the old `mask_lulc_with_aef_nodata()` helper with:

```python
def mask_output_with_retained_lulc_classes(
    aef_window: np.ndarray,
    lulc_window: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """仅保留 LULC 指定类别覆盖的像元，并同步掩膜 AEF 与 LULC。"""
    aef_valid = (aef_window != AEF_NODATA).all(axis=0)
    retained_lulc = np.isin(lulc_window, LULC_RETAINED_CLASSES)
    keep = retained_lulc & aef_valid

    masked_aef = np.where(keep, aef_window, OUTPUT_NODATA)
    masked_lulc = np.where(keep, lulc_window, OUTPUT_NODATA)
    return masked_aef, masked_lulc
```

Do not keep `mask_lulc_with_aef_nodata()` unless it remains referenced by tests or code. The new helper fully replaces it.

- [ ] **Step 4: Run helper tests and verify they pass**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_mask_output_with_retained_lulc_classes_masks_lulc_and_aef \
  tests/test_step11_extract.py::test_validate_lulc_class_range_allows_non_retained_values_after_mask \
  -q
```

Expected: PASS.

- [ ] **Step 5: Commit Task 2**

Run:

```bash
git add datapreparation/step11_extract.py tests/test_step11_extract.py
git commit -m "feat: mask step11 outputs by retained lulc classes"
```

---

### Task 3: Wire Retained-Class Mask Into Tile Writing

**Files:**
- Modify: `tests/test_step11_extract.py`
- Modify: `datapreparation/step11_extract.py`

- [ ] **Step 1: Update end-to-end tests to expect retained-class outputs**

In `test_process_aef_tile_writes_65_band_output_and_preserves_aef()`, change the LULC fixture from:

```python
        np.array([[[1, 2], [0, 4]]], dtype=np.uint8),
```

to:

```python
        np.array([[[2, 11], [0, 4]]], dtype=np.uint8),
```

Change the assertions from:

```python
        assert output.read(1).tolist() == [[-128, 0], [0, 0]]
        assert output.read(6).tolist() == [[5, 5], [5, 5]]
        assert output.read(65).tolist() == [[-128, 2], [-128, 4]]
```

to:

```python
        assert output.read(1).tolist() == [[-128, 0], [-128, -128]]
        assert output.read(6).tolist() == [[-128, 5], [-128, -128]]
        assert output.read(65).tolist() == [[-128, 11], [-128, -128]]
```

In `test_process_aef_tile_uses_rewritten_vrt_and_logs_candidate_count()`, change the LULC fixture from:

```python
        np.array([[[1, 2], [3, 4]]], dtype=np.uint8),
```

to:

```python
        np.array([[[2, 11], [3, 4]]], dtype=np.uint8),
```

Change the final assertion from:

```python
        assert output.read(65).tolist() == [[-128, 2], [3, 4]]
```

to:

```python
        assert output.read(65).tolist() == [[-128, 11], [-128, -128]]
```

In `test_process_aef_tile_writes_when_invalid_lulc_is_masked_by_aef_nodata()`, change the LULC fixture from:

```python
        np.array([[[128, 2], [3, 4]]], dtype=np.uint8),
```

to:

```python
        np.array([[[128, 2], [11, 4]]], dtype=np.uint8),
```

Change the final assertion from:

```python
        assert output.read(65).tolist() == [[-128, 2], [3, 4]]
```

to:

```python
        assert output.read(65).tolist() == [[-128, 2], [11, -128]]
        assert output.read(1).tolist() == [[-128, 0], [0, -128]]
```

Rename `test_process_aef_tile_skips_invalid_lulc_value_ge_128()` to:

```python
def test_process_aef_tile_allows_non_retained_lulc_value_ge_128(
```

Inside that test, change the LULC fixture from:

```python
        np.array([[[1, 128], [2, 3]]], dtype=np.uint8),
```

to:

```python
        np.array([[[2, 128], [11, 3]]], dtype=np.uint8),
```

Change the assertions from:

```python
    assert result.written is False
    assert not result.output_path.exists()
    assert "outside valid int8 LULC class range" in caplog.text
```

to:

```python
    assert result.written is True
    assert result.output_path.exists()
    assert "outside valid int8 LULC class range" not in caplog.text
    with rasterio.open(result.output_path) as output:
        assert output.read(65).tolist() == [[2, -128], [11, -128]]
```

- [ ] **Step 2: Add skip test for no retained pixels**

Add this new test near `test_process_aef_tile_skips_when_no_valid_lulc_after_masks()`:

```python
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
    assert "No valid LULC values" in caplog.text
```

- [ ] **Step 3: Run tile-writing tests and verify they fail**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_process_aef_tile_writes_65_band_output_and_preserves_aef \
  tests/test_step11_extract.py::test_process_aef_tile_uses_rewritten_vrt_and_logs_candidate_count \
  tests/test_step11_extract.py::test_process_aef_tile_writes_when_invalid_lulc_is_masked_by_aef_nodata \
  tests/test_step11_extract.py::test_process_aef_tile_skips_when_no_retained_lulc_after_masks \
  tests/test_step11_extract.py::test_process_aef_tile_allows_non_retained_lulc_value_ge_128 \
  -q
```

Expected: FAIL because `process_aef_tile()` still writes unmasked AEF values and validates non-retained LULC values before masking.

- [ ] **Step 4: Update `process_aef_tile()` to use the final retained mask**

In `datapreparation/step11_extract.py`, replace the per-window body:

```python
                    aef_window = aef_dataset.read(window=window)
                    lulc_window = read_lulc_mosaic(lulc_vrts, window)
                    lulc_window = mask_lulc_with_aef_nodata(aef_window, lulc_window)
                    validate_lulc_class_range(lulc_window)
                    if (lulc_window != OUTPUT_NODATA).any():
                        has_valid_lulc = True
                    output.write(
                        aef_window.astype(OUTPUT_DTYPE, copy=False),
                        indexes=list(range(1, 65)),
                        window=window,
                    )
                    output.write(
                        lulc_window.astype(OUTPUT_DTYPE, copy=False),
                        indexes=65,
                        window=window,
                    )
```

with:

```python
                    aef_window = aef_dataset.read(window=window)
                    lulc_window = read_lulc_mosaic(lulc_vrts, window)
                    masked_aef_window, masked_lulc_window = (
                        mask_output_with_retained_lulc_classes(aef_window, lulc_window)
                    )
                    validate_lulc_class_range(masked_lulc_window)
                    if (masked_lulc_window != OUTPUT_NODATA).any():
                        has_valid_lulc = True
                    output.write(
                        masked_aef_window.astype(OUTPUT_DTYPE, copy=False),
                        indexes=list(range(1, 65)),
                        window=window,
                    )
                    output.write(
                        masked_lulc_window.astype(OUTPUT_DTYPE, copy=False),
                        indexes=65,
                        window=window,
                    )
```

Update the top Chinese comment block:

- Change the core-flow line that says AEF original bands are written to say the output is masked to LULC `2/11`.
- Change the important note that says no effective LULC coverage means no output to say no retained LULC `2/11` pixels means no output.

- [ ] **Step 5: Run tile-writing tests and verify they pass**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_process_aef_tile_writes_65_band_output_and_preserves_aef \
  tests/test_step11_extract.py::test_process_aef_tile_uses_rewritten_vrt_and_logs_candidate_count \
  tests/test_step11_extract.py::test_process_aef_tile_writes_when_invalid_lulc_is_masked_by_aef_nodata \
  tests/test_step11_extract.py::test_process_aef_tile_skips_when_no_retained_lulc_after_masks \
  tests/test_step11_extract.py::test_process_aef_tile_allows_non_retained_lulc_value_ge_128 \
  -q
```

Expected: PASS.

- [ ] **Step 6: Commit Task 3**

Run:

```bash
git add datapreparation/step11_extract.py tests/test_step11_extract.py
git commit -m "feat: apply retained lulc mask to step11 tiles"
```

---

### Task 4: Build Internal Overviews After Successful Tile Writes

**Files:**
- Modify: `tests/test_step11_extract.py`
- Modify: `datapreparation/step11_extract.py`

- [ ] **Step 1: Add failing end-to-end overview tests**

Add these tests near the process tile tests:

```python
def test_process_aef_tile_builds_internal_overviews(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "LargeImages" / "masked"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(step11, "OVERVIEW_LEVELS", (2,))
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
```

- [ ] **Step 2: Run overview tests and verify they fail**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_process_aef_tile_builds_internal_overviews \
  tests/test_step11_extract.py::test_process_aef_tile_skips_overviews_when_disabled \
  -q
```

Expected: FAIL because no code builds overviews yet.

- [ ] **Step 3: Implement overview helper and call it before closing the output**

In `datapreparation/step11_extract.py`, add this helper after `set_output_band_descriptions()`:

```python
def build_output_overviews(output: rasterio.io.DatasetWriter) -> None:
    """按配置为输出 GeoTIFF 构建内建影像金字塔。"""
    if not BUILD_OVERVIEWS or not OVERVIEW_LEVELS:
        return
    output.build_overviews(list(OVERVIEW_LEVELS), OVERVIEW_RESAMPLING)
    output.update_tags(ns="rio_overview", resampling=OVERVIEW_RESAMPLING.name.lower())
```

In `process_aef_tile()`, after the destination window loop and before leaving the `with rasterio.open(..., "w") as output` block, add:

```python
                if has_valid_lulc:
                    build_output_overviews(output)
```

The relevant structure should become:

```python
            with (
                open_lulc_vrts(candidates, aef_dataset) as lulc_vrts,
                rasterio.open(tmp_output_path, "w", **profile) as output,
            ):
                set_output_band_descriptions(output, aef_dataset)
                for window in destination_windows(width=aef_dataset.width, height=aef_dataset.height):
                    ...
                    output.write(...)

                if has_valid_lulc:
                    build_output_overviews(output)
```

- [ ] **Step 4: Run overview tests and verify they pass**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_process_aef_tile_builds_internal_overviews \
  tests/test_step11_extract.py::test_process_aef_tile_skips_overviews_when_disabled \
  -q
```

Expected: PASS.

- [ ] **Step 5: Commit Task 4**

Run:

```bash
git add datapreparation/step11_extract.py tests/test_step11_extract.py
git commit -m "feat: build step11 output overviews"
```

---

### Task 5: Full Step11 Verification And Polish

**Files:**
- Review: `datapreparation/step11_extract.py`
- Review: `tests/test_step11_extract.py`

- [ ] **Step 1: Run the complete Step11 test file**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract.py -q
```

Expected: PASS.

- [ ] **Step 2: Run Ruff on changed Python files**

Run:

```bash
conda run -n mapping2 ruff check datapreparation/step11_extract.py tests/test_step11_extract.py
```

Expected: PASS with no Ruff violations.

- [ ] **Step 3: Run import smoke test**

Run:

```bash
conda run -n mapping2 python -c "from datapreparation import step11_extract; print(step11_extract.LULC_RETAINED_CLASSES)"
```

Expected output:

```text
(2, 11)
```

- [ ] **Step 4: Inspect the top Chinese comment block**

Open `datapreparation/step11_extract.py:1-30` and verify the comment block states:

- The output keeps only LULC `2` and `11`.
- AEF bands outside retained LULC pixels are written as nodata.
- Compression and overview constants are user-configurable.
- Tiles with no retained LULC pixels are not output.

If any bullet is missing, update the comment block and rerun Steps 1-2.

- [ ] **Step 5: Commit final polish if needed**

If Step 4 changed files, run:

```bash
git add datapreparation/step11_extract.py tests/test_step11_extract.py
git commit -m "docs: update step11 output mask notes"
```

If Step 4 made no changes, do not create an empty commit.

---

## Self-Review Notes

- Spec coverage:
  - Retained LULC classes: Tasks 2 and 3.
  - AEF synchronized nodata mask: Tasks 2 and 3.
  - No output when no retained pixels remain: Task 3.
  - Non-retained `128` values do not skip the tile: Tasks 2 and 3.
  - Configurable compression: Task 1.
  - Internal overviews: Task 4.
  - Chinese top comment consistency: Task 5.
- No new CLI arguments are introduced.
- No new source modules are introduced.
- All verification commands use `conda run -n mapping2`.
