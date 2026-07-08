# Step11 LULC-First Mask Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Step11 skip expensive AEF reads and 65-band writes for windows that cannot contain retained LULC output pixels, while preserving the full 65-band GeoTIFF contract.

**Architecture:** Add small mask helpers that separate LULC-only prefiltering, AEF validity, and final output masking. Add a per-window processor that reads the aligned LULC mosaic first, returns early when no output pixel can survive, and let `process_aef_tile()` delegate each destination window to that processor.

**Tech Stack:** Python, NumPy, Rasterio, WarpedVRT, pytest, Ruff, Conda environment `mapping2`.

---

## Context And Constraints

- Spec: `docs/superpowers/specs/2026-07-08-step11-lulc-first-mask-optimization-design.md`
- Existing module: `datapreparation/step11_extract.py`
- Existing tests: `tests/test_step11_extract.py`
- Repository rule: every test, lint, or Python check must run through `conda run -n mapping2`.
- Repository rule: because `datapreparation/step11_extract.py` is under `datapreparation/`, re-check and update the top Chinese module comment after changing behavior.
- Do not add CLI arguments.
- Do not change output dtype, nodata, retained classes, output directory, candidate ordering, compression settings, or the 65-band output layout.
- At plan-writing time, the workspace already had uncommitted changes in `datapreparation/step11_extract.py` and `tests/test_step11_extract.py`. Before committing during execution, inspect `git diff` and avoid accidentally staging unrelated user work.

## File Structure

- Modify: `datapreparation/step11_extract.py`
  - Update the top Chinese comment block to mention LULC-first window prefiltering.
  - Add `retained_lulc_mask()`, `final_keep_mask()`, and `mask_output_window()`.
  - Keep `mask_output_with_retained_lulc_classes()` as a compatibility wrapper around the new helpers.
  - Add `process_output_window()` to own the LULC-first per-window flow.
  - Update `process_aef_tile()` to call `process_output_window()`.
- Modify: `tests/test_step11_extract.py`
  - Add helper-level tests for retained mask and final keep mask.
  - Add unit tests proving `process_output_window()` skips AEF reads and writes when no final pixel can survive.
  - Add a process-level delegation test for `process_aef_tile()`.
  - Add an integration test proving skipped windows reopen as `OUTPUT_NODATA`.

---

### Task 1: Split Final Mask Logic Into Focused Helpers

**Files:**
- Modify: `tests/test_step11_extract.py`
- Modify: `datapreparation/step11_extract.py`

- [ ] **Step 1: Add failing helper tests**

Insert these tests in `tests/test_step11_extract.py` after `test_read_lulc_mosaic_rejects_values_outside_int8_class_range()` and before `test_mask_output_with_retained_lulc_classes_masks_lulc_and_aef()`:

```python
def test_retained_lulc_mask_keeps_only_configured_classes() -> None:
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


def test_final_keep_mask_requires_retained_lulc_and_all_aef_bands_valid() -> None:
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
```

- [ ] **Step 2: Run helper tests and verify they fail**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_retained_lulc_mask_keeps_only_configured_classes \
  tests/test_step11_extract.py::test_final_keep_mask_requires_retained_lulc_and_all_aef_bands_valid \
  -q
```

Expected: FAIL because `retained_lulc_mask` and `final_keep_mask` do not exist yet.

- [ ] **Step 3: Add focused mask helpers**

In `datapreparation/step11_extract.py`, replace the current `mask_output_with_retained_lulc_classes()` helper with this block:

```python
def retained_lulc_mask(lulc_window: np.ndarray) -> np.ndarray:
    """返回 LULC 保留类别对应的布尔掩膜。"""
    retained = np.zeros(lulc_window.shape, dtype=bool)
    for retained_class in LULC_RETAINED_CLASSES:
        retained |= lulc_window == retained_class
    return retained


def final_keep_mask(aef_window: np.ndarray, retained_lulc: np.ndarray) -> np.ndarray:
    """合并 LULC 保留类别掩膜与 AEF 64 波段有效性。"""
    aef_valid = (aef_window != AEF_NODATA).all(axis=0)
    return retained_lulc & aef_valid


def mask_output_window(
    aef_window: np.ndarray,
    lulc_window: np.ndarray,
    keep: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """按最终保留掩膜同步掩膜 AEF 与 LULC 输出窗口。"""
    masked_aef = np.where(keep, aef_window, OUTPUT_NODATA)
    masked_lulc = np.where(keep, lulc_window, OUTPUT_NODATA)
    return masked_aef, masked_lulc


def mask_output_with_retained_lulc_classes(
    aef_window: np.ndarray,
    lulc_window: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """仅保留 LULC 指定类别覆盖的像元，并同步掩膜 AEF 与 LULC。"""
    retained_lulc = retained_lulc_mask(lulc_window)
    keep = final_keep_mask(aef_window, retained_lulc)
    return mask_output_window(aef_window, lulc_window, keep)
```

- [ ] **Step 4: Run helper and existing mask tests**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_retained_lulc_mask_keeps_only_configured_classes \
  tests/test_step11_extract.py::test_final_keep_mask_requires_retained_lulc_and_all_aef_bands_valid \
  tests/test_step11_extract.py::test_mask_output_with_retained_lulc_classes_masks_lulc_and_aef \
  tests/test_step11_extract.py::test_validate_lulc_class_range_allows_non_retained_values_after_mask \
  -q
```

Expected: PASS.

- [ ] **Step 5: Commit helper split**

Only commit if the working tree contains no unrelated user changes, or after the user confirms those changes should be included.

```bash
git diff -- datapreparation/step11_extract.py tests/test_step11_extract.py
git add datapreparation/step11_extract.py tests/test_step11_extract.py
git commit -m "refactor: split step11 retained mask helpers"
```

---

### Task 2: Add LULC-First Per-Window Processor

**Files:**
- Modify: `tests/test_step11_extract.py`
- Modify: `datapreparation/step11_extract.py`

- [ ] **Step 1: Add failing unit tests for window-level skip behavior**

Insert these tests in `tests/test_step11_extract.py` after `test_validate_lulc_class_range_allows_non_retained_values_after_mask()`:

```python
def test_process_output_window_skips_aef_read_when_lulc_has_no_retained_classes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = rasterio.windows.Window(0, 0, 2, 2)

    monkeypatch.setattr(
        step11,
        "read_lulc_mosaic",
        lambda lulc_vrts, window: np.array([[1, 3], [0, 4]], dtype=np.int16),
    )

    class AefDataset:
        def read(self, *, window: rasterio.windows.Window) -> np.ndarray:
            raise AssertionError("AEF read should be skipped")

    class Output:
        def write(
            self,
            data: np.ndarray,
            indexes: int | list[int],
            window: rasterio.windows.Window,
        ) -> None:
            raise AssertionError("output write should be skipped")

    result = step11.process_output_window(AefDataset(), [], Output(), window)

    assert result is False


def test_process_output_window_skips_write_when_aef_nodata_removes_retained_pixels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = rasterio.windows.Window(0, 0, 2, 2)

    monkeypatch.setattr(
        step11,
        "read_lulc_mosaic",
        lambda lulc_vrts, window: np.array([[2, 11], [2, 11]], dtype=np.int16),
    )

    class AefDataset:
        def __init__(self) -> None:
            self.read_calls = 0

        def read(self, *, window: rasterio.windows.Window) -> np.ndarray:
            self.read_calls += 1
            return np.full((64, 2, 2), step11.AEF_NODATA, dtype=np.int16)

    class Output:
        def write(
            self,
            data: np.ndarray,
            indexes: int | list[int],
            window: rasterio.windows.Window,
        ) -> None:
            raise AssertionError("output write should be skipped")

    aef_dataset = AefDataset()

    result = step11.process_output_window(aef_dataset, [], Output(), window)

    assert result is False
    assert aef_dataset.read_calls == 1


def test_process_output_window_writes_masked_data_when_final_keep_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = rasterio.windows.Window(0, 0, 2, 2)

    monkeypatch.setattr(
        step11,
        "read_lulc_mosaic",
        lambda lulc_vrts, window: np.array([[2, 3], [11, 0]], dtype=np.int16),
    )

    class AefDataset:
        def read(self, *, window: rasterio.windows.Window) -> np.ndarray:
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
```

- [ ] **Step 2: Run window processor tests and verify they fail**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_process_output_window_skips_aef_read_when_lulc_has_no_retained_classes \
  tests/test_step11_extract.py::test_process_output_window_skips_write_when_aef_nodata_removes_retained_pixels \
  tests/test_step11_extract.py::test_process_output_window_writes_masked_data_when_final_keep_exists \
  -q
```

Expected: FAIL because `process_output_window` does not exist yet.

- [ ] **Step 3: Implement the window processor**

Add this helper in `datapreparation/step11_extract.py` after `mask_output_with_retained_lulc_classes()` and before `cleanup_failed_tile_outputs()`:

```python
def process_output_window(
    aef_dataset: rasterio.io.DatasetReader,
    lulc_vrts: list[WarpedVRT],
    output: rasterio.io.DatasetWriter,
    window: rasterio.windows.Window,
) -> bool:
    """处理单个输出窗口；仅在存在最终保留像元时读取 AEF 并写出。"""
    lulc_window = read_lulc_mosaic(lulc_vrts, window)
    retained_lulc = retained_lulc_mask(lulc_window)
    if not retained_lulc.any():
        return False

    aef_window = aef_dataset.read(window=window)
    keep = final_keep_mask(aef_window, retained_lulc)
    if not keep.any():
        return False

    masked_aef_window, masked_lulc_window = mask_output_window(
        aef_window,
        lulc_window,
        keep,
    )
    validate_lulc_class_range(masked_lulc_window)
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
    return True
```

- [ ] **Step 4: Run window processor tests**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_process_output_window_skips_aef_read_when_lulc_has_no_retained_classes \
  tests/test_step11_extract.py::test_process_output_window_skips_write_when_aef_nodata_removes_retained_pixels \
  tests/test_step11_extract.py::test_process_output_window_writes_masked_data_when_final_keep_exists \
  -q
```

Expected: PASS.

- [ ] **Step 5: Commit window processor**

Only commit if the working tree contains no unrelated user changes, or after the user confirms those changes should be included.

```bash
git diff -- datapreparation/step11_extract.py tests/test_step11_extract.py
git add datapreparation/step11_extract.py tests/test_step11_extract.py
git commit -m "feat: add lulc-first step11 window processor"
```

---

### Task 3: Delegate Tile Window Processing To The New Processor

**Files:**
- Modify: `tests/test_step11_extract.py`
- Modify: `datapreparation/step11_extract.py`

- [ ] **Step 1: Add failing delegation test**

Insert this test in `tests/test_step11_extract.py` after `test_process_aef_tile_uses_rewritten_vrt_and_logs_candidate_count()`:

```python
def test_process_aef_tile_delegates_each_window_to_output_window_processor(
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
        block_size: int = step11.OUTPUT_BLOCK_SIZE,
    ) -> Iterator[rasterio.windows.Window]:
        assert width == 2
        assert height == 2
        yield from windows

    calls: list[tuple[int, int, rasterio.windows.Window]] = []

    def fake_process_output_window(
        aef_dataset: rasterio.io.DatasetReader,
        lulc_vrts: list[rasterio.vrt.WarpedVRT],
        output: rasterio.io.DatasetWriter,
        window: rasterio.windows.Window,
    ) -> bool:
        calls.append((aef_dataset.width, len(lulc_vrts), window))
        return len(calls) == 1

    monkeypatch.setattr(step11, "destination_windows", fake_destination_windows)
    monkeypatch.setattr(step11, "process_output_window", fake_process_output_window)

    result = step11.process_aef_tile(vrt_path, 2024, [lulc_path], tmp_path / "tmp_vrt")

    assert result.written is True
    assert calls == [
        (2, 1, windows[0]),
        (2, 1, windows[1]),
    ]
```

- [ ] **Step 2: Run delegation test and verify it fails**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_process_aef_tile_delegates_each_window_to_output_window_processor \
  -q
```

Expected: FAIL because `process_aef_tile()` still performs the old inline per-window read/mask/write flow and does not call `process_output_window()`.

- [ ] **Step 3: Replace inline per-window processing in `process_aef_tile()`**

In `datapreparation/step11_extract.py`, replace this old block inside the `for window in destination_windows(width=aef_dataset.width, height=aef_dataset.height)` loop:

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

with this LULC-first delegation:

```python
if process_output_window(aef_dataset, lulc_vrts, output, window):
    has_valid_lulc = True
```

- [ ] **Step 4: Update the top Chinese module comment**

In `datapreparation/step11_extract.py`, update the core-flow line that currently says the module writes AEF and LULC by fixed windows. Use this wording:

```text
  5. 按固定窗口先用 LULC 2/11 预筛选，仅对存在最终保留像元的窗口写出 AEF 与 LULC，其余读出为 -128。
```

Keep the top comment block concise and within the existing structure.

- [ ] **Step 5: Run delegation and process-level tests**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_process_aef_tile_delegates_each_window_to_output_window_processor \
  tests/test_step11_extract.py::test_process_aef_tile_writes_retained_class_masked_output \
  tests/test_step11_extract.py::test_process_aef_tile_writes_when_invalid_lulc_is_masked_by_aef_nodata \
  tests/test_step11_extract.py::test_process_aef_tile_skips_when_no_retained_lulc_after_masks \
  tests/test_step11_extract.py::test_process_aef_tile_allows_non_retained_lulc_value_ge_128 \
  -q
```

Expected: PASS.

- [ ] **Step 6: Commit tile delegation**

Only commit if the working tree contains no unrelated user changes, or after the user confirms those changes should be included.

```bash
git diff -- datapreparation/step11_extract.py tests/test_step11_extract.py
git add datapreparation/step11_extract.py tests/test_step11_extract.py
git commit -m "feat: skip step11 aef reads for empty lulc windows"
```

---

### Task 4: Prove Skipped Output Windows Reopen As Nodata

**Files:**
- Modify: `tests/test_step11_extract.py`

- [ ] **Step 1: Add skipped-window readback test**

Insert this test in `tests/test_step11_extract.py` after `test_process_aef_tile_writes_retained_class_masked_output()`:

```python
def test_process_aef_tile_skipped_windows_reopen_as_output_nodata(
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
        np.array([[[2, 3], [11, 4]]], dtype=np.uint8),
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=0,
    )

    def two_column_windows(
        *,
        width: int,
        height: int,
        block_size: int = step11.OUTPUT_BLOCK_SIZE,
    ) -> Iterator[rasterio.windows.Window]:
        assert width == 2
        assert height == 2
        yield rasterio.windows.Window(0, 0, 1, 2)
        yield rasterio.windows.Window(1, 0, 1, 2)

    monkeypatch.setattr(step11, "destination_windows", two_column_windows)

    result = step11.process_aef_tile(vrt_path, 2024, [lulc_path], tmp_path / "tmp_vrt")

    assert result.written is True
    with rasterio.open(result.output_path) as output:
        assert output.read(65).tolist() == [
            [step11.OUTPUT_NODATA, step11.OUTPUT_NODATA],
            [11, step11.OUTPUT_NODATA],
        ]
        all_aef_bands = output.read(indexes=list(range(1, 65)))
        assert (all_aef_bands[:, :, 1] == step11.OUTPUT_NODATA).all()
```

- [ ] **Step 2: Run skipped-window test**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_process_aef_tile_skipped_windows_reopen_as_output_nodata \
  -q
```

Expected: PASS. This confirms that the second destination window, which has no retained LULC classes, reopens as `OUTPUT_NODATA` without explicit writes.

- [ ] **Step 3: Run all Step11 extract tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract.py -q
```

Expected: PASS.

- [ ] **Step 4: Commit nodata readback coverage**

Only commit if the working tree contains no unrelated user changes, or after the user confirms those changes should be included.

```bash
git diff -- tests/test_step11_extract.py
git add tests/test_step11_extract.py
git commit -m "test: cover step11 skipped window nodata readback"
```

---

### Task 5: Final Verification And Python Review

**Files:**
- Review: `datapreparation/step11_extract.py`
- Review: `tests/test_step11_extract.py`

- [ ] **Step 1: Inspect the final diff**

Run:

```bash
git diff -- datapreparation/step11_extract.py tests/test_step11_extract.py
```

Expected: The diff only contains the LULC-first mask optimization, its tests, and the top Chinese comment update.

- [ ] **Step 2: Run full focused test suite**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract.py -q
```

Expected: PASS.

- [ ] **Step 3: Run Ruff**

Run:

```bash
conda run -n mapping2 ruff check datapreparation/step11_extract.py tests/test_step11_extract.py
```

Expected: PASS.

- [ ] **Step 4: Run import smoke check**

Run:

```bash
conda run -n mapping2 python -c "from datapreparation import step11_extract; print(step11_extract.LULC_RETAINED_CLASSES)"
```

Expected output:

```text
(2, 11)
```

- [ ] **Step 5: Python completion review**

Review only Python files changed by this implementation:

- `datapreparation/step11_extract.py`
- `tests/test_step11_extract.py`

Check:

- `process_aef_tile()` preserves tile-level error isolation and temporary-output replacement.
- `process_output_window()` returns `True` only after it writes a final retained pixel window.
- `validate_lulc_class_range()` still validates only values that survive final masking.
- Top-level configurable constants remain at the top of `datapreparation/step11_extract.py`.
- The top Chinese module comment matches the optimized flow.
- No command-line arguments or new dependencies were added.

- [ ] **Step 6: Final commit**

Only commit if earlier task commits were skipped and the user confirms the current code/test diff should be committed.

```bash
git diff -- datapreparation/step11_extract.py tests/test_step11_extract.py
git add datapreparation/step11_extract.py tests/test_step11_extract.py
git commit -m "feat: optimize step11 lulc mask extraction"
```

---

## Plan Self-Review

- Spec coverage: The plan covers LULC-first reads, AEF read/write skipping, unchanged 65-band output semantics, skipped-window nodata readback, error handling preservation, tests, and required `mapping2` verification.
- Placeholder scan: No placeholder markers or incomplete steps remain.
- Type consistency: Helper names are consistent across tests and implementation: `retained_lulc_mask`, `final_keep_mask`, `mask_output_window`, `process_output_window`, and existing `mask_output_with_retained_lulc_classes`.
- Scope check: The plan is limited to `datapreparation/step11_extract.py` and `tests/test_step11_extract.py`; it does not change compression, overview behavior, parallelism, candidate discovery, or output format.
