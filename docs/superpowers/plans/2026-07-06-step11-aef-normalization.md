# Step11 AEF Normalization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Step11 output complete, de-quantized, L2-normalized AEF embeddings and remove AEF-unneeded antimeridian candidate filtering.

**Architecture:** Keep Step11 as a single preprocessing script. Filter sampled raw raster rows with any `AEF_NODATA` before writing part parquet files, then prepare final embeddings in `prepare_aef_embeddings()` after yearly part merge and deduplication. Keep `finalize_year()` responsible for logging invalid-normalization row drops so the transform helper stays side-effect free.

**Tech Stack:** Python 3.12, pandas, NumPy, pyarrow parquet, rasterio, pytest, Ruff, Conda environment `mapping2`.

---

## File Structure

- Modify `datapreparation/step11_extract_from_AEF.py`
  - Update the top Chinese module comment.
  - Rename `dequantize_aef_band_values()` to `prepare_aef_embeddings()`.
  - Add L2 normalization and invalid-norm row filtering.
  - Move invalid-norm warning logging to `finalize_year()`.
  - Replace per-band NoData masking in `extract_raster_points()` with whole-row filtering.
  - Simplify `wgs84_candidate_mask()` to ordinary buffered bbox filtering.
- Modify `tests/test_step11_extract_from_AEF.py`
  - Update helper expectations for normalized outputs.
  - Replace old de-quantization tests with `prepare_aef_embeddings()` tests.
  - Update finalization tests for normalized output and invalid-norm warnings.
  - Remove antimeridian-specific tests.
  - Update extraction NoData tests to expect dropped rows.

## Pre-Flight

- [ ] **Step 1: Confirm the existing dirty files before editing**

Run:

```bash
git status --short
```

Expected: `datapreparation/step11_extract_from_AEF.py` may already be modified and `test_step11.py` may be untracked. Preserve both; do not revert unrelated local changes.

- [ ] **Step 2: Read the approved spec**

Run:

```bash
sed -n '1,220p' docs/superpowers/specs/2026-07-06-step11-aef-normalization-design.md
```

Expected: The spec says to use `prepare_aef_embeddings()`, remove per-band NoData masking, keep `drop_all_empty_band_rows()` in `finalize_year()` only as defensive cleanup, and log invalid-norm warnings from `finalize_year()`.

### Task 1: Update Embedding Preparation Tests

**Files:**
- Modify: `tests/test_step11_extract_from_AEF.py`
- Later implementation target: `datapreparation/step11_extract_from_AEF.py`

- [ ] **Step 1: Replace the scalar expectation helper with a normalized-row helper**

In `tests/test_step11_extract_from_AEF.py`, replace:

```python
def dequantized(raw_value: int | float) -> float:
    return ((raw_value / 127.5) ** 2) * np.sign(raw_value)
```

with:

```python
def normalized_dequantized(raw_values: list[int | float]) -> np.ndarray:
    values = np.asarray(raw_values, dtype="float64")
    dequantized_values = (
        (values / step11.AEF_DEQUANTIZATION_SCALE) ** 2
    ) * np.sign(values)
    norm = np.linalg.norm(dequantized_values)
    return dequantized_values / norm
```

- [ ] **Step 2: Replace the old dequantization test**

Replace `test_dequantize_aef_band_values_converts_raw_values_and_preserves_missing()` with:

```python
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
```

- [ ] **Step 3: Add invalid-norm transform test**

Immediately after the previous test, add:

```python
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
```

- [ ] **Step 4: Run focused tests and confirm they fail for the expected reason**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract_from_AEF.py::test_prepare_aef_embeddings_dequantizes_normalizes_and_preserves_input \
  tests/test_step11_extract_from_AEF.py::test_prepare_aef_embeddings_drops_non_normalizable_rows -q
```

Expected: FAIL because `step11.prepare_aef_embeddings` does not exist yet.

### Task 2: Implement `prepare_aef_embeddings()`

**Files:**
- Modify: `datapreparation/step11_extract_from_AEF.py`
- Test: `tests/test_step11_extract_from_AEF.py`

- [ ] **Step 1: Rename and implement the transform helper**

In `datapreparation/step11_extract_from_AEF.py`, replace the whole `dequantize_aef_band_values()` function with:

```python
def prepare_aef_embeddings(df: pd.DataFrame) -> pd.DataFrame:
    """将 AEF 原始整数波段值反量化并按行 L2 归一化为最终输出值。"""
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
        ],
        axis=1,
    )
    return result.loc[:, OUTPUT_COLUMNS].reset_index(drop=True)
```

The explicit `pd.Series(..., index=df.index)` avoids relying on a `RangeIndex`
when filtering point columns with `df.loc[valid_norms, ...]`.

- [ ] **Step 2: Update `finalize_year()` to call the new helper and log invalid norms**

In `finalize_year()`, replace:

```python
    final = dequantize_aef_band_values(final)
```

with:

```python
    pre_normalization_rows = len(final)
    final = prepare_aef_embeddings(final)
    invalid_norm_rows = pre_normalization_rows - len(final)
    if invalid_norm_rows:
        logger.warning(
            "Dropped %s Step11 AEF rows with non-normalizable embeddings for year=%s",
            invalid_norm_rows,
            year,
        )
```

- [ ] **Step 3: Run focused transform tests**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract_from_AEF.py::test_prepare_aef_embeddings_dequantizes_normalizes_and_preserves_input \
  tests/test_step11_extract_from_AEF.py::test_prepare_aef_embeddings_drops_non_normalizable_rows -q
```

Expected: PASS.

- [ ] **Step 4: Search for stale helper references**

Run:

```bash
rg -n "dequantize_aef_band_values|prepare_aef_embeddings" datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
```

Expected: `dequantize_aef_band_values` should not appear in code. `prepare_aef_embeddings` should appear in the implementation and updated tests.

### Task 3: Update Finalization Tests

**Files:**
- Modify: `tests/test_step11_extract_from_AEF.py`
- Test target: `datapreparation/step11_extract_from_AEF.py`

- [ ] **Step 1: Update merge/dedup finalization expectations**

In `test_finalize_year_merges_parts_drops_empty_rows_and_deduplicates()`, keep `empty_band_row` and remove `partial_missing_row` from the input. The function body should be:

```python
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
```

- [ ] **Step 2: Replace the old partial-missing finalization test**

Replace `test_finalize_year_dequantizes_after_deduplication_and_preserves_missing()` with:

```python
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
```

- [ ] **Step 3: Add finalization warning test**

After `test_finalize_year_normalizes_after_deduplication()`, add:

```python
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
```

- [ ] **Step 4: Run focused finalization tests**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract_from_AEF.py::test_finalize_year_merges_parts_drops_empty_rows_and_deduplicates \
  tests/test_step11_extract_from_AEF.py::test_finalize_year_normalizes_after_deduplication \
  tests/test_step11_extract_from_AEF.py::test_finalize_year_logs_invalid_norm_rows -q
```

Expected: PASS after Task 2 implementation is present.

### Task 4: Update NoData Extraction and Bbox Tests

**Files:**
- Modify: `tests/test_step11_extract_from_AEF.py`
- Later implementation target: `datapreparation/step11_extract_from_AEF.py`

- [ ] **Step 1: Update ordinary bbox test to include buffer behavior**

Replace `test_wgs84_candidate_mask_uses_normal_longitude_bounds()` with:

```python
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
```

- [ ] **Step 2: Delete antimeridian tests**

Delete these two test functions entirely, from each `def` line through its final
assertion:

```python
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
```

- [ ] **Step 3: Replace the per-band NoData extraction test**

Replace `test_extract_raster_points_reads_pixel_values_and_converts_nodata()` with:

```python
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
```

- [ ] **Step 4: Run focused tests and confirm bbox NoData failures before implementation**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract_from_AEF.py::test_wgs84_candidate_mask_uses_buffered_longitude_latitude_bounds \
  tests/test_step11_extract_from_AEF.py::test_extract_raster_points_reads_pixel_values_and_drops_any_nodata_pixel -q
```

Expected before Task 5 implementation: bbox test may pass if old logic covers the ordinary case; NoData test should FAIL because current code preserves the partial row as `NaN`.

### Task 5: Implement NoData Row Filtering and Plain Bbox Filtering

**Files:**
- Modify: `datapreparation/step11_extract_from_AEF.py`
- Test: `tests/test_step11_extract_from_AEF.py`

- [ ] **Step 1: Simplify `wgs84_candidate_mask()`**

Replace the whole `wgs84_candidate_mask()` body with:

```python
def wgs84_candidate_mask(
    points: pd.DataFrame,
    lon_min: float,
    lat_min: float,
    lon_max: float,
    lat_max: float,
    buffer: float = RASTER_WGS84_BOUNDS_BUFFER,
) -> pd.Series:
    """Return a coarse buffered WGS84 bbox mask for AEF rasters."""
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
```

- [ ] **Step 2: Replace per-band NoData masking in `extract_raster_points()`**

After `band_values` has been sampled and after the `except` block, replace:

```python
    band_df = pd.DataFrame(band_values, columns=BAND_COLUMNS)
    band_df = band_df.mask(band_df == AEF_NODATA)
    result = pd.concat(
        [
            candidate_points.loc[:, POINT_COLUMNS].reset_index(drop=True),
            band_df.reset_index(drop=True),
        ],
        axis=1,
    )
    return drop_all_empty_band_rows(result)
```

with:

```python
    valid_embedding_mask = ~(band_values == AEF_NODATA).any(axis=1)
    if not valid_embedding_mask.any():
        return empty_output_frame()

    candidate_points = candidate_points.loc[valid_embedding_mask].reset_index(drop=True)
    band_values = band_values[valid_embedding_mask]
    band_df = pd.DataFrame(band_values, columns=BAND_COLUMNS)
    result = pd.concat(
        [
            candidate_points.loc[:, POINT_COLUMNS].reset_index(drop=True),
            band_df.reset_index(drop=True),
        ],
        axis=1,
    )
    return result.loc[:, OUTPUT_COLUMNS]
```

- [ ] **Step 3: Run focused bbox and extraction tests**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract_from_AEF.py::test_wgs84_candidate_mask_uses_buffered_longitude_latitude_bounds \
  tests/test_step11_extract_from_AEF.py::test_extract_raster_points_reads_pixel_values_and_drops_any_nodata_pixel \
  tests/test_step11_extract_from_AEF.py::test_extract_raster_points_drops_all_nodata_rows -q
```

Expected: PASS.

`test_extract_raster_points_drops_all_nodata_rows` should not need code changes:
it already uses all-`AEF_NODATA` pixels, and the new whole-row filter still
returns an empty output frame. Keep it in this focused run as a compatibility
check.

- [ ] **Step 4: Search for deleted antimeridian test names**

Run:

```bash
rg -n "antimeridian|wraps_unbounded" tests/test_step11_extract_from_AEF.py datapreparation/step11_extract_from_AEF.py
```

Expected: no test names or antimeridian implementation comments remain. If the top module comment still mentions antimeridian, it will be updated in Task 6.

### Task 6: Update Process-Year Expectations and Module Documentation

**Files:**
- Modify: `tests/test_step11_extract_from_AEF.py`
- Modify: `datapreparation/step11_extract_from_AEF.py`

- [ ] **Step 1: Update process-year normalized output assertions**

In
`test_process_year_writes_parts_from_temporary_vrts_finalizes_and_removes_tmp`,
replace this current final-output assertion:

```python
assert np.isclose(
    output.loc[output[step11.ID_COLUMN] == "id-1", "A00"].item(),
    dequantized(1),
)
```

with:

```python
np.testing.assert_allclose(
    output.loc[output[step11.ID_COLUMN] == "id-1", list(step11.BAND_COLUMNS)]
    .iloc[0]
    .to_numpy(dtype="float64"),
    normalized_dequantized([1] * len(step11.BAND_COLUMNS)),
)
```

In `test_process_year_warns_and_skips_bad_raster_but_continues`, replace:

```python
assert np.isclose(output.loc[0, "A00"], dequantized(5))
```

with:

```python
np.testing.assert_allclose(
    output.loc[0, list(step11.BAND_COLUMNS)].to_numpy(dtype="float64"),
    normalized_dequantized([5] * len(step11.BAND_COLUMNS)),
)
```

- [ ] **Step 2: Delete the now-unused scalar dequantized test helper**

After Task 1 and this task replace all call sites with `normalized_dequantized()`,
delete the dead helper:

```python
def dequantized(raw_value: int | float) -> float:
    return ((raw_value / 127.5) ** 2) * np.sign(raw_value)
```

- [ ] **Step 3: Update the top Chinese module comment**

In `datapreparation/step11_extract_from_AEF.py`, update the opening comment so these lines are true:

```text
  4. 将候选点重投影到栅格 CRS，按 bounds 和像元行列号再次过滤后抽取 raw AEF 波段值；任一波段为 AEF_NODATA 的像素整行移除，写入临时 part parquet。
  5. 合并年度 part，移除防御性空波段行，按 id 保留首条记录，将 AEF 波段反量化并 L2 归一化后写出年度结果并删除临时目录。
```

Also update the important notes to include:

```text
  3. 栅格抽取只读取点所在像素，不做插值；任一 AEF_NODATA 会使整行 AEF 记录被移除，不输出部分缺失的 embedding。
  4. 临时 part 保存完整 raw AEF 整数值；最终年度 parquet 只保存反量化且 L2 归一化后的浮点 AEF 值。
  5. 反量化后无法得到有限正 L2 范数的记录会在最终合并阶段被移除并记录 warning。
```

Keep the comment within the existing Chinese block and avoid adding long background explanation.

- [ ] **Step 4: Run all Step11 tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py -q
```

Expected: PASS.

### Task 7: Final Verification and Cleanup

**Files:**
- Verify: `datapreparation/step11_extract_from_AEF.py`
- Verify: `tests/test_step11_extract_from_AEF.py`

- [ ] **Step 1: Run Ruff on changed Python files**

Run:

```bash
conda run -n mapping2 ruff check datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
```

Expected: PASS with no Ruff errors.

- [ ] **Step 2: Run final Step11 pytest**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py
```

Expected: PASS for the full Step11 test file.

- [ ] **Step 3: Inspect final diff**

Run:

```bash
git diff -- datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
```

Expected: Diff only contains Step11 AEF normalization, NoData row filtering, plain bbox filtering, test updates, and top Chinese comment updates. It must preserve unrelated local edits such as the existing `INPUT_DIR` and `LOG_FILE` changes unless the user explicitly asks otherwise.

- [ ] **Step 4: Python completion review**

Review only Python files changed for this task:

- `datapreparation/step11_extract_from_AEF.py`
- `tests/test_step11_extract_from_AEF.py`

Checklist:

- `prepare_aef_embeddings()` name matches all call sites.
- The transform helper has no logging side effects.
- `finalize_year()` logs invalid-norm row drops exactly once per year finalization call.
- `extract_raster_points()` does not create per-band `NaN` from `AEF_NODATA`.
- `wgs84_candidate_mask()` no longer contains longitude wrapping or antimeridian branches.
- The top Chinese comment matches the actual behavior.

- [ ] **Step 5: Commit implementation**

Run:

```bash
git add datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
git commit -m "feat: normalize step11 aef embeddings"
```

Expected: commit includes only implementation and test changes for Step11. Do not add untracked `test_step11.py` unless the user explicitly asks for it.

## Self-Review

- Spec coverage:
  - L2 normalization is covered by Tasks 1, 2, 3, and 7.
  - Whole-row NoData filtering is covered by Tasks 4 and 5.
  - Removal of antimeridian handling is covered by Tasks 4 and 5.
  - Invalid norm warning ownership is covered by Tasks 2 and 3.
  - Chinese module comment update is covered by Task 6.
  - Required `mapping2` verification is covered by Tasks 6 and 7.
- Placeholder scan: no `TBD`, `TODO`, or unspecified "write tests" steps are used.
- Type consistency:
  - The new function name is `prepare_aef_embeddings()` in tests, implementation, and finalization call sites.
  - The normalized expectation helper returns `np.ndarray` and is used only in tests.
  - Commands use `conda run -n mapping2` for Python test and lint execution.
