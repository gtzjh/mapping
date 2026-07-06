# Step11 AEF Local VRT And Dequantization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Update Step11 AEF extraction so it reads local VRTs with local TIFF sources and writes final dequantized floating-point AEF values.

**Architecture:** Keep `datapreparation/step11_extract_from_AEF.py` as the single Step11 preprocessing module. Add focused helpers for local VRT discovery, temporary local-source VRT materialization, and final table dequantization; wire those helpers into the existing one-raster-at-a-time part parquet workflow.

**Tech Stack:** Python 3.12, pandas, NumPy, pyarrow parquet, rasterio, `xml.etree.ElementTree`, pytest, Ruff, Conda environment `mapping2`.

---

## Scope Check

This plan covers one subsystem: `datapreparation/step11_extract_from_AEF.py` and its focused tests in `tests/test_step11_extract_from_AEF.py`.

It builds on the current Step11 WGS84 prefilter and logging changes already present in the worktree. Preserve those changes. Do not stage or commit unrelated dirty files such as `datapreparation/step10_AEF_estimate.py` or deleted older data-clean docs.

Before implementation, run:

```bash
git status --short
```

Expected current dirty context includes:

```text
 M datapreparation/step10_AEF_estimate.py
 M datapreparation/step11_extract_from_AEF.py
 D docs/superpowers/plans/2026-07-04-data-clean-optional-negative-sampling.md
 D docs/superpowers/specs/2026-07-04-data-clean-optional-negative-sampling-design.md
 M tests/test_step11_extract_from_AEF.py
```

Only stage files explicitly named in each task. Before each commit, run:

```bash
git diff --cached --name-status
```

The staged file list must contain only files named in that task.

## File Structure

- Modify: `datapreparation/step11_extract_from_AEF.py`
  - Import `xml.etree.ElementTree`.
  - Update the top Chinese module comment from TIFF/raw-output wording to VRT/local-source/dequantized-output wording.
  - Keep `find_year_rasters(year)` as the existing public helper name, but make it return sorted local `.vrt` paths.
  - Add `year_tmp_vrt_dir(year)`.
  - Add `local_tiff_for_vrt(vrt_path)`.
  - Add `write_local_source_vrt(vrt_path, tmp_vrt_dir)`.
  - Add `AEF_DEQUANTIZATION_SCALE = 127.5`.
  - Add `dequantize_aef_band_values(df)`.
  - Update `process_year(year)` to rewrite each source VRT into `_tmp_<year>/vrt/` before extraction.
  - Update `finalize_year(tmp_dir, year, output_path)` to dequantize after deduplication and before writing final output.
- Modify: `tests/test_step11_extract_from_AEF.py`
  - Import `xml.etree.ElementTree` for VRT rewrite assertions.
  - Update path and log tests from TIFF wording to VRT wording.
  - Add tests for temporary local-source VRT rewriting.
  - Add tests for `process_year()` using temporary VRT paths.
  - Add tests for final output dequantization and nodata preservation.
- Read-only reference: `docs/superpowers/specs/2026-07-06-step11-aef-local-vrt-dequantization-design.md`.

---

### Task 1: Discover Local VRTs And Rewrite VRT Sources Locally

**Files:**
- Modify: `datapreparation/step11_extract_from_AEF.py`
- Modify: `tests/test_step11_extract_from_AEF.py`

- [ ] **Step 1: Add failing tests for VRT discovery and local-source VRT rewriting**

In `tests/test_step11_extract_from_AEF.py`, add this import near the other standard-library imports:

```python
import xml.etree.ElementTree as ET
```

Replace `test_find_year_rasters_returns_sorted_tiffs` with:

```python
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
```

Add these tests after the VRT discovery test:

```python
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
```

- [ ] **Step 2: Run the focused VRT helper tests and verify they fail**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract_from_AEF.py::test_find_year_rasters_returns_sorted_vrts \
  tests/test_step11_extract_from_AEF.py::test_year_tmp_vrt_dir_uses_year_tmp_directory \
  tests/test_step11_extract_from_AEF.py::test_local_tiff_for_vrt_returns_paired_tiff_path \
  tests/test_step11_extract_from_AEF.py::test_write_local_source_vrt_rewrites_vsis3_source_to_local_tiff \
  -q
```

Expected: FAIL because `find_year_rasters()` still returns `.tiff` paths and the new VRT helper functions do not exist.

- [ ] **Step 3: Implement VRT discovery and local-source VRT helpers**

In `datapreparation/step11_extract_from_AEF.py`, add this import near the other standard-library imports:

```python
import xml.etree.ElementTree as ET
```

Replace `find_year_rasters()` and add the three helper functions below `year_tmp_dir()`:

```python
def year_tmp_vrt_dir(year: int) -> Path:
    """返回指定年份的 Step11 临时 VRT 目录。"""
    return year_tmp_dir(year) / "vrt"


def find_year_rasters(year: int) -> list[Path]:
    """返回指定年份 AEF VRT 栅格，按路径排序。"""
    year_dir = AEF_DIR / str(year)
    if not year_dir.is_dir():
        return []
    return sorted(year_dir.rglob("*.vrt"))


def local_tiff_for_vrt(vrt_path: Path) -> Path:
    """返回本地 VRT 对应的同名 TIFF 路径。"""
    return vrt_path.with_suffix(".tiff")


def write_local_source_vrt(vrt_path: Path, tmp_vrt_dir: Path) -> Path:
    """将 VRT 的源数据改写为同目录本地 TIFF，并写入临时 VRT 目录。"""
    local_tiff = local_tiff_for_vrt(vrt_path)
    tree = ET.parse(vrt_path)
    root = tree.getroot()
    source_nodes = root.findall(".//SourceDataset")
    if not source_nodes:
        raise ValueError(f"VRT has no SourceDataset nodes: {vrt_path}")

    for source_node in source_nodes:
        source_node.text = str(local_tiff)
        source_node.set("relativeToVRT", "0")

    try:
        relative_vrt_path = vrt_path.relative_to(AEF_DIR)
    except ValueError:
        relative_vrt_path = Path(vrt_path.name)
    rewritten_path = tmp_vrt_dir / relative_vrt_path
    rewritten_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(rewritten_path, encoding="utf-8", xml_declaration=False)
    return rewritten_path
```

- [ ] **Step 4: Run the focused VRT helper tests and verify they pass**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract_from_AEF.py::test_find_year_rasters_returns_sorted_vrts \
  tests/test_step11_extract_from_AEF.py::test_year_tmp_vrt_dir_uses_year_tmp_directory \
  tests/test_step11_extract_from_AEF.py::test_local_tiff_for_vrt_returns_paired_tiff_path \
  tests/test_step11_extract_from_AEF.py::test_write_local_source_vrt_rewrites_vsis3_source_to_local_tiff \
  -q
```

Expected: PASS.

- [ ] **Step 5: Commit Task 1**

Run:

```bash
git add datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
git diff --cached --name-status
git commit -m "feat: use local AEF VRT sources"
```

Expected staged files:

```text
M	datapreparation/step11_extract_from_AEF.py
M	tests/test_step11_extract_from_AEF.py
```

---

### Task 2: Route Yearly Processing Through Temporary VRTs

**Files:**
- Modify: `datapreparation/step11_extract_from_AEF.py`
- Modify: `tests/test_step11_extract_from_AEF.py`

- [ ] **Step 1: Update process-year tests to use VRT filenames and assert temporary VRT routing**

In `test_process_year_warns_and_skips_missing_rasters`, change the final assertion to:

```python
assert "No AEF VRT files found" in log_file.read_text(encoding="utf-8")
```

Replace `test_process_year_writes_parts_finalizes_and_removes_tmp` with:

```python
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
    first_vrt = year_aef_dir / "a.vrt"
    second_vrt = year_aef_dir / "b.vrt"
    first_vrt.touch()
    second_vrt.touch()
    pd.DataFrame(
        [build_point_row("id-1"), build_point_row("id-2")],
        columns=step11.POINT_COLUMNS,
    ).to_parquet(input_dir / "global_2024.parquet")
    monkeypatch.setattr(step11, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)

    rewritten_paths: list[Path] = []

    def fake_write_local_source_vrt(vrt_path: Path, tmp_vrt_dir: Path) -> Path:
        rewritten_path = tmp_vrt_dir / vrt_path.name
        rewritten_path.parent.mkdir(parents=True, exist_ok=True)
        rewritten_path.touch()
        rewritten_paths.append(rewritten_path)
        return rewritten_path

    def fake_extract_raster_points(raster_path: Path, points: pd.DataFrame) -> pd.DataFrame:
        assert points.columns.tolist() == list(step11.POINT_COLUMNS)
        assert raster_path.parent == output_dir / "_tmp_2024" / "vrt"
        assert raster_path.suffix == ".vrt"
        if raster_path.name == "a.vrt":
            return pd.DataFrame([build_row("id-1", band_value=1)], columns=step11.OUTPUT_COLUMNS)
        return pd.DataFrame(
            [build_row("id-1", band_value=2), build_row("id-2", band_value=3)],
            columns=step11.OUTPUT_COLUMNS,
        )

    monkeypatch.setattr(step11, "write_local_source_vrt", fake_write_local_source_vrt)
    monkeypatch.setattr(step11, "extract_raster_points", fake_extract_raster_points)

    result = step11.process_year(2024)

    output = pd.read_parquet(output_dir / "global_2024.parquet")
    assert rewritten_paths == [
        output_dir / "_tmp_2024" / "vrt" / "a.vrt",
        output_dir / "_tmp_2024" / "vrt" / "b.vrt",
    ]
    assert output[step11.ID_COLUMN].tolist() == ["id-1", "id-2"]
    assert output.loc[output[step11.ID_COLUMN] == "id-1", "A00"].item() == 1
    assert result == step11.YearProcessResult(
        skipped=False,
        raster_count=2,
        skipped_rasters=0,
        part_rows=3,
        final_rows=2,
    )
    assert not (output_dir / "_tmp_2024").exists()
```

In `test_process_year_keeps_tmp_dir_on_unexpected_failure`, rename `raster_path` to `vrt_path`, create `a.vrt`, and keep the fake extraction function returning one row:

```python
    vrt_path = year_aef_dir / "a.vrt"
    vrt_path.touch()
```

In `test_process_year_warns_and_skips_bad_raster_but_continues`, rename the fixture files to `.vrt`:

```python
    bad_raster = year_aef_dir / "bad.vrt"
    good_raster = year_aef_dir / "good.vrt"
```

- [ ] **Step 2: Run the focused process-year tests and verify they fail**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract_from_AEF.py::test_process_year_warns_and_skips_missing_rasters \
  tests/test_step11_extract_from_AEF.py::test_process_year_writes_parts_from_temporary_vrts_finalizes_and_removes_tmp \
  tests/test_step11_extract_from_AEF.py::test_process_year_keeps_tmp_dir_on_unexpected_failure \
  tests/test_step11_extract_from_AEF.py::test_process_year_warns_and_skips_bad_raster_but_continues \
  -q
```

Expected: FAIL because `process_year()` still passes source raster paths directly to `extract_raster_points()` and the missing-raster log still says TIFF.

- [ ] **Step 3: Update `process_year()` to materialize temporary VRTs before extraction**

In `datapreparation/step11_extract_from_AEF.py`, update the missing-raster warning in `process_year()`:

```python
    rasters = find_year_rasters(year)
    if not rasters:
        LOGGER.warning("No AEF VRT files found for year=%s in %s; skipping", year, AEF_DIR / str(year))
        return YearProcessResult(
            skipped=True,
            raster_count=0,
            skipped_rasters=0,
            part_rows=0,
            final_rows=0,
        )
```

After `tmp_dir.mkdir(parents=True)`, add:

```python
    tmp_vrt_dir = year_tmp_vrt_dir(year)
```

Replace the start of the raster loop with:

```python
    for raster_path in rasters:
        try:
            extraction_path = write_local_source_vrt(raster_path, tmp_vrt_dir)
            part_df = extract_raster_points(extraction_path, points)
        except Exception as exc:
            skipped_rasters += 1
            LOGGER.warning(
                "Skipping raster after extraction error: %s; error=%s",
                raster_path,
                exc,
            )
            continue
```

Keep the existing `part_df.empty` branch and `write_part()` branch unchanged. Keep those log messages using `raster_path` so logs identify the original source VRT, not the temporary rewritten copy.

- [ ] **Step 4: Run the focused process-year tests and verify they pass**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract_from_AEF.py::test_process_year_warns_and_skips_missing_rasters \
  tests/test_step11_extract_from_AEF.py::test_process_year_writes_parts_from_temporary_vrts_finalizes_and_removes_tmp \
  tests/test_step11_extract_from_AEF.py::test_process_year_keeps_tmp_dir_on_unexpected_failure \
  tests/test_step11_extract_from_AEF.py::test_process_year_warns_and_skips_bad_raster_but_continues \
  -q
```

Expected: PASS.

- [ ] **Step 5: Commit Task 2**

Run:

```bash
git add datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
git diff --cached --name-status
git commit -m "feat: route step11 extraction through temporary VRTs"
```

Expected staged files:

```text
M	datapreparation/step11_extract_from_AEF.py
M	tests/test_step11_extract_from_AEF.py
```

---

### Task 3: Dequantize Final Yearly Output

**Files:**
- Modify: `datapreparation/step11_extract_from_AEF.py`
- Modify: `tests/test_step11_extract_from_AEF.py`

- [ ] **Step 1: Add focused dequantization tests**

Add this small test helper near `build_point_row()`:

```python
def dequantized(raw_value: int | float) -> float:
    return ((raw_value / 127.5) ** 2) * np.sign(raw_value)
```

Add this test near `test_drop_all_empty_band_rows_keeps_partial_missing_rows`:

```python
def test_dequantize_aef_band_values_converts_raw_values_and_preserves_missing() -> None:
    row = build_row("raw", band_value=0)
    row["A00"] = 127
    row["A01"] = -127
    row["A02"] = 0
    row["A03"] = np.nan
    raw = pd.DataFrame([row], columns=step11.OUTPUT_COLUMNS)

    result = step11.dequantize_aef_band_values(raw)

    assert np.isclose(result.loc[0, "A00"], dequantized(127))
    assert np.isclose(result.loc[0, "A01"], dequantized(-127))
    assert result.loc[0, "A02"] == 0.0
    assert pd.isna(result.loc[0, "A03"])
    assert raw.loc[0, "A00"] == 127
```

Add this test after `test_finalize_year_merges_parts_drops_empty_rows_and_deduplicates`:

```python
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

    output = pd.read_parquet(output_path)
    assert result == step11.YearFinalizeResult(part_rows=3, final_rows=2)
    assert output[step11.ID_COLUMN].tolist() == ["duplicate", "partial"]
    assert np.isclose(output.loc[output[step11.ID_COLUMN] == "duplicate", "A00"].item(), dequantized(127))
    assert np.isclose(output.loc[output[step11.ID_COLUMN] == "duplicate", "A63"].item(), dequantized(127))
    assert pd.isna(output.loc[output[step11.ID_COLUMN] == "partial", "A00"].item())
    assert output.loc[output[step11.ID_COLUMN] == "partial", "A01"].item() == 0.0
```

Update existing raw-output expectations:

In `test_finalize_year_merges_parts_drops_empty_rows_and_deduplicates`, replace:

```python
assert output.loc[output[step11.ID_COLUMN] == "duplicate", "A00"].item() == 11
```

with:

```python
assert np.isclose(output.loc[output[step11.ID_COLUMN] == "duplicate", "A00"].item(), dequantized(11))
```

In `test_process_year_writes_parts_from_temporary_vrts_finalizes_and_removes_tmp`, replace:

```python
assert output.loc[output[step11.ID_COLUMN] == "id-1", "A00"].item() == 1
```

with:

```python
assert np.isclose(output.loc[output[step11.ID_COLUMN] == "id-1", "A00"].item(), dequantized(1))
```

In `test_process_year_warns_and_skips_bad_raster_but_continues`, replace:

```python
assert output.loc[0, "A00"] == 5
```

with:

```python
assert np.isclose(output.loc[0, "A00"], dequantized(5))
```

- [ ] **Step 2: Run the focused dequantization tests and verify they fail**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract_from_AEF.py::test_dequantize_aef_band_values_converts_raw_values_and_preserves_missing \
  tests/test_step11_extract_from_AEF.py::test_finalize_year_dequantizes_after_deduplication_and_preserves_missing \
  tests/test_step11_extract_from_AEF.py::test_finalize_year_merges_parts_drops_empty_rows_and_deduplicates \
  -q
```

Expected: FAIL because `dequantize_aef_band_values()` does not exist and `finalize_year()` still writes raw values.

- [ ] **Step 3: Implement final-table dequantization**

In `datapreparation/step11_extract_from_AEF.py`, add this module-level constant below `AEF_NODATA`:

```python
# AEF README 指定的 int8 反量化缩放因子。
AEF_DEQUANTIZATION_SCALE = 127.5
```

Add this helper after `drop_all_empty_band_rows()`:

```python
def dequantize_aef_band_values(df: pd.DataFrame) -> pd.DataFrame:
    """将 AEF raw int8 波段列反量化为最终浮点值。"""
    result = df.loc[:, OUTPUT_COLUMNS].copy()
    raw_values = result.loc[:, BAND_COLUMNS].astype("float64")
    result.loc[:, BAND_COLUMNS] = (
        (raw_values / AEF_DEQUANTIZATION_SCALE) ** 2
    ) * np.sign(raw_values)
    return result
```

In `finalize_year()`, replace the final-table construction with:

```python
    final = (
        drop_all_empty_band_rows(combined)
        .drop_duplicates(subset=ID_COLUMN, keep="first")
        .loc[:, OUTPUT_COLUMNS]
        .reset_index(drop=True)
    )
    final = dequantize_aef_band_values(final)
```

- [ ] **Step 4: Run focused dequantization and affected process-year tests**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract_from_AEF.py::test_dequantize_aef_band_values_converts_raw_values_and_preserves_missing \
  tests/test_step11_extract_from_AEF.py::test_finalize_year_dequantizes_after_deduplication_and_preserves_missing \
  tests/test_step11_extract_from_AEF.py::test_finalize_year_merges_parts_drops_empty_rows_and_deduplicates \
  tests/test_step11_extract_from_AEF.py::test_process_year_writes_parts_from_temporary_vrts_finalizes_and_removes_tmp \
  tests/test_step11_extract_from_AEF.py::test_process_year_warns_and_skips_bad_raster_but_continues \
  -q
```

Expected: PASS.

- [ ] **Step 5: Commit Task 3**

Run:

```bash
git add datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
git diff --cached --name-status
git commit -m "feat: dequantize step11 AEF outputs"
```

Expected staged files:

```text
M	datapreparation/step11_extract_from_AEF.py
M	tests/test_step11_extract_from_AEF.py
```

---

### Task 4: Update Module Documentation And Run Full Verification

**Files:**
- Modify: `datapreparation/step11_extract_from_AEF.py`
- Modify: `tests/test_step11_extract_from_AEF.py`

- [ ] **Step 1: Update the Step11 Chinese module comment**

In `datapreparation/step11_extract_from_AEF.py`, update the top comment block so it matches the final behavior:

```python
"""
用途：
  为 Step11 从 AEF 年度 VRT 栅格提取样点特征提供入口、路径约定和日志配置。
核心流程：
  1. 按 YEARS 遍历需要处理的年份。
  2. 检查 Step4 年度样点和 AEF 年度 VRT 栅格；缺失时记录 warning 并跳过。
  3. 从 Step4 清洗结果读取年度样点；每张 AEF VRT 先改写为本地 TIFF 源的临时 VRT，再用 bounds 反算到 WGS84，经纬度粗筛候选点。
  4. 重投影候选点并抽取 raw int8 AEF 值到临时 part parquet。
  5. 合并年度临时 part，移除全波段缺失行，按 id 保留首条记录，反量化 AEF 波段后写出年度结果。
参考文档：
  docs/superpowers/specs/2026-07-05-step11-aef-extraction-design.md；
  docs/superpowers/specs/2026-07-06-step11-aef-bounds-prefilter-and-logging-design.md；
  docs/superpowers/specs/2026-07-06-step11-aef-local-vrt-dequantization-design.md；
  AEF README：https://source.coop/tge-labs/aef/README.md；
  AEF 年度栅格目录：/mnt/d/AEF/v1/annual。
输入目录与命名：
  sync/step4_clean/global_<year>.parquet；
  /mnt/d/AEF/v1/annual/<year>/**/*.vrt；
  同名本地 TIFF 作为临时 VRT 的 SourceDataset。
输出目录与命名：
  sync/step11_extract_from_AEF/global_<year>.parquet；
  sync/step11_extract_from_AEF/_tmp_<year>。
可配置参数：
  YEARS、INPUT_DIR、AEF_DIR、OUTPUT_DIR、LOG_FILE 及输入输出字段常量。
重要说明：
  1. 年度结果按 OUTPUT_COLUMNS 固定字段顺序写出；无 part 时写出显式字段类型的空 parquet。
  2. 栅格抽取只读取点所在像素，不做插值；AEF_NODATA 写为缺失。
  3. 临时 part 保存 raw int8 AEF 值；最终年度 parquet 只保存反量化后的浮点 AEF 值。
  4. 栅格抽取先用 WGS84 bbox 粗筛候选点，再用栅格 CRS bounds 和像元行列号做最终判断，避免全球点直接进入分区投影。
  5. 日志同时输出到 stderr 和 LOG_FILE；直接调用 process_year() 时也会初始化文件日志并及时 flush。
  6. 直接运行脚本不接收 CLI 参数。
"""
```

- [ ] **Step 2: Verify remaining TIFF wording is intentional**

Keep low-level `extract_raster_points()` tests using small temporary GeoTIFFs, because those tests validate generic rasterio sampling behavior and do not represent Step11 discovery. At this point, Task 1 and Task 2 have already renamed Step11 discovery/process fixtures and assertions that describe AEF input files.

Search:

```bash
rg -n "No AEF TIFF|sorted_tiffs|\\.tiff|TIFF" tests/test_step11_extract_from_AEF.py datapreparation/step11_extract_from_AEF.py
```

After Task 4, expected remaining `.tiff` matches are:

```text
datapreparation/step11_extract_from_AEF.py: local_tiff_for_vrt helper and local TIFF wording in the top comment
tests/test_step11_extract_from_AEF.py: local_tiff_for_vrt test, VRT rewrite test, and low-level write_test_raster/extract_raster_points raster fixtures
```

There must be no remaining `"No AEF TIFF files found"` log assertion or function name `test_find_year_rasters_returns_sorted_tiffs`.

- [ ] **Step 3: Run the complete Step11 test module**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py -q
```

Expected: PASS.

- [ ] **Step 4: Run Ruff on changed Python files**

Run:

```bash
conda run -n mapping2 python -m ruff check datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
```

Expected: PASS.

- [ ] **Step 5: Inspect final diff for scope and accidental staging**

Run:

```bash
git diff -- datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
git status --short
```

Expected:

- Step11 code changes match this plan.
- Test changes are limited to Step11 tests.
- Unrelated dirty files remain unstaged.

- [ ] **Step 6: Commit Task 4**

Run:

```bash
git add datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
git diff --cached --name-status
git commit -m "docs: align step11 AEF VRT extraction comments"
```

Expected staged files:

```text
M	datapreparation/step11_extract_from_AEF.py
M	tests/test_step11_extract_from_AEF.py
```

---

## Final Verification Checklist

After all tasks, run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py -q
conda run -n mapping2 python -m ruff check datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
git status --short
```

Expected results:

- The Step11 test module passes.
- Ruff passes on the changed Python files.
- `datapreparation/step11_extract_from_AEF.py` enumerates `.vrt` files.
- `process_year()` materializes temporary local-source VRTs before extraction.
- `finalize_year()` writes dequantized floating-point AEF values.
- The final git status still does not stage or commit unrelated dirty files.
