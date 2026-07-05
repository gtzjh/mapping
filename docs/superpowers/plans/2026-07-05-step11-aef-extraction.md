# Step11 AEF Extraction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `datapreparation/step11_extract_from_AEF.py` so it extracts 64 AEF raster band values for configured yearly Step4 points and writes yearly parquet outputs.

**Architecture:** Implement a focused single-file Step11 script. It reads yearly Step4 points, processes local AEF GeoTIFFs one at a time with `rasterio`, writes per-raster temporary part parquet files to release memory, then finalizes each year by dropping empty band rows, deduplicating by `id`, overwriting the yearly output, and deleting temporary files.

**Tech Stack:** Python 3.12, pandas, pyarrow parquet, rasterio, NumPy, pytest, ruff, repository Conda environment `mapping2`.

---

## File Structure

- Modify `environment.yml`: add `rasterio` as a conda-forge dependency.
- Replace `datapreparation/step11_extract_from_AEF.py`: implement the Step11 script described in the design spec.
- Create `tests/test_step11_extract_from_AEF.py`: focused unit tests using temporary parquet files and monkeypatching; no real 38G AEF rasters.
- Reference only: `docs/superpowers/specs/2026-07-05-step11-aef-extraction-design.md`.

## Task 1: Dependency, Module Skeleton, Paths, Logging

**Files:**
- Modify: `environment.yml`
- Modify: `datapreparation/step11_extract_from_AEF.py`
- Create: `tests/test_step11_extract_from_AEF.py`

- [ ] **Step 1: Write failing tests for constants, paths, and logging**

Create `tests/test_step11_extract_from_AEF.py` with this initial content:

```python
from __future__ import annotations

import logging
from pathlib import Path

from datapreparation import step11_extract_from_AEF as step11


def test_years_is_tuple() -> None:
    assert isinstance(step11.YEARS, tuple)
    assert step11.YEARS == (2024,)


def test_output_tmp_and_log_paths_are_named_from_project_root(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(step11, "PROJECT_ROOT", tmp_path)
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


def test_setup_logging_creates_log_directory(monkeypatch, tmp_path: Path) -> None:
    log_file = tmp_path / "sync" / "step10_AEF_download" / "step11_extract_from_AEF.log"
    monkeypatch.setattr(step11, "LOG_FILE", log_file)

    logger = logging.getLogger("test_step11_logging")
    logger.handlers.clear()
    logger.propagate = False

    step11.setup_logging(logger)

    assert log_file.parent.exists()
    assert len(logger.handlers) == 2
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py -q
```

Expected: FAIL because `YEARS`, path helpers, and `setup_logging` are not implemented.

- [ ] **Step 3: Add `rasterio` to the Conda environment file**

Modify `environment.yml` dependencies by adding `rasterio` near the other geospatial packages:

```yaml
  - geopandas
  - shapely
  - pyogrio
  - rasterio
```

Then update the local environment so verification can import `rasterio`:

```bash
conda env update -n mapping2 -f environment.yml
```

Expected: command exits 0. If the environment already has `rasterio`, Conda reports no package changes or a small update.

- [ ] **Step 4: Implement the minimal module skeleton**

Replace `datapreparation/step11_extract_from_AEF.py` with this skeleton:

```python
"""
用途：
  从 Step4 清洗后的逐年点数据中读取 id、年份和经纬度，并从本地 AEF 年度 GeoTIFF
  影像中提取 A00-A63 共 64 个波段的点位值。
核心流程：
  1. 按 YEARS 指定年份读取 sync/step4_clean/global_<year>.parquet。
  2. 按路径顺序遍历 /mnt/d/AEF/v1/annual/<year>/ 下的 .tiff 影像。
  3. 每张影像独立筛选覆盖点并提取点所在像素的 64 个波段值，不做插值。
  4. 每张影像的有效结果先写到年度临时目录，年度完成后合并、去空、按 id 去重。
  5. 覆盖写出 sync/step11_extract_from_AEF/global_<year>.parquet。
参考文档：
  docs/superpowers/specs/2026-07-05-step11-aef-extraction-design.md。
输入目录与命名：
  sync/step4_clean/global_<year>.parquet；
  /mnt/d/AEF/v1/annual/<year>/**/*.tiff。
输出目录与命名：
  sync/step11_extract_from_AEF/global_<year>.parquet；
  运行日志 sync/step10_AEF_download/step11_extract_from_AEF.log。
可配置参数：
  YEARS、INPUT_DIR、AEF_DIR、OUTPUT_DIR、LOG_FILE、AEF_NODATA。
重要说明：
  只输出成功提取的点；NoData 值 -128 写为缺失；最终列仅包含
  id、year、decimalLatitude、decimalLongitude、A00-A63。
"""

from __future__ import annotations

import logging
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 要处理的年份；按 tuple 顺序逐年运行。
YEARS = (2024,)

# Step4 清洗点位输入目录，文件名为 global_<year>.parquet。
INPUT_DIR = PROJECT_ROOT / "sync" / "step4_clean"

# AEF 本地年度影像根目录，下面按 <year>/.../*.tiff 组织。
AEF_DIR = Path("/mnt/d/AEF/v1/annual")

# Step11 年度结果输出目录。
OUTPUT_DIR = PROJECT_ROOT / "sync" / "step11_extract_from_AEF"

# Step11 日志文件位置。
LOG_FILE = PROJECT_ROOT / "sync" / "step10_AEF_download" / "step11_extract_from_AEF.log"

ID_COLUMN = "id"
YEAR_COLUMN = "year"
LAT_COLUMN = "decimalLatitude"
LON_COLUMN = "decimalLongitude"
POINT_COLUMNS = (ID_COLUMN, YEAR_COLUMN, LAT_COLUMN, LON_COLUMN)
BAND_COLUMNS = tuple(f"A{i:02d}" for i in range(64))
OUTPUT_COLUMNS = POINT_COLUMNS + BAND_COLUMNS

# AEF 影像中的 NoData 哨兵值。
AEF_NODATA = -128

LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
LOGGER = logging.getLogger(__name__)


def setup_logging(logger: logging.Logger = LOGGER) -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False

    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)


def year_input_path(year: int) -> Path:
    return INPUT_DIR / f"global_{year}.parquet"


def year_output_path(year: int) -> Path:
    return OUTPUT_DIR / f"global_{year}.parquet"


def year_tmp_dir(year: int) -> Path:
    return OUTPUT_DIR / f"_tmp_{year}"


def main() -> None:
    setup_logging()
    LOGGER.info("Step11 AEF extraction starting for years: %s", YEARS)


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run tests to verify Task 1 passes**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py -q
```

Expected: PASS for 3 tests.

- [ ] **Step 6: Run focused ruff**

Run:

```bash
conda run -n mapping2 python -m ruff check datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
```

Expected: PASS.

- [ ] **Step 7: Commit Task 1**

Run:

```bash
git add environment.yml datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
git commit -m "feat: scaffold step11 AEF extraction"
```

Expected: commit succeeds.

## Task 2: Finalization, Empty Outputs, NoData Cleanup, Deduplication

**Files:**
- Modify: `datapreparation/step11_extract_from_AEF.py`
- Modify: `tests/test_step11_extract_from_AEF.py`

- [ ] **Step 1: Add failing tests for finalization behavior**

Append these tests to `tests/test_step11_extract_from_AEF.py`:

```python
import pandas as pd


def build_row(
    row_id: str,
    year: int = 2024,
    lat: float = 1.0,
    lon: float = 2.0,
    band_value: object = 7,
) -> dict[str, object]:
    row = {
        step11.ID_COLUMN: row_id,
        step11.YEAR_COLUMN: year,
        step11.LAT_COLUMN: lat,
        step11.LON_COLUMN: lon,
    }
    row.update({band: band_value for band in step11.BAND_COLUMNS})
    return row


def test_drop_all_empty_band_rows_keeps_partial_missing_rows() -> None:
    full = build_row("full", band_value=1)
    partial = build_row("partial", band_value=2)
    partial["A00"] = pd.NA
    empty = build_row("empty", band_value=pd.NA)
    df = pd.DataFrame([full, partial, empty], columns=step11.OUTPUT_COLUMNS)

    result = step11.drop_all_empty_band_rows(df)

    assert result[step11.ID_COLUMN].tolist() == ["full", "partial"]


def test_finalize_year_merges_parts_drops_empty_rows_and_deduplicates(
    tmp_path: Path,
) -> None:
    tmp_dir = tmp_path / "_tmp_2024"
    tmp_dir.mkdir()
    output_path = tmp_path / "global_2024.parquet"

    first_duplicate = build_row("dup", band_value=1)
    second_duplicate = build_row("dup", band_value=2)
    unique = build_row("unique", band_value=3)
    empty = build_row("empty", band_value=pd.NA)

    pd.DataFrame([first_duplicate, empty], columns=step11.OUTPUT_COLUMNS).to_parquet(
        tmp_dir / "part_000000.parquet",
        index=False,
    )
    pd.DataFrame([second_duplicate, unique], columns=step11.OUTPUT_COLUMNS).to_parquet(
        tmp_dir / "part_000001.parquet",
        index=False,
    )

    result = step11.finalize_year(tmp_dir, 2024, output_path)

    written = pd.read_parquet(output_path)
    assert result == step11.YearFinalizeResult(part_rows=4, final_rows=2)
    assert written.columns.tolist() == list(step11.OUTPUT_COLUMNS)
    assert written[step11.ID_COLUMN].tolist() == ["dup", "unique"]
    assert written.loc[0, "A00"] == 1
    assert not tmp_dir.exists()


def test_finalize_year_writes_empty_output_when_no_parts(tmp_path: Path) -> None:
    tmp_dir = tmp_path / "_tmp_2024"
    tmp_dir.mkdir()
    output_path = tmp_path / "global_2024.parquet"

    result = step11.finalize_year(tmp_dir, 2024, output_path)

    written = pd.read_parquet(output_path)
    assert result == step11.YearFinalizeResult(part_rows=0, final_rows=0)
    assert written.empty
    assert written.columns.tolist() == list(step11.OUTPUT_COLUMNS)
    assert not tmp_dir.exists()
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py -q
```

Expected: FAIL because `drop_all_empty_band_rows`, `YearFinalizeResult`, and `finalize_year` are not implemented.

- [ ] **Step 3: Implement finalization helpers**

Add these imports to `datapreparation/step11_extract_from_AEF.py`:

```python
import shutil
from dataclasses import dataclass

import pandas as pd
```

Add these helpers after `year_tmp_dir`:

```python
@dataclass(frozen=True)
class YearFinalizeResult:
    part_rows: int
    final_rows: int


def empty_output_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=OUTPUT_COLUMNS)


def drop_all_empty_band_rows(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.loc[:, OUTPUT_COLUMNS].copy()

    has_any_band_value = df.loc[:, BAND_COLUMNS].notna().any(axis=1)
    return df.loc[has_any_band_value, OUTPUT_COLUMNS].copy()


def read_part_files(tmp_dir: Path) -> list[pd.DataFrame]:
    part_paths = sorted(tmp_dir.glob("part_*.parquet"))
    return [pd.read_parquet(path) for path in part_paths]


def finalize_year(tmp_dir: Path, year: int, output_path: Path) -> YearFinalizeResult:
    part_frames = read_part_files(tmp_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not part_frames:
        LOGGER.warning("Year %s produced no valid part files; writing empty output", year)
        empty_output_frame().to_parquet(output_path, index=False)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return YearFinalizeResult(part_rows=0, final_rows=0)

    merged = pd.concat(part_frames, ignore_index=True)
    part_rows = len(merged)
    cleaned = drop_all_empty_band_rows(merged)
    deduplicated = cleaned.drop_duplicates(subset=ID_COLUMN, keep="first")
    deduplicated = deduplicated.loc[:, OUTPUT_COLUMNS].reset_index(drop=True)
    deduplicated.to_parquet(output_path, index=False)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    LOGGER.info(
        "Year %s finalized: part rows=%s, final rows=%s, output=%s",
        year,
        part_rows,
        len(deduplicated),
        output_path,
    )
    return YearFinalizeResult(part_rows=part_rows, final_rows=len(deduplicated))
```

- [ ] **Step 4: Run tests to verify Task 2 passes**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py -q
```

Expected: PASS.

- [ ] **Step 5: Run focused ruff**

Run:

```bash
conda run -n mapping2 python -m ruff check datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
```

Expected: PASS.

- [ ] **Step 6: Commit Task 2**

Run:

```bash
git add datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
git commit -m "feat: finalize step11 yearly AEF parts"
```

Expected: commit succeeds.

## Task 3: Year Orchestration, Skip Behavior, Temporary Parts

**Files:**
- Modify: `datapreparation/step11_extract_from_AEF.py`
- Modify: `tests/test_step11_extract_from_AEF.py`

- [ ] **Step 1: Add failing orchestration tests**

Append these tests:

```python
def test_find_year_rasters_returns_sorted_tiffs(monkeypatch, tmp_path: Path) -> None:
    aef_dir = tmp_path / "AEF"
    year_dir = aef_dir / "2024"
    year_dir.mkdir(parents=True)
    (year_dir / "b.tiff").write_text("", encoding="utf-8")
    (year_dir / "a.tiff").write_text("", encoding="utf-8")
    (year_dir / "a.vrt").write_text("", encoding="utf-8")
    nested = year_dir / "nested"
    nested.mkdir()
    (nested / "c.tiff").write_text("", encoding="utf-8")
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)

    assert step11.find_year_rasters(2024) == [
        year_dir / "a.tiff",
        year_dir / "b.tiff",
        nested / "c.tiff",
    ]


def test_process_year_warns_and_skips_missing_step4(
    monkeypatch,
    tmp_path: Path,
    caplog,
) -> None:
    monkeypatch.setattr(step11, "INPUT_DIR", tmp_path / "step4_clean")
    monkeypatch.setattr(step11, "AEF_DIR", tmp_path / "AEF")
    monkeypatch.setattr(step11, "OUTPUT_DIR", tmp_path / "out")

    with caplog.at_level(logging.WARNING, logger=step11.LOGGER.name):
        result = step11.process_year(2024)

    assert result == step11.YearProcessResult(
        skipped=True,
        raster_count=0,
        skipped_rasters=0,
        part_rows=0,
        final_rows=0,
    )
    assert "Missing Step4 input" in caplog.text


def test_process_year_warns_and_skips_missing_rasters(
    monkeypatch,
    tmp_path: Path,
    caplog,
) -> None:
    input_dir = tmp_path / "step4_clean"
    input_dir.mkdir()
    pd.DataFrame([build_row("id-1")])[list(step11.POINT_COLUMNS)].to_parquet(
        input_dir / "global_2024.parquet",
        index=False,
    )
    monkeypatch.setattr(step11, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step11, "AEF_DIR", tmp_path / "AEF")
    monkeypatch.setattr(step11, "OUTPUT_DIR", tmp_path / "out")

    with caplog.at_level(logging.WARNING, logger=step11.LOGGER.name):
        result = step11.process_year(2024)

    assert result.skipped is True
    assert "No AEF TIFF files found" in caplog.text


def test_process_year_writes_parts_finalizes_and_removes_tmp(
    monkeypatch,
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "step4_clean"
    input_dir.mkdir()
    points = pd.DataFrame([build_row("id-1"), build_row("id-2")])[
        list(step11.POINT_COLUMNS)
    ]
    points.to_parquet(input_dir / "global_2024.parquet", index=False)

    aef_dir = tmp_path / "AEF"
    year_dir = aef_dir / "2024"
    year_dir.mkdir(parents=True)
    raster_a = year_dir / "a.tiff"
    raster_b = year_dir / "b.tiff"
    raster_a.write_text("", encoding="utf-8")
    raster_b.write_text("", encoding="utf-8")

    def fake_extract(raster_path: Path, year_points: pd.DataFrame) -> pd.DataFrame:
        if raster_path == raster_a:
            return pd.DataFrame([build_row("id-1", band_value=1)], columns=step11.OUTPUT_COLUMNS)
        return pd.DataFrame([build_row("id-1", band_value=2), build_row("id-2", band_value=3)], columns=step11.OUTPUT_COLUMNS)

    monkeypatch.setattr(step11, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(step11, "extract_raster_points", fake_extract)

    result = step11.process_year(2024)

    output = pd.read_parquet(tmp_path / "out" / "global_2024.parquet")
    assert result == step11.YearProcessResult(
        skipped=False,
        raster_count=2,
        skipped_rasters=0,
        part_rows=3,
        final_rows=2,
    )
    assert output[step11.ID_COLUMN].tolist() == ["id-1", "id-2"]
    assert output.loc[0, "A00"] == 1
    assert not (tmp_path / "out" / "_tmp_2024").exists()


def test_process_year_keeps_tmp_dir_on_unexpected_failure(
    monkeypatch,
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "step4_clean"
    input_dir.mkdir()
    pd.DataFrame([build_row("id-1")])[list(step11.POINT_COLUMNS)].to_parquet(
        input_dir / "global_2024.parquet",
        index=False,
    )
    aef_dir = tmp_path / "AEF"
    year_dir = aef_dir / "2024"
    year_dir.mkdir(parents=True)
    (year_dir / "a.tiff").write_text("", encoding="utf-8")

    def fake_extract(raster_path: Path, year_points: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame([build_row("id-1", band_value=1)], columns=step11.OUTPUT_COLUMNS)

    def fail_finalize(tmp_dir: Path, year: int, output_path: Path) -> step11.YearFinalizeResult:
        raise RuntimeError("final output failed")

    monkeypatch.setattr(step11, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(step11, "extract_raster_points", fake_extract)
    monkeypatch.setattr(step11, "finalize_year", fail_finalize)

    with pytest.raises(RuntimeError, match="final output failed"):
        step11.process_year(2024)

    assert (tmp_path / "out" / "_tmp_2024").exists()
```

Add these imports near the top of the test file:

```python
import pytest
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py -q
```

Expected: FAIL because year orchestration functions and result dataclass are missing.

- [ ] **Step 3: Implement orchestration helpers**

Add this dataclass after `YearFinalizeResult`:

```python
@dataclass(frozen=True)
class YearProcessResult:
    skipped: bool
    raster_count: int
    skipped_rasters: int
    part_rows: int
    final_rows: int
```

Add these functions before `main`:

```python
def find_year_rasters(year: int) -> list[Path]:
    year_dir = AEF_DIR / str(year)
    if not year_dir.exists():
        return []
    return sorted(year_dir.rglob("*.tiff"))


def read_year_points(year: int) -> pd.DataFrame:
    path = year_input_path(year)
    points = pd.read_parquet(path, columns=list(POINT_COLUMNS))
    missing_columns = [column for column in POINT_COLUMNS if column not in points.columns]
    if missing_columns:
        raise ValueError(f"Step4 input {path} missing columns: {missing_columns}")
    return points.loc[:, POINT_COLUMNS].copy()


def write_part(part_df: pd.DataFrame, tmp_dir: Path, part_index: int) -> Path:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    part_path = tmp_dir / f"part_{part_index:06d}.parquet"
    part_df.loc[:, OUTPUT_COLUMNS].to_parquet(part_path, index=False)
    return part_path


def extract_raster_points(raster_path: Path, points: pd.DataFrame) -> pd.DataFrame:
    raise NotImplementedError("Raster extraction is implemented in Task 4")


def process_year(year: int) -> YearProcessResult:
    input_path = year_input_path(year)
    if not input_path.exists():
        LOGGER.warning("Missing Step4 input for year %s: %s", year, input_path)
        return YearProcessResult(True, 0, 0, 0, 0)

    rasters = find_year_rasters(year)
    if not rasters:
        LOGGER.warning("No AEF TIFF files found for year %s under %s", year, AEF_DIR / str(year))
        return YearProcessResult(True, 0, 0, 0, 0)

    tmp_dir = year_tmp_dir(year)
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    points = read_year_points(year)
    LOGGER.info(
        "Year %s starting: points=%s, rasters=%s",
        year,
        len(points),
        len(rasters),
    )

    part_index = 0
    skipped_rasters = 0

    for raster_path in rasters:
        part_df = extract_raster_points(raster_path, points)
        if part_df.empty:
            skipped_rasters += 1
            LOGGER.warning("Raster produced no valid candidates: %s", raster_path)
            continue

        write_part(part_df, tmp_dir, part_index)
        LOGGER.info(
            "Raster extracted: %s, valid rows=%s, part=%s",
            raster_path,
            len(part_df),
            part_index,
        )
        part_index += 1

    finalize_result = finalize_year(tmp_dir, year, year_output_path(year))
    return YearProcessResult(
        skipped=False,
        raster_count=len(rasters),
        skipped_rasters=skipped_rasters,
        part_rows=finalize_result.part_rows,
        final_rows=finalize_result.final_rows,
    )
```

Update `main` to process all configured years:

```python
def main() -> None:
    setup_logging()
    LOGGER.info("Step11 AEF extraction starting for years: %s", YEARS)
    for year in YEARS:
        process_year(year)
```

- [ ] **Step 4: Run tests to verify Task 3 passes**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py -q
```

Expected: PASS.

- [ ] **Step 5: Run focused ruff**

Run:

```bash
conda run -n mapping2 python -m ruff check datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
```

Expected: PASS.

- [ ] **Step 6: Commit Task 3**

Run:

```bash
git add datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
git commit -m "feat: orchestrate step11 yearly extraction"
```

Expected: commit succeeds.

## Task 4: Rasterio Pixel Extraction

**Files:**
- Modify: `datapreparation/step11_extract_from_AEF.py`
- Modify: `tests/test_step11_extract_from_AEF.py`

- [ ] **Step 1: Add failing raster extraction tests with tiny temporary rasters**

Append these tests:

```python
import numpy as np
import rasterio
from rasterio.transform import from_origin


def write_test_raster(path: Path, data: np.ndarray, nodata: int = -128) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=data.shape[0],
        dtype="int16",
        crs="EPSG:4326",
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        nodata=nodata,
    ) as dataset:
        descriptions = tuple(f"A{i:02d}" for i in range(data.shape[0]))
        dataset.write(data)
        dataset.descriptions = descriptions


def test_extract_raster_points_reads_pixel_values_and_converts_nodata(
    tmp_path: Path,
) -> None:
    raster_path = tmp_path / "a.tiff"
    data = np.zeros((64, 2, 2), dtype=np.int16)
    for band_index in range(64):
        data[band_index, :, :] = band_index
    data[0, 0, 0] = step11.AEF_NODATA
    write_test_raster(raster_path, data)
    points = pd.DataFrame(
        [
            {
                step11.ID_COLUMN: "inside",
                step11.YEAR_COLUMN: 2024,
                step11.LAT_COLUMN: 1.5,
                step11.LON_COLUMN: 0.5,
            },
            {
                step11.ID_COLUMN: "outside",
                step11.YEAR_COLUMN: 2024,
                step11.LAT_COLUMN: 9.0,
                step11.LON_COLUMN: 9.0,
            },
        ]
    )

    result = step11.extract_raster_points(raster_path, points)

    assert result.columns.tolist() == list(step11.OUTPUT_COLUMNS)
    assert result[step11.ID_COLUMN].tolist() == ["inside"]
    assert pd.isna(result.loc[0, "A00"])
    assert result.loc[0, "A01"] == 1
    assert result.loc[0, "A63"] == 63


def test_extract_raster_points_drops_all_nodata_rows(tmp_path: Path) -> None:
    raster_path = tmp_path / "nodata.tiff"
    data = np.full((64, 2, 2), step11.AEF_NODATA, dtype=np.int16)
    write_test_raster(raster_path, data)
    points = pd.DataFrame(
        [
            {
                step11.ID_COLUMN: "all-empty",
                step11.YEAR_COLUMN: 2024,
                step11.LAT_COLUMN: 1.5,
                step11.LON_COLUMN: 0.5,
            }
        ]
    )

    result = step11.extract_raster_points(raster_path, points)

    assert result.empty
    assert result.columns.tolist() == list(step11.OUTPUT_COLUMNS)


def test_extract_raster_points_warns_and_returns_empty_for_bad_band_count(
    tmp_path: Path,
    caplog,
) -> None:
    raster_path = tmp_path / "bad.tiff"
    data = np.zeros((1, 2, 2), dtype=np.int16)
    write_test_raster(raster_path, data)
    points = pd.DataFrame(
        [
            {
                step11.ID_COLUMN: "inside",
                step11.YEAR_COLUMN: 2024,
                step11.LAT_COLUMN: 1.5,
                step11.LON_COLUMN: 0.5,
            }
        ]
    )

    with caplog.at_level(logging.WARNING, logger=step11.LOGGER.name):
        result = step11.extract_raster_points(raster_path, points)

    assert result.empty
    assert "expected 64 bands" in caplog.text
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py -q
```

Expected: FAIL because `extract_raster_points` still raises `NotImplementedError`.

- [ ] **Step 3: Implement raster extraction**

Add these imports to `datapreparation/step11_extract_from_AEF.py`:

```python
import numpy as np
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.warp import transform as transform_coordinates
```

Replace `extract_raster_points` with:

```python
def empty_extraction_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=OUTPUT_COLUMNS)


def extract_raster_points(raster_path: Path, points: pd.DataFrame) -> pd.DataFrame:
    try:
        with rasterio.open(raster_path) as dataset:
            if dataset.count != len(BAND_COLUMNS):
                LOGGER.warning(
                    "Skipping %s: expected 64 bands, found %s",
                    raster_path,
                    dataset.count,
                )
                return empty_extraction_frame()

            if dataset.crs is None:
                LOGGER.warning("Skipping %s: raster CRS is missing", raster_path)
                return empty_extraction_frame()

            xs, ys = transform_coordinates(
                "EPSG:4326",
                dataset.crs,
                points[LON_COLUMN].to_numpy(),
                points[LAT_COLUMN].to_numpy(),
            )
            xs_array = np.asarray(xs)
            ys_array = np.asarray(ys)
            bounds = dataset.bounds
            in_bounds = (
                (xs_array >= bounds.left)
                & (xs_array < bounds.right)
                & (ys_array > bounds.bottom)
                & (ys_array <= bounds.top)
            )

            if not in_bounds.any():
                return empty_extraction_frame()

            candidate_points = points.loc[in_bounds].reset_index(drop=True)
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
                return empty_extraction_frame()

            candidate_points = candidate_points.loc[valid_pixels].reset_index(drop=True)
            row_array = row_array[valid_pixels]
            col_array = col_array[valid_pixels]
            band_values = dataset.read()[:, row_array, col_array].T
    except (RasterioIOError, ValueError, RuntimeError) as exc:
        LOGGER.warning("Skipping %s: raster extraction failed: %s", raster_path, exc)
        return empty_extraction_frame()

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

- [ ] **Step 4: Run raster extraction tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py::test_extract_raster_points_reads_pixel_values_and_converts_nodata tests/test_step11_extract_from_AEF.py::test_extract_raster_points_drops_all_nodata_rows tests/test_step11_extract_from_AEF.py::test_extract_raster_points_warns_and_returns_empty_for_bad_band_count -q
```

Expected: PASS.

- [ ] **Step 5: Run full Step11 test file**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py -q
```

Expected: PASS.

- [ ] **Step 6: Run focused ruff**

Run:

```bash
conda run -n mapping2 python -m ruff check datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
```

Expected: PASS.

- [ ] **Step 7: Commit Task 4**

Run:

```bash
git add datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
git commit -m "feat: extract AEF raster values for step11"
```

Expected: commit succeeds.

## Task 5: Warning-Tolerant Raster Loop And Main Verification

**Files:**
- Modify: `datapreparation/step11_extract_from_AEF.py`
- Modify: `tests/test_step11_extract_from_AEF.py`

- [ ] **Step 1: Add failing test that one bad raster does not stop the year**

Append this test:

```python
def test_process_year_warns_and_skips_bad_raster_but_continues(
    monkeypatch,
    tmp_path: Path,
    caplog,
) -> None:
    input_dir = tmp_path / "step4_clean"
    input_dir.mkdir()
    pd.DataFrame([build_row("id-1")])[list(step11.POINT_COLUMNS)].to_parquet(
        input_dir / "global_2024.parquet",
        index=False,
    )
    aef_dir = tmp_path / "AEF"
    year_dir = aef_dir / "2024"
    year_dir.mkdir(parents=True)
    bad_raster = year_dir / "bad.tiff"
    good_raster = year_dir / "good.tiff"
    bad_raster.write_text("", encoding="utf-8")
    good_raster.write_text("", encoding="utf-8")

    def fake_extract(raster_path: Path, year_points: pd.DataFrame) -> pd.DataFrame:
        if raster_path == bad_raster:
            raise RuntimeError("bad raster")
        return pd.DataFrame([build_row("id-1", band_value=5)], columns=step11.OUTPUT_COLUMNS)

    monkeypatch.setattr(step11, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(step11, "extract_raster_points", fake_extract)

    with caplog.at_level(logging.WARNING, logger=step11.LOGGER.name):
        result = step11.process_year(2024)

    output = pd.read_parquet(tmp_path / "out" / "global_2024.parquet")
    assert result.skipped is False
    assert result.raster_count == 2
    assert result.skipped_rasters == 1
    assert result.final_rows == 1
    assert output.loc[0, "A00"] == 5
    assert "Skipping raster after extraction error" in caplog.text
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py::test_process_year_warns_and_skips_bad_raster_but_continues -q
```

Expected: FAIL because `process_year` currently lets the fake extraction exception escape.

- [ ] **Step 3: Make the raster loop warning-tolerant**

In `process_year`, replace the raster loop with this version:

```python
    for raster_path in rasters:
        try:
            part_df = extract_raster_points(raster_path, points)
        except Exception as exc:
            skipped_rasters += 1
            LOGGER.warning(
                "Skipping raster after extraction error: %s; error=%s",
                raster_path,
                exc,
            )
            continue

        if part_df.empty:
            skipped_rasters += 1
            LOGGER.warning("Raster produced no valid candidates: %s", raster_path)
            continue

        write_part(part_df, tmp_dir, part_index)
        LOGGER.info(
            "Raster extracted: %s, valid rows=%s, part=%s",
            raster_path,
            len(part_df),
            part_index,
        )
        part_index += 1
```

The Task 3 test `test_process_year_keeps_tmp_dir_on_unexpected_failure` already simulates a finalization failure, so it should still pass after raster-level extraction errors become warnings.

- [ ] **Step 4: Run full Step11 tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py -q
```

Expected: PASS.

- [ ] **Step 5: Run focused ruff**

Run:

```bash
conda run -n mapping2 python -m ruff check datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
```

Expected: PASS.

- [ ] **Step 6: Commit Task 5**

Run:

```bash
git add datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
git commit -m "fix: tolerate bad step11 AEF rasters"
```

Expected: commit succeeds.

## Task 6: Final Python Review And Required Verification

**Files:**
- Review: `datapreparation/step11_extract_from_AEF.py`
- Review: `tests/test_step11_extract_from_AEF.py`
- Review: `environment.yml`

- [ ] **Step 1: Inspect changed Python files against repo policy**

Check these points manually:

- `datapreparation/step11_extract_from_AEF.py` starts with a Chinese comment block covering purpose, core flow, references, inputs, outputs, configurable parameters, and important notes.
- Configurable constants are uppercase and grouped near the top.
- No CLI arguments, `argparse`, `sys.argv`, or hidden adjustable constants were added.
- Final output columns are exactly `OUTPUT_COLUMNS`.
- `YEARS` is a tuple.
- NoData conversion uses `AEF_NODATA`.
- No interpolation is used; row/column pixel lookup reads the containing pixel.
- Temporary directory is deleted only after successful finalization.
- `LOG_FILE` points to `sync/step10_AEF_download/step11_extract_from_AEF.log`.

- [ ] **Step 2: Run required focused tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py
```

Expected: PASS.

- [ ] **Step 3: Run required focused ruff**

Run:

```bash
conda run -n mapping2 python -m ruff check datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
```

Expected: PASS.

- [ ] **Step 4: Run an import smoke test**

Run:

```bash
conda run -n mapping2 python -c "from datapreparation import step11_extract_from_AEF as s; print(s.YEARS); print(len(s.BAND_COLUMNS))"
```

Expected output includes:

```text
(2024,)
64
```

- [ ] **Step 5: Commit final review adjustments if any were made**

If Step 1 caused code edits, run:

```bash
git add datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py environment.yml
git commit -m "chore: review step11 AEF extraction"
```

Expected: commit succeeds when there are review edits. If there are no edits, skip this commit.

## Self-Review

Spec coverage:

- The plan adds `rasterio` to `environment.yml`.
- The plan implements tuple-controlled `YEARS`.
- The plan writes only `id`, `year`, `decimalLatitude`, `decimalLongitude`, and `A00`-`A63`.
- The plan uses one temporary part directory per year and deletes it after successful finalization.
- The plan converts `-128` to missing values and drops rows where all 64 band columns are missing.
- The plan deduplicates by `id`, keeping the first row in raster path and Step4 row order.
- The plan logs to `sync/step10_AEF_download/step11_extract_from_AEF.log`.
- The plan keeps the first version single-process and without resumable checkpointing.
- The plan verifies with focused pytest and ruff in `conda run -n mapping2`.

Placeholder scan:

- No unresolved placeholder markers are intentionally left in the plan.
- The only temporary `NotImplementedError` appears in Task 3 as a test-driven intermediate state and is replaced in Task 4 before final verification.

Type consistency:

- `YearFinalizeResult` fields are `part_rows` and `final_rows` throughout.
- `YearProcessResult` fields are `skipped`, `raster_count`, `skipped_rasters`, `part_rows`, and `final_rows` throughout.
- Path helpers and column constants use the same names in tests and implementation.
