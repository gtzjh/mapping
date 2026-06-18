# Step9 Ecoregion3 Pandas Summary Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the DuckDB-backed yearly `write_year_global_table()` summary in `datapreparation/step9_tag_ecoregion3.py` with a pandas implementation that preserves the existing final parquet contract.

**Architecture:** Keep the current GeoPandas/Shapely/PyArrow spatial tagging flow unchanged. Only the yearly summary layer reads the temporary per-ecoregion parquet files with pandas/PyArrow, adds deterministic source-order metadata, deduplicates by `id` and `ECO_NAME`, joins ecoregion attributes, and writes the final six-column parquet. Remove DuckDB helpers and summary SQL tests from this module.

**Tech Stack:** Python 3.12, pandas, GeoPandas, Shapely, PyArrow, pytest, ruff, `conda run -n mapping`.

---

## File Structure

- Modify: `datapreparation/step9_tag_ecoregion3.py`
  - Update the Chinese top comment so it describes pandas yearly summary behavior instead of DuckDB.
  - Remove summary-only DuckDB constants and helpers.
  - Replace `write_year_global_table()` with a pandas implementation.
  - Keep spatial tagging helpers, path builders, attribute readers, and final output columns unchanged.
- Modify: `tests/test_step9_tag_ecoregion3.py`
  - Update yearly summary tests to exercise real pandas behavior.
  - Remove tests that assert DuckDB SQL, `ST_Read`, `file_row_number`, or subprocess fallback.
  - Add a source guard that `step9_tag_ecoregion3.py` no longer contains DuckDB references.

## Shared Requirements

- Work in the current dirty repository state. Do not revert unrelated changes.
- Only edit `datapreparation/step9_tag_ecoregion3.py` and `tests/test_step9_tag_ecoregion3.py` during implementation.
- Use TDD: change tests first, run them and confirm the expected failures, then change production code.
- Run all Python checks with `conda run -n mapping`.
- Preserve final output columns exactly:
  `id`, `decimalLongitude`, `decimalLatitude`, `ECO_NAME`, `BIOME_NAME`, `REALM`.
- Preserve deterministic duplicate handling: for each `id` + `ECO_NAME`, keep the row from the sorted earliest temporary parquet file and earliest row inside that file.
- Preserve empty-year behavior: no temporary parquet files still writes an empty final six-column parquet.
- Preserve ecoregion attribute semantics through `read_ecoregion_attributes()`.

### Task 1: Update Tests For Pandas Summary Behavior

**Files:**
- Modify: `tests/test_step9_tag_ecoregion3.py`

- [ ] **Step 1: Replace the mocked-DuckDB summary test with a real pandas behavior test**

Replace `test_write_year_global_table_deduplicates_and_joins_attributes()` with:

```python
def test_write_year_global_table_deduplicates_and_joins_attributes(
    tmp_path: Path,
    step9,
) -> None:
    temp_year_dir = tmp_path / ".tmp" / "2024"
    output_file = tmp_path / "global_2024.parquet"
    temp_year_dir.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "id": ["p1", "p1", "p2", "p3"],
                "decimalLongitude": [0.5, 0.5, 2.5, 5.0],
                "decimalLatitude": [0.5, 0.5, 0.5, 5.0],
                "ECO_NAME": ["eco-a", "eco-a", "eco-b", "missing-eco"],
            }
        ),
        temp_year_dir / "part_a.parquet",
    )
    ecoregion_file = tmp_path / "ecoregions.geojson"
    _write_ecoregions_geojson(
        ecoregion_file,
        [
            (
                "eco-a",
                "Forest",
                "Nearctic",
                [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]],
            ),
            (
                "eco-b",
                "Grassland",
                "Palearctic",
                [[2, 0], [3, 0], [3, 1], [2, 1], [2, 0]],
            ),
        ],
    )

    result = step9.write_year_global_table(
        temp_year_dir=temp_year_dir,
        output_file=output_file,
        ecoregion_shapefile=ecoregion_file,
    )

    assert result == output_file
    table = pq.read_table(output_file)
    assert table.column_names == list(step9.FINAL_OUTPUT_COLUMNS)
    rows = table.to_pydict()
    assert rows["id"] == ["p1", "p2", "p3"]
    assert rows["ECO_NAME"] == ["eco-a", "eco-b", "missing-eco"]
    assert rows["BIOME_NAME"] == ["Forest", "Grassland", None]
    assert rows["REALM"] == ["Nearctic", "Palearctic", None]
```

- [ ] **Step 2: Rename the end-to-end DuckDB test**

Rename `test_write_year_global_table_runs_duckdb_summary_end_to_end` to:

```python
def test_write_year_global_table_runs_pandas_summary_end_to_end(
    tmp_path: Path,
    step9,
) -> None:
```

Keep the body unchanged. This test should still call the real `write_year_global_table()`.

- [ ] **Step 3: Remove DuckDB SQL and fallback tests**

Delete the entire tests:

```python
def test_write_year_global_table_reads_attributes_with_st_read(...):
    ...
```

and

```python
def test_write_year_global_table_falls_back_to_clean_process_on_duckdb_import_error(...):
    ...
```

These behaviors are intentionally removed by the pandas summary design.

- [ ] **Step 4: Add a source guard for DuckDB removal**

Add this test near the other module-shape/source tests:

```python
def test_module_source_does_not_reference_duckdb(step9) -> None:
    source = MODULE_PATH.read_text(encoding="utf-8").lower()

    assert "duckdb" not in source
```

The `step9` fixture argument keeps the test style consistent with nearby tests even though the body uses `MODULE_PATH`.

- [ ] **Step 5: Run focused tests and verify RED**

Run:

```bash
conda run -n mapping python -m pytest \
  tests/test_step9_tag_ecoregion3.py::test_write_year_global_table_deduplicates_and_joins_attributes \
  tests/test_step9_tag_ecoregion3.py::test_write_year_global_table_runs_pandas_summary_end_to_end \
  tests/test_step9_tag_ecoregion3.py::test_write_year_global_table_keeps_first_row_by_file_and_row_order \
  tests/test_step9_tag_ecoregion3.py::test_module_source_does_not_reference_duckdb \
  -q
```

Expected: `test_module_source_does_not_reference_duckdb` fails because production code still contains DuckDB references. The behavior tests may fail because the current DuckDB import path can hit the known environment issue; either way, the test set must not pass before production code changes.

### Task 2: Implement Pandas Yearly Summary

**Files:**
- Modify: `datapreparation/step9_tag_ecoregion3.py`

- [ ] **Step 1: Remove DuckDB-specific imports and constants**

Remove these imports:

```python
import os
import subprocess
import sys
from ctypes import CDLL, RTLD_GLOBAL
```

Then add back only what remains necessary for `_load_conda_cpp_runtime()`. If the current GeoPandas import-order workaround is still needed by `read_ecoregion_attributes()` and `load_grouped_ecoregions()`, keep:

```python
import sys
from ctypes import CDLL, RTLD_GLOBAL
```

Remove these constants:

```python
DUCKDB_TEMP_DIR = PROJECT_ROOT / "sync" / ".duckdb_tmp"
DUCKDB_THREADS = 6
DUCKDB_MEMORY_LIMIT = "24GB"
DUCKDB_PRESERVE_INSERTION_ORDER = False
```

Keep `_CONDA_LIBSTDCXX` if `_load_conda_cpp_runtime()` still uses it.

- [ ] **Step 2: Remove DuckDB helper functions**

Delete these functions completely:

```python
def _quote_duckdb_identifier(identifier: str) -> str:
    ...


def _quote_duckdb_string_literal(value: str) -> str:
    ...


def create_duckdb_connection():
    ...


def _duckdb_subprocess_env() -> dict[str, str]:
    ...


def _run_duckdb_summary_subprocess(summary_sql: str) -> None:
    ...
```

Do not delete `_load_conda_cpp_runtime()`.

- [ ] **Step 3: Remove summary SQL builder**

Delete this function completely:

```python
def build_year_global_table_sql(
    parquet_glob: Path,
    output_file: Path,
    ecoregion_shapefile: Path,
) -> str:
    ...
```

- [ ] **Step 4: Add pandas temporary-file reader helper**

Add this helper near `write_empty_year_global_table()`:

```python
def read_year_temp_file(temp_file: Path, source_file_order: int) -> pd.DataFrame:
    frame = pd.read_parquet(temp_file, columns=list(OUTPUT_COLUMNS))
    frame = frame.loc[:, list(OUTPUT_COLUMNS)].copy()
    frame["_source_file_order"] = source_file_order
    frame["_source_row_number"] = range(len(frame))
    return frame
```

This helper gives tests and reviewers a small, explicit unit for source-order preservation.

- [ ] **Step 5: Replace `write_year_global_table()`**

Replace the current body with:

```python
def write_year_global_table(
    temp_year_dir: Path,
    output_file: Path,
    ecoregion_shapefile: Path,
) -> Path:
    temp_year_dir = Path(temp_year_dir)
    output_file = Path(output_file)
    temp_files = tuple(sorted(temp_year_dir.glob("*.parquet")))
    attributes = read_ecoregion_attributes(ecoregion_shapefile)
    if not temp_files:
        LOGGER.info(
            "Writing empty Step9 Ecoregion3 yearly summary: %s",
            output_file,
        )
        return write_empty_year_global_table(output_file)

    LOGGER.info(
        "Starting Step9 Ecoregion3 yearly pandas summary: %s temp files",
        len(temp_files),
    )
    frames = [
        read_year_temp_file(temp_file, source_file_order=index)
        for index, temp_file in enumerate(temp_files)
    ]
    point_rows = pd.concat(frames, ignore_index=True)
    deduplicated_points = (
        point_rows.sort_values(
            ["_source_file_order", "_source_row_number"],
            kind="mergesort",
        )
        .drop_duplicates([ID_COLUMN, ECO_NAME_COLUMN], keep="first")
        .loc[:, list(OUTPUT_COLUMNS)]
    )
    final_points = (
        deduplicated_points.merge(
            attributes,
            on=ECO_NAME_COLUMN,
            how="left",
        )
        .sort_values([ID_COLUMN, ECO_NAME_COLUMN], kind="mergesort")
        .loc[:, list(FINAL_OUTPUT_COLUMNS)]
        .reset_index(drop=True)
    )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(final_points, preserve_index=False)
    pq.write_table(table, output_file)
    LOGGER.info("Wrote Step9 Ecoregion3 yearly summary: %s", output_file)
    return output_file
```

- [ ] **Step 6: Run focused tests and verify GREEN for summary behavior**

Run:

```bash
conda run -n mapping python -m pytest \
  tests/test_step9_tag_ecoregion3.py::test_write_year_global_table_deduplicates_and_joins_attributes \
  tests/test_step9_tag_ecoregion3.py::test_write_year_global_table_runs_pandas_summary_end_to_end \
  tests/test_step9_tag_ecoregion3.py::test_write_year_global_table_keeps_first_row_by_file_and_row_order \
  tests/test_step9_tag_ecoregion3.py::test_write_year_global_table_writes_empty_six_column_file \
  -q
```

Expected: all selected tests pass.

### Task 3: Clean Comments, Source Guard, And Full Verification

**Files:**
- Modify: `datapreparation/step9_tag_ecoregion3.py`
- Modify: `tests/test_step9_tag_ecoregion3.py`

- [ ] **Step 1: Update the top Chinese comment block**

Update the top comment so step 6 and important notes say pandas, not DuckDB. The relevant lines should read:

```python
  6. 临时文件全部完成后，用 pandas 汇总去重并关联 BIOME_NAME、REALM。
```

and:

```python
  年度汇总使用 pandas 读取临时 parquet，按 id+ECO_NAME 去重并关联属性；
```

Keep the block short and consistent with the current module behavior.

- [ ] **Step 2: Search for remaining DuckDB references in this module and test**

Run:

```bash
rg -n "duckdb|DuckDB|ST_Read|file_row_number|build_year_global_table_sql|create_duckdb_connection|_run_duckdb_summary_subprocess" \
  datapreparation/step9_tag_ecoregion3.py tests/test_step9_tag_ecoregion3.py
```

Expected: no output.

If there is output, remove obsolete comments, tests, constants, or helpers until the command has no output.

- [ ] **Step 3: Run the source guard**

Run:

```bash
conda run -n mapping python -m pytest \
  tests/test_step9_tag_ecoregion3.py::test_module_source_does_not_reference_duckdb \
  -q
```

Expected: pass.

- [ ] **Step 4: Run the full focused Step9 Ecoregion3 test file**

Run:

```bash
conda run -n mapping python -m pytest tests/test_step9_tag_ecoregion3.py -q
```

Expected: all tests in this file pass.

- [ ] **Step 5: Run ruff**

Run:

```bash
conda run -n mapping python -m ruff check \
  datapreparation/step9_tag_ecoregion3.py \
  tests/test_step9_tag_ecoregion3.py
```

Expected: exit 0 with no lint errors.

- [ ] **Step 6: Run py_compile**

Run:

```bash
conda run -n mapping python -m py_compile datapreparation/step9_tag_ecoregion3.py
```

Expected: exit 0.

- [ ] **Step 7: Run Python completion review**

Review only changed Python files for:

- no unintended changes to spatial tagging helpers;
- no DuckDB references remain in `step9_tag_ecoregion3.py`;
- `read_year_temp_file()` keeps only temporary output columns plus internal ordering columns;
- final parquet columns are exactly `FINAL_OUTPUT_COLUMNS`;
- no unrelated worktree changes were staged.

- [ ] **Step 8: Commit implementation**

Stage only:

```bash
git add datapreparation/step9_tag_ecoregion3.py tests/test_step9_tag_ecoregion3.py
```

Then inspect staged files:

```bash
git diff --cached --name-only
```

Expected:

```text
datapreparation/step9_tag_ecoregion3.py
tests/test_step9_tag_ecoregion3.py
```

Commit:

```bash
git commit -m "refactor: use pandas for step9 ecoregion3 summary"
```

## Final Verification

After implementation commit, run:

```bash
conda run -n mapping python -m pytest tests/test_step9_tag_ecoregion3.py -q
conda run -n mapping python -m ruff check datapreparation/step9_tag_ecoregion3.py tests/test_step9_tag_ecoregion3.py
conda run -n mapping python -m py_compile datapreparation/step9_tag_ecoregion3.py
```

All commands must pass before reporting completion.
