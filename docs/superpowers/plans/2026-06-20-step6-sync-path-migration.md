# Step6 Sync Path Migration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move Step6 local input/log/result paths into the current `sync` pipeline layout while keeping the Google Drive export folder unchanged.

**Architecture:** This is a project-layer path migration. `datapreparation.gee.GEEcrawler` remains a generic in-memory DataFrame crawler; `step6_fetch_GEE.py` owns Step6 input/log/progress defaults, and `step7_after_GEE.py` owns the local GEE parquet result input path. Existing untracked data is moved in the current workspace after code paths are updated.

**Tech Stack:** Python, pandas, DuckDB, pytest, ruff, Conda environment `mapping2`, local filesystem.

---

### Task 1: Add Path Contract Tests

**Files:**
- Modify: `tests/test_step6_fetch_GEE.py`
- Modify: `tests/test_step6_config_schema.py`
- Create or modify: `tests/test_step7_after_GEE.py`

- [ ] **Step 1: Add Step6 default path assertions**

In `tests/test_step6_fetch_GEE.py`, add this test after the imports and before helper behavior tests:

```python
def test_step6_default_paths_use_sync_step_layout() -> None:
    assert step6.INPUT_DIR == step6.PROJECT_ROOT / "sync" / "step5_format"
    assert step6.LOG_PATH == step6.PROJECT_ROOT / "sync" / "step6" / "step6.log"
    assert (
        step6.PROGRESS_PATH
        == step6.PROJECT_ROOT / "sync" / "step6" / "step6_progress.csv"
    )
    assert step6.DRIVE_FOLDER == "gee_step6"
```

- [ ] **Step 2: Add Step7 GEE input path assertion**

If `tests/test_step7_after_GEE.py` does not exist, create it with:

```python
from __future__ import annotations

from datapreparation import step7_after_GEE as step7


def test_step7_default_gee_input_uses_step6_results() -> None:
    assert (
        step7.GEE_INPUT_DIR
        == step7.PROJECT_ROOT / "sync" / "step6" / "results"
    )
```

If the file already exists, add only the test body and import needed by local style.

- [ ] **Step 3: Run focused tests and confirm RED**

Run:

```bash
conda run -n mapping2 python -m pytest tests/test_step6_fetch_GEE.py::test_step6_default_paths_use_sync_step_layout tests/test_step7_after_GEE.py::test_step7_default_gee_input_uses_step6_results -q
```

Expected: both new tests fail because current code still points at `data/GBIF_format`, `data/.logs`, and `sync/GEE`.

### Task 2: Update Step6 and Step7 Path Defaults

**Files:**
- Modify: `datapreparation/step6_fetch_GEE.py`
- Modify: `datapreparation/step7_after_GEE.py`
- Modify: `docs/dev/datapreparation_step6.md`

- [ ] **Step 1: Update `step6_fetch_GEE.py` top Chinese comment paths**

Change the comment block so it says:

```text
  3. main() 通过私有 helper 从 sync/step5_format 读取 3 个点位列。
...
输入目录与命名：
  1. sync/step5_format/*.parquet
输出目录与命名：
  1. sync/step6/step6.log
  2. sync/step6/step6_progress.csv
  3. Google Drive 中 DRIVE_FOLDER/<chunk_id>.csv
```

- [ ] **Step 2: Update `step6_fetch_GEE.py` constants**

Change only these constants:

```python
INPUT_DIR = PROJECT_ROOT / "sync" / "step5_format"
LOG_PATH = PROJECT_ROOT / "sync" / "step6" / "step6.log"
PROGRESS_PATH = PROJECT_ROOT / "sync" / "step6" / "step6_progress.csv"
```

Leave `DRIVE_FOLDER = "gee_step6"` unchanged.

- [ ] **Step 3: Update `step7_after_GEE.py` top Chinese comment paths**

Change the comment block references from `sync/GEE/*.parquet` to `sync/step6/results/*.parquet`.

- [ ] **Step 4: Update `step7_after_GEE.py` constants**

Change only:

```python
GEE_INPUT_DIR = PROJECT_ROOT / "sync" / "step6" / "results"
```

- [ ] **Step 5: Update persistent Step6 documentation old path references**

In `docs/dev/datapreparation_step6.md`, update the stable guide sections, not historical dated notes unless they describe current defaults:

- Replace current input descriptions of `data/GBIF_format` with `sync/step5_format`.
- Replace current default `data/.logs/step6.log` and `data/.logs/step6_progress.csv` with `sync/step6/step6.log` and `sync/step6/step6_progress.csv`.
- Keep `DRIVE_FOLDER = "gee_step6"` unchanged.
- Add or retain a sentence saying `sync/step6/results` is the local synced/converted GEE parquet result directory consumed by Step7, not a direct `GEEcrawler` write target.

- [ ] **Step 6: Run focused tests and confirm GREEN**

Run:

```bash
conda run -n mapping2 python -m pytest tests/test_step6_fetch_GEE.py::test_step6_default_paths_use_sync_step_layout tests/test_step7_after_GEE.py::test_step7_default_gee_input_uses_step6_results -q
```

Expected: both tests pass.

### Task 3: Migrate Existing Local Sync Data

**Files/directories:**
- Move: `sync/GEE/` to `sync/step6/results/`
- Move: `sync/.logs/step6.log` to `sync/step6/step6.log`
- Move: `sync/.logs/step6_progress.csv` to `sync/step6/step6_progress.csv`

- [ ] **Step 1: Inspect pre-migration state**

Run:

```bash
find sync/GEE -maxdepth 1 -type f -name '*.parquet' | wc -l
find sync/.logs -maxdepth 1 -type f -name 'step6*' | sort
test ! -e sync/step6/results
```

Expected: first command prints `21`; second lists `sync/.logs/step6.log` and `sync/.logs/step6_progress.csv`; third exits successfully.

- [ ] **Step 2: Create target directory**

Run:

```bash
mkdir -p sync/step6
```

- [ ] **Step 3: Move GEE parquet directory**

Run:

```bash
mv sync/GEE sync/step6/results
```

- [ ] **Step 4: Move Step6 log files**

Run:

```bash
mv sync/.logs/step6.log sync/step6/step6.log
mv sync/.logs/step6_progress.csv sync/step6/step6_progress.csv
```

- [ ] **Step 5: Remove empty old log directory if empty**

Run:

```bash
rmdir sync/.logs 2>/dev/null || true
```

Expected: `sync/.logs` is removed if it is empty; retained if it has unrelated files.

- [ ] **Step 6: Inspect post-migration state**

Run:

```bash
find sync/step6/results -maxdepth 1 -type f -name '*.parquet' | wc -l
test -f sync/step6/step6.log
test -f sync/step6/step6_progress.csv
test ! -e sync/GEE
```

Expected: first command prints `21`; all `test` commands exit successfully.

### Task 4: Run Full Focused Verification and Cleanup

**Files:**
- Verify changed Python files and related tests.

- [ ] **Step 1: Run Step6 and Step7 focused pytest**

Run:

```bash
conda run -n mapping2 python -m pytest tests/test_step6_fetch_GEE.py tests/test_step6_config_schema.py tests/test_step7_after_GEE.py -q
```

Expected: all selected tests pass. If `tests/test_step7_after_GEE.py` only contains the new path test, it should pass quickly.

- [ ] **Step 2: Run broader Step6 pytest set**

Run:

```bash
conda run -n mapping2 python -m pytest tests/test_step6_input_partition.py tests/test_step6_export_operations.py tests/test_step6_progress_scheduler.py tests/test_step6_logging.py -q
```

Expected: all selected tests pass.

- [ ] **Step 3: Run ruff on changed Python files and tests**

Run:

```bash
conda run -n mapping2 python -m ruff check datapreparation/step6_fetch_GEE.py datapreparation/step7_after_GEE.py tests/test_step6_fetch_GEE.py tests/test_step7_after_GEE.py
```

Expected: ruff exits 0.

- [ ] **Step 4: Search for stale current-path references**

Run:

```bash
rg -n "data/GBIF_format|sync/GEE|sync/\\.logs/step6|data/\\.logs/step6" datapreparation docs/dev/datapreparation_step6.md tests
```

Expected: no stale current-default references remain. Historical dated notes may remain only if clearly historical; otherwise update them.

- [ ] **Step 5: Check git status**

Run:

```bash
git status --short
```

Expected: code/docs/test changes are listed; `sync` data movement may appear as untracked files only if not ignored. Do not revert unrelated pre-existing changes.

---

## Self-Review

Spec coverage:
- Step6 input path migration is covered by Tasks 1 and 2.
- Step6 log/progress path migration is covered by Tasks 1, 2, and 3.
- `sync/GEE` to `sync/step6/results` migration is covered by Tasks 1, 2, and 3.
- Step7 new input path is covered by Tasks 1 and 2.
- Drive folder unchanged is covered by Task 1 and Task 2.
- Verification in `mapping2` is covered by Task 4.

Placeholder scan: no TBD/TODO placeholders remain.

Type and path consistency:
- `PROJECT_ROOT / "sync" / "step6" / "results"` is used consistently for Step7.
- `PROJECT_ROOT / "sync" / "step6" / "step6.log"` and `PROJECT_ROOT / "sync" / "step6" / "step6_progress.csv"` are used consistently for Step6.
