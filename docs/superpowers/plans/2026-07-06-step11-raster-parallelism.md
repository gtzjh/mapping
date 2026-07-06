# Step11 Raster Parallelism Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Parallelize Step11 AEF extraction across rasters within each year while keeping deterministic part ordering and releasing each raster worker process after one task.

**Architecture:** Keep `main()` and year-level processing serial. Refactor `process_year()` into task preparation, task execution, and finalization. Candidate points are written to per-raster parquet files; each worker reads one candidate file, calls the existing `extract_raster_points()`, writes one fixed part parquet, and exits.

**Tech Stack:** Python 3.12, pandas, pyarrow parquet, rasterio, numpy, `concurrent.futures.ProcessPoolExecutor`, pytest, ruff

---

## Global Constraints

- Run every Python check with `conda run -n mapping2`.
- Preserve existing user/worktree changes. At plan-writing time, `datapreparation/step11_extract_from_AEF.py` already has an uncommitted `LOG_FILE` path change from `step11_extract_from_AEF.log` to `step11.log`; do not revert it.
- When committing implementation hunks in files that already contain unrelated local changes, use `git add -p` and stage only the hunks for this task.
- Do not add CLI arguments.
- Keep Step11 as a single independent preprocessing module.
- After every edit to `datapreparation/step11_extract_from_AEF.py`, re-check and update the top Chinese module comment.

## File Structure

- Modify `datapreparation/step11_extract_from_AEF.py`
  - Add raster worker configuration.
  - Add pickleable task/result dataclasses.
  - Add fixed path helpers for candidate and part parquet files.
  - Add main-process candidate prefilter and task preparation helpers.
  - Add one-raster worker and task execution helpers.
  - Refactor `process_year()` to use prepared tasks.
  - Update the top Chinese comment block.
- Modify `tests/test_step11_extract_from_AEF.py`
  - Update constants/path expectations.
  - Add tests for task preparation, worker behavior, serial execution cleanup, fake process-pool execution, skipped candidates, stable part numbering, and process-year continuation after worker failures.

## Preflight

- [ ] **Step 1: Check current worktree state**

Run:
```bash
git status --short
git diff -- datapreparation/step11_extract_from_AEF.py
```

Expected:
- `datapreparation/step11_extract_from_AEF.py` may already be modified only for the `LOG_FILE` value.
- Several unrelated docs or validation files may be untracked.
- Do not revert or stage unrelated changes.

---

### Task 1: Constants, paths, and module comment

**Files:**
- Modify: `datapreparation/step11_extract_from_AEF.py`
- Modify: `tests/test_step11_extract_from_AEF.py`

- [ ] **Step 1: Write failing test for new path/config contract**

In `tests/test_step11_extract_from_AEF.py`, update `test_constants_and_path_helpers_use_configured_paths()` so the expected dict includes `tmp_candidate_dir`, and add the `MAX_RASTER_WORKERS` assertion:

```python
    assert step11.YEARS == (2024,)
    assert step11.MAX_RASTER_WORKERS == 2
    assert step11.year_paths(2024) == {
        "input_path": tmp_path / "sync" / "step4_clean" / "global_2024.parquet",
        "output_path": tmp_path / "sync" / "step11_extract_from_AEF" / "global_2024.parquet",
        "tmp_dir": tmp_path / "sync" / "step11_extract_from_AEF" / "_tmp_2024",
        "tmp_vrt_dir": tmp_path / "sync" / "step11_extract_from_AEF" / "_tmp_2024" / "vrt",
        "tmp_candidate_dir": (
            tmp_path / "sync" / "step11_extract_from_AEF" / "_tmp_2024" / "candidates"
        ),
    }
```

- [ ] **Step 2: Run focused test and verify it fails**

Run:
```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py::test_constants_and_path_helpers_use_configured_paths -q
```

Expected:
- Fails because `MAX_RASTER_WORKERS` and/or `tmp_candidate_dir` do not exist yet.

- [ ] **Step 3: Implement constants and path helper update**

In `datapreparation/step11_extract_from_AEF.py`, add this import near the other standard-library imports:

```python
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
```

Add the worker constant near `YEARS`:

```python
# 同一年内并行处理的 AEF 栅格数量；设为 1 或更小可回退为串行执行。
MAX_RASTER_WORKERS = 2
```

Update `year_paths()`:

```python
def year_paths(year: int) -> dict[str, Path]:
    """返回指定年份的 Step11 输入、输出和临时路径。"""
    tmp_dir = OUTPUT_DIR / f"_tmp_{year}"
    return {
        "input_path": INPUT_DIR / f"global_{year}.parquet",
        "output_path": OUTPUT_DIR / f"global_{year}.parquet",
        "tmp_dir": tmp_dir,
        "tmp_vrt_dir": tmp_dir / "vrt",
        "tmp_candidate_dir": tmp_dir / "candidates",
    }
```

Update the top Chinese comment block so it says:

```text
  1. 按 YEARS 逐年处理；每个年份内按 MAX_RASTER_WORKERS 并行处理多个 AEF VRT 栅格。
  3. 读取年度样点；每张 AEF VRT 改写为指向同目录本地 TIFF 的临时 VRT，再用栅格 WGS84 bbox 粗筛候选点并写入临时 candidate parquet。
  4. 子进程读取单个栅格的 candidate parquet，将候选点重投影到栅格 CRS，按 bounds 和像元行列号再次过滤后，以最小包围窗口批量读取 raw AEF 波段值；任一波段为 AEF_NODATA 的像素整行移除，写入对应 part parquet 后退出。
```

Also update the configurable-parameter line to include `MAX_RASTER_WORKERS`.

- [ ] **Step 4: Verify focused test passes**

Run:
```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py::test_constants_and_path_helpers_use_configured_paths -q
```

Expected: one passing test.

- [ ] **Step 5: Commit task 1**

Stage only this task's hunks:
```bash
git add -p datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
git commit -m "feat(step11): add raster worker config paths"
```

---

### Task 2: Fixed part writer and one-raster worker

**Files:**
- Modify: `datapreparation/step11_extract_from_AEF.py`
- Modify: `tests/test_step11_extract_from_AEF.py`

- [ ] **Step 1: Write failing worker tests**

Add these tests after `test_write_local_source_vrt_rewrites_vsis3_source_to_local_tiff()`:

```python
def test_run_raster_extraction_task_writes_fixed_part_and_keeps_candidate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    candidate_path = tmp_path / "candidates" / "candidate_000003.parquet"
    candidate_path.parent.mkdir()
    candidate_points = pd.DataFrame(
        [build_point_row("id-1")],
        columns=step11.POINT_COLUMNS,
    )
    candidate_points.to_parquet(candidate_path)
    part_path = tmp_path / "part_000003.parquet"
    extraction_path = tmp_path / "vrt" / "a.vrt"
    raster_path = tmp_path / "a.vrt"
    task = step11.RasterExtractionTask(
        raster_index=3,
        raster_path=raster_path,
        extraction_path=extraction_path,
        candidate_path=candidate_path,
        part_path=part_path,
    )

    def fake_extract_raster_points(raster_path: Path, points: pd.DataFrame) -> pd.DataFrame:
        assert raster_path == extraction_path
        assert points[step11.ID_COLUMN].tolist() == ["id-1"]
        return pd.DataFrame([build_row("id-1", band_value=9)], columns=step11.OUTPUT_COLUMNS)

    monkeypatch.setattr(step11, "extract_raster_points", fake_extract_raster_points)

    result = step11.run_raster_extraction_task(task)

    assert result == step11.RasterExtractionResult(
        raster_index=3,
        raster_path=raster_path,
        part_path=part_path,
        rows=1,
    )
    assert candidate_path.is_file()
    output = pd.read_parquet(part_path)
    assert output[step11.ID_COLUMN].tolist() == ["id-1"]
    assert output.loc[0, "A00"] == 9


def test_run_raster_extraction_task_writes_no_part_for_empty_result(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    candidate_path = tmp_path / "candidates" / "candidate_000004.parquet"
    candidate_path.parent.mkdir()
    pd.DataFrame([build_point_row("id-1")], columns=step11.POINT_COLUMNS).to_parquet(
        candidate_path,
    )
    part_path = tmp_path / "part_000004.parquet"
    task = step11.RasterExtractionTask(
        raster_index=4,
        raster_path=tmp_path / "a.vrt",
        extraction_path=tmp_path / "vrt" / "a.vrt",
        candidate_path=candidate_path,
        part_path=part_path,
    )

    monkeypatch.setattr(
        step11,
        "extract_raster_points",
        lambda raster_path, points: step11.empty_output_frame(),
    )

    result = step11.run_raster_extraction_task(task)

    assert result.rows == 0
    assert not part_path.exists()
    assert candidate_path.is_file()
```

- [ ] **Step 2: Run new worker tests and verify they fail**

Run:
```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract_from_AEF.py::test_run_raster_extraction_task_writes_fixed_part_and_keeps_candidate \
  tests/test_step11_extract_from_AEF.py::test_run_raster_extraction_task_writes_no_part_for_empty_result -q
```

Expected:
- Fails because `RasterExtractionTask`, `RasterExtractionResult`, and `run_raster_extraction_task()` are not defined yet.

- [ ] **Step 3: Implement dataclasses and fixed part writer**

In `datapreparation/step11_extract_from_AEF.py`, add these dataclasses after `logger = logging.getLogger(__name__)`:

```python
@dataclass(frozen=True)
class RasterExtractionTask:
    """单个 AEF 栅格抽取任务，供主进程和子进程通过 pickle 传递。"""

    raster_index: int
    raster_path: Path
    extraction_path: Path
    candidate_path: Path
    part_path: Path


@dataclass(frozen=True)
class RasterExtractionResult:
    """单个 AEF 栅格抽取任务的最小返回状态。"""

    raster_index: int
    raster_path: Path
    part_path: Path
    rows: int
```

Replace the current `write_part()` implementation with this pair:

```python
def write_part_file(part_df: pd.DataFrame, part_path: Path) -> Path:
    """将单个栅格抽取结果写入固定路径的临时 part parquet。"""
    part_path.parent.mkdir(parents=True, exist_ok=True)
    part_df.loc[:, OUTPUT_COLUMNS].to_parquet(part_path, index=False)
    return part_path


def write_part(part_df: pd.DataFrame, tmp_dir: Path, part_index: int) -> Path:
    """将单个栅格抽取结果写入年度临时 part parquet。"""
    return write_part_file(part_df, tmp_dir / f"part_{part_index:06d}.parquet")
```

Add the worker function after `write_part()`:

```python
def run_raster_extraction_task(task: RasterExtractionTask) -> RasterExtractionResult:
    """在当前进程中执行单个栅格任务，并在有结果时写出固定 part parquet。"""
    candidate_points = pd.read_parquet(task.candidate_path, columns=list(POINT_COLUMNS))
    part_df = extract_raster_points(task.extraction_path, candidate_points)
    if part_df.empty:
        return RasterExtractionResult(
            raster_index=task.raster_index,
            raster_path=task.raster_path,
            part_path=task.part_path,
            rows=0,
        )

    write_part_file(part_df, task.part_path)
    return RasterExtractionResult(
        raster_index=task.raster_index,
        raster_path=task.raster_path,
        part_path=task.part_path,
        rows=len(part_df),
    )
```

- [ ] **Step 4: Verify worker tests pass**

Run:
```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract_from_AEF.py::test_run_raster_extraction_task_writes_fixed_part_and_keeps_candidate \
  tests/test_step11_extract_from_AEF.py::test_run_raster_extraction_task_writes_no_part_for_empty_result -q
```

Expected: both tests pass.

- [ ] **Step 5: Run ruff on changed Python files**

Run:
```bash
conda run -n mapping2 ruff check datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
```

Expected: no ruff errors.

- [ ] **Step 6: Commit task 2**

Stage only this task's hunks:
```bash
git add -p datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
git commit -m "feat(step11): add raster extraction task worker"
```

---

### Task 3: Candidate prefilter and task preparation

**Files:**
- Modify: `datapreparation/step11_extract_from_AEF.py`
- Modify: `tests/test_step11_extract_from_AEF.py`

- [ ] **Step 1: Write failing task-preparation tests**

Add these tests after the worker tests:

```python
def test_prepare_raster_extraction_task_writes_candidate_subset_with_stable_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    tmp_dir = tmp_path / "_tmp_2024"
    tmp_vrt_dir = tmp_dir / "vrt"
    tmp_candidate_dir = tmp_dir / "candidates"
    raster_path = tmp_path / "source" / "tile.vrt"
    extraction_path = tmp_vrt_dir / "tile.vrt"
    points = pd.DataFrame(
        [build_point_row("outside"), build_point_row("inside")],
        columns=step11.POINT_COLUMNS,
    )

    monkeypatch.setattr(step11, "write_local_source_vrt", lambda path, vrt_dir: extraction_path)
    monkeypatch.setattr(
        step11,
        "prefilter_raster_candidates",
        lambda path, point_df: point_df.loc[[1], step11.POINT_COLUMNS].copy(),
    )

    task = step11.prepare_raster_extraction_task(
        raster_path=raster_path,
        raster_index=3,
        points=points,
        tmp_dir=tmp_dir,
        tmp_vrt_dir=tmp_vrt_dir,
        tmp_candidate_dir=tmp_candidate_dir,
    )

    assert task == step11.RasterExtractionTask(
        raster_index=3,
        raster_path=raster_path,
        extraction_path=extraction_path,
        candidate_path=tmp_candidate_dir / "candidate_000003.parquet",
        part_path=tmp_dir / "part_000003.parquet",
    )
    candidate = pd.read_parquet(task.candidate_path)
    assert candidate.columns.tolist() == list(step11.POINT_COLUMNS)
    assert candidate[step11.ID_COLUMN].tolist() == ["inside"]


def test_prepare_raster_extraction_task_returns_none_for_empty_candidates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    tmp_dir = tmp_path / "_tmp_2024"
    tmp_vrt_dir = tmp_dir / "vrt"
    tmp_candidate_dir = tmp_dir / "candidates"
    raster_path = tmp_path / "source" / "tile.vrt"
    points = pd.DataFrame([build_point_row("outside")], columns=step11.POINT_COLUMNS)

    monkeypatch.setattr(step11, "write_local_source_vrt", lambda path, vrt_dir: tmp_vrt_dir / "tile.vrt")
    monkeypatch.setattr(
        step11,
        "prefilter_raster_candidates",
        lambda path, point_df: point_df.iloc[0:0].loc[:, step11.POINT_COLUMNS].copy(),
    )

    task = step11.prepare_raster_extraction_task(
        raster_path=raster_path,
        raster_index=5,
        points=points,
        tmp_dir=tmp_dir,
        tmp_vrt_dir=tmp_vrt_dir,
        tmp_candidate_dir=tmp_candidate_dir,
    )

    assert task is None
    assert not (tmp_candidate_dir / "candidate_000005.parquet").exists()
```

- [ ] **Step 2: Run new tests and verify they fail**

Run:
```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract_from_AEF.py::test_prepare_raster_extraction_task_writes_candidate_subset_with_stable_paths \
  tests/test_step11_extract_from_AEF.py::test_prepare_raster_extraction_task_returns_none_for_empty_candidates -q
```

Expected:
- Fails because `prefilter_raster_candidates()` and `prepare_raster_extraction_task()` are not defined.

- [ ] **Step 3: Implement candidate prefilter and task preparation**

Add these helpers after `write_local_source_vrt()` or after the raster geometry helpers:

```python
def prefilter_raster_candidates(
    extraction_path: Path,
    points: pd.DataFrame,
) -> pd.DataFrame:
    """在主进程中用栅格 WGS84 bbox 粗筛候选点。"""
    try:
        with rasterio.open(extraction_path) as dataset:
            if dataset.count != len(BAND_COLUMNS):
                logger.warning(
                    "Skipping %s: expected 64 bands, found %s",
                    extraction_path,
                    dataset.count,
                )
                return points.iloc[0:0].loc[:, POINT_COLUMNS].copy()

            if dataset.crs is None:
                logger.warning("Skipping %s: raster CRS is missing", extraction_path)
                return points.iloc[0:0].loc[:, POINT_COLUMNS].copy()

            if not raster_geometry_is_valid(dataset):
                return points.iloc[0:0].loc[:, POINT_COLUMNS].copy()

            lon_min, lat_min, lon_max, lat_max = raster_wgs84_bounds(dataset)
    except (RasterioIOError, ValueError, RuntimeError) as exc:
        raise RuntimeError(f"raster candidate prefilter failed: {exc}") from exc

    candidate_mask = wgs84_candidate_mask(points, lon_min, lat_min, lon_max, lat_max)
    return points.loc[candidate_mask, POINT_COLUMNS].copy()


def prepare_raster_extraction_task(
    raster_path: Path,
    raster_index: int,
    points: pd.DataFrame,
    tmp_dir: Path,
    tmp_vrt_dir: Path,
    tmp_candidate_dir: Path,
) -> RasterExtractionTask | None:
    """准备单个栅格任务；无候选点时不写 candidate parquet。"""
    extraction_path = write_local_source_vrt(raster_path, tmp_vrt_dir)
    candidate_points = prefilter_raster_candidates(extraction_path, points)
    if candidate_points.empty:
        return None

    tmp_candidate_dir.mkdir(parents=True, exist_ok=True)
    candidate_path = tmp_candidate_dir / f"candidate_{raster_index:06d}.parquet"
    candidate_points.loc[:, POINT_COLUMNS].to_parquet(candidate_path, index=False)
    return RasterExtractionTask(
        raster_index=raster_index,
        raster_path=raster_path,
        extraction_path=extraction_path,
        candidate_path=candidate_path,
        part_path=tmp_dir / f"part_{raster_index:06d}.parquet",
    )
```

- [ ] **Step 4: Verify task-preparation tests pass**

Run:
```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract_from_AEF.py::test_prepare_raster_extraction_task_writes_candidate_subset_with_stable_paths \
  tests/test_step11_extract_from_AEF.py::test_prepare_raster_extraction_task_returns_none_for_empty_candidates -q
```

Expected: both tests pass.

- [ ] **Step 5: Run relevant existing raster tests**

Run:
```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract_from_AEF.py::test_wgs84_candidate_mask_uses_buffered_longitude_latitude_bounds \
  tests/test_step11_extract_from_AEF.py::test_extract_raster_points_reads_pixel_values_and_drops_any_nodata_pixel -q
```

Expected: both tests pass.

- [ ] **Step 6: Commit task 3**

Stage only this task's hunks:
```bash
git add -p datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
git commit -m "feat(step11): prepare per-raster candidate tasks"
```

---

### Task 4: Serial and process-pool task execution

**Files:**
- Modify: `datapreparation/step11_extract_from_AEF.py`
- Modify: `tests/test_step11_extract_from_AEF.py`

- [ ] **Step 1: Add test import**

At the top of `tests/test_step11_extract_from_AEF.py`, add:

```python
from concurrent.futures import Future
```

- [ ] **Step 2: Write failing execution-helper tests**

Add these tests after the task-preparation tests:

```python
def build_task(tmp_path: Path, index: int, name: str) -> step11.RasterExtractionTask:
    candidate_path = tmp_path / "candidates" / f"candidate_{index:06d}.parquet"
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([build_point_row(f"id-{index}")], columns=step11.POINT_COLUMNS).to_parquet(
        candidate_path,
    )
    return step11.RasterExtractionTask(
        raster_index=index,
        raster_path=tmp_path / f"{name}.vrt",
        extraction_path=tmp_path / "vrt" / f"{name}.vrt",
        candidate_path=candidate_path,
        part_path=tmp_path / f"part_{index:06d}.parquet",
    )


def test_run_raster_extraction_tasks_serial_cleans_candidates_and_reports_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    good_task = build_task(tmp_path, 0, "good")
    bad_task = build_task(tmp_path, 1, "bad")

    def fake_run(task: step11.RasterExtractionTask) -> step11.RasterExtractionResult:
        if task.raster_path.name == "bad.vrt":
            raise RuntimeError("bad worker")
        return step11.RasterExtractionResult(
            raster_index=task.raster_index,
            raster_path=task.raster_path,
            part_path=task.part_path,
            rows=7,
        )

    monkeypatch.setattr(step11, "MAX_RASTER_WORKERS", 1)
    monkeypatch.setattr(step11, "run_raster_extraction_task", fake_run)

    results = list(step11.run_raster_extraction_tasks([good_task, bad_task]))

    assert results[0] == (
        good_task,
        step11.RasterExtractionResult(
            raster_index=0,
            raster_path=good_task.raster_path,
            part_path=good_task.part_path,
            rows=7,
        ),
        None,
    )
    assert results[1][0] == bad_task
    assert results[1][1] is None
    assert isinstance(results[1][2], RuntimeError)
    assert not good_task.candidate_path.exists()
    assert not bad_task.candidate_path.exists()


def test_run_raster_extraction_tasks_uses_process_pool_and_cleans_candidates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    tasks = [build_task(tmp_path, 0, "a"), build_task(tmp_path, 1, "b")]
    executors: list[object] = []

    class FakeProcessPoolExecutor:
        def __init__(self, *, max_workers: int, max_tasks_per_child: int) -> None:
            self.max_workers = max_workers
            self.max_tasks_per_child = max_tasks_per_child
            self.submitted: list[step11.RasterExtractionTask] = []
            executors.append(self)

        def __enter__(self) -> "FakeProcessPoolExecutor":
            return self

        def __exit__(self, exc_type, exc, traceback) -> bool:
            return False

        def submit(self, fn, task: step11.RasterExtractionTask) -> Future:
            self.submitted.append(task)
            future: Future = Future()
            try:
                future.set_result(fn(task))
            except Exception as exc:
                future.set_exception(exc)
            return future

    def fake_run(task: step11.RasterExtractionTask) -> step11.RasterExtractionResult:
        return step11.RasterExtractionResult(
            raster_index=task.raster_index,
            raster_path=task.raster_path,
            part_path=task.part_path,
            rows=task.raster_index + 1,
        )

    monkeypatch.setattr(step11, "MAX_RASTER_WORKERS", 2)
    monkeypatch.setattr(step11, "ProcessPoolExecutor", FakeProcessPoolExecutor)
    monkeypatch.setattr(step11, "run_raster_extraction_task", fake_run)

    results = list(step11.run_raster_extraction_tasks(tasks))

    assert len(executors) == 1
    executor = executors[0]
    assert executor.max_workers == 2
    assert executor.max_tasks_per_child == 1
    assert executor.submitted == tasks
    assert sorted(result.rows for _, result, error in results if error is None) == [1, 2]
    assert all(error is None for _, _, error in results)
    assert not tasks[0].candidate_path.exists()
    assert not tasks[1].candidate_path.exists()
```

- [ ] **Step 3: Run new execution tests and verify they fail**

Run:
```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract_from_AEF.py::test_run_raster_extraction_tasks_serial_cleans_candidates_and_reports_errors \
  tests/test_step11_extract_from_AEF.py::test_run_raster_extraction_tasks_uses_process_pool_and_cleans_candidates -q
```

Expected:
- Fails because `run_raster_extraction_tasks()` is not defined.

- [ ] **Step 4: Implement execution helper**

Add this helper after `run_raster_extraction_task()`:

```python
def run_raster_extraction_tasks(
    tasks: list[RasterExtractionTask],
) -> Iterator[tuple[RasterExtractionTask, RasterExtractionResult | None, Exception | None]]:
    """执行栅格任务，并由主进程清理每个 candidate parquet。"""
    if not tasks:
        return

    if MAX_RASTER_WORKERS <= 1:
        for task in tasks:
            try:
                result = run_raster_extraction_task(task)
                yield task, result, None
            except Exception as exc:
                yield task, None, exc
            finally:
                task.candidate_path.unlink(missing_ok=True)
        return

    max_workers = min(MAX_RASTER_WORKERS, len(tasks))
    with ProcessPoolExecutor(
        max_workers=max_workers,
        max_tasks_per_child=1,
    ) as executor:
        futures = {
            executor.submit(run_raster_extraction_task, task): task
            for task in tasks
        }
        for future in as_completed(futures):
            task = futures[future]
            try:
                result = future.result()
                yield task, result, None
            except Exception as exc:
                yield task, None, exc
            finally:
                task.candidate_path.unlink(missing_ok=True)
```

Also add this import near the top because the return type uses `Iterator`:

```python
from collections.abc import Iterator
```

- [ ] **Step 5: Verify execution tests pass**

Run:
```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract_from_AEF.py::test_run_raster_extraction_tasks_serial_cleans_candidates_and_reports_errors \
  tests/test_step11_extract_from_AEF.py::test_run_raster_extraction_tasks_uses_process_pool_and_cleans_candidates -q
```

Expected: both tests pass.

- [ ] **Step 6: Run ruff**

Run:
```bash
conda run -n mapping2 ruff check datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
```

Expected: no ruff errors.

- [ ] **Step 7: Commit task 4**

Stage only this task's hunks:
```bash
git add -p datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
git commit -m "feat(step11): execute raster tasks with process pool"
```

---

### Task 5: Refactor `process_year()` to use raster tasks

**Files:**
- Modify: `datapreparation/step11_extract_from_AEF.py`
- Modify: `tests/test_step11_extract_from_AEF.py`

- [ ] **Step 1: Update existing process-year success test**

In `test_process_year_writes_parts_from_temporary_vrts_finalizes_and_removes_tmp()`, set serial fallback and patch the new prefilter helper instead of relying on real dummy VRT files:

```python
    monkeypatch.setattr(step11, "MAX_RASTER_WORKERS", 1)
```

Keep `fake_write_local_source_vrt()` as-is. Add this helper and monkeypatch before calling `process_year()`:

```python
    def fake_prefilter_raster_candidates(
        extraction_path: Path,
        points: pd.DataFrame,
    ) -> pd.DataFrame:
        assert points.columns.tolist() == list(step11.POINT_COLUMNS)
        return points.copy()

    monkeypatch.setattr(step11, "prefilter_raster_candidates", fake_prefilter_raster_candidates)
```

Keep the existing `fake_extract_raster_points()` assertions. After `result = step11.process_year(2024)`, keep the final output assertions and add:

```python
    assert not (output_dir / "_tmp_2024" / "candidates").exists()
```

- [ ] **Step 2: Add no-candidate process-year test**

Add this test near the other `process_year` tests:

```python
def test_process_year_skips_raster_without_prefilter_candidates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    input_dir = tmp_path / "step4"
    aef_dir = tmp_path / "AEF"
    output_dir = tmp_path / "step11"
    input_dir.mkdir()
    year_aef_dir = aef_dir / "2024"
    year_aef_dir.mkdir(parents=True)
    raster_path = year_aef_dir / "empty.vrt"
    raster_path.touch()
    pd.DataFrame([build_point_row("id-1")], columns=step11.POINT_COLUMNS).to_parquet(
        input_dir / "global_2024.parquet",
    )
    monkeypatch.setattr(step11, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(step11, "MAX_RASTER_WORKERS", 1)
    monkeypatch.setattr(step11, "write_local_source_vrt", lambda path, vrt_dir: vrt_dir / path.name)
    monkeypatch.setattr(
        step11,
        "prefilter_raster_candidates",
        lambda path, points: points.iloc[0:0].loc[:, step11.POINT_COLUMNS].copy(),
    )

    with capture_step11_logs(caplog), caplog.at_level(logging.WARNING, logger=step11.logger.name):
        result = step11.process_year(2024)

    output = pd.read_parquet(output_dir / "global_2024.parquet")
    assert result == {
        "skipped": False,
        "raster_count": 1,
        "skipped_rasters": 1,
        "part_rows": 0,
        "final_rows": 0,
    }
    assert output.empty
    assert "No Step11 AEF candidate rows" in caplog.text
```

- [ ] **Step 3: Update bad-raster continuation test**

In `test_process_year_warns_and_skips_bad_raster_but_continues()`, add:

```python
    monkeypatch.setattr(step11, "MAX_RASTER_WORKERS", 1)
    monkeypatch.setattr(
        step11,
        "prefilter_raster_candidates",
        lambda path, points: points.copy(),
    )
```

Keep the fake `extract_raster_points()` raising for the bad raster, but compare against the temporary VRT file name:

```python
    def fake_extract_raster_points(raster_path: Path, points: pd.DataFrame) -> pd.DataFrame:
        if raster_path.name == bad_raster.name:
            raise RuntimeError("bad raster")
        return pd.DataFrame([build_row("id-1", band_value=5)], columns=step11.OUTPUT_COLUMNS)
```

- [ ] **Step 4: Run updated/new process-year tests and verify at least one fails**

Run:
```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract_from_AEF.py::test_process_year_writes_parts_from_temporary_vrts_finalizes_and_removes_tmp \
  tests/test_step11_extract_from_AEF.py::test_process_year_skips_raster_without_prefilter_candidates \
  tests/test_step11_extract_from_AEF.py::test_process_year_warns_and_skips_bad_raster_but_continues -q
```

Expected:
- At least the new no-candidate test fails because `process_year()` does not use prepared tasks yet.

- [ ] **Step 5: Refactor `process_year()`**

Replace the raster loop inside `process_year()` with this structure:

```python
    tmp_dir.mkdir(parents=True)
    tmp_vrt_dir = paths["tmp_vrt_dir"]
    tmp_candidate_dir = paths["tmp_candidate_dir"]

    points = read_year_points(input_path, year)
    logger.info(
        "Starting Step11 AEF year=%s with point_rows=%s raster_count=%s",
        year,
        len(points),
        len(rasters),
    )

    tasks: list[RasterExtractionTask] = []
    skipped_rasters = 0
    for raster_index, raster_path in enumerate(rasters):
        try:
            task = prepare_raster_extraction_task(
                raster_path=raster_path,
                raster_index=raster_index,
                points=points,
                tmp_dir=tmp_dir,
                tmp_vrt_dir=tmp_vrt_dir,
                tmp_candidate_dir=tmp_candidate_dir,
            )
        except Exception as exc:
            skipped_rasters += 1
            logger.warning(
                "Skipping raster during task preparation: %s; error=%s",
                raster_path,
                exc,
            )
            continue

        if task is None:
            skipped_rasters += 1
            logger.warning(
                "No Step11 AEF candidate rows for year=%s raster=%s",
                year,
                raster_path,
            )
            continue

        tasks.append(task)

    for task, result, error in run_raster_extraction_tasks(tasks):
        if error is not None:
            skipped_rasters += 1
            logger.warning(
                "Skipping raster after extraction error: %s; error=%s",
                task.raster_path,
                error,
            )
            continue

        if result is None or result.rows == 0:
            skipped_rasters += 1
            logger.warning(
                "No Step11 AEF rows extracted for year=%s raster=%s",
                year,
                task.raster_path,
            )
            continue

        logger.info(
            "Wrote Step11 AEF part for year=%s raster=%s rows=%s path=%s",
            year,
            task.raster_path,
            result.rows,
            result.part_path,
        )
```

Leave the `finalize_result = finalize_year(...)` block unchanged.

- [ ] **Step 6: Verify process-year tests pass**

Run:
```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract_from_AEF.py::test_process_year_writes_parts_from_temporary_vrts_finalizes_and_removes_tmp \
  tests/test_step11_extract_from_AEF.py::test_process_year_skips_raster_without_prefilter_candidates \
  tests/test_step11_extract_from_AEF.py::test_process_year_warns_and_skips_bad_raster_but_continues -q
```

Expected: all selected tests pass.

- [ ] **Step 7: Run full Step11 test file**

Run:
```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py -q
```

Expected: all Step11 tests pass.

- [ ] **Step 8: Commit task 5**

Stage only this task's hunks:
```bash
git add -p datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
git commit -m "feat(step11): process rasters through extraction tasks"
```

---

### Task 6: Final verification and Python completion review

**Files:**
- Verify: `datapreparation/step11_extract_from_AEF.py`
- Verify: `tests/test_step11_extract_from_AEF.py`
- Verify: `docs/superpowers/specs/2026-07-06-step11-raster-parallelism-design.md`
- Verify: `docs/superpowers/plans/2026-07-06-step11-raster-parallelism.md`

- [ ] **Step 1: Run full Step11 tests**

Run:
```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py
```

Expected: all tests pass.

- [ ] **Step 2: Run ruff**

Run:
```bash
conda run -n mapping2 ruff check datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
```

Expected: no ruff errors.

- [ ] **Step 3: Run Python compile check**

Run:
```bash
conda run -n mapping2 python -m py_compile datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
```

Expected: no output and exit code 0.

- [ ] **Step 4: Review top Chinese comment**

Open the first 50 lines:
```bash
sed -n '1,60p' datapreparation/step11_extract_from_AEF.py
```

Expected:
- It describes raster-level parallelism.
- It mentions candidate parquet files.
- It mentions one child process per raster task.
- It includes `MAX_RASTER_WORKERS` in the configurable parameter list.

- [ ] **Step 5: Inspect final diff**

Run:
```bash
git diff -- datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
```

Expected:
- Diff only contains Step11 raster-level parallelism, tests, and required comment updates.
- The pre-existing `LOG_FILE = ... / "step11.log"` change is preserved, not reverted.
- No unrelated files are modified.

- [ ] **Step 6: Python completion review**

Review changed Python files using the Python skill checklist:
- public helper names are consistent;
- dataclasses are top-level and pickleable;
- no hidden configurable constants were added inside functions;
- no CLI args were added;
- comments explain only non-obvious process and logging boundaries;
- tests cover serial fallback and process-pool coordination without requiring real child processes.

If code changes during this review, rerun Steps 1-3.

- [ ] **Step 7: Final commit**

If there are remaining unstaged implementation hunks from this task, stage only relevant hunks and commit:
```bash
git add -p datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
git commit -m "test(step11): verify raster parallel extraction workflow"
```

If all implementation hunks were already committed in earlier tasks, skip this commit and record that no final commit was needed.
