# data_clean Optional Negative Sampling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `model0/data_clean.py::data_clean()` default to no negative downsampling when `negative_sample_ratio` is omitted or passed as `None`.

**Architecture:** Keep `data_clean()` as the high-level orchestration point that decides whether sampling is needed. Leave `sparse_by_stratified_target()` as a lower-level function that always performs stratified negative downsampling with an integer ratio. Keep `model0/main.py` untouched so the main training pipeline still explicitly passes `NEGATIVE_SAMPLE_RATIO = 5`.

**Tech Stack:** Python 3, pandas, pytest, Ruff, repository-required `mapping2` Conda environment.

---

## File Structure

- Modify `model0/data_clean.py`
  - Update module documentation to describe optional negative downsampling.
  - Change only the `data_clean()` signature and orchestration branch.
  - Keep `sparse_by_stratified_target()` unchanged.
- Modify `tests/test_data_clean.py`
  - Add one focused regression test proving the new default skips `Sampler` and retains all eligible rows.
  - Keep existing integer-ratio tests as the coverage for the downsampling path.
- Do not modify `model0/main.py`.

---

### Task 1: Add Failing Test For Default No-Downsampling Behavior

**Files:**
- Modify: `tests/test_data_clean.py`

- [ ] **Step 1: Add the regression test near the existing `data_clean()` integration tests**

Insert this test after `test_data_clean_filters_year_continent_and_bounding_box` in `tests/test_data_clean.py`:

```python
def test_data_clean_defaults_to_no_negative_downsampling(
    raw_dataset: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path = tmp_path / "dataset.parquet"
    raw_dataset.reset_index().to_parquet(dataset_path)
    ecoregion_dir = tmp_path / "step9_tag_ecoregion"
    write_ecoregion_file(
        ecoregion_dir / "global_2024.parquet",
        [
            {
                "id": str(row_id),
                ECO_NAME_COLUMN: f"eco-{row_id}",
                BIOME_NAME_COLUMN: f"biome-{row_id}",
                REALM_COLUMN: f"realm-{row_id}",
            }
            for row_id in (0, 1, 2)
        ],
    )
    candidate_path = tmp_path / "candidate_species.parquet"
    write_candidate_species_file(
        candidate_path,
        [
            {SPECIES_COLUMN: "Target species 1", LIFEFORM_COLUMN: "tree"},
            {SPECIES_COLUMN: "Other species 1", LIFEFORM_COLUMN: "shrub"},
            {SPECIES_COLUMN: "Target species 2", LIFEFORM_COLUMN: "herb"},
        ],
    )

    class FailingSampler:
        def __init__(self, dataset: pd.DataFrame, random_state: int = 0) -> None:
            raise AssertionError("Sampler should not be used when ratio is None")

    monkeypatch.setattr(data_clean, "Sampler", FailingSampler)
    monkeypatch.setattr(data_clean, "ECOREGION_DIR", ecoregion_dir)
    monkeypatch.setattr(data_clean, "CANDIDATE_SPECIES_PATH", candidate_path)

    cleaned = data_clean.data_clean(
        dataset_path,
        year=(2024,),
        continent="Europe",
        bounding_box={"lat_max": 50.0, "lon_min": 0.0},
        target_level="species",
        target_taxon=("Target species 1", "Target species 2"),
        record_threshold=0,
    )

    assert cleaned.index.tolist() == [0, 1, 2]
    assert LABEL_COLUMN not in cleaned.columns
    assert cleaned[SPECIES_COLUMN].tolist() == [
        "Target species 1",
        "Other species 1",
        "Target species 2",
    ]
    assert cleaned[LIFEFORM_COLUMN].tolist() == ["tree", "shrub", "herb"]
    assert cleaned[ECO_NAME_COLUMN].tolist() == ["eco-0", "eco-1", "eco-2"]
```

- [ ] **Step 2: Run the new test and verify it fails before implementation**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_clean.py::test_data_clean_defaults_to_no_negative_downsampling -q
```

Expected result before implementation:

```text
FAILED tests/test_data_clean.py::test_data_clean_defaults_to_no_negative_downsampling
AssertionError: Sampler should not be used when ratio is None
```

If the exact stack trace differs but the failure is caused by `FailingSampler`, continue.

- [ ] **Step 3: Commit the failing test only**

Run:

```bash
git add tests/test_data_clean.py
git commit -m "test: cover data_clean default without downsampling"
```

Expected result:

```text
[main <hash>] test: cover data_clean default without downsampling
```

---

### Task 2: Implement Optional Sampling Branch In `data_clean()`

**Files:**
- Modify: `model0/data_clean.py`

- [ ] **Step 1: Update the module docstring**

Replace the opening module docstring in `model0/data_clean.py` with:

```python
"""model0 全局数据清理、可选负样本下采样与辅助属性拼接。

本模块负责在单个目标分类器的数据划分前完成共享预处理：读取 Step7
parquet 数据、按年份文件和记录字段/大洲/经纬度筛选，并可在物种级模型中
按候选物种 ``lifeform`` 先限制训练池。清理阶段会基于当前完整目标池创建
临时 ``label``，将目标池记录全部保留；当 ``negative_sample_ratio`` 为整数
时，再按目标记录数倍数对背景记录做分层下采样。当
``negative_sample_ratio=None`` 时，不进行负样本下采样，保留当前清理池中的
全部目标和背景记录。同属背景记录在采样模式下默认仍参与下采样，可通过
``exclude_target_genus=True`` 将其全部保留并仅下采样不同属背景记录。
下采样或完整保留后，按 ``id`` 从 Step9 年度生态区汇总文件拼接
``ECO_NAME``、``BIOME_NAME``、``REALM``，并补充候选物种 ``lifeform``。
返回数据不包含临时 ``label`` 列，后续每个 taxon 的训练标签由
``data_loader`` 单独生成。
"""
```

- [ ] **Step 2: Change the `data_clean()` parameter type and default**

In the `data_clean()` signature, replace:

```python
    negative_sample_ratio: int = NEGATIVE_SAMPLE_RATIO,
```

with:

```python
    negative_sample_ratio: int | None = None,
```

- [ ] **Step 3: Update the `negative_sample_ratio` docstring entry**

In the `data_clean()` Args section, replace:

```python
        negative_sample_ratio: 背景负样本下采样到目标记录数的倍数，默认值为5。
```

with:

```python
        negative_sample_ratio: 背景负样本下采样到目标记录数的倍数；为 ``None``
            时不进行下采样并保留全部背景记录。默认值为 ``None``。
```

- [ ] **Step 4: Add the branch that skips sampling when the ratio is `None`**

In `data_clean()`, replace this block:

```python
    sampled_dataset = sparse_by_stratified_target(
        dataset,
        label_col=LABEL_COLUMN,
        target_taxon=target_taxon,
        genus_col=GENUS_COLUMN,
        stratified_col=negative_stratified_col,
        negative_sample_ratio=negative_sample_ratio,
        exclude_target_genus=exclude_target_genus,
        random_state=random_state,
    )
```

with:

```python
    if negative_sample_ratio is None:
        sampled_dataset = dataset
    else:
        sampled_dataset = sparse_by_stratified_target(
            dataset,
            label_col=LABEL_COLUMN,
            target_taxon=target_taxon,
            genus_col=GENUS_COLUMN,
            stratified_col=negative_stratified_col,
            negative_sample_ratio=negative_sample_ratio,
            exclude_target_genus=exclude_target_genus,
            random_state=random_state,
        )
```

- [ ] **Step 5: Run the focused new test**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_clean.py::test_data_clean_defaults_to_no_negative_downsampling -q
```

Expected result:

```text
1 passed
```

- [ ] **Step 6: Commit the implementation**

Run:

```bash
git add model0/data_clean.py
git commit -m "feat: default data_clean to no negative downsampling"
```

Expected result:

```text
[main <hash>] feat: default data_clean to no negative downsampling
```

---

### Task 3: Verify Existing Integer-Ratio Behavior And Main Pipeline Contract

**Files:**
- Test: `tests/test_data_clean.py`
- Test: `tests/test_model0_main.py`

- [ ] **Step 1: Run existing `data_clean()` integer-ratio tests**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_data_clean.py::test_data_clean_downsamples_using_all_target_taxa_as_positive_pool \
  tests/test_data_clean.py::test_data_clean_drops_sparse_taxa_before_negative_sampling \
  tests/test_data_clean.py::test_data_clean_can_preserve_same_genus_background_records \
  -q
```

Expected result:

```text
3 passed
```

- [ ] **Step 2: Run the main pipeline contract test**

Run:

```bash
conda run -n mapping2 pytest tests/test_model0_main.py::test_pipeline_trains_calibrates_threshold_evaluates_three_splits_and_cleans_up -q
```

Expected result:

```text
1 passed
```

This confirms `model0/main.py` still passes `negative_sample_ratio=main_module.NEGATIVE_SAMPLE_RATIO` explicitly.

- [ ] **Step 3: Commit only if test expectations required edits**

No edit is expected in this task. If the tests pass without changes, do not create a commit.

---

### Task 4: Run Final Verification

**Files:**
- Verify: `model0/data_clean.py`
- Verify: `tests/test_data_clean.py`

- [ ] **Step 1: Run the focused data-clean test file**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_clean.py -q
```

Expected result:

```text
passed
```

The exact number of passed tests may differ if unrelated tests are added later, but there should be no failures.

- [ ] **Step 2: Run Ruff on changed Python files**

Run:

```bash
conda run -n mapping2 python -m ruff check model0/data_clean.py tests/test_data_clean.py
```

Expected result:

```text
All checks passed!
```

- [ ] **Step 3: Inspect the final diff**

Run:

```bash
git diff HEAD -- model0/data_clean.py tests/test_data_clean.py
```

Expected result:

```text
```

The command should print no diff if Task 1 and Task 2 were committed cleanly.

- [ ] **Step 4: Report completion**

Final report should mention:

```text
Changed data_clean() so negative_sample_ratio defaults to None and skips Sampler when None.
Kept model0/main.py unchanged, so its explicit ratio of 5 still preserves the pipeline behavior.
Verification run:
- conda run -n mapping2 pytest tests/test_data_clean.py -q
- conda run -n mapping2 python -m ruff check model0/data_clean.py tests/test_data_clean.py
Python review: done
```
