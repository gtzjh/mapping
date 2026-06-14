# load_dataset Negative Sampling Order Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Change `model0.data_loader.load_dataset()` so negative stratified downsampling runs once on the full filtered and labeled dataset before spatial train/validation/test splitting.

**Architecture:** Keep `sparse_by_stratified_target()` unchanged and move its single call earlier in `load_dataset()`. The spatial split functions then consume the already downsampled dataset, so train/validation/test are no longer sampled independently.

**Tech Stack:** Python, pandas, pytest, ruff, local Conda environment `mapping`.

---

## File Structure

- Modify `model0/data_loader.py`: update the module docstring, `load_dataset()` docstring wording, and move negative sampling before spatial splitting.
- Modify `tests/test_data_loader.py`: update the existing `load_dataset()` test to assert one global sampling call before splits.
- No new public APIs, no changes to `model0/utils/sampler.py`, no split-after-sampling option.

### Task 1: Update The Failing Test For Global Sampling

**Files:**
- Modify: `tests/test_data_loader.py`

- [ ] **Step 1: Rewrite the `load_dataset()` test expectation**

In `tests/test_data_loader.py`, update `test_load_dataset_returns_train_validation_and_merged_test_splits()` so the fake sampler returns a subset before spatial splitting, and the fake splitter verifies it receives that subset.

Replace the current docstring and fake split/sampler assertions inside the test with this behavior:

```python
def test_load_dataset_returns_train_validation_and_merged_test_splits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Downsample once globally, then split train/validation/test."""
    ...
    sampled_df = labeled_source_df.loc[[0, 1, 2, 3, 5, 6, 7]].copy()
    sampled_df.loc[:, GRID_ID_COLUMN] = "sampled_grid"
    ...
    def fake_train_test_spatialsplit(
        df: pd.DataFrame,
        *args: object,
        keep_grid_id: bool = False,
        **kwargs: object,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        split_calls.append(
            {
                "index": df.index.tolist(),
                "keep_grid_id": keep_grid_id,
                "kwargs": kwargs,
            }
        )
        if len(split_calls) == 1:
            assert keep_grid_id is True
            assert df.index.tolist() == sampled_df.index.tolist()
            return initial_train_df, initial_test_df

        assert keep_grid_id is False
        assert df.index.tolist() == [0, 1, 2, 3]
        assert GRID_ID_COLUMN in df.columns
        return df.loc[[0, 1]].copy(), df.loc[[2, 3]].copy()
    ...
    def fake_sparse_by_stratified_target(
        dataset: pd.DataFrame,
        **kwargs: object,
    ) -> pd.DataFrame:
        sparse_by_stratified_target_calls.append(
            {
                "index": dataset.index.tolist(),
                "kwargs": kwargs,
            }
        )
        return sampled_df.copy()
    ...
    assert len(sparse_by_stratified_target_calls) == 1
    assert sparse_by_stratified_target_calls[0]["index"] == list(range(8))
    sparse_kwargs = cast(
        dict[str, object],
        sparse_by_stratified_target_calls[0]["kwargs"],
    )
    assert sparse_kwargs["random_state"] == 123
    assert sparse_kwargs["negative_sample_ratio"] == 10
    assert sparse_kwargs["stratified_col"] == SPECIES_COLUMN
    assert train_data.index.tolist() == [0, 1]
    assert val_data.index.tolist() == [2, 3]
    assert test_data.index.tolist() == [5, 6, 7]
```

Keep the existing `expected_output_columns` checks. Keep `fail_sparse_negatives_by_grid()` unchanged.

- [ ] **Step 2: Run the focused test and verify it fails before implementation**

Run:

```bash
conda run -n mapping python -m pytest tests/test_data_loader.py::test_load_dataset_returns_train_validation_and_merged_test_splits -q
```

Expected: the test fails because current `load_dataset()` calls `sparse_by_stratified_target()` after splitting, not once before splitting.

### Task 2: Move Negative Sampling Before Spatial Splits

**Files:**
- Modify: `model0/data_loader.py`

- [ ] **Step 1: Update top module docstring**

Change the numbered flow at the top of `model0/data_loader.py` to state:

```python
"""组装 model0 的多分类训练集、验证集和测试集：

1. 读取 GBIF_after_GEE parquet，按年份、大洲和经纬度范围筛选
2. 根据指定的目标级别生成标签列：
   - species：目标物种→种名，其余→background
   - genus：目标属→属名，其余→background
   - family：目标科→科名，其余→background
3. 对完整已打标数据进行目标倍数分层负样本下采样
4. 使用空间隔离策略先划分初始训练/测试集
5. 初始训练集不区分数据来源，再划分训练/验证集
6. 最终输出仅保留特征列（A00-A63）和标签列，顺序为训练、验证、测试
"""
```

- [ ] **Step 2: Update `load_dataset()` parameter docs**

In the `load_dataset()` docstring, change:

```python
negative_sample_ratio: 训练集非同科负样本的采样倍数，目标数量为
    目标样本数乘以该正整数，默认为 10。
negative_stratified_col: 训练集负样本分层下采样使用的列名，默认按物种列分层。
```

to:

```python
negative_sample_ratio: 完整已打标数据中非同科负样本的采样倍数，目标数量为
    目标样本数乘以该正整数，默认为 10。
negative_stratified_col: 完整已打标数据中负样本分层下采样使用的列名，
    默认按物种列分层。
```

- [ ] **Step 3: Move the sampling call**

Immediately after `dataset = create_y_label(...)`, add:

```python
    # 完整数据先进行目标倍数分层负样本下采样，再划分训练、验证和测试集。
    dataset = sparse_by_stratified_target(
        dataset,
        label_col=LABEL_COLUMN,
        target_taxon=target_taxon,
        family_col=FAMILY_COLUMN,
        stratified_col=negative_stratified_col,
        negative_sample_ratio=negative_sample_ratio,
        random_state=random_state,
    )
```

Then delete the three later blocks that separately reassign `train_df`, `val_df`, and `test_df` via `sparse_by_stratified_target()`.

- [ ] **Step 4: Run the focused test and verify it passes**

Run:

```bash
conda run -n mapping python -m pytest tests/test_data_loader.py::test_load_dataset_returns_train_validation_and_merged_test_splits -q
```

Expected: the focused test passes.

### Task 3: Verify Python Quality

**Files:**
- Verify: `model0/data_loader.py`
- Verify: `tests/test_data_loader.py`

- [ ] **Step 1: Run relevant data loader tests**

Run:

```bash
conda run -n mapping python -m pytest tests/test_data_loader.py -q
```

Expected: all tests in `tests/test_data_loader.py` pass.

- [ ] **Step 2: Run ruff on changed Python files**

Run:

```bash
conda run -n mapping python -m ruff check model0/data_loader.py tests/test_data_loader.py
```

Expected: ruff reports no issues.

- [ ] **Step 3: Review diff**

Run:

```bash
git diff -- model0/data_loader.py tests/test_data_loader.py
```

Expected: diff only contains the sampling-order change, docstring updates, and test expectation updates.
