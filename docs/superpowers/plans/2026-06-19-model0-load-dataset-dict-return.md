# Model0 load_dataset Dict Return Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Migrate `load_dataset()` from a positional tuple return to a named dict return with a nested `test_full` dataframe, and update the model0 pipeline outputs to use `test_full`.

**Architecture:** `model0.data_loader.load_dataset()` will remain responsible for creating train, validation, and full test dataframes, but will return them in a mapping: `train`, `val`, and `test.test_full`. `model0.main.pipeline()` will consume this mapping, use only `val` for threshold calibration, and iterate the nested test mapping for test evaluations and summary split names. The validation and test dataframes must preserve `SpatialSplitter.split()` output order rather than sorting indexes at return time.

**Tech Stack:** Python, pandas, pytest, ruff, local Conda environment `mapping2`.

---

### Task 1: Update data_loader Return Contract

**Files:**
- Modify: `model0/data_loader.py`
- Test: `tests/test_data_loader.py`

- [ ] **Step 1: Write failing tests for dict return and unsorted validation/test order**

In `tests/test_data_loader.py`, update `test_load_dataset_returns_train_validation_and_merged_test_splits` so it:

```python
    # Make eval split order intentionally differ from sorted index order.
    final_val_df = initial_train_df.loc[[3, 2]].copy()
```

Replace tuple unpacking:

```python
    (
        train_data,
        val_data,
        test_data,
    ) = data_loader.load_dataset(
```

with:

```python
    dataset_bundle = data_loader.load_dataset(
```

After the call, assign:

```python
    train_data = dataset_bundle["train"]
    val_data = dataset_bundle["val"]
    test_data = dataset_bundle["test"]["test_full"]
```

Add this assertion before the existing dataframe assertions:

```python
    assert set(dataset_bundle) == {"train", "val", "test"}
    assert set(dataset_bundle["test"]) == {"test_full"}
```

Update the validation order assertion to:

```python
    assert val_data.index.tolist() == [3, 2]
```

In `test_load_dataset_materializes_requested_train_group_series`, replace:

```python
    train_data, val_data, test_data = data_loader.load_dataset(
```

with:

```python
    dataset_bundle = data_loader.load_dataset(
```

and then assign:

```python
    train_data = dataset_bundle["train"]
    val_data = dataset_bundle["val"]
    test_data = dataset_bundle["test"]["test_full"]
```

- [ ] **Step 2: Run focused tests to verify RED**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_loader.py::test_load_dataset_returns_train_validation_and_merged_test_splits tests/test_data_loader.py::test_load_dataset_materializes_requested_train_group_series -q
```

Expected: FAIL because `load_dataset()` still returns a tuple and does not support string keys.

- [ ] **Step 3: Implement the return mapping**

In `model0/data_loader.py`, import `TypedDict`:

```python
from typing import Literal, TypedDict
```

Add these type definitions below `TargetLevel`:

```python
class TestDatasets(TypedDict):
    test_full: pd.DataFrame


class LoadedDataset(TypedDict):
    train: pd.DataFrame
    val: pd.DataFrame
    test: TestDatasets
```

Change the `load_dataset()` return annotation from:

```python
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
```

to:

```python
) -> LoadedDataset:
```

Update the docstring `Returns:` section to describe the mapping:

```python
    Returns:
        包含训练集、验证集和测试集映射的字典。``train`` 为训练集；
        ``val`` 为阈值校准用验证集；``test`` 为测试集字典，目前包含
        ``test_full``，对应完整 held-out 测试集。训练集保留特征列、
        ``label`` 和可选分组列；验证集和测试集仅保留特征列与 ``label``。
```

Replace the final return block:

```python
    return (
        train_df.loc[:, train_output_columns],
        val_df.sort_index().loc[:, [*FEATURE_COLUMNS, LABEL_COLUMN]],
        test_df.sort_index().loc[:, [*FEATURE_COLUMNS, LABEL_COLUMN]],
    )
```

with:

```python
    return {
        "train": train_df.loc[:, train_output_columns],
        "val": val_df.loc[:, [*FEATURE_COLUMNS, LABEL_COLUMN]],
        "test": {
            "test_full": test_df.loc[:, [*FEATURE_COLUMNS, LABEL_COLUMN]],
        },
    }
```

- [ ] **Step 4: Run focused tests to verify GREEN**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_loader.py::test_load_dataset_returns_train_validation_and_merged_test_splits tests/test_data_loader.py::test_load_dataset_materializes_requested_train_group_series -q
```

Expected: PASS.

- [ ] **Step 5: Run ruff for changed data_loader files**

Run:

```bash
conda run -n mapping2 ruff check model0/data_loader.py tests/test_data_loader.py
```

Expected: PASS.

### Task 2: Update main Pipeline Consumer and Summary Names

**Files:**
- Modify: `model0/main.py`
- Test: `tests/test_model0_main.py`

- [ ] **Step 1: Write failing main pipeline tests**

In `tests/test_model0_main.py`, update `fake_load_dataset()` to return:

```python
        return {
            "train": train_data,
            "val": val_data,
            "test": {
                "test_full": test_data,
            },
        }
```

Update its return annotation to:

```python
    def fake_load_dataset(**kwargs: object) -> dict[str, object]:
```

Update `_test_dataframes` casts from tuple to dict:

```python
    dataframes = cast(dict[str, Any], main_module._test_dataframes)
    train_data = cast(pd.DataFrame, dataframes["train"])
    val_data = cast(pd.DataFrame, dataframes["val"])
    test_data = cast(pd.DataFrame, cast(dict[str, pd.DataFrame], dataframes["test"])["test_full"])
```

Update expected split names:

```python
    assert [call["split_name"] for call in split_calls] == [
        "train",
        "val",
        "test_full",
    ]
```

Update expected output paths:

```python
        results_dir / "val_predictions.csv",
        results_dir / "test_full_predictions.csv",
```

```python
        results_dir / "val_pr_curve.jpg",
        results_dir / "test_full_pr_curve.jpg",
```

```python
        results_dir / "val_confusion_matrix.jpg",
        results_dir / "test_full_confusion_matrix.jpg",
```

Update the expected trailing events:

```python
    assert events[-2:] == [
        ("evaluate_split", (42, "test_full")),
        ("save_space", 42),
    ]
```

In `test_pipeline_runs_configured_random_states_and_writes_summary`, update expected summary columns:

```python
        for split in ("train", "val", "test_full")
```

Update summary assertions:

```python
    assert row["test_full_f1_mean"] == pytest.approx((1.33 + 100.33) / 2)
    assert row["test_full_f1_std"] == pytest.approx(pd.Series([1.33, 100.33]).std())
    assert row["test_full_precision_mean"] == pytest.approx((1.31 + 100.31) / 2)
    assert row["test_full_recall_mean"] == pytest.approx((1.32 + 100.32) / 2)
    assert row["test_full_average_precision_mean"] == pytest.approx((1.3 + 100.3) / 2)
```

- [ ] **Step 2: Run focused tests to verify RED**

Run:

```bash
conda run -n mapping2 pytest tests/test_model0_main.py::test_pipeline_trains_calibrates_threshold_evaluates_three_splits_and_cleans_up tests/test_model0_main.py::test_pipeline_runs_configured_random_states_and_writes_summary -q
```

Expected: FAIL because `model0.main.pipeline()` still tuple-unpacks the loader return and still emits `test` output names.

- [ ] **Step 3: Implement main pipeline mapping consumption**

In `model0/main.py`, change `_SUMMARY_SPLITS` in `write_metrics_summary()` from:

```python
    _SUMMARY_SPLITS = ("train", "validation", "test")
```

to:

```python
    _SUMMARY_SPLITS = ("train", "val", "test_full")
```

In `pipeline()`, replace:

```python
                (
                    train_data,
                    val_data,
                    test_data,
                ) = load_dataset(
```

with:

```python
                dataset_bundle = load_dataset(
```

After the call, add:

```python
                train_data = dataset_bundle["train"]
                val_data = dataset_bundle["val"]
                test_datasets = dataset_bundle["test"]
```

Replace:

```python
                evaluation_splits = (
                    ("train", train_data),
                    ("val", val_data),
                    ("test", test_data),
                )
```

with:

```python
                evaluation_datasets = {
                    "train": train_data,
                    "val": val_data,
                    **test_datasets,
                }
```

Do not remove or rewrite unrelated existing lines in `model0/main.py`.

- [ ] **Step 4: Run focused tests to verify GREEN**

Run:

```bash
conda run -n mapping2 pytest tests/test_model0_main.py::test_pipeline_trains_calibrates_threshold_evaluates_three_splits_and_cleans_up tests/test_model0_main.py::test_pipeline_runs_configured_random_states_and_writes_summary -q
```

Expected: PASS.

- [ ] **Step 5: Run ruff for changed main files**

Run:

```bash
conda run -n mapping2 ruff check model0/main.py tests/test_model0_main.py
```

Expected: PASS.

### Task 3: Integration Verification and Python Review

**Files:**
- Verify: `model0/data_loader.py`
- Verify: `model0/main.py`
- Verify: `tests/test_data_loader.py`
- Verify: `tests/test_model0_main.py`
- Verify: `docs/superpowers/specs/2026-06-19-model0-load-dataset-dict-return-design.md`
- Verify: `docs/superpowers/plans/2026-06-19-model0-load-dataset-dict-return.md`

- [ ] **Step 1: Run combined focused tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_loader.py tests/test_model0_main.py -q
```

Expected: PASS.

- [ ] **Step 2: Run ruff for all changed Python files**

Run:

```bash
conda run -n mapping2 ruff check model0/data_loader.py model0/main.py tests/test_data_loader.py tests/test_model0_main.py
```

Expected: PASS.

- [ ] **Step 3: Run Python completion review**

Review the changed Python files for:

- no old tuple unpacking remains for `load_dataset()` in model0 tests or `main.py`;
- `val_df` and `test_df` are not sorted at return time;
- `test_full` is used for file stems and summary split keys;
- existing unrelated workspace edits, including the current `print(cleaned_dataset)` line in `model0/main.py`, are not reverted or altered unless the user separately requests it.

- [ ] **Step 4: Inspect final diff**

Run:

```bash
git diff -- model0/data_loader.py model0/main.py tests/test_data_loader.py tests/test_model0_main.py docs/superpowers/specs/2026-06-19-model0-load-dataset-dict-return-design.md docs/superpowers/plans/2026-06-19-model0-load-dataset-dict-return.md
```

Expected: Diff only contains this API migration, the no-sort return behavior, and matching tests/docs.
