# Model0 Test Urban Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `test_urban` evaluation split built from rows in `test_full` where `URBAN` is true.

**Architecture:** `model0/data_loader.py` remains the owner of train/validation/test dataframe materialization. It will create `test_urban` from the already spatially held-out `test_df` before output-column trimming, keeping the same feature-plus-label schema as `test_full`. `model0/main.py` already evaluates every entry in `dataset_bundle["test"]`, so no main pipeline change is needed.

**Tech Stack:** Python, pandas, pytest, ruff, local Conda environment `mapping2`.

---

### Task 1: Add `test_urban` to data loader output

**Files:**
- Modify: `model0/data_loader.py`
- Modify: `model0/main.py`
- Test: `tests/test_data_loader.py`
- Test: `tests/test_model0_main.py`

- [ ] **Step 1: Write the failing test**

Update `tests/test_data_loader.py::test_load_dataset_returns_train_validation_and_merged_test_splits` so the fake held-out test dataframe includes mixed `URBAN` values, and assert that `dataset_bundle["test"]` contains both `test_full` and `test_urban`.

The key assertions should be:

```python
test_full = dataset_bundle["test"]["test_full"]
test_urban = dataset_bundle["test"]["test_urban"]

assert set(dataset_bundle["test"]) == {"test_full", "test_urban"}
assert test_full.index.tolist() == [5, 6, 7]
assert test_urban.index.tolist() == [5, 7]
assert list(test_full.columns) == expected_eval_output_columns
assert list(test_urban.columns) == expected_eval_output_columns
```

Set the source `URBAN` values so rows `5` and `7` are true and row `6` is false.

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_loader.py::test_load_dataset_returns_train_validation_and_merged_test_splits -q
```

Expected: FAIL because `dataset_bundle["test"]` only contains `test_full`.

- [ ] **Step 3: Write minimal implementation**

In `model0/data_loader.py`:

1. Add:

```python
URBAN_COLUMN = "URBAN"
```

near the other input column constants.

2. Update `TestDatasets`:

```python
class TestDatasets(TypedDict):
    test_full: pd.DataFrame
    test_urban: pd.DataFrame
```

3. Update the `load_dataset()` docstring return description to mention `test_urban`.

4. Before the return, create:

```python
test_output_columns = [*FEATURE_COLUMNS, LABEL_COLUMN]
test_urban_df = test_df.loc[test_df[URBAN_COLUMN] == True, :]
```

5. Return:

```python
"test": {
    "test_full": test_df.loc[:, test_output_columns],
    "test_urban": test_urban_df.loc[:, test_output_columns],
},
```

- [ ] **Step 4: Run focused test to verify it passes**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_loader.py::test_load_dataset_returns_train_validation_and_merged_test_splits -q
```

Expected: PASS.

### Task 2: Skip empty evaluation splits

**Files:**
- Modify: `model0/main.py`
- Test: `tests/test_model0_main.py`

- [ ] **Step 1: Write the failing tests**

Update the fake loader in `tests/test_model0_main.py` so it returns both
`test_full` and a non-empty `test_urban`. Update the main pipeline evaluation
test to assert `test_urban` is evaluated and writes paths using the
`test_urban` split name.

Add `test_pipeline_skips_empty_evaluation_splits()`:

```python
def test_pipeline_skips_empty_evaluation_splits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main_module(monkeypatch)
    setattr(main_module, "load_target_taxon", lambda _level: ("Target species",))
    dataframes = cast(dict[str, object], main_module._test_dataframes)
    test_datasets = cast(dict[str, pd.DataFrame], dataframes["test"])
    test_datasets["test_urban"] = test_datasets["test_urban"].iloc[0:0].copy()
    setattr(main_module, "load_dataset", lambda **_kwargs: dataframes)

    main_module.pipeline()

    evaluator = cast(list[Any], main_module._test_evaluator_instances)[0]
    assert [call["split_name"] for call in evaluator.evaluate_kwargs] == [
        "train",
        "val",
        "test_full",
    ]
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
conda run -n mapping2 pytest tests/test_model0_main.py::test_pipeline_skips_empty_evaluation_splits -q
```

Expected: FAIL because empty `test_urban` is still evaluated.

- [ ] **Step 3: Write minimal implementation**

In `model0/main.py`, skip empty evaluation splits before calling
`Evaluator.evaluate()`:

```python
if split_data.empty:
    logger.warning(f"Skipping empty evaluation split: {split_name}")
    continue
```

- [ ] **Step 4: Run focused test to verify it passes**

Run:

```bash
conda run -n mapping2 pytest tests/test_model0_main.py::test_pipeline_skips_empty_evaluation_splits -q
```

Expected: PASS.

- [ ] **Step 5: Run broader data loader verification**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_loader.py tests/test_data_loader_api.py -q
```

Expected: PASS.

- [ ] **Step 6: Run ruff for changed files**

Run:

```bash
conda run -n mapping2 ruff check model0/data_loader.py tests/test_data_loader.py
```

Expected: PASS.
