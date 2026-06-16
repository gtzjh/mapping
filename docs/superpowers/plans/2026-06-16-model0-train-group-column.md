# Model0 Train Group Column Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move the AutoGluon training group column name out of `data_loader.py` and `models.py`, making it a `main.py` configuration passed through `load_dataset(train_group_col=...)` and `run_autogluon(group=...)`.

**Architecture:** `load_dataset()` optionally materializes a row-indexed `group_folds()` Series into the requested training column. `run_autogluon()` accepts an optional group column name and passes it to `TabularPredictor(groups=...)` only by column name, matching AutoGluon 1.5.0. `main.py` owns the concrete `_spatial_fold` column name.

**Tech Stack:** Python, pandas, pytest, ruff, AutoGluon Tabular.

---

### Task 1: Update Data Loader Group Column API

**Files:**
- Modify: `model0/data_loader.py`
- Modify: `tests/test_data_loader.py`

- [ ] **Step 1: Write failing data loader tests**

Add tests showing that `load_dataset()` does not call `group_folds()` when `train_group_col=None`, and does call it when `train_group_col="train_group"` while requiring a complete unnamed `pd.Series`.

- [ ] **Step 2: Run focused tests and confirm failure**

Run: `conda run -n mapping pytest tests/test_data_loader.py -q`

Expected before implementation: failures around the old unconditional `group_folds()` call and old DataFrame-style fold assignment.

- [ ] **Step 3: Implement `train_group_col`**

In `load_dataset()` add `train_group_col: str | None = None`.

When `train_group_col is None`, skip `splitter.group_folds()` and return train columns `FEATURE_COLUMNS + LABEL_COLUMN`.

When `train_group_col` is provided:
- raise `ValueError` if it already exists in `train_df.columns`;
- call `splitter.group_folds(...)`;
- require `isinstance(fold_assignment, pd.Series)`;
- require `fold_assignment.index.equals(train_df.index)`;
- require no missing fold values;
- require `fold_assignment.nunique() == train_fold_count`;
- write `train_df.loc[:, train_group_col] = fold_assignment.astype("int64")`;
- return train columns `FEATURE_COLUMNS + LABEL_COLUMN + train_group_col`.

Remove `SPATIAL_FOLD_COLUMN` from `data_loader.py`.

- [ ] **Step 4: Run focused data loader tests**

Run: `conda run -n mapping pytest tests/test_data_loader.py -q`

Expected after implementation: pass.

### Task 2: Update AutoGluon Group API

**Files:**
- Modify: `model0/models.py`
- Modify: `tests/test_autogluon_models.py`

- [ ] **Step 1: Write failing model tests**

Update tests to call `run_autogluon(group="_spatial_fold")` when grouped bagging is expected, and add/keep coverage that `group=None` does not require a group column and passes `groups=None` to `TabularPredictor`.

- [ ] **Step 2: Run focused tests and confirm failure**

Run: `conda run -n mapping pytest tests/test_autogluon_models.py -q`

Expected before implementation: failures because `run_autogluon()` still accepts `groups_col`.

- [ ] **Step 3: Implement `group`**

Rename the keyword parameter to `group: str | None = None`.

If `group is not None`, check the column exists. If missing, raise `ValueError(f"Training data must contain group column {group!r}.")`.

Build `x_list` excluding `{y_name, group}`. If `group is None`, pass `groups=None` and keep `data_train` as `features + label`. If `group` is provided, put the group column before the label in `data_train`.

Do not validate unique fold count here.

- [ ] **Step 4: Run focused model tests**

Run: `conda run -n mapping pytest tests/test_autogluon_models.py -q`

Expected after implementation: pass.

### Task 3: Wire Main Configuration

**Files:**
- Modify: `model0/main.py`
- Modify: `tests/test_model0_main.py`

- [ ] **Step 1: Write failing main tests**

Update tests to expect `main.py` to define `TRAIN_GROUP_COL = "_spatial_fold"`, pass it to `load_dataset(train_group_col=TRAIN_GROUP_COL)`, and pass it to `run_autogluon(group=TRAIN_GROUP_COL)`.

- [ ] **Step 2: Run focused tests and confirm failure**

Run: `conda run -n mapping pytest tests/test_model0_main.py -q`

Expected before implementation: failures because `main.py` still uses `SPATIAL_FOLD_COLUMN` and `groups_col`.

- [ ] **Step 3: Implement main wiring**

Rename the main-level group constant to `TRAIN_GROUP_COL = "_spatial_fold"`.

Pass `train_group_col=TRAIN_GROUP_COL` into `load_dataset()`.

Pass `group=TRAIN_GROUP_COL` into `run_autogluon()`.

- [ ] **Step 4: Run focused main tests**

Run: `conda run -n mapping pytest tests/test_model0_main.py -q`

Expected after implementation: pass.

### Task 4: Final Verification

**Files:**
- Check: `model0/data_loader.py`
- Check: `model0/models.py`
- Check: `model0/main.py`
- Check: changed tests

- [ ] **Step 1: Run combined focused tests**

Run: `conda run -n mapping pytest tests/test_data_loader.py tests/test_autogluon_models.py tests/test_model0_main.py -q`

Expected: all selected tests pass.

- [ ] **Step 2: Run ruff on changed Python files**

Run: `conda run -n mapping ruff check model0/data_loader.py model0/models.py model0/main.py tests/test_data_loader.py tests/test_autogluon_models.py tests/test_model0_main.py`

Expected: no ruff errors.

- [ ] **Step 3: Review diff**

Run: `git diff -- model0/data_loader.py model0/models.py model0/main.py tests/test_data_loader.py tests/test_autogluon_models.py tests/test_model0_main.py`

Expected: diff only implements the confirmed API change and tests.
