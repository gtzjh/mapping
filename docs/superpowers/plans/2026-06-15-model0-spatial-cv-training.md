# Model0 Spatial CV Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Change model0 so validation data is only used for threshold selection while AutoGluon training uses `_spatial_fold` groups from `SpatialSplitter.group_folds()`.

**Architecture:** `model0/data_loader.py` owns sampled-data spatial splitting and fold assignment. `model0/models.py` owns AutoGluon training and passes `groups="_spatial_fold"` to `TabularPredictor`. `model0/main.py` wires constants through data loading and keeps `val_data` out of `run_autogluon()`.

**Tech Stack:** Python 3.12, pandas, AutoGluon Tabular, pytest, ruff, Conda environment `mapping`.

---

## Context

Read `docs/superpowers/specs/2026-06-15-model0-spatial-cv-training-design.md` before implementation. The repository has existing uncommitted edits; do not revert them. Only stage files intentionally changed for this task.

Important constants and contracts:

- Fold column name: `_spatial_fold`
- Projected split grid: `SpatialSplitter(grid_size=10_000, crs=3035)`
- Split/test buffer: `buffer_distance=1_000`
- Test split size: `0.2`
- Validation split size: `0.125`
- Train fold count: `5`
- Region path: `sync/GISData/regions/ISO3166A2_4326.shp`
- Region column: `ISO_A2_EH`
- Validation/test outputs must not include `_spatial_fold`.
- AutoGluon `groups` is a `TabularPredictor(...)` init argument, not a `.fit(...)` argument.

## Files

- Modify: `model0/data_loader.py`
- Modify: `model0/models.py`
- Modify: `model0/main.py`
- Modify: `docs/dev/model0_evaluator.md`
- Modify: `tests/test_data_loader.py`
- Modify: `tests/test_autogluon_models.py`
- Modify: `tests/test_model0_main.py`

## Task 1: Data Loader Tests And Implementation

- [ ] **Step 1: Update the data loader test first**

In `tests/test_data_loader.py`, replace the old spatial split monkeypatch in
`test_load_dataset_returns_train_validation_and_merged_test_splits` with a fake
`SpatialSplitter` class. The test should assert:

- `SpatialSplitter` is constructed once with `grid_size=10_000` and `crs=3035`.
- `.split()` is called first on sampled data with `test_size=0.2`,
  `buffer_distance=1_000`, `label_col="label"`, `random_state=123`, and the
  region path/column above.
- `.split()` is called second on the initial train data with `test_size=0.125`
  and the same spatial parameters.
- `.group_folds()` is called on the final train data with `n_splits=5`,
  `label_col="label"`, `random_state=123`, and the same region path/column.
- Returned `train_data` columns are `A00`-`A63`, `label`, `_spatial_fold`.
- Returned `val_data` and `test_data` columns are `A00`-`A63`, `label`.

Use this fake class shape:

```python
class FakeSpatialSplitter:
    init_calls: list[dict[str, object]] = []
    split_calls: list[dict[str, object]] = []
    group_folds_calls: list[dict[str, object]] = []

    def __init__(self, *, grid_size: float, crs: int | None = None) -> None:
        self.init_calls.append({"grid_size": grid_size, "crs": crs})

    def split(self, df: pd.DataFrame, *args: object, **kwargs: object) -> tuple[pd.DataFrame, pd.DataFrame]:
        self.split_calls.append({"index": df.index.tolist(), "args": args, "kwargs": kwargs})
        if len(self.split_calls) == 1:
            return initial_train_df.copy(), initial_test_df.copy()
        return df.loc[[0, 1]].copy(), df.loc[[2, 3]].copy()

    def group_folds(self, df: pd.DataFrame, *args: object, **kwargs: object) -> pd.DataFrame:
        self.group_folds_calls.append({"index": df.index.tolist(), "args": args, "kwargs": kwargs})
        return pd.DataFrame({"_spatial_fold": [0, 1]}, index=df.index)
```

Patch with `monkeypatch.setattr(data_loader, "SpatialSplitter", FakeSpatialSplitter)`.

- [ ] **Step 2: Run the focused test and verify it fails**

Run:

```bash
conda run -n mapping python -m pytest tests/test_data_loader.py::test_load_dataset_returns_train_validation_and_merged_test_splits -q
```

Expected: fail because `data_loader` still uses `train_test_spatialsplit` and
does not return `_spatial_fold`.

- [ ] **Step 3: Implement `SpatialSplitter` usage**

In `model0/data_loader.py`:

- Change import to `from utils import Sampler` and `from utils.spatialSplit import SpatialSplitter`.
- Add module constants:

```python
REGION_PATH = "sync/GISData/regions/ISO3166A2_4326.shp"
REGION_COLUMN = "ISO_A2_EH"
SPATIAL_FOLD_COLUMN = "_spatial_fold"
DEFAULT_SPATIAL_GRID_SIZE = 10_000
DEFAULT_SPATIAL_CRS = 3035
DEFAULT_SPATIAL_BUFFER_DISTANCE = 1_000
DEFAULT_TEST_SIZE = 0.2
DEFAULT_VALIDATION_SIZE = 0.125
DEFAULT_TRAIN_FOLD_COUNT = 5
```

- Replace `grid_step` in `load_dataset()` with keyword defaults:

```python
spatial_grid_size: float = DEFAULT_SPATIAL_GRID_SIZE,
spatial_crs: int = DEFAULT_SPATIAL_CRS,
spatial_buffer_distance: float = DEFAULT_SPATIAL_BUFFER_DISTANCE,
test_size: float = DEFAULT_TEST_SIZE,
validation_size: float = DEFAULT_VALIDATION_SIZE,
train_fold_count: int = DEFAULT_TRAIN_FOLD_COUNT,
```

- After sampling, use:

```python
splitter = SpatialSplitter(grid_size=spatial_grid_size, crs=spatial_crs)
train_df, test_df = splitter.split(
    dataset,
    lon_col=LONGITUDE_COLUMN,
    lat_col=LATITUDE_COLUMN,
    region_path=REGION_PATH,
    region_col=REGION_COLUMN,
    test_size=test_size,
    label_col=LABEL_COLUMN,
    random_state=random_state,
    buffer_distance=spatial_buffer_distance,
)
train_df, val_df = splitter.split(
    train_df,
    lon_col=LONGITUDE_COLUMN,
    lat_col=LATITUDE_COLUMN,
    region_path=REGION_PATH,
    region_col=REGION_COLUMN,
    test_size=validation_size,
    label_col=LABEL_COLUMN,
    random_state=random_state,
    buffer_distance=spatial_buffer_distance,
)
fold_assignment = splitter.group_folds(
    train_df,
    lon_col=LONGITUDE_COLUMN,
    lat_col=LATITUDE_COLUMN,
    n_splits=train_fold_count,
    label_col=LABEL_COLUMN,
    random_state=random_state,
    region_path=REGION_PATH,
    region_col=REGION_COLUMN,
)
train_df = train_df.join(fold_assignment)
```

- Return `train_df` with `SPATIAL_FOLD_COLUMN`; return validation/test without it.
- Update the module docstring and `load_dataset()` docstring to describe projected spatial splitting and fold output.
- Update the `__main__` block to use the new spatial keywords.

- [ ] **Step 4: Run data loader tests**

Run:

```bash
conda run -n mapping python -m pytest tests/test_data_loader.py tests/test_data_loader_api.py -q
```

Expected: pass.

## Task 2: AutoGluon Training Tests And Implementation

- [ ] **Step 1: Update AutoGluon tests first**

In `tests/test_autogluon_models.py`:

- Add `_spatial_fold` to training datasets used by successful tests.
- Remove `val_data=` from successful `run_autogluon()` calls.
- Replace the old validation tuning test with a test named
  `test_run_autogluon_uses_spatial_groups_and_does_not_use_validation_tuning`.
- Assert:

```python
assert FakeTabularPredictor.init_kwargs[-1]["groups"] == "_spatial_fold"
assert FakeTabularPredictor.fit_kwargs[-1]["tuning_data"] is None
assert FakeTabularPredictor.fit_kwargs[-1]["num_bag_folds"] == 5
assert FakeTabularPredictor.fit_kwargs[-1]["use_bag_holdout"] is False
```

- Replace the empty validation test with a missing groups test:

```python
with pytest.raises(ValueError, match="Training data is missing spatial fold column"):
    models.run_autogluon(train_data=dataset_without_fold, results_dir=tmp_path)
```

- [ ] **Step 2: Run focused AutoGluon tests and verify failure**

Run:

```bash
conda run -n mapping python -m pytest tests/test_autogluon_models.py -q
```

Expected: fail because `run_autogluon()` still requires `val_data`.

- [ ] **Step 3: Implement train-only `run_autogluon()`**

In `model0/models.py`:

- Add constant `SPATIAL_FOLD_COLUMN = "_spatial_fold"`.
- Remove `val_data` from the signature and docstring.
- Add keyword args:

```python
groups_col: str = SPATIAL_FOLD_COLUMN,
num_bag_folds: int = 5,
```

- Validate `groups_col` exists:

```python
if groups_col not in train_data.columns:
    raise ValueError(f"Training data is missing spatial fold column {groups_col!r}.")
```

- Compute predictive feature count excluding `y_name` and `groups_col`.
- Instantiate:

```python
TabularPredictor(..., groups=groups_col, ...)
```

- Fit with:

```python
tuning_data=None,
num_bag_folds=num_bag_folds,
use_bag_holdout=False,
```

- Keep existing random seed forwarding and `ag_args_ensemble`.

- [ ] **Step 4: Run AutoGluon tests**

Run:

```bash
conda run -n mapping python -m pytest tests/test_autogluon_models.py -q
```

Expected: pass.

## Task 3: Main Flow And Documentation

- [ ] **Step 1: Update main flow tests first**

In `tests/test_model0_main.py`:

- Include `_spatial_fold` in fake `train_data`.
- Assert `run_kwargs["train_data"] is train_data`.
- Assert `"val_data" not in run_kwargs`.
- Replace `grid_step` assertions with:

```python
assert load_kwargs["spatial_grid_size"] == main_module.SPATIAL_GRID_SIZE
assert load_kwargs["spatial_crs"] == main_module.SPATIAL_CRS
assert load_kwargs["spatial_buffer_distance"] == main_module.SPATIAL_BUFFER_DISTANCE
assert load_kwargs["validation_size"] == main_module.VALIDATION_SIZE
assert load_kwargs["train_fold_count"] == main_module.TRAIN_FOLD_COUNT
assert run_kwargs["groups_col"] == main_module.SPATIAL_FOLD_COLUMN
assert run_kwargs["num_bag_folds"] == main_module.TRAIN_FOLD_COUNT
```

- [ ] **Step 2: Run focused main tests and verify failure**

Run:

```bash
conda run -n mapping python -m pytest tests/test_model0_main.py -q
```

Expected: fail because `main.py` still passes `val_data` and old `grid_step`.

- [ ] **Step 3: Implement main wiring**

In `model0/main.py`:

- Replace `GRID_STEP` with:

```python
SPATIAL_GRID_SIZE = 10_000
SPATIAL_CRS = 3035
SPATIAL_BUFFER_DISTANCE = 1_000
VALIDATION_SIZE = 0.125
TRAIN_FOLD_COUNT = 5
SPATIAL_FOLD_COLUMN = "_spatial_fold"
```

- Pass those constants to `load_dataset()`.
- Remove `val_data=val_data` from `run_autogluon()`.
- Pass `groups_col=SPATIAL_FOLD_COLUMN` and `num_bag_folds=TRAIN_FOLD_COUNT`.
- Update logging lines to report projected CRS/grid/buffer/validation/fold count.
- Keep threshold calibration and split evaluation unchanged.

- [ ] **Step 4: Update evaluator docs**

In `docs/dev/model0_evaluator.md`, replace statements saying validation is
AutoGluon `tuning_data` with statements saying validation is only for threshold
calibration and validation split evaluation. Mention `_spatial_fold` group
training in the `model0/models.py` and `main.py` sections.

- [ ] **Step 5: Run main tests**

Run:

```bash
conda run -n mapping python -m pytest tests/test_model0_main.py -q
```

Expected: pass.

## Task 4: Final Verification

- [ ] **Step 1: Run combined focused tests**

Run:

```bash
conda run -n mapping python -m pytest tests/test_data_loader.py tests/test_data_loader_api.py tests/test_autogluon_models.py tests/test_model0_main.py -q
```

Expected: pass.

- [ ] **Step 2: Run ruff**

Run:

```bash
conda run -n mapping python -m ruff check model0/data_loader.py model0/models.py model0/main.py tests/test_data_loader.py tests/test_autogluon_models.py tests/test_model0_main.py
```

Expected: pass.

- [ ] **Step 3: Run py_compile**

Run:

```bash
conda run -n mapping python -m py_compile model0/data_loader.py model0/models.py model0/main.py
```

Expected: pass.

- [ ] **Step 4: Review git diff**

Run:

```bash
git diff -- model0/data_loader.py model0/models.py model0/main.py docs/dev/model0_evaluator.md tests/test_data_loader.py tests/test_autogluon_models.py tests/test_model0_main.py
```

Expected: diff only reflects the approved spatial CV training change and does
not revert unrelated existing edits.
