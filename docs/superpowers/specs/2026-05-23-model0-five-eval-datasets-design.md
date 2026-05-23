# Model0 Five Evaluation Datasets Design

Date: 2026-05-23

## Goal

Update the `model0` workflow so validation and test data each keep two
versions: a grid-sparsified version and the original post-split version. Model
training continues to use the sparsified validation set as AutoGluon
`tuning_data`, while reporting and PR curve output cover all five returned data
sets.

## Accepted Requirements

- Keep training data sparsified as it is now.
- Build both validation outputs:
  - `val_df_sparse`: validation data after negative grid sparsification.
  - `val_df`: validation data before negative grid sparsification.
- Build both test outputs:
  - `test_df_sparse`: test data after negative grid sparsification.
  - `test_df`: test data before negative grid sparsification.
- Return five data frames from `load_dataset()` in this order:

```python
train_df, val_df_sparse, val_df, test_df_sparse, test_df
```

- Continue using `val_df_sparse` as AutoGluon `tuning_data`.
- Evaluate train, sparse validation, full validation, sparse test, and full
  test data.
- Save PR curve figures for all five evaluated data sets.

## Data Loading Design

`model0/data_loader.py` keeps the existing read, filter, label creation, and
two-stage spatial split flow. After the second spatial split produces
`train_df` and `val_df`, the loader will:

1. Apply negative grid sparsification to `train_df`.
2. Create `val_df_sparse` from `val_df` without mutating the original
   validation frame.
3. Create `test_df_sparse` from `test_df` without mutating the original test
   frame.
4. Log label counts for:
   - `Training set`
   - `Validation sparse set`
   - `Validation set`
   - `Test sparse set`
   - `Test set`
5. Return all five data frames cropped to `A00`-`A63` plus `label`.

The non-sparse validation and test data frames are evaluation-only outputs.
They do not affect model fitting or AutoGluon tuning.

## Main Workflow Design

`model0/main.py` will unpack the five loader outputs:

```python
(
    train_data,
    val_sparse_data,
    val_data,
    test_sparse_data,
    test_data,
) = load_dataset(...)
```

It will save:

```text
train.csv
val_sparse.csv
val.csv
test_sparse.csv
test.csv
```

Then it will pass all five data frames to `run_autogluon()`.

## Model Evaluation Design

`model0/models.py` will update `run_autogluon()` to accept:

```python
run_autogluon(
    train_data,
    val_sparse_data,
    val_data,
    test_sparse_data,
    test_data,
    results_dir,
    ...
)
```

AutoGluon fitting will continue to use:

```python
data_train = train_data[[*x_list, y_name]].copy()
data_val_sparse = val_sparse_data[[*x_list, y_name]].copy()
```

and pass `data_val_sparse` as `tuning_data`.

After training, evaluation will run through one shared split list:

```python
[
    ("Train", data_train, "train_pr_curve.jpg"),
    ("Validation Sparse", data_val_sparse, "validation_sparse_pr_curve.jpg"),
    ("Validation", data_val, "validation_pr_curve.jpg"),
    ("Test Sparse", data_test_sparse, "test_sparse_pr_curve.jpg"),
    ("Test", data_test, "test_pr_curve.jpg"),
]
```

For each non-empty split, the model will predict labels, log a classification
report, and save a PR curve figure. Missing label columns remain a hard error.
Empty evaluation data frames are skipped with a warning.

## PR Curve Design

The existing PR curve helper behavior remains the right shape: each figure
contains the positive-class curve and the `background` curve when those curves
can be drawn. The change is that PR curve generation will be called for all
five evaluation data sets with the accepted output file names:

```text
train_pr_curve.jpg
validation_sparse_pr_curve.jpg
validation_pr_curve.jpg
test_sparse_pr_curve.jpg
test_pr_curve.jpg
```

## Tests And Verification

Focused tests should cover:

- `load_dataset()` returns five data frames in the accepted order.
- `val_df` and `test_df` remain unsparsified while `val_df_sparse` and
  `test_df_sparse` are sparsified.
- `main.py` saves the accepted five CSV file names.
- `run_autogluon()` uses sparse validation data for `tuning_data`.
- `run_autogluon()` evaluates and writes PR curve outputs for all five data
  sets.

Repository verification must run in the `mapping` Conda environment:

```bash
conda run -n mapping python -m mypy model0/data_loader.py model0/main.py model0/models.py tests/test_data_loader.py tests/test_autogluon_models.py
conda run -n mapping python -m ruff check model0/data_loader.py model0/main.py model0/models.py tests/test_data_loader.py tests/test_autogluon_models.py
conda run -n mapping python -m py_compile model0/data_loader.py model0/main.py model0/models.py tests/test_data_loader.py tests/test_autogluon_models.py
conda run -n mapping python -m pytest tests/test_data_loader.py tests/test_autogluon_models.py
```
