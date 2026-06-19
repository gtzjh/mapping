# Model0 load_dataset Dict Return Design

## Goal

Change `model0.data_loader.load_dataset()` from returning a positional
`(train, val, test)` tuple to returning a named mapping:

```python
{
    "train": train_df,
    "val": val_df,
    "test": {
        "test_full": test_df,
    },
}
```

Training and threshold calibration continue to use exactly one dataframe each:
`train` for AutoGluon training and `val` for decision-threshold calibration.
Testing becomes a nested mapping so future runs can evaluate multiple test
views, such as the full test split and an urban-only subset, without changing
the training or calibration flow.

## Scope

This change only migrates the return structure and consumers. It does not add
new test-subset filtering rules yet. The only test dataframe returned by
`load_dataset()` after this change is `test_full`.

## Data Flow

`load_dataset()` keeps the existing label creation, spatial train/test split,
secondary train/validation split, optional training fold assignment, logging,
and column selection behavior. The returned validation and test dataframes
should preserve the order produced by `SpatialSplitter.split()`; do not call
`sort_index()` on `val_df` or `test_df` while assembling the return value.

The returned dataframe values remain unchanged except for their container:

- `result["train"]`: final training dataframe, including the optional spatial
  group column when requested.
- `result["val"]`: validation dataframe used for threshold calibration.
- `result["test"]["test_full"]`: full held-out test dataframe.

## Main Pipeline Changes

`model0.main.pipeline()` will consume the new mapping:

- `train_data = dataset_bundle["train"]`
- `val_data = dataset_bundle["val"]`
- test evaluation splits are generated from `dataset_bundle["test"].items()`

Evaluation output names should use the test mapping key. The current full test
split therefore writes files such as:

- `test_full_predictions.csv`
- `test_full_pr_curve.jpg`
- `test_full_confusion_matrix.jpg`

The metrics summary split names should use the dataset mapping keys directly:
`train_*`, `val_*`, and `test_full_*`.

## Tests

Update focused tests for:

- `load_dataset()` returning the new mapping structure.
- the `train`, `val`, and `test_full` dataframes preserving the previous
  columns, indexes, split output order, and optional train group behavior.
- `main.pipeline()` training with `train`, calibrating with `val`, evaluating
  `train`, `val`, and `test_full`, and writing output paths and summary columns
  with those same keys.

## Compatibility

The old tuple-unpacking API is intentionally removed. Callers must use named
keys so the API can support multiple test dataframes without ambiguous
positional ordering.
