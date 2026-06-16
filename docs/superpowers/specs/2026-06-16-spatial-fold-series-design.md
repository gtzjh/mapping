# Spatial Fold Series Return Design

## Goal

Change `SpatialSplitter.group_folds()` so it returns only the fold assignment
data as an unnamed `pd.Series`, instead of a one-column DataFrame with the
fixed public column name `_spatial_fold`.

This keeps the spatial fold computation independent from downstream table
column naming. Callers can decide whether to store the returned Series as
`_spatial_fold`, `spatial_fold`, `fold`, or any other project-specific column.

## Scope

This change covers only:

- `model0/utils/spatialSplit.py`
- `model0/utils/__init__.py`
- `tests/test_spatialSplit.py`
- `tests/test_spatialSplitter_demo.py`

Do not modify `model0/data_loader.py` in this change. It currently expects the
old one-column DataFrame shape and will be migrated separately.

## Public API

`SpatialSplitter.group_folds()` keeps its existing input parameters:

```python
folds = SpatialSplitter(grid_size=0.1).group_folds(
    df,
    lon_col="decimalLongitude",
    lat_col="decimalLatitude",
    n_splits=5,
    label_col="label",
    random_state=42,
)
```

The return value becomes an unnamed `pd.Series`:

```text
sample_id
row_001    0
row_002    0
row_003    3
row_004    1
dtype: int64
```

Return contract:

- the object is a `pd.Series`;
- `folds.name is None`;
- the Series index is the original input index for rows that remain after
  existing validation and filtering;
- values are integer fold IDs;
- fold assignment semantics are unchanged from the existing implementation.

## Caller Usage

Because the Series is unnamed, callers must choose a name when adding it back to
a DataFrame.

Preferred pattern:

```python
folds = splitter.group_folds(...)
train_df = train_df.assign(spatial_fold=folds)
```

Existing callers that still need `_spatial_fold` can write:

```python
folds = splitter.group_folds(...)
train_df = train_df.assign(_spatial_fold=folds)
```

or:

```python
train_df = train_df.join(folds.rename("_spatial_fold"))
```

The method itself should not accept a fold column name parameter and should not
set a default public column name.

## Semantics Preserved

The change is only about return shape. The following behavior must stay the
same:

- a spatial grid is still the atomic assignment unit;
- all rows in the same grid receive the same fold ID;
- fold groups still balance grid counts as before;
- label-aware and region-aware assignment behavior stays unchanged;
- rows with missing labels or missing coordinates are filtered exactly as
  before;
- warnings and errors stay unchanged unless a test assertion only referenced the
  old return shape.

## Implementation Notes

In `model0/utils/spatialSplit.py`:

- remove the public `_PUBLIC_SPATIAL_FOLD_COL` dependency from the
  `group_folds()` return path;
- update `_expand_fold_assignments()` so it returns a Series indexed by original
  row IDs and containing integer fold IDs;
- set the returned Series name to `None`;
- update docstrings that currently describe a DataFrame or `_spatial_fold`
  column.

In `model0/utils/__init__.py`:

- replace the stale `train_test_spatialsplit` public export with
  `SpatialSplitter`;
- remove lazy loading for the removed legacy function;
- make `from model0.utils import SpatialSplitter` work;
- keep `SpatialSplitter` lazy-loaded so importing `model0.utils` for `Sampler`
  does not eagerly require DuckDB or the spatial stack.

In `tests/test_spatialSplit.py`:

- update return-shape tests to assert `isinstance(assignment, pd.Series)`;
- assert `assignment.name is None`;
- assert a named input index keeps its index name in the returned Series;
- assert the package-level `model0.utils` export includes and lazily exposes
  `SpatialSplitter`;
- replace direct `assignment["_spatial_fold"]` usage with direct Series usage;
- when a joined DataFrame is needed, name the Series inside the test, for
  example `df.assign(fold=assignment)` or
  `df.join(assignment.rename("fold"))`.

In `tests/test_spatialSplitter_demo.py`:

- update the demo to name the returned Series when joining or assigning it back
  to the training DataFrame.

## Out Of Scope

Do not update these files in this change:

- `model0/data_loader.py`
- `model0/main.py`
- `model0/models.py`
- AutoGluon tests that depend on `_spatial_fold`

Those call sites may continue to reflect the old contract until a separate
migration updates them.

## Verification

Run verification in the repository's `mapping` Conda environment:

```bash
conda run -n mapping pytest tests/test_spatialSplit.py tests/test_spatialSplitter_demo.py -q
conda run -n mapping ruff check model0/utils/spatialSplit.py model0/utils/__init__.py tests/test_spatialSplit.py tests/test_spatialSplitter_demo.py
```

Because `model0/data_loader.py` is intentionally out of scope, full model0 test
suite failures related to the old `group_folds()` return shape are not part of
this change.
