# Model0 Spatial CV Training Design

## Goal

Update `model0` data loading and AutoGluon training so validation data is used
only for decision-threshold selection, while training uses spatially grouped
bagging folds.

The accepted behavior is:

- Downsample the labeled dataset once with the existing stratified negative
  sampling logic.
- Split the downsampled data into train/test with `SpatialSplitter.split()`.
- Split the initial train side into final train/validation with the same
  `SpatialSplitter.split()` settings except `test_size=0.125`.
- Add `_spatial_fold` to final `train_df` with `SpatialSplitter.group_folds()`.
- Train AutoGluon with `TabularPredictor(groups="_spatial_fold")`.
- Stop passing `val_data` to AutoGluon as `tuning_data`.

## Data Loading

`model0/data_loader.py` should import and use `SpatialSplitter` instead of the
removed legacy `train_test_spatialsplit` API.

`load_dataset()` should expose explicit keyword defaults for the spatial split
and fold settings:

- `spatial_grid_size: float = 10_000`
- `spatial_crs: int = 3035`
- `spatial_buffer_distance: float = 1_000`
- `test_size: float = 0.2`
- `validation_size: float = 0.125`
- `train_fold_count: int = 5`

The region file stays at `sync/GISData/regions/ISO3166A2_4326.shp`, with
`region_col="ISO_A2_EH"`.

Processing flow:

1. Read parquet input.
2. Apply year, continent, and bounding-box filters.
3. Create `label`.
4. Run `sparse_by_stratified_target()` on the full labeled dataset.
5. Create one `SpatialSplitter(grid_size=spatial_grid_size, crs=spatial_crs)`.
6. Split sampled data into `initial_train_df` and `test_df` with
   `test_size=0.2` and `buffer_distance=1_000`.
7. Split `initial_train_df` into `train_df` and `val_df` with
   `test_size=0.125` and the same buffer/grid/CRS settings.
8. Call `group_folds()` on final `train_df` with `n_splits=5`, the label
   column, the same CRS/grid settings, and the same region file/column.
9. Join the returned `_spatial_fold` assignment onto `train_df`.

Returned columns:

- `train_data`: `A00` through `A63`, `label`, `_spatial_fold`
- `val_data`: `A00` through `A63`, `label`
- `test_data`: `A00` through `A63`, `label`

The validation and test data must not include `_spatial_fold`; AutoGluon
requires the groups column only in training data and rejects it in validation
data when validation data is passed.

## AutoGluon Training

`model0/models.py` should make `run_autogluon()` a train-only API:

- Remove the `val_data` parameter.
- Add `groups_col: str = "_spatial_fold"`.
- Add `num_bag_folds: int = 5`.
- Validate that `train_data` contains `groups_col`.
- Build `data_train` from all train columns, including `groups_col` and the
  label.
- Instantiate `TabularPredictor(..., groups=groups_col)`.
- Call `.fit(data_train, tuning_data=None, num_bag_folds=num_bag_folds,
  use_bag_holdout=False, ...)`.

Compatibility checks against the installed AutoGluon API:

- `groups` belongs to `TabularPredictor.__init__`, not `.fit()`.
- AutoGluon removes the groups column from predictive features.
- When `groups` is provided, AutoGluon uses the unique group values as the
  bagging folds.
- `use_bag_holdout=True` should not be used for this design because validation
  data is no longer tuning data.

The existing `sample_weight="balance_weight"`, `positive_class`, `eval_metric`,
`presets`, random seed forwarding, `ag_args_ensemble`, and excluded AutoMM model
behavior should stay in place unless a direct compatibility issue appears.

## Main Flow

`model0/main.py` should:

- Replace `GRID_STEP` with explicit projected-grid constants:
  `SPATIAL_GRID_SIZE = 10_000`, `SPATIAL_CRS = 3035`,
  `SPATIAL_BUFFER_DISTANCE = 1_000`, `VALIDATION_SIZE = 0.125`, and
  `TRAIN_FOLD_COUNT = 5`.
- Pass those constants to `load_dataset()`.
- Stop passing `val_data` to `run_autogluon()`.
- Continue using `val_data` for
  `predictor.calibrate_decision_threshold(..., metric="f1")`.
- Continue evaluating Train, Validation, and Test with one selected threshold.

## Documentation

`docs/dev/model0_evaluator.md` must be updated because it currently documents
validation data as AutoGluon `tuning_data`. The revised document should state
that validation is only for threshold calibration and validation-split
evaluation, while AutoGluon training uses `_spatial_fold` groups in train data.

## Tests

Update focused tests rather than broad workflow tests:

- `tests/test_data_loader.py`: mock `SpatialSplitter`, assert two `split()`
  calls with projected CRS, 10 km grid size, 1 km buffer, test sizes `0.2` and
  `0.125`, and one `group_folds()` call with `n_splits=5`.
- `tests/test_autogluon_models.py`: assert `TabularPredictor` receives
  `groups="_spatial_fold"`, `.fit()` receives `tuning_data=None`,
  `num_bag_folds=5`, and `use_bag_holdout=False`.
- `tests/test_model0_main.py`: assert `run_autogluon()` receives only
  `train_data`, no `val_data`, and receives the fold/group settings if exposed
  at the call site.
- Update tests that currently expect validation data to be AutoGluon tuning
  data.

Verification must run in the project Conda environment:

```bash
conda run -n mapping python -m pytest tests/test_data_loader.py tests/test_autogluon_models.py tests/test_model0_main.py
conda run -n mapping python -m ruff check model0/data_loader.py model0/models.py model0/main.py tests/test_data_loader.py tests/test_autogluon_models.py tests/test_model0_main.py
conda run -n mapping python -m py_compile model0/data_loader.py model0/models.py model0/main.py
```

## Risks

- Some spatial folds may lack one class. `SpatialSplitter.group_folds()` already
  warns when complete class coverage is impossible; this should be visible in
  logs but should not silently disable training.
- Buffer filtering can shrink validation or test data. Empty splits should fail
  fast rather than train with misleading evaluation data.
- AutoGluon `groups` is experimental. Keep the parameter path small and covered
  by tests so a future AutoGluon upgrade fails clearly.
- The old `utils.__init__` export still references `train_test_spatialsplit`.
  This change does not need that legacy export, but tests may expose it as a
  cleanup item if imports still route through `utils`.
