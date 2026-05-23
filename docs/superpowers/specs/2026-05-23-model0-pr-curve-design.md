# Model0 PR Curve And Single Test Split Design

Date: 2026-05-23

## Goal

Update the `model0` training workflow so it no longer uses F2-based decision
threshold calibration, no longer evaluates multiple test splits, and saves PR
curve figures for train, validation, and test data.

## Accepted Requirements

- Remove all F2 metric and threshold-calibration functionality from
  `model0/models.py`.
- Do not tune or set a decision threshold from validation data.
- Do not run fixed threshold iteration.
- Keep the current classification reports.
- Save one PR curve figure for each split:
  - `train_pr_curve.jpg`
  - `validation_pr_curve.jpg`
  - `test_pr_curve.jpg`
- Each PR curve figure must contain both the positive-class PR curve and the
  `background` negative-class PR curve.
- Use only the current first test split, `test_non_inaturalist_data`, as the
  final test set.
- Simplify the data and model interfaces to use one test `DataFrame`, not a
  mapping of named test sets.

## Data Loading Design

`model0/data_loader.py` will return three data frames:

```python
train_data, val_data, test_data
```

`test_data` will be the same data currently produced as
`test_non_inaturalist_data`. The loader will stop generating, sparsifying,
logging, and returning the current iNaturalist and urban test views.

## Main Workflow Design

`model0/main.py` will unpack the simplified loader return value and save:

```text
train.csv
val.csv
test.csv
```

It will call `run_autogluon()` with a single `test_data` argument.

## Model Evaluation Design

`model0/models.py` will remove:

- `make_scorer` import
- `fbeta_score` import
- `DECISION_THRESHOLD_METRIC_NAME`
- `DECISION_THRESHOLD_F_BETA`
- `_make_f2_decision_threshold_scorer()`
- `_get_decision_threshold_positive_label()`
- `predictor.calibrate_decision_threshold()`
- `predictor.set_decision_threshold()`

`run_autogluon()` will keep using AutoGluon binary classification and will keep
logging classification reports for train, validation, and test predictions
using `predictor.predict()` with AutoGluon's default prediction behavior.

Test evaluation will operate on a single `test_data` frame. The test confusion
matrix output will use the simplified name:

```text
test_confusion_matrix.jpg
```

## PR Curve Design

Add a helper in `model0/models.py` to save PR curves. The helper will:

- call `predictor.predict_proba(data, as_multiclass=True)`;
- use `sklearn.metrics.precision_recall_curve()`;
- plot the positive class using `positive_class`;
- plot the negative class using `BACKGROUND_LABEL`;
- put both curves in one figure with labels, axes, legend, and title;
- save the figure at the requested path.

If a required probability column is missing or a split has no samples for a
curve's target class, the helper will log a warning and skip that curve. If no
curve can be drawn for a split, it will log a warning and skip saving that PR
figure.

## Tests

Update `tests/test_autogluon_models.py` to match the new behavior:

- keep coverage that `positive_class` is forwarded to `TabularPredictor`;
- remove the F2 threshold calibration test;
- assert threshold calibration is not called;
- cover the single-test-data `run_autogluon()` interface;
- cover that PR curve output requests probabilities and writes train,
  validation, and test PR curve files.

Verification will use the repository-required Conda environment:

```bash
conda run -n mapping python -m mypy model0/models.py model0/main.py model0/data_loader.py tests/test_autogluon_models.py
conda run -n mapping python -m ruff check model0/models.py model0/main.py model0/data_loader.py tests/test_autogluon_models.py
conda run -n mapping python -m py_compile model0/models.py model0/main.py model0/data_loader.py tests/test_autogluon_models.py
conda run -n mapping python -m pytest tests/test_autogluon_models.py
```
