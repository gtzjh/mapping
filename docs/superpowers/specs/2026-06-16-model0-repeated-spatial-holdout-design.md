# Model0 Repeated Spatial Holdout Design

## Goal

Extend `model0` so one experiment can run the full GBIF-derived machine
learning pipeline under configurable random seeds and report more robust
Train, Validation, and Test metrics as mean and standard deviation.

The result should be interpreted as repeated spatial holdout performance over
complete pipeline repeats, not merely model-initialization variability.

## Accepted Experimental Semantics

The data has no official or community-standard test benchmark. Therefore the
first implementation should evaluate full-pipeline robustness by rerunning the
spatial holdout workflow for each configured seed.

Each seed controls one complete pipeline repeat:

1. Read and filter the GBIF-derived parquet data.
2. Create the binary target label.
3. Downsample negative records.
4. Split the sampled data into spatial train/test sets.
5. Split the initial train side into spatial train/validation sets.
6. Assign spatial fold groups to the final train set.
7. Train AutoGluon.
8. Calibrate the decision threshold on that seed's validation set.
9. Evaluate Train, Validation, and Test with that seed's threshold.

The main configuration should use:

```python
RANDOM_STATES = (42,)
```

The default remains a single run so an ordinary script execution does not
unexpectedly multiply AutoGluon runtime. Users can opt into repeated holdout by
editing the tuple, for example:

```python
RANDOM_STATES = (42, 43, 44, 45, 46)
```

For the first implementation, there is only one root seed per repeat. The same
seed is passed to both `load_dataset(random_state=seed)` and
`run_autogluon(random_state=seed)`. Do not introduce separate stage seeds or
derived seed streams in this change.

## Output Layout

Keep the existing per-taxon root directory:

```text
Results/<taxon>/
```

Write each seed repeat under a seed-specific directory:

```text
Results/<taxon>/seed_<random_state>/
```

Seed directory names must not be zero-padded. Examples:

```text
seed_1
seed_42
seed_100
```

Each seed directory contains the existing per-run artifacts:

```text
Results/<taxon>/seed_<seed>/
  autogluon/
  train_predictions.csv
  validation_predictions.csv
  test_predictions.csv
  train_pr_curve.jpg
  validation_pr_curve.jpg
  test_pr_curve.jpg
  train_confusion_matrix.jpg
  validation_confusion_matrix.jpg
  test_confusion_matrix.jpg
```

`run_autogluon()` can keep writing AutoGluon artifacts to
`results_dir / "autogluon"` because `results_dir` will be the seed directory.

The cross-seed summary is written to:

```text
Results/<taxon>/metrics_summary.csv
```

Repeated execution of the same taxon and same seed may overwrite that seed
directory and regenerate `metrics_summary.csv`. The first implementation does
not add timestamped experiment directories or overwrite protection.

## Evaluation Result Contract

`Evaluator.evaluate_split()` currently returns a private `_SplitEvaluationResult`
with counts, average precision, PR baseline, precision@k values, and output
paths. This result must be extended so `model0/main.py` can aggregate core
metrics without parsing logs.

Add these returned fields:

```text
precision
recall
f1
```

The new metrics are computed from the same split-level binary predictions used
for prediction CSVs and confusion matrices:

```python
y_pred_binary = positive_scores > decision_threshold
```

`average_precision` remains probability-ranking based, using
`average_precision_score(y_true_binary, positive_scores)`.

The result object can remain private for this change. Do not rename
`_SplitEvaluationResult` unless implementation details require it.

## Summary CSV Contract

Only one summary CSV is required. Do not write a `metrics_by_seed.csv` in the
first implementation.

`metrics_summary.csv` uses a wide format with one row per taxon. Required
metadata columns:

```text
taxon
n_success
n_failed
failed_seeds
```

Required metric columns cover Train, Validation, and Test splits and these core
metrics:

```text
f1
precision
recall
average_precision
```

Column naming should be:

```text
<split>_<metric>_mean
<split>_<metric>_std
```

where `<split>` is lowercase:

```text
train
validation
test
```

Examples:

```text
train_f1_mean
train_f1_std
validation_average_precision_mean
validation_average_precision_std
test_recall_mean
test_recall_std
```

Use pandas sample standard deviation semantics (`ddof=1`). If only one seed
succeeds for a taxon, the standard deviation columns should be missing/NaN
rather than forced to zero.

## Failure Handling

One failing `taxon + seed` repeat must not stop the full experiment.

If any step fails for a seed, including data loading, AutoGluon training,
decision-threshold calibration, or split evaluation:

1. Log the exception with the taxon and seed.
2. Record the seed in `failed_seeds`.
3. Continue with the next seed.

If all seeds fail for a taxon, still write one `metrics_summary.csv` row for
that taxon. The row should include `n_success=0`, `n_failed` equal to the number
of configured seeds, `failed_seeds`, and empty metric values.

## Main Flow

`model0/main.py` should loop over target taxa, then over `RANDOM_STATES`.

For each taxon:

1. Create `Results/<taxon>/`.
2. Initialize an in-memory collection of successful split results.
3. Initialize a list of failed seeds.
4. For each seed in `RANDOM_STATES`, create `Results/<taxon>/seed_<seed>/`.
5. Pass the seed to `load_dataset()` and `run_autogluon()`.
6. Calibrate the decision threshold on that seed's validation set.
7. Evaluate Train, Validation, and Test.
8. Store returned split results for summary aggregation.
9. Call `predictor.save_space()` after successful evaluation.
10. After all seeds for the taxon finish, write `metrics_summary.csv`.

The existing keepalive behavior in `run_entrypoint()` is unchanged.

## Documentation

Because this change affects evaluator public use in `model0/main.py` and the
evaluator result fields, update `docs/dev/model0_evaluator.md` in the
implementation.

The documentation should describe:

- `RANDOM_STATES` as the repeated spatial holdout seed configuration.
- Seed-specific output directories.
- `evaluate_split()` returning `precision`, `recall`, and `f1`.
- `metrics_summary.csv` as the only required cross-seed summary output.
- The interpretation of `mean +/- std` as complete-pipeline repeated spatial
  holdout variability.

## Tests

Update focused tests instead of adding broad end-to-end AutoGluon tests.

### `tests/test_model0_evaluator.py`

Add or update coverage so `evaluate_split()` returns:

- `precision`
- `recall`
- `f1`

The expected values should be derived from the same thresholded binary
predictions used by the existing prediction CSV and confusion matrix tests.

### `tests/test_model0_main.py`

Add or update coverage for:

- `RANDOM_STATES = (1, 100)` runs both seeds.
- Seed output directories are exactly `seed_1` and `seed_100`.
- Each seed is passed to both `load_dataset()` and `run_autogluon()`.
- Evaluation output paths are under each seed directory.
- `metrics_summary.csv` is written in wide format.
- A failing seed is logged, skipped, and included in `failed_seeds` while later
  seeds still run.
- If all seeds fail, a summary row is still written with empty metrics.

### Verification

Run all Python verification through the repository Conda environment:

```bash
conda run -n mapping python -m pytest tests/test_model0_evaluator.py tests/test_model0_main.py
conda run -n mapping python -m ruff check model0/evaluator.py model0/main.py tests/test_model0_evaluator.py tests/test_model0_main.py
conda run -n mapping python -m py_compile model0/evaluator.py model0/main.py
```

## Out Of Scope

Do not implement these in the first version:

- Separate `split_seed` and `training_seed` configuration.
- Internally derived stage-specific seed streams.
- `metrics_by_seed.csv`.
- Timestamped experiment directories.
- Parallel seed execution.
- Changes to AutoGluon model presets or per-model hyperparameters.
- Browser-based visualization or local URL workflows.

## Risks And Notes

AutoGluon seed control is best-effort. The existing random-state design already
notes that results are not guaranteed to be bit-for-bit identical across
machines, dependency versions, CPU scheduling, or backend model implementations.

Since `TIME_LIMIT` is time based, different CPU scheduling can still alter which
AutoGluon models finish within the limit. The repeated-holdout summary should be
treated as a robustness estimate, not an exact deterministic proof.

GBIF records are spatially autocorrelated, so repeated spatial holdout is more
appropriate than random row-wise train/test splitting for estimating
generalization under this project design.
