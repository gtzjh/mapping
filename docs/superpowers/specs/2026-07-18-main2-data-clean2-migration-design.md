# main2 data_clean2 Migration Design

## Goal

Update `model0/main2.py` to use the two-stage `data_clean2.Cleaner` API instead
of the legacy `data_clean.data_clean` function. Preserve the current grouping,
sampling, training, threshold calibration, and evaluation behavior except where
the new cleaner has an intentionally different input contract.

## Scope

The implementation changes `model0/main2.py` and adds focused tests in
`tests/test_model0_main2.py`.

The following are out of scope:

- changing `model0/data_clean2.py`, `model0/data_loader.py`, or `model0/main.py`;
- restoring a compatibility `data_clean()` function in `data_clean2`;
- retaining the legacy `continent` filter;
- running real parquet cleaning or AutoGluon training in tests;
- refactoring the existing training, evaluation, or predictor cleanup flow.

## Configuration Changes

Replace the legacy cleaning configuration with the parameters accepted by
`Cleaner.clean()` and `Cleaner.sparse()`:

- remove `DATASET_PATH`, because `data_clean2` reads its Step4, Step9, and
  Step12 inputs from its own module-level path constants;
- remove `CONTINENT`, because the new cleaner does not support continent
  filtering; the existing year and bounding-box filters remain active;
- replace `RECORD_THRESHOLD = 10` with `MINIMUM_RECORDS = 11` so the new
  inclusive `>=` rule preserves the old effective behavior of keeping taxa
  with more than 10 records;
- add `MAX_COORDINATE_UNCERTAINTY_IN_METERS = 10` and pass it explicitly;
- replace the scalar negative sampling ratio with
  `{"tree": 3, "shrub": 3, "herb": 3}` so each lifeform remains configurable
  while preserving the current ratio;
- retain `EXCLUDE_TARGET_GENUS = True`, `YEAR`, and `BOUNDING_BOX`.

## Architecture And Data Flow

Replace `from data_clean import data_clean` with
`from data_clean2 import Cleaner`.

Create one `Cleaner(target_level=TARGET_LEVEL)` inside each lifeform iteration.
This lifecycle is required because a `Cleaner` caches the first `clean()`
configuration and rejects a later call with different parameters. Each
lifeform follows this sequence:

1. Call `clean()` with `YEAR`, `BOUNDING_BOX`, the current lifeform,
   `MAX_COORDINATE_UNCERTAINTY_IN_METERS`, and `MINIMUM_RECORDS`.
2. If the cleaned frame is non-empty, call `sparse()` once with the complete
   lifeform `target_taxa` group, the per-lifeform negative ratio mapping, and
   `EXCLUDE_TARGET_GENUS`.
3. Reuse the sampled frame for every target taxon and every configured spatial
   split seed in that lifeform.
4. Leave the existing `load_dataset`, AutoGluon training, threshold
   calibration, evaluation, metrics summary, and predictor cleanup flow
   unchanged.

Sampling remains group-level rather than per-taxon. This preserves the current
training-data construction: all models in one lifeform group receive the same
sampled candidate frame before `load_dataset()` builds a taxon-specific label
and spatial split.

## Empty Data And Exceptions

Treat an empty frame as a valid no-data outcome:

- when `clean()` returns an empty frame, log a warning containing the current
  lifeform and target level, then skip that lifeform;
- when `sparse()` returns an empty frame, log a warning containing the current
  lifeform and target taxa, then skip that lifeform;
- do not create taxon or seed training work for a skipped lifeform.

Do not catch cleaning exceptions inside the lifeform loop. Unexpected failures
continue to propagate to the existing `main()` boundary, which records the full
exception. This keeps no-data outcomes distinct from execution failures.

Update the cleaning configuration log to remove the dataset path and continent
entries and report the maximum coordinate uncertainty, minimum record count,
and lifeform-specific negative sampling ratios.

## Tests And Verification

Add `tests/test_model0_main2.py` with fake top-level dependencies so tests do
not read real input data or start AutoGluon. The focused tests verify that:

- one `Cleaner` is created per lifeform with the configured target level;
- `clean()` receives the agreed year, bounding box, lifeform, 10-metre
  uncertainty limit, and minimum record count of 11;
- `sparse()` is called once for the whole target group with the three-lifeform
  ratio mapping and the target-genus exclusion setting;
- `load_dataset()` receives the frame returned by `sparse()`;
- an empty `clean()` result skips `sparse()`, loading, and training;
- an empty `sparse()` result skips loading and training;
- the existing per-taxon and per-seed orchestration remains intact.

Run verification in the required Conda environment:

```bash
conda run -n mapping2 pytest tests/test_model0_main2.py tests/test_data_clean2.py
conda run -n mapping2 ruff check model0/main2.py tests/test_model0_main2.py
conda run -n mapping2 ruff format --check model0/main2.py tests/test_model0_main2.py
```

The migration is complete when these checks pass, the legacy cleaner import and
obsolete configuration are absent from `main2.py`, and no files outside the
defined scope are changed by the implementation.
