# Model0 Evaluator Evaluate API Design

## Goal

Rename the single-split evaluator entrypoint from `evaluate_split()` to `evaluate()` and completely remove precision-at-k support.

## Accepted Requirement

- `Evaluator.evaluate_split()` becomes `Evaluator.evaluate()`.
- `model0/main.py` must call `evaluate()`.
- `precision_at_k_values` is removed from the evaluator API.
- Precision-at-k is not retained as a fixed or implicit metric.
- The evaluator no longer validates precision-at-k values, calculates precision-at-k, returns precision-at-k, or logs precision-at-k.
- Existing thresholded evaluation behavior remains unchanged for prediction CSVs, PR curves, confusion matrices, and summary metrics.

## Affected Components

- `model0/evaluator.py`
  - Rename the public method to `evaluate()`.
  - Rename `_EvaluateSplitConfig` to `_EvaluateConfig` for consistency.
  - Remove `precision_at_k_values` from config validation.
  - Remove `precision_at_k` from `_SplitEvaluationResult`.
  - Delete `_precision_at_k()`.
  - Remove precision-at-k logging.

- `model0/main.py`
  - Replace `evaluator.evaluate_split(...)` with `evaluator.evaluate(...)`.
  - Stop passing `precision_at_k_values`.
  - Keep repeated spatial holdout summary metrics unchanged.

- `tests/test_model0_evaluator.py`
  - Update calls to `evaluate()`.
  - Remove tests that only cover precision-at-k validation, ranking, clamping, return values, or logging.
  - Keep tests for constructor validation, threshold validation, CSV output, plots, imbalanced report logging, and returned core metrics.

- `tests/test_model0_main.py`
  - Update the fake evaluator method to `evaluate()`.
  - Assert main no longer passes `precision_at_k_values`.

- `docs/dev/model0_evaluator.md`
  - Document `evaluate()` as the public split-evaluation API.
  - Remove precision-at-k from signatures, examples, result fields, logs, tests, and notes.

## Verification

Run all relevant checks in the required `mapping2` Conda environment:

```bash
conda run -n mapping2 python -m pytest tests/test_model0_evaluator.py tests/test_model0_main.py
conda run -n mapping2 python -m ruff check model0/evaluator.py model0/main.py tests/test_model0_evaluator.py tests/test_model0_main.py
```

