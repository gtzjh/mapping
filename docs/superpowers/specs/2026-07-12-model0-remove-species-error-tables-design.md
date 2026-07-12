# Remove Model0 Species Error Tables

## Goal

Remove the per-species false-positive and false-negative CSV outputs from the
model0 evaluator and simplify its public evaluation interface accordingly.

## Scope

- Remove `Evaluator._save_confused_species_table` and
  `Evaluator._save_missed_species_table`.
- Remove `actual_species` and `confusion_table_path` from `Evaluator.evaluate`.
- Remove validation, logging, and result metadata associated with those
  arguments.
- Stop `model0.main.pipeline` from deriving species labels or output paths for
  evaluator calls.
- Delete tests that exercise species error tables and update pipeline call
  assertions to the reduced interface.

## Preserved Behavior

`Evaluator.evaluate` continues to write the prediction CSV and PR-curve image,
calculate and log aggregate metrics, and return the remaining metrics and
output paths. Decision-threshold semantics and AutoGluon predictor lifecycle
handling remain unchanged.

## Verification

Run focused `pytest` coverage for `model0/evaluator.py` and `model0/main.py`,
then run Ruff checks for both changed Python files using the `mapping2` Conda
environment.
