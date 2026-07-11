# Model0 Evaluator Remove Pydantic Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove Pydantic and three private model classes from Model0 evaluator while preserving explicit validation and evaluation behavior.

**Architecture:** Validate public method arguments directly with ordinary Python checks, operate on those arguments without an intermediate config object, and return a plain dictionary. Keep the evaluator's calculations and artifacts unchanged, while emitting its evaluation summary through one logger call.

**Tech Stack:** Python, pandas, matplotlib, scikit-learn, imbalanced-learn, pytest, Ruff, Conda environment `mapping2`.

## Global Constraints

- Delete `_EvaluatorConfig`, `_EvaluateConfig`, and `_SplitEvaluationResult` from `model0/evaluator.py`.
- Remove all Pydantic imports and usage from `model0/evaluator.py`; do not alter Pydantic usage elsewhere.
- Preserve existing validation with direct Python checks: use `TypeError` for invalid types and `ValueError` for invalid values or contracts.
- Return `dict[str, Any]` from `Evaluator.evaluate()` with the same names and values as the removed result model.
- Combine the evaluation summary into exactly one `logger.info()` call without removing its existing content.
- Preserve threshold semantics, metrics, CSV schema, plots, and predictor lifecycle.
- Run every Python test and static check through `conda run -n mapping2`.

---

### Task 1: Replace Pydantic Models With Direct Validation

**Files:**
- Modify: `tests/test_model0_evaluator.py`
- Modify: `model0/evaluator.py`
- Modify: `model0/main.py`
- Modify: `docs/dev/model0_evaluator.md`

**Interfaces:**
- Consumes: Existing `Evaluator.__init__()` and `Evaluator.evaluate()` keyword arguments.
- Produces: `Evaluator.evaluate(...) -> dict[str, Any]` containing `split_name`, `sample_count`, `positive_count`, `average_precision`, `precision`, `recall`, `f1`, `pr_baseline`, `prediction_csv_path`, `pr_curve_path`, and `confusion_matrix_path`.

- [ ] **Step 1: Update tests to express the new contract**

Remove the Pydantic import. Change constructor and evaluation validation expectations to `TypeError` or `ValueError` according to the global constraints. Change result assertions to dictionary indexing and assert the exact result key set. Capture evaluator INFO records and assert there is exactly one record containing the heading, metrics, classification report, and saved paths.

- [ ] **Step 2: Run the focused tests and verify the expected failures**

Run:

```bash
conda run -n mapping2 python -m pytest tests/test_model0_evaluator.py -q
```

Expected: failures show the current implementation still raises Pydantic validation errors, returns `_SplitEvaluationResult`, and emits multiple INFO records.

- [ ] **Step 3: Implement direct validation and dictionary output**

Delete the three private Pydantic classes and all Pydantic imports. Put short explicit checks at the start of `__init__()` and `evaluate()`, then replace every `config.<name>` with its corresponding method argument. Return a dictionary with the exact keys listed in Interfaces. In `model0/main.py`, replace evaluation-result attribute access with dictionary indexing.

- [ ] **Step 4: Merge the evaluation log messages**

Replace the consecutive evaluation `logger.info()` calls with one deferred-formatting call whose literal format contains newline separators. Pass dynamic values as logger arguments and preserve the report and all three saved-path messages.

- [ ] **Step 5: Update the evaluator development guide**

Document built-in validation exceptions, direct validation, the dictionary return contract, and the single-record multiline INFO summary. Remove statements that describe `_SplitEvaluationResult` or Pydantic validation.

- [ ] **Step 6: Run focused verification**

Run:

```bash
conda run -n mapping2 python -m pytest tests/test_model0_evaluator.py -q
conda run -n mapping2 python -m ruff check model0/evaluator.py model0/main.py tests/test_model0_evaluator.py
conda run -n mapping2 python -m py_compile model0/evaluator.py model0/main.py
```

Expected: every command exits zero.

- [ ] **Step 7: Run integration verification**

Run:

```bash
conda run -n mapping2 python -m pytest tests/test_model0_main.py tests/test_autogluon_models.py -q
```

Expected: all tests pass, confirming `main.py` consumes the dictionary result correctly.

- [ ] **Step 8: Review scope and commit**

Inspect `git diff --check`, `git diff --stat`, and the complete diff. Confirm no Pydantic references remain in `model0/evaluator.py` and no unrelated files changed, then commit the implementation and documentation together.
