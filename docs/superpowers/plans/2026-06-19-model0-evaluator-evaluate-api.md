# Model0 Evaluator Evaluate API Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rename the model0 evaluator split API to `evaluate()` and fully remove precision-at-k support.

**Architecture:** Keep `Evaluator` as the only public class and preserve the existing single-split evaluation flow. This is an API cleanup: remove rank-based metric plumbing while leaving thresholded metrics, prediction CSVs, plots, and main summary aggregation unchanged.

**Tech Stack:** Python, pandas, Pydantic v2, scikit-learn metrics, imbalanced-learn, pytest, Ruff; verification must run through `conda run -n mapping2`.

---

## File Structure

- Modify `model0/evaluator.py`
  - Rename `Evaluator.evaluate_split()` to `Evaluator.evaluate()`.
  - Rename `_EvaluateSplitConfig` to `_EvaluateConfig`.
  - Remove `precision_at_k_values`, `precision_at_k`, and `_precision_at_k()`.

- Modify `model0/main.py`
  - Call `evaluator.evaluate(...)`.
  - Stop passing `precision_at_k_values`.

- Modify `tests/test_model0_evaluator.py`
  - Update all evaluator calls to `evaluate()`.
  - Delete precision-at-k-only tests and assertions.

- Modify `tests/test_model0_main.py`
  - Update fake evaluator API to `evaluate()`.
  - Update event names and assertions.
  - Assert no call includes `precision_at_k_values`.

- Modify `docs/dev/model0_evaluator.md`
  - Replace `evaluate_split()` API docs and examples with `evaluate()`.
  - Remove precision-at-k references.

## Task 1: Update Evaluator Tests For The New API

**Files:**
- Modify: `tests/test_model0_evaluator.py`

- [ ] **Step 1: Rename evaluator method calls in tests**

  Replace every `evaluator.evaluate_split(` call with:

  ```python
  evaluator.evaluate(
  ```

  Rename test function names from `test_evaluate_split_*` to `test_evaluate_*`.

- [ ] **Step 2: Remove `precision_at_k_values` arguments from remaining calls**

  Delete this keyword argument from each evaluator call:

  ```python
  precision_at_k_values=(1,),
  ```

  Also delete variants such as:

  ```python
  precision_at_k_values=(1, 3, 5),
  precision_at_k_values=(1, 3, 5, 10),
  ```

- [ ] **Step 3: Delete precision-at-k-only validation tests**

  Remove these entire test functions:

  ```python
  def test_evaluate_split_rejects_non_positive_k() -> None:
      ...

  def test_evaluate_split_rejects_duplicate_k_values() -> None:
      ...

  def test_evaluate_split_rejects_non_iterable_k_values_with_validation_error() -> None:
      ...
  ```

- [ ] **Step 4: Delete precision-at-k-only behavior tests**

  Remove these entire test functions:

  ```python
  def test_evaluate_split_precision_at_k_uses_probability_ranking(
      tmp_path: Path,
  ) -> None:
      ...

  def test_evaluate_split_precision_at_k_clamps_k_to_sample_count(
      tmp_path: Path,
  ) -> None:
      ...
  ```

- [ ] **Step 5: Remove precision-at-k assertions from retained tests**

  In the result metrics test, delete:

  ```python
  assert result.precision_at_k == {1: 1.0, 3: 2 / 3, 5: 2 / 3}
  ```

  In the logging test, delete:

  ```python
  assert "precision@1:" in log_text
  assert "precision@3:" in log_text
  assert "precision@5:" in log_text
  assert "precision@10:" in log_text
  ```

- [ ] **Step 6: Run evaluator tests and confirm expected failure**

  Run:

  ```bash
  conda run -n mapping2 python -m pytest tests/test_model0_evaluator.py -q
  ```

  Expected before implementation: failures mention missing `Evaluator.evaluate` or stale evaluator implementation accepting old API.

## Task 2: Update Evaluator Implementation

**Files:**
- Modify: `model0/evaluator.py`
- Test: `tests/test_model0_evaluator.py`

- [ ] **Step 1: Remove unused `Sequence` import**

  Change:

  ```python
  from collections.abc import Hashable, Sequence
  ```

  To:

  ```python
  from collections.abc import Hashable
  ```

- [ ] **Step 2: Rename the config model and remove precision-at-k field validation**

  Change:

  ```python
  class _EvaluateSplitConfig(BaseModel):
      model_config = ConfigDict(arbitrary_types_allowed=True, strict=True)

      split_name: str = Field(pattern=r"\S")
      data: InstanceOf[pd.DataFrame]
      y_name: str = Field(pattern=r"\S")
      decision_threshold: StrictFloat = Field(ge=0.0, le=1.0)
      prediction_csv_path: Path
      pr_curve_path: Path
      confusion_matrix_path: Path
      precision_at_k_values: tuple[int, ...]
  ```

  To:

  ```python
  class _EvaluateConfig(BaseModel):
      model_config = ConfigDict(arbitrary_types_allowed=True, strict=True)

      split_name: str = Field(pattern=r"\S")
      data: InstanceOf[pd.DataFrame]
      y_name: str = Field(pattern=r"\S")
      decision_threshold: StrictFloat = Field(ge=0.0, le=1.0)
      prediction_csv_path: Path
      pr_curve_path: Path
      confusion_matrix_path: Path
  ```

  In `_validate_split_contract()`, keep only:

  ```python
  if self.data.empty:
      raise ValueError("data must not be empty.")
  if self.y_name not in self.data.columns:
      raise ValueError(f"data is missing label column: {self.y_name}")
  return self
  ```

- [ ] **Step 3: Remove precision-at-k from result model**

  Delete this field from `_SplitEvaluationResult`:

  ```python
  precision_at_k: dict[int, float]
  ```

- [ ] **Step 4: Rename public method and update signature**

  Change:

  ```python
  def evaluate_split(
      self,
      *,
      split_name: str,
      data: pd.DataFrame,
      y_name: str,
      decision_threshold: float,
      prediction_csv_path: Path,
      pr_curve_path: Path,
      confusion_matrix_path: Path,
      precision_at_k_values: Sequence[int],
  ) -> _SplitEvaluationResult:
  ```

  To:

  ```python
  def evaluate(
      self,
      *,
      split_name: str,
      data: pd.DataFrame,
      y_name: str,
      decision_threshold: float,
      prediction_csv_path: Path,
      pr_curve_path: Path,
      confusion_matrix_path: Path,
  ) -> _SplitEvaluationResult:
  ```

- [ ] **Step 5: Update the method docstring**

  Replace the first line with:

  ```python
  """Evaluate one split and save prediction CSV, PR curve, and matrix.
  ```

  Remove the `precision_at_k_values` Args entry.

  Change the Returns description to:

  ```python
  A private split-evaluation result with sample counts, metrics, and output paths.
  ```

- [ ] **Step 6: Update config validation call**

  Change:

  ```python
  config = _EvaluateSplitConfig.model_validate(
      {
          "split_name": split_name,
          "data": data,
          "y_name": y_name,
          "decision_threshold": decision_threshold,
          "prediction_csv_path": prediction_csv_path,
          "pr_curve_path": pr_curve_path,
          "confusion_matrix_path": confusion_matrix_path,
          "precision_at_k_values": precision_at_k_values,
      }
  )
  ```

  To:

  ```python
  config = _EvaluateConfig.model_validate(
      {
          "split_name": split_name,
          "data": data,
          "y_name": y_name,
          "decision_threshold": decision_threshold,
          "prediction_csv_path": prediction_csv_path,
          "pr_curve_path": pr_curve_path,
          "confusion_matrix_path": confusion_matrix_path,
      }
  )
  ```

- [ ] **Step 7: Remove precision-at-k calculation and logging**

  Delete:

  ```python
  precision_at_k = _precision_at_k(
      y_true_binary=y_true_binary,
      positive_scores=positive_scores,
      precision_at_k_values=config.precision_at_k_values,
  )
  ```

  Delete:

  ```python
  for k, value in precision_at_k.items():
      logger.info(f"precision@{k}: {value:.6f}")
  ```

- [ ] **Step 8: Remove precision-at-k from returned result**

  Delete this argument from `_SplitEvaluationResult(...)`:

  ```python
  precision_at_k=precision_at_k,
  ```

- [ ] **Step 9: Delete helper function**

  Delete the whole `_precision_at_k()` function at the bottom of `model0/evaluator.py`:

  ```python
  def _precision_at_k(
      *,
      y_true_binary: pd.Series,
      positive_scores: pd.Series,
      precision_at_k_values: Sequence[int],
  ) -> dict[int, float]:
      ...
  ```

- [ ] **Step 10: Run evaluator tests**

  Run:

  ```bash
  conda run -n mapping2 python -m pytest tests/test_model0_evaluator.py -q
  ```

  Expected: all tests in `tests/test_model0_evaluator.py` pass.

## Task 3: Update Main Orchestration And Main Tests

**Files:**
- Modify: `model0/main.py`
- Modify: `tests/test_model0_main.py`

- [ ] **Step 1: Update main call site**

  In `model0/main.py`, change:

  ```python
  result = evaluator.evaluate_split(
      split_name=split_name,
      data=split_data,
      y_name=Y_NAME,
      decision_threshold=decision_threshold,
      prediction_csv_path=results_dir / f"{split_name}_predictions.csv",
      pr_curve_path=results_dir / f"{split_name}_pr_curve.jpg",
      confusion_matrix_path=results_dir / f"{split_name}_confusion_matrix.jpg",
      precision_at_k_values=(1, 3, 5),
  )
  ```

  To:

  ```python
  result = evaluator.evaluate(
      split_name=split_name,
      data=split_data,
      y_name=Y_NAME,
      decision_threshold=decision_threshold,
      prediction_csv_path=results_dir / f"{split_name}_predictions.csv",
      pr_curve_path=results_dir / f"{split_name}_pr_curve.jpg",
      confusion_matrix_path=results_dir / f"{split_name}_confusion_matrix.jpg",
  )
  ```

- [ ] **Step 2: Update fake evaluator in main tests**

  In `tests/test_model0_main.py`, rename:

  ```python
  self.evaluate_split_kwargs: list[dict[str, Any]] = []
  ```

  To:

  ```python
  self.evaluate_kwargs: list[dict[str, Any]] = []
  ```

  Rename:

  ```python
  def evaluate_split(self, **kwargs: Any) -> object:
      self.evaluate_split_kwargs.append(kwargs)
      seed = self.init_kwargs["predictor"].seed
      split_name = kwargs["split_name"]
      events.append(("evaluate_split", (seed, split_name)))
  ```

  To:

  ```python
  def evaluate(self, **kwargs: Any) -> object:
      self.evaluate_kwargs.append(kwargs)
      seed = self.init_kwargs["predictor"].seed
      split_name = kwargs["split_name"]
      events.append(("evaluate", (seed, split_name)))
  ```

  In the returned `SimpleNamespace`, delete:

  ```python
  precision_at_k={1: 1.0},
  ```

- [ ] **Step 3: Update main test assertions**

  Change:

  ```python
  split_calls = evaluator.evaluate_split_kwargs
  ```

  To:

  ```python
  split_calls = evaluator.evaluate_kwargs
  ```

  Replace:

  ```python
  assert all(call["precision_at_k_values"] == (1, 3, 5) for call in split_calls)
  ```

  With:

  ```python
  assert all("precision_at_k_values" not in call for call in split_calls)
  ```

  Replace event assertions using `"evaluate_split"` with `"evaluate"`.

- [ ] **Step 4: Run main tests**

  Run:

  ```bash
  conda run -n mapping2 python -m pytest tests/test_model0_main.py -q
  ```

  Expected: all tests in `tests/test_model0_main.py` pass.

## Task 4: Update Evaluator Documentation

**Files:**
- Modify: `docs/dev/model0_evaluator.md`

- [ ] **Step 1: Replace public API name**

  Replace prose references to:

  ```text
  evaluate_split()
  ```

  With:

  ```text
  evaluate()
  ```

  Keep historical references in old files outside this document unchanged.

- [ ] **Step 2: Update signature block**

  Change:

  ```python
  def evaluate_split(
      self,
      *,
      split_name: str,
      data: pd.DataFrame,
      y_name: str,
      decision_threshold: float,
      prediction_csv_path: Path,
      pr_curve_path: Path,
      confusion_matrix_path: Path,
      precision_at_k_values: Sequence[int],
  ) -> _SplitEvaluationResult:
      ...
  ```

  To:

  ```python
  def evaluate(
      self,
      *,
      split_name: str,
      data: pd.DataFrame,
      y_name: str,
      decision_threshold: float,
      prediction_csv_path: Path,
      pr_curve_path: Path,
      confusion_matrix_path: Path,
  ) -> _SplitEvaluationResult:
      ...
  ```

- [ ] **Step 3: Remove precision-at-k documentation**

  Delete bullets or sentences that mention:

  ```text
  precision_at_k_values
  precision_at_k
  precision@k
  ```

  This includes input requirements, return fields, logs, example calls, test coverage, and notes.

- [ ] **Step 4: Fix verification environment in touched command examples**

  In the verification section, use the repository-required environment name:

  ```bash
  conda run -n mapping2 python -m pytest tests/test_model0_evaluator.py
  conda run -n mapping2 python -m pytest tests/test_autogluon_models.py tests/test_model0_main.py tests/test_data_loader.py
  conda run -n mapping2 python -m mypy model0/evaluator.py model0/models.py model0/main.py model0/data_loader.py
  conda run -n mapping2 python -m ruff check model0/evaluator.py model0/models.py model0/main.py model0/data_loader.py tests/test_model0_evaluator.py tests/test_autogluon_models.py tests/test_model0_main.py tests/test_data_loader.py
  conda run -n mapping2 python -m py_compile model0/evaluator.py model0/models.py model0/main.py model0/data_loader.py
  ```

- [ ] **Step 5: Search docs for stale current-contract references**

  Run:

  ```bash
  rg -n "evaluate_split|precision_at_k|precision_at_k_values|precision@k" docs/dev/model0_evaluator.md
  ```

  Expected: no matches.

## Task 5: Final Search, Python Review, And Verification

**Files:**
- Review: `model0/evaluator.py`
- Review: `model0/main.py`
- Review: `tests/test_model0_evaluator.py`
- Review: `tests/test_model0_main.py`
- Review: `docs/dev/model0_evaluator.md`

- [ ] **Step 1: Search current code and tests for stale API**

  Run:

  ```bash
  rg -n "evaluate_split|precision_at_k|precision_at_k_values|precision@k" model0 tests docs/dev/model0_evaluator.md
  ```

  Expected: no matches in current API docs, production code, or active tests.

- [ ] **Step 2: Run focused test verification**

  Run:

  ```bash
  conda run -n mapping2 python -m pytest tests/test_model0_evaluator.py tests/test_model0_main.py
  ```

  Expected: all selected tests pass.

- [ ] **Step 3: Run Ruff verification**

  Run:

  ```bash
  conda run -n mapping2 python -m ruff check model0/evaluator.py model0/main.py tests/test_model0_evaluator.py tests/test_model0_main.py
  ```

  Expected: Ruff reports no issues.

- [ ] **Step 4: Run Python completion review**

  Manually inspect the changed Python files for:

  - Public method name and docstring consistency.
  - No stale precision-at-k imports, fields, variables, logs, or tests.
  - No unrelated behavior changes to prediction CSVs, plots, threshold semantics, or summary metrics.
  - Pydantic validation still covers non-empty data, label column, and strict float threshold.

- [ ] **Step 5: Inspect git diff**

  Run:

  ```bash
  git diff -- model0/evaluator.py model0/main.py tests/test_model0_evaluator.py tests/test_model0_main.py docs/dev/model0_evaluator.md docs/superpowers/specs/2026-06-19-model0-evaluator-evaluate-api-design.md docs/superpowers/plans/2026-06-19-model0-evaluator-evaluate-api.md
  ```

  Expected: diff is limited to the API rename, precision-at-k removal, docs, and plan/spec files.

