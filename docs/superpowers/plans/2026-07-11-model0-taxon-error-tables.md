# Model0 Taxon Error Tables Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the single taxon confusion CSV with per-test-split `confused_taxa.csv` and `missed_taxa.csv` files that report false-positive and false-negative taxon counts.

**Architecture:** `Evaluator.evaluate()` will continue accepting `true_taxon` and `confusion_table_path`, but the path will become an output directory. Two focused private writers will derive the false-positive taxon breakdown and the single target-taxon false-negative summary from the already computed binary predictions; `model0/main.py` will isolate each test split in its own subdirectory.

**Tech Stack:** Python, pandas, pathlib, pytest, Ruff, Conda environment `mapping2`.

## Global Constraints

- Keep evaluator logic in `model0/evaluator.py`; do not move training or predictor cleanup out of their existing modules.
- Generate taxon error tables only for non-empty test splits; Train and Validation remain unchanged.
- Preserve the strict positive prediction rule `positive_probability > decision_threshold`.
- Do not pass `true_taxon` to `predict_proba()`.
- Do not change prediction CSVs, PR curves, threshold calibration, aggregate metrics, AutoGluon training, or predictor cleanup.
- Use `conda run -n mapping2` for every Python test and Ruff command.
- Run focused pytest and Ruff checks for all changed Python files.

## File Map

- Modify `model0/evaluator.py`: validate the output-directory contract and write both taxon error tables.
- Modify `tests/test_model0_evaluator.py`: define the two CSV contracts, edge cases, logging, and return-path behavior.
- Modify `model0/main.py`: pass a split-specific directory as `confusion_table_path`.
- Modify `tests/test_model0_main.py`: verify Train/Validation omission and distinct test-split directories.

---

### Task 1: Generate confused and missed taxa tables in Evaluator

**Files:**
- Modify: `tests/test_model0_evaluator.py:141-190`
- Modify: `tests/test_model0_evaluator.py:389-560`
- Modify: `tests/test_model0_evaluator.py:639-675`
- Modify: `model0/evaluator.py:69-244`
- Modify: `model0/evaluator.py:259-304`

**Interfaces:**
- Consumes: `Evaluator.evaluate(..., true_taxon: pd.Series | None, confusion_table_path: Path | None) -> dict[str, Any]` and the existing `y_pred_binary` series.
- Produces: `<confusion_table_path>/confused_taxa.csv`, `<confusion_table_path>/missed_taxa.csv`, and the unchanged result key `result["confusion_table_path"]` containing the directory or `None`.

- [ ] **Step 1: Replace the primary confusion-table test with a failing two-table contract test**

Replace `test_evaluate_writes_ranked_taxon_confusion_table` with:

```python
def test_evaluate_writes_confused_and_missed_taxa_tables(tmp_path: Path) -> None:
    data = _dataset(
        ["target", "target", "background", "background", "background", "background"]
    )
    true_taxon = pd.Series(
        ["target", "target", "species a", "species a", "species b", "species b"]
    )
    predictor = FakePredictor(_probabilities([0.9, 0.5, 0.8, 0.2, 0.7, 0.1]))
    evaluator = Evaluator(predictor=predictor, positive_class="target")
    confusion_table_path = tmp_path / "test_full"

    result = evaluator.evaluate(
        split_name="test_full",
        data=data,
        y_name="label",
        decision_threshold=0.5,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "pr.jpg",
        true_taxon=true_taxon,
        confusion_table_path=confusion_table_path,
    )

    confused_taxa = pd.read_csv(confusion_table_path / "confused_taxa.csv")
    assert confused_taxa.columns.tolist() == [
        "actual_taxon",
        "sample_count",
        "confused_count",
        "confusion_rate",
    ]
    assert confused_taxa["actual_taxon"].tolist() == ["species a", "species b"]
    assert confused_taxa["sample_count"].tolist() == [2, 2]
    assert confused_taxa["confused_count"].tolist() == [1, 1]
    assert confused_taxa["confusion_rate"].tolist() == pytest.approx([0.5, 0.5])

    missed_taxa = pd.read_csv(confusion_table_path / "missed_taxa.csv")
    assert missed_taxa.to_dict(orient="records") == [
        {
            "actual_taxon": "target",
            "sample_count": 2,
            "missed_count": 1,
            "miss_rate": 0.5,
        }
    ]
    assert result["confusion_table_path"] == confusion_table_path
    assert predictor.last_data is data
```

The target probability exactly equal to `0.5` verifies that the strict `>` rule counts that target sample as missed.

- [ ] **Step 2: Run the new contract test and verify the old implementation fails**

Run:

```bash
conda run -n mapping2 python -m pytest tests/test_model0_evaluator.py::test_evaluate_writes_confused_and_missed_taxa_tables -q
```

Expected: FAIL because the old implementation treats `confusion_table_path` as one CSV file and does not create either fixed filename.

- [ ] **Step 3: Update edge-case tests to the new schemas**

Replace `test_evaluate_writes_empty_taxon_confusion_table` with:

```python
def test_evaluate_writes_empty_confused_taxa_table(tmp_path: Path) -> None:
    data = _dataset(["target", "target"])
    evaluator = _evaluator(_probabilities([0.9, 0.8]))
    confusion_table_path = tmp_path / "test_full"

    evaluator.evaluate(
        split_name="test_full",
        data=data,
        y_name="label",
        decision_threshold=0.5,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "pr.jpg",
        true_taxon=pd.Series(["target", "target"]),
        confusion_table_path=confusion_table_path,
    )

    confused_taxa = pd.read_csv(confusion_table_path / "confused_taxa.csv")
    assert confused_taxa.empty
    assert confused_taxa.columns.tolist() == [
        "actual_taxon",
        "sample_count",
        "confused_count",
        "confusion_rate",
    ]
    missed_taxa = pd.read_csv(confusion_table_path / "missed_taxa.csv")
    assert missed_taxa.to_dict(orient="records") == [
        {
            "actual_taxon": "target",
            "sample_count": 2,
            "missed_count": 0,
            "miss_rate": 0.0,
        }
    ]
```

In the categorical, equal-rate sorting, and missing-taxon tests, set the directory and read the fixed filename with these exact replacements:

```python
confusion_table_path = tmp_path / "test_full"
confused_taxa = pd.read_csv(confusion_table_path / "confused_taxa.csv")
```

Rename each local `confusion_data` variable to `confused_taxa`. Replace the categorical test's count assertions with:

```python
assert confused_taxa["sample_count"].tolist() == [1, 2]
assert confused_taxa["confused_count"].tolist() == [1, 1]
assert confused_taxa["confusion_rate"].tolist() == pytest.approx([1.0, 0.5])
```

The categorical fixture must contain a target taxon because taxon-table output now rejects test splits without one. Replace its data, real taxa, and probabilities with:

```python
data = _dataset(["target", "background", "background", "background"])
true_taxon = pd.Series(
    pd.Categorical(
        ["target", "species a", "species a", pd.NA],
        categories=["target", "species a", "species unused"],
    )
)
evaluator = _evaluator(_probabilities([0.9, 0.8, 0.2, 0.9]))
```

Replace the equal-rate test's assertions with:

```python
assert confused_taxa["actual_taxon"].tolist() == ["species a", "species b"]
assert confused_taxa["confused_count"].tolist() == [2, 1]
assert confused_taxa["confusion_rate"].tolist() == pytest.approx([0.5, 0.5])
```

Replace the missing-taxon test's assertions with:

```python
assert len(confused_taxa) == 1
assert confused_taxa["actual_taxon"].isna().tolist() == [True]
assert confused_taxa["sample_count"].tolist() == [2]
assert confused_taxa["confused_count"].tolist() == [1]
assert confused_taxa["confusion_rate"].tolist() == pytest.approx([0.5])
```

Add the zero-target guard test:

```python
def test_evaluate_rejects_taxon_tables_without_target_samples(tmp_path: Path) -> None:
    data = _dataset(["background", "background"])
    evaluator = _evaluator(_probabilities([0.8, 0.2]))
    confusion_table_path = tmp_path / "test_full"

    with pytest.raises(ValueError, match="true_taxon must contain the positive class"):
        evaluator.evaluate(
            split_name="test_full",
            data=data,
            y_name="label",
            decision_threshold=0.5,
            prediction_csv_path=tmp_path / "predictions.csv",
            pr_curve_path=tmp_path / "pr.jpg",
            true_taxon=pd.Series(["species a", "species b"]),
            confusion_table_path=confusion_table_path,
        )

    assert not confusion_table_path.exists()
```

- [ ] **Step 4: Run all evaluator table tests and verify they fail for the intended contract changes**

Run:

```bash
conda run -n mapping2 python -m pytest tests/test_model0_evaluator.py -k "taxa or confusion_table" -q
```

Expected: FAIL on missing fixed output files, old columns, and missing zero-target validation; existing argument validation should continue to pass.

- [ ] **Step 5: Implement the directory contract and two private CSV writers**

Update the public docstring so `confusion_table_path` is described as an optional output directory containing both taxon error tables. Immediately after computing `y_pred_binary`, validate the target taxon before any evaluation output is created:

```python
        if true_taxon is not None:
            target_taxon = true_taxon.eq(cast(Any, self.positive_class)).fillna(False)
            if not target_taxon.any():
                raise ValueError("true_taxon must contain the positive class.")
```

Replace the existing single-table block with:

```python
        confusion_table_log = ""
        if true_taxon is not None and confusion_table_path is not None:
            confused_taxa_path = confusion_table_path / "confused_taxa.csv"
            missed_taxa_path = confusion_table_path / "missed_taxa.csv"
            self._save_confused_taxa_table(
                true_taxon=true_taxon,
                y_pred_binary=y_pred_binary,
                output_path=confused_taxa_path,
            )
            self._save_missed_taxa_table(
                true_taxon=true_taxon,
                y_pred_binary=y_pred_binary,
                output_path=missed_taxa_path,
            )
            confusion_table_log = (
                f"\nSaved confused taxa to {confused_taxa_path}"
                f"\nSaved missed taxa to {missed_taxa_path}"
            )
```

Replace `_save_taxon_confusion_table` with these two methods:

```python
    def _save_confused_taxa_table(
        self,
        *,
        true_taxon: pd.Series,
        y_pred_binary: pd.Series,
        output_path: Path,
    ) -> None:
        """Save positive predictions grouped by real non-target taxon."""
        columns = [
            "actual_taxon",
            "sample_count",
            "confused_count",
            "confusion_rate",
        ]
        non_target = true_taxon.ne(self.positive_class) | true_taxon.isna()
        rows = pd.DataFrame(
            {
                "actual_taxon": true_taxon[non_target],
                "is_confused": y_pred_binary[non_target],
            }
        )
        if rows.empty:
            confused_taxa = pd.DataFrame(columns=columns)
        else:
            confused_taxa = (
                rows.groupby("actual_taxon", dropna=False, sort=False, observed=True)[
                    "is_confused"
                ]
                .agg(sample_count="size", confused_count="sum")
                .reset_index()
            )
            confused_taxa["confusion_rate"] = (
                confused_taxa["confused_count"] / confused_taxa["sample_count"]
            )
            confused_taxa = confused_taxa[columns].sort_values(
                ["confusion_rate", "confused_count"],
                ascending=False,
                kind="stable",
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        confused_taxa.to_csv(output_path, index=False)

    def _save_missed_taxa_table(
        self,
        *,
        true_taxon: pd.Series,
        y_pred_binary: pd.Series,
        output_path: Path,
    ) -> None:
        """Save missed predictions for the real target taxon."""
        target_taxon = true_taxon.eq(cast(Any, self.positive_class)).fillna(False)
        sample_count = int(target_taxon.sum())
        missed_count = int((~y_pred_binary[target_taxon]).sum())
        missed_taxa = pd.DataFrame(
            {
                "actual_taxon": [self.positive_class],
                "sample_count": [sample_count],
                "missed_count": [missed_count],
                "miss_rate": [missed_count / sample_count],
            }
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        missed_taxa.to_csv(output_path, index=False)
```

Keep `result["confusion_table_path"]` unchanged so it now returns the supplied directory.

- [ ] **Step 6: Update logging assertions and run the focused evaluator suite**

In `test_evaluate_logs_imbalanced_report_and_metrics`, define:

```python
confusion_table_path = tmp_path / "test_full"
true_taxon = pd.Series(["target", "species a", "target", "species b"])
```

Add these two keyword arguments to its existing single `evaluator.evaluate()` call:

```python
true_taxon=true_taxon,
confusion_table_path=confusion_table_path,
```

Keep the assertion `len(records) == 1`, then add:

```python
assert f"Saved confused taxa to {confusion_table_path / 'confused_taxa.csv'}" in log_text
assert f"Saved missed taxa to {confusion_table_path / 'missed_taxa.csv'}" in log_text
```

Run:

```bash
conda run -n mapping2 python -m pytest tests/test_model0_evaluator.py -q
```

Expected: all tests in `tests/test_model0_evaluator.py` PASS.

- [ ] **Step 7: Commit the evaluator deliverable**

```bash
git add model0/evaluator.py tests/test_model0_evaluator.py
git commit -m "feat(model0): write taxon error tables"
```

---

### Task 2: Isolate each test split's taxon table directory

**Files:**
- Modify: `tests/test_model0_main.py:258-290`
- Modify: `tests/test_model0_main.py:299-347`
- Modify: `model0/main.py:259-275`

**Interfaces:**
- Consumes: Task 1's directory-valued `confusion_table_path` argument.
- Produces: `results/<lifeform>/<target_taxon>/seed_<seed>/<split_name>/confused_taxa.csv` and `missed_taxa.csv` without changing prediction CSV or PR curve paths.

- [ ] **Step 1: Change the main integration expectations to split directories**

In the single-test-split assertion, replace the old file expectation with:

```python
assert test_call["confusion_table_path"].resolve() == (
    results_dir / "test_full"
)
```

Retain these exact Train and Validation assertions because their contract does not change:

```python
assert "true_taxon" not in train_call
assert "confusion_table_path" not in train_call
assert "true_taxon" not in val_call
assert "confusion_table_path" not in val_call
```

The test-call key-set assertion remains:

```python
assert set(test_call) == common_keys | {"true_taxon", "confusion_table_path"}
```

In `test_pipeline_supplies_taxonomy_and_confusion_table_for_every_test_split`, replace the old filename expectation with:

```python
assert test_call["confusion_table_path"].resolve() == (
    results_dir / split_name
)
```

After the loop, explicitly verify uniqueness:

```python
test_confusion_paths = {
    split_calls[split_name]["confusion_table_path"].resolve()
    for split_name in test_datasets
}
assert test_confusion_paths == {
    results_dir / "test_full",
    results_dir / "test_regional",
}
```

- [ ] **Step 2: Run the two focused main tests and verify they fail on the old file paths**

Run:

```bash
conda run -n mapping2 python -m pytest \
  tests/test_model0_main.py::test_pipeline_trains_calibrates_threshold_evaluates_three_splits_and_cleans_up \
  tests/test_model0_main.py::test_pipeline_supplies_taxonomy_and_confusion_table_for_every_test_split \
  -q
```

Expected: FAIL because `model0/main.py` still supplies `<split_name>_confusion.csv` instead of a split directory.

- [ ] **Step 3: Pass the split-specific directory from main**

Change only the path value in the test-split kwargs block:

```python
                        if split_name not in {"train", "val"}:
                            evaluation_kwargs.update(
                                true_taxon=cleaned_dataset.loc[
                                    split_data.index, TARGET_LEVEL
                                ],
                                confusion_table_path=results_dir / split_name,
                            )
```

Do not move the existing prediction CSV or PR curve paths into that subdirectory.

- [ ] **Step 4: Run the complete main suite**

Run:

```bash
conda run -n mapping2 python -m pytest tests/test_model0_main.py -q
```

Expected: all tests in `tests/test_model0_main.py` PASS.

- [ ] **Step 5: Commit the orchestration deliverable**

```bash
git add model0/main.py tests/test_model0_main.py
git commit -m "feat(model0): isolate taxon tables by test split"
```

---

### Task 3: Run final Model0 evaluator verification

**Files:**
- Verify: `model0/evaluator.py`
- Verify: `model0/main.py`
- Verify: `tests/test_model0_evaluator.py`
- Verify: `tests/test_model0_main.py`

**Interfaces:**
- Consumes: the evaluator directory contract and main split-directory integration from Tasks 1-2.
- Produces: fresh test and Ruff evidence for the complete changed surface.

- [ ] **Step 1: Run both focused test modules together**

```bash
conda run -n mapping2 python -m pytest \
  tests/test_model0_evaluator.py \
  tests/test_model0_main.py \
  -q
```

Expected: all collected tests PASS with zero failures.

- [ ] **Step 2: Run Ruff lint on every changed Python file**

```bash
conda run -n mapping2 python -m ruff check \
  model0/evaluator.py \
  model0/main.py \
  tests/test_model0_evaluator.py \
  tests/test_model0_main.py
```

Expected: exit code 0 and `All checks passed!`.

- [ ] **Step 3: Run Ruff formatting verification**

```bash
conda run -n mapping2 python -m ruff format --check \
  model0/evaluator.py \
  model0/main.py \
  tests/test_model0_evaluator.py \
  tests/test_model0_main.py
```

Expected: exit code 0 with all four files already formatted.

- [ ] **Step 4: Review the final diff and repository status**

```bash
git diff --check
git status --short
git log -3 --oneline
```

Expected: no whitespace errors, no unintended files, and the two implementation commits from Tasks 1-2 at the top of the log. The implementation does not modify the approved design or this plan.
