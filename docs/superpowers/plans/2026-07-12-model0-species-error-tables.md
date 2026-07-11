# Model0 Species Error Tables Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `missed_taxa.csv` and `confused_taxa.csv` report only species that actually produced false negatives or false positives, using each test record's `id` to recover its real species.

**Architecture:** `model0/main.py` will recover an `actual_species` Series from `cleaned_dataset.loc[split_data.index, "species"]` for each non-empty test split. `Evaluator` will use the binary label exclusively for target/non-target truth, use `actual_species` exclusively for grouping, and write error-only species tables without changing model prediction, thresholds, metrics, or predictor lifecycle.

**Tech Stack:** Python, pandas, pathlib, pytest, Ruff, Conda environment `mapping2`.

## Global Constraints

- Follow `docs/superpowers/specs/2026-07-12-model0-species-error-tables-design.md`; it supersedes the 2026-07-11 taxon-table spec for this behavior.
- Keep evaluator logic in `model0/evaluator.py`, training in `model0/models.py`, and orchestration plus predictor cleanup in `model0/main.py`.
- Support both `TARGET_LEVEL="species"` and `TARGET_LEVEL="genus"`; always group the error tables by the original `species` column.
- Determine target truth only with `data[y_name] == positive_class`; never compare a species name with a genus positive class.
- Preserve the strict prediction rule `positive_probability > decision_threshold`.
- Never pass `actual_species` to `predict_proba()` or include it in model features.
- Retain only rows with `missed_count > 0` or `confused_count > 0`, while computing each rate against the complete eligible species subgroup.
- Retain missing species as a blank CSV group when those records produce errors.
- Keep `confused_taxa.csv`, `missed_taxa.csv`, and the result key `confusion_table_path`; rename only the identity column from `actual_taxon` to `actual_species`.
- Do not add `id` or `actual_species` to the per-record prediction CSV in this change.
- Run every Python test and Ruff command with `conda run -n mapping2`; set `PYTHONPATH=.` for pytest from the repository root.

## File Map

- Modify `model0/evaluator.py`: replace `true_taxon` with `actual_species`, derive eligible rows from `y_true_binary`, and write error-only species aggregates.
- Modify `tests/test_model0_evaluator.py`: define the new public argument, schemas, genus grouping, zero-error filtering, empty-table behavior, missing species, and no-target behavior.
- Modify `model0/main.py`: recover each test split's real species by its `id` index and pass it to Evaluator.
- Modify `tests/test_model0_main.py`: verify species recovery for all test splits and for `TARGET_LEVEL="genus"`.

---

### Task 1: Replace Evaluator's taxon contract with species error aggregation

**Files:**
- Modify: `model0/evaluator.py:69-218`
- Modify: `model0/evaluator.py:271-333`
- Test: `tests/test_model0_evaluator.py:142-192`
- Test: `tests/test_model0_evaluator.py:390-594`
- Test: `tests/test_model0_evaluator.py:673-719`

**Interfaces:**
- Consumes: `Evaluator.evaluate(..., actual_species: pd.Series | None, confusion_table_path: Path | None)`, `y_true_binary: pd.Series`, and `y_pred_binary: pd.Series`.
- Produces: `<confusion_table_path>/missed_taxa.csv` with `actual_species,sample_count,missed_count,miss_rate` and `<confusion_table_path>/confused_taxa.csv` with `actual_species,sample_count,confused_count,confusion_rate`.
- Preserves: `Evaluator.evaluate(...) -> dict[str, Any]`, including `result["confusion_table_path"]`, all prediction metrics, prediction CSV content, PR curve behavior, and one predictor call.

- [ ] **Step 1: Change argument-validation tests to the `actual_species` public contract**

Replace the existing confusion-table argument parameterization and misaligned-index test with:

```python
@pytest.mark.parametrize(
    ("extra_kwargs", "exception_type", "message"),
    [
        (
            {"actual_species": pd.Series(["species a"])},
            ValueError,
            "must be provided together",
        ),
        (
            {"confusion_table_path": Path("confusion")},
            ValueError,
            "must be provided together",
        ),
        (
            {
                "actual_species": ["species a"],
                "confusion_table_path": Path("confusion"),
            },
            TypeError,
            "actual_species must be a pandas Series",
        ),
        (
            {
                "actual_species": pd.Series(["species a"]),
                "confusion_table_path": "confusion",
            },
            TypeError,
            "confusion_table_path must be a pathlib.Path",
        ),
    ],
)
def test_evaluate_validates_confusion_table_arguments(
    extra_kwargs: dict[str, object],
    exception_type: type[Exception],
    message: str,
) -> None:
    evaluator = _evaluator(_probabilities([0.8]))

    with pytest.raises(exception_type, match=message):
        evaluator.evaluate(**_evaluate_kwargs(), **extra_kwargs)


def test_evaluate_rejects_misaligned_actual_species_index() -> None:
    data = _dataset(["background", "background"])
    actual_species = pd.Series(["species a", "species b"], index=[1, 0])
    evaluator = _evaluator(_probabilities([0.8, 0.2]))

    with pytest.raises(ValueError, match="index must exactly match data.index"):
        evaluator.evaluate(
            split_name="test_full",
            data=data,
            y_name="label",
            decision_threshold=0.5,
            prediction_csv_path=Path("predictions.csv"),
            pr_curve_path=Path("pr.jpg"),
            actual_species=actual_species,
            confusion_table_path=Path("confusion"),
        )
```

- [ ] **Step 2: Replace the primary table test with a failing genus-level species contract**

Replace `test_evaluate_writes_confused_and_missed_taxa_tables` with:

```python
def test_evaluate_groups_binary_errors_by_actual_species(tmp_path: Path) -> None:
    data = _dataset(
        [
            "target genus",
            "target genus",
            "target genus",
            "background",
            "background",
            "background",
            "background",
        ]
    )
    actual_species = pd.Series(
        [
            "species a",
            "species a",
            "species b",
            "species c",
            "species c",
            "species d",
            "species e",
        ]
    )
    probabilities = _probabilities(
        [0.5, 0.8, 0.4, 0.9, 0.2, 0.7, 0.1],
        positive_class="target genus",
    )
    predictor = FakePredictor(probabilities)
    evaluator = Evaluator(predictor=predictor, positive_class="target genus")
    confusion_table_path = tmp_path / "test_full"

    result = evaluator.evaluate(
        split_name="test_full",
        data=data,
        y_name="label",
        decision_threshold=0.5,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "pr.jpg",
        actual_species=actual_species,
        confusion_table_path=confusion_table_path,
    )

    missed_taxa = pd.read_csv(confusion_table_path / "missed_taxa.csv")
    assert missed_taxa.columns.tolist() == [
        "actual_species",
        "sample_count",
        "missed_count",
        "miss_rate",
    ]
    assert missed_taxa["actual_species"].tolist() == ["species b", "species a"]
    assert missed_taxa["sample_count"].tolist() == [1, 2]
    assert missed_taxa["missed_count"].tolist() == [1, 1]
    assert missed_taxa["miss_rate"].tolist() == pytest.approx([1.0, 0.5])

    confused_taxa = pd.read_csv(confusion_table_path / "confused_taxa.csv")
    assert confused_taxa.columns.tolist() == [
        "actual_species",
        "sample_count",
        "confused_count",
        "confusion_rate",
    ]
    assert confused_taxa["actual_species"].tolist() == ["species d", "species c"]
    assert confused_taxa["sample_count"].tolist() == [1, 2]
    assert confused_taxa["confused_count"].tolist() == [1, 1]
    assert confused_taxa["confusion_rate"].tolist() == pytest.approx([1.0, 0.5])
    assert "species e" not in confused_taxa["actual_species"].tolist()
    assert result["confusion_table_path"] == confusion_table_path
    assert predictor.last_data is data
```

This fixture also verifies the strict threshold rule: the first target record has probability exactly `0.5` and must be counted as missed.

- [ ] **Step 3: Add failing empty, no-target, and missing-species tests**

Replace the old empty-table and zero-target tests, and replace the existing missing-taxon test, with:

```python
def test_evaluate_writes_empty_species_error_tables_when_no_errors(
    tmp_path: Path,
) -> None:
    data = _dataset(["target", "background"])
    evaluator = _evaluator(_probabilities([0.9, 0.1]))
    confusion_table_path = tmp_path / "test_full"

    evaluator.evaluate(
        split_name="test_full",
        data=data,
        y_name="label",
        decision_threshold=0.5,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "pr.jpg",
        actual_species=pd.Series(["target species", "other species"]),
        confusion_table_path=confusion_table_path,
    )

    missed_taxa = pd.read_csv(confusion_table_path / "missed_taxa.csv")
    assert missed_taxa.empty
    assert missed_taxa.columns.tolist() == [
        "actual_species",
        "sample_count",
        "missed_count",
        "miss_rate",
    ]

    confused_taxa = pd.read_csv(confusion_table_path / "confused_taxa.csv")
    assert confused_taxa.empty
    assert confused_taxa.columns.tolist() == [
        "actual_species",
        "sample_count",
        "confused_count",
        "confusion_rate",
    ]


def test_evaluate_allows_species_tables_without_target_samples(tmp_path: Path) -> None:
    data = _dataset(["background", "background"])
    evaluator = _evaluator(_probabilities([0.8, 0.2]))
    confusion_table_path = tmp_path / "test_full"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        evaluator.evaluate(
            split_name="test_full",
            data=data,
            y_name="label",
            decision_threshold=0.5,
            prediction_csv_path=tmp_path / "predictions.csv",
            pr_curve_path=tmp_path / "pr.jpg",
            actual_species=pd.Series(["species a", "species b"]),
            confusion_table_path=confusion_table_path,
        )

    missed_taxa = pd.read_csv(confusion_table_path / "missed_taxa.csv")
    assert missed_taxa.empty
    assert missed_taxa.columns.tolist() == [
        "actual_species",
        "sample_count",
        "missed_count",
        "miss_rate",
    ]

    confused_taxa = pd.read_csv(confusion_table_path / "confused_taxa.csv")
    assert confused_taxa.to_dict(orient="records") == [
        {
            "actual_species": "species a",
            "sample_count": 1,
            "confused_count": 1,
            "confusion_rate": 1.0,
        }
    ]


def test_evaluate_retains_missing_species_errors(tmp_path: Path) -> None:
    data = _dataset(["target", "background"])
    evaluator = _evaluator(_probabilities([0.1, 0.9]))
    confusion_table_path = tmp_path / "test_full"

    evaluator.evaluate(
        split_name="test_full",
        data=data,
        y_name="label",
        decision_threshold=0.5,
        prediction_csv_path=tmp_path / "predictions.csv",
        pr_curve_path=tmp_path / "pr.jpg",
        actual_species=pd.Series([pd.NA, pd.NA], dtype="string"),
        confusion_table_path=confusion_table_path,
    )

    missed_taxa = pd.read_csv(confusion_table_path / "missed_taxa.csv")
    assert missed_taxa["actual_species"].isna().tolist() == [True]
    assert missed_taxa["sample_count"].tolist() == [1]
    assert missed_taxa["missed_count"].tolist() == [1]
    assert missed_taxa["miss_rate"].tolist() == pytest.approx([1.0])

    confused_taxa = pd.read_csv(confusion_table_path / "confused_taxa.csv")
    assert confused_taxa["actual_species"].isna().tolist() == [True]
    assert confused_taxa["sample_count"].tolist() == [1]
    assert confused_taxa["confused_count"].tolist() == [1]
    assert confused_taxa["confusion_rate"].tolist() == pytest.approx([1.0])
```

- [ ] **Step 4: Update retained sorting, categorical, and logging tests to the new names and error-only rule**

In the remaining evaluator tests, make these exact mechanical replacements:

```text
true_taxon -> actual_species
actual_taxon -> actual_species
test_evaluate_omits_unobserved_categorical_taxa_from_confusion_table
    -> test_evaluate_omits_unobserved_categorical_species
test_evaluate_sorts_equal_rates_by_confused_count_descending
    -> test_evaluate_sorts_equal_species_rates_by_confused_count_descending
```

For the categorical fixture, keep the existing labels and probabilities but use real species independent of the binary labels:

```python
actual_species = pd.Series(
    pd.Categorical(
        ["target species", "species a", "species a", pd.NA],
        categories=["target species", "species a", "species unused"],
    )
)
```

Keep its expected error rows as blank species followed by `species a`; both have an actual confusion. In the logging test, define and pass:

```python
actual_species = pd.Series(
    ["target species", "species a", "target species", "species b"]
)
```

Do not change the existing log-path assertions. Verify the predictor-input assertion remains `assert predictor.last_data is data`, so taxonomy cannot leak into model features.

- [ ] **Step 5: Run the new evaluator tests and verify they fail against the old interface**

Run:

```bash
conda run -n mapping2 env PYTHONPATH=. python -m pytest \
  tests/test_model0_evaluator.py -k "actual_species or species_error or binary_errors or species_tables" -q
```

Expected: FAIL because `Evaluator.evaluate()` does not accept `actual_species`, still emits `actual_taxon`, retains zero-error rows, and rejects no-target tables.

- [ ] **Step 6: Implement the `actual_species` argument and validation**

In `Evaluator.evaluate()`, replace the parameter, docstring entry, paired-argument validation, type validation, and index validation with:

```python
        actual_species: pd.Series | None = None,
        confusion_table_path: Path | None = None,
```

```python
            actual_species: Optional real species labels, indexed exactly like
                ``data``. Used only to group test errors.
```

```python
        if (actual_species is None) != (confusion_table_path is None):
            raise ValueError(
                "actual_species and confusion_table_path must be provided together."
            )
        if actual_species is not None and not isinstance(actual_species, pd.Series):
            raise TypeError("actual_species must be a pandas Series.")
        if confusion_table_path is not None and not isinstance(
            confusion_table_path, Path
        ):
            raise TypeError("confusion_table_path must be a pathlib.Path.")
```

```python
        if actual_species is not None and not actual_species.index.equals(data.index):
            raise ValueError("actual_species index must exactly match data.index.")
```

Delete the complete post-prediction block that constructs `target_taxon` and raises
`"true_taxon must contain the positive class."`. Do not replace it with any comparison between `actual_species` and `positive_class`.

- [ ] **Step 7: Implement the two species aggregation writers**

Replace the existing taxon-table call block with:

```python
        confusion_table_log = ""
        if actual_species is not None and confusion_table_path is not None:
            confused_taxa_path = confusion_table_path / "confused_taxa.csv"
            missed_taxa_path = confusion_table_path / "missed_taxa.csv"
            self._save_confused_species_table(
                actual_species=actual_species,
                y_true_binary=y_true_binary,
                y_pred_binary=y_pred_binary,
                output_path=confused_taxa_path,
            )
            self._save_missed_species_table(
                actual_species=actual_species,
                y_true_binary=y_true_binary,
                y_pred_binary=y_pred_binary,
                output_path=missed_taxa_path,
            )
            confusion_table_log = (
                f"\nSaved confused taxa to {confused_taxa_path}"
                f"\nSaved missed taxa to {missed_taxa_path}"
            )
```

Replace `_save_confused_taxa_table` and `_save_missed_taxa_table` with:

```python
    def _save_confused_species_table(
        self,
        *,
        actual_species: pd.Series,
        y_true_binary: pd.Series,
        y_pred_binary: pd.Series,
        output_path: Path,
    ) -> None:
        """Save false positives grouped by the records' real species."""
        columns = [
            "actual_species",
            "sample_count",
            "confused_count",
            "confusion_rate",
        ]
        non_target = ~y_true_binary
        rows = pd.DataFrame(
            {
                "actual_species": actual_species[non_target],
                "is_confused": y_pred_binary[non_target],
            }
        )
        if rows.empty:
            confused_taxa = pd.DataFrame(columns=columns)
        else:
            confused_taxa = (
                rows.groupby(
                    "actual_species",
                    dropna=False,
                    sort=False,
                    observed=True,
                )["is_confused"]
                .agg(sample_count="size", confused_count="sum")
                .reset_index()
            )
            confused_taxa = confused_taxa.loc[
                confused_taxa["confused_count"] > 0
            ].copy()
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

    def _save_missed_species_table(
        self,
        *,
        actual_species: pd.Series,
        y_true_binary: pd.Series,
        y_pred_binary: pd.Series,
        output_path: Path,
    ) -> None:
        """Save false negatives grouped by the records' real species."""
        columns = [
            "actual_species",
            "sample_count",
            "missed_count",
            "miss_rate",
        ]
        rows = pd.DataFrame(
            {
                "actual_species": actual_species[y_true_binary],
                "is_missed": ~y_pred_binary[y_true_binary],
            }
        )
        if rows.empty:
            missed_taxa = pd.DataFrame(columns=columns)
        else:
            missed_taxa = (
                rows.groupby(
                    "actual_species",
                    dropna=False,
                    sort=False,
                    observed=True,
                )["is_missed"]
                .agg(sample_count="size", missed_count="sum")
                .reset_index()
            )
            missed_taxa = missed_taxa.loc[missed_taxa["missed_count"] > 0].copy()
            missed_taxa["miss_rate"] = (
                missed_taxa["missed_count"] / missed_taxa["sample_count"]
            )
            missed_taxa = missed_taxa[columns].sort_values(
                ["miss_rate", "missed_count"],
                ascending=False,
                kind="stable",
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        missed_taxa.to_csv(output_path, index=False)
```

- [ ] **Step 8: Run and format the complete evaluator deliverable**

Run:

```bash
conda run -n mapping2 ruff format model0/evaluator.py tests/test_model0_evaluator.py
conda run -n mapping2 ruff check model0/evaluator.py tests/test_model0_evaluator.py
conda run -n mapping2 env PYTHONPATH=. python -m pytest tests/test_model0_evaluator.py -q
```

Expected: Ruff reports no lint errors, and every test in `tests/test_model0_evaluator.py` passes. The existing predictor call-count and `predictor.last_data is data` assertions remain green.

- [ ] **Step 9: Review and commit the evaluator deliverable**

Run:

```bash
git diff --check
git diff -- model0/evaluator.py tests/test_model0_evaluator.py
git add model0/evaluator.py tests/test_model0_evaluator.py
git commit -m "fix(model0): group evaluation errors by species"
```

Expected: the diff contains only the renamed evaluator argument, species-based error-table logic, and its focused tests. The commit succeeds.

---

### Task 2: Recover actual species by test record id in the pipeline

**Files:**
- Modify: `model0/main.py:248-277`
- Test: `tests/test_model0_main.py:243-288`
- Test: `tests/test_model0_main.py:297-350`
- Test: `tests/test_model0_main.py:558-613`

**Interfaces:**
- Consumes: Task 1's `Evaluator.evaluate(..., actual_species: pd.Series | None, confusion_table_path: Path | None)` contract and test split indexes containing source record `id` values.
- Produces: `actual_species=cleaned_dataset.loc[split_data.index, "species"]` for every non-empty test split; Train and Validation continue omitting species-table arguments.
- Preserves: split-specific error directories, prediction/PR paths, threshold calibration, metrics summaries, failure handling, and predictor cleanup.

- [ ] **Step 1: Change the primary main integration expectations to `actual_species`**

In `test_pipeline_trains_calibrates_threshold_evaluates_three_splits_and_cleans_up`, replace the existing taxonomy assertions and test-call key set with:

```python
    train_call, val_call, test_call = split_calls
    assert "actual_species" not in train_call
    assert "confusion_table_path" not in train_call
    assert "actual_species" not in val_call
    assert "confusion_table_path" not in val_call
    assert test_call["actual_species"].equals(
        cleaned_dataset.loc[test_data.index, "species"]
    )
    assert test_call["confusion_table_path"].resolve() == (results_dir / "test_full")
```

```python
    assert set(train_call) == common_keys
    assert set(val_call) == common_keys
    assert set(test_call) == common_keys | {
        "actual_species",
        "confusion_table_path",
    }
```

- [ ] **Step 2: Change the multiple-test-split expectations to recover species by each split's ids**

In `test_pipeline_supplies_taxonomy_and_confusion_table_for_every_test_split`, rename the test to `test_pipeline_supplies_actual_species_for_every_test_split` and replace its argument assertions with:

```python
    for split_name in ("train", "val"):
        assert "actual_species" not in split_calls[split_name]
        assert "confusion_table_path" not in split_calls[split_name]

    results_dir = tmp_path / "results" / "tree" / "Target_species" / "seed_42"
    for split_name, split_data in test_datasets.items():
        test_call = split_calls[split_name]
        assert test_call["actual_species"].equals(
            cleaned_dataset.loc[split_data.index, "species"]
        )
        assert test_call["confusion_table_path"].resolve() == (results_dir / split_name)
        assert "confusion_matrix_path" not in test_call
```

Keep the existing set assertion that the two test split directories are distinct.

- [ ] **Step 3: Add a genus-mode assertion that grouping still receives species names**

In `test_pipeline_groups_genus_by_lifeform_and_reuses_dataframe`, immediately after the existing evaluator split-name assertion, add:

```python
    test_data = cast(
        pd.DataFrame,
        cast(dict[str, Any], main_module._test_dataframes)["test"]["test_full"],
    )
    expected_species = cleaned_dataset.loc[test_data.index, "species"]
    for evaluator in evaluators:
        test_call = next(
            call
            for call in evaluator.evaluate_kwargs
            if call["split_name"] == "test_full"
        )
        assert test_call["actual_species"].equals(expected_species)
```

This assertion must not reference `main_module.TARGET_LEVEL`; its purpose is to prove genus models still receive the original species column.

- [ ] **Step 4: Run the focused main tests and verify they fail against the old lookup**

Run:

```bash
conda run -n mapping2 env PYTHONPATH=. python -m pytest \
  tests/test_model0_main.py::test_pipeline_trains_calibrates_threshold_evaluates_three_splits_and_cleans_up \
  tests/test_model0_main.py::test_pipeline_supplies_actual_species_for_every_test_split \
  tests/test_model0_main.py::test_pipeline_groups_genus_by_lifeform_and_reuses_dataframe \
  -q
```

Expected: FAIL because `main.py` still sends `true_taxon` and selects `TARGET_LEVEL`, so `actual_species` is missing, especially in genus mode.

- [ ] **Step 5: Implement the id-to-species lookup in `main.py`**

Replace the test-split keyword update with:

```python
                        if split_name not in {"train", "val"}:
                            evaluation_kwargs.update(
                                actual_species=cleaned_dataset.loc[
                                    split_data.index, "species"
                                ],
                                confusion_table_path=results_dir / split_name,
                            )
```

Do not add species to `evaluation_datasets` or to `split_data`; the predictor must continue receiving the same feature and label columns.

- [ ] **Step 6: Run the complete focused verification required by the repository**

Run:

```bash
conda run -n mapping2 ruff format \
  model0/evaluator.py model0/main.py \
  tests/test_model0_evaluator.py tests/test_model0_main.py
conda run -n mapping2 ruff check \
  model0/evaluator.py model0/main.py \
  tests/test_model0_evaluator.py tests/test_model0_main.py
conda run -n mapping2 env PYTHONPATH=. python -m pytest \
  tests/test_model0_evaluator.py tests/test_model0_main.py -q
```

Expected: Ruff reports no lint errors and the complete evaluator/main focused pytest suite passes.

- [ ] **Step 7: Audit the final API rename and scope**

Run:

```bash
rg -n "true_taxon|actual_taxon" \
  model0/evaluator.py model0/main.py \
  tests/test_model0_evaluator.py tests/test_model0_main.py
git diff --check
git diff -- model0/main.py tests/test_model0_main.py
```

Expected: `rg` returns no matches in the changed Python surface. The final diff contains only the test-split species lookup and its integration assertions; it does not alter training, thresholds, predictor cleanup, prediction CSVs, or PR curves.

- [ ] **Step 8: Commit the pipeline integration**

Run:

```bash
git add model0/main.py tests/test_model0_main.py
git commit -m "fix(model0): recover error species by record id"
```

Expected: the commit succeeds and `git status --short` is empty.
