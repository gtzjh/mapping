# Model0 PR Curve Single Test Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove F2 threshold calibration, simplify model0 to one test split, and save train/validation/test PR curve figures with both positive and background curves.

**Architecture:** `data_loader.py` owns split construction and will return only train, validation, and the non-iNaturalist test split. `main.py` will match that simplified interface. `models.py` will keep default AutoGluon predictions for classification reports and add a focused PR-curve helper that reads `predict_proba()` output and saves one figure per split.

**Tech Stack:** Python 3.12 style, pandas, matplotlib, scikit-learn `precision_recall_curve`, AutoGluon `TabularPredictor`, pytest, mypy, Ruff, Conda environment `mapping`.

---

### Task 1: Simplify Data Loader And Main To One Test Split

**Files:**
- Modify: `tests/test_data_loader.py`
- Modify: `model0/data_loader.py`
- Modify: `model0/main.py`

- [ ] **Step 1: Write the failing data loader test**

Replace `test_load_dataset_sparsifies_all_final_splits_by_propagated_grid_id()` in `tests/test_data_loader.py` with this test. It keeps the existing setup style but expects only the non-iNaturalist test split to be returned and sparsified.

```python
def test_load_dataset_returns_only_non_inaturalist_test_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Propagate first-split grid IDs and return one final test split."""
    base_columns: dict[str, list[Any]] = {
        "id": list(range(14)),
        "year": [2024] * 14,
        "continent": ["Europe"] * 14,
        "decimalLatitude": [10.0] * 14,
        "decimalLongitude": [20.0] * 14,
        "family": ["Target family", *["Other family"] * 13],
        "genus": ["Target genus", *["Other genus"] * 13],
        "species": ["Target species", *["Other species"] * 13],
        DATASETKEY_COLUMN: [INATURALIST_DATASET_KEY] * 14,
        URBAN_COLUMN: [False] * 14,
    }
    for feature_column in FEATURE_COLUMNS:
        base_columns[feature_column] = [0.0] * 14
    source_df = pd.DataFrame(base_columns).set_index("id")
    labeled_source_df = data_loader.create_y_label(
        source_df,
        "species",
        ("Target species",),
    )

    def with_rows(
        indexes: list[int],
        *,
        dataset_key: str = INATURALIST_DATASET_KEY,
        urban: bool = False,
        grid_id: str,
    ) -> pd.DataFrame:
        frame = labeled_source_df.loc[indexes].copy()
        frame.loc[:, DATASETKEY_COLUMN] = dataset_key
        frame.loc[:, URBAN_COLUMN] = urban
        frame.loc[:, GRID_ID_COLUMN] = grid_id
        return frame

    initial_train_df = pd.concat(
        [
            with_rows([0], grid_id="train_target_grid"),
            with_rows([1, 2], grid_id="train_background_grid"),
            with_rows([3, 4], grid_id="val_background_grid"),
        ]
    )
    initial_test_df = pd.concat(
        [
            with_rows([5, 6], dataset_key="non-inaturalist", grid_id="non_inat_grid"),
            with_rows([7, 8], grid_id="inat_grid"),
            with_rows([9, 10], urban=True, grid_id="urban_grid"),
        ]
    )
    train_df = initial_train_df.loc[[0, 1, 2]].copy()
    val_df = initial_train_df.loc[[3, 4]].copy()
    split_calls = 0

    def fake_train_test_spatialsplit(
        df: pd.DataFrame,
        *args: object,
        keep_grid_id: bool = False,
        **kwargs: object,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        nonlocal split_calls
        split_calls += 1
        if split_calls == 1:
            assert keep_grid_id is True
            return initial_train_df, initial_test_df

        assert keep_grid_id is False
        assert GRID_ID_COLUMN in df.columns
        return train_df, val_df

    monkeypatch.setattr(
        data_loader, "read_parquet_files", lambda dataset_path: source_df
    )
    monkeypatch.setattr(data_loader, "filters", lambda dataset, **kwargs: dataset)
    monkeypatch.setattr(
        data_loader, "train_test_spatialsplit", fake_train_test_spatialsplit
    )

    train_data, val_data, test_data = data_loader.load_dataset(
        "unused.parquet",
        target_level="species",
        target_taxon=("Target species",),
        negative_keep_records_per_grid=1,
    )

    train_background = train_data.loc[train_data[LABEL_COLUMN] == BACKGROUND_LABEL]
    val_background = val_data.loc[val_data[LABEL_COLUMN] == BACKGROUND_LABEL]
    test_background = test_data.loc[test_data[LABEL_COLUMN] == BACKGROUND_LABEL]

    assert split_calls == 2
    assert len(train_background) == 1
    assert len(val_background) == 1
    assert len(test_background) == 1
    assert test_data.index.tolist() == [5]
    assert set(test_data.columns) == {*FEATURE_COLUMNS, LABEL_COLUMN}
```

- [ ] **Step 2: Run the new test and verify it fails**

Run:

```bash
conda run -n mapping python -m pytest tests/test_data_loader.py::test_load_dataset_returns_only_non_inaturalist_test_split -q
```

Expected: FAIL because current `load_dataset()` returns five values, so unpacking into three variables raises `ValueError: too many values to unpack`.

- [ ] **Step 3: Implement the single-test-split loader**

In `model0/data_loader.py`, update the top Chinese module comment so step 3 says the initial test split only creates the non-iNaturalist test set, and step 4 says train, validation, and test are sparsified.

Change the `load_dataset()` return type to:

```python
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
```

Update its return docstring to:

```python
    Returns:
        训练集、验证集和非 iNaturalist 测试集，均仅保留特征列与 ``label`` 列。
```

Replace the current three-test-view block with:

```python
    # 从初始测试集中生成最终使用的非 iNaturalist 测试集。
    test_data = initial_test_df.loc[
        initial_test_df[DATASETKEY_COLUMN] != INATURALIST_DATASET_KEY
    ]
```

Replace the current three test sparsification blocks with:

```python
    # 对测试集负样本按空间网格稀疏化。
    test_data = sparse_negatives_by_grid(
        test_data,
        label_col=LABEL_COLUMN,
        target_taxon=target_taxon,
        group_id_col=GRID_ID_COLUMN,
        keep_records_per_group=negative_keep_records_per_grid,
    )
```

Replace the current test-set logging blocks with:

```python
    logger.info("Test set:")
    log_description(dataset=test_data)
```

Replace the return tuple with:

```python
    return (
        train_data.loc[:, [*FEATURE_COLUMNS, LABEL_COLUMN]],
        val_data.loc[:, [*FEATURE_COLUMNS, LABEL_COLUMN]],
        test_data.loc[:, [*FEATURE_COLUMNS, LABEL_COLUMN]],
    )
```

In `model0/main.py`, replace the five-value unpacking with:

```python
        (
            train_data,
            val_data,
            test_data,
        ) = load_dataset(
```

Replace the three test CSV writes with:

```python
        test_data.to_csv(results_dir / "test.csv", encoding="utf-8")
```

Replace the `run_autogluon()` call's `test_data` argument with:

```python
            test_data=test_data,
```

- [ ] **Step 4: Run the data loader test and verify it passes**

Run:

```bash
conda run -n mapping python -m pytest tests/test_data_loader.py::test_load_dataset_returns_only_non_inaturalist_test_split -q
```

Expected: PASS.

- [ ] **Step 5: Commit Task 1**

Run:

```bash
git add tests/test_data_loader.py model0/data_loader.py model0/main.py
git commit -m "refactor: use single model0 test split"
```

Expected: commit succeeds and includes only the three files listed above.

### Task 2: Remove F2 Threshold Calibration And Add PR Curve Output

**Files:**
- Modify: `tests/test_autogluon_models.py`
- Modify: `model0/models.py`

- [ ] **Step 1: Write failing model tests**

In `tests/test_autogluon_models.py`, update `FakeTabularPredictor`:

```python
class FakeTabularPredictor:
    init_kwargs: ClassVar[list[dict[str, object]]] = []
    last_instance: ClassVar[FakeTabularPredictor | None] = None

    def __init__(self, **kwargs: object) -> None:
        self.init_kwargs.append(kwargs)
        FakeTabularPredictor.last_instance = self
        self.class_labels = ["background", "target"]
        self.class_labels_internal_map = {"background": 0, "target": 1}
        self.positive_class = kwargs.get("positive_class")
        self.decision_threshold = 0.5
        self.calibrate_decision_threshold_calls = 0
        self.set_decision_threshold_calls = 0
        self.predict_proba_call_count = 0

    def fit(self, *_args: object, **_kwargs: object) -> FakeTabularPredictor:
        return self

    def calibrate_decision_threshold(self, *, metric: object) -> float:
        self.calibrate_decision_threshold_calls += 1
        return 0.42

    def set_decision_threshold(self, threshold: float) -> None:
        self.set_decision_threshold_calls += 1
        self.decision_threshold = threshold

    def predict(self, data: pd.DataFrame) -> pd.Series:
        return pd.Series(["target"] * len(data), index=data.index, name="label")

    def predict_proba(
        self,
        data: pd.DataFrame,
        *,
        as_multiclass: bool,
    ) -> pd.DataFrame:
        self.predict_proba_call_count += 1
        assert as_multiclass is True
        return pd.DataFrame(
            {
                "background": [0.8, 0.2][: len(data)],
                "target": [0.2, 0.8][: len(data)],
            },
            index=data.index,
        )

    def delete_models(self, *, models_to_keep: str, dry_run: bool) -> None:
        self.models_to_keep = models_to_keep
        self.dry_run = dry_run

    def save_space(self) -> None:
        self.space_saved = True
```

Update `test_run_autogluon_forwards_positive_class_to_tabular_predictor()` so the call passes a single `DataFrame`:

```python
    models.run_autogluon(
        train_data=dataset,
        val_data=dataset,
        test_data=dataset,
        results_dir=tmp_path,
        positive_class="target",
    )
```

Delete `test_run_autogluon_calibrates_decision_threshold_with_f2_scorer()` and replace it with:

```python
def test_run_autogluon_uses_default_threshold_and_saves_pr_curves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))
    dataset = pd.DataFrame(
        {
            "feature": [0, 1],
            "label": ["target", "background"],
        }
    )

    models.run_autogluon(
        train_data=dataset,
        val_data=dataset,
        test_data=dataset,
        results_dir=tmp_path,
        positive_class="target",
    )

    predictor = FakeTabularPredictor.last_instance
    assert predictor is not None
    assert predictor.calibrate_decision_threshold_calls == 0
    assert predictor.set_decision_threshold_calls == 0
    assert predictor.decision_threshold == 0.5
    assert predictor.predict_proba_call_count == 3
    assert (tmp_path / "autogluon" / "train_pr_curve.jpg").is_file()
    assert (tmp_path / "autogluon" / "validation_pr_curve.jpg").is_file()
    assert (tmp_path / "autogluon" / "test_pr_curve.jpg").is_file()
```

- [ ] **Step 2: Run the new model test and verify it fails**

Run:

```bash
conda run -n mapping python -m pytest tests/test_autogluon_models.py::test_run_autogluon_uses_default_threshold_and_saves_pr_curves -q
```

Expected: FAIL because current `run_autogluon()` expects `test_data` to be a mapping and still calls threshold calibration.

- [ ] **Step 3: Implement model PR curve output**

In `model0/models.py`, remove these imports:

```python
from collections.abc import Hashable, Mapping, Sequence
from autogluon.core.metrics import make_scorer  # type: ignore[import-not-found]
    fbeta_score,
```

Replace them with:

```python
from collections.abc import Hashable, Sequence
```

and add `precision_recall_curve` to the sklearn imports:

```python
    precision_recall_curve,
```

Delete these constants and helpers:

```python
DECISION_THRESHOLD_METRIC_NAME = "f2"
DECISION_THRESHOLD_F_BETA = 2.0
_make_f2_decision_threshold_scorer()
_get_decision_threshold_positive_label()
```

Add these helpers after `should_skip_test_evaluation()`:

```python
def _get_pr_positive_label(
    predictor: object,
    requested_positive_class: Hashable | None,
) -> Hashable:
    """Return the original positive label used for PR curve probabilities."""
    if requested_positive_class is not None:
        return requested_positive_class

    predictor_positive_class = getattr(predictor, "positive_class", None)
    if isinstance(predictor_positive_class, Hashable):
        return predictor_positive_class

    class_labels = getattr(predictor, "class_labels", None)
    if not isinstance(class_labels, Sequence) or isinstance(class_labels, str):
        raise ValueError("Cannot determine positive class for PR curve output.")

    for class_label in class_labels:
        if class_label != BACKGROUND_LABEL and isinstance(class_label, Hashable):
            return class_label

    raise ValueError("Cannot determine positive class for PR curve output.")


def _plot_precision_recall_curve_for_label(
    *,
    axis: plt.Axes,
    y_true: pd.Series,
    probability_data: pd.DataFrame,
    target_label: Hashable,
    display_name: str,
    split_name: str,
) -> bool:
    """Plot one PR curve and return whether it was drawn."""
    if target_label not in probability_data.columns:
        logger.warning(
            f"Skipping {split_name} {display_name} PR curve: "
            f"probability column {target_label!r} is missing."
        )
        return False

    y_binary = y_true.eq(target_label)
    if not y_binary.any():
        logger.warning(
            f"Skipping {split_name} {display_name} PR curve: "
            f"no true samples for label {target_label!r}."
        )
        return False

    precision, recall, _ = precision_recall_curve(
        y_binary,
        probability_data[target_label],
    )
    axis.plot(
        recall,
        precision,
        linewidth=2,
        label=display_name,
    )
    return True


def save_precision_recall_curve(
    *,
    predictor: object,
    data: pd.DataFrame,
    y_name: str,
    split_name: str,
    positive_class: Hashable,
    figure_path: Path,
    background_label: str = BACKGROUND_LABEL,
) -> None:
    """Save positive and background precision-recall curves in one figure."""
    probability_data = predictor.predict_proba(data, as_multiclass=True)
    if not isinstance(probability_data, pd.DataFrame):
        probability_data = pd.DataFrame(probability_data, index=data.index)

    figure, axis = plt.subplots(figsize=(8, 6))
    curve_drawn = False
    y_true = data[y_name]

    curve_drawn |= _plot_precision_recall_curve_for_label(
        axis=axis,
        y_true=y_true,
        probability_data=probability_data,
        target_label=positive_class,
        display_name=f"Positive ({positive_class})",
        split_name=split_name,
    )
    curve_drawn |= _plot_precision_recall_curve_for_label(
        axis=axis,
        y_true=y_true,
        probability_data=probability_data,
        target_label=background_label,
        display_name=f"Negative ({background_label})",
        split_name=split_name,
    )

    if not curve_drawn:
        plt.close(figure)
        logger.warning(f"Skipping {split_name} PR curve: no curves were drawable.")
        return

    axis.set_title(f"{split_name} Precision-Recall Curve")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.05)
    axis.grid(True, alpha=0.3)
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(figure_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    logger.info(f"Saved {split_name.lower()} PR curve figure to {figure_path}")
```

Change `run_autogluon()` signature from:

```python
    test_data: Mapping[str, pd.DataFrame],
```

to:

```python
    test_data: pd.DataFrame,
```

Update its docstring so `test_data` says `Test data evaluated after training.`

Replace test sample count calculation with:

```python
        test_sample_count = len(test_data)
```

Delete the entire F2 threshold calibration block between the AutoGluon class-label logging and the train/validation prediction section.

After logging AutoGluon positive class, add:

```python
        pr_positive_class = _get_pr_positive_label(predictor, positive_class)
```

After the train classification report, add:

```python
        save_precision_recall_curve(
            predictor=predictor,
            data=data_train,
            y_name=y_name,
            split_name="Train",
            positive_class=pr_positive_class,
            figure_path=results_dir / "train_pr_curve.jpg",
        )
```

After the validation classification report, add:

```python
        save_precision_recall_curve(
            predictor=predictor,
            data=data_val,
            y_name=y_name,
            split_name="Validation",
            positive_class=pr_positive_class,
            figure_path=results_dir / "validation_pr_curve.jpg",
        )
```

Replace the current loop over named test splits with:

```python
        # 测试集结果
        split_name = "Test"
        if not should_skip_test_evaluation(
            test_data,
            split_name=split_name,
            y_name=y_name,
        ):
            data_test = test_data[[*x_list, y_name]].copy()
            y_pred_test = predictor.predict(data_test)
            y_true_test = data_test[y_name]
            test_confusion_matrix_figure_path = (
                results_dir / "test_confusion_matrix.jpg"
            )
            log_classification_evaluation(
                y_true_test,
                y_pred_test,
                split_name=split_name,
                class_labels=predictor.class_labels,
                confusion_matrix_figure_path=test_confusion_matrix_figure_path,
            )
            save_precision_recall_curve(
                predictor=predictor,
                data=data_test,
                y_name=y_name,
                split_name=split_name,
                positive_class=pr_positive_class,
                figure_path=results_dir / "test_pr_curve.jpg",
            )
```

- [ ] **Step 4: Run the model tests and verify they pass**

Run:

```bash
conda run -n mapping python -m pytest tests/test_autogluon_models.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit Task 2**

Run:

```bash
git add tests/test_autogluon_models.py model0/models.py
git commit -m "feat: add model0 pr curve output"
```

Expected: commit succeeds and includes only the two files listed above.

### Task 3: Python Format Review And Full Verification

**Files:**
- Review: `model0/models.py`
- Review: `model0/main.py`
- Review: `model0/data_loader.py`
- Review: `tests/test_autogluon_models.py`
- Review: `tests/test_data_loader.py`

- [ ] **Step 1: Run the local Python format skill review**

Load `~/.codex/skills/python-format/SKILL.md` and apply it only to Python files changed by this plan:

```text
model0/models.py
model0/main.py
model0/data_loader.py
tests/test_autogluon_models.py
tests/test_data_loader.py
```

Expected: no broad refactors. Apply only safe local fixes for comments, helper shape, and Python style.

- [ ] **Step 2: Run mypy**

Run:

```bash
conda run -n mapping python -m mypy model0/models.py model0/main.py model0/data_loader.py tests/test_autogluon_models.py tests/test_data_loader.py
```

Expected: exit 0. If mypy reports missing stubs that already affect this repository, record the exact output and proceed to Ruff only after deciding whether the errors are caused by this change.

- [ ] **Step 3: Run Ruff**

Run:

```bash
conda run -n mapping python -m ruff check model0/models.py model0/main.py model0/data_loader.py tests/test_autogluon_models.py tests/test_data_loader.py
```

Expected: exit 0.

- [ ] **Step 4: Run py_compile**

Run:

```bash
conda run -n mapping python -m py_compile model0/models.py model0/main.py model0/data_loader.py tests/test_autogluon_models.py tests/test_data_loader.py
```

Expected: exit 0.

- [ ] **Step 5: Run focused pytest**

Run:

```bash
conda run -n mapping python -m pytest tests/test_autogluon_models.py tests/test_data_loader.py -q
```

Expected: all selected tests pass.

- [ ] **Step 6: Commit verification fixes if needed**

If Step 1 through Step 5 required edits, commit only those edits:

```bash
git add model0/models.py model0/main.py model0/data_loader.py tests/test_autogluon_models.py tests/test_data_loader.py
git commit -m "chore: verify model0 pr curve workflow"
```

Expected: commit succeeds only if there were verification fixes. If there were no edits, do not create an empty commit.
