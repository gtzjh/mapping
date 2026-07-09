# Model0 Data Clean2 Lifeform Ratios Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Update `Cleaner.sparse()` in the independent `model0/data_clean2.py` module so background downsampling uses required `tree`/`shrub`/`herb` ratio dictionaries.

**Architecture:** Keep all behavior inside `data_clean2`; do not modify upstream/downstream modules or the shared `Sampler` API. Validate `negative_sample_ratio` as `None` or an exact lifeform-ratio dict, then reuse the existing `Sampler.stratified_subsample()` separately inside each lifeform group.

**Tech Stack:** Python 3.12, pandas, pytest, Ruff, existing `model0/utils/sampler.py`.

---

## File Structure

- Modify: `model0/data_clean2.py`
  - Add lifeform sampling type aliases/constants.
  - Change `_validate_negative_sample_ratio()` to accept only `None` or a complete positive-integer dict.
  - Change `_sparse_by_stratified_target()` to sample per lifeform while preserving same-genus background records as extra records.
  - Add `lifeform` to the lightweight sampling view in `Cleaner.sparse()`.
- Modify: `tests/test_data_clean2.py`
  - Update scalar-ratio validation and public option tests.
  - Rewrite existing downsampling tests to pass complete ratio dicts.
  - Add focused tests for per-lifeform call order, zero-positive warnings, same-genus quota behavior, and the literal `"background"` target edge case.

No other files should be modified. In particular, do not change `model0/main.py`, `model0/data_loader.py`, legacy `model0/data_clean.py`, or `model0/utils/sampler.py`.

## Task 1: Public Ratio Contract

**Files:**
- Modify: `tests/test_data_clean2.py`
- Modify: `model0/data_clean2.py`

- [ ] **Step 1: Update public validation tests**

In `tests/test_data_clean2.py`, update `test_sparse_public_signature_matches_scaffold_spec()` by adding this assertion after the existing `negative_sample_ratio` default assertion:

```python
    assert (
        signature.parameters["negative_sample_ratio"].annotation
        == "dict[str, int] | None"
    )
```

In `test_sparse_validates_public_parameters()`, replace the negative-sample-ratio cases with these cases while keeping the existing target-taxon and `negative_stratified_col` cases:

```python
        ({"negative_sample_ratio": -0.1}, "negative_sample_ratio"),
        ({"negative_sample_ratio": True}, "negative_sample_ratio"),
        ({"negative_sample_ratio": 0}, "negative_sample_ratio"),
        ({"negative_sample_ratio": 2}, "negative_sample_ratio"),
        ({"negative_sample_ratio": 0.5}, "negative_sample_ratio"),
        ({"negative_sample_ratio": [1, 1, 1]}, "negative_sample_ratio"),
        (
            {"negative_sample_ratio": {"tree": 1, "shrub": 1}},
            "negative_sample_ratio",
        ),
        (
            {
                "negative_sample_ratio": {
                    "tree": 1,
                    "shrub": 1,
                    "herb": 1,
                    "grass": 1,
                },
            },
            "negative_sample_ratio",
        ),
        (
            {"negative_sample_ratio": {"tree": 0, "shrub": 1, "herb": 1}},
            "negative_sample_ratio",
        ),
        (
            {"negative_sample_ratio": {"tree": -1, "shrub": 1, "herb": 1}},
            "negative_sample_ratio",
        ),
        (
            {"negative_sample_ratio": {"tree": 1.5, "shrub": 1, "herb": 1}},
            "negative_sample_ratio",
        ),
        (
            {"negative_sample_ratio": {"tree": True, "shrub": 1, "herb": 1}},
            "negative_sample_ratio",
        ),
```

Add this new test after `test_sparse_validates_public_parameters()`:

```python
def test_sparse_validates_negative_sample_ratio_before_clean() -> None:
    cleaner = data_clean2.Cleaner(target_level="species")

    with pytest.raises(ValueError, match="negative_sample_ratio"):
        cleaner.sparse(
            target_taxon="Target species",
            negative_sample_ratio=2,
        )
```

Update `test_sparse_accepts_target_taxon_forms_and_public_options()` so the `sparse()` call uses a complete dict:

```python
    sparse = cleaner.sparse(
        target_taxon=target_taxon,
        negative_sample_ratio={"tree": 1, "shrub": 1, "herb": 1},
        exclude_target_genus=True,
        random_state=42,
    )
```

- [ ] **Step 2: Run the contract tests and verify they fail**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_data_clean2.py::test_sparse_public_signature_matches_scaffold_spec \
  tests/test_data_clean2.py::test_sparse_validates_public_parameters \
  tests/test_data_clean2.py::test_sparse_validates_negative_sample_ratio_before_clean \
  tests/test_data_clean2.py::test_sparse_accepts_target_taxon_forms_and_public_options \
  -q
```

Expected: FAIL. The signature annotation and scalar ratio validation still reflect the old `int | None` API.

- [ ] **Step 3: Add lifeform ratio types and validation**

In `model0/data_clean2.py`, after the existing `StratifiedColumn` alias, add:

```python
Lifeform = Literal["tree", "shrub", "herb"]
NegativeSampleRatio = dict[Lifeform, int]
```

After `ALLOWED_STRATIFIED_COLUMNS`, add:

```python
SAMPLE_LIFEFORMS: tuple[Lifeform, ...] = ("tree", "shrub", "herb")
```

Replace `_validate_negative_sample_ratio()` with:

```python
def _validate_negative_sample_ratio(
    value: dict[str, int] | None,
) -> NegativeSampleRatio | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        msg = "negative_sample_ratio must be None or a dict with keys: tree, shrub, herb"
        raise ValueError(msg)

    allowed_keys = set(SAMPLE_LIFEFORMS)
    actual_keys = set(value)
    if actual_keys != allowed_keys:
        missing_keys = ", ".join(sorted(allowed_keys - actual_keys)) or "none"
        extra_keys = ", ".join(
            sorted(str(key) for key in actual_keys - allowed_keys)
        ) or "none"
        msg = (
            "negative_sample_ratio must contain exactly keys tree, shrub, herb; "
            f"missing: {missing_keys}; extra: {extra_keys}"
        )
        raise ValueError(msg)

    normalized: NegativeSampleRatio = {}
    for lifeform in SAMPLE_LIFEFORMS:
        ratio = value[lifeform]
        if isinstance(ratio, bool) or not isinstance(ratio, int) or ratio < 1:
            msg = "negative_sample_ratio values must be positive integers"
            raise ValueError(msg)
        normalized[lifeform] = ratio

    return normalized
```

Update the `Cleaner.sparse()` signature annotation:

```python
        negative_sample_ratio: dict[str, int] | None = None,
```

- [ ] **Step 4: Run the contract tests and verify they pass**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_data_clean2.py::test_sparse_public_signature_matches_scaffold_spec \
  tests/test_data_clean2.py::test_sparse_validates_public_parameters \
  tests/test_data_clean2.py::test_sparse_validates_negative_sample_ratio_before_clean \
  tests/test_data_clean2.py::test_sparse_accepts_target_taxon_forms_and_public_options \
  -q
```

Expected: PASS.

- [ ] **Step 5: Commit the public contract change**

Run:

```bash
git add model0/data_clean2.py tests/test_data_clean2.py
git commit -m "feat: validate data_clean2 lifeform ratios"
```

## Task 2: Lifeform-Grouped Sampling

**Files:**
- Modify: `tests/test_data_clean2.py`
- Modify: `model0/data_clean2.py`

- [ ] **Step 1: Rewrite the downsampling test for per-lifeform calls**

Replace `test_sparse_downsamples_with_lightweight_view_and_returns_full_rows()` in `tests/test_data_clean2.py` with:

```python
def test_sparse_downsamples_by_lifeform_with_lightweight_view_and_full_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    step4_rows = [
        step4_row("target-tree-1", family="Fam", genus="Target", species="Target species"),
        step4_row("target-tree-2", family="Fam", genus="Target", species="Target species"),
        step4_row(
            "target-shrub",
            family="Fam",
            genus="Target",
            species="Target species",
            lifeform="shrub",
        ),
        step4_row(
            "target-herb",
            family="Fam",
            genus="Target",
            species="Target species",
            lifeform="herb",
        ),
        step4_row("negative-tree-1", family="Fam", genus="Other", species="Other tree"),
        step4_row("negative-tree-2", family="Fam", genus="Another", species="Another tree"),
        step4_row(
            "negative-shrub-1",
            family="Fam",
            genus="Other",
            species="Other shrub",
            lifeform="shrub",
        ),
        step4_row(
            "negative-shrub-2",
            family="Fam",
            genus="Another",
            species="Another shrub",
            lifeform="shrub",
        ),
        step4_row(
            "negative-herb-1",
            family="Fam",
            genus="Other",
            species="Other herb",
            lifeform="herb",
        ),
        step4_row(
            "negative-herb-2",
            family="Fam",
            genus="Another",
            species="Another herb",
            lifeform="herb",
        ),
    ]
    row_ids = [row[data_clean2.INDEX_COLUMN] for row in step4_rows]
    lulc_by_id = {
        row_id: 11 if "shrub" in row_id or "herb" in row_id else 2
        for row_id in row_ids
    }
    feature_values = {row_id: float(index) for index, row_id in enumerate(row_ids, 1)}
    write_complete_sources(
        paths,
        step4_rows=step4_rows,
        step9_rows=[step9_row(row_id) for row_id in row_ids],
        step12_rows=[
            step12_row(
                row_id,
                lulc=lulc_by_id[row_id],
                feature_value=feature_values[row_id],
            )
            for row_id in row_ids
        ],
    )
    sampler_calls: list[dict[str, object]] = []

    class SpySampler:
        def __init__(self, dataset: pd.DataFrame, random_state: int) -> None:
            self.dataset = dataset.copy()
            self.random_state = random_state

        def stratified_subsample(self, target_num: int, stratified_col: str) -> pd.DataFrame:
            lifeform = self.dataset[data_clean2.LIFEFORM_COLUMN].iloc[0]
            keep_ids = {
                "tree": ["negative-tree-1"],
                "shrub": ["negative-shrub-1"],
                "herb": ["negative-herb-1"],
            }
            sampler_calls.append(
                {
                    "dataset": self.dataset.copy(),
                    "lifeform": lifeform,
                    "target_num": target_num,
                    "stratified_col": stratified_col,
                    "random_state": self.random_state,
                }
            )
            return self.dataset.loc[keep_ids[lifeform]].copy()

    monkeypatch.setattr(data_clean2, "Sampler", SpySampler, raising=False)
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaner.clean(year=(2024,), minimum_records=1)

    sparse = cleaner.sparse(
        target_taxon="Target species",
        negative_sample_ratio={"tree": 2, "shrub": 3, "herb": 5},
        negative_stratified_col="species",
        random_state=99,
    )

    assert [call["lifeform"] for call in sampler_calls] == ["tree", "shrub", "herb"]
    assert [call["target_num"] for call in sampler_calls] == [4, 3, 5]
    assert [call["random_state"] for call in sampler_calls] == [99, 99, 99]
    assert [call["stratified_col"] for call in sampler_calls] == [
        data_clean2.SPECIES_COLUMN,
        data_clean2.SPECIES_COLUMN,
        data_clean2.SPECIES_COLUMN,
    ]
    for call in sampler_calls:
        sampled_view = call["dataset"]
        assert isinstance(sampled_view, pd.DataFrame)
        assert sampled_view.columns.tolist() == [
            data_clean2.FAMILY_COLUMN,
            data_clean2.GENUS_COLUMN,
            data_clean2.SPECIES_COLUMN,
            data_clean2.LIFEFORM_COLUMN,
            data_clean2.LABEL_COLUMN,
        ]
        assert data_clean2.YEAR_COLUMN not in sampled_view.columns
        assert data_clean2.LATITUDE_COLUMN not in sampled_view.columns
        assert data_clean2.LONGITUDE_COLUMN not in sampled_view.columns
        assert data_clean2.ECO_NAME_COLUMN not in sampled_view.columns
        assert data_clean2.FEATURE_COLUMNS[0] not in sampled_view.columns

    assert sparse.index.tolist() == [
        "negative-herb-1",
        "negative-shrub-1",
        "negative-tree-1",
        "target-herb",
        "target-shrub",
        "target-tree-1",
        "target-tree-2",
    ]
    assert sparse.columns.tolist() == list(data_clean2.OUTPUT_COLUMNS)
    assert data_clean2.LABEL_COLUMN not in sparse.columns
    assert sparse.loc["negative-tree-1", "A00"] == feature_values["negative-tree-1"]
```

- [ ] **Step 2: Run the grouped sampling test and verify it fails**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_data_clean2.py::test_sparse_downsamples_by_lifeform_with_lightweight_view_and_full_rows \
  -q
```

Expected: FAIL. The lightweight view does not include `lifeform`, and the helper still treats the ratio as a scalar.

- [ ] **Step 3: Implement lifeform-grouped sampling**

In `model0/data_clean2.py`, replace `_sparse_by_stratified_target()` with:

```python
def _sparse_by_stratified_target(
    dataset: pd.DataFrame,
    *,
    target_level: TargetLevel,
    target_taxa: tuple[str, ...],
    negative_sample_ratio: NegativeSampleRatio,
    negative_stratified_col: StratifiedColumn,
    exclude_target_genus: bool,
    random_state: int,
) -> pd.DataFrame:
    """Return target records plus lifeform-stratified background samples."""

    target_column = TARGET_LEVEL_COLUMNS[target_level]
    target_mask = dataset[target_column].isin(target_taxa)
    target_records = dataset.loc[target_mask]
    negative_records = dataset.loc[~target_mask]

    preserved_negatives = negative_records.iloc[0:0]
    sampling_candidates = negative_records
    if exclude_target_genus:
        target_genera = target_records[GENUS_COLUMN].dropna().unique()
        same_genus_mask = negative_records[GENUS_COLUMN].isin(target_genera)
        preserved_negatives = negative_records.loc[same_genus_mask]
        sampling_candidates = negative_records.loc[~same_genus_mask]

    sampled_parts: list[pd.DataFrame] = []
    for lifeform in SAMPLE_LIFEFORMS:
        positive_count = int((target_records[LIFEFORM_COLUMN] == lifeform).sum())
        lifeform_candidates = sampling_candidates.loc[
            sampling_candidates[LIFEFORM_COLUMN] == lifeform
        ]
        if positive_count == 0:
            continue

        sampled_parts.append(
            Sampler(
                dataset=lifeform_candidates,
                random_state=random_state,
            ).stratified_subsample(
                target_num=positive_count * negative_sample_ratio[lifeform],
                stratified_col=negative_stratified_col,
            )
        )

    return pd.concat(
        [target_records, preserved_negatives, *sampled_parts],
        axis=0,
    ).sort_index().copy()
```

In `Cleaner.sparse()`, update `working_columns` so it includes `LIFEFORM_COLUMN`:

```python
        working_columns = list(
            dict.fromkeys(
                (
                    FAMILY_COLUMN,
                    GENUS_COLUMN,
                    SPECIES_COLUMN,
                    LIFEFORM_COLUMN,
                    negative_stratified_col,
                )
            )
        )
```

- [ ] **Step 4: Run the grouped sampling test and verify it passes**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_data_clean2.py::test_sparse_downsamples_by_lifeform_with_lightweight_view_and_full_rows \
  -q
```

Expected: PASS.

- [ ] **Step 5: Commit grouped sampling**

Run:

```bash
git add model0/data_clean2.py tests/test_data_clean2.py
git commit -m "feat: sample data_clean2 backgrounds by lifeform"
```

## Task 3: Zero-Positive Warning Semantics

**Files:**
- Modify: `tests/test_data_clean2.py`
- Modify: `model0/data_clean2.py`

- [ ] **Step 1: Add warning and no-warning tests**

Add these tests after the grouped sampling test:

```python
def test_sparse_warns_for_zero_positive_lifeform_with_background_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    step4_rows = [
        step4_row("target-tree", family="Fam", genus="Target", species="Target species"),
        step4_row("negative-tree", family="Fam", genus="Other", species="Other tree"),
        step4_row(
            "negative-shrub",
            family="Fam",
            genus="Other",
            species="Other shrub",
            lifeform="shrub",
        ),
    ]
    row_ids = [row[data_clean2.INDEX_COLUMN] for row in step4_rows]
    write_complete_sources(
        paths,
        step4_rows=step4_rows,
        step9_rows=[step9_row(row_id) for row_id in row_ids],
        step12_rows=[
            step12_row(
                row_id,
                lulc=11 if row_id == "negative-shrub" else 2,
            )
            for row_id in row_ids
        ],
    )
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaner.clean(year=(2024,), minimum_records=1)

    with caplog.at_level("WARNING", logger=data_clean2.__name__):
        sparse = cleaner.sparse(
            target_taxon="Target species",
            negative_sample_ratio={"tree": 1, "shrub": 1, "herb": 1},
        )

    assert sparse.index.tolist() == ["negative-tree", "target-tree"]
    assert "Skipping shrub background sampling" in caplog.text
    assert "Skipping herb background sampling" not in caplog.text


def test_sparse_does_not_warn_for_zero_positive_lifeform_without_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row("target-tree", family="Fam", genus="Target", species="Target species"),
            step4_row("negative-tree", family="Fam", genus="Other", species="Other tree"),
        ],
        step9_rows=[step9_row("target-tree"), step9_row("negative-tree")],
        step12_rows=[step12_row("target-tree"), step12_row("negative-tree")],
    )
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaner.clean(year=(2024,), lifeform="tree", minimum_records=1)

    with caplog.at_level("WARNING", logger=data_clean2.__name__):
        sparse = cleaner.sparse(
            target_taxon="Target species",
            negative_sample_ratio={"tree": 1, "shrub": 1, "herb": 1},
        )

    assert sparse.index.tolist() == ["negative-tree", "target-tree"]
    assert "Skipping shrub background sampling" not in caplog.text
    assert "Skipping herb background sampling" not in caplog.text
```

- [ ] **Step 2: Run the warning tests and verify the first one fails**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_data_clean2.py::test_sparse_warns_for_zero_positive_lifeform_with_background_candidates \
  tests/test_data_clean2.py::test_sparse_does_not_warn_for_zero_positive_lifeform_without_candidates \
  -q
```

Expected: FAIL because `_sparse_by_stratified_target()` skips zero-positive lifeforms silently.

- [ ] **Step 3: Add the warning branch**

In `_sparse_by_stratified_target()`, replace the zero-positive branch with:

```python
        if positive_count == 0:
            if not lifeform_candidates.empty:
                logger.warning(
                    "Skipping %s background sampling because no positive target "
                    "records exist for that lifeform.",
                    lifeform,
                )
            continue
```

- [ ] **Step 4: Run the warning tests and verify they pass**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_data_clean2.py::test_sparse_warns_for_zero_positive_lifeform_with_background_candidates \
  tests/test_data_clean2.py::test_sparse_does_not_warn_for_zero_positive_lifeform_without_candidates \
  -q
```

Expected: PASS.

- [ ] **Step 5: Commit warning semantics**

Run:

```bash
git add model0/data_clean2.py tests/test_data_clean2.py
git commit -m "feat: warn on skipped lifeform sampling"
```

## Task 4: Same-Genus And Background-Label Regressions

**Files:**
- Modify: `tests/test_data_clean2.py`

- [ ] **Step 1: Rewrite the same-genus preservation test**

Replace `test_sparse_preserves_same_genus_background_when_requested()` with:

```python
def test_sparse_preserves_same_genus_background_without_reducing_lifeform_quota(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    step4_rows = [
        step4_row("target-tree", family="Fam", genus="Target", species="Target species"),
        step4_row("same-genus-tree", family="Fam", genus="Target", species="Other tree"),
        step4_row(
            "same-genus-shrub",
            family="Fam",
            genus="Target",
            species="Other shrub",
            lifeform="shrub",
        ),
        step4_row(
            "same-genus-herb",
            family="Fam",
            genus="Target",
            species="Other herb",
            lifeform="herb",
        ),
        step4_row("other-tree", family="Fam", genus="Other", species="Other tree"),
    ]
    row_ids = [row[data_clean2.INDEX_COLUMN] for row in step4_rows]
    write_complete_sources(
        paths,
        step4_rows=step4_rows,
        step9_rows=[step9_row(row_id) for row_id in row_ids],
        step12_rows=[
            step12_row(
                row_id,
                lulc=11 if "shrub" in row_id or "herb" in row_id else 2,
            )
            for row_id in row_ids
        ],
    )
    sampler_calls: list[dict[str, object]] = []

    class SpySampler:
        def __init__(self, dataset: pd.DataFrame, random_state: int) -> None:
            self.dataset = dataset.copy()
            self.random_state = random_state

        def stratified_subsample(self, target_num: int, stratified_col: str) -> pd.DataFrame:
            sampler_calls.append(
                {
                    "dataset": self.dataset.copy(),
                    "target_num": target_num,
                    "stratified_col": stratified_col,
                    "random_state": self.random_state,
                }
            )
            return self.dataset.copy()

    monkeypatch.setattr(data_clean2, "Sampler", SpySampler, raising=False)
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaner.clean(year=(2024,), minimum_records=1)

    sparse = cleaner.sparse(
        target_taxon="Target species",
        negative_sample_ratio={"tree": 1, "shrub": 1, "herb": 1},
        exclude_target_genus=True,
        random_state=99,
    )

    assert len(sampler_calls) == 1
    sampled_view = sampler_calls[0]["dataset"]
    assert isinstance(sampled_view, pd.DataFrame)
    assert sampled_view.index.tolist() == ["other-tree"]
    assert sampler_calls[0]["target_num"] == 1
    assert sampler_calls[0]["random_state"] == 99
    assert sampler_calls[0]["stratified_col"] == data_clean2.SPECIES_COLUMN
    assert sparse.index.tolist() == [
        "other-tree",
        "same-genus-herb",
        "same-genus-shrub",
        "same-genus-tree",
        "target-tree",
    ]
    assert sparse.columns.tolist() == list(data_clean2.OUTPUT_COLUMNS)
    assert data_clean2.LABEL_COLUMN not in sparse.columns
```

- [ ] **Step 2: Update the literal background-label regression**

In `test_sparse_target_taxon_can_equal_background_label()`, change the `sparse()` call to use dict-based downsampling:

```python
        sparse = cleaner.sparse(
            target_taxon=data_clean2.BACKGROUND_LABEL,
            negative_sample_ratio={"tree": 1, "shrub": 1, "herb": 1},
        )
```

Keep these existing assertions:

```python
    assert cleaned.index.tolist() == ["background-label-target", "other-background"]
    assert sparse.index.tolist() == cleaned.index.tolist()
    assert sparse.columns.tolist() == list(data_clean2.OUTPUT_COLUMNS)
    assert "No positive target records found" not in caplog.text
```

- [ ] **Step 3: Run regression tests and verify they pass**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_data_clean2.py::test_sparse_preserves_same_genus_background_without_reducing_lifeform_quota \
  tests/test_data_clean2.py::test_sparse_target_taxon_can_equal_background_label \
  -q
```

Expected: PASS.

- [ ] **Step 4: Commit regression tests**

Run:

```bash
git add tests/test_data_clean2.py
git commit -m "test: cover data_clean2 sparse edge cases"
```

## Task 5: Full Verification And Python Review

**Files:**
- Review: `model0/data_clean2.py`
- Review: `tests/test_data_clean2.py`

- [ ] **Step 1: Run all data_clean2 tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_clean2.py -q
```

Expected: PASS.

- [ ] **Step 2: Run legacy data_clean tests as a nearby regression guard**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_clean.py -q
```

Expected: PASS. This confirms the independent `data_clean2` change did not accidentally alter legacy cleaning behavior.

- [ ] **Step 3: Run Ruff on changed Python files**

Run:

```bash
conda run -n mapping2 ruff check model0/data_clean2.py tests/test_data_clean2.py
```

Expected: PASS.

- [ ] **Step 4: Run py_compile on changed Python files**

Run:

```bash
conda run -n mapping2 python -m py_compile model0/data_clean2.py tests/test_data_clean2.py
```

Expected: PASS.

- [ ] **Step 5: Complete the Python completion review**

Review only the Python files changed for this task:

```text
model0/data_clean2.py
tests/test_data_clean2.py
```

Check:

- `Cleaner.sparse()` validates public parameters before checking whether `clean()` ran.
- `negative_sample_ratio=None` still returns a full cleaned pool after a positive target exists.
- Scalar `negative_sample_ratio` values raise `ValueError`.
- Dict ratios require exactly `tree`, `shrub`, and `herb` keys with positive integer values.
- The lightweight sampling view includes `lifeform` but not coordinates, AEF bands, or ecoregion columns.
- Positive detection uses target-column membership, not `label != BACKGROUND_LABEL`.
- Same-genus preserved background records do not reduce ordinary background sample targets.
- Per-lifeform sampler calls happen in `tree`, `shrub`, `herb` order and reuse the caller's `random_state`.
- No upstream/downstream modules or `Sampler` API were modified.

- [ ] **Step 6: Commit final cleanup if files changed during review**

If Step 5 required changes, run:

```bash
git add model0/data_clean2.py tests/test_data_clean2.py
git commit -m "chore: finalize data_clean2 lifeform ratios"
```

If Step 5 required no changes, do not create an empty commit.

## Final Expected State

- `Cleaner.sparse()` accepts only `negative_sample_ratio=None` or a complete positive-integer ratio dict.
- Downsampling happens separately for `tree`, `shrub`, and `herb`.
- Same-genus background preservation remains an additional preservation rule.
- The literal taxon value `"background"` remains valid as a positive target.
- No files outside `model0/data_clean2.py` and `tests/test_data_clean2.py` are changed by implementation.
- Verification uses `conda run -n mapping2` for Python tests and checks.
