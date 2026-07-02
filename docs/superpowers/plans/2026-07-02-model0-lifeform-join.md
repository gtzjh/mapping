# Model0 Lifeform Join Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add candidate-species `lifeform` to the DataFrame returned by `model0/data_clean.py`, filtering out rows whose `species` has no lifeform match.

**Architecture:** Keep the change inside `model0/data_clean.py` by adding one small `join_lifeform_columns()` helper, modeled after the existing metadata join style. `data_clean()` will call the helper by default after the Step9 ecoregion join and before dropping the temporary `label`.

**Tech Stack:** Python, pandas, pyarrow dataset API, pytest, ruff, Conda environment `mapping2`.

---

## File Structure

- Modify: `model0/data_clean.py`
  - Add candidate-species path and `lifeform` column constants.
  - Add `join_lifeform_columns()` helper.
  - Call the helper from `data_clean()`.
- Modify: `tests/test_data_clean.py`
  - Add a test parquet writer for candidate species files.
  - Add focused helper tests.
  - Update existing `data_clean()` integration tests to use temporary candidate species files.

## Task 1: Add Failing Helper Tests

**Files:**
- Modify: `tests/test_data_clean.py`
- Test: `tests/test_data_clean.py`

- [ ] **Step 1: Add `LIFEFORM_COLUMN` to the test imports**

Update the `from data_clean import (...)` block in `tests/test_data_clean.py` to include `LIFEFORM_COLUMN`:

```python
from data_clean import (  # noqa: E402
    BACKGROUND_LABEL,
    BIOME_NAME_COLUMN,
    CONTINENT_COLUMN,
    ECO_NAME_COLUMN,
    FAMILY_COLUMN,
    FEATURE_COLUMNS,
    GENUS_COLUMN,
    LABEL_COLUMN,
    LATITUDE_COLUMN,
    LIFEFORM_COLUMN,
    LONGITUDE_COLUMN,
    REALM_COLUMN,
    SPECIES_COLUMN,
    URBAN_COLUMN,
    YEAR_COLUMN,
)
```

- [ ] **Step 2: Add a candidate species parquet writer**

Insert this helper immediately after `write_ecoregion_file()`:

```python
def write_candidate_species_file(
    path: Path,
    rows: list[dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)
```

- [ ] **Step 3: Add focused tests for `join_lifeform_columns()`**

Insert these tests after `test_join_ecoregion_columns_reports_missing_ecoregion_dir_with_year()`:

```python
def test_join_lifeform_columns_adds_lifeform_and_filters_unmatched_species(
    tmp_path: Path,
) -> None:
    candidate_path = tmp_path / "candidate_species.parquet"
    write_candidate_species_file(
        candidate_path,
        [
            {SPECIES_COLUMN: "Target species", LIFEFORM_COLUMN: "tree"},
            {SPECIES_COLUMN: "Other species", LIFEFORM_COLUMN: "shrub"},
        ],
    )
    sampled = pd.DataFrame(
        {
            SPECIES_COLUMN: [
                "Target species",
                "Missing species",
                "Other species",
            ],
            "value": [10, 20, 30],
        },
        index=pd.Index([1, 2, 3], name="id"),
    )

    joined = data_clean.join_lifeform_columns(
        sampled,
        candidate_species_path=candidate_path,
    )

    assert joined.index.tolist() == [1, 3]
    assert joined[SPECIES_COLUMN].tolist() == ["Target species", "Other species"]
    assert joined[LIFEFORM_COLUMN].tolist() == ["tree", "shrub"]
    assert joined["value"].tolist() == [10, 30]


def test_join_lifeform_columns_keeps_first_duplicate_species(
    tmp_path: Path,
) -> None:
    candidate_path = tmp_path / "candidate_species.parquet"
    write_candidate_species_file(
        candidate_path,
        [
            {SPECIES_COLUMN: "Shared species", LIFEFORM_COLUMN: "tree"},
            {SPECIES_COLUMN: "Shared species", LIFEFORM_COLUMN: "herb"},
        ],
    )
    sampled = pd.DataFrame(
        {SPECIES_COLUMN: ["Shared species"]},
        index=pd.Index([1], name="id"),
    )

    joined = data_clean.join_lifeform_columns(
        sampled,
        candidate_species_path=candidate_path,
    )

    assert joined[LIFEFORM_COLUMN].tolist() == ["tree"]


def test_join_lifeform_columns_reports_missing_candidate_file(
    tmp_path: Path,
) -> None:
    sampled = pd.DataFrame(
        {SPECIES_COLUMN: ["Target species"]},
        index=pd.Index([1], name="id"),
    )

    with pytest.raises(FileNotFoundError, match="candidate_species.parquet"):
        data_clean.join_lifeform_columns(
            sampled,
            candidate_species_path=tmp_path / "candidate_species.parquet",
        )


def test_join_lifeform_columns_reports_missing_required_columns(
    tmp_path: Path,
) -> None:
    candidate_path = tmp_path / "candidate_species.parquet"
    write_candidate_species_file(
        candidate_path,
        [{SPECIES_COLUMN: "Target species"}],
    )
    sampled = pd.DataFrame(
        {SPECIES_COLUMN: ["Target species"]},
        index=pd.Index([1], name="id"),
    )

    with pytest.raises(ValueError, match=LIFEFORM_COLUMN):
        data_clean.join_lifeform_columns(
            sampled,
            candidate_species_path=candidate_path,
        )
```

- [ ] **Step 4: Run helper tests to verify they fail**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_data_clean.py::test_join_lifeform_columns_adds_lifeform_and_filters_unmatched_species \
  tests/test_data_clean.py::test_join_lifeform_columns_keeps_first_duplicate_species \
  tests/test_data_clean.py::test_join_lifeform_columns_reports_missing_candidate_file \
  tests/test_data_clean.py::test_join_lifeform_columns_reports_missing_required_columns \
  -q
```

Expected: FAIL because `LIFEFORM_COLUMN` and `join_lifeform_columns()` do not exist yet.

- [ ] **Step 5: Commit failing tests**

Run:

```bash
git add tests/test_data_clean.py
git commit -m "test: cover model0 lifeform join helper"
```

## Task 2: Implement `join_lifeform_columns()`

**Files:**
- Modify: `model0/data_clean.py`
- Test: `tests/test_data_clean.py`

- [ ] **Step 1: Add constants to `model0/data_clean.py`**

Add these constants after `ECOREGION_COLUMNS`:

```python
CANDIDATE_SPECIES_PATH = Path(
    "sync/step1_3_combine_species/candidate_species.parquet"
)
LIFEFORM_COLUMN = "lifeform"
CANDIDATE_SPECIES_COLUMNS = (
    SPECIES_COLUMN,
    LIFEFORM_COLUMN,
)
```

- [ ] **Step 2: Add the helper implementation**

Insert this function after `join_ecoregion_columns()` and before `data_clean()`:

```python
def join_lifeform_columns(
    sampled_dataset: pd.DataFrame,
    *,
    candidate_species_path: Path | str | None = None,
) -> pd.DataFrame:
    """Join candidate species lifeform by ``species`` and keep matched rows."""

    if candidate_species_path is None:
        candidate_species_path = CANDIDATE_SPECIES_PATH

    candidate_path = Path(candidate_species_path)
    if not candidate_path.exists():
        raise FileNotFoundError(
            f"Candidate species parquet not found: {candidate_path}"
        )

    candidate_dataset = ds.dataset(candidate_path, format="parquet")
    missing_columns = sorted(
        set(CANDIDATE_SPECIES_COLUMNS).difference(candidate_dataset.schema.names)
    )
    if missing_columns:
        raise ValueError(
            "Candidate species parquet missing required columns: "
            f"{missing_columns}"
        )

    if sampled_dataset.empty:
        return sampled_dataset.assign(
            **{LIFEFORM_COLUMN: pd.Series(dtype="string")}
        )

    lifeform_lookup = candidate_dataset.to_table(
        columns=list(CANDIDATE_SPECIES_COLUMNS),
    ).to_pandas()
    lifeform_lookup = lifeform_lookup.drop_duplicates(
        subset=[SPECIES_COLUMN],
        keep="first",
    )
    lifeform_lookup = lifeform_lookup.set_index(SPECIES_COLUMN)

    return sampled_dataset.merge(
        lifeform_lookup[[LIFEFORM_COLUMN]],
        how="inner",
        left_on=SPECIES_COLUMN,
        right_index=True,
        sort=False,
    )
```

- [ ] **Step 3: Run helper tests to verify they pass**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_data_clean.py::test_join_lifeform_columns_adds_lifeform_and_filters_unmatched_species \
  tests/test_data_clean.py::test_join_lifeform_columns_keeps_first_duplicate_species \
  tests/test_data_clean.py::test_join_lifeform_columns_reports_missing_candidate_file \
  tests/test_data_clean.py::test_join_lifeform_columns_reports_missing_required_columns \
  -q
```

Expected: PASS.

- [ ] **Step 4: Run ruff on touched files**

Run:

```bash
conda run -n mapping2 python -m ruff check model0/data_clean.py tests/test_data_clean.py
```

Expected: PASS. If formatting or lint failures point to line wrapping, adjust only the touched lines and rerun the same command.

- [ ] **Step 5: Commit helper implementation**

Run:

```bash
git add model0/data_clean.py tests/test_data_clean.py
git commit -m "feat: join candidate species lifeform"
```

## Task 3: Call the Helper from `data_clean()`

**Files:**
- Modify: `model0/data_clean.py`
- Modify: `tests/test_data_clean.py`
- Test: `tests/test_data_clean.py`

- [ ] **Step 1: Update `test_data_clean_filters_year_continent_and_bounding_box()`**

Inside the test, after the `write_ecoregion_file(...)` call and before
`monkeypatch.setattr(data_clean, "ECOREGION_DIR", ecoregion_dir)`, add:

```python
    candidate_path = tmp_path / "candidate_species.parquet"
    write_candidate_species_file(
        candidate_path,
        [
            {SPECIES_COLUMN: "Target species 1", LIFEFORM_COLUMN: "tree"},
            {SPECIES_COLUMN: "Other species 1", LIFEFORM_COLUMN: "shrub"},
        ],
    )
```

Then add:

```python
    monkeypatch.setattr(data_clean, "CANDIDATE_SPECIES_PATH", candidate_path)
```

immediately after the existing ecoregion monkeypatch.

Update the assertions at the end of the test to:

```python
    assert cleaned.index.tolist() == [0, 1]
    assert LABEL_COLUMN not in cleaned.columns
    assert cleaned[ECO_NAME_COLUMN].tolist() == ["eco-0", "eco-1"]
    assert cleaned[BIOME_NAME_COLUMN].tolist() == ["biome-0", "biome-1"]
    assert cleaned[REALM_COLUMN].tolist() == ["realm-0", "realm-1"]
    assert cleaned[LIFEFORM_COLUMN].tolist() == ["tree", "shrub"]
```

- [ ] **Step 2: Update `test_data_clean_downsamples_using_all_target_taxa_as_positive_pool()`**

Inside the test, after the `write_ecoregion_file(...)` call and before defining
`sampler_calls`, add:

```python
    candidate_path = tmp_path / "candidate_species.parquet"
    write_candidate_species_file(
        candidate_path,
        [
            {SPECIES_COLUMN: "Target species 1", LIFEFORM_COLUMN: "tree"},
            {SPECIES_COLUMN: "Other species 1", LIFEFORM_COLUMN: "shrub"},
            {SPECIES_COLUMN: "Target species 2", LIFEFORM_COLUMN: "herb"},
        ],
    )
```

Then add:

```python
    monkeypatch.setattr(data_clean, "CANDIDATE_SPECIES_PATH", candidate_path)
```

immediately after the existing ecoregion monkeypatch.

Keep the existing index and sampler assertions, and add:

```python
    assert cleaned[LIFEFORM_COLUMN].tolist() == ["tree", "shrub", "herb"]
```

after `assert LABEL_COLUMN not in cleaned.columns`.

- [ ] **Step 3: Update `test_data_clean_honors_explicit_random_state()`**

Inside the test, after the `write_ecoregion_file(...)` call and before
`random_states`, add:

```python
    candidate_path = tmp_path / "candidate_species.parquet"
    write_candidate_species_file(
        candidate_path,
        [
            {SPECIES_COLUMN: "Target species 1", LIFEFORM_COLUMN: "tree"},
            {SPECIES_COLUMN: "Other species 1", LIFEFORM_COLUMN: "shrub"},
            {SPECIES_COLUMN: "Target species 2", LIFEFORM_COLUMN: "herb"},
        ],
    )
```

Then add:

```python
    monkeypatch.setattr(data_clean, "CANDIDATE_SPECIES_PATH", candidate_path)
```

immediately after the existing ecoregion monkeypatch.

- [ ] **Step 4: Update `data_clean()` to call the helper**

In `model0/data_clean.py`, update the final join section in `data_clean()` to:

```python
    sampled_dataset = join_ecoregion_columns(
        sampled_dataset,
        ecoregion_dir=ECOREGION_DIR,
        year=year,
    )
    sampled_dataset = join_lifeform_columns(
        sampled_dataset,
        candidate_species_path=CANDIDATE_SPECIES_PATH,
    )

    return sampled_dataset.drop(columns=[LABEL_COLUMN])
```

- [ ] **Step 5: Run integration tests**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_data_clean.py::test_data_clean_filters_year_continent_and_bounding_box \
  tests/test_data_clean.py::test_data_clean_downsamples_using_all_target_taxa_as_positive_pool \
  tests/test_data_clean.py::test_data_clean_honors_explicit_random_state \
  -q
```

Expected: PASS.

- [ ] **Step 6: Run the full data_clean test file**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_clean.py -q
```

Expected: PASS.

- [ ] **Step 7: Commit default `data_clean()` integration**

Run:

```bash
git add model0/data_clean.py tests/test_data_clean.py
git commit -m "feat: add lifeform to model0 cleaned data"
```

## Task 4: Final Verification

**Files:**
- Verify: `model0/data_clean.py`
- Verify: `tests/test_data_clean.py`
- Verify: `tests/test_data_loader.py`
- Verify: `tests/test_data_loader_api.py`

- [ ] **Step 1: Run focused model0 tests**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_data_clean.py \
  tests/test_data_loader.py \
  tests/test_data_loader_api.py \
  -q
```

Expected: PASS.

- [ ] **Step 2: Run ruff on touched Python files**

Run:

```bash
conda run -n mapping2 python -m ruff check model0/data_clean.py tests/test_data_clean.py
```

Expected: PASS.

- [ ] **Step 3: Inspect the final diff**

Run:

```bash
git diff --stat HEAD
git diff -- model0/data_clean.py tests/test_data_clean.py
```

Expected: only the planned lifeform helper, default `data_clean()` call, and tests are changed.

- [ ] **Step 4: Commit verification-only fixes if needed**

If Step 1 or Step 2 required small fixes, run:

```bash
git add model0/data_clean.py tests/test_data_clean.py
git commit -m "test: stabilize model0 lifeform join"
```

Expected: a commit is created only if final verification required code or test changes.
