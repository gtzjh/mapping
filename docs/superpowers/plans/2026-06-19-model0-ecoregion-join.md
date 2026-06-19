# Model0 Ecoregion Join Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enrich `data_clean()` output with Step9 ecoregion columns using PyArrow-only Step9 parquet reads.

**Architecture:** Keep the feature inside `model0/data_clean.py` as one focused helper, `join_ecoregion_columns()`, called after downsampling and before dropping the temporary label column. Tests in `tests/test_data_clean.py` create small Step9-style parquet files under temporary directories and monkeypatch `ECOREGION_DIR` so the new always-on join is deterministic.

**Tech Stack:** Python, pandas, pyarrow.dataset, pytest, ruff, Conda environment `mapping`.

---

### Task 1: Add Focused Tests

**Files:**
- Modify: `tests/test_data_clean.py`

- [ ] **Step 1: Import the constants needed by the tests**

Add these imports to the existing `from data_clean import (...)` block:

```python
    BIOME_NAME_COLUMN,
    ECO_NAME_COLUMN,
    REALM_COLUMN,
```

- [ ] **Step 2: Add a helper test fixture function**

Add this helper after `raw_dataset()`:

```python
def write_ecoregion_file(
    path: Path,
    rows: list[dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)
```

- [ ] **Step 3: Add helper behavior tests**

Append these tests before the existing `test_data_clean_filters_year_continent_and_bounding_box()` test:

```python
def test_join_ecoregion_columns_scans_global_files_and_ignores_tmp(
    tmp_path: Path,
) -> None:
    ecoregion_dir = tmp_path / "step9_tagged_ecoregion"
    write_ecoregion_file(
        ecoregion_dir / "global_2024.parquet",
        [
            {
                "id": "1",
                ECO_NAME_COLUMN: "eco-1",
                BIOME_NAME_COLUMN: "biome-1",
                REALM_COLUMN: "realm-1",
            },
        ],
    )
    write_ecoregion_file(
        ecoregion_dir / ".tmp" / "2024" / "tmp.parquet",
        [
            {
                "id": "2",
                ECO_NAME_COLUMN: "tmp-eco",
                BIOME_NAME_COLUMN: "tmp-biome",
                REALM_COLUMN: "tmp-realm",
            },
        ],
    )
    sampled = pd.DataFrame({"value": [10, 20]}, index=pd.Index(["1", "2"], name="id"))

    joined = data_clean.join_ecoregion_columns(sampled, ecoregion_dir=ecoregion_dir)

    assert joined.index.tolist() == ["1"]
    assert joined[ECO_NAME_COLUMN].tolist() == ["eco-1"]
    assert joined[BIOME_NAME_COLUMN].tolist() == ["biome-1"]
    assert joined[REALM_COLUMN].tolist() == ["realm-1"]


def test_join_ecoregion_columns_keeps_first_duplicate_id_by_sorted_file(
    tmp_path: Path,
) -> None:
    ecoregion_dir = tmp_path / "step9_tagged_ecoregion"
    write_ecoregion_file(
        ecoregion_dir / "global_2023.parquet",
        [
            {
                "id": "shared",
                ECO_NAME_COLUMN: "first-eco",
                BIOME_NAME_COLUMN: "first-biome",
                REALM_COLUMN: "first-realm",
            },
        ],
    )
    write_ecoregion_file(
        ecoregion_dir / "global_2024.parquet",
        [
            {
                "id": "shared",
                ECO_NAME_COLUMN: "second-eco",
                BIOME_NAME_COLUMN: "second-biome",
                REALM_COLUMN: "second-realm",
            },
        ],
    )
    sampled = pd.DataFrame({"value": [1]}, index=pd.Index(["shared"], name="id"))

    joined = data_clean.join_ecoregion_columns(sampled, ecoregion_dir=ecoregion_dir)

    assert joined.index.tolist() == ["shared"]
    assert joined[ECO_NAME_COLUMN].tolist() == ["first-eco"]
    assert joined[BIOME_NAME_COLUMN].tolist() == ["first-biome"]
    assert joined[REALM_COLUMN].tolist() == ["first-realm"]
```

- [ ] **Step 4: Update existing `data_clean()` tests for the always-on join**

In each existing test that calls `data_clean.data_clean()`, create a temporary Step9 directory with matching ids and monkeypatch `data_clean.ECOREGION_DIR`.

For `test_data_clean_filters_year_continent_and_bounding_box()`, add before the call:

```python
    ecoregion_dir = tmp_path / "step9_tagged_ecoregion"
    write_ecoregion_file(
        ecoregion_dir / "global_2024.parquet",
        [
            {
                "id": str(row_id),
                ECO_NAME_COLUMN: f"eco-{row_id}",
                BIOME_NAME_COLUMN: f"biome-{row_id}",
                REALM_COLUMN: f"realm-{row_id}",
            }
            for row_id in (0, 1, 2)
        ],
    )
    monkeypatch.setattr(data_clean, "ECOREGION_DIR", ecoregion_dir)
```

Also add `monkeypatch: pytest.MonkeyPatch` to that test's arguments.

After the existing `LABEL_COLUMN` assertion, add:

```python
    assert cleaned[ECO_NAME_COLUMN].tolist() == ["eco-0", "eco-1", "eco-2"]
    assert cleaned[BIOME_NAME_COLUMN].tolist() == ["biome-0", "biome-1", "biome-2"]
    assert cleaned[REALM_COLUMN].tolist() == ["realm-0", "realm-1", "realm-2"]
```

For `test_data_clean_downsamples_using_all_target_taxa_as_positive_pool()`, add a temporary ecoregion file for ids `0`, `1`, and `2`, and monkeypatch `ECOREGION_DIR`.

For `test_data_clean_honors_explicit_random_state()`, add a temporary ecoregion file with ids `0`, `1`, and `2`, and monkeypatch `ECOREGION_DIR`.

- [ ] **Step 5: Run the focused tests and verify they fail for the missing helper**

Run:

```bash
conda run -n mapping pytest tests/test_data_clean.py -q
```

Expected: tests fail because `data_clean.join_ecoregion_columns`, `ECO_NAME_COLUMN`, `BIOME_NAME_COLUMN`, and `REALM_COLUMN` do not exist yet.

### Task 2: Implement the PyArrow Join Helper

**Files:**
- Modify: `model0/data_clean.py`

- [ ] **Step 1: Add imports and constants**

Add these imports after `import pandas as pd`:

```python
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
```

Add these constants after `FEATURE_COLUMNS`:

```python
ECOREGION_DIR = Path("sync/step9_tagged_ecoregion")
ECOREGION_FILE_PATTERN = "global_*.parquet"
ECO_NAME_COLUMN = "ECO_NAME"
BIOME_NAME_COLUMN = "BIOME_NAME"
REALM_COLUMN = "REALM"
ECOREGION_COLUMNS = (
    ECO_NAME_COLUMN,
    BIOME_NAME_COLUMN,
    REALM_COLUMN,
)
```

- [ ] **Step 2: Add the helper**

Add this function after `sparse_by_stratified_target()`:

```python
def join_ecoregion_columns(
    sampled_dataset: pd.DataFrame,
    *,
    ecoregion_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Join Step9 ecoregion metadata by ``id`` and keep matched sampled rows."""

    if ecoregion_dir is None:
        ecoregion_dir = ECOREGION_DIR

    ecoregion_path = Path(ecoregion_dir)
    ecoregion_files = sorted(ecoregion_path.glob(ECOREGION_FILE_PATTERN))
    if not ecoregion_files:
        raise FileNotFoundError(
            f"No {ECOREGION_FILE_PATTERN} files found in {ecoregion_path}"
        )

    if sampled_dataset.empty:
        return sampled_dataset.assign(
            **{column: pd.Series(dtype="string") for column in ECOREGION_COLUMNS}
        )

    target_ids = pd.Index(sampled_dataset.index.map(str), name=INDEX_COLUMN)
    target_id_values = target_ids.unique().tolist()
    id_filter = pc.field(INDEX_COLUMN).isin(pa.array(target_id_values, type=pa.string()))

    matched_frames: list[pd.DataFrame] = []
    seen_ids: set[str] = set()
    selected_columns = [INDEX_COLUMN, *ECOREGION_COLUMNS]

    for ecoregion_file in ecoregion_files:
        table = ds.dataset(ecoregion_file, format="parquet").to_table(
            columns=selected_columns,
            filter=id_filter,
        )
        if table.num_rows == 0:
            continue

        frame = table.to_pandas()
        frame[INDEX_COLUMN] = frame[INDEX_COLUMN].astype(str)
        frame = frame.loc[~frame[INDEX_COLUMN].isin(seen_ids)]
        if frame.empty:
            continue

        frame = frame.drop_duplicates(subset=[INDEX_COLUMN], keep="first")
        matched_frames.append(frame)
        seen_ids.update(frame[INDEX_COLUMN])

    if not matched_frames:
        return sampled_dataset.iloc[0:0].assign(
            **{column: pd.Series(dtype="string") for column in ECOREGION_COLUMNS}
        )

    ecoregion = pd.concat(matched_frames, ignore_index=True)
    ecoregion = ecoregion.set_index(INDEX_COLUMN)

    output = sampled_dataset.copy()
    output.index = output.index.map(str)
    output.index.name = sampled_dataset.index.name
    return output.join(ecoregion, how="inner")
```

- [ ] **Step 3: Call the helper from `data_clean()`**

Replace:

```python
    return sampled_dataset.drop(columns=[LABEL_COLUMN])
```

with:

```python
    sampled_dataset = join_ecoregion_columns(sampled_dataset)

    return sampled_dataset.drop(columns=[LABEL_COLUMN])
```

- [ ] **Step 4: Run tests**

Run:

```bash
conda run -n mapping pytest tests/test_data_clean.py -q
```

Expected: all `tests/test_data_clean.py` tests pass.

### Task 3: Refine and Verify

**Files:**
- Modify if needed: `model0/data_clean.py`
- Modify if needed: `tests/test_data_clean.py`

- [ ] **Step 1: Run Ruff**

Run:

```bash
conda run -n mapping ruff check model0/data_clean.py tests/test_data_clean.py
```

Expected: exit code 0.

- [ ] **Step 2: Run API/import contract tests**

Run:

```bash
conda run -n mapping pytest tests/test_data_clean.py tests/test_data_loader_api.py -q
```

Expected: all selected tests pass. If `tests/test_data_loader_api.py` fails because new exported constants are allowed by the existing import-boundary test, fix the import style without weakening the test's intent.

- [ ] **Step 3: Review Python changes**

Check:

- `data_clean()` public call interface is unchanged.
- Step9 parquet reads use PyArrow APIs, not pandas full-table reads.
- `.tmp/` cannot be scanned because only top-level `global_*.parquet` files are globbed.
- Missing ecoregion matches are removed by inner join.
- Duplicate ids keep the first sorted file's row.
- Existing unrelated working-tree changes are untouched.

- [ ] **Step 4: Commit implementation**

Stage only these files:

```bash
git add model0/data_clean.py tests/test_data_clean.py docs/superpowers/plans/2026-06-19-model0-ecoregion-join.md
git commit -m "Add model0 ecoregion join"
```

Do not stage unrelated files such as `experiments/实验记录汇总.md`.

## Plan Self-Review

Spec coverage:

- Always-on `data_clean()` enrichment is covered by Task 2 Step 3 and Task 1 Step 4.
- PyArrow-only Step9 reads are covered by Task 2 Step 1 and Step 2.
- Top-level `global_*.parquet` scanning and `.tmp/` exclusion are covered by Task 1 Step 3 and Task 2 Step 2.
- Inner join behavior and deletion of unmatched ids are covered by Task 1 Step 3.
- Duplicate id first-match behavior is covered by Task 1 Step 3 and Task 2 Step 2.
- Conda-based pytest and ruff verification are covered by Task 3.

Placeholder scan: no TBD/TODO placeholders remain.

Type consistency: constants, helper name, and test references match across tasks.
