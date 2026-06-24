# WCVP-Only Candidate Species Lifeform Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate `sync/step1_3_combine_species/candidate_species.parquet` from WCVP/GIFT only and add a standardized `lifeform` column with values limited to `tree`, `shrub`, and `herb`.

**Architecture:** Keep the change inside `datapreparation/step1_3_combine_species.py`. Add small pure helpers for lifeform normalization and derivation, update the WCVP loader to read `WCVP_TRAIT`/`GIFT_TRAIT`, and disable the Pollination merge path while preserving its code as commented historical context.

**Tech Stack:** Python, pandas, pytest, Ruff, Conda environment `mapping2`.

---

## File Structure

- Modify `datapreparation/step1_3_combine_species.py`
  - Update the top Chinese module comment.
  - Add constants for allowed lifeform values and input columns.
  - Add pure helper functions:
    - `normalize_lifeform_value(value: object) -> str | None`
    - `derive_lifeform(row: pd.Series) -> str | None`
  - Update `load_wcvp_data()` to output `family`, `genus`, `species`, `speciesKey`, and `lifeform`.
  - Disable active Pollination reading and merging in `main()` while leaving Pollination code in the file as commented/disabled context.
- Create `tests/test_step1_3_combine_species.py`
  - Unit-test lifeform mapping.
  - Unit-test WCVP/GIFT filtering and output schema.
  - Unit-test `main()` writes a WCVP-only parquet and does not require Pollination input.

## Task 1: Add Failing Tests For Lifeform Mapping And WCVP-Only Output

**Files:**

- Create: `tests/test_step1_3_combine_species.py`
- Test target: `datapreparation/step1_3_combine_species.py`

- [ ] **Step 1: Create the test file**

Create `tests/test_step1_3_combine_species.py` with this content:

```python
from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datapreparation import step1_3_combine_species as combine_step  # noqa: E402


def _write_wcvp_csv(path: Path, rows: list[dict[str, object]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def test_normalize_lifeform_value_maps_descriptions_to_three_classes() -> None:
    cases = {
        "Tree": "tree",
        " evergreen TREE ": "tree",
        "Shrub": "shrub",
        "Subshrub": "shrub",
        "Herb": "herb",
        "Herbaceous perennial": "herb",
        "grass": "herb",
        "Bamboo": "herb",
        "annual": "herb",
        "biennial": "herb",
        "geophyte": "herb",
        "helophyte": "herb",
        "hydrophyte": "herb",
        "hydroannual": "herb",
        "hydroperennial": "herb",
        "hydrogeophyte": "herb",
        "liana": None,
        "": None,
        None: None,
    }

    for raw_value, expected in cases.items():
        assert combine_step.normalize_lifeform_value(raw_value) == expected


def test_derive_lifeform_prefers_gift_trait_over_wcvp_trait() -> None:
    row = pd.Series({"WCVP_TRAIT": "Tree", "GIFT_TRAIT": "herb"})

    assert combine_step.derive_lifeform(row) == "herb"


def test_load_wcvp_data_filters_and_adds_lifeform(tmp_path: Path) -> None:
    wcvp_path = tmp_path / "selected_species_from_wcvp_and_GIFT.csv"
    _write_wcvp_csv(
        wcvp_path,
        [
            {
                "family": "F1",
                "genus": "G1",
                "taxon_name": "G1 alpha",
                "speciesKey": 101,
                "gbif_status": "ACCEPTED",
                "WCVP_TRAIT": "Tree",
                "GIFT_TRAIT": "",
            },
            {
                "family": "F2",
                "genus": "G2",
                "taxon_name": "G2 beta",
                "speciesKey": 102,
                "gbif_status": "ACCEPTED",
                "WCVP_TRAIT": "Tree",
                "GIFT_TRAIT": "shrub",
            },
            {
                "family": "F3",
                "genus": "G3",
                "taxon_name": "G3 gamma",
                "speciesKey": 103,
                "gbif_status": "ACCEPTED",
                "WCVP_TRAIT": "Herbaceous perennial",
                "GIFT_TRAIT": "",
            },
            {
                "family": "F4",
                "genus": "G4",
                "taxon_name": "G4 delta",
                "speciesKey": 104,
                "gbif_status": "SYNONYM",
                "WCVP_TRAIT": "Tree",
                "GIFT_TRAIT": "",
            },
            {
                "family": "F5",
                "genus": "G5",
                "taxon_name": "G5 epsilon",
                "speciesKey": "",
                "gbif_status": "ACCEPTED",
                "WCVP_TRAIT": "Shrub",
                "GIFT_TRAIT": "",
            },
            {
                "family": "F6",
                "genus": "G6",
                "taxon_name": "G6 zeta",
                "speciesKey": 106,
                "gbif_status": "ACCEPTED",
                "WCVP_TRAIT": "Liana",
                "GIFT_TRAIT": "",
            },
        ],
    )

    result = combine_step.load_wcvp_data(wcvp_path)

    assert result.columns.tolist() == combine_step.OUTPUT_COLUMNS
    assert result.to_dict("records") == [
        {
            "family": "F1",
            "genus": "G1",
            "species": "G1 alpha",
            "speciesKey": 101,
            "lifeform": "tree",
        },
        {
            "family": "F2",
            "genus": "G2",
            "species": "G2 beta",
            "speciesKey": 102,
            "lifeform": "shrub",
        },
        {
            "family": "F3",
            "genus": "G3",
            "species": "G3 gamma",
            "speciesKey": 103,
            "lifeform": "herb",
        },
    ]
    assert set(result["lifeform"]) == {"tree", "shrub", "herb"}


def test_main_writes_wcvp_only_candidate_parquet(
    tmp_path: Path, monkeypatch
) -> None:
    wcvp_path = tmp_path / "selected_species_from_wcvp_and_GIFT.csv"
    poll_path = tmp_path / "missing_expand_species.parquet"
    output_dir = tmp_path / "step1_3_combine_species"
    output = output_dir / "candidate_species.parquet"

    _write_wcvp_csv(
        wcvp_path,
        [
            {
                "family": "F1",
                "genus": "G1",
                "taxon_name": "G1 alpha",
                "speciesKey": 101,
                "gbif_status": "ACCEPTED",
                "WCVP_TRAIT": "Tree",
                "GIFT_TRAIT": "",
            }
        ],
    )

    monkeypatch.setattr(combine_step, "WCVP_INPUT", wcvp_path)
    monkeypatch.setattr(combine_step, "POLL_INPUT", poll_path)
    monkeypatch.setattr(combine_step, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(combine_step, "OUTPUT", output)

    combine_step.main()

    output_df = pd.read_parquet(output)
    assert output_df.to_dict("records") == [
        {
            "family": "F1",
            "genus": "G1",
            "species": "G1 alpha",
            "speciesKey": 101,
            "lifeform": "tree",
        }
    ]
```

- [ ] **Step 2: Run the focused tests and confirm they fail**

Run:

```bash
conda run -n mapping2 pytest tests/test_step1_3_combine_species.py -q
```

Expected: FAIL because `normalize_lifeform_value` and `derive_lifeform` do not exist yet, and `OUTPUT_COLUMNS` does not include `lifeform`.

- [ ] **Step 3: Commit the failing tests**

Run:

```bash
git add tests/test_step1_3_combine_species.py
git commit -m "test: cover wcvp-only candidate lifeform output"
```

Expected: commit succeeds and contains only the new test file.

## Task 2: Implement WCVP/GIFT Lifeform Mapping And Disable Pollination Input

**Files:**

- Modify: `datapreparation/step1_3_combine_species.py`
- Test: `tests/test_step1_3_combine_species.py`

- [ ] **Step 1: Update module documentation and constants**

In `datapreparation/step1_3_combine_species.py`, replace the top module docstring with:

```python
"""
用途：
  从 WCVP/GIFT 已验证物种清单生成带生活型的候选物种表。
流程：
  1. 读取 sync/step1_3_0_wcvp/selected_species_from_wcvp_and_GIFT.csv。
  2. 仅保留 gbif_status == ACCEPTED 且 speciesKey 非空的记录。
  3. 优先用 GIFT_TRAIT、其次用 WCVP_TRAIT 映射 lifeform。
  4. 仅输出 lifeform 为 tree、shrub、herb 的记录。
  5. 写出 sync/step1_3_combine_species/candidate_species.parquet。
参考文档：
  WCVP/GIFT 预处理输出字段；GBIF speciesKey 字段约定。
输入目录与命名：
  sync/step1_3_0_wcvp/selected_species_from_wcvp_and_GIFT.csv。
输出目录与命名：
  sync/step1_3_combine_species/candidate_species.parquet；
  日志写入 sync/step1_3_combine_species/step1_3_combine_species.log。
需配置参数：
  WCVP_INPUT、OUTPUT、OUTPUT_COLUMNS、LIFEFORM_KEYWORDS。
重要说明：
  Pollination 扩展物种清单暂不参与候选表生成，因为该来源没有生活型字段；
  读取 WCVP CSV 时 keep_default_na=False，避免把合法字符串代码误当缺失。
"""
```

Replace:

```python
OUTPUT_COLUMNS = ["family", "genus", "species", "speciesKey"]
```

with:

```python
OUTPUT_COLUMNS = ["family", "genus", "species", "speciesKey", "lifeform"]
WCVP_INPUT_COLUMNS = [
    "family",
    "genus",
    "taxon_name",
    "speciesKey",
    "gbif_status",
    "WCVP_TRAIT",
    "GIFT_TRAIT",
]
LIFEFORM_KEYWORDS = {
    "tree": ("tree",),
    "shrub": ("shrub", "subshrub"),
    "herb": (
        "herb",
        "herbaceous",
        "grass",
        "bamboo",
        "annual",
        "biennial",
        "perennial",
        "geophyte",
        "helophyte",
        "hydrophyte",
        "hydroannual",
        "hydroperennial",
        "hydrogeophyte",
    ),
}
```

- [ ] **Step 2: Add pure lifeform helper functions**

Add these functions above `load_wcvp_data()`:

```python
def normalize_lifeform_value(value: object) -> str | None:
    """Map a WCVP/GIFT lifeform value to tree, shrub, or herb."""
    if pd.isna(value):
        return None

    normalized_value = str(value).strip().lower()
    if not normalized_value:
        return None

    for lifeform, keywords in LIFEFORM_KEYWORDS.items():
        if any(keyword in normalized_value for keyword in keywords):
            return lifeform
    return None


def derive_lifeform(row: pd.Series) -> str | None:
    """Derive standardized lifeform, preferring GIFT over WCVP."""
    gift_lifeform = normalize_lifeform_value(row.get("GIFT_TRAIT"))
    if gift_lifeform is not None:
        return gift_lifeform
    return normalize_lifeform_value(row.get("WCVP_TRAIT"))
```

- [ ] **Step 3: Update `load_wcvp_data()`**

Replace the existing `load_wcvp_data()` implementation with:

```python
def load_wcvp_data(wcvp_path: Path) -> pd.DataFrame:
    """Load, filter, and annotate WCVP/GIFT data."""
    logging.info("Loading WCVP/GIFT data from: %s", wcvp_path)
    wcvp_df = pd.read_csv(
        wcvp_path,
        usecols=WCVP_INPUT_COLUMNS,
        dtype={
            "family": str,
            "genus": str,
            "taxon_name": str,
            "speciesKey": str,
            "gbif_status": str,
            "WCVP_TRAIT": str,
            "GIFT_TRAIT": str,
        },
        keep_default_na=False,
    )

    wcvp_before = len(wcvp_df)
    wcvp_df = wcvp_df[wcvp_df["gbif_status"] == "ACCEPTED"]
    filtered_status = wcvp_before - len(wcvp_df)
    logging.info(
        "Filtered WCVP/GIFT by gbif_status == ACCEPTED: removed %s rows",
        filtered_status,
    )

    wcvp_df["speciesKey"] = pd.to_numeric(wcvp_df["speciesKey"], errors="coerce").astype("Int64")

    wcvp_before = len(wcvp_df)
    wcvp_df = wcvp_df.dropna(subset=["speciesKey"])
    filtered_null = wcvp_before - len(wcvp_df)
    logging.info(
        "Dropped WCVP/GIFT rows with null speciesKey: removed %s rows",
        filtered_null,
    )

    wcvp_df["lifeform"] = wcvp_df.apply(derive_lifeform, axis=1)
    wcvp_before = len(wcvp_df)
    wcvp_df = wcvp_df.dropna(subset=["lifeform"])
    filtered_lifeform = wcvp_before - len(wcvp_df)
    logging.info(
        "Dropped WCVP/GIFT rows with unmapped lifeform: removed %s rows",
        filtered_lifeform,
    )

    wcvp_df = wcvp_df.rename(columns={"taxon_name": "species"})
    wcvp_df = wcvp_df[OUTPUT_COLUMNS]

    logging.info("WCVP/GIFT final count: %s rows", len(wcvp_df))
    return wcvp_df
```

- [ ] **Step 4: Disable active Pollination execution while preserving code**

Keep `POLL_INPUT`, `load_pollination_data()`, and `merge_and_deduplicate()` in the file, but make the active `main()` no longer check, read, or merge Pollination data.

Replace the body of `main()` with:

```python
def main() -> None:
    """Main entry point."""
    if not WCVP_INPUT.exists():
        logging.error("WCVP/GIFT input file not found: %s", WCVP_INPUT)
        sys.exit(1)

    start_time = time.monotonic()
    try:
        wcvp_df = load_wcvp_data(WCVP_INPUT)

        # Pollination source is intentionally disabled because it does not
        # provide lifeform labels required by this candidate table.
        # if not POLL_INPUT.exists():
        #     logging.error("Pollination input file not found: %s", POLL_INPUT)
        #     sys.exit(1)
        # poll_df = load_pollination_data(POLL_INPUT)
        # combined_df = merge_and_deduplicate(wcvp_df, poll_df)

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        wcvp_df[OUTPUT_COLUMNS].to_parquet(OUTPUT, index=False)
        logging.info("✓ Candidate species written to: %s", OUTPUT)
        logging.info("Total rows in output: %s", len(wcvp_df))

        elapsed_time = time.monotonic() - start_time
        logging.info("Total execution time: %.2f seconds", elapsed_time)
    except Exception as exc:
        logging.error("Unexpected error: %s", exc, exc_info=True)
        sys.exit(1)
```

- [ ] **Step 5: Run focused tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_step1_3_combine_species.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit implementation**

Run:

```bash
git add datapreparation/step1_3_combine_species.py tests/test_step1_3_combine_species.py
git commit -m "feat: generate wcvp-only candidate species lifeform"
```

Expected: commit succeeds with the script update and tests.

## Task 3: Run Static Checks And Data-Shape Verification

**Files:**

- Verify: `datapreparation/step1_3_combine_species.py`
- Verify: `tests/test_step1_3_combine_species.py`
- Optional runtime output: `sync/step1_3_combine_species/candidate_species.parquet`

- [ ] **Step 1: Compile the changed script**

Run:

```bash
conda run -n mapping2 python -m py_compile datapreparation/step1_3_combine_species.py
```

Expected: command exits with status 0 and no syntax errors.

- [ ] **Step 2: Run Ruff on changed Python files**

Run:

```bash
conda run -n mapping2 python -m ruff check datapreparation/step1_3_combine_species.py tests/test_step1_3_combine_species.py
```

Expected: PASS with no lint errors.

- [ ] **Step 3: Run focused pytest again**

Run:

```bash
conda run -n mapping2 pytest tests/test_step1_3_combine_species.py -q
```

Expected: PASS.

- [ ] **Step 4: Run related WCVP/GBIF tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_wcvp_gbif_merge.py tests/test_step1_3_combine_species.py -q
```

Expected: PASS. This confirms the upstream WCVP/GIFT output contract still matches the new combine-step expectations.

- [ ] **Step 5: Run the script against local data if input exists**

Run:

```bash
test -f sync/step1_3_0_wcvp/selected_species_from_wcvp_and_GIFT.csv && conda run -n mapping2 python datapreparation/step1_3_combine_species.py
```

Expected if input exists: command exits with status 0 and writes `sync/step1_3_combine_species/candidate_species.parquet`.

Expected if input does not exist: shell exits with status 1 from `test -f`; record that runtime generation was skipped because the WCVP/GIFT input file is absent.

- [ ] **Step 6: Inspect output schema and lifeform values if runtime generation ran**

Run:

```bash
conda run -n mapping2 python - <<'PY'
import pandas as pd

path = "sync/step1_3_combine_species/candidate_species.parquet"
df = pd.read_parquet(path)
print(df.columns.tolist())
print(sorted(df["lifeform"].dropna().unique().tolist()))
print(len(df))
assert df.columns.tolist() == ["family", "genus", "species", "speciesKey", "lifeform"]
assert set(df["lifeform"].dropna().unique()) <= {"tree", "shrub", "herb"}
assert df["lifeform"].notna().all()
PY
```

Expected: columns are exactly `["family", "genus", "species", "speciesKey", "lifeform"]`; unique lifeform values are a subset of `tree`, `shrub`, `herb`; all rows have non-missing `lifeform`.

- [ ] **Step 7: Commit verification notes if runtime output is intentionally versioned**

If `sync/step1_3_combine_species/candidate_species.parquet` is tracked and was changed intentionally, run:

```bash
git status --short sync/step1_3_combine_species/candidate_species.parquet
git add sync/step1_3_combine_species/candidate_species.parquet
git commit -m "data: refresh wcvp-only candidate species"
```

Expected: commit only if the parquet file is tracked or the project intentionally stores this generated artifact. If it is untracked or too large to version, do not add it; report the generated local path instead.

## Task 4: Final Review And Handoff

**Files:**

- Review: `datapreparation/step1_3_combine_species.py`
- Review: `tests/test_step1_3_combine_species.py`
- Review: `docs/superpowers/specs/2026-06-24-wcvp-only-candidate-lifeform-design.md`

- [ ] **Step 1: Confirm no unrelated user changes were touched**

Run:

```bash
git status --short
```

Expected: only intentional files from this plan are modified, plus any pre-existing unrelated user changes such as `experiments/实验记录汇总.md`.

- [ ] **Step 2: Review the final diff**

Run:

```bash
git diff --stat HEAD~2..HEAD
git diff HEAD~2..HEAD -- datapreparation/step1_3_combine_species.py tests/test_step1_3_combine_species.py
```

Expected: diff shows the WCVP-only combine-step update and the focused tests. No downstream modules are changed.

- [ ] **Step 3: Prepare final summary**

Final response should include:

- `candidate_species.parquet` now comes only from WCVP/GIFT.
- `lifeform` is standardized to `tree`, `shrub`, or `herb`.
- Pollination code is preserved but disabled in the active path.
- Verification commands run and their results.
- Note whether the local parquet file was regenerated.
- `Python review: done`.
