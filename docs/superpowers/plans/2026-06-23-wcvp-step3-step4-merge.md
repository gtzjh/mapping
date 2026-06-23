# WCVP Step3/Step4 Merge Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Merge `step3_combine.py` into `step4_fetch_from_GBIF.py` so GBIF verification builds its input in memory and no longer writes `WCVP_combined.csv`.

**Architecture:** Move the CSV loading, validation, deduplication, sorting, and `row_hash` generation behavior from `step3_combine.py` into focused helper functions in `step4_fetch_from_GBIF.py`. Keep GBIF lookup and append/resume behavior in the same module, but change `main()` so it builds the target DataFrame from the two classified CSV inputs instead of reading a cache file. Delete `step3_combine.py` after tests cover the migrated behavior.

**Tech Stack:** Python, pandas, pytest, pygbif, tenacity, repository Conda environment `mapping2` for Python checks.

---

## File Structure

- Create `tests/test_wcvp_gbif_merge.py`
  - Tests the migrated combine behavior in `step4_fetch_from_GBIF.py`.
  - Uses temporary CSV inputs and monkeypatched GBIF resolution to avoid network calls.
- Modify `datapreparation/step1_3_0_wcvp/step4_fetch_from_GBIF.py`
  - Add WCVP/GIFT classified input constants.
  - Remove `CACHE_PATH`.
  - Add combine/hash helpers from `step3_combine.py`.
  - Update `main()` to build the pending GBIF target DataFrame in memory.
  - Update the top Chinese module comment to match the new inputs and output.
- Delete `datapreparation/step1_3_0_wcvp/step3_combine.py`
  - The module is no longer a runnable preprocessing step.
- Do not modify `datapreparation/step1_3_combine_species.py`
  - It already consumes `selected_species_from_wcvp_and_GIFT.csv`.

---

### Task 1: Add Failing Tests For The Merged Behavior

**Files:**
- Create: `tests/test_wcvp_gbif_merge.py`

- [ ] **Step 1: Create tests for in-memory combine behavior and mocked GBIF resume**

Add this complete file:

```python
from pathlib import Path
import hashlib

import pandas as pd
import pytest

from datapreparation.step1_3_0_wcvp import step4_fetch_from_GBIF as gbif_step


BUSINESS_COLUMNS = ["family", "genus", "taxon_name", "WCVP_TRAIT", "GIFT_TRAIT"]


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def _expected_hash(row: pd.Series) -> str:
    payload = "|".join(
        f"{column}={'' if pd.isna(row.get(column)) else str(row.get(column))}"
        for column in BUSINESS_COLUMNS
    )
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=8).hexdigest()


def test_build_gbif_target_df_matches_previous_step3_shape_and_hashes(tmp_path: Path) -> None:
    wcvp_path = tmp_path / "classified_lifeform_from_wcvp.csv"
    gift_path = tmp_path / "classified_lifeform_from_GIFT.csv"

    _write_csv(
        wcvp_path,
        [
            {
                "family": " F2 ",
                "genus": " G2 ",
                "taxon_name": " G2 beta ",
                "lifeform_description": "Shrub",
            },
            {
                "family": "F1",
                "genus": "G1",
                "taxon_name": "G1 alpha",
                "lifeform_description": "Tree",
            },
        ],
    )
    _write_csv(
        gift_path,
        [
            {
                "family": "F2",
                "genus": "G2",
                "taxon_name": "G2 beta",
                "lifeform_description": "Herb from GIFT",
                "lifeform_category": "herb",
            },
            {
                "family": "F3",
                "genus": "G3",
                "taxon_name": "G3 gamma",
                "lifeform_description": "Herb from GIFT",
                "lifeform_category": "herb",
            },
        ],
    )

    result = gbif_step.build_gbif_target_df(wcvp_path, gift_path)

    assert result.index.name == "row_hash"
    assert result.columns.tolist() == BUSINESS_COLUMNS
    assert result[["family", "genus", "taxon_name"]].to_dict("records") == [
        {"family": "F1", "genus": "G1", "taxon_name": "G1 alpha"},
        {"family": "F2", "genus": "G2", "taxon_name": "G2 beta"},
        {"family": "F3", "genus": "G3", "taxon_name": "G3 gamma"},
    ]

    reset_result = result.reset_index()
    expected_hashes = [_expected_hash(row) for _, row in result.iterrows()]
    assert reset_result["row_hash"].tolist() == expected_hashes

    duplicate_row = result[result["taxon_name"] == "G2 beta"].iloc[0]
    assert duplicate_row["WCVP_TRAIT"] == "Shrub"
    assert pd.isna(duplicate_row["GIFT_TRAIT"])


def test_build_gbif_target_df_raises_for_missing_required_columns(tmp_path: Path) -> None:
    wcvp_path = tmp_path / "classified_lifeform_from_wcvp.csv"
    gift_path = tmp_path / "classified_lifeform_from_GIFT.csv"

    _write_csv(
        wcvp_path,
        [
            {
                "family": "F1",
                "genus": "G1",
                "taxon_name": "G1 alpha",
                "lifeform_description": "Tree",
            }
        ],
    )
    _write_csv(
        gift_path,
        [
            {
                "family": "F2",
                "genus": "G2",
                "taxon_name": "G2 beta",
                "lifeform_description": "Herb",
            }
        ],
    )

    with pytest.raises(KeyError, match="lifeform_category"):
        gbif_step.build_gbif_target_df(wcvp_path, gift_path)


def test_main_resumes_from_final_output_without_writing_combined_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "step1_3_0_wcvp"
    data_dir.mkdir()
    wcvp_path = data_dir / "classified_lifeform_from_wcvp.csv"
    gift_path = data_dir / "classified_lifeform_from_GIFT.csv"
    output_path = data_dir / "selected_species_from_wcvp_and_GIFT.csv"
    old_combined_path = data_dir / "WCVP_combined.csv"

    _write_csv(
        wcvp_path,
        [
            {
                "family": "F1",
                "genus": "G1",
                "taxon_name": "G1 alpha",
                "lifeform_description": "Tree",
            },
            {
                "family": "F2",
                "genus": "G2",
                "taxon_name": "G2 beta",
                "lifeform_description": "Shrub",
            },
        ],
    )
    _write_csv(
        gift_path,
        [
            {
                "family": "F3",
                "genus": "G3",
                "taxon_name": "G3 gamma",
                "lifeform_description": "Herb from GIFT",
                "lifeform_category": "herb",
            }
        ],
    )

    target_df = gbif_step.build_gbif_target_df(wcvp_path, gift_path)
    completed_hash = target_df[target_df["taxon_name"] == "G1 alpha"].index[0]
    completed_row = target_df.loc[completed_hash].to_dict()
    completed_row["row_hash"] = completed_hash
    completed_row["speciesKey"] = 101
    completed_row["gbif_status"] = "ACCEPTED"
    pd.DataFrame([completed_row]).to_csv(output_path, index=False)

    calls: list[str] = []

    def fake_resolve(species_name: str) -> tuple[int | None, str | None]:
        calls.append(species_name)
        return 1000 + len(calls), "ACCEPTED"

    monkeypatch.setattr(gbif_step, "CLASSIFIED_INPUT_PATH", wcvp_path)
    monkeypatch.setattr(gbif_step, "GIFT_CLASSIFIED_INPUT_PATH", gift_path)
    monkeypatch.setattr(gbif_step, "OUTPUT_PATH", output_path)
    monkeypatch.setattr(gbif_step, "MAX_WORKERS", 2)
    monkeypatch.setattr(gbif_step, "resolve_accepted_species_in_gbif", fake_resolve)

    gbif_step.main()

    output_df = pd.read_csv(output_path)
    assert output_df["taxon_name"].tolist()[0] == "G1 alpha"
    assert set(output_df["taxon_name"]) == {"G1 alpha", "G2 beta", "G3 gamma"}
    assert set(calls) == {"G2 beta", "G3 gamma"}
    assert not old_combined_path.exists()
```

- [ ] **Step 2: Run the new tests and confirm they fail before implementation**

Run:

```bash
conda run -n mapping2 pytest tests/test_wcvp_gbif_merge.py -q
```

Expected: tests fail because `step4_fetch_from_GBIF.py` does not yet define `build_gbif_target_df`.

- [ ] **Step 3: Commit the failing tests**

Run:

```bash
git add tests/test_wcvp_gbif_merge.py
git commit -m "test: capture wcvp gbif merge behavior"
```

Expected: commit succeeds with only `tests/test_wcvp_gbif_merge.py` staged.

---

### Task 2: Merge Step3 Combine Logic Into Step4

**Files:**
- Modify: `datapreparation/step1_3_0_wcvp/step4_fetch_from_GBIF.py`

- [ ] **Step 1: Update the top Chinese module comment**

Replace the existing top comment block with:

```python
# 用途：
#   直接合并 WCVP 与 GIFT 已分类生活型数据，并通过 GBIF 查询生成最终候选物种 CSV。
# 流程：
#   读取两份已分类 CSV 并校验列；合并后按 family/genus/taxon_name 去重；
#   在内存中生成 row_hash；读取已有输出以支持断点续传；
#   并发查询 GBIF accepted speciesKey；逐行追加明确应答结果。
# 参考文档：
#   datapreparation/step1_3_0_wcvp/README.md；
#   datapreparation/step1_3_0_wcvp/README_WCVP.xlsx。
# 输入目录与命名：
#   sync/step1_3_0_wcvp/classified_lifeform_from_wcvp.csv；
#   sync/step1_3_0_wcvp/classified_lifeform_from_GIFT.csv；
#   已有 sync/step1_3_0_wcvp/selected_species_from_wcvp_and_GIFT.csv 可选。
# 输出目录与命名：
#   sync/step1_3_0_wcvp/selected_species_from_wcvp_and_GIFT.csv。
# 需配置参数：
#   CLASSIFIED_INPUT_PATH、GIFT_CLASSIFIED_INPUT_PATH、OUTPUT_PATH、
#   MAX_WORKERS、_GBIF_RETRY_KWARGS。
# 重要说明：
#   不再写出 WCVP_combined.csv；row_hash 仍基于业务字段生成，供断点续传识别已处理记录；
#   gbif_status 为 None 的网络失败记录不写入，后续运行会继续重试。
```

Expected: the comment no longer says `WCVP_combined.csv` is an input.

- [ ] **Step 2: Add the hash import and replace cache constants**

Change imports and constants so this section contains:

```python
from pathlib import Path
import hashlib
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any
```

and:

```python
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "sync" / "step1_3_0_wcvp"
CLASSIFIED_INPUT_PATH = DATA_DIR / "classified_lifeform_from_wcvp.csv"
GIFT_CLASSIFIED_INPUT_PATH = DATA_DIR / "classified_lifeform_from_GIFT.csv"
OUTPUT_PATH = DATA_DIR / "selected_species_from_wcvp_and_GIFT.csv"
CSV_LOCK = threading.Lock()
```

Expected: `CACHE_PATH = DATA_DIR / "WCVP_combined.csv"` is removed.

- [ ] **Step 3: Add combine and hash helper functions before GBIF retry helpers**

Insert these functions after `MAX_WORKERS = 100` and before `_GBIF_RETRY_KWARGS`:

```python
def _load_and_validate_csv(
    path: Path,
    required_columns: set[str],
    select_columns: list[str],
    rename_map: dict[str, str],
) -> pd.DataFrame:
    """读取 CSV，校验必要列，选取子集并重命名。"""
    df = pd.read_csv(path, encoding="utf-8")
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise KeyError(f"缺少必要列: {sorted(missing_columns)}，文件: {path}")
    return df.loc[:, select_columns].copy().rename(columns=rename_map)


def load_wcvp_classified_part(path: Path) -> pd.DataFrame:
    """读取 step1 输出。"""
    return _load_and_validate_csv(
        path,
        required_columns={"family", "genus", "taxon_name", "lifeform_description"},
        select_columns=["family", "genus", "taxon_name", "lifeform_description"],
        rename_map={"lifeform_description": "WCVP_TRAIT"},
    )


def load_gift_classified_part(path: Path) -> pd.DataFrame:
    """读取 step2 输出。"""
    return _load_and_validate_csv(
        path,
        required_columns={
            "family",
            "genus",
            "taxon_name",
            "lifeform_description",
            "lifeform_category",
        },
        select_columns=[
            "family",
            "genus",
            "taxon_name",
            "lifeform_description",
            "lifeform_category",
        ],
        rename_map={
            "lifeform_description": "WCVP_TRAIT",
            "lifeform_category": "GIFT_TRAIT",
        },
    )


def build_final_target_list(
    wcvp_df: pd.DataFrame, gift_df: pd.DataFrame
) -> pd.DataFrame:
    """合并两部分并按物种唯一键去重。"""
    merged_df = pd.concat([wcvp_df, gift_df], ignore_index=True)
    merged_df.dropna(subset=["family", "genus", "taxon_name"], inplace=True)

    merged_df["family"] = merged_df["family"].astype(str).str.strip()
    merged_df["genus"] = merged_df["genus"].astype(str).str.strip()
    merged_df["taxon_name"] = merged_df["taxon_name"].astype(str).str.strip()

    final_df = merged_df.drop_duplicates(
        subset=["family", "genus", "taxon_name"], keep="first"
    ).copy()
    final_df.sort_values(by=["family", "genus", "taxon_name"], inplace=True)
    return final_df


def _generate_hash(row: pd.Series, columns: list[str]) -> str:
    """基于行内全部业务字段生成短哈希编码。"""
    payload = "|".join(
        f"{col}={'' if pd.isna(row.get(col)) else str(row.get(col))}"
        for col in columns
    )
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=8).hexdigest()


def build_hash_index(df: pd.DataFrame) -> pd.DataFrame:
    """为数据生成 row_hash 列，并将其设置为索引。"""
    indexed_df = df.copy()
    source_columns = list(indexed_df.columns)
    indexed_df["row_hash"] = indexed_df.apply(
        lambda row: _generate_hash(row, source_columns), axis=1
    )
    indexed_df.set_index("row_hash", inplace=True, drop=True)
    return indexed_df


def build_gbif_target_df(wcvp_path: Path, gift_path: Path) -> pd.DataFrame:
    """读取两份已分类输入，并生成带 row_hash 索引的 GBIF 查询目标。"""
    if not wcvp_path.exists():
        raise FileNotFoundError(f"未找到输入文件: {wcvp_path}")
    if not gift_path.exists():
        raise FileNotFoundError(f"未找到输入文件: {gift_path}")

    wcvp_classified_part = load_wcvp_classified_part(wcvp_path)
    gift_classified_part = load_gift_classified_part(gift_path)
    final_species_df = build_final_target_list(
        wcvp_classified_part, gift_classified_part
    )
    final_species_df = build_hash_index(final_species_df)

    LOGGER.info("wcvp_classified_part rows: %s", len(wcvp_classified_part))
    LOGGER.info("gift_classified_part rows: %s", len(gift_classified_part))
    LOGGER.info("final_species_df rows: %s", len(final_species_df))
    return final_species_df
```

Expected: these functions are local to `step4_fetch_from_GBIF.py`; the file does not import `step3_combine.py`.

- [ ] **Step 4: Update `main()` to build targets from classified inputs**

Replace the start of `main()`:

```python
    if not CACHE_PATH.exists():
        raise FileNotFoundError(f"未找到输入缓存文件: {CACHE_PATH}")

    df = pd.read_csv(CACHE_PATH, index_col="row_hash")
```

with:

```python
    df = build_gbif_target_df(CLASSIFIED_INPUT_PATH, GIFT_CLASSIFIED_INPUT_PATH)
```

Expected: `main()` still computes `completed`, `pending_df`, `total`, `completed_count`, and `pending_count` exactly as before after `df` is created.

- [ ] **Step 5: Run the focused tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_wcvp_gbif_merge.py -q
```

Expected: all tests pass.

- [ ] **Step 6: Run syntax check for the modified module**

Run:

```bash
conda run -n mapping2 python -m py_compile datapreparation/step1_3_0_wcvp/step4_fetch_from_GBIF.py
```

Expected: command exits with status 0.

- [ ] **Step 7: Commit the merged implementation**

Run:

```bash
git add datapreparation/step1_3_0_wcvp/step4_fetch_from_GBIF.py
git commit -m "refactor: build wcvp gbif targets in memory"
```

Expected: commit succeeds with only `step4_fetch_from_GBIF.py` staged.

---

### Task 3: Remove The Old Step3 Module

**Files:**
- Delete: `datapreparation/step1_3_0_wcvp/step3_combine.py`

- [ ] **Step 1: Confirm no runtime imports depend on `step3_combine.py`**

Run:

```bash
rg -n "step3_combine|WCVP_combined|CACHE_PATH" datapreparation tests -S
```

Expected output may include `datapreparation/step1_3_0_wcvp/step3_combine.py` before deletion. It must not show an import of `step3_combine` from any runtime module or test.

- [ ] **Step 2: Delete the old step3 script**

Run:

```bash
git rm datapreparation/step1_3_0_wcvp/step3_combine.py
```

Expected: command exits with status 0.

- [ ] **Step 3: Re-run the dependency search**

Run:

```bash
rg -n "step3_combine|WCVP_combined|CACHE_PATH" datapreparation tests -S
```

Expected: no matches in `datapreparation` or `tests`. Historical matches under `docs/superpowers/` are allowed because they document prior plans and are outside runtime code.

- [ ] **Step 4: Run focused tests after deletion**

Run:

```bash
conda run -n mapping2 pytest tests/test_wcvp_gbif_merge.py -q
```

Expected: all tests pass.

- [ ] **Step 5: Commit the deletion**

Run:

```bash
git add datapreparation/step1_3_0_wcvp/step3_combine.py
git commit -m "refactor: remove wcvp combined cache step"
```

Expected: commit succeeds and records deletion of `step3_combine.py`.

---

### Task 4: Final Verification

**Files:**
- Verify: `datapreparation/step1_3_0_wcvp/step4_fetch_from_GBIF.py`
- Verify: `tests/test_wcvp_gbif_merge.py`

- [ ] **Step 1: Run the focused pytest suite**

Run:

```bash
conda run -n mapping2 pytest tests/test_wcvp_gbif_merge.py -q
```

Expected: all tests pass.

- [ ] **Step 2: Run Python syntax verification**

Run:

```bash
conda run -n mapping2 python -m py_compile datapreparation/step1_3_0_wcvp/step4_fetch_from_GBIF.py
```

Expected: command exits with status 0.

- [ ] **Step 3: Run Ruff on changed Python files**

Run:

```bash
conda run -n mapping2 python -m ruff check \
  datapreparation/step1_3_0_wcvp/step4_fetch_from_GBIF.py \
  tests/test_wcvp_gbif_merge.py
```

Expected: command exits with status 0.

- [ ] **Step 4: Confirm the intermediate cache is no longer produced by code**

Run:

```bash
rg -n "WCVP_combined|CACHE_PATH|step3_combine" datapreparation tests -S
```

Expected: no matches in `datapreparation` or `tests`.

- [ ] **Step 5: Inspect final git status**

Run:

```bash
git status --short
```

Expected: only intentional changes from this plan remain. Do not stage or revert unrelated user changes.

---

## Execution Notes

- Do not run the real GBIF workflow during normal verification.
- If the user later asks for a real execution check, run the merged script explicitly with:

```bash
conda run -n mapping2 python datapreparation/step1_3_0_wcvp/step4_fetch_from_GBIF.py
```

- The old `sync/step1_3_0_wcvp/WCVP_combined.csv` data file may still exist on disk from previous runs. This implementation stops producing and reading it; deleting historical data files should be a separate user-approved cleanup.
