# Grid Negative Sampling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace final training negative-sample downsampling in `model0/data_loader.py` with grid-based sparsification using `Sampler.sparse_by_group()`.

**Architecture:** Keep `train_test_spatialsplit()` unchanged because it already exposes `keep_grid_id=True`. Only the second train/validation split keeps `grid_id`; then `data_loader` sparsifies final training negatives by `grid_id` and drops `grid_id` from returned model inputs.

**Tech Stack:** Python 3.12 style, pandas, pytest, existing `model0.utils.Sampler`, Conda environment `mapping`.

---

### Task 1: Add Grid-Based Negative Sampling Tests

**Files:**
- Create: `tests/test_data_loader.py`

- [ ] **Step 1: Create the failing tests**

Create `tests/test_data_loader.py` with:

```python
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL0_DIR = PROJECT_ROOT / "model0"
if str(MODEL0_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL0_DIR))

from data_loader import GRID_ID_COLUMN, LABEL_COLUMN, sparse_negatives_by_grid


def test_sparse_negatives_by_grid_keeps_targets_and_limits_background_per_grid() -> None:
    dataset = pd.DataFrame(
        {
            LABEL_COLUMN: [
                "target_species",
                "target_species",
                "background",
                "background",
                "background",
                "background",
                "background",
            ],
            GRID_ID_COLUMN: ["g1", "g1", "g1", "g1", "g1", "g2", "g2"],
            "value": [0, 1, 2, 3, 4, 5, 6],
        },
        index=[6, 5, 4, 3, 2, 1, 0],
    )

    sampled = sparse_negatives_by_grid(
        dataset,
        label_col=LABEL_COLUMN,
        target_taxon=("target_species",),
        group_id_col=GRID_ID_COLUMN,
        keep_records_per_group=2,
    )

    assert sampled.index.tolist() == sorted(sampled.index.tolist())
    assert set(sampled.loc[sampled[LABEL_COLUMN] == "target_species", "value"]) == {0, 1}
    background = sampled.loc[sampled[LABEL_COLUMN] == "background"]
    assert background.groupby(GRID_ID_COLUMN).size().to_dict() == {"g1": 2, "g2": 2}


def test_sparse_negatives_by_grid_returns_copy_when_groups_are_under_limit() -> None:
    dataset = pd.DataFrame(
        {
            LABEL_COLUMN: ["target_species", "background", "background"],
            GRID_ID_COLUMN: ["g1", "g1", "g2"],
            "value": [0, 1, 2],
        },
        index=[2, 0, 1],
    )

    sampled = sparse_negatives_by_grid(
        dataset,
        label_col=LABEL_COLUMN,
        target_taxon=("target_species",),
        group_id_col=GRID_ID_COLUMN,
        keep_records_per_group=1000,
    )

    assert sampled.index.tolist() == [0, 1, 2]
    assert sampled is not dataset
    sampled.loc[0, "value"] = 99
    assert dataset.loc[0, "value"] == 1
```

- [ ] **Step 2: Run tests to verify RED**

Run:

```bash
conda run -n mapping python -m pytest tests/test_data_loader.py -q
```

Expected: FAIL because `GRID_ID_COLUMN` and `sparse_negatives_by_grid` do not exist yet.

### Task 2: Implement Grid-Based Negative Sampling

**Files:**
- Modify: `model0/data_loader.py`
- Modify: `model0/main.py`
- Test: `tests/test_data_loader.py`

- [ ] **Step 1: Update `model0/data_loader.py` constants**

Add the public grid column constant near the input column constants:

```python
GRID_ID_COLUMN = "grid_id"
```

- [ ] **Step 2: Replace `subsample_negatives()` with `sparse_negatives_by_grid()`**

Replace the old function with:

```python
def sparse_negatives_by_grid(
    dataset: pd.DataFrame,
    *,
    label_col: str,
    target_taxon: tuple[str, ...],
    group_id_col: str,
    keep_records_per_group: int = 1000,
) -> pd.DataFrame:
    """对训练集负样本按空间网格进行稀疏化。"""

    target_mask = dataset[label_col].isin(target_taxon)
    target_records = dataset.loc[target_mask]
    negative_records = dataset.loc[~target_mask]

    # 正样本全部保留，只限制每个网格中的负样本数量。
    sampled_negatives = Sampler(dataset=negative_records).sparse_by_group(
        keep_records=keep_records_per_group,
        group_id_col=group_id_col,
    )

    return pd.concat([target_records, sampled_negatives]).sort_index().copy()
```

- [ ] **Step 3: Update `load_dataset()` signature and docstring**

Change:

```python
negative_sample_multiplier: int | float = 5,
```

to:

```python
negative_keep_records_per_grid: int = 1000,
```

Update the `Args` entry to:

```python
negative_keep_records_per_grid: 每个空间网格最多保留的负样本记录数，默认为 1000。
```

Remove stale `min_records` and `negative_sample_multiplier` docstring text.

- [ ] **Step 4: Keep grid IDs only in the second split**

In the second `train_test_spatialsplit()` call that creates `train_data, val_data`, add:

```python
keep_grid_id=True,
```

Do not add `keep_grid_id=True` to the earlier initial train/test split.

- [ ] **Step 5: Replace the train sampling call**

Change the training sampling block to:

```python
    # 对训练集负样本按空间网格稀疏化。
    train_data = sparse_negatives_by_grid(
        train_data,
        label_col=LABEL_COLUMN,
        target_taxon=target_taxon,
        group_id_col=GRID_ID_COLUMN,
        keep_records_per_group=negative_keep_records_per_grid,
    )
```

- [ ] **Step 6: Update the script entrypoint call in `data_loader.py`**

If the `__main__` block passes any old sampling argument, remove it. It may rely on the default `negative_keep_records_per_grid=1000`.

- [ ] **Step 7: Update `model0/main.py` configuration**

Replace:

```python
NEGATIVE_SAMPLE_MULTIPLIER = 10              # 负样本目标数 = 正类数 × 该倍数
```

with:

```python
NEGATIVE_KEEP_RECORDS_PER_GRID = 1000        # 每个空间网格最多保留的负样本记录数
```

Replace the `load_dataset()` argument:

```python
negative_sample_multiplier=NEGATIVE_SAMPLE_MULTIPLIER,
```

with:

```python
negative_keep_records_per_grid=NEGATIVE_KEEP_RECORDS_PER_GRID,
```

- [ ] **Step 8: Run focused GREEN tests**

Run:

```bash
conda run -n mapping python -m pytest tests/test_data_loader.py tests/test_sampler.py::test_sparse_by_group_limits_each_group_and_keeps_small_groups -q
```

Expected: PASS.

### Task 3: Final Verification

**Files:**
- Verify: `model0/data_loader.py`
- Verify: `model0/main.py`
- Verify: `tests/test_data_loader.py`

- [ ] **Step 1: Run focused mypy**

Run:

```bash
conda run -n mapping python -m mypy model0/data_loader.py model0/main.py tests/test_data_loader.py
```

Expected: exit code 0.

- [ ] **Step 2: Run focused Ruff**

Run:

```bash
conda run -n mapping python -m ruff check model0/data_loader.py model0/main.py tests/test_data_loader.py
```

Expected: exit code 0.

- [ ] **Step 3: Run py_compile**

Run:

```bash
conda run -n mapping python -m py_compile model0/data_loader.py model0/main.py tests/test_data_loader.py
```

Expected: exit code 0.

- [ ] **Step 4: Run focused pytest**

Run:

```bash
conda run -n mapping python -m pytest tests/test_data_loader.py tests/test_sampler.py tests/test_spatialSplit.py -q
```

Expected: PASS.

- [ ] **Step 5: Review final diff against spec**

Confirm these checklist items:

- `load_dataset()` no longer accepts or forwards `negative_sample_multiplier`.
- `model0/main.py` uses `NEGATIVE_KEEP_RECORDS_PER_GRID`.
- The first spatial split does not pass `keep_grid_id=True`.
- The second spatial split passes `keep_grid_id=True`.
- Only training negatives are passed to `Sampler.sparse_by_group()`.
- Returned model data still uses `FEATURE_COLUMNS + LABEL_COLUMN`, so `grid_id` is not returned.
