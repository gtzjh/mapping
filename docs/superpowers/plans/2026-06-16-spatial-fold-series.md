# Spatial Fold Series Return Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Change `SpatialSplitter.group_folds()` to return an unnamed `pd.Series` while updating the scoped tests, demo, and utility package export.

**Architecture:** Keep the existing spatial fold assignment algorithm unchanged. Only change the final expansion return type from a one-column DataFrame to an unnamed Series, and make callers/tests name that Series when they need a column. Update `model0.utils` to lazily export `SpatialSplitter` instead of the removed `train_test_spatialsplit`, so Sampler-only imports do not eagerly load DuckDB.

**Tech Stack:** Python, pandas, pytest, Ruff, Pydantic validation already present in `model0/utils/spatialSplit.py`.

---

## Files

- Modify: `model0/utils/spatialSplit.py`
- Modify: `model0/utils/__init__.py`
- Modify: `tests/test_spatialSplit.py`
- Modify: `tests/test_spatialSplitter_demo.py`
- Do not modify: `model0/data_loader.py`

## Task 1: Drive Series Return Contract With Tests

**Files:**
- Modify: `tests/test_spatialSplit.py`
- Modify: `tests/test_spatialSplitter_demo.py`

- [ ] **Step 1: Update the lightweight return test first**

In `tests/test_spatialSplit.py`, update
`test_group_folds_returns_lightweight_assignment_dataframe()` so it expects a
Series:

```python
def test_group_folds_returns_lightweight_assignment_series() -> None:
    """Return only original row index and integer spatial fold assignments."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 2.2, 3.2],
            "lat": [1.2, 1.2, 1.2, 1.2],
            "label": ["a", "b", "a", "b"],
            "feature": [10, 11, 12, 13],
        },
        index=["row_0", "row_1", "row_2", "row_3"],
    )

    assignment = _group_folds(df, n_splits=2)

    assert isinstance(assignment, pd.Series)
    assert assignment.name is None
    assert assignment.index.tolist() == df.index.tolist()
    assert assignment.index.name is None
    assert set(assignment) == {0, 1}
    assert pd.api.types.is_integer_dtype(assignment)
```

- [ ] **Step 2: Update downstream test use sites to name the Series locally**

In `tests/test_spatialSplit.py`, replace old DataFrame indexing patterns:

```python
assignment["_spatial_fold"]
df.join(assignment)
```

with Series-safe patterns:

```python
assignment
df.assign(fold=assignment)
```

Use `fold` as the local test column name for groupby operations. For example:

```python
combined = df.assign(fold=assignment)
labels_by_fold = combined.groupby("fold")["label"].agg(set)
```

For tests that build small helper DataFrames, use:

```python
pd.DataFrame({"grid": grid_keys, "fold": assignment})
```

Keep all fold semantics assertions unchanged.

- [ ] **Step 3: Add package export and named-index tests**

In `tests/test_spatialSplit.py`, add package export assertions near
`test_public_api_exposes_spatial_splitter_only()`:

```python
def test_utils_package_lazily_exports_spatial_splitter() -> None:
    """Expose SpatialSplitter from model0.utils without the legacy function."""
    import model0.utils as utils

    assert "SpatialSplitter" in utils.__all__
    assert "train_test_spatialsplit" not in utils.__all__
    assert utils.SpatialSplitter is SpatialSplitter
    assert not hasattr(utils, "train_test_spatialsplit")
```

Also update `test_group_folds_returns_lightweight_assignment_series()` to use a
named index:

```python
df.index.name = "sample_id"
```

and assert:

```python
assert assignment.index.name == "sample_id"
```

- [ ] **Step 4: Update the demo test to name the Series explicitly**

In `tests/test_spatialSplitter_demo.py`, replace:

```python
train_df = train_df.join(fold_assignment)
train_df = train_df.assign(
    split=train_df["_spatial_fold"].map(lambda fold: f"fold_{fold}")
).drop(columns=["_spatial_fold"])
```

with:

```python
train_df = train_df.assign(spatial_fold=fold_assignment)
train_df = train_df.assign(
    split=train_df["spatial_fold"].map(lambda fold: f"fold_{fold}")
).drop(columns=["spatial_fold"])
```

- [ ] **Step 5: Run focused tests and confirm they fail for the expected reason**

Run:

```bash
conda run -n mapping pytest tests/test_spatialSplit.py::test_group_folds_returns_lightweight_assignment_series -q
```

Expected before implementation: fail because `group_folds()` still returns a
DataFrame, not a Series.

## Task 2: Implement Series Return And Public Utility Export

**Files:**
- Modify: `model0/utils/spatialSplit.py`
- Modify: `model0/utils/__init__.py`

- [ ] **Step 1: Change the fold expansion helper to return an unnamed Series**

In `model0/utils/spatialSplit.py`, update `_expand_fold_assignments()` so it
builds and returns a Series. The implementation should be equivalent to:

```python
def _expand_fold_assignments(data: Any, grid_folds: dict[str, int]) -> Any:
    """Expand grid-level fold IDs to a row-indexed fold assignment Series."""
    assignment = data[[_INTERNAL_ID_COL, _GROUP_COL]].copy()
    assignment["fold"] = assignment[_GROUP_COL].map(grid_folds)
    folds = pd.Series(
        assignment["fold"].to_numpy(dtype=np.int64),
        index=assignment[_INTERNAL_ID_COL],
        name=None,
    )
    return folds
```

If pandas index metadata causes lint or typing issues, preserve the same runtime
contract: original row IDs as index, integer values, and `name is None`.

- [ ] **Step 2: Remove the unused fixed public fold column constant**

In `model0/utils/spatialSplit.py`, remove:

```python
_PUBLIC_SPATIAL_FOLD_COL = "_spatial_fold"
```

Do not remove `_PUBLIC_GRID_ID_COL`; it is still used by `split(...,
keep_grid_id=True)`.

- [ ] **Step 3: Update docstrings**

In `model0/utils/spatialSplit.py`, change the `group_folds()` docstring to:

```python
"""Return row-indexed spatial fold assignments by reusable grids."""
```

Keep algorithm behavior unchanged.

- [ ] **Step 4: Update package public exports**

In `model0/utils/__init__.py`, replace the stale legacy export with a lazy
`SpatialSplitter` export:

```python
"""Public package interface for model0 utilities."""

from typing import Any

from .sampler import Sampler

__all__ = ["Sampler", "SpatialSplitter"]


def __getattr__(name: str) -> Any:
    if name == "SpatialSplitter":
        from .spatialSplit import SpatialSplitter

        return SpatialSplitter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
```

Remove all references to `train_test_spatialsplit`.

- [ ] **Step 5: Run the focused failing test again**

Run:

```bash
conda run -n mapping pytest tests/test_spatialSplit.py::test_group_folds_returns_lightweight_assignment_series -q
```

Expected after implementation: pass.

## Task 3: Update Remaining Scoped Tests And Verify

**Files:**
- Modify: `tests/test_spatialSplit.py`
- Modify: `tests/test_spatialSplitter_demo.py`
- Modify only if verification exposes a scoped issue: `model0/utils/spatialSplit.py`, `model0/utils/__init__.py`

- [ ] **Step 1: Run all scoped tests**

Run:

```bash
conda run -n mapping pytest tests/test_spatialSplit.py tests/test_spatialSplitter_demo.py -q
```

Expected: pass. If failures reference the old `_spatial_fold` DataFrame return
shape in these scoped tests, update the test to use the Series directly or name
it locally.

- [ ] **Step 2: Run Ruff on changed Python files**

Run:

```bash
conda run -n mapping ruff check model0/utils/spatialSplit.py model0/utils/__init__.py tests/test_spatialSplit.py tests/test_spatialSplitter_demo.py
```

Expected: pass.

- [ ] **Step 3: Inspect for out-of-scope edits**

Run:

```bash
git diff -- model0/utils/spatialSplit.py model0/utils/__init__.py tests/test_spatialSplit.py tests/test_spatialSplitter_demo.py
git diff -- model0/data_loader.py
```

Expected: scoped files contain the Series return and export changes;
`model0/data_loader.py` is not changed by this task.

## Self-Review

- Spec coverage: covers Series return contract, caller naming, scoped test/demo
  updates, `model0/utils/__init__.py`, and explicit `data_loader.py` exclusion.
- Placeholder scan: no placeholders or undefined implementation steps remain.
- Type consistency: the plan consistently names the returned object
  `assignment` or `fold_assignment` as a `pd.Series`.
