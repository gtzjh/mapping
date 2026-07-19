# Spatial Split Native Validation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove Pydantic configuration models from the spatial splitter while preserving its public API and validation coverage with native exceptions.

**Architecture:** `SpatialSplitter` retains normalized reusable grid and region state. Native helper functions validate public constructor and method inputs. Private helpers receive primitive per-call values or the owning `SpatialSplitter` instance instead of a configuration model.

**Tech Stack:** Python 3.12, pandas, NumPy, DuckDB, scikit-learn, pytest, Ruff.

## Global Constraints

- Do not use Pydantic or `dataclass` in `model0/utils/spatialSplit.py`.
- Raise `TypeError` for invalid input types and `ValueError` for invalid values and DataFrame contracts.
- Preserve the public signatures of `SpatialSplitter`, `split`, and `assign_folds`.
- Run Python checks with `conda run -n mapping2`.
- Do not remove Pydantic from `environment.yml`; other project tests use it.

---

### Task 1: Lock Native Exception Contract In Tests

**Files:**
- Modify: `tests/test_spatialSplit.py:1-16, 478-780, 819-847, 1171-1200, 1410-1450, 1540-1570`

**Interfaces:**
- Consumes: Existing public `SpatialSplitter` constructor, `split`, and `assign_folds` APIs.
- Produces: Tests that require `TypeError` and `ValueError` instead of `pydantic.ValidationError`, and no direct construction of private configuration models.

- [ ] **Step 1: Write the failing native-exception tests**

Remove `from pydantic import ValidationError`. Replace each `pytest.raises(ValidationError, ...)` with the native exception implied by its invalid input. Use parameterized exception types for type-versus-value distinctions:

```python
@pytest.mark.parametrize(
    ("test_size", "exception_type"),
    [
        (0, ValueError),
        (-1, ValueError),
        (1.0, ValueError),
        (0.0, ValueError),
        (math.nan, ValueError),
        (math.inf, ValueError),
        (-math.inf, ValueError),
        ("0.2", TypeError),
        (True, TypeError),
    ],
)
def test_rejects_invalid_test_size(
    many_grid_df: pd.DataFrame,
    test_size: object,
    exception_type: type[Exception],
) -> None:
    with pytest.raises(exception_type, match="test_size"):
        _split(many_grid_df, test_size=test_size)
```

Apply the same distinction to `n_splits`, `grid_size`, `buffer_distance`, and `crs`. Use `TypeError` for non-DataFrame input; use `ValueError` for missing columns, blank names, region pairing, coordinate and DataFrame contracts. Replace `_fold_config` with a helper returning `(splitter, prepared_data)`, and call private helpers through their new direct parameter interfaces.

- [ ] **Step 2: Run the focused tests to verify failure**

Run:

```bash
conda run -n mapping2 python -m pytest tests/test_spatialSplit.py -q
```

Expected: FAIL because Pydantic still raises `ValidationError` and private helper calls still expect removed configuration-model APIs.

- [ ] **Step 3: Commit the test contract**

```bash
git add tests/test_spatialSplit.py
git commit -m "test: require native spatial split validation"
```

### Task 2: Replace Configuration Models With Native Validation

**Files:**
- Modify: `model0/utils/spatialSplit.py:3-330, 340-1240`
- Test: `tests/test_spatialSplit.py`

**Interfaces:**
- Consumes: The native-exception contract from Task 1.
- Produces: `SpatialSplitter` public methods with unchanged signatures; native validation helpers; private helper signatures that no longer consume `_SpatialSplitterConfig`, `_SpatialSplitConfig`, or `_SpatialFoldConfig`.

- [ ] **Step 1: Add the failing direct-helper regression tests**

Change the current private-helper test setup to demonstrate the intended direct calls:

```python
splitter = SpatialSplitter(
    grid_size=1.0,
    region_path=region_path,
    region_col="region",
)
data = split_module._prepare_input_dataframe(
    df,
    lon_col="lon",
    lat_col="lat",
    label_col=None,
)
data = split_module._generate_grid(
    data,
    splitter=splitter,
    lon_col="lon",
    lat_col="lat",
    warn_singleton_groups=False,
)
grid_table = _build_grid_polygon_table(data, splitter)
```

For projected coordinates, call:

```python
projected = _add_projected_grid_coordinates_duckdb(
    df,
    splitter=splitter,
    lon_col="lon",
    lat_col="lat",
)
```

- [ ] **Step 2: Implement the smallest native-validation refactor**

Delete the Pydantic imports and all three private configuration classes. Add focused helpers based on standard-library `numbers.Real`, `math.isfinite`, `Path`, and pandas:

```python
def _validate_positive_finite_real(value: object, parameter_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{parameter_name} must be a real number.")
    try:
        normalized = float(value)
    except OverflowError as error:
        raise ValueError(
            f"{parameter_name} must be a positive finite number."
        ) from error
    if not math.isfinite(normalized) or normalized <= 0:
        raise ValueError(f"{parameter_name} must be a positive finite number.")
    return normalized


def _validate_positive_int(value: object, parameter_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{parameter_name} must be an integer.")
    if value < 1:
        raise ValueError(f"{parameter_name} must be at least 1.")
    return value


def _validate_required_string(value: object, parameter_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{parameter_name} must be a string.")
    if not value.strip():
        raise ValueError(f"{parameter_name} must not be blank.")
    return value


def _validate_optional_string(value: object, parameter_name: str) -> str | None:
    if value is None:
        return None
    return _validate_required_string(value, parameter_name)


def _validate_boolean(value: object, parameter_name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{parameter_name} must be a boolean.")
    return value
```

Implement `_validate_test_size` with the same boolean rejection, integer branch,
and finite float-in-`(0, 1)` branch. Implement `_validate_region_config` by
requiring a `str` or `Path` when supplied, normalizing it with `Path`, checking
`is_file()`, and requiring a non-blank `region_col` whenever a path exists.
Implement `_validate_dataframe_contract` by first requiring a `pd.DataFrame`,
then preserving the current required-column, reserved-column, `grid_id`, unique
index, missing-coordinate, numeric-coordinate, and longitude/latitude bounds
checks with direct field arguments.

Validate and normalize constructor fields directly in `__init__`. In `split` and `assign_folds`, validate all call-specific inputs before preparation. Refactor private helpers to use the following direct interfaces:

```python
_prepare_input_dataframe(df, *, lon_col, lat_col, label_col)
_generate_grid(data, *, splitter, lon_col, lat_col, warn_singleton_groups)
_add_region_assignments_if_configured(data, splitter)
_split_by_group_pool(data, *, test_size, random_state, has_regions)
_finalize_output(
    data, train_ids, test_ids, *, splitter, keep_grid_id, label_col, buffer_distance
)
_build_fold_grid_metadata(data, *, label_col, n_splits, has_regions)
_assign_spatial_fold_groups(grid_metadata, *, n_splits, random_state, has_regions)
_warn_about_fold_class_coverage(grid_metadata, grid_folds, *, n_splits)
```

Adapt projection, region, grid-edge, unseen-label, and invariant helpers to take only the needed splitter fields or primitive arguments. Do not change grid construction, region assignment, warning, or split behavior.

- [ ] **Step 3: Run focused tests to verify the implementation passes**

Run:

```bash
conda run -n mapping2 python -m pytest tests/test_spatialSplit.py -q
```

Expected: PASS with all spatial splitter tests collected and no Pydantic import from `model0/utils/spatialSplit.py` or `tests/test_spatialSplit.py`.

- [ ] **Step 4: Run Ruff and scope checks**

Run:

```bash
conda run -n mapping2 ruff format --check model0/utils/spatialSplit.py tests/test_spatialSplit.py
conda run -n mapping2 ruff check model0/utils/spatialSplit.py tests/test_spatialSplit.py
rg -n "pydantic|_Spatial(Splitter|Split|Fold)Config|dataclass" model0/utils/spatialSplit.py tests/test_spatialSplit.py
git diff --check
```

Expected: Ruff exits zero, the search has no matches in the two changed files, and `git diff --check` is silent.

- [ ] **Step 5: Commit the implementation**

```bash
git add model0/utils/spatialSplit.py tests/test_spatialSplit.py
git commit -m "refactor: use native spatial split validation"
```
