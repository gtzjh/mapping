# Spatial Split Group Column Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Change `SpatialSplitter.split()` to stratify by an optional dataframe column instead of reading region shapefiles.

**Architecture:** Keep the existing grid-generation, projected-coordinate, output-finalization, label, and buffer behavior in `model0/utils/spatialSplit.py`. Replace the split-only shapefile region assignment stage with a small internal pool assignment stage: one global pool when `group=None`, or one pool per requested dataframe group value when `group` names a column. Leave `SpatialSplitter.group_folds()` and its region-aware shapefile workflow intact.

**Tech Stack:** Python, pandas, NumPy, scikit-learn `GroupShuffleSplit`, Pydantic v2 validation, pytest, Ruff, repository Conda environment `mapping2`.

---

## File Structure

- Modify `model0/utils/spatialSplit.py`
  - Update `_SpatialSplitConfig` and `SpatialSplitter.split()` public signature.
  - Add split-only group-column validation.
  - Replace split-time region assignment with pool assignment from `group`.
  - Keep shapefile helpers for `group_folds()`.
- Modify `tests/test_spatialSplit.py`
  - Update split helper defaults so public split tests no longer require region fixtures.
  - Add group-column split tests.
  - Remove or convert public split tests that only validate old shapefile parameters.
  - Preserve low-level shapefile helper tests that are still relevant to `group_folds()`.
- Modify `model0/data_loader.py`
  - Remove old `region_path` and `region_col` arguments from the two `split()` calls so they use `group=None`.
  - Do not add a new default grouping column in this task.
  - Keep `group_folds()` calls unchanged.
- Modify `tests/test_data_loader.py`
  - Update fake `SpatialSplitter.split()` signatures and split-call expectations to match the new API.

## Task 1: Test The New Split Public API And Core Group Semantics

**Files:**
- Modify: `tests/test_spatialSplit.py`
- Later implementation target: `model0/utils/spatialSplit.py`

- [ ] **Step 1: Update the split test helper signature**

In `tests/test_spatialSplit.py`, replace the existing `_split()` helper with:

```python
def _split(
    df: pd.DataFrame,
    *,
    grid_size: float = 1.0,
    crs: int | None = None,
    **overrides: object,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Call SpatialSplitter.split with defaults that keep tests concise."""
    kwargs = {
        "lon_col": "lon",
        "lat_col": "lat",
        "test_size": 0.4,
        "random_state": 42,
    }
    kwargs.update(overrides)
    return SpatialSplitter(grid_size=grid_size, crs=crs).split(df, **kwargs)
```

This is expected to make many existing tests fail until their old `region_path`
arguments are removed or converted.

- [ ] **Step 2: Update API signature test**

Replace `test_spatial_split_method_exposes_per_split_options()` with:

```python
def test_spatial_split_method_exposes_per_split_options() -> None:
    """Expose split-specific options on SpatialSplitter.split."""
    signature = inspect.signature(SpatialSplitter.split)
    assert list(signature.parameters) == [
        "self",
        "df",
        "lon_col",
        "lat_col",
        "group",
        "test_size",
        "random_state",
        "label_col",
        "keep_grid_id",
        "drop_na_coords",
        "buffer_distance",
    ]
    assert "grid_size" not in signature.parameters
    assert "crs" not in signature.parameters
    assert signature.parameters["group"].default is None
    assert signature.parameters["label_col"].default is None
    assert signature.parameters["keep_grid_id"].default is False
    assert signature.parameters["drop_na_coords"].default is True
    assert signature.parameters["buffer_distance"].default is None
```

- [ ] **Step 3: Add group-column behavior tests**

Add these tests near the existing split validation tests:

```python
def test_group_none_splits_all_grids_globally(many_grid_df: pd.DataFrame) -> None:
    """Use one global split pool when no group column is requested."""
    train_df, test_df = _split(many_grid_df, test_size=2)

    assert test_df["lon"].nunique() == 2
    assert len(train_df) + len(test_df) == len(many_grid_df)
    _assert_core_split_invariants(train_df, test_df)


def test_group_column_splits_each_group_independently(
    many_grid_df: pd.DataFrame,
) -> None:
    """Use dataframe group values as split pools while grouping by grid inside each pool."""
    df = many_grid_df.assign(
        split_region=[
            "west" if lon < 10 else "east"
            for lon in many_grid_df["lon"]
        ]
    )

    train_df, test_df = _split(df, group="split_region", test_size=2)

    assert set(train_df["split_region"]) == {"west", "east"}
    assert set(test_df["split_region"]) == {"west", "east"}
    assert test_df.loc[test_df["split_region"] == "west", "lon"].nunique() == 2
    assert test_df.loc[test_df["split_region"] == "east", "lon"].nunique() == 2
    _assert_core_split_invariants(train_df, test_df)


def test_integer_test_size_cannot_consume_all_global_groups(
    many_grid_df: pd.DataFrame,
) -> None:
    """Reject a global integer test_size that would leave no training grids."""
    with pytest.raises(ValueError, match="test_size"):
        _split(many_grid_df, test_size=10)


def test_integer_test_size_cannot_consume_all_column_groups(
    many_grid_df: pd.DataFrame,
) -> None:
    """Reject per-group test_size settings that leave no training grids."""
    df = many_grid_df.assign(
        split_region=[
            "west" if lon < 10 else "east"
            for lon in many_grid_df["lon"]
        ]
    )

    with pytest.raises(ValueError, match="test_size"):
        _split(df, group="split_region", test_size=5)
```

- [ ] **Step 4: Run the new API and group tests to verify RED**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_spatialSplit.py::test_spatial_split_method_exposes_per_split_options \
  tests/test_spatialSplit.py::test_group_none_splits_all_grids_globally \
  tests/test_spatialSplit.py::test_group_column_splits_each_group_independently \
  tests/test_spatialSplit.py::test_integer_test_size_cannot_consume_all_global_groups \
  tests/test_spatialSplit.py::test_integer_test_size_cannot_consume_all_column_groups \
  -q
```

Expected before implementation:

- The signature test fails because `split()` still has `region_path`, `region_col`, and `region_simplify_tolerance`.
- The behavior tests fail because `_split()` no longer passes required positional region arguments.

- [ ] **Step 5: Commit the RED tests**

```bash
git add tests/test_spatialSplit.py
git commit -m "test: define split group column API"
```

## Task 2: Implement The Split Group-Column API

**Files:**
- Modify: `model0/utils/spatialSplit.py`
- Test: `tests/test_spatialSplit.py`

- [ ] **Step 1: Update `_SpatialSplitConfig` fields**

In `model0/utils/spatialSplit.py`, replace the split config fields:

```python
    region_path: FilePath = Field(strict=False)
    region_col: str = Field(pattern=r"\S")
    region_simplify_tolerance: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
    )
```

with:

```python
    group: str | None = Field(default=None, pattern=r"\S")
```

Keep the existing `buffer_distance`, `grid_size`, `crs`, `x_origin`, and other
fields unchanged.

- [ ] **Step 2: Update `_SpatialSplitConfig._validate_dataframe_contract()`**

In `_SpatialSplitConfig._validate_dataframe_contract()`, build required columns
with `group`:

```python
        required_columns = [self.lon_col, self.lat_col]
        if self.group is not None:
            required_columns.append(self.group)
        if self.label_col is not None:
            required_columns.append(self.label_col)
        required = pd.Index(required_columns)
```

After the coordinate missing-value validation block, add missing group checks
for rows retained after label filtering:

```python
        if self.group is not None:
            missing_group = self.df[self.group].isna() & rows_kept_for_label
            if missing_group.any():
                raise ValueError(
                    f"Found {int(missing_group.sum())} rows with missing group "
                    f"values in {self.group!r}."
                )
```

Keep existing coordinate validation exactly where possible.

- [ ] **Step 3: Update `SpatialSplitter.split()` signature and config construction**

Change the method signature from:

```python
    def split(
        self,
        df: Any,
        lon_col: str,
        lat_col: str,
        region_path: str | Path,
        region_col: str,
        *,
        test_size: int | float = 0.2,
        random_state: int = 42,
        label_col: str | None = None,
        keep_grid_id: bool = False,
        drop_na_coords: bool = True,
        region_simplify_tolerance: float | None = None,
        buffer_distance: float | None = None,
    ) -> tuple[Any, Any]:
```

to:

```python
    def split(
        self,
        df: Any,
        lon_col: str,
        lat_col: str,
        *,
        group: str | None = None,
        test_size: int | float = 0.2,
        random_state: int = 42,
        label_col: str | None = None,
        keep_grid_id: bool = False,
        drop_na_coords: bool = True,
        buffer_distance: float | None = None,
    ) -> tuple[Any, Any]:
```

Update `_SpatialSplitConfig(...)` construction so it passes `group=group` and
does not pass region fields:

```python
        config = _SpatialSplitConfig(
            df=df,
            lon_col=lon_col,
            lat_col=lat_col,
            group=group,
            grid_size=self.grid_size,
            crs=self.crs,
            x_origin=self.x_origin,
            y_origin=self.y_origin,
            test_size=test_size,
            random_state=random_state,
            label_col=label_col,
            keep_grid_id=keep_grid_id,
            drop_na_coords=drop_na_coords,
            buffer_distance=buffer_distance,
        )
```

- [ ] **Step 4: Replace split-time region assignment with split pools**

In `SpatialSplitter.split()`, replace:

```python
        grid_table = _build_grid_center_table(data, config)
        grid_region = _assign_region_by_grid_centroid_duckdb(grid_table, config)
        data = _merge_region_assignments(data, grid_region, config)
        train_ids, test_ids = _split_by_region_group(data, config)
```

with:

```python
        train_ids, test_ids = _split_by_group_pool(data, config)
```

- [ ] **Step 5: Replace `_split_by_region_group()` with `_split_by_group_pool()`**

Delete the existing `_split_by_region_group()` function and add this function in
the same location:

```python
def _split_by_group_pool(
    data: Any,
    config: _SpatialSplitConfig,
) -> tuple[list[Any], list[Any]]:
    """Split internal row IDs by spatial grid inside global or column groups."""
    rng = np.random.default_rng(config.random_state)
    train_ids: list[Any] = []
    test_ids: list[Any] = []

    if config.group is None:
        pools = [(None, data)]
    else:
        pools = list(data.groupby(config.group, sort=True, dropna=False))

    for pool_value, pool_data in pools:
        n_pool_groups = int(pool_data[_GROUP_COL].nunique())

        if n_pool_groups == 1:
            warnings.warn(
                f"Group {pool_value!r} has a single spatial group; "
                "all rows for that group were assigned to test.",
                UserWarning,
                stacklevel=2,
            )
            test_ids.extend(pool_data[_INTERNAL_ID_COL].tolist())
            continue

        _validate_group_pool_test_size(
            group_value=pool_value,
            n_group_pool_groups=n_pool_groups,
            test_size=config.test_size,
        )

        pool_seed = int(rng.integers(0, 2**32 - 1))
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=config.test_size,
            random_state=pool_seed,
        )
        train_pos, test_pos = next(
            splitter.split(pool_data, groups=pool_data[_GROUP_COL])
        )
        train_ids.extend(pool_data.iloc[train_pos][_INTERNAL_ID_COL].tolist())
        test_ids.extend(pool_data.iloc[test_pos][_INTERNAL_ID_COL].tolist())

    return train_ids, test_ids
```

- [ ] **Step 6: Rename `_validate_region_group_test_size()`**

Replace `_validate_region_group_test_size()` with:

```python
def _validate_group_pool_test_size(
    *,
    group_value: Any,
    n_group_pool_groups: int,
    test_size: int | float,
) -> None:
    """Reject pool-level split settings that would leave train or test empty."""
    n_test_groups = (
        test_size
        if isinstance(test_size, int)
        else int(math.ceil(n_group_pool_groups * test_size))
    )
    if n_test_groups >= n_group_pool_groups:
        raise ValueError(
            f"Group {group_value!r} has {n_group_pool_groups} spatial groups; "
            f"test_size={test_size} would leave no training groups."
        )
    if n_test_groups <= 0:
        raise ValueError(
            f"Group {group_value!r} has {n_group_pool_groups} spatial groups; "
            f"test_size={test_size} would leave an empty split."
        )
```

The `group_value is None` global case can use the same message with
`Group None`.

- [ ] **Step 7: Remove now-unused imports if Ruff reports them**

After the code edits, run Ruff on the file. If `Path`, `FilePath`, or `cast` are
unused in `model0/utils/spatialSplit.py`, remove only the unused imports. Do not
remove `Path`, `FilePath`, or `cast` if `group_folds()` or its config still uses
them.

- [ ] **Step 8: Run Task 1 tests to verify GREEN**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_spatialSplit.py::test_spatial_split_method_exposes_per_split_options \
  tests/test_spatialSplit.py::test_group_none_splits_all_grids_globally \
  tests/test_spatialSplit.py::test_group_column_splits_each_group_independently \
  tests/test_spatialSplit.py::test_integer_test_size_cannot_consume_all_global_groups \
  tests/test_spatialSplit.py::test_integer_test_size_cannot_consume_all_column_groups \
  -q
```

Expected after implementation: all selected tests pass.

- [ ] **Step 9: Commit implementation**

```bash
git add model0/utils/spatialSplit.py tests/test_spatialSplit.py
git commit -m "feat: split by optional dataframe group column"
```

## Task 3: Update Public Split Tests For Removed Region Parameters

**Files:**
- Modify: `tests/test_spatialSplit.py`
- Test: `tests/test_spatialSplit.py`

- [ ] **Step 1: Mechanically remove `two_region_path` and `region_path` arguments from public `_split()` calls**

For tests that call `_split(df, two_region_path, ...)`, change them to
`_split(df, ...)`. Examples:

```python
train_df, test_df = _split(many_grid_df, test_size=0.4)
```

For tests that call `_split(df, region_path, ...)` only to exercise public
`split()`, either remove the region fixture entirely or call `SpatialSplitter`
directly without region arguments.

Do not change low-level helper tests that call
`_assign_region_by_grid_centroid_duckdb(...)` or `_config(...)`.

- [ ] **Step 2: Replace the `_config()` helper for low-level region helper tests**

Because `_SpatialSplitConfig` no longer supports region fields, replace the
current `_config()` helper with `_fold_config()` for low-level shapefile helper
tests:

```python
def _fold_config(
    df: pd.DataFrame,
    region_path: Path,
    *,
    grid_size: float = 1.0,
    crs: int | None = None,
    lon_col: str = "lon",
    lat_col: str = "lat",
    region_col: str = "region",
) -> split_module._SpatialFoldConfig:
    """Build a validated fold config for region helper tests."""
    splitter = SpatialSplitter(grid_size=grid_size, crs=crs)
    return split_module._SpatialFoldConfig(
        df=df.assign(label="label"),
        lon_col=lon_col,
        lat_col=lat_col,
        n_splits=2,
        label_col="label",
        region_path=region_path,
        region_col=region_col,
        grid_size=splitter.grid_size,
        crs=splitter.crs,
        x_origin=splitter.x_origin,
        y_origin=splitter.y_origin,
    )
```

Then replace `_config(...)` calls in low-level region-helper tests with
`_fold_config(...)`.

- [ ] **Step 3: Remove old public split region validation tests**

Delete these tests because they are no longer public `split()` behavior:

- `test_rejects_missing_region_path`
- `test_rejects_invalid_region_path_type`
- `test_rejects_region_path_directory`
- `test_rejects_missing_region_column`
- `test_rejects_region_file_without_crs`
- `test_region_simplify_tolerance_runs_in_duckdb`
- `test_rejects_invalid_region_simplify_tolerance`

Keep `test_assigns_grid_centers_to_expected_regions` and other direct helper or
`group_folds()` region-aware tests if they still apply.

- [ ] **Step 4: Convert old per-region split assertions to group-column assertions**

Replace `test_each_multi_grid_region_has_train_and_test_groups()` with:

```python
def test_each_multi_grid_group_has_train_and_test_groups(
    many_grid_df: pd.DataFrame,
) -> None:
    """Ensure each multi-grid group contributes rows to both train and test."""
    df = many_grid_df.assign(
        split_region=[
            "west" if lon < 10 else "east"
            for lon in many_grid_df["lon"]
        ]
    )

    train_df, test_df = _split(df, group="split_region", test_size=0.4)

    assert not train_df.loc[train_df["split_region"] == "west"].empty
    assert not test_df.loc[test_df["split_region"] == "west"].empty
    assert not train_df.loc[train_df["split_region"] == "east"].empty
    assert not test_df.loc[test_df["split_region"] == "east"].empty
    _assert_core_split_invariants(train_df, test_df)
```

Replace `test_integer_test_size_controls_test_group_count_per_region()` with:

```python
def test_integer_test_size_controls_test_group_count_per_dataframe_group(
    many_grid_df: pd.DataFrame,
) -> None:
    """Use integer test_size as a per-dataframe-group test-grid count."""
    df = many_grid_df.assign(
        split_region=[
            "west" if lon < 10 else "east"
            for lon in many_grid_df["lon"]
        ]
    )

    train_df, test_df = _split(df, group="split_region", test_size=2)

    assert test_df.loc[test_df["split_region"] == "west", "lon"].nunique() == 2
    assert test_df.loc[test_df["split_region"] == "east", "lon"].nunique() == 2
    _assert_core_split_invariants(train_df, test_df)
```

Replace `test_single_grid_region_goes_to_test_with_warning()` with:

```python
def test_single_grid_group_goes_to_test_with_warning() -> None:
    """Assign single-grid groups entirely to test and emit a warning."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 10.2, 11.2, 12.2, 13.2, 14.2],
            "lat": [1.2] * 6,
            "split_region": ["single", "multi", "multi", "multi", "multi", "multi"],
        }
    )

    with pytest.warns(UserWarning, match="single spatial group"):
        train_df, test_df = _split(df, group="split_region", test_size=1)

    assert 0.2 not in set(train_df["lon"])
    assert set(test_df.loc[test_df["split_region"] == "single", "lon"]) == {0.2}
    _assert_core_split_invariants(train_df, test_df)
```

- [ ] **Step 5: Add explicit group validation tests**

Add these tests near the existing label/coordinate validation tests:

```python
@pytest.mark.parametrize("group", ["", "   "])
def test_rejects_blank_group(
    many_grid_df: pd.DataFrame,
    group: str,
) -> None:
    """Raise a validation error when group is blank."""
    with pytest.raises(ValidationError, match="group"):
        _split(many_grid_df, group=group)


def test_rejects_missing_group_column(many_grid_df: pd.DataFrame) -> None:
    """Raise a validation error when group names a missing column."""
    with pytest.raises(ValidationError, match="split_region"):
        _split(many_grid_df, group="split_region")


def test_rejects_missing_group_values(many_grid_df: pd.DataFrame) -> None:
    """Raise a validation error when retained rows have missing group values."""
    df = many_grid_df.assign(split_region="shared")
    df.loc[df.index[0], "split_region"] = pd.NA

    with pytest.raises(ValueError, match="missing group"):
        _split(df, group="split_region")
```

- [ ] **Step 6: Update direct `SpatialSplitter.split()` calls in buffer/projected/reuse tests**

For direct calls like:

```python
SpatialSplitter(grid_size=1.0).split(
    df,
    lon_col="lon",
    lat_col="lat",
    region_path=region_path,
    region_col="region",
    test_size=1,
)
```

remove `region_path=...` and `region_col=...`. If the test depends on per-region
pooling, add a dataframe column and pass `group="split_region"`. If not, use
global splitting.

For projected CRS tests, remove the region fixture and call:

```python
train_df, test_df = _split(
    df,
    grid_size=100_000,
    crs=3857,
    test_size=1,
    keep_grid_id=True,
)
```

Then assert projected grid behavior and split invariants as before.

- [ ] **Step 7: Run all spatial split tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_spatialSplit.py -q
```

Expected: all tests in `tests/test_spatialSplit.py` pass.

- [ ] **Step 8: Commit test migration**

```bash
git add tests/test_spatialSplit.py
git commit -m "test: migrate spatial split tests off region files"
```

## Task 4: Update Data Loader Split Call Sites And Tests

**Files:**
- Modify: `model0/data_loader.py`
- Modify: `tests/test_data_loader.py`
- Test: `tests/test_data_loader.py`

- [ ] **Step 1: Write RED expectation for split calls**

In `tests/test_data_loader.py`, update fake `split()` methods so their
signatures match the new public API. For every `FakeSpatialSplitter.split`, use:

```python
        def split(
            self,
            df: pd.DataFrame,
            lon_col: str,
            lat_col: str,
            *,
            group: str | None = None,
            test_size: float,
            random_state: int,
            label_col: str,
            buffer_distance: float,
        ) -> tuple[pd.DataFrame, pd.DataFrame]:
```

In the main split-call expectation test, record `"group": group` and remove
`"region_path"` and `"region_col"` from the recorded dict:

```python
            split_calls.append(
                {
                    "index": df.index.tolist(),
                    "lon_col": lon_col,
                    "lat_col": lat_col,
                    "group": group,
                    "test_size": test_size,
                    "random_state": random_state,
                    "label_col": label_col,
                    "buffer_distance": buffer_distance,
                }
            )
```

Update the final expected call dictionaries so `"group": None` is present and
region fields are absent.

- [ ] **Step 2: Run focused data loader test to verify RED**

Run the focused test that records split calls. If the exact test name differs,
locate it with `rg -n "split_calls" tests/test_data_loader.py` and run that
test.

```bash
conda run -n mapping2 pytest tests/test_data_loader.py::test_load_dataset_uses_spatial_splitter_for_test_and_validation -q
```

Expected before implementation: fail because `model0/data_loader.py` still calls
`split()` with `region_path` and `region_col`, which the fake no longer accepts.

- [ ] **Step 3: Update `model0/data_loader.py` split calls**

In both `splitter.split(...)` calls, remove:

```python
        region_path=REGION_PATH,
        region_col=REGION_COLUMN,
```

Do not add a `group=` argument. The default `group=None` should produce global
spatial-grid splits.

Keep the `group_folds()` call unchanged:

```python
            region_path=REGION_PATH,
            region_col=REGION_COLUMN,
```

- [ ] **Step 4: Run data loader tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_loader.py -q
```

Expected: all `tests/test_data_loader.py` tests pass.

- [ ] **Step 5: Commit data loader migration**

```bash
git add model0/data_loader.py tests/test_data_loader.py
git commit -m "refactor: use global spatial split in data loader"
```

## Task 5: Final Verification And Python Review

**Files:**
- Review: `model0/utils/spatialSplit.py`
- Review: `model0/data_loader.py`
- Review: `tests/test_spatialSplit.py`
- Review: `tests/test_data_loader.py`

- [ ] **Step 1: Python completion review**

Review changed Python files against the Python skill checklist:

- Public signatures and docstrings reflect `group`.
- No shapefile-only split parameters remain in `SpatialSplitter.split()`.
- `group_folds()` region-aware behavior is unchanged.
- `group=None` global split and `group="column"` per-column split both use
  spatial grid IDs as atomic groups.
- No user-owned dataframe columns are dropped except documented internal columns.
- No unrelated refactors or broad data-loader behavior changes were introduced.

- [ ] **Step 2: Run focused tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_spatialSplit.py tests/test_data_loader.py -q
```

Expected: all focused tests pass.

- [ ] **Step 3: Run Ruff**

Run:

```bash
conda run -n mapping2 python -m ruff check model0/utils/spatialSplit.py model0/data_loader.py tests/test_spatialSplit.py tests/test_data_loader.py
```

Expected: Ruff reports no issues.

- [ ] **Step 4: Inspect diff**

Run:

```bash
git diff --stat HEAD~4..HEAD
git diff -- model0/utils/spatialSplit.py model0/data_loader.py tests/test_spatialSplit.py tests/test_data_loader.py
```

Expected:

- Changes are limited to the files in this plan, plus prior committed spec/plan
  documents.
- No edits to unrelated `datapreparation/step8_spThin.R` state.
- `SpatialSplitter.split()` no longer has `region_path`, `region_col`, or
  `region_simplify_tolerance`.
- `SpatialSplitter.group_folds()` still accepts `region_path`, `region_col`, and
  `region_simplify_tolerance`.

- [ ] **Step 5: Commit final review fixes if any**

If Step 1, Step 2, Step 3, or Step 4 causes additional edits, commit them:

```bash
git add model0/utils/spatialSplit.py model0/data_loader.py tests/test_spatialSplit.py tests/test_data_loader.py
git commit -m "chore: finalize split group column migration"
```

If no additional edits are needed, do not create an empty commit.
