# Spatial Fold Groups Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `SpatialSplitter.group_folds()` to assign spatial grids to balanced fold groups and return a lightweight `_spatial_fold` assignment DataFrame for AutoGluon group-aware cross validation.

**Architecture:** Keep all behavior in `model0/utils/spatialSplit.py`, reusing the existing validation, coordinate projection, grid generation, and optional region-centroid assignment pipeline. Add focused tests to `tests/test_spatialSplit.py` that drive the public API, output shape, grid isolation, class-aware fold assignment, warnings, errors, and region-aware mode.

**Tech Stack:** Python 3.12, pandas, numpy, Pydantic v2, DuckDB spatial, pytest, ruff. All Python tests and checks must run with `conda run -n mapping`.

---

## Files

- Modify: `model0/utils/spatialSplit.py`
  - Add `_PUBLIC_SPATIAL_FOLD_COL = "_spatial_fold"`.
  - Add `_SpatialFoldConfig`.
  - Add `SpatialSplitter.group_folds()`.
  - Reuse existing helpers for input preparation, grid generation, grid-center tables, and region assignment.
  - Add small private helpers for grid metadata, balanced capacities, greedy fold assignment, assignment expansion, and class-coverage warnings.
- Modify: `tests/test_spatialSplit.py`
  - Add focused tests for `group_folds()`.
  - Add a small `_group_folds()` test helper.
- Read-only reference: `docs/superpowers/specs/2026-06-15-spatial-fold-groups-design.md`

## Existing Context To Preserve

- `SpatialSplitter.split()` behavior must stay unchanged.
- Existing internal grid IDs use `_spatialsplit_group` values built from x/y bins.
- Existing public optional grid output uses `grid_id`; the new fold assignment output uses `_spatial_fold`.
- Existing validation requires `df.index` to be unique.
- Existing missing-label handling drops rows when `label_col` is provided.
- Existing missing-coordinate handling drops rows by default and warns.
- Do not reintroduce the removed `train_test_spatialsplit` function.

---

### Task 1: Add Public API And Core Global Fold Tests

**Files:**
- Modify: `tests/test_spatialSplit.py`
- Later implementation target: `model0/utils/spatialSplit.py`

- [ ] **Step 1: Add a `_group_folds()` test helper near `_split()`**

```python
def _group_folds(
    df: pd.DataFrame,
    *,
    grid_size: float = 1.0,
    crs: int | None = None,
    **overrides: object,
) -> pd.DataFrame:
    """Call SpatialSplitter.group_folds with concise defaults."""
    kwargs = {
        "lon_col": "lon",
        "lat_col": "lat",
        "n_splits": 4,
        "label_col": "label",
        "random_state": 42,
    }
    kwargs.update(overrides)
    return SpatialSplitter(grid_size=grid_size, crs=crs).group_folds(df, **kwargs)
```

- [ ] **Step 2: Add public signature and basic return tests after `test_spatial_split_method_exposes_per_split_options()`**

```python
def test_group_folds_method_exposes_fold_options() -> None:
    """Expose spatial fold assignment options without changing split options."""
    signature = inspect.signature(SpatialSplitter.group_folds)
    assert list(signature.parameters) == [
        "self",
        "df",
        "lon_col",
        "lat_col",
        "n_splits",
        "label_col",
        "random_state",
        "drop_na_coords",
        "region_path",
        "region_col",
        "region_simplify_tolerance",
    ]
    assert signature.parameters["random_state"].default == 42
    assert signature.parameters["drop_na_coords"].default is True
    assert signature.parameters["region_path"].default is None
    assert signature.parameters["region_col"].default is None
    assert signature.parameters["region_simplify_tolerance"].default is None


def test_group_folds_returns_lightweight_assignment_dataframe() -> None:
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

    assert list(assignment.columns) == ["_spatial_fold"]
    assert assignment.index.tolist() == df.index.tolist()
    assert set(assignment["_spatial_fold"]) == {0, 1}
    assert pd.api.types.is_integer_dtype(assignment["_spatial_fold"])
    assert "feature" not in assignment.columns
```

- [ ] **Step 3: Add global grid isolation and balanced grid-count tests**

```python
def test_group_folds_keeps_each_grid_in_one_fold_and_balances_grid_counts() -> None:
    """Assign each grid atomically and balance fold grid counts."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 0.8, 1.2, 2.2, 3.2, 4.2, 5.2, 6.2, 7.2],
            "lat": [1.2] * 9,
            "label": ["a", "a", "b", "a", "b", "a", "b", "a", "b"],
        }
    )

    assignment = _group_folds(df, n_splits=4)
    combined = df.join(assignment)
    grid_keys = pd.Series(
        [
            "0",
            "0",
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
        ],
        index=df.index,
    )

    fold_counts_by_grid = (
        pd.DataFrame({"grid": grid_keys, "fold": combined["_spatial_fold"]})
        .drop_duplicates()
        .groupby("fold")["grid"]
        .nunique()
    )
    fold_counts_per_grid = (
        pd.DataFrame({"grid": grid_keys, "fold": combined["_spatial_fold"]})
        .groupby("grid")["fold"]
        .nunique()
    )

    assert fold_counts_per_grid.max() == 1
    assert fold_counts_by_grid.max() - fold_counts_by_grid.min() <= 1
```

- [ ] **Step 4: Run the new tests and verify RED**

Run:

```bash
conda run -n mapping pytest \
    tests/test_spatialSplit.py::test_group_folds_method_exposes_fold_options \
    tests/test_spatialSplit.py::test_group_folds_returns_lightweight_assignment_dataframe \
    tests/test_spatialSplit.py::test_group_folds_keeps_each_grid_in_one_fold_and_balances_grid_counts \
    -q
```

Expected: FAIL because `SpatialSplitter.group_folds` is not implemented.

- [ ] **Step 5: Leave the RED tests uncommitted and continue to Task 2**

Do not commit the intentionally failing RED state. Keep the test edits in the
working tree and implement Task 2 next, then commit the tests and production
code together after the targeted tests pass.

---

### Task 2: Implement Global Fold Assignment

**Files:**
- Modify: `model0/utils/spatialSplit.py`
- Test: `tests/test_spatialSplit.py`

- [ ] **Step 1: Add constants and config to `model0/utils/spatialSplit.py`**

Add near the other column constants:

```python
_PUBLIC_SPATIAL_FOLD_COL = "_spatial_fold"
```

Add after `_SpatialSplitConfig`:

```python
class _SpatialFoldConfig(BaseModel):
    """Validated configuration for spatial fold group assignment."""

    model_config = ConfigDict(strict=True)

    df: InstanceOf[pd.DataFrame]
    lon_col: str = Field(pattern=r"\S")
    lat_col: str = Field(pattern=r"\S")
    n_splits: Annotated[int, Field(ge=2)]
    label_col: str = Field(pattern=r"\S")
    random_state: int = 42
    drop_na_coords: bool = True
    region_path: FilePath | None = Field(default=None, strict=False)
    region_col: str | None = Field(default=None, pattern=r"\S")
    region_simplify_tolerance: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
    )
    grid_size: float = Field(gt=0, allow_inf_nan=False)
    crs: Annotated[int, Field(ge=1)] | None = None
    x_origin: float = Field(allow_inf_nan=False)
    y_origin: float = Field(allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_dataframe_contract(self) -> Self:
        """Validate DataFrame columns, reserved names, and row identity."""
        if self.lon_col == self.lat_col:
            raise ValueError("lon_col and lat_col must refer to different columns.")

        required = pd.Index([self.lon_col, self.lat_col, self.label_col])
        missing = required.difference(self.df.columns)
        collisions = _INTERNAL_RESERVED_COLUMNS.intersection(self.df.columns)

        if not missing.empty:
            raise ValueError(
                f"Required column is missing: {', '.join(missing.astype(str))}"
            )
        if collisions:
            raise ValueError(
                "Input DataFrame already contains reserved internal columns: "
                f"{', '.join(sorted(collisions))}"
            )
        if not self.df.index.is_unique:
            raise ValueError("df.index must be unique.")
        if (self.region_path is None) != (self.region_col is None):
            raise ValueError("region_path and region_col must be provided together.")

        rows_kept_for_label = ~self.df[self.label_col].isna()
        missing_coords = (
            self.df[[self.lon_col, self.lat_col]].isna().any(axis=1)
            & rows_kept_for_label
        )
        if missing_coords.any() and not self.drop_na_coords:
            raise ValueError(
                f"Found {int(missing_coords.sum())} rows with missing lon/lat "
                "coordinates."
            )

        checked_rows = rows_kept_for_label & ~missing_coords
        for attr, label, lower, upper in _COORDINATE_BOUNDS:
            column = getattr(self, attr)
            values = pd.to_numeric(self.df[column], errors="coerce")
            non_numeric = checked_rows & values.isna() & self.df[column].notna()
            if non_numeric.any():
                raise ValueError(f"Column {column!r} contains non-numeric values.")

            invalid = checked_rows & ~values.between(lower, upper, inclusive="both")
            if invalid.any():
                raise ValueError(
                    f"Invalid {label} values: "
                    f"{int(invalid.sum())} rows outside [{lower}, {upper}]; "
                    f"sample indices: {list(self.df.index[invalid][:5])}."
                )
        return self
```

- [ ] **Step 2: Add `SpatialSplitter.group_folds()` after `split()`**

```python
    def group_folds(
        self,
        df: Any,
        lon_col: str,
        lat_col: str,
        n_splits: int,
        label_col: str,
        *,
        random_state: int = 42,
        drop_na_coords: bool = True,
        region_path: str | Path | None = None,
        region_col: str | None = None,
        region_simplify_tolerance: float | None = None,
    ) -> Any:
        """Assign rows to balanced spatial fold groups by reusable grids."""
        config = _SpatialFoldConfig(
            df=df,
            lon_col=lon_col,
            lat_col=lat_col,
            n_splits=n_splits,
            label_col=label_col,
            random_state=random_state,
            drop_na_coords=drop_na_coords,
            region_path=cast(Path | None, region_path),
            region_col=region_col,
            region_simplify_tolerance=region_simplify_tolerance,
            grid_size=self.grid_size,
            crs=self.crs,
            x_origin=self.x_origin,
            y_origin=self.y_origin,
        )
        data = _prepare_input_dataframe(config.df, config)
        data = _generate_grid(data, config)
        if config.region_path is not None:
            grid_table = _build_grid_center_table(data, config)
            grid_region = _assign_region_by_grid_centroid_duckdb(
                grid_table,
                config,
            )
            data = _merge_region_assignments(data, grid_region, config)
        grid_metadata = _build_fold_grid_metadata(data, config)
        grid_folds = _assign_spatial_fold_groups(grid_metadata, config)
        _warn_about_fold_class_coverage(grid_metadata, grid_folds, config)
        return _expand_fold_assignments(data, grid_folds)
```

- [ ] **Step 3: Generalize helper type annotations where needed**

Change these helper signatures from `_SpatialSplitConfig` to `Any` if static
typing otherwise rejects `_SpatialFoldConfig`:

```python
def _prepare_input_dataframe(df: Any, config: Any) -> Any:
def _generate_grid(data: Any, config: Any) -> Any:
def _add_grid_coordinates(data: Any, config: Any) -> Any:
def _add_projected_grid_coordinates_duckdb(data: Any, config: Any) -> Any:
def _target_crs_name(config: Any) -> str:
def _build_grid_center_table(data: Any, config: Any) -> Any:
def _assign_region_by_grid_centroid_duckdb(grid_table: Any, config: Any) -> Any:
def _region_geometry_expression(geom_col: str, config: Any) -> str:
def _merge_region_assignments(data: Any, grid_region: Any, config: Any) -> Any:
```

- [ ] **Step 4: Add private fold helpers near `_finalize_output()`**

```python
def _build_fold_grid_metadata(data: Any, config: _SpatialFoldConfig) -> Any:
    """Build one row per spatial grid for fold assignment."""
    rows = []
    group_columns = [_GROUP_COL]
    if config.region_path is not None:
        group_columns.append(_ASSIGNED_REGION_COL)

    for group_key, group_data in data.groupby(group_columns, sort=True):
        if config.region_path is None:
            grid_id = group_key
            region_value = None
        else:
            grid_id, region_value = group_key
        labels = frozenset(group_data[config.label_col].dropna().unique())
        rows.append(
            {
                _GROUP_COL: grid_id,
                _ASSIGNED_REGION_COL: region_value,
                "labels": labels,
                "row_ids": tuple(group_data[_INTERNAL_ID_COL].tolist()),
            }
        )

    metadata = pd.DataFrame(rows)
    if metadata.empty:
        raise ValueError("No spatial grids remain after filtering.")
    if len(metadata) < config.n_splits:
        raise ValueError(
            f"Found {len(metadata)} spatial grids, fewer than "
            f"n_splits={config.n_splits}."
        )
    return metadata


def _assign_spatial_fold_groups(
    grid_metadata: Any,
    config: _SpatialFoldConfig,
) -> dict[str, int]:
    """Assign grid IDs to fold IDs with class-aware balanced greediness."""
    rng = np.random.default_rng(config.random_state)
    fold_labels = [set() for _ in range(config.n_splits)]
    fold_counts = [0 for _ in range(config.n_splits)]
    assignments: dict[str, int] = {}

    if config.region_path is None:
        pools = [(None, grid_metadata)]
    else:
        pools = list(grid_metadata.groupby(_ASSIGNED_REGION_COL, sort=True))

    for region_value, pool in pools:
        if len(pool) < config.n_splits:
            warnings.warn(
                f"Region {region_value!r} has {len(pool)} spatial grids, fewer "
                f"than n_splits={config.n_splits}; some folds will not receive "
                "a grid from this region.",
                UserWarning,
                stacklevel=2,
            )
        capacities = _regional_fold_capacities(
            n_grids=len(pool),
            n_splits=config.n_splits,
            fold_counts=fold_counts,
            rng=rng,
        )
        assigned_in_pool = [0 for _ in range(config.n_splits)]
        pool_indices = _ordered_grid_metadata_indices(pool, rng)
        for row_index in pool_indices:
            row = pool.loc[row_index]
            labels = set(row["labels"])
            eligible_folds = [
                fold_id
                for fold_id, capacity in enumerate(capacities)
                if assigned_in_pool[fold_id] < capacity
            ]
            fold_id = _choose_fold_for_grid(
                labels=labels,
                eligible_folds=eligible_folds,
                fold_labels=fold_labels,
                fold_counts=fold_counts,
                rng=rng,
            )
            assignments[row[_GROUP_COL]] = fold_id
            assigned_in_pool[fold_id] += 1
            fold_counts[fold_id] += 1
            fold_labels[fold_id].update(labels)
    return assignments


def _regional_fold_capacities(
    *,
    n_grids: int,
    n_splits: int,
    fold_counts: Sequence[int],
    rng: np.random.Generator,
) -> list[int]:
    """Return fold capacities for one global or regional grid pool."""
    base = n_grids // n_splits
    remainder = n_grids % n_splits
    capacities = [base for _ in range(n_splits)]
    if remainder == 0:
        return capacities

    random_ranks = rng.permutation(n_splits)
    fold_order = sorted(
        range(n_splits),
        key=lambda fold_id: (fold_counts[fold_id], int(random_ranks[fold_id])),
    )
    for fold_id in fold_order[:remainder]:
        capacities[fold_id] += 1
    return capacities


def _ordered_grid_metadata_indices(
    pool: Any,
    rng: np.random.Generator,
) -> list[Any]:
    """Order grids so rarer classes are assigned first."""
    class_counts: dict[Any, int] = {}
    for labels in pool["labels"]:
        for label in labels:
            class_counts[label] = class_counts.get(label, 0) + 1

    random_ranks = dict(zip(pool.index, rng.permutation(len(pool)), strict=True))

    def sort_key(row_index: Any) -> tuple[int, int, int]:
        labels = pool.loc[row_index, "labels"]
        rarest_count = min((class_counts[label] for label in labels), default=0)
        return (rarest_count, -len(labels), int(random_ranks[row_index]))

    return sorted(pool.index.tolist(), key=sort_key)


def _choose_fold_for_grid(
    *,
    labels: set[Any],
    eligible_folds: Sequence[int],
    fold_labels: Sequence[set[Any]],
    fold_counts: Sequence[int],
    rng: np.random.Generator,
) -> int:
    """Choose the eligible fold that gains the most class coverage."""
    if not eligible_folds:
        raise RuntimeError("Internal fold assignment error: no eligible folds.")

    random_ranks = dict(zip(eligible_folds, rng.permutation(len(eligible_folds)), strict=True))
    return min(
        eligible_folds,
        key=lambda fold_id: (
            -len(labels.difference(fold_labels[fold_id])),
            fold_counts[fold_id],
            int(random_ranks[fold_id]),
        ),
    )


def _warn_about_fold_class_coverage(
    grid_metadata: Any,
    grid_folds: dict[str, int],
    config: _SpatialFoldConfig,
) -> None:
    """Warn when classes cannot or do not appear in every fold."""
    all_labels: set[Any] = set().union(*grid_metadata["labels"].tolist())
    class_grid_counts = {
        label: int(grid_metadata["labels"].map(lambda labels: label in labels).sum())
        for label in all_labels
    }
    rare_labels = sorted(
        [
            label
            for label, grid_count in class_grid_counts.items()
            if grid_count < config.n_splits
        ],
        key=str,
    )
    if rare_labels:
        warnings.warn(
            "Some classes appear in fewer spatial grids than n_splits and cannot "
            f"cover every fold: {rare_labels[:5]}.",
            UserWarning,
            stacklevel=2,
        )

    labels_by_fold = [set() for _ in range(config.n_splits)]
    for _, row in grid_metadata.iterrows():
        labels_by_fold[grid_folds[row[_GROUP_COL]]].update(row["labels"])
    missing_by_fold = {
        fold_id: sorted(all_labels.difference(labels), key=str)
        for fold_id, labels in enumerate(labels_by_fold)
        if all_labels.difference(labels)
    }
    if missing_by_fold:
        warnings.warn(
            "Some spatial folds do not contain every class: "
            f"{missing_by_fold}.",
            UserWarning,
            stacklevel=2,
        )


def _expand_fold_assignments(data: Any, grid_folds: dict[str, int]) -> Any:
    """Expand grid-level fold IDs back to row-level assignment output."""
    assignment = pd.DataFrame(
        {
            _PUBLIC_SPATIAL_FOLD_COL: data[_GROUP_COL].map(grid_folds).astype(int),
        },
        index=data[_INTERNAL_ID_COL],
    )
    assignment.index.name = data.index.name
    return assignment
```

If Ruff flags the long `dict(zip(...))` line in `_choose_fold_for_grid`, split
it across multiple lines without changing behavior.

- [ ] **Step 5: Run the Task 1 tests and verify GREEN**

Run:

```bash
conda run -n mapping pytest \
    tests/test_spatialSplit.py::test_group_folds_method_exposes_fold_options \
    tests/test_spatialSplit.py::test_group_folds_returns_lightweight_assignment_dataframe \
    tests/test_spatialSplit.py::test_group_folds_keeps_each_grid_in_one_fold_and_balances_grid_counts \
    -q
```

Expected: PASS.

- [ ] **Step 6: Run existing focused split tests that could regress**

Run:

```bash
conda run -n mapping pytest \
    tests/test_spatialSplit.py::test_drops_missing_labels_with_warning \
    tests/test_spatialSplit.py::test_keep_grid_id_outputs_public_grid_column \
    tests/test_spatialSplit.py::test_same_random_state_is_reproducible \
    -q
```

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add model0/utils/spatialSplit.py tests/test_spatialSplit.py
git commit -m "feat: add spatial fold group assignment"
```

---

### Task 3: Add Validation, Missing-Value, And Class-Coverage Tests

**Files:**
- Modify: `tests/test_spatialSplit.py`
- Modify: `model0/utils/spatialSplit.py` only if a test exposes a missing behavior.

- [ ] **Step 1: Add validation and missing-value tests near existing validation tests**

```python
def test_group_folds_rejects_grid_count_smaller_than_n_splits() -> None:
    """Raise when there are not enough grids for non-empty fold groups."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 2.2],
            "lat": [1.2, 1.2, 1.2],
            "label": ["a", "b", "a"],
        }
    )

    with pytest.raises(ValueError, match="fewer than n_splits"):
        _group_folds(df, n_splits=4)


@pytest.mark.parametrize("n_splits", [0, 1, "5", True])
def test_group_folds_rejects_invalid_n_splits(n_splits: object) -> None:
    """Require an integer fold count of at least two."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2],
            "lat": [1.2, 1.2],
            "label": ["a", "b"],
        }
    )

    with pytest.raises(ValidationError, match="n_splits"):
        _group_folds(df, n_splits=cast(int, n_splits))


def test_group_folds_drops_missing_labels_and_coordinates_with_warnings() -> None:
    """Drop invalid rows and return assignments only for retained indices."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, None, 3.2],
            "lat": [1.2, 1.2, 1.2, 1.2],
            "label": ["a", None, "b", "b"],
        },
        index=["kept_a", "missing_label", "missing_coord", "kept_b"],
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assignment = _group_folds(df, n_splits=2)

    messages = [str(item.message) for item in caught]
    assert any("missing labels" in message for message in messages)
    assert any("missing lon/lat coordinates" in message for message in messages)
    assert assignment.index.tolist() == ["kept_a", "kept_b"]
```

- [ ] **Step 2: Add class-aware coverage tests**

```python
def test_group_folds_spreads_multiclass_labels_when_possible() -> None:
    """Use label_col generically and cover all classes in every fold when possible."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 2.2, 3.2, 4.2, 5.2, 6.2, 7.2, 8.2],
            "lat": [1.2] * 9,
            "label": ["a", "b", "c", "a", "b", "c", "a", "b", "c"],
        }
    )

    assignment = _group_folds(df, n_splits=3, random_state=7)
    labels_by_fold = df.join(assignment).groupby("_spatial_fold")["label"].agg(set)

    assert set(labels_by_fold.index) == {0, 1, 2}
    assert labels_by_fold.map(lambda labels: labels == {"a", "b", "c"}).all()


def test_group_folds_warns_when_class_cannot_cover_every_fold() -> None:
    """Warn but continue when a class appears in too few spatial grids."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 2.2, 3.2, 4.2],
            "lat": [1.2] * 5,
            "label": ["rare", "common", "common", "common", "common"],
        }
    )

    with pytest.warns(UserWarning, match="fewer spatial grids"):
        assignment = _group_folds(df, n_splits=3)

    assert set(assignment["_spatial_fold"]) == {0, 1, 2}
```

- [ ] **Step 3: Run the new tests and verify RED or GREEN**

Run:

```bash
conda run -n mapping pytest \
    tests/test_spatialSplit.py::test_group_folds_rejects_grid_count_smaller_than_n_splits \
    tests/test_spatialSplit.py::test_group_folds_rejects_invalid_n_splits \
    tests/test_spatialSplit.py::test_group_folds_drops_missing_labels_and_coordinates_with_warnings \
    tests/test_spatialSplit.py::test_group_folds_spreads_multiclass_labels_when_possible \
    tests/test_spatialSplit.py::test_group_folds_warns_when_class_cannot_cover_every_fold \
    -q
```

Expected: PASS if Task 2 already covered the behavior. If any fail, fix only the
behavior named by the failing test.

- [ ] **Step 4: Commit**

```bash
git add model0/utils/spatialSplit.py tests/test_spatialSplit.py
git commit -m "test: cover spatial fold validation and class coverage"
```

---

### Task 4: Add Region-Aware Fold Tests And Fixes

**Files:**
- Modify: `tests/test_spatialSplit.py`
- Modify: `model0/utils/spatialSplit.py` only if needed.

- [ ] **Step 1: Add region pair validation tests**

```python
def test_group_folds_rejects_partial_region_arguments(two_region_path: Path) -> None:
    """Require region_path and region_col to be provided together."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 2.2, 3.2],
            "lat": [1.2, 1.2, 1.2, 1.2],
            "label": ["a", "b", "a", "b"],
        }
    )

    with pytest.raises(ValidationError, match="provided together"):
        _group_folds(df, n_splits=2, region_path=two_region_path)
    with pytest.raises(ValidationError, match="provided together"):
        _group_folds(df, n_splits=2, region_col="region")
```

- [ ] **Step 2: Add region-aware assignment test**

```python
def test_group_folds_region_aware_balances_each_region_across_global_folds(
    two_region_path: Path,
) -> None:
    """Distribute grids from each matched region into the same global fold IDs."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 2.2, 10.2, 11.2, 12.2],
            "lat": [1.2] * 6,
            "label": ["a", "b", "a", "a", "b", "a"],
        }
    )

    assignment = _group_folds(
        df,
        n_splits=3,
        region_path=two_region_path,
        region_col="region",
    )
    combined = df.join(assignment)
    regions_by_fold = combined.assign(
        matched_region=combined["lon"].map(lambda lon: "Region_A" if lon < 10 else "Region_B")
    ).groupby("_spatial_fold")["matched_region"].agg(set)

    assert set(assignment["_spatial_fold"]) == {0, 1, 2}
    assert regions_by_fold.map(lambda regions: regions == {"Region_A", "Region_B"}).all()
```

- [ ] **Step 3: Add region-aware small-region warning test**

```python
def test_group_folds_region_aware_warns_when_region_has_too_few_grids(
    two_region_path: Path,
) -> None:
    """Warn when a region cannot contribute grids to every fold."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 10.2, 11.2, 12.2],
            "lat": [1.2, 1.2, 1.2, 1.2],
            "label": ["a", "a", "b", "a"],
        }
    )

    with pytest.warns(UserWarning, match="fewer than n_splits"):
        assignment = _group_folds(
            df,
            n_splits=3,
            region_path=two_region_path,
            region_col="region",
        )

    assert set(assignment["_spatial_fold"]) == {0, 1, 2}
```

- [ ] **Step 4: Run region-aware tests**

Run:

```bash
conda run -n mapping pytest \
    tests/test_spatialSplit.py::test_group_folds_rejects_partial_region_arguments \
    tests/test_spatialSplit.py::test_group_folds_region_aware_balances_each_region_across_global_folds \
    tests/test_spatialSplit.py::test_group_folds_region_aware_warns_when_region_has_too_few_grids \
    -q
```

Expected: PASS. If a test fails, adjust only the region-aware code path.

- [ ] **Step 5: Commit**

```bash
git add model0/utils/spatialSplit.py tests/test_spatialSplit.py
git commit -m "test: cover region-aware spatial fold groups"
```

---

### Task 5: Final Verification And Python Completion Review

**Files:**
- Review: `model0/utils/spatialSplit.py`
- Review: `tests/test_spatialSplit.py`
- Review: `docs/superpowers/specs/2026-06-15-spatial-fold-groups-design.md`

- [ ] **Step 1: Run focused spatial split tests**

Run:

```bash
conda run -n mapping pytest tests/test_spatialSplit.py -q
```

Expected: PASS.

- [ ] **Step 2: Run Ruff on changed Python files**

Run:

```bash
conda run -n mapping ruff check model0/utils/spatialSplit.py tests/test_spatialSplit.py
```

Expected: PASS.

- [ ] **Step 3: Run a focused API smoke check**

Run:

```bash
conda run -n mapping python - <<'PY'
import pandas as pd
from model0.utils.spatialSplit import SpatialSplitter

df = pd.DataFrame({
    "lon": [0.2, 1.2, 2.2, 3.2],
    "lat": [1.2, 1.2, 1.2, 1.2],
    "label": ["a", "b", "a", "b"],
})
assignment = SpatialSplitter(grid_size=1.0).group_folds(
    df,
    lon_col="lon",
    lat_col="lat",
    n_splits=2,
    label_col="label",
)
print(assignment)
assert list(assignment.columns) == ["_spatial_fold"]
assert set(assignment["_spatial_fold"]) == {0, 1}
PY
```

Expected: exit 0 and a two-fold `_spatial_fold` assignment printed.

- [ ] **Step 4: Python completion review**

Review changed Python files against the local Python skill checklist:

- Public method has a useful docstring.
- Existing `split()` behavior and tests are preserved.
- No project-specific labels such as `"background"` are used by fold logic.
- No new dependencies, CLI arguments, or hidden in-function configurable constants are introduced.
- Warnings and errors match the design.

- [ ] **Step 5: Final commit if any verification fixes were needed**

If Step 1-4 required changes:

```bash
git add model0/utils/spatialSplit.py tests/test_spatialSplit.py
git commit -m "fix: finalize spatial fold group assignment"
```

If no changes were needed, do not create an empty commit.
