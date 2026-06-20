# SpatialSplitter Region-Aware Grid Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `SpatialSplitter` optionally region-aware at construction time, assign each grid to the largest-overlap region, use region-stratified split/fold behavior, and update model0 loading to use the new API.

**Architecture:** Keep `model0/utils/spatialSplit.py` as the spatial splitting module, but move region configuration to `SpatialSplitter.__init__`. Reuse the current grid ID column (`_GROUP_COL`) as the atomic split/fold unit, reuse `_ASSIGNED_REGION_COL` as the region stratification pool, and replace centroid region matching with DuckDB grid-polygon intersection area ranking. `model0/data_loader.py` should construct one region-aware splitter and accept fold-assignment subsets by filtering the final training frame before adding the group column.

**Tech Stack:** Python 3.12, pandas, NumPy, Pydantic v2, DuckDB spatial, scikit-learn `GroupShuffleSplit`, pytest, ruff, Conda environment `mapping2`.

---

## File Structure

- Modify `model0/utils/spatialSplit.py`: public `SpatialSplitter` API, Pydantic config models, grid polygon table construction, DuckDB largest-area region assignment, region-stratified split pools, `assign_folds()` replacement for `group_folds()`, and removal of `region_simplify_tolerance`.
- Modify `model0/data_loader.py`: construct a region-aware splitter, call `assign_folds()`, validate fold-assignment subsets, filter `train_df` before adding the group column.
- Modify `tests/test_spatialSplit.py`: update API/signature tests, replace `group_folds` tests with `assign_folds`, add largest-area overlay and region-stratified split tests, remove/replace `split(group=...)` tests.
- Modify `tests/test_data_loader.py`: update `FakeSpatialSplitter` signatures, verify region-aware loader construction, verify `assign_folds()` calls, add train filtering for fold-assignment subsets.
- Modify `tests/test_data_loader_api.py`: assert loader uses `assign_folds()` and no longer uses `group_folds()`.
- Modify `tests/test_spatialSplitter_demo.py`: update example code to constructor-level region config and `assign_folds()` subset filtering.

Do not modify unrelated dirty files currently present in the worktree, especially `model0/data_clean.py`, `model0/main.py`, or `tests/test_data_clean.py`, unless the user explicitly changes scope.

---

### Task 1: Update SpatialSplitter API Tests First

**Files:**
- Modify: `tests/test_spatialSplit.py`

- [ ] **Step 1: Keep existing direct imports until overlay tests are introduced**

Leave the current import block unchanged in this task:

```python
from model0.utils.spatialSplit import (
    SpatialSplitter,
    _add_projected_grid_coordinates_duckdb,
    _assign_region_by_grid_centroid_duckdb,
)
```

The area-overlay helper imports are added in Task 3, immediately before tests that need them. This keeps the Task 1 API tests importable while implementation is still old.

- [ ] **Step 2: Replace the test helper that calls `group_folds()`**

In `tests/test_spatialSplit.py`, replace the existing `_group_folds()` helper with:

```python
def _assign_folds(
    df: pd.DataFrame,
    *,
    grid_size: float = 1.0,
    crs: int | None = None,
    region_path: Path | None = None,
    region_col: str | None = None,
    **overrides: object,
) -> pd.Series:
    """Call SpatialSplitter.assign_folds with concise defaults."""
    kwargs = {
        "lon_col": "lon",
        "lat_col": "lat",
        "n_splits": 4,
        "label_col": "label",
        "random_state": 42,
    }
    kwargs.update(overrides)
    return SpatialSplitter(
        grid_size=grid_size,
        crs=crs,
        region_path=region_path,
        region_col=region_col,
    ).assign_folds(df, **kwargs)
```

- [ ] **Step 3: Update the `_split()` helper to support constructor-level region config**

Replace the existing `_split()` helper with:

```python
def _split(
    df: pd.DataFrame,
    *,
    grid_size: float = 1.0,
    crs: int | None = None,
    region_path: Path | None = None,
    region_col: str | None = None,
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
    return SpatialSplitter(
        grid_size=grid_size,
        crs=crs,
        region_path=region_path,
        region_col=region_col,
    ).split(df, **kwargs)
```

- [ ] **Step 4: Update the `_fold_config()` helper**

Replace `_fold_config()` with:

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
    splitter = SpatialSplitter(
        grid_size=grid_size,
        crs=crs,
        region_path=region_path,
        region_col=region_col,
    )
    return split_module._SpatialFoldConfig(
        df=df.assign(label="label"),
        lon_col=lon_col,
        lat_col=lat_col,
        n_splits=2,
        label_col="label",
        region_col=splitter.region_col,
        region_path=splitter.region_path,
        grid_size=splitter.grid_size,
        crs=splitter.crs,
        x_origin=splitter.x_origin,
        y_origin=splitter.y_origin,
    )
```

- [ ] **Step 5: Replace constructor signature test**

Replace `test_spatial_splitter_constructor_owns_grid_definition()` with:

```python
def test_spatial_splitter_constructor_owns_grid_and_region_definition() -> None:
    """Keep reusable grid and optional region settings on the splitter constructor."""
    signature = inspect.signature(SpatialSplitter)
    assert list(signature.parameters) == [
        "grid_size",
        "crs",
        "region_path",
        "region_col",
    ]
    assert signature.parameters["crs"].default is None
    assert signature.parameters["region_path"].default is None
    assert signature.parameters["region_col"].default is None
```

- [ ] **Step 6: Replace split signature test**

Replace `test_spatial_split_method_exposes_per_split_options()` with:

```python
def test_spatial_split_method_exposes_per_split_options() -> None:
    """Expose split-specific options without caller-provided group pools."""
    signature = inspect.signature(SpatialSplitter.split)
    assert list(signature.parameters) == [
        "self",
        "df",
        "lon_col",
        "lat_col",
        "test_size",
        "random_state",
        "label_col",
        "keep_grid_id",
        "drop_na_coords",
        "buffer_distance",
    ]
    assert "grid_size" not in signature.parameters
    assert "crs" not in signature.parameters
    assert "group" not in signature.parameters
    assert signature.parameters["label_col"].default is None
    assert signature.parameters["keep_grid_id"].default is False
    assert signature.parameters["drop_na_coords"].default is True
    assert signature.parameters["buffer_distance"].default is None
```

- [ ] **Step 7: Replace fold method signature test**

Replace `test_group_folds_method_exposes_fold_options()` with:

```python
def test_assign_folds_method_exposes_fold_options() -> None:
    """Expose spatial fold assignment options without region path arguments."""
    signature = inspect.signature(SpatialSplitter.assign_folds)
    assert list(signature.parameters) == [
        "self",
        "df",
        "lon_col",
        "lat_col",
        "n_splits",
        "label_col",
        "random_state",
        "drop_na_coords",
    ]
    assert signature.parameters["random_state"].default == 42
    assert signature.parameters["drop_na_coords"].default is True
    assert not hasattr(SpatialSplitter, "group_folds")
```

- [ ] **Step 8: Add constructor-level region validation tests**

Add these tests near the constructor validation tests:

```python
def test_constructor_requires_region_arguments_together(two_region_path: Path) -> None:
    """Require constructor-level region_path and region_col as a pair."""
    with pytest.raises(ValidationError, match="provided together"):
        SpatialSplitter(grid_size=1.0, region_path=two_region_path)
    with pytest.raises(ValidationError, match="provided together"):
        SpatialSplitter(grid_size=1.0, region_col="region")


@pytest.mark.parametrize("region_col", ["", "   "])
def test_constructor_rejects_blank_region_col(
    two_region_path: Path,
    region_col: str,
) -> None:
    """Reject blank region attribute names at construction time."""
    with pytest.raises(ValidationError, match="region_col"):
        SpatialSplitter(
            grid_size=1.0,
            region_path=two_region_path,
            region_col=region_col,
        )
```

- [ ] **Step 9: Rename existing fold tests from group wording to assign wording**

Use this mechanical replacement in `tests/test_spatialSplit.py`:

```bash
perl -0pi -e 's/test_group_folds_/test_assign_folds_/g; s/_group_folds\(/_assign_folds(/g; s/group_folds/assign_folds/g; s/Group folds/Assign folds/g' tests/test_spatialSplit.py
```

Then manually inspect the changed tests and keep human-readable docstrings accurate.

- [ ] **Step 10: Run API tests and confirm RED**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_spatialSplit.py::test_spatial_splitter_constructor_owns_grid_and_region_definition \
  tests/test_spatialSplit.py::test_spatial_split_method_exposes_per_split_options \
  tests/test_spatialSplit.py::test_assign_folds_method_exposes_fold_options \
  tests/test_spatialSplit.py::test_constructor_requires_region_arguments_together \
  -q
```

Expected: failures because `SpatialSplitter` has the old constructor, `split()` still exposes `group`, and `assign_folds()` does not exist.

### Task 2: Implement Constructor-Level Region Config And Method Rename

**Files:**
- Modify: `model0/utils/spatialSplit.py`
- Test: `tests/test_spatialSplit.py`

- [ ] **Step 1: Update imports**

In `model0/utils/spatialSplit.py`, change:

```python
from typing import Annotated, Any, Self, cast
```

to:

```python
from typing import Annotated, Any, Self
```

- [ ] **Step 2: Add region fields to `_SpatialSplitterConfig`**

Replace `_SpatialSplitterConfig` with:

```python
class _SpatialSplitterConfig(BaseModel):
    """Validated reusable grid and optional region configuration."""

    model_config = ConfigDict(strict=True)

    grid_size: float = Field(gt=0, allow_inf_nan=False)
    crs: Annotated[int, Field(ge=1)] | None = None
    region_path: FilePath | None = Field(default=None, strict=False)
    region_col: str | None = Field(default=None, pattern=r"\S")

    @model_validator(mode="after")
    def _validate_region_contract(self) -> Self:
        """Require region path and attribute name as a pair."""
        if (self.region_path is None) != (self.region_col is None):
            raise ValueError("region_path and region_col must be provided together.")
        return self
```

- [ ] **Step 3: Remove caller-provided group configuration from `_SpatialSplitConfig`**

In `_SpatialSplitConfig`:

1. Delete this field:

```python
group: str | None = Field(default=None, pattern=r"\S")
```

2. Add these fields after `drop_na_coords`:

```python
region_path: FilePath | None = Field(default=None, strict=False)
region_col: str | None = Field(default=None, pattern=r"\S")
```

3. In `_validate_dataframe_contract()`, replace:

```python
required_columns = [self.lon_col, self.lat_col]
if self.group is not None:
    required_columns.append(self.group)
if self.label_col is not None:
    required_columns.append(self.label_col)
```

with:

```python
required_columns = [self.lon_col, self.lat_col]
if self.label_col is not None:
    required_columns.append(self.label_col)
```

4. Delete the block that checks `missing_group`.

- [ ] **Step 4: Remove `region_simplify_tolerance` from `_SpatialFoldConfig`**

In `_SpatialFoldConfig`, delete this field:

```python
region_simplify_tolerance: float | None = Field(
    default=None,
    ge=0,
    allow_inf_nan=False,
)
```

Keep `region_path` and `region_col` fields because they now receive constructor-level values from `SpatialSplitter`.

- [ ] **Step 5: Update `SpatialSplitter.__init__`**

Replace the constructor with:

```python
def __init__(
    self,
    grid_size: float,
    crs: int | None = None,
    region_path: str | Path | None = None,
    region_col: str | None = None,
) -> None:
    config = _SpatialSplitterConfig(
        grid_size=grid_size,
        crs=crs,
        region_path=region_path,
        region_col=region_col,
    )
    self.grid_size = config.grid_size
    self.crs = config.crs
    self.region_path = config.region_path
    self.region_col = config.region_col
    self.x_origin = _LON_ORIGIN if self.crs is None else 0.0
    self.y_origin = _LAT_ORIGIN if self.crs is None else 0.0
```

- [ ] **Step 6: Update `SpatialSplitter.split()` signature and config construction**

In `SpatialSplitter.split()`:

1. Delete the `group` parameter.
2. Delete `group=group` from `_SpatialSplitConfig(...)`.
3. Add constructor-level region fields to `_SpatialSplitConfig(...)`:

```python
region_path=self.region_path,
region_col=self.region_col,
```

The signature should be:

```python
def split(
    self,
    df: Any,
    lon_col: str,
    lat_col: str,
    *,
    test_size: int | float = 0.2,
    random_state: int = 42,
    label_col: str | None = None,
    keep_grid_id: bool = False,
    drop_na_coords: bool = True,
    buffer_distance: float | None = None,
) -> tuple[Any, Any]:
```

- [ ] **Step 7: Rename `group_folds()` to `assign_folds()` and remove method-level region args**

Replace the method declaration and `_SpatialFoldConfig(...)` call with:

```python
def assign_folds(
    self,
    df: Any,
    lon_col: str,
    lat_col: str,
    n_splits: int,
    label_col: str,
    *,
    random_state: int = 42,
    drop_na_coords: bool = True,
) -> Any:
    """Return row-indexed spatial fold assignments by reusable grids."""
    config = _SpatialFoldConfig(
        df=df,
        lon_col=lon_col,
        lat_col=lat_col,
        n_splits=n_splits,
        label_col=label_col,
        random_state=random_state,
        drop_na_coords=drop_na_coords,
        region_path=self.region_path,
        region_col=self.region_col,
        grid_size=self.grid_size,
        crs=self.crs,
        x_origin=self.x_origin,
        y_origin=self.y_origin,
    )
```

Do not leave a `group_folds` alias.

- [ ] **Step 8: Temporarily keep old centroid region helper calls inside `assign_folds()`**

Keep this existing body inside `assign_folds()` for now so non-region fold tests can start passing while Task 3 replaces the helper:

```python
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

This temporary state is removed in Task 3.

- [ ] **Step 9: Run API tests and confirm GREEN for constructor/method signatures**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_spatialSplit.py::test_spatial_splitter_constructor_owns_grid_and_region_definition \
  tests/test_spatialSplit.py::test_spatial_split_method_exposes_per_split_options \
  tests/test_spatialSplit.py::test_assign_folds_method_exposes_fold_options \
  tests/test_spatialSplit.py::test_constructor_requires_region_arguments_together \
  tests/test_spatialSplit.py::test_constructor_rejects_blank_region_col \
  -q
```

Expected: all selected tests pass.

- [ ] **Step 10: Commit Task 2**

Run:

```bash
git add model0/utils/spatialSplit.py tests/test_spatialSplit.py
git commit -m "refactor: move spatial region config to splitter"
```

### Task 3: Replace Centroid Region Matching With Largest-Area Grid Overlay

**Files:**
- Modify: `model0/utils/spatialSplit.py`
- Modify: `tests/test_spatialSplit.py`

- [ ] **Step 1: Update direct imports for the new region helper names**

In `tests/test_spatialSplit.py`, replace the import block:

```python
from model0.utils.spatialSplit import (
    SpatialSplitter,
    _add_projected_grid_coordinates_duckdb,
    _assign_region_by_grid_centroid_duckdb,
)
```

with:

```python
from model0.utils.spatialSplit import (
    SpatialSplitter,
    _add_projected_grid_coordinates_duckdb,
    _assign_region_by_grid_area_duckdb,
    _build_grid_polygon_table,
)
```

- [ ] **Step 2: Add a largest-area test that fails under centroid matching**

In `tests/test_spatialSplit.py`, replace `test_assigns_grid_centers_to_expected_regions()` with:

```python
def test_assigns_grid_to_largest_overlap_region(tmp_path: Path) -> None:
    """Assign a grid by largest overlapping area instead of centroid containment."""
    region_path = _write_regions(
        tmp_path,
        [
            ("Region_A", _rectangle_polygon(0.45, 0.45, 0.55, 0.55)),
            ("Region_B", _rectangle_polygon(0, 0, 1, 1)),
        ],
    )
    df = pd.DataFrame({"lon": [0.2], "lat": [0.2]})
    config = _fold_config(df, region_path)
    data = _generate_grid(_prepare_input_dataframe(config.df, config), config)
    grid_table = _build_grid_polygon_table(data, config)

    grid_region = _assign_region_by_grid_area_duckdb(
        grid_table,
        config,
    ).set_index("_spatialsplit_group")

    assert grid_region.loc["180_90", "_spatialsplit_region"] == "Region_B"
```

- [ ] **Step 3: Replace the multiple-match warning test**

Replace `test_multiple_region_matches_warn_and_choose_sorted_first()` with:

```python
def test_largest_area_ties_warn_and_choose_sorted_first(tmp_path: Path) -> None:
    """Warn on equal largest overlaps and pick the alphabetically first region."""
    region_path = _write_regions(
        tmp_path,
        [
            ("Region_B", _rectangle_polygon(0, 0, 1, 1)),
            ("Region_A", _rectangle_polygon(0, 0, 1, 1)),
        ],
    )
    df = pd.DataFrame({"lon": [0.2], "lat": [0.2]})
    config = _fold_config(df, region_path)
    data = _generate_grid(_prepare_input_dataframe(config.df, config), config)
    grid_table = _build_grid_polygon_table(data, config)

    with pytest.warns(UserWarning, match="largest-area"):
        grid_region = _assign_region_by_grid_area_duckdb(
            grid_table,
            config,
        )

    assert grid_region.loc[0, "_spatialsplit_region"] == "Region_A"
```

- [ ] **Step 4: Run new overlay tests and confirm RED**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_spatialSplit.py::test_assigns_grid_to_largest_overlap_region \
  tests/test_spatialSplit.py::test_largest_area_ties_warn_and_choose_sorted_first \
  -q
```

Expected: failures during import or test execution because `_build_grid_polygon_table` and `_assign_region_by_grid_area_duckdb` do not exist.

- [ ] **Step 5: Add grid polygon table column constants**

In `model0/utils/spatialSplit.py`, add these constants after `_CENTER_Y_COL`:

```python
_GRID_MIN_X_COL = "_spatialsplit_grid_min_x"
_GRID_MIN_Y_COL = "_spatialsplit_grid_min_y"
_GRID_MAX_X_COL = "_spatialsplit_grid_max_x"
_GRID_MAX_Y_COL = "_spatialsplit_grid_max_y"
```

Add those four names to `_INTERNAL_RESERVED_COLUMNS`.

- [ ] **Step 6: Add `_build_grid_polygon_table()`**

Add this function where `_build_grid_center_table()` currently lives:

```python
def _build_grid_polygon_table(
    data: Any,
    config: Any,
) -> Any:
    """Return one grid bounding box row per unique spatial group."""
    grid_table = data[[_GROUP_COL, _X_BIN_COL, _Y_BIN_COL]].drop_duplicates()
    grid_table = grid_table.copy()

    min_x = config.x_origin + grid_table[_X_BIN_COL] * config.grid_size
    max_x = min_x + config.grid_size
    min_y = config.y_origin + grid_table[_Y_BIN_COL] * config.grid_size
    max_y = min_y + config.grid_size

    if config.crs is None:
        min_x = np.maximum(min_x, -180)
        max_x = np.minimum(max_x, 180)
        min_y = np.maximum(min_y, -90)
        max_y = np.minimum(max_y, 90)

    grid_table[_GRID_MIN_X_COL] = min_x
    grid_table[_GRID_MIN_Y_COL] = min_y
    grid_table[_GRID_MAX_X_COL] = max_x
    grid_table[_GRID_MAX_Y_COL] = max_y
    return grid_table[
        [
            _GROUP_COL,
            _GRID_MIN_X_COL,
            _GRID_MIN_Y_COL,
            _GRID_MAX_X_COL,
            _GRID_MAX_Y_COL,
        ]
    ]
```

- [ ] **Step 7: Replace centroid helper with area helper**

Rename `_assign_region_by_grid_centroid_duckdb()` to `_assign_region_by_grid_area_duckdb()` and replace its SQL body with this function:

```python
def _assign_region_by_grid_area_duckdb(
    grid_table: Any,
    config: Any,
) -> Any:
    """Read regions and assign each grid polygon to its largest-overlap region."""
    q_group = _quote_ident(_GROUP_COL)
    q_min_x = _quote_ident(_GRID_MIN_X_COL)
    q_min_y = _quote_ident(_GRID_MIN_Y_COL)
    q_max_x = _quote_ident(_GRID_MAX_X_COL)
    q_max_y = _quote_ident(_GRID_MAX_Y_COL)
    q_region = _quote_ident(config.region_col)
    path = str(config.region_path)
    target_crs = _target_crs_name(config)

    con = duckdb.connect(database=":memory:")
    try:
        _load_duckdb_spatial(con)
        metadata_row = con.execute(
            """
            SELECT
                list_contains(list_transform(layers[1].fields, f -> f.name), ?),
                layers[1].geometry_fields[1].name,
                COALESCE(
                    layers[1].geometry_fields[1].crs.auth_name || ':'
                    || layers[1].geometry_fields[1].crs.auth_code,
                    layers[1].geometry_fields[1].crs.wkt
                )
            FROM ST_Read_Meta(?)
            """,
            [config.region_col, path],
        ).fetchone()
        if metadata_row is None:
            raise ValueError("Region file metadata could not be read.")
        has_region_col, geom_col, source_crs = metadata_row

        if not has_region_col:
            raise ValueError(
                f"region_col {config.region_col!r} not found in region file."
            )
        if not geom_col:
            raise ValueError("Region file must contain a geometry column.")
        if not source_crs:
            raise ValueError("Region file must define an explicit CRS.")
        has_geojson_crs = config.region_path.suffix.lower() not in (
            ".geojson",
            ".json",
        )
        if not has_geojson_crs:
            geojson_crs_row = con.execute(
                r"""SELECT regexp_matches(content, '"crs"\s*:') FROM read_text(?)""",
                [path],
            ).fetchone()
            has_geojson_crs = bool(geojson_crs_row is not None and geojson_crs_row[0])
        if not has_geojson_crs:
            raise ValueError("Region file must define an explicit CRS.")

        con.register("grid_polygons", grid_table)
        q_geom = _quote_ident(geom_col)
        sql = f"""
            WITH
            grids AS (
                SELECT
                    {q_group} AS spatial_group_value,
                    ST_MakeEnvelope(
                        {q_min_x},
                        {q_min_y},
                        {q_max_x},
                        {q_max_y}
                    ) AS grid_geom
                FROM grid_polygons
                WHERE {q_min_x} < {q_max_x}
                    AND {q_min_y} < {q_max_y}
            ),
            regions AS (
                SELECT
                    {q_region} AS region_value,
                    ST_Transform({q_geom}, ?, ?, true) AS region_geom
                FROM ST_Read(?)
                WHERE {q_region} IS NOT NULL
            ),
            areas AS (
                SELECT
                    g.spatial_group_value,
                    r.region_value,
                    ST_Area(
                        ST_Intersection(g.grid_geom, r.region_geom)
                    ) AS overlap_area
                FROM grids g
                JOIN regions r
                    ON ST_Intersects(r.region_geom, g.grid_geom)
            ),
            positive_areas AS (
                SELECT *
                FROM areas
                WHERE overlap_area > 0
            ),
            maxed AS (
                SELECT
                    *,
                    MAX(overlap_area) OVER (
                        PARTITION BY spatial_group_value
                    ) AS max_overlap_area
                FROM positive_areas
            ),
            ties AS (
                SELECT
                    spatial_group_value,
                    COUNT(*) AS n_largest_area_matches
                FROM maxed
                WHERE overlap_area = max_overlap_area
                GROUP BY spatial_group_value
            ),
            ranked AS (
                SELECT
                    m.spatial_group_value,
                    m.region_value,
                    t.n_largest_area_matches,
                    ROW_NUMBER() OVER (
                        PARTITION BY m.spatial_group_value
                        ORDER BY m.overlap_area DESC, m.region_value ASC
                    ) AS rn
                FROM maxed m
                JOIN ties t
                    ON m.spatial_group_value = t.spatial_group_value
            )
            SELECT
                spatial_group_value AS {q_group},
                region_value AS {_quote_ident(_ASSIGNED_REGION_COL)},
                n_largest_area_matches
            FROM ranked
            WHERE rn = 1
        """
        grid_region = con.execute(sql, [source_crs, target_crs, path]).fetchdf()
    finally:
        con.close()

    if grid_region.empty:
        return pd.DataFrame(columns=[_GROUP_COL, _ASSIGNED_REGION_COL])

    tied = grid_region["n_largest_area_matches"] > 1
    if tied.any():
        sample_groups = grid_region.loc[tied, _GROUP_COL].head(5).tolist()
        warnings.warn(
            "Found multiple largest-area region matches for "
            f"{int(tied.sum())} grid polygons; selected the first region after "
            f"sorting by {config.region_col}. Sample groups: {sample_groups}.",
            UserWarning,
            stacklevel=2,
        )
    return grid_region[[_GROUP_COL, _ASSIGNED_REGION_COL]]
```

- [ ] **Step 8: Remove obsolete centroid helpers**

Delete these functions entirely:

```python
_build_grid_center_table
_compute_clipped_lonlat_grid_center
_region_geometry_expression
```

`_build_grid_center_table()` and `_compute_clipped_lonlat_grid_center()` are replaced by `_build_grid_polygon_table()`. `_region_geometry_expression()` is no longer used after Step 7 and `region_simplify_tolerance` is intentionally removed.

Keep `_CENTER_X_COL` and `_CENTER_Y_COL` in `_INTERNAL_RESERVED_COLUMNS` for this migration so existing reserved-name collision tests and backwards-protection for formerly internal columns remain stable. They can be removed in a separate cleanup only if tests and compatibility policy are updated intentionally.

- [ ] **Step 9: Add a shared region assignment helper**

Add this helper after `_assign_region_by_grid_area_duckdb()`:

```python
def _add_region_assignments_if_configured(
    data: Any,
    config: Any,
) -> Any:
    """Attach largest-overlap region assignments when the splitter has regions."""
    if config.region_path is None:
        return data

    grid_table = _build_grid_polygon_table(data, config)
    grid_region = _assign_region_by_grid_area_duckdb(grid_table, config)
    return _merge_region_assignments(data, grid_region, config)
```

- [ ] **Step 10: Use the shared helper in `split()` and `assign_folds()`**

In `SpatialSplitter.split()`, change:

```python
data = _prepare_input_dataframe(config.df, config)
data = _generate_grid(data, config)
train_ids, test_ids = _split_by_group_pool(data, config)
```

to:

```python
data = _prepare_input_dataframe(config.df, config)
data = _generate_grid(data, config)
data = _add_region_assignments_if_configured(data, config)
train_ids, test_ids = _split_by_group_pool(data, config)
```

In `SpatialSplitter.assign_folds()`, replace the temporary centroid block from Task 2 with:

```python
data = _prepare_input_dataframe(config.df, config)
data = _generate_grid(data, config)
data = _add_region_assignments_if_configured(data, config)
grid_metadata = _build_fold_grid_metadata(data, config)
grid_folds = _assign_spatial_fold_groups(grid_metadata, config)
_warn_about_fold_class_coverage(grid_metadata, grid_folds, config)
return _expand_fold_assignments(data, grid_folds)
```

- [ ] **Step 11: Update internal reserved name test**

In `tests/test_spatialSplit.py`, add these names to `test_rejects_input_columns_that_use_internal_reserved_names`:

```python
"_spatialsplit_grid_min_x",
"_spatialsplit_grid_min_y",
"_spatialsplit_grid_max_x",
"_spatialsplit_grid_max_y",
```

- [ ] **Step 12: Run overlay tests and confirm GREEN**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_spatialSplit.py::test_assigns_grid_to_largest_overlap_region \
  tests/test_spatialSplit.py::test_largest_area_ties_warn_and_choose_sorted_first \
  tests/test_spatialSplit.py::test_rejects_input_columns_that_use_internal_reserved_names \
  -q
```

Expected: all selected tests pass.

- [ ] **Step 13: Commit Task 3**

Run:

```bash
git add model0/utils/spatialSplit.py tests/test_spatialSplit.py
git commit -m "feat: assign grid regions by overlap area"
```

### Task 4: Implement Region-Stratified `split()`

**Files:**
- Modify: `model0/utils/spatialSplit.py`
- Modify: `tests/test_spatialSplit.py`

- [ ] **Step 1: Delete old `split(group=...)` validation tests**

Remove these tests from `tests/test_spatialSplit.py` because caller-provided group pools are no longer supported:

```text
test_rejects_blank_group
test_rejects_missing_group_column
test_rejects_missing_group_values
test_missing_group_on_dropped_coordinate_row_is_ignored
test_missing_group_on_dropped_label_row_is_ignored
test_group_column_splits_each_group_independently
test_group_categorical_ignores_unused_categories_without_future_warning
test_integer_test_size_cannot_consume_all_column_groups
test_each_multi_grid_group_has_train_and_test_groups
test_integer_test_size_controls_test_group_count_per_dataframe_group
test_single_grid_group_goes_to_test_with_warning
```

- [ ] **Step 2: Add a test that `group=` is no longer accepted**

Add this test near `test_rejects_hidden_configuration_keywords`:

```python
def test_split_rejects_removed_group_keyword(many_grid_df: pd.DataFrame) -> None:
    """Reject removed caller-provided group pools at the split API boundary."""
    with pytest.raises(TypeError, match="group"):
        _split(many_grid_df, group="split_region")
```

- [ ] **Step 3: Add region-stratified split tests**

Add these tests near the current split behavior tests:

```python
def test_region_split_stratifies_each_region_when_possible(
    two_region_path: Path,
) -> None:
    """Use constructor-level regions as split pools while keeping grid isolation."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 2.2, 10.2, 11.2, 12.2],
            "lat": [1.2] * 6,
            "expected_region": [
                "Region_A",
                "Region_A",
                "Region_A",
                "Region_B",
                "Region_B",
                "Region_B",
            ],
        }
    )

    train_df, test_df = _split(
        df,
        region_path=two_region_path,
        region_col="region",
        test_size=1,
    )

    assert set(train_df["expected_region"]) == {"Region_A", "Region_B"}
    assert set(test_df["expected_region"]) == {"Region_A", "Region_B"}
    assert test_df.groupby("expected_region")["lon"].nunique().to_dict() == {
        "Region_A": 1,
        "Region_B": 1,
    }
    _assert_core_split_invariants(train_df, test_df)
```

```python
def test_region_split_assigns_unsplittable_region_to_test(
    tmp_path: Path,
) -> None:
    """Put a region entirely in test when its grid pool cannot be split."""
    region_path = _write_regions(
        tmp_path,
        [
            ("Tiny", _rectangle_polygon(0, 0, 1, 10)),
            ("Wide", _rectangle_polygon(10, 0, 20, 10)),
        ],
    )
    df = pd.DataFrame(
        {
            "lon": [0.2, 10.2, 11.2, 12.2],
            "lat": [1.2, 1.2, 1.2, 1.2],
            "expected_region": ["Tiny", "Wide", "Wide", "Wide"],
        }
    )

    with pytest.warns(UserWarning, match="single spatial grid"):
        train_df, test_df = _split(
            df,
            region_path=region_path,
            region_col="region",
            test_size=1,
        )

    assert "Tiny" not in set(train_df["expected_region"])
    assert set(test_df.loc[test_df["expected_region"] == "Tiny", "lon"]) == {0.2}
    assert not train_df.empty
    assert not test_df.empty
    _assert_core_split_invariants(train_df, test_df)
```

```python
def test_region_split_drops_unmatched_grids_with_warning(tmp_path: Path) -> None:
    """Drop split rows whose grids do not overlap any configured region."""
    region_path = _write_regions(
        tmp_path,
        [("Region_A", _rectangle_polygon(0, 0, 10, 10))],
    )
    df = pd.DataFrame(
        {
            "lon": [1.2, 2.2, 30.2],
            "lat": [1.2, 1.2, 1.2],
        },
        index=["matched_a", "matched_b", "unmatched"],
    )

    with pytest.warns(UserWarning, match="unmatched"):
        train_df, test_df = _split(
            df,
            region_path=region_path,
            region_col="region",
            test_size=1,
        )

    assert set(train_df.index) | set(test_df.index) == {"matched_a", "matched_b"}
    _assert_core_split_invariants(train_df, test_df)
```

- [ ] **Step 4: Run new split tests and confirm RED for stratification**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_spatialSplit.py::test_split_rejects_removed_group_keyword \
  tests/test_spatialSplit.py::test_region_split_stratifies_each_region_when_possible \
  tests/test_spatialSplit.py::test_region_split_assigns_unsplittable_region_to_test \
  tests/test_spatialSplit.py::test_region_split_drops_unmatched_grids_with_warning \
  -q
```

Expected: `group` rejection should pass after Task 2; region split stratification should fail or behave globally until `_split_by_group_pool()` is updated.

- [ ] **Step 5: Update `_split_by_group_pool()` to use region pools**

Replace `_split_by_group_pool()` with:

```python
def _split_by_group_pool(
    data: Any,
    config: _SpatialSplitConfig,
) -> tuple[list[Any], list[Any]]:
    """Split internal row IDs by grid, optionally stratified by assigned region."""
    rng = np.random.default_rng(config.random_state)
    train_ids: list[Any] = []
    test_ids: list[Any] = []

    if config.region_path is None:
        pools = [(None, data)]
    else:
        pools = list(data.groupby(_ASSIGNED_REGION_COL, sort=True))

    for pool_value, pool_data in pools:
        n_pool_groups = int(pool_data[_GROUP_COL].nunique())

        if n_pool_groups == 1:
            if config.region_path is None:
                message = (
                    "The global split pool has a single spatial grid; all rows "
                    "were assigned to test."
                )
            else:
                message = (
                    f"Region {pool_value!r} has a single spatial grid; all rows "
                    "for that region were assigned to test."
                )
            warnings.warn(message, UserWarning, stacklevel=2)
            test_ids.extend(pool_data[_INTERNAL_ID_COL].tolist())
            continue

        if _pool_test_size_leaves_empty(n_pool_groups, config.test_size):
            if config.region_path is not None:
                warnings.warn(
                    f"Region {pool_value!r} has {n_pool_groups} spatial grids; "
                    f"test_size={config.test_size} would leave an empty train "
                    "or test side, so all rows for that region were assigned "
                    "to test.",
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

- [ ] **Step 6: Add `_pool_test_size_leaves_empty()`**

Add this helper immediately before `_validate_group_pool_test_size()`:

```python
def _pool_test_size_leaves_empty(
    n_group_pool_groups: int,
    test_size: int | float,
) -> bool:
    """Return whether a pool-level split would leave train or test empty."""
    n_test_groups = (
        test_size
        if isinstance(test_size, int)
        else int(math.ceil(n_group_pool_groups * test_size))
    )
    return n_test_groups >= n_group_pool_groups or n_test_groups <= 0
```

Then simplify `_validate_group_pool_test_size()` to call it or leave its existing message logic intact. If simplifying, keep both current error messages for pure global splits.

- [ ] **Step 7: Rename the lon/lat edge-bin test away from center wording**

In `tests/test_spatialSplit.py`, rename:

```python
def test_lonlat_partial_last_bin_centers_stay_inside_bounds() -> None:
    """Keep partial edge-bin centroids inside valid lon/lat bounds."""
```

to:

```python
def test_lonlat_partial_last_bins_stay_inside_bounds() -> None:
    """Keep partial edge-bin grid handling inside valid lon/lat bounds."""
```

No assertion changes are needed.

- [ ] **Step 8: Run split tests and confirm GREEN**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_spatialSplit.py::test_split_rejects_removed_group_keyword \
  tests/test_spatialSplit.py::test_group_none_splits_all_grids_globally \
  tests/test_spatialSplit.py::test_integer_test_size_cannot_consume_all_global_groups \
  tests/test_spatialSplit.py::test_region_split_stratifies_each_region_when_possible \
  tests/test_spatialSplit.py::test_region_split_assigns_unsplittable_region_to_test \
  tests/test_spatialSplit.py::test_region_split_drops_unmatched_grids_with_warning \
  -q
```

Expected: all selected tests pass.

- [ ] **Step 9: Commit Task 4**

Run:

```bash
git add model0/utils/spatialSplit.py tests/test_spatialSplit.py
git commit -m "feat: stratify spatial splits by region"
```

### Task 5: Complete `assign_folds()` Test Migration

**Files:**
- Modify: `tests/test_spatialSplit.py`
- Modify: `model0/utils/spatialSplit.py`

- [ ] **Step 1: Update constructor-level region fold tests**

In the migrated assign-fold tests, change calls that still pass method-level region arguments.

For the partial-argument test, replace the old method-level test with:

```python
def test_assign_folds_uses_constructor_region_arguments(
    two_region_path: Path,
) -> None:
    """Do not expose region_path or region_col on assign_folds itself."""
    signature = inspect.signature(SpatialSplitter.assign_folds)
    assert "region_path" not in signature.parameters
    assert "region_col" not in signature.parameters
    assert "region_simplify_tolerance" not in signature.parameters

    splitter = SpatialSplitter(
        grid_size=1.0,
        region_path=two_region_path,
        region_col="region",
    )
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 10.2, 11.2],
            "lat": [1.2, 1.2, 1.2, 1.2],
            "label": ["a", "b", "a", "b"],
        }
    )

    assignment = splitter.assign_folds(
        df,
        lon_col="lon",
        lat_col="lat",
        n_splits=2,
        label_col="label",
    )

    assert set(assignment) == {0, 1}
```

- [ ] **Step 2: Update region-aware balance test**

Replace the body of `test_assign_folds_region_aware_balances_each_region_across_global_folds()` with:

```python
df = pd.DataFrame(
    {
        "lon": [0.2, 1.2, 2.2, 10.2, 11.2, 12.2],
        "lat": [1.2] * 6,
        "label": ["a", "b", "a", "a", "b", "a"],
    }
)

assignment = _assign_folds(
    df,
    n_splits=3,
    region_path=two_region_path,
    region_col="region",
)
combined = df.assign(fold=assignment)
matched_region = combined["lon"].map(
    lambda lon: "Region_A" if lon < 10 else "Region_B"
)
regions_by_fold = combined.assign(matched_region=matched_region).groupby(
    "fold"
)["matched_region"].agg(set)

assert set(assignment) == {0, 1, 2}
assert regions_by_fold.map(lambda regions: regions == {"Region_A", "Region_B"}).all()
```

- [ ] **Step 3: Update region-too-small warning test**

Replace the assign call inside `test_assign_folds_region_aware_warns_when_region_has_too_few_grids()` with:

```python
assignment = _assign_folds(
    df,
    n_splits=3,
    region_path=two_region_path,
    region_col="region",
)
```

- [ ] **Step 4: Update unmatched fold drop test**

Replace the assign call inside `test_assign_folds_region_aware_drops_unmatched_grids_with_warning()` with:

```python
assignment = _assign_folds(
    df,
    n_splits=2,
    region_path=region_path,
    region_col="region",
)
```

Keep the assertion:

```python
assert assignment.index.tolist() == ["matched_a", "matched_b"]
assert set(assignment) == {0, 1}
```

- [ ] **Step 5: Update projected fold test**

Replace:

```python
assignment = _group_folds(df, grid_size=10_000, crs=3035, n_splits=2)
```

with:

```python
assignment = _assign_folds(df, grid_size=10_000, crs=3035, n_splits=2)
```

- [ ] **Step 6: Search for old fold API leftovers**

Run:

```bash
rg -n "def group_folds|\\.group_folds\\(|region_simplify_tolerance:|_assign_region_by_grid_centroid|_build_grid_center_table|_compute_clipped_lonlat_grid_center" model0/utils/spatialSplit.py tests/test_spatialSplit.py
```

Expected: no matches.

- [ ] **Step 7: Run assign-fold tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_spatialSplit.py -q
```

Expected: all spatial splitter tests pass. If failures remain, fix only behavior covered by the new spec, not removed `split(group=...)` behavior.

- [ ] **Step 8: Commit Task 5**

Run:

```bash
git add model0/utils/spatialSplit.py tests/test_spatialSplit.py
git commit -m "refactor: replace group folds with assign folds"
```

### Task 6: Update `model0/data_loader.py` For Region-Aware Splitter And Fold Filtering

**Files:**
- Modify: `model0/data_loader.py`
- Modify: `tests/test_data_loader.py`

- [ ] **Step 1: Update `FakeSpatialSplitter` signatures in data-loader tests**

In every `FakeSpatialSplitter` in `tests/test_data_loader.py`, change constructor definitions from:

```python
def __init__(self, *, grid_size: float, crs: int) -> None:
```

to:

```python
def __init__(
    self,
    *,
    grid_size: float,
    crs: int,
    region_path: str,
    region_col: str,
) -> None:
```

When the fake stores calls, include:

```python
{
    "grid_size": grid_size,
    "crs": crs,
    "region_path": region_path,
    "region_col": region_col,
}
```

In fakes that do not use constructor values, keep the expanded signature and use `pass`.

- [ ] **Step 2: Remove `group` from fake `split()` signatures and expected calls**

In every fake `split()` method, delete:

```python
group: str | None = None,
```

Also delete `"group": group` from `split_calls.append(...)` dictionaries and delete `"group": None` from expected `split_calls` assertions.

- [ ] **Step 3: Rename fake `group_folds()` methods to `assign_folds()`**

Replace fake methods like:

```python
def group_folds(
    self,
    df: pd.DataFrame,
    lon_col: str,
    lat_col: str,
    n_splits: int,
    label_col: str,
    *,
    random_state: int,
    region_path: str,
    region_col: str,
) -> pd.Series:
```

with:

```python
def assign_folds(
    self,
    df: pd.DataFrame,
    lon_col: str,
    lat_col: str,
    n_splits: int,
    label_col: str,
    *,
    random_state: int,
) -> pd.Series:
```

Delete `region_path` and `region_col` from call records and expected assertions.

- [ ] **Step 4: Update first loader test expected constructor call**

In `test_load_dataset_returns_train_validation_and_merged_test_splits`, update:

```python
assert splitter_init_calls == [{"grid_size": 10_000, "crs": 3035}]
```

to:

```python
assert splitter_init_calls == [
    {
        "grid_size": 10_000,
        "crs": 3035,
        "region_path": data_loader.REGION_PATH,
        "region_col": data_loader.REGION_COLUMN,
    }
]
```

- [ ] **Step 5: Update the materialized train-group test to cover subset filtering**

In `test_load_dataset_materializes_requested_train_group_series`, change the fake final train frame and fold assignment so one training row is dropped:

```python
final_train_df = labeled_source_df.loc[[0, 1, 2]].copy()
final_val_df = labeled_source_df.loc[[]].copy()
final_test_df = labeled_source_df.loc[[3]].copy()
```

Use this fake `split()` body:

```python
def split(
    self,
    df: pd.DataFrame,
    lon_col: str,
    lat_col: str,
    *,
    test_size: float,
    random_state: int,
    label_col: str,
    buffer_distance: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(df) == 4:
        return labeled_source_df.loc[[0, 1, 2]].copy(), final_test_df
    return final_train_df, final_val_df
```

Use this fake `assign_folds()` return:

```python
return pd.Series([0.0, 1.0], index=pd.Index([0, 2], name=df.index.name))
```

Update assertions:

```python
assert train_data.index.tolist() == [0, 2]
assert train_data[TRAIN_GROUP_COL].tolist() == [0, 1]
```

- [ ] **Step 6: Update invalid fold assignment cases**

Replace the current invalid case:

```python
(
    pd.Series([0, 1], index=[1, 0]),
    ValueError,
    "index must match",
),
```

with these three cases:

```python
(
    pd.Series([0, 1], index=[99, 100]),
    ValueError,
    "outside training data",
),
(
    pd.Series([0, 1], index=[0, 0]),
    ValueError,
    "unique",
),
(
    pd.Series([], dtype="int64"),
    ValueError,
    "empty",
),
```

- [ ] **Step 7: Run data-loader tests and confirm RED**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_loader.py -q
```

Expected: failures because `data_loader.py` still constructs the old splitter and still calls `group_folds()` with method-level region args and exact index equality.

- [ ] **Step 8: Update loader splitter construction**

In `model0/data_loader.py`, replace:

```python
splitter = SpatialSplitter(grid_size=spatial_grid_size, crs=spatial_crs)
```

with:

```python
splitter = SpatialSplitter(
    grid_size=spatial_grid_size,
    crs=spatial_crs,
    region_path=REGION_PATH,
    region_col=REGION_COLUMN,
)
```

- [ ] **Step 9: Update loader fold call and validation**

Replace:

```python
fold_assignment = splitter.group_folds(
    train_df,
    lon_col=LONGITUDE_COLUMN,
    lat_col=LATITUDE_COLUMN,
    n_splits=train_fold_count,
    label_col=LABEL_COLUMN,
    random_state=random_state,
    region_path=REGION_PATH,
    region_col=REGION_COLUMN,
)
```

with:

```python
fold_assignment = splitter.assign_folds(
    train_df,
    lon_col=LONGITUDE_COLUMN,
    lat_col=LATITUDE_COLUMN,
    n_splits=train_fold_count,
    label_col=LABEL_COLUMN,
    random_state=random_state,
)
```

Then replace the exact-index validation block:

```python
if not fold_assignment.index.equals(train_df.index):
    raise ValueError("Spatial fold assignment index must match training data.")
```

with:

```python
if not fold_assignment.index.is_unique:
    raise ValueError("Spatial fold assignment index must be unique.")
if fold_assignment.empty:
    raise ValueError("Spatial fold assignment must not be empty.")
outside_index = fold_assignment.index.difference(train_df.index)
if not outside_index.empty:
    raise ValueError("Spatial fold assignment index contains rows outside training data.")
```

Immediately before assigning the group column, add:

```python
train_df = train_df.loc[fold_assignment.index].copy()
```

Keep the `Series` type, unnamed Series, missing-value, and unique fold-count checks.

- [ ] **Step 10: Run data-loader tests and confirm GREEN**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_loader.py -q
```

Expected: all data-loader tests pass.

- [ ] **Step 11: Commit Task 6**

Run:

```bash
git add model0/data_loader.py tests/test_data_loader.py
git commit -m "feat: use region-aware splitter in data loader"
```

### Task 7: Update API And Demo Tests

**Files:**
- Modify: `tests/test_data_loader_api.py`
- Modify: `tests/test_spatialSplitter_demo.py`

- [ ] **Step 1: Add data-loader API assertions**

In `tests/test_data_loader_api.py`, add this test after `test_data_loader_imports_spatial_splitter_directly_from_utils()`:

```python
def test_data_loader_uses_assign_folds_api() -> None:
    module_path = MODEL0_DIR / "data_loader.py"
    source = module_path.read_text(encoding="utf-8")

    assert ".assign_folds(" in source
    assert ".group_folds(" not in source
```

- [ ] **Step 2: Update demo splitter construction**

In `tests/test_spatialSplitter_demo.py`, replace:

```python
splitter = SpatialSplitter(
    grid_size=GRID_SIZE_METERS,
    crs=GRID_CRS_WKID,
)
```

with:

```python
splitter = SpatialSplitter(
    grid_size=GRID_SIZE_METERS,
    crs=GRID_CRS_WKID,
    region_path=REGION_PATH,
    region_col=REGION_COLUMN,
)
```

- [ ] **Step 3: Update demo fold call and subset filtering**

In `tests/test_spatialSplitter_demo.py`, replace:

```python
fold_assignment = splitter.group_folds(
    train_df,
    lon_col=LONGITUDE_COLUMN,
    lat_col=LATITUDE_COLUMN,
    n_splits=TRAIN_FOLD_COUNT,
    label_col=LABEL_COLUMN,
    random_state=RANDOM_STATE,
    region_path=REGION_PATH,
    region_col=REGION_COLUMN,
)

train_df = train_df.assign(spatial_fold=fold_assignment)
```

with:

```python
fold_assignment = splitter.assign_folds(
    train_df,
    lon_col=LONGITUDE_COLUMN,
    lat_col=LATITUDE_COLUMN,
    n_splits=TRAIN_FOLD_COUNT,
    label_col=LABEL_COLUMN,
    random_state=RANDOM_STATE,
)

train_df = train_df.loc[fold_assignment.index].assign(spatial_fold=fold_assignment)
```

- [ ] **Step 4: Run API/demo tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_loader_api.py tests/test_spatialSplitter_demo.py -q
```

Expected: all selected tests pass.

- [ ] **Step 5: Commit Task 7**

Run:

```bash
git add tests/test_data_loader_api.py tests/test_spatialSplitter_demo.py
git commit -m "test: update spatial splitter API consumers"
```

### Task 8: Final Cleanup And Verification

**Files:**
- Verify all changed Python files and tests.

- [ ] **Step 1: Search for removed API leftovers**

Run:

```bash
rg -n "def group_folds|\\.group_folds\\(|region_simplify_tolerance:|_assign_region_by_grid_centroid|_build_grid_center_table|_compute_clipped_lonlat_grid_center|split\\([^\\n]*group=" model0 tests
```

Expected: no matches. Negative assertions such as `assert not hasattr(..., "group_folds")` are allowed because this search only targets old definitions, calls, config fields, and helper names.

- [ ] **Step 2: Run focused pytest suite**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_spatialSplit.py \
  tests/test_data_loader.py \
  tests/test_data_loader_api.py \
  tests/test_spatialSplitter_demo.py \
  -q
```

Expected: all selected tests pass.

- [ ] **Step 3: Run ruff on changed Python/test files**

Run:

```bash
conda run -n mapping2 ruff check \
  model0/utils/spatialSplit.py \
  model0/data_loader.py \
  tests/test_spatialSplit.py \
  tests/test_data_loader.py \
  tests/test_data_loader_api.py \
  tests/test_spatialSplitter_demo.py
```

Expected: no ruff violations.

- [ ] **Step 4: Run a final import smoke check**

Run:

```bash
conda run -n mapping2 python - <<'PY'
from model0.utils.spatialSplit import SpatialSplitter

splitter = SpatialSplitter(grid_size=1.0)
assert hasattr(splitter, "assign_folds")
assert not hasattr(splitter, "group_folds")
print("SpatialSplitter import smoke check passed")
PY
```

Expected output includes:

```text
SpatialSplitter import smoke check passed
```

- [ ] **Step 5: Inspect git status**

Run:

```bash
git status --short
```

Expected: only files intentionally changed by this plan are staged or modified. Do not revert unrelated pre-existing changes in `model0/data_clean.py`, `model0/main.py`, or `tests/test_data_clean.py`.

- [ ] **Step 6: Commit final cleanup if needed**

If Step 1 through Step 5 required cleanup changes after the previous commits, run:

```bash
git add model0/utils/spatialSplit.py model0/data_loader.py tests/test_spatialSplit.py tests/test_data_loader.py tests/test_data_loader_api.py tests/test_spatialSplitter_demo.py
git commit -m "chore: finish region-aware spatial splitter migration"
```

If there are no cleanup changes, do not create an empty commit.
