# SpatialSplitter Region-Aware Grid Design

## Goal

Update `model0/utils/spatialSplit.py` so `SpatialSplitter` can optionally own a region layer and use it as the stratification basis for spatial splits and fold assignment. Region assignment must be grid-based: each generated grid polygon is assigned to the region polygon with the largest overlapping area.

## Public API

`SpatialSplitter` constructor:

```python
SpatialSplitter(
    grid_size: float,
    crs: int | None = None,
    region_path: str | Path | None = None,
    region_col: str | None = None,
)
```

Rules:

- `region_path` and `region_col` are optional.
- If one is provided without the other, validation raises an error.
- `split()` no longer accepts a `group` argument and no longer splits inside caller-provided group columns.
- `group_folds()` is removed.
- `assign_folds()` replaces `group_folds()`.
- `assign_folds()` does not accept `region_path`, `region_col`, or `region_simplify_tolerance`; it uses constructor-level region configuration only.
- `split(..., keep_grid_id=True)` continues to expose the original grid ID, not the assigned region.

## Grid And Region Assignment

The splitter still generates fixed grid IDs from lon/lat or projected coordinates. When a region layer is configured, the module additionally builds one grid polygon per unique grid ID.

For lon/lat grids, grid polygons are clipped to valid geographic bounds:

- longitude: `[-180, 180]`
- latitude: `[-90, 90]`

For projected grids, grid polygons use the active projected grid coordinates directly.

DuckDB spatial is used to:

1. read `region_path`;
2. validate that `region_col` and a geometry column exist;
3. transform region geometries into the splitter target CRS;
4. intersect region polygons with grid polygons;
5. compute intersection area;
6. choose the largest-area region for each grid.

If more than one region ties for the largest area, the first region after sorting by `region_col` is selected and a warning is emitted. Regions with missing `region_col` values are ignored. Grids with no matching region are dropped with a warning. If all rows are dropped, the operation raises an error.

The assigned region is stored internally in a new `_spatial_group` field. The original grid ID remains the atomic grid key used to ensure train/test isolation and to expand fold assignments back to rows.

## `split()` Behavior

Without constructor-level region configuration, `split()` keeps pure-grid behavior: grids are randomly assigned to train/test through `GroupShuffleSplit`, and train/test outputs never share a grid.

With region configuration:

- each region is processed as its own grid pool;
- grids remain the smallest indivisible assignment unit;
- train/test outputs never share the same grid;
- every splittable region should contribute grids to both train and test;
- if a region has only one grid, or if the requested `test_size` would make either train or test empty for that region, all grids from that region are assigned to test and a warning is emitted;
- final empty train/test outputs still raise an error;
- `buffer_distance` behavior remains unchanged and filters only the test side.

## `assign_folds()` Behavior

`assign_folds()` returns an unnamed integer `pd.Series` indexed by original row IDs, matching the current lightweight fold assignment contract.

Without constructor-level region configuration, it assigns folds by grid only.

With region configuration:

- each grid is first assigned to one region by largest overlapping area;
- fold assignment is performed per region while using global fold IDs;
- the algorithm tries to give every fold grids from every region when enough grids exist;
- if a region has fewer grids than `n_splits`, a warning is emitted and only some folds receive that region;
- unmatched region grids are dropped, so the returned Series contains only rows whose grids remain after region assignment.

## Testing Scope

Update focused tests for:

- constructor signature and validation for partial region arguments;
- `split()` signature no longer exposing `group`;
- `assign_folds()` signature and removal of `group_folds()`;
- grid polygon area overlap selecting the largest region instead of centroid containment;
- region-stratified `split()` covering train/test region distribution where possible;
- small-region fallback assigning unsplittable regions to test with a warning;
- `assign_folds()` region-aware fold distribution using constructor-level region configuration;
- unmatched region grids being dropped with warnings;
- data loader usage changing from `group_folds()` to `assign_folds()`.

Verification must run through the repository Conda environment:

```bash
conda run -n mapping2 pytest tests/test_spatialSplit.py tests/test_data_loader.py tests/test_spatialSplitter_demo.py
conda run -n mapping2 ruff check model0/utils/spatialSplit.py model0/data_loader.py tests/test_spatialSplit.py tests/test_data_loader.py tests/test_spatialSplitter_demo.py
```
