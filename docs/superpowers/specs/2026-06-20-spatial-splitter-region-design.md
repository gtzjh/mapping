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
- `region_simplify_tolerance` is intentionally removed from the public API and from internal configuration.
- `split(..., keep_grid_id=True)` continues to expose the original grid ID, not the assigned region.

## Model0 Loader Decision

`model0/data_loader.py` should construct one region-aware splitter:

```python
splitter = SpatialSplitter(
    grid_size=spatial_grid_size,
    crs=spatial_crs,
    region_path=REGION_PATH,
    region_col=REGION_COLUMN,
)
```

That same splitter is used for:

1. the initial train/test split;
2. the train/validation split;
3. final training fold assignment with `assign_folds()`.

This is an intentional behavior change. Model0 train/test/validation splits should no longer be pure global grid splits; they should be region-stratified whenever the loader's configured region file is available. Tests and expectations should be updated to reflect this.

`assign_folds()` may drop training rows whose grids cannot be assigned to a region. The loader should accept that as an intentional filtering step: after fold assignment, it should keep only `train_df.loc[fold_assignment.index]` before adding the training group column and before logging training-set counts.

## Grid And Region Assignment

The splitter still generates fixed grid IDs from lon/lat or projected coordinates. When a region layer is configured, the module additionally builds one grid polygon per unique grid ID.

For lon/lat grids, grid polygons are clipped to valid geographic bounds:

- longitude: `[-180, 180]`
- latitude: `[-90, 90]`

For projected grids, grid polygons use the active projected grid coordinates directly.

DuckDB spatial is used to:

1. read `region_path`;
2. validate that `region_col` and a geometry column exist;
3. preserve the existing explicit CRS validation, including GeoJSON CRS checks;
4. transform region geometries into the splitter target CRS;
5. intersect region polygons with grid polygons;
6. compute intersection area;
7. choose the largest-area region for each grid.

If more than one region ties for the largest area, the first region after sorting by `region_col` is selected and a warning is emitted. Regions with missing `region_col` values are ignored. Grids with no matching region are dropped with a warning. If all rows are dropped, the operation raises an error.

The internal column layout should reuse existing names:

- `_GROUP_COL = "_spatialsplit_group"` stores the original grid ID.
- `_ASSIGNED_REGION_COL = "_spatialsplit_region"` stores the assigned region.

No new `_spatial_group` column should be introduced. The original grid ID remains the atomic grid key used to ensure train/test isolation and to expand fold assignments back to rows. The assigned region is only the stratification pool.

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

The small-region fallback is intentional. It replaces the current per-pool hard error from `_validate_group_pool_test_size()` for region-stratified split pools only. Global pure-grid split behavior should still reject settings that would leave train or test empty.

## `assign_folds()` Behavior

`assign_folds()` returns an unnamed integer `pd.Series` indexed by original row IDs, matching the current lightweight fold assignment contract.

Without constructor-level region configuration, it assigns folds by grid only.

With region configuration:

- each grid is first assigned to one region by largest overlapping area;
- fold assignment is performed per region while using global fold IDs;
- the algorithm tries to give every fold grids from every region when enough grids exist;
- if a region has fewer grids than `n_splits`, a warning is emitted and only some folds receive that region;
- unmatched region grids are dropped, so the returned Series contains only rows whose grids remain after region assignment.

In `model0/data_loader.py`, the returned fold assignment no longer has to cover every row in the pre-fold `train_df`. Loader validation should require that the fold assignment index is a unique, non-empty subset of `train_df.index`, contains no missing fold values, and contains exactly `train_fold_count` unique folds. The loader should then filter `train_df` to that assignment index before writing the group column. If the assignment index contains rows outside `train_df.index`, validation should raise an error.

## Removed Behavior

The implementation should remove:

- caller-provided `split(group=...)` behavior;
- the `group_folds()` method;
- method-level `region_path` and `region_col` arguments on fold assignment;
- `region_simplify_tolerance`, including validation fields, signature expectations, and DuckDB geometry simplification branches.

Existing tests that assert these old APIs should be migrated to the new constructor-level region configuration and `assign_folds()` method.

## Performance Note

The first implementation may keep the current simple DuckDB lifecycle: each `split()` or `assign_folds()` call opens an in-memory DuckDB connection, reads the region file, and computes grid-region overlay for that call. In the loader this can happen three times: initial split, validation split, and fold assignment. This is acceptable for this change; caching region geometry or grid-region assignments can be considered later if profiling shows it matters.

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
- data loader usage changing from `group_folds()` to `assign_folds()`;
- data loader initializing a region-aware splitter and therefore making train/test/validation splits region-stratified;
- data loader accepting a fold-assignment index subset and filtering `train_df` before adding the group column;
- `tests/test_data_loader_api.py` coverage for the changed public call surface;
- migration or removal of existing `split(group=...)` group-pool tests.

Verification must run through the repository Conda environment:

```bash
conda run -n mapping2 pytest tests/test_spatialSplit.py tests/test_data_loader.py tests/test_data_loader_api.py tests/test_spatialSplitter_demo.py
conda run -n mapping2 ruff check model0/utils/spatialSplit.py model0/data_loader.py tests/test_spatialSplit.py tests/test_data_loader.py tests/test_data_loader_api.py tests/test_spatialSplitter_demo.py
```
