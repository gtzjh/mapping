# SpatialSplitter Design

## Goal

Replace the one-shot spatial split function with a `SpatialSplitter` object that
fixes the grid definition once and reuses that grid definition across repeated
splits. The change also adds optional projected-grid support while keeping input
point coordinates as longitude and latitude columns.

This change is intentionally breaking for the spatial split module and its
focused tests. Existing project call sites outside the module are out of scope
for this pass.

## Public API

The new public entry point is:

```python
from model0.utils.spatialSplit import SpatialSplitter

splitter = SpatialSplitter(grid_size=10_000, crs=3035)

train_df, test_df = splitter.split(
    df,
    lon_col="decimalLongitude",
    lat_col="decimalLatitude",
    region_path="regions.shp",
    region_col="ISO_A2_EH",
    test_size=0.2,
    random_state=42,
    label_col="label",
    keep_grid_id=True,
)
```

`SpatialSplitter.__init__` owns only the grid definition:

- `grid_size`: positive finite float.
- `crs`: `int | None`, default `None`; only integer WKID values are accepted.

`SpatialSplitter.split()` owns per-split inputs and options:

- `df`
- `lon_col`
- `lat_col`
- `region_path`
- `region_col`
- `test_size`
- `random_state`
- `label_col`
- `keep_grid_id`
- `drop_na_coords`
- `region_simplify_tolerance`

The old public function `train_test_spatialsplit` is removed rather than kept as
a compatibility wrapper.

## CRS And Grid Semantics

Input point columns are always longitude and latitude in `EPSG:4326`.

When `crs is None`, the splitter keeps the current lon/lat grid behavior:

- Grid coordinates are longitude and latitude.
- `grid_size` is measured in degrees.
- The grid origin is `(-180, -90)`.

When `crs` is an integer WKID:

- Points are transformed from `EPSG:4326` to `EPSG:{crs}`.
- `grid_size` is measured in the target CRS coordinate unit, typically meters.
- The grid is square.
- The projected grid origin is fixed at `(0, 0)`.

Projected point transformation and region matching should use DuckDB spatial to
avoid adding Python geospatial dependencies. Region geometries are transformed
to the same grid CRS before centroid-to-region matching.

## Internal Flow

The implementation should preserve the current split behavior except where the
new API and projected CRS support require change.

1. Validate splitter configuration and per-split inputs.
2. Copy the input DataFrame and add stable internal row IDs.
3. Drop rows with missing labels or missing coordinates according to existing
   behavior.
4. Validate longitude and latitude values before any projection.
5. Build internal grid coordinates:
   - lon/lat values directly when `crs is None`;
   - DuckDB-transformed projected x/y values when `crs` is provided.
6. Compute x/y bins with `floor((coord - origin) / grid_size)`.
7. Build internal spatial group IDs as `x_bin_y_bin`.
8. Build grid center points in the active grid CRS.
9. Transform region geometries to the active grid CRS and assign each grid
   center to one region.
10. Split spatial groups independently within each assigned region.
11. Validate train/test index and group isolation.
12. Drop internal columns from public outputs, preserving `grid_id` only when
    `keep_grid_id=True`.

The public `grid_id` format remains `x_bin_y_bin` for both lon/lat and projected
grids.

## Test Plan

Update `tests/test_spatialSplit.py` to use the new `SpatialSplitter` API and to
remove assumptions about the old one-shot function.

Focused coverage should include:

- `SpatialSplitter` is the public entry point and `train_test_spatialsplit` is
  absent.
- `crs=None` preserves the current lon/lat grid behavior and existing split
  invariants.
- `crs` accepts integer WKID values and rejects strings, booleans, and invalid
  values.
- Projected CRS splitting transforms points, transforms regions to the target
  CRS, assigns grid centers to regions, and preserves split invariants.
- Reusing the same `SpatialSplitter` keeps `grid_id` stable across repeated
  `.split()` calls on overlapping data.
- Existing validation, warning, missing-value, region-matching, random-state,
  and `keep_grid_id` behavior remain covered where relevant.

Verification must use the repository's `mapping` Conda environment.
