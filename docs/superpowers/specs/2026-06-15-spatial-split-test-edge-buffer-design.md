# Spatial Split Test Edge Buffer Design

## Goal

Add optional test-set edge filtering to `SpatialSplitter.split()` after the
spatial train/test split is created. When enabled, the splitter removes test
samples that are too close to the four edges of their own test grid. Training
samples are never removed by this feature.

The feature is intended to reduce edge effects in evaluation while keeping the
existing grid split behavior unchanged by default.

## Public API

Add one optional keyword-only parameter to `SpatialSplitter.split()`:

```python
buffer_distance: float | None = None
```

Behavior:

- `buffer_distance=None` disables the feature and preserves current behavior.
- A finite positive value enables test-set edge filtering.
- Units are the active grid coordinate units:
  - projected CRS grids usually use meters;
  - lon/lat grids with `crs=None` use degrees.
- The feature filters only `test_df`; `train_df` is unchanged.
- Each test point is evaluated against the four edges of its own grid cell.
- Neighboring train/test grid relationships are not inspected.
- A test point is removed when its distance to the closest grid edge is
  strictly less than `buffer_distance`.
- A test point exactly `buffer_distance` from the nearest edge is retained.

## Validation And Warnings

`buffer_distance` accepts only `None` or finite positive numbers.

Invalid values raise validation errors:

- `0`
- negative numbers
- `NaN`
- positive or negative infinity
- non-numeric values

If `buffer_distance >= grid_size / 2`, the splitter emits a warning and
continues filtering with the provided value. If that filtering removes every
test row, the splitter raises a final empty-test error.

When filtering actually removes one or more test rows, the splitter emits a
warning that reports the number of dropped test rows. If no rows are removed,
no drop-count warning is emitted.

## Internal Flow

The existing split pipeline remains unchanged until final output construction:

1. Validate inputs.
2. Prepare rows and internal IDs.
3. Generate grid coordinates and grid bins.
4. Assign grid centers to regions.
5. Split spatial groups into train/test IDs.
6. Build internal `train_df` and `test_df`.
7. Apply optional test-set edge filtering before internal columns are dropped.
8. Validate final non-empty outputs and train/test split invariants.
9. Add `grid_id` when requested and drop internal columns.

The edge filter uses existing internal coordinate columns and bin columns. For
each test row:

```python
left = x_origin + x_bin * grid_size
right = left + grid_size
bottom = y_origin + y_bin * grid_size
top = bottom + grid_size
edge_distance = min(x - left, right - x, y - bottom, top - y)
```

Rows with `edge_distance < buffer_distance` are removed from `test_df`.

For `crs=None`, this follows the existing lon/lat bin behavior, including the
special handling that assigns `lon=180` and `lat=90` to the last valid bin.

## Scope

Modify only:

- `model0/utils/spatialSplit.py`
- `tests/test_spatialSplit.py`

Do not add geometry outputs, shapefile outputs, adjacency checks, or training
set filtering in this change.

## Test Plan

Update focused spatial split tests to cover:

- `SpatialSplitter.split()` exposes `buffer_distance` with default `None`.
- Default `None` preserves current output behavior.
- Positive `buffer_distance` filters only `test_df`, not `train_df`.
- Filtering removes rows with distance `< buffer_distance`.
- Rows exactly `buffer_distance` from the nearest grid edge are retained.
- Filtering applies to every test grid's four edges without checking adjacency.
- Invalid values raise validation errors: `0`, negative, `NaN`, infinity, and
  non-numeric values.
- `buffer_distance >= grid_size / 2` warns and continues filtering.
- A drop-count warning is emitted only when one or more test rows are removed.
- Filtering all test rows raises a final empty-test error.
- `keep_grid_id=True` returns `grid_id` only for rows retained after filtering.

Verification must run in the repository Conda environment:

```bash
conda run -n mapping pytest tests/test_spatialSplit.py
conda run -n mapping ruff check model0/utils/spatialSplit.py tests/test_spatialSplit.py
```
