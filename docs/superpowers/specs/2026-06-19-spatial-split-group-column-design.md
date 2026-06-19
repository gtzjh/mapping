# Spatial Split Group Column Design

## Goal

Change `SpatialSplitter.split()` so region stratification no longer comes from a
shapefile path and shapefile attribute. Instead, callers may pass an optional
`group` parameter naming a column already present in the input dataframe.

When `group` is provided, each value in that dataframe column defines one split
pool. Every pool is split independently by spatial grid, so every multi-grid
group can contribute both training and test grids. When `group` is `None`, all
spatial grids are split together in one global pool.

This design intentionally covers only `SpatialSplitter.split()`. It does not
change `SpatialSplitter.group_folds()` or migrate model0 data-loading defaults.

## Public API

`SpatialSplitter.split()` should expose this public shape:

```python
train_df, test_df = splitter.split(
    df,
    lon_col="decimalLongitude",
    lat_col="decimalLatitude",
    group="ISO_A2_EH",
    test_size=0.2,
    random_state=42,
    label_col="label",
    keep_grid_id=True,
    drop_na_coords=True,
    buffer_distance=100,
)
```

The method keeps:

- `df`
- `lon_col`
- `lat_col`
- `test_size`
- `random_state`
- `label_col`
- `keep_grid_id`
- `drop_na_coords`
- `buffer_distance`

The method adds:

- `group: str | None = None`

The method removes:

- `region_path`
- `region_col`
- `region_simplify_tolerance`

`region_simplify_tolerance` is removed because it only applied to shapefile
geometry handling, which is no longer part of `split()`.

## Group Semantics

The `group` argument is a dataframe column name, not an external data source.

When `group is None`:

- `split()` performs one global train/test split over all spatial grids.
- Spatial group isolation remains unchanged: rows from one grid cannot appear in
  both train and test.
- `test_size` is interpreted against the global grid pool.

When `group` is a string:

- The dataframe must contain that column.
- The column name must be non-blank.
- Rows retained for splitting must not contain missing values in that column.
- Each distinct group value is processed independently.
- Within each group value, `split()` uses the generated spatial grid IDs as the
  `GroupShuffleSplit` groups.
- Multi-grid group values must produce both train and test rows.
- A group value with exactly one spatial grid follows the current region
  behavior: all rows for that value are assigned to test and a warning is
  emitted.
- `test_size` is interpreted per group value, matching the old region-level
  behavior.

Missing `group` values should raise a validation error instead of being dropped
or treated as a separate category. This keeps the stratification contract
explicit.

## Internal Flow

The split pipeline should keep the existing coordinate and grid behavior:

1. Validate dataframe, coordinate columns, optional label column, and optional
   group column.
2. Copy the input dataframe and add stable internal row IDs.
3. Drop rows with missing labels when `label_col` is provided, preserving the
   current warning behavior.
4. Drop rows with missing coordinates according to the existing
   `drop_na_coords` behavior.
5. Convert coordinates to numeric values and validate coordinate bounds.
6. Build internal x/y grid coordinates.
7. Compute grid bins and internal spatial grid IDs.
8. Split row IDs by spatial grid in either one global pool or one pool per
   group value.
9. Apply the existing test-grid edge buffer filtering.
10. Validate train/test index and spatial grid isolation invariants.
11. Optionally expose public `grid_id`.
12. Drop internal bookkeeping columns before returning outputs.

The shapefile-specific centroid table, region assignment, and unmatched-region
filtering stages should no longer be part of `split()`.

## Error Handling

Keep existing validation for:

- non-dataframe inputs;
- duplicate dataframe indexes;
- invalid or missing coordinate columns;
- invalid coordinate values;
- invalid or missing `label_col` when requested;
- invalid `test_size`;
- internal reserved column collisions;
- empty final train or test output.

Add or update validation for:

- blank `group`;
- missing `group` column;
- missing values in the requested `group` column;
- per-pool `test_size` settings that would leave train or test empty.

Remove public `split()` validation for:

- missing or invalid region files;
- missing region file columns;
- missing region CRS;
- unmatched region assignments;
- invalid `region_simplify_tolerance`.

Low-level helper tests may still cover shapefile helpers if those helpers remain
used by `group_folds()`.

## Tests

Update `tests/test_spatialSplit.py` so public `split()` tests no longer need a
region fixture just to call the method.

Focused coverage should include:

- `SpatialSplitter.split()` exposes `group=None` and no longer exposes
  `region_path`, `region_col`, or `region_simplify_tolerance`.
- `group=None` performs a global spatial-grid split.
- `group="column"` performs independent per-category spatial-grid splits.
- Every multi-grid group value contributes train and test rows.
- A single-grid group value goes entirely to test with a warning.
- `group` rejects blank names, missing columns, and missing values.
- Integer `test_size` is interpreted per group when `group` is provided and
  globally when `group is None`.
- Existing split invariants remain true: row identity is preserved, spatial
  grids are isolated across train/test, internal columns are hidden, and
  `keep_grid_id` still exposes public grid IDs.
- Existing `label_col`, missing-coordinate, random-state, projected CRS, and
  `buffer_distance` behavior remains covered.

Verification for implementation should use the repository-required environment:

```bash
conda run -n mapping2 pytest tests/test_spatialSplit.py -q
conda run -n mapping2 python -m ruff check model0/utils/spatialSplit.py tests/test_spatialSplit.py
```

