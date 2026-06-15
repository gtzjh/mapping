# Spatial Fold Groups Design

## Goal

Add a `SpatialSplitter` method that assigns each input row to a spatial fold
group for AutoGluon group-aware cross validation.

The method should divide spatial grids into `n_splits` fold groups, usually 5
or 10. The primary requirement is spatial isolation: every grid belongs to one
fold only, so a fold can be left out without sharing grids with the training
rows. Fold groups should contain nearly equal numbers of grids. Label
information is used only to improve class coverage across folds and to emit
warnings when coverage is impossible.

## Public API

Add one method to `SpatialSplitter`:

```python
fold_assignment = SpatialSplitter(grid_size=0.1).group_folds(
    df,
    lon_col="decimalLongitude",
    lat_col="decimalLatitude",
    n_splits=5,
    label_col="label",
    random_state=42,
)
```

The return value is a lightweight `pd.DataFrame` indexed by the original
`df.index` values that remain after validation and filtering. It contains one
column:

```text
             _spatial_fold
sample_id
row_001                  0
row_002                  0
row_003                  3
row_004                  1
```

`_spatial_fold` contains integer fold IDs from `0` to `n_splits - 1`.

The method should also support optional region-aware assignment:

```python
fold_assignment = splitter.group_folds(
    df,
    lon_col="decimalLongitude",
    lat_col="decimalLatitude",
    n_splits=5,
    label_col="label",
    region_path="sync/GISData/regions/ISO3166A2_4326.shp",
    region_col="ISO_A2_EH",
)
```

`region_path` and `region_col` must be provided together. When both are
provided, the method should assign each grid centroid to a region with the
existing DuckDB spatial region-matching workflow, then distribute grids from
each region into the same global fold IDs. When neither is provided, the method
assigns grids globally.

## Semantics

- A grid is the atomic assignment unit.
- All rows from the same grid receive the same `_spatial_fold` value.
- Fold groups should have nearly equal grid counts; the maximum difference
  should be one grid when enough grids are available.
- `label_col` is interpreted as a generic class column. The method must not
  know project-specific labels such as `"background"` or target species names.
- For binary and multiclass data, each unique non-missing `label_col` value is a
  class that the assignment should try to cover in every fold.
- If complete class coverage is impossible or not achieved, the method should
  warn and still return assignments.
- Missing labels are dropped with a warning.
- Missing coordinates are dropped with a warning by default, matching
  `SpatialSplitter.split()`.
- If the total number of unique grids is smaller than `n_splits`, raise
  `ValueError` because non-empty spatial fold groups cannot be produced.
- If `df.index` is not unique, raise `ValueError`, matching the current row
  identity contract.

## Internal Flow

The method should reuse the existing grid-generation pipeline so fold groups and
train/test splitting use identical grid definitions:

1. Validate method arguments.
2. Copy the input DataFrame and add stable internal row IDs from `df.index`.
3. Drop rows with missing labels or missing coordinates with explicit warnings.
4. Validate longitude and latitude values.
5. Add active grid coordinates:
   - lon/lat coordinates when `crs is None`;
   - projected x/y coordinates through DuckDB spatial when `crs` is provided.
6. Compute x/y bins and the internal grid ID.
7. Optionally assign each grid centroid to a region when `region_path` and
   `region_col` are provided.
8. Build one grid metadata row per grid, including:
   - grid ID;
   - original row indices in that grid;
   - class labels present in that grid;
   - optional assigned region.
9. Assign grids to fold IDs with the class-aware greedy algorithm.
10. Expand grid-level fold IDs back to row-level `_spatial_fold` assignments.
11. Return only the lightweight assignment DataFrame.

## Assignment Algorithm

The core algorithm should be deterministic for a fixed `random_state`.

For each assignment pool, global or a single region:

1. Compute target fold capacities from the number of grids in the pool.
2. Count how many grids contain each class.
3. Sort grids so grids containing rarer classes are considered earlier.
4. For each grid, choose a fold that:
   - has remaining capacity;
   - gains the largest number of currently missing classes from that grid;
   - then has the fewest assigned grids;
   - then uses a stable random tie-break from `random_state`.
5. Continue assigning until every grid in the pool has a fold.

Region-aware mode should run this logic per region while writing into the same
global fold IDs. Small regions may be unable to contribute grids to every fold;
that should produce warnings but not stop the full assignment as long as the
global grid count is at least `n_splits`.

## Warnings And Errors

Raise errors for invalid or impossible inputs:

- `n_splits < 2`;
- non-DataFrame input;
- missing required columns;
- non-unique index;
- `region_path` without `region_col`, or `region_col` without `region_path`;
- total unique grid count less than `n_splits`;
- invalid coordinates when validation cannot safely continue.

Emit `UserWarning` and continue for recoverable data-quality and coverage
issues:

- rows dropped for missing labels;
- rows dropped for missing coordinates;
- unmatched region-aware grids dropped because no region contains their
  centroid;
- a class appears in fewer grids than `n_splits`;
- one or more final folds do not contain every class;
- in region-aware mode, a region has fewer grids than `n_splits`.

## AutoGluon Usage

`SpatialSplitter` should not call AutoGluon directly. A caller can join the
returned assignment onto the training table and pass `_spatial_fold` as the
group column used by AutoGluon group-aware cross validation.

The lightweight return value avoids copying feature columns and reduces the
risk that grid IDs or other spatial bookkeeping columns are accidentally used as
model features.

## Test Plan

Focused tests should cover:

- public method signature and default values;
- return type, index preservation, and `_spatial_fold` integer values;
- fold IDs are exactly `0..n_splits - 1`;
- rows from the same grid never receive different fold IDs;
- fold-level grid counts differ by at most one in global mode;
- labels are treated as generic classes, including multiclass labels;
- rare classes are spread across folds when possible;
- warnings are emitted when a class cannot appear in every fold;
- missing labels and missing coordinates are dropped with warnings;
- `ValueError` when total grid count is smaller than `n_splits`;
- `ValueError` when only one of `region_path` and `region_col` is provided;
- region-aware mode reuses grid-centroid region assignment and still writes the
  same global fold IDs.

Verification must run in the repository's `mapping` Conda environment:

```bash
conda run -n mapping pytest tests/test_spatialSplit.py -q
conda run -n mapping ruff check model0/utils/spatialSplit.py tests/test_spatialSplit.py
```
