# Spatial Split Native Validation Design

## Goal

Remove Pydantic from `model0/utils/spatialSplit.py` and remove the three
private configuration models used only for validation and internal parameter
transport. Use standard Python validation and raise `TypeError` for invalid
types and `ValueError` for invalid values or data contracts.

## Scope

- Replace `_SpatialSplitterConfig`, `_SpatialSplitConfig`, and
  `_SpatialFoldConfig` with small native validation helpers.
- Validate public inputs at `SpatialSplitter.__init__`, `split`, and
  `assign_folds` before data preparation begins.
- Pass normalized per-call values explicitly to helpers and use the splitter
  instance for reusable grid and region settings.
- Update spatial-split tests to expect native exceptions and remove their
  Pydantic import.

## Validation Contract

- Positive finite numeric values (`grid_size`, `buffer_distance`) reject
  booleans, non-real values, infinities, and `NaN`.
- Integer-only values (`crs`, `n_splits`, `random_state`) reject booleans and
  non-integers. `crs` is positive; `n_splits` is at least two.
- `test_size` accepts either a positive integer or a finite float strictly
  between zero and one.
- Required column names must be non-blank strings. Optional names accept
  `None` or a non-blank string. Region path and region column must be supplied
  together, and the path must be an existing file.
- DataFrame validation preserves the existing column, index, coordinate, and
  output-column collision checks.

## Internal Data Flow

`SpatialSplitter` stores only the reusable normalized constructor state:
grid size, CRS, region path, region column, and coordinate origins. The public
methods validate their own call-specific arguments, prepare data, build grids,
apply optional regions, and finalize results. Private helpers receive only the
specific primitive values they need; no replacement configuration container is
introduced.

## Testing And Verification

Existing invalid-input tests will assert `TypeError` or `ValueError` according
to the native validation contract. Focused `pytest` coverage will exercise the
spatial splitter, followed by Ruff checks on changed Python files, using the
`mapping2` Conda environment.
