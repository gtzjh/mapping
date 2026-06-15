# Spatial Split Test Edge Buffer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add optional `buffer_distance` filtering that removes test samples too close to the four edges of their own spatial grid.

**Architecture:** Keep the current `SpatialSplitter` pipeline intact and add the feature as a final-output filtering step while internal grid columns are still available. Validation belongs in `_SpatialSplitConfig`; filtering belongs in a small helper called from `_finalize_output()` before public output cleanup. Tests drive the new public API, filtering semantics, validation, warnings, and `keep_grid_id` behavior.

**Tech Stack:** Python 3.12, pandas, numpy, Pydantic v2, DuckDB spatial, scikit-learn `GroupShuffleSplit`, pytest, ruff. All Python checks and tests must run with `conda run -n mapping`.

---

## Context And Constraints

Design source:

- `docs/superpowers/specs/2026-06-15-spatial-split-test-edge-buffer-design.md`

Repository rules:

- Follow `AGENTS.md`.
- This is Python work, so follow the local Python skill policy.
- Use TDD: write failing tests before production code.
- Do not run Python tests or checks outside `conda run -n mapping`.
- Do not revert unrelated or pre-existing worktree changes.

Current implementation context:

- `model0/utils/spatialSplit.py` already contains the newer `SpatialSplitter` class with `grid_size`, optional `crs`, internal `_X_COORD_COL/_Y_COORD_COL`, and internal `_X_BIN_COL/_Y_BIN_COL`.
- `tests/test_spatialSplit.py` already targets the `SpatialSplitter` API.
- The worktree may already contain uncommitted changes in `model0/utils/spatialSplit.py` and `tests/test_spatialSplit.py` from the ongoing `SpatialSplitter` refactor. Preserve and build on that state.
- Because those target files are already dirty, do not commit implementation changes unless the coordinating agent explicitly asks. Report changed files and verification output instead.

## File Structure

- Modify `model0/utils/spatialSplit.py`
  - Add `buffer_distance` to `_SpatialSplitConfig`.
  - Add `buffer_distance` to `SpatialSplitter.split()`.
  - Add helper functions for warning on large buffers and filtering test rows.
  - Call the helper from `_finalize_output()` before dropping internal columns.
- Modify `tests/test_spatialSplit.py`
  - Add focused tests for the new `buffer_distance` API and behavior.
  - Reuse existing helpers such as `_write_regions()` and `_split()` where practical.

## Task 1: Test-Drive `buffer_distance` API, Validation, And Filtering

**Files:**

- Modify: `tests/test_spatialSplit.py`
- Modify: `model0/utils/spatialSplit.py`

- [ ] **Step 1: Add failing API and validation tests**

  In `tests/test_spatialSplit.py`, update `test_spatial_split_method_exposes_per_split_options()` so it asserts the new keyword default:

  ```python
  def test_spatial_split_method_exposes_per_split_options() -> None:
      """Expose split-specific options on SpatialSplitter.split."""
      signature = inspect.signature(SpatialSplitter.split)
      assert "grid_size" not in signature.parameters
      assert "crs" not in signature.parameters
      assert signature.parameters["label_col"].default is None
      assert signature.parameters["keep_grid_id"].default is False
      assert signature.parameters["buffer_distance"].default is None
  ```

  Add these tests near the other validation tests:

  ```python
  @pytest.mark.parametrize(
      "buffer_distance",
      [0, -1, math.nan, math.inf, -math.inf, "10", True],
  )
  def test_rejects_invalid_buffer_distance(
      many_grid_df: pd.DataFrame,
      two_region_path: Path,
      buffer_distance: object,
  ) -> None:
      """Raise a validation error when buffer_distance is not a finite positive number."""
      with pytest.raises(ValidationError, match="buffer_distance"):
          _split(
              many_grid_df,
              two_region_path,
              buffer_distance=cast(float, buffer_distance),
          )
  ```

- [ ] **Step 2: Run API and validation tests and verify they fail**

  Run:

  ```bash
  conda run -n mapping pytest \
    tests/test_spatialSplit.py::test_spatial_split_method_exposes_per_split_options \
    tests/test_spatialSplit.py::test_rejects_invalid_buffer_distance -q
  ```

  Expected result before implementation:

  - `test_spatial_split_method_exposes_per_split_options` fails because `buffer_distance` is missing from the method signature.
  - `test_rejects_invalid_buffer_distance` fails with `TypeError` because `SpatialSplitter.split()` does not accept `buffer_distance`.

- [ ] **Step 3: Add minimal API and config validation**

  In `model0/utils/spatialSplit.py`, add `buffer_distance` to `_SpatialSplitConfig`:

  ```python
      buffer_distance: float | None = Field(
          default=None,
          gt=0,
          allow_inf_nan=False,
      )
  ```

  Add `buffer_distance` to `SpatialSplitter.split()` immediately after `region_simplify_tolerance`:

  ```python
          region_simplify_tolerance: float | None = None,
          buffer_distance: float | None = None,
  ```

  Pass it into `_SpatialSplitConfig`:

  ```python
              region_simplify_tolerance=region_simplify_tolerance,
              buffer_distance=buffer_distance,
  ```

  If strict Pydantic validation rejects integer inputs such as `10`, adjust only as much as needed so `buffer_distance=10` and `buffer_distance=10.0` both work while `True` and strings remain invalid. Use a dedicated field validator only if the field declaration is insufficient.

- [ ] **Step 4: Run API and validation tests and verify they pass**

  Run:

  ```bash
  conda run -n mapping pytest \
    tests/test_spatialSplit.py::test_spatial_split_method_exposes_per_split_options \
    tests/test_spatialSplit.py::test_rejects_invalid_buffer_distance -q
  ```

  Expected result:

  - Both tests pass.

- [ ] **Step 5: Add failing tests for test-set edge filtering**

  Add these tests near the existing grid-boundary tests:

  ```python
  def test_buffer_distance_filters_only_test_grid_edges(tmp_path: Path) -> None:
      """Remove only test rows that are strictly inside the edge buffer."""
      region_path = _write_regions(
          tmp_path,
          [("Region_A", _rectangle_polygon(0, 0, 4, 1))],
      )
      df = pd.DataFrame(
          {
              "sample_id": [
                  "train-left-edge",
                  "test-left-edge",
                  "test-exact-buffer",
                  "test-interior",
              ],
              "lon": [0.05, 1.05, 1.10, 1.50],
              "lat": [0.50, 0.50, 0.50, 0.50],
          }
      )

      with pytest.warns(UserWarning, match="Dropped 1 test rows"):
          train_df, test_df = SpatialSplitter(grid_size=1.0).split(
              df,
              lon_col="lon",
              lat_col="lat",
              region_path=region_path,
              region_col="region",
              test_size=1,
              random_state=42,
              buffer_distance=0.10,
              keep_grid_id=True,
          )

      assert "train-left-edge" in set(train_df["sample_id"])
      assert set(test_df["sample_id"]) == {"test-exact-buffer", "test-interior"}
      assert set(test_df["grid_id"]) == {"181_90"}
  ```

  Add a second test to prove every test grid's four edges are filtered without adjacency checks:

  ```python
  def test_buffer_distance_filters_all_four_edges_without_adjacency_checks(
      tmp_path: Path,
  ) -> None:
      """Filter edge rows from every test grid without inspecting neighboring grids."""
      region_path = _write_regions(
          tmp_path,
          [("Region_A", _rectangle_polygon(0, 0, 5, 5))],
      )
      df = pd.DataFrame(
          {
              "sample_id": [
                  "train-grid",
                  "left-edge",
                  "right-edge",
                  "bottom-edge",
                  "top-edge",
                  "center",
                  "isolated-test-left-edge",
                  "isolated-test-center",
              ],
              "lon": [0.50, 1.05, 1.95, 1.50, 1.50, 1.50, 4.05, 4.50],
              "lat": [0.50, 1.50, 1.50, 1.05, 1.95, 1.50, 4.50, 4.50],
          }
      )

      with pytest.warns(UserWarning, match="Dropped 5 test rows"):
          train_df, test_df = SpatialSplitter(grid_size=1.0).split(
              df,
              lon_col="lon",
              lat_col="lat",
              region_path=region_path,
              region_col="region",
              test_size=2,
              random_state=42,
              buffer_distance=0.10,
          )

      assert "train-grid" in set(train_df["sample_id"])
      assert set(test_df["sample_id"]) == {"center", "isolated-test-center"}
  ```

  These tests rely on `test_size=1` or `test_size=2` and the existing deterministic group splitter behavior. If the exact selected test grids differ in the current implementation, keep the same behavioral assertions but adjust point placement after confirming the split with the pre-existing code.

- [ ] **Step 6: Run filtering tests and verify they fail**

  Run:

  ```bash
  conda run -n mapping pytest \
    tests/test_spatialSplit.py::test_buffer_distance_filters_only_test_grid_edges \
    tests/test_spatialSplit.py::test_buffer_distance_filters_all_four_edges_without_adjacency_checks -q
  ```

  Expected result before implementation:

  - Tests fail because no edge filtering is implemented.

- [ ] **Step 7: Implement test-set edge filtering**

  In `model0/utils/spatialSplit.py`, add a helper near `_finalize_output()`:

  ```python
  def _filter_test_grid_edges(
      test_df: Any,
      config: _SpatialSplitConfig,
  ) -> Any:
      """Remove test rows that fall inside the configured grid-edge buffer."""
      if config.buffer_distance is None:
          return test_df

      if config.buffer_distance >= config.grid_size / 2:
          warnings.warn(
              "buffer_distance is greater than or equal to half the grid size; "
              "test-set edge filtering may remove all test rows.",
              UserWarning,
              stacklevel=2,
          )

      left = config.x_origin + test_df[_X_BIN_COL] * config.grid_size
      right = left + config.grid_size
      bottom = config.y_origin + test_df[_Y_BIN_COL] * config.grid_size
      top = bottom + config.grid_size

      edge_distance = pd.concat(
          [
              test_df[_X_COORD_COL] - left,
              right - test_df[_X_COORD_COL],
              test_df[_Y_COORD_COL] - bottom,
              top - test_df[_Y_COORD_COL],
          ],
          axis=1,
      ).min(axis=1)
      edge_mask = edge_distance < config.buffer_distance
      dropped_count = int(edge_mask.sum())
      if dropped_count:
          warnings.warn(
              "Dropped "
              f"{dropped_count} test rows within buffer_distance of test grid edges.",
              UserWarning,
              stacklevel=2,
          )
      return test_df.loc[~edge_mask].copy()
  ```

  In `_finalize_output()`, call the helper after building `train_df` and `test_df`, before empty-output validation and before `keep_grid_id` handling:

  ```python
      test_df = _filter_test_grid_edges(test_df, config)
  ```

  Keep the existing empty train/test check after this call so filtering all test rows raises the current final empty-output error.

- [ ] **Step 8: Run filtering tests and verify they pass**

  Run:

  ```bash
  conda run -n mapping pytest \
    tests/test_spatialSplit.py::test_buffer_distance_filters_only_test_grid_edges \
    tests/test_spatialSplit.py::test_buffer_distance_filters_all_four_edges_without_adjacency_checks -q
  ```

  Expected result:

  - Both tests pass.

- [ ] **Step 9: Add failing warning and empty-test behavior tests**

  Add these tests near the new filtering tests:

  ```python
  def test_buffer_distance_warns_when_at_least_half_grid_size(tmp_path: Path) -> None:
      """Warn and continue when buffer_distance can erase the grid interior."""
      region_path = _write_regions(
          tmp_path,
          [("Region_A", _rectangle_polygon(0, 0, 3, 1))],
      )
      df = pd.DataFrame(
          {
              "lon": [0.50, 1.49, 1.50, 1.51],
              "lat": [0.50, 0.50, 0.50, 0.50],
          }
      )

      with pytest.warns(UserWarning, match="half the grid size"):
          train_df, test_df = SpatialSplitter(grid_size=1.0).split(
              df,
              lon_col="lon",
              lat_col="lat",
              region_path=region_path,
              region_col="region",
              test_size=1,
              random_state=42,
              buffer_distance=0.50,
          )

      assert not train_df.empty
      assert not test_df.empty
      assert set(test_df["lon"]) == {1.50}
  ```

  Add an empty-test assertion:

  ```python
  def test_buffer_distance_raises_when_all_test_rows_are_filtered(
      tmp_path: Path,
  ) -> None:
      """Raise the final empty-test error if edge filtering removes every test row."""
      region_path = _write_regions(
          tmp_path,
          [("Region_A", _rectangle_polygon(0, 0, 3, 1))],
      )
      df = pd.DataFrame(
          {
              "lon": [0.50, 1.05],
              "lat": [0.50, 0.50],
          }
      )

      with pytest.warns(UserWarning, match="Dropped 1 test rows"):
          with pytest.raises(ValueError, match="test_df=0"):
              SpatialSplitter(grid_size=1.0).split(
                  df,
                  lon_col="lon",
                  lat_col="lat",
                  region_path=region_path,
                  region_col="region",
                  test_size=1,
                  random_state=42,
                  buffer_distance=0.10,
              )
  ```

  Add a no-drop warning test:

  ```python
  def test_buffer_distance_emits_no_drop_warning_when_no_rows_filtered(
      tmp_path: Path,
  ) -> None:
      """Do not emit a drop-count warning when filtering removes no test rows."""
      region_path = _write_regions(
          tmp_path,
          [("Region_A", _rectangle_polygon(0, 0, 3, 1))],
      )
      df = pd.DataFrame(
          {
              "lon": [0.50, 1.50],
              "lat": [0.50, 0.50],
          }
      )

      with warnings.catch_warnings(record=True) as caught:
          warnings.simplefilter("always")
          train_df, test_df = SpatialSplitter(grid_size=1.0).split(
              df,
              lon_col="lon",
              lat_col="lat",
              region_path=region_path,
              region_col="region",
              test_size=1,
              random_state=42,
              buffer_distance=0.10,
          )

      assert not train_df.empty
      assert not test_df.empty
      assert not any("Dropped" in str(warning.message) for warning in caught)
  ```

- [ ] **Step 10: Run warning and empty-test tests and verify they fail**

  Run:

  ```bash
  conda run -n mapping pytest \
    tests/test_spatialSplit.py::test_buffer_distance_warns_when_at_least_half_grid_size \
    tests/test_spatialSplit.py::test_buffer_distance_raises_when_all_test_rows_are_filtered \
    tests/test_spatialSplit.py::test_buffer_distance_emits_no_drop_warning_when_no_rows_filtered -q
  ```

  Expected result before final implementation adjustments:

  - Any not-yet-covered behavior fails for the expected reason.

- [ ] **Step 11: Adjust implementation until warning and empty-test tests pass**

  Ensure `_filter_test_grid_edges()`:

  - Warns when `buffer_distance >= grid_size / 2`.
  - Filters with strict `<`, so exact half-grid interior points survive.
  - Emits the drop-count warning only when `dropped_count > 0`.
  - Leaves the final empty-test `ValueError` to the existing `_finalize_output()` non-empty check.

- [ ] **Step 12: Run warning and empty-test tests and verify they pass**

  Run:

  ```bash
  conda run -n mapping pytest \
    tests/test_spatialSplit.py::test_buffer_distance_warns_when_at_least_half_grid_size \
    tests/test_spatialSplit.py::test_buffer_distance_raises_when_all_test_rows_are_filtered \
    tests/test_spatialSplit.py::test_buffer_distance_emits_no_drop_warning_when_no_rows_filtered -q
  ```

  Expected result:

  - All three tests pass.

- [ ] **Step 13: Run the focused spatial split test file**

  Run:

  ```bash
  conda run -n mapping pytest tests/test_spatialSplit.py -q
  ```

  Expected result:

  - The full spatial split test file passes.

- [ ] **Step 14: Run ruff on changed Python files**

  Run:

  ```bash
  conda run -n mapping ruff check model0/utils/spatialSplit.py tests/test_spatialSplit.py
  ```

  Expected result:

  - Ruff exits successfully with no reported violations.

- [ ] **Step 15: Self-review and report**

  Review the diff:

  ```bash
  git diff -- model0/utils/spatialSplit.py tests/test_spatialSplit.py
  ```

  Confirm in the worker's final report:

  - `buffer_distance=None` preserves existing behavior.
  - Only `test_df` is filtered.
  - Strict `< buffer_distance` filtering is implemented.
  - Large-buffer and drop-count warnings match the spec.
  - Final empty `test_df` raises the existing final output error.
  - Verification commands run and their results.
  - Files changed.

  Do not commit unless explicitly instructed by the coordinating agent.

## Final Verification

After implementation and review, the coordinating agent must run fresh verification before claiming completion:

```bash
conda run -n mapping pytest tests/test_spatialSplit.py -q
conda run -n mapping ruff check model0/utils/spatialSplit.py tests/test_spatialSplit.py
```

If either command fails, inspect the failure, fix it with a failing test first when behavior changes, and rerun both commands.
