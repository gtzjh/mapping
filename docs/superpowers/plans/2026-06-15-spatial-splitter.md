# SpatialSplitter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the one-shot `train_test_spatialsplit` API with a reusable `SpatialSplitter` object that fixes grid definition and supports optional projected CRS grids.

**Architecture:** Keep the existing spatial split pipeline in `model0/utils/spatialSplit.py`, but move split orchestration into `SpatialSplitter.split()`. The splitter constructor validates reusable grid settings (`grid_size`, optional integer WKID `crs`), while per-split validation remains in an internal Pydantic model. DuckDB spatial handles projected point transformation and region geometry transformation.

**Tech Stack:** Python 3.12, pandas, numpy, Pydantic v2, DuckDB spatial, scikit-learn `GroupShuffleSplit`, pytest, ruff. All commands must run with `conda run -n mapping`.

---

## Scope And Existing State

Only modify:

- `model0/utils/spatialSplit.py`
- `tests/test_spatialSplit.py`

Do not update `model0/data_loader.py`, `model0/utils/__init__.py`, or other project call sites in this pass, even though they may still import the removed function.

Current dirty state before this plan:

- `model0/utils/spatialSplit.py` has an unrelated local edit removing `# type: ignore[import-untyped]` from the `GroupShuffleSplit` import. Preserve that state.
- Older docs files may be deleted in the worktree. Do not touch those deletions.

Design source:

- `docs/superpowers/specs/2026-06-15-spatial-splitter-design.md`

## Target Public API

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

Constructor:

```python
class SpatialSplitter:
    def __init__(self, grid_size: float, crs: int | None = None) -> None:
        ...
```

Per-split method:

```python
def split(
    self,
    df: Any,
    lon_col: str,
    lat_col: str,
    region_path: str | Path,
    region_col: str,
    *,
    test_size: int | float = 0.2,
    random_state: int = 42,
    label_col: str | None = None,
    keep_grid_id: bool = False,
    drop_na_coords: bool = True,
    region_simplify_tolerance: float | None = None,
) -> tuple[Any, Any]:
    ...
```

`train_test_spatialsplit` must be removed from `model0/utils/spatialSplit.py`.

## Internal Naming

Rename internal grid columns from lon/lat-specific names to x/y-specific names:

```python
_X_BIN_COL = "_spatialsplit_x_bin"
_Y_BIN_COL = "_spatialsplit_y_bin"
_X_COORD_COL = "_spatialsplit_x"
_Y_COORD_COL = "_spatialsplit_y"
_CENTER_X_COL = "_spatialsplit_center_x"
_CENTER_Y_COL = "_spatialsplit_center_y"
```

Keep:

```python
_GROUP_COL = "_spatialsplit_group"
_PUBLIC_GRID_ID_COL = "grid_id"
_ASSIGNED_REGION_COL = "_spatialsplit_region"
```

Update reserved column validation and output cleanup to use the new names.

## Task 1: Rewrite Tests For The New API

**Files:**

- Modify: `tests/test_spatialSplit.py`

- [ ] **Step 1: Update imports and helpers**

Change imports so tests use `SpatialSplitter`, not `train_test_spatialsplit`:

```python
import duckdb
import model0.utils.spatialSplit as split_module
from model0.utils.spatialSplit import (
    SpatialSplitter,
    _assign_region_by_grid_centroid_duckdb,
)
```

Remove `import model0.utils as spatialsplit` and remove `train_test_spatialsplit` imports.

Replace `_split()` with:

```python
def _split(
    df: pd.DataFrame,
    region_path: Path,
    *,
    grid_size: float = 1.0,
    crs: int | None = None,
    **overrides: object,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Call SpatialSplitter with defaults that keep tests concise."""
    kwargs = {
        "lon_col": "lon",
        "lat_col": "lat",
        "region_path": region_path,
        "region_col": "region",
        "test_size": 0.4,
        "random_state": 42,
    }
    kwargs.update(overrides)
    return SpatialSplitter(grid_size=grid_size, crs=crs).split(df, **kwargs)
```

Replace `_config()` with:

```python
def _config(
    df: pd.DataFrame,
    region_path: Path,
    *,
    grid_size: float = 1.0,
    crs: int | None = None,
    lon_col: str = "lon",
    lat_col: str = "lat",
    region_col: str = "region",
    test_size: int | float = 0.4,
    random_state: int = 42,
) -> split_module._SpatialSplitConfig:
    """Build a validated split config with the same defaults as _split."""
    splitter = SpatialSplitter(grid_size=grid_size, crs=crs)
    return split_module._SpatialSplitConfig(
        df=df,
        lon_col=lon_col,
        lat_col=lat_col,
        region_path=region_path,
        region_col=region_col,
        grid_size=splitter.grid_size,
        crs=splitter.crs,
        x_origin=splitter.x_origin,
        y_origin=splitter.y_origin,
        test_size=test_size,
        random_state=random_state,
    )
```

Update `_grid_keys()` to accept generic grid settings:

```python
def _grid_keys(
    df: pd.DataFrame,
    *,
    x_origin: float = -180.0,
    y_origin: float = -90.0,
    grid_size: float = 1.0,
) -> set[str]:
    """Compute expected lon/lat grid keys from public lon/lat output columns."""
    x_bins = ((df["lon"] - x_origin) / grid_size).map(math.floor).astype(str)
    y_bins = ((df["lat"] - y_origin) / grid_size).map(math.floor).astype(str)
    return set(x_bins + "_" + y_bins)
```

- [ ] **Step 2: Replace public API tests**

Replace the current `test_public_api_hides_internal_configuration`, `test_public_api_exposes_label_col`, and `test_public_api_exposes_keep_grid_id` with:

```python
def test_public_api_exposes_spatial_splitter_only() -> None:
    """Expose the reusable splitter and remove the old one-shot function."""
    assert hasattr(split_module, "SpatialSplitter")
    assert not hasattr(split_module, "train_test_spatialsplit")


def test_spatial_splitter_constructor_owns_grid_definition() -> None:
    """Keep reusable grid settings on the splitter constructor."""
    signature = inspect.signature(SpatialSplitter)
    assert list(signature.parameters) == ["grid_size", "crs"]
    assert signature.parameters["crs"].default is None


def test_spatial_split_method_exposes_per_split_options() -> None:
    """Expose split-specific options on SpatialSplitter.split."""
    signature = inspect.signature(SpatialSplitter.split)
    assert "grid_size" not in signature.parameters
    assert "crs" not in signature.parameters
    assert signature.parameters["label_col"].default is None
    assert signature.parameters["keep_grid_id"].default is False
```

- [ ] **Step 3: Replace hidden-configuration keyword test**

Update `test_rejects_hidden_configuration_keywords` to call `SpatialSplitter(grid_size=1.0).split(...)` through `_split` and expect unexpected keywords for the old internal names. Keep the same parameter list and assertion:

```python
with pytest.raises(TypeError, match=hidden_parameter):
    _split(many_grid_df, two_region_path, **{hidden_parameter: "ignored"})
```

- [ ] **Step 4: Replace grid parameter validation tests**

Replace `test_rejects_non_finite_grid_parameters` with:

```python
@pytest.mark.parametrize("grid_size", [0, -1, math.nan, math.inf, "1.0", True])
def test_rejects_invalid_grid_size(grid_size: object) -> None:
    """Raise a validation error when grid_size is invalid."""
    with pytest.raises(ValidationError, match="grid_size"):
        SpatialSplitter(grid_size=cast(float, grid_size))
```

Add CRS validation:

```python
@pytest.mark.parametrize("crs", ["EPSG:3035", 3035.0, True, 0, -1])
def test_rejects_invalid_crs(crs: object) -> None:
    """Accept only positive integer WKID CRS values or None."""
    with pytest.raises(ValidationError, match="crs"):
        SpatialSplitter(grid_size=1.0, crs=cast(int, crs))
```

Add valid constructor test:

```python
def test_accepts_lonlat_and_projected_grid_configurations() -> None:
    """Accept lon/lat degree grids and integer projected CRS grids."""
    lonlat = SpatialSplitter(grid_size=0.1)
    projected = SpatialSplitter(grid_size=10_000, crs=3035)

    assert lonlat.grid_size == 0.1
    assert lonlat.crs is None
    assert lonlat.x_origin == -180.0
    assert lonlat.y_origin == -90.0
    assert projected.grid_size == 10_000
    assert projected.crs == 3035
    assert projected.x_origin == 0.0
    assert projected.y_origin == 0.0
```

- [ ] **Step 5: Replace direct old-function calls**

Update `test_lon_lat_max_values_are_clamped_to_last_valid_grid` to call:

```python
train_df, test_df = SpatialSplitter(grid_size=1.0).split(
    df,
    lon_col="lon",
    lat_col="lat",
    region_path=region_path,
    region_col="region",
    test_size=1,
)
```

Update `test_rejects_empty_final_train_or_test` similarly.

- [ ] **Step 6: Update internal reserved and output column assertions**

Replace old reserved names:

```python
"_spatialsplit_lon_bin",
"_spatialsplit_lat_bin",
"_spatialsplit_center_lon",
"_spatialsplit_center_lat",
```

with:

```python
"_spatialsplit_x",
"_spatialsplit_y",
"_spatialsplit_x_bin",
"_spatialsplit_y_bin",
"_spatialsplit_center_x",
"_spatialsplit_center_y",
```

Make the same replacement in `test_output_fields_and_row_counts` and
`test_keep_grid_id_outputs_public_grid_column`.

- [ ] **Step 7: Update grid-center region assignment tests**

Change manual `grid_table` columns from center lon/lat to center x/y:

```python
grid_table = pd.DataFrame(
    {
        "_spatialsplit_group": ["180_91", "190_91"],
        "_spatialsplit_center_x": [0.5, 10.5],
        "_spatialsplit_center_y": [1.5, 1.5],
    }
)
```

Expected index keys should match the groups above.

For the multiple-region match test, use:

```python
grid_table = pd.DataFrame(
    {
        "_spatialsplit_group": ["181_91"],
        "_spatialsplit_center_x": [1.5],
        "_spatialsplit_center_y": [1.5],
    }
)
```

- [ ] **Step 8: Add projected CRS behavior tests**

Add a helper to transform lon/lat to projected x/y in tests:

```python
def _project_points(points: pd.DataFrame, crs: int) -> pd.DataFrame:
    """Return projected x/y coordinates for lon/lat points using DuckDB spatial."""
    con = duckdb.connect(database=":memory:")
    try:
        split_module._load_duckdb_spatial(con)
        con.register("points", points)
        return con.execute(
            """
            SELECT
                ST_X(
                    ST_Transform(
                        ST_Point(lon, lat),
                        'EPSG:4326',
                        ?,
                        true
                    )
                ) AS x,
                ST_Y(
                    ST_Transform(
                        ST_Point(lon, lat),
                        'EPSG:4326',
                        ?,
                        true
                    )
                ) AS y
            FROM points
            """,
            [f"EPSG:{crs}", f"EPSG:{crs}"],
        ).fetchdf()
    finally:
        con.close()
```

Add:

```python
def test_projected_crs_split_uses_meter_grid_and_region_assignment(
    two_region_path: Path,
) -> None:
    """Transform lon/lat points to projected CRS before grid assignment."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 0.3, 1.2, 10.2, 10.3, 11.2],
            "lat": [1.2, 1.3, 1.2, 1.2, 1.3, 1.2],
        }
    )

    train_df, test_df = _split(
        df,
        two_region_path,
        grid_size=100_000,
        crs=3857,
        test_size=1,
        keep_grid_id=True,
    )

    combined = _combined(train_df, test_df)
    projected = _project_points(combined[["lon", "lat"]], crs=3857)
    expected_grid_ids = (
        (projected["x"] / 100_000).map(math.floor).astype(str)
        + "_"
        + (projected["y"] / 100_000).map(math.floor).astype(str)
    )
    assert set(combined["grid_id"]) == set(expected_grid_ids)
    assert set(train_df["grid_id"]).isdisjoint(test_df["grid_id"])
```

Add:

```python
def test_reused_splitter_keeps_grid_ids_stable(two_region_path: Path) -> None:
    """Reuse one splitter across overlapping data without changing grid IDs."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 2.2, 10.2, 11.2, 12.2],
            "lat": [1.2] * 6,
        }
    )
    splitter = SpatialSplitter(grid_size=1.0)

    train_df, test_df = splitter.split(
        df,
        lon_col="lon",
        lat_col="lat",
        region_path=two_region_path,
        region_col="region",
        test_size=1,
        keep_grid_id=True,
        random_state=7,
    )
    subset_train, subset_test = splitter.split(
        pd.concat([train_df, test_df]).sort_index().drop(columns=["grid_id"]),
        lon_col="lon",
        lat_col="lat",
        region_path=two_region_path,
        region_col="region",
        test_size=1,
        keep_grid_id=True,
        random_state=9,
    )

    first_ids = pd.concat([train_df, test_df]).sort_index()["grid_id"]
    second_ids = pd.concat([subset_train, subset_test]).sort_index()["grid_id"]
    pd.testing.assert_series_equal(first_ids, second_ids)
```

- [ ] **Step 9: Run tests and verify RED**

Run:

```bash
conda run -n mapping pytest tests/test_spatialSplit.py -q
```

Expected before implementation: FAIL during import or test collection because `SpatialSplitter` is not implemented and `train_test_spatialsplit` still exists.

## Task 2: Implement `SpatialSplitter` And Generic Grid Coordinates

**Files:**

- Modify: `model0/utils/spatialSplit.py`
- Test: `tests/test_spatialSplit.py`

- [ ] **Step 1: Add splitter config model and public class**

Add:

```python
class _SpatialSplitterConfig(BaseModel):
    """Validated reusable grid configuration for spatial splitting."""

    model_config = ConfigDict(strict=True)

    grid_size: float = Field(gt=0, allow_inf_nan=False)
    crs: Annotated[int, Field(ge=1)] | None = None


class SpatialSplitter:
    """Split lon/lat samples by a reusable spatial grid definition."""

    def __init__(self, grid_size: float, crs: int | None = None) -> None:
        config = _SpatialSplitterConfig(grid_size=grid_size, crs=crs)
        self.grid_size = config.grid_size
        self.crs = config.crs
        self.x_origin = _LON_ORIGIN if self.crs is None else 0.0
        self.y_origin = _LAT_ORIGIN if self.crs is None else 0.0

    def split(
        self,
        df: Any,
        lon_col: str,
        lat_col: str,
        region_path: str | Path,
        region_col: str,
        *,
        test_size: int | float = 0.2,
        random_state: int = 42,
        label_col: str | None = None,
        keep_grid_id: bool = False,
        drop_na_coords: bool = True,
        region_simplify_tolerance: float | None = None,
    ) -> tuple[Any, Any]:
        config = _SpatialSplitConfig(
            df=df,
            lon_col=lon_col,
            lat_col=lat_col,
            region_path=cast(Path, region_path),
            region_col=region_col,
            grid_size=self.grid_size,
            crs=self.crs,
            x_origin=self.x_origin,
            y_origin=self.y_origin,
            test_size=test_size,
            random_state=random_state,
            label_col=label_col,
            keep_grid_id=keep_grid_id,
            drop_na_coords=drop_na_coords,
            region_simplify_tolerance=region_simplify_tolerance,
        )
        data = _prepare_input_dataframe(config.df, config)
        data = _generate_grid(data, config)
        grid_table = _build_grid_center_table(data, config)
        grid_region = _assign_region_by_grid_centroid_duckdb(grid_table, config)
        data = _merge_region_assignments(data, grid_region, config)
        train_ids, test_ids = _split_by_region_group(data, config)
        return _finalize_output(data, train_ids, test_ids, config)
```

- [ ] **Step 2: Remove old function**

Delete the entire `train_test_spatialsplit(...)` function.

- [ ] **Step 3: Update `_SpatialSplitConfig` fields**

Replace:

```python
lon_step: float = Field(gt=0, allow_inf_nan=False)
lat_step: float = Field(gt=0, allow_inf_nan=False)
```

with:

```python
grid_size: float = Field(gt=0, allow_inf_nan=False)
crs: Annotated[int, Field(ge=1)] | None = None
x_origin: float = Field(allow_inf_nan=False)
y_origin: float = Field(allow_inf_nan=False)
```

- [ ] **Step 4: Rename internal constants**

Replace constants as described in the "Internal Naming" section. Ensure `_INTERNAL_RESERVED_COLUMNS` includes:

```python
{
    _INTERNAL_ID_COL,
    _X_COORD_COL,
    _Y_COORD_COL,
    _X_BIN_COL,
    _Y_BIN_COL,
    _GROUP_COL,
    _ASSIGNED_REGION_COL,
    _CENTER_X_COL,
    _CENTER_Y_COL,
}
```

- [ ] **Step 5: Replace `_generate_lonlat_grid`**

Replace `_generate_lonlat_grid` with `_generate_grid`:

```python
def _generate_grid(
    data: Any,
    config: _SpatialSplitConfig,
) -> Any:
    """Add internal grid coordinates, bins, and spatial group column."""
    result = _add_grid_coordinates(data, config)
    result[_X_BIN_COL] = _compute_grid_bin(
        result[_X_COORD_COL],
        origin=config.x_origin,
        grid_size=config.grid_size,
    )
    result[_Y_BIN_COL] = _compute_grid_bin(
        result[_Y_COORD_COL],
        origin=config.y_origin,
        grid_size=config.grid_size,
    )
    result[_GROUP_COL] = (
        result[_X_BIN_COL].astype(str) + "_" + result[_Y_BIN_COL].astype(str)
    )

    group_sizes = result[_GROUP_COL].value_counts()
    if (group_sizes == 1).any() and (group_sizes > 1).any():
        warnings.warn(
            "One or more spatial groups contain a single sample.",
            UserWarning,
            stacklevel=2,
        )
    return result
```

Add:

```python
def _add_grid_coordinates(data: Any, config: _SpatialSplitConfig) -> Any:
    """Add x/y grid coordinate columns in the active grid CRS."""
    result = data.copy()
    if config.crs is None:
        result[_X_COORD_COL] = result[config.lon_col]
        result[_Y_COORD_COL] = result[config.lat_col]
        return result
    return _add_projected_grid_coordinates_duckdb(result, config)
```

- [ ] **Step 6: Add DuckDB point projection helper**

Add:

```python
def _add_projected_grid_coordinates_duckdb(
    data: Any,
    config: _SpatialSplitConfig,
) -> Any:
    """Project lon/lat point coordinates to the active grid CRS."""
    q_lon = _quote_ident(config.lon_col)
    q_lat = _quote_ident(config.lat_col)
    q_x = _quote_ident(_X_COORD_COL)
    q_y = _quote_ident(_Y_COORD_COL)
    target_crs = _target_crs_name(config)
    con = duckdb.connect(database=":memory:")
    try:
        _load_duckdb_spatial(con)
        con.register("input_points", data)
        projected = con.execute(
            f"""
            SELECT
                *,
                ST_X(
                    ST_Transform(
                        ST_Point({q_lon}, {q_lat}),
                        'EPSG:4326',
                        ?,
                        true
                    )
                ) AS {q_x},
                ST_Y(
                    ST_Transform(
                        ST_Point({q_lon}, {q_lat}),
                        'EPSG:4326',
                        ?,
                        true
                    )
                ) AS {q_y}
            FROM input_points
            """,
            [target_crs, target_crs],
        ).fetchdf()
    finally:
        con.close()
    projected.index = data.index
    return projected
```

Add:

```python
def _target_crs_name(config: _SpatialSplitConfig) -> str:
    """Return the active grid CRS name used by DuckDB spatial."""
    return "EPSG:4326" if config.crs is None else f"EPSG:{config.crs}"
```

- [ ] **Step 7: Replace binning helper**

Replace `_compute_clamped_bin` with:

```python
def _compute_grid_bin(
    values: Any,
    *,
    origin: float,
    grid_size: float,
) -> Any:
    """Compute grid bins with floor-based indexing."""
    return np.floor((values - origin) / grid_size).astype(int)
```

Then add lon/lat upper-bound clamping inside `_generate_grid` only for `crs is None`:

```python
    if config.crs is None:
        result.loc[np.isclose(result[_X_COORD_COL], 180), _X_BIN_COL] = int(
            math.ceil((180 - config.x_origin) / config.grid_size) - 1
        )
        result.loc[np.isclose(result[_Y_COORD_COL], 90), _Y_BIN_COL] = int(
            math.ceil((90 - config.y_origin) / config.grid_size) - 1
        )
```

Place the clamping immediately after computing `_X_BIN_COL` and `_Y_BIN_COL`.

- [ ] **Step 8: Update grid center table**

Replace `_build_grid_center_table` internals with:

```python
grid_table = data[[_GROUP_COL, _X_BIN_COL, _Y_BIN_COL]].drop_duplicates()
grid_table = grid_table.copy()
grid_table[_CENTER_X_COL] = (
    config.x_origin + (grid_table[_X_BIN_COL] + 0.5) * config.grid_size
)
grid_table[_CENTER_Y_COL] = (
    config.y_origin + (grid_table[_Y_BIN_COL] + 0.5) * config.grid_size
)
return grid_table[[_GROUP_COL, _CENTER_X_COL, _CENTER_Y_COL]]
```

- [ ] **Step 9: Update region assignment SQL**

In `_assign_region_by_grid_centroid_duckdb`, quote center x/y columns:

```python
q_center_x = _quote_ident(_CENTER_X_COL)
q_center_y = _quote_ident(_CENTER_Y_COL)
```

Use:

```sql
ST_Point({q_center_x}, {q_center_y}) AS grid_point
```

Set `target_crs = _target_crs_name(config)` and initialize SQL params as:

```python
sql_params: list[Any] = [source_crs, target_crs]
```

Then update `_region_geometry_expression`.

- [ ] **Step 10: Update `_region_geometry_expression`**

Change it to:

```python
def _region_geometry_expression(geom_col: str, config: _SpatialSplitConfig) -> str:
    """Return the DuckDB expression used for comparable region geometries."""
    transformed = f"ST_Transform({_quote_ident(geom_col)}, ?, ?, true)"
    if config.region_simplify_tolerance is None:
        return transformed
    return f"ST_SimplifyPreserveTopology({transformed}, ?)"
```

If simplify tolerance exists, append it after the two CRS params and before `path`.

- [ ] **Step 11: Update docstrings and import usage**

Update module docstring to:

```python
"""Reusable spatial train/test splitting by fixed grid and region."""
```

Keep `cast` import because `SpatialSplitter.split()` uses it.

- [ ] **Step 12: Run focused tests**

Run:

```bash
conda run -n mapping pytest tests/test_spatialSplit.py -q
```

Expected after implementation: all `tests/test_spatialSplit.py` tests pass.

## Task 3: Final Verification And Cleanup

**Files:**

- Review: `model0/utils/spatialSplit.py`
- Review: `tests/test_spatialSplit.py`

- [ ] **Step 1: Run ruff on changed Python files**

Run:

```bash
conda run -n mapping python -m ruff check model0/utils/spatialSplit.py tests/test_spatialSplit.py
```

Expected: exit 0.

- [ ] **Step 2: Run focused pytest**

Run:

```bash
conda run -n mapping pytest tests/test_spatialSplit.py -q
```

Expected: exit 0.

- [ ] **Step 3: Inspect public API absence locally**

Run:

```bash
conda run -n mapping python - <<'PY'
import inspect
import model0.utils.spatialSplit as spatial_split

assert hasattr(spatial_split, "SpatialSplitter")
assert not hasattr(spatial_split, "train_test_spatialsplit")
print(inspect.signature(spatial_split.SpatialSplitter))
print(inspect.signature(spatial_split.SpatialSplitter.split))
PY
```

Expected: prints constructor and split signatures and exits 0.

- [ ] **Step 4: Python completion review**

Review only:

- `model0/utils/spatialSplit.py`
- `tests/test_spatialSplit.py`

Checklist:

- Public API is `SpatialSplitter`.
- Old `train_test_spatialsplit` function is absent from `model0/utils/spatialSplit.py`.
- Constructor owns only `grid_size` and `crs`.
- `.split()` owns per-split options.
- `crs=None` uses degree grid with origin `(-180, -90)`.
- Integer `crs` uses projected grid with origin `(0, 0)`.
- Input point validation remains lon/lat based.
- DuckDB connections close in `finally` blocks.
- Internal columns are removed from outputs.
- `grid_id` is stable `x_bin_y_bin`.

- [ ] **Step 5: Summarize remaining known scope gap**

The final report must explicitly state that project call sites outside this module were not updated by request, so existing imports from `model0.utils` or `model0/data_loader.py` may still need a later migration.
