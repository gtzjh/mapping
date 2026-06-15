"""Reusable spatial train/test splitting by fixed grid and region."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Self, cast

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, FilePath, InstanceOf
from pydantic import model_validator
from sklearn.model_selection import GroupShuffleSplit


_LON_ORIGIN = -180.0
_LAT_ORIGIN = -90.0
_INTERNAL_ID_COL = "_spatialsplit_internal_id"
_X_COORD_COL = "_spatialsplit_x"
_Y_COORD_COL = "_spatialsplit_y"
_X_BIN_COL = "_spatialsplit_x_bin"
_Y_BIN_COL = "_spatialsplit_y_bin"
_GROUP_COL = "_spatialsplit_group"
_PUBLIC_GRID_ID_COL = "grid_id"
_ASSIGNED_REGION_COL = "_spatialsplit_region"
_CENTER_X_COL = "_spatialsplit_center_x"
_CENTER_Y_COL = "_spatialsplit_center_y"
_PROJECTED_ORDER_COL = "_spatialsplit_projection_order"
_INTERNAL_RESERVED_COLUMNS = frozenset(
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
        _PROJECTED_ORDER_COL,
    }
)
_COORDINATE_BOUNDS = (
    ("lon_col", "longitude", -180, 180),
    ("lat_col", "latitude", -90, 90),
)


class _SpatialSplitterConfig(BaseModel):
    """Validated reusable grid configuration for spatial splitting."""

    model_config = ConfigDict(strict=True)

    grid_size: float = Field(gt=0, allow_inf_nan=False)
    crs: Annotated[int, Field(ge=1)] | None = None


class _SpatialSplitConfig(BaseModel):
    """Validated configuration for region-stratified spatial group splitting."""

    model_config = ConfigDict(strict=True)

    df: InstanceOf[pd.DataFrame]
    lon_col: str = Field(pattern=r"\S")
    lat_col: str = Field(pattern=r"\S")
    region_path: FilePath = Field(strict=False)
    region_col: str = Field(pattern=r"\S")
    region_simplify_tolerance: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
    )
    buffer_distance: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
    )
    grid_size: float = Field(gt=0, allow_inf_nan=False)
    crs: Annotated[int, Field(ge=1)] | None = None
    x_origin: float = Field(allow_inf_nan=False)
    y_origin: float = Field(allow_inf_nan=False)
    test_size: (
        Annotated[int, Field(ge=1)]
        | Annotated[float, Field(gt=0, lt=1, allow_inf_nan=False)]
    ) = 0.2
    random_state: int = 42
    label_col: str | None = Field(default=None, pattern=r"\S")
    keep_grid_id: bool = False
    drop_na_coords: bool = True

    @model_validator(mode="after")
    def _validate_dataframe_contract(self) -> Self:
        """Validate DataFrame columns, reserved names, and row identity."""
        if self.lon_col == self.lat_col:
            raise ValueError("lon_col and lat_col must refer to different columns.")

        required_columns = [self.lon_col, self.lat_col]
        if self.label_col is not None:
            required_columns.append(self.label_col)
        required = pd.Index(required_columns)
        missing = required.difference(self.df.columns)
        collisions = _INTERNAL_RESERVED_COLUMNS.intersection(self.df.columns)

        if not missing.empty:
            raise ValueError(
                f"Required column is missing: {', '.join(missing.astype(str))}"
            )
        if collisions:
            raise ValueError(
                "Input DataFrame already contains reserved internal columns: "
                f"{', '.join(sorted(collisions))}"
            )
        if self.keep_grid_id and _PUBLIC_GRID_ID_COL in self.df.columns:
            raise ValueError(
                "Input DataFrame already contains the public grid ID output column "
                f"{_PUBLIC_GRID_ID_COL!r}."
            )
        if not self.df.index.is_unique:
            raise ValueError("df.index must be unique.")

        if self.label_col is None:
            rows_kept_for_label = pd.Series(True, index=self.df.index)
        else:
            rows_kept_for_label = ~self.df[self.label_col].isna()

        missing_coords = (
            self.df[[self.lon_col, self.lat_col]].isna().any(axis=1)
            & rows_kept_for_label
        )
        if missing_coords.any() and not self.drop_na_coords:
            raise ValueError(
                f"Found {int(missing_coords.sum())} rows with missing lon/lat "
                "coordinates."
            )

        checked_rows = rows_kept_for_label & ~missing_coords
        for attr, label, lower, upper in _COORDINATE_BOUNDS:
            column = getattr(self, attr)
            values = pd.to_numeric(self.df[column], errors="coerce")
            non_numeric = checked_rows & values.isna() & self.df[column].notna()
            if non_numeric.any():
                raise ValueError(f"Column {column!r} contains non-numeric values.")

            invalid = checked_rows & ~values.between(lower, upper, inclusive="both")
            if invalid.any():
                raise ValueError(
                    f"Invalid {label} values: "
                    f"{int(invalid.sum())} rows outside [{lower}, {upper}]; "
                    f"sample indices: {list(self.df.index[invalid][:5])}."
                )
        return self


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
        buffer_distance: float | None = None,
    ) -> tuple[Any, Any]:
        """Split a DataFrame into train/test sets by reusable spatial grids."""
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
            buffer_distance=buffer_distance,
        )
        data = _prepare_input_dataframe(config.df, config)
        data = _generate_grid(data, config)
        grid_table = _build_grid_center_table(data, config)
        grid_region = _assign_region_by_grid_centroid_duckdb(grid_table, config)
        data = _merge_region_assignments(data, grid_region, config)
        train_ids, test_ids = _split_by_region_group(data, config)
        return _finalize_output(data, train_ids, test_ids, config)


def _prepare_input_dataframe(
    df: Any,
    config: _SpatialSplitConfig,
) -> Any:
    """Prepare input rows for spatial grouping."""
    # Work on a copy to avoid mutating caller-owned input data.
    data = df.copy()

    # Persist stable row identifiers used through split/merge stages.
    data[_INTERNAL_ID_COL] = data.index.to_numpy()

    # Drop rows with missing labels before any coordinate-based filtering.
    if config.label_col is not None:
        missing_label_mask = data[config.label_col].isna()
        if missing_label_count := int(missing_label_mask.sum()):
            warnings.warn(
                f"Dropped {missing_label_count} rows with missing labels in "
                f"{config.label_col!r}.",
                UserWarning,
                stacklevel=2,
            )
            data = data.loc[~missing_label_mask].copy()
        if data.empty:
            raise ValueError(
                f"All rows were removed due to missing labels in {config.label_col!r}."
            )

    # Drop rows with missing coordinates and emit an explicit warning count.
    missing_mask = data[[config.lon_col, config.lat_col]].isna().any(axis=1)
    if missing_count := int(missing_mask.sum()):
        warnings.warn(
            f"Dropped {missing_count} rows with missing lon/lat coordinates.",
            UserWarning,
            stacklevel=2,
        )
        data = data.loc[~missing_mask].copy()

    # Convert coordinate columns to numeric dtypes for downstream grid logic.
    data[config.lon_col] = pd.to_numeric(data[config.lon_col], errors="coerce")
    data[config.lat_col] = pd.to_numeric(data[config.lat_col], errors="coerce")
    return data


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

    if config.crs is None:
        result.loc[np.isclose(result[_X_COORD_COL], 180), _X_BIN_COL] = int(
            math.ceil((180 - config.x_origin) / config.grid_size) - 1
        )
        result.loc[np.isclose(result[_Y_COORD_COL], 90), _Y_BIN_COL] = int(
            math.ceil((90 - config.y_origin) / config.grid_size) - 1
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


def _add_grid_coordinates(data: Any, config: _SpatialSplitConfig) -> Any:
    """Add x/y grid coordinate columns in the active grid CRS."""
    result = data.copy()
    if config.crs is None:
        result[_X_COORD_COL] = result[config.lon_col]
        result[_Y_COORD_COL] = result[config.lat_col]
        return result
    return _add_projected_grid_coordinates_duckdb(result, config)


def _add_projected_grid_coordinates_duckdb(
    data: Any,
    config: _SpatialSplitConfig,
) -> Any:
    """Project lon/lat point coordinates to the active grid CRS."""
    q_lon = _quote_ident(config.lon_col)
    q_lat = _quote_ident(config.lat_col)
    q_x = _quote_ident(_X_COORD_COL)
    q_y = _quote_ident(_Y_COORD_COL)
    q_order = _quote_ident(_PROJECTED_ORDER_COL)
    target_crs = _target_crs_name(config)
    ordered_data = data.copy()
    ordered_data[_PROJECTED_ORDER_COL] = np.arange(len(ordered_data))

    con = duckdb.connect(database=":memory:")
    try:
        _load_duckdb_spatial(con)
        con.register("input_points", ordered_data)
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
            ORDER BY {q_order}
            """,
            [target_crs, target_crs],
        ).fetchdf()
    finally:
        con.close()

    projected = projected.drop(columns=[_PROJECTED_ORDER_COL])
    projected.index = data.index
    return projected


def _target_crs_name(config: _SpatialSplitConfig) -> str:
    """Return the active grid CRS name used by DuckDB spatial."""
    return "EPSG:4326" if config.crs is None else f"EPSG:{config.crs}"


def _compute_grid_bin(
    values: Any,
    *,
    origin: float,
    grid_size: float,
) -> Any:
    """Compute grid bins with floor-based indexing."""
    return np.floor((values - origin) / grid_size).astype(int)


def _build_grid_center_table(
    data: Any,
    config: _SpatialSplitConfig,
) -> Any:
    """Return one grid centroid row per unique spatial group."""
    # Deduplicate by group and internal x/y bins.
    grid_table = data[[_GROUP_COL, _X_BIN_COL, _Y_BIN_COL]].drop_duplicates()
    grid_table = grid_table.copy()

    if config.crs is None:
        grid_table[_CENTER_X_COL] = _compute_clipped_lonlat_grid_center(
            grid_table[_X_BIN_COL],
            origin=config.x_origin,
            grid_size=config.grid_size,
            lower_bound=-180,
            upper_bound=180,
        )
        grid_table[_CENTER_Y_COL] = _compute_clipped_lonlat_grid_center(
            grid_table[_Y_BIN_COL],
            origin=config.y_origin,
            grid_size=config.grid_size,
            lower_bound=-90,
            upper_bound=90,
        )
    else:
        # Projected grids are unbounded in splitter coordinates.
        grid_table[_CENTER_X_COL] = (
            config.x_origin + (grid_table[_X_BIN_COL] + 0.5) * config.grid_size
        )
        grid_table[_CENTER_Y_COL] = (
            config.y_origin + (grid_table[_Y_BIN_COL] + 0.5) * config.grid_size
        )
    return grid_table[[_GROUP_COL, _CENTER_X_COL, _CENTER_Y_COL]]


def _compute_clipped_lonlat_grid_center(
    bins: Any,
    *,
    origin: float,
    grid_size: float,
    lower_bound: float,
    upper_bound: float,
) -> Any:
    """Compute lon/lat grid centers clipped to valid geographic bounds."""
    lower = np.maximum(origin + bins * grid_size, lower_bound)
    upper = np.minimum(origin + (bins + 1) * grid_size, upper_bound)
    return (lower + upper) / 2


def _assign_region_by_grid_centroid_duckdb(
    grid_table: Any,
    config: _SpatialSplitConfig,
) -> Any:
    """Read regions with DuckDB and assign each grid centroid to a region."""
    # Pre-quote dynamic identifiers for SQL safety and compatibility.
    q_group = _quote_ident(_GROUP_COL)
    q_center_x = _quote_ident(_CENTER_X_COL)
    q_center_y = _quote_ident(_CENTER_Y_COL)
    q_region = _quote_ident(config.region_col)
    path = str(config.region_path)
    target_crs = _target_crs_name(config)

    # Run region assignment in an isolated in-memory DuckDB connection.
    con = duckdb.connect(database=":memory:")
    try:
        # Ensure spatial extension is available for ST_* functions.
        _load_duckdb_spatial(con)

        # Inspect region file schema and CRS metadata before spatial joins.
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

        # Validate required region attributes and explicit CRS availability.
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

        # Register grid centroids and compute one assigned region per grid.
        con.register("grid_centers", grid_table)
        region_geometry = _region_geometry_expression(geom_col, config)
        sql_params: list[Any] = [source_crs, target_crs]
        if config.region_simplify_tolerance is not None:
            sql_params.append(config.region_simplify_tolerance)
        sql_params.append(path)
        sql = f"""
            WITH
            grids AS (
                SELECT
                    {q_group} AS spatial_group_value,
                    ST_Point({q_center_x}, {q_center_y}) AS grid_point
                FROM grid_centers
            ),
            regions AS (
                SELECT
                    {q_region} AS region_value,
                    {region_geometry} AS region_geom
                FROM ST_Read(?)
                WHERE {q_region} IS NOT NULL
            ),
            matches AS (
                SELECT
                    g.spatial_group_value,
                    r.region_value
                FROM grids g
                JOIN regions r
                    ON ST_Intersects(r.region_geom, g.grid_point)
            ),
            ranked AS (
                SELECT
                    spatial_group_value,
                    region_value,
                    ROW_NUMBER() OVER (
                        PARTITION BY spatial_group_value
                        ORDER BY region_value ASC
                    ) AS rn,
                    COUNT(*) OVER (
                        PARTITION BY spatial_group_value
                    ) AS n_matches
                FROM matches
            )
            SELECT
                spatial_group_value AS {q_group},
                region_value AS {_quote_ident(_ASSIGNED_REGION_COL)},
                n_matches
            FROM ranked
            WHERE rn = 1
        """
        grid_region = con.execute(sql, sql_params).fetchdf()
    finally:
        # Always close the connection, including validation/query failures.
        con.close()

    # Return an empty frame with stable columns when no centroids matched.
    if grid_region.empty:
        return pd.DataFrame(columns=[_GROUP_COL, _ASSIGNED_REGION_COL])

    # Warn when multiple polygons match one centroid and deterministic tie-break is used.
    multiple_matches = grid_region["n_matches"] > 1
    if multiple_matches.any():
        sample_groups = grid_region.loc[multiple_matches, _GROUP_COL].head(5).tolist()
        warnings.warn(
            "Found multiple region matches for "
            f"{int(multiple_matches.sum())} grid centroids; selected the first "
            f"region after sorting by {config.region_col}. "
            f"Sample groups: {sample_groups}.",
            UserWarning,
            stacklevel=2,
        )
    return grid_region[[_GROUP_COL, _ASSIGNED_REGION_COL]]


def _region_geometry_expression(geom_col: str, config: _SpatialSplitConfig) -> str:
    """Return the DuckDB expression used for comparable region geometries."""
    transformed = f"ST_Transform({_quote_ident(geom_col)}, ?, ?, true)"
    if config.region_simplify_tolerance is None:
        return transformed
    return f"ST_SimplifyPreserveTopology({transformed}, ?)"


def _quote_ident(name: str) -> str:
    """Quote a DuckDB SQL identifier."""
    # Escape embedded double quotes and wrap the identifier in double quotes.
    return '"' + name.replace('"', '""') + '"'


def _merge_region_assignments(
    data: Any,
    grid_region: Any,
    config: _SpatialSplitConfig,
) -> Any:
    """Attach assigned regions to samples and drop unmatched grids with warnings."""
    # Merge grid-level region assignments back to sample rows.
    grid_region_indexed = grid_region.set_index(_GROUP_COL)
    result = data.join(grid_region_indexed, on=_GROUP_COL)

    # Warn and remove rows whose grid centroid did not match any region.
    unmatched_mask = result[_ASSIGNED_REGION_COL].isna()
    if unmatched_mask.any():
        unmatched_groups = result.loc[unmatched_mask, _GROUP_COL].nunique()
        unmatched_rows = int(unmatched_mask.sum())
        warnings.warn(
            "Dropped unmatched spatial grids with no region assignment: "
            f"{unmatched_groups} grids and {unmatched_rows} rows.",
            UserWarning,
            stacklevel=2,
        )
        result = result.loc[~unmatched_mask].copy()

    # Fail fast if all rows were removed during unmatched-grid filtering.
    if result.empty:
        raise ValueError("All rows were removed as unmatched region assignments.")
    return result


def _split_by_region_group(
    data: Any,
    config: _SpatialSplitConfig,
) -> tuple[list[Any], list[Any]]:
    """Split internal row IDs by spatial group independently inside each region."""
    # Derive one region-level seed stream from the global random_state.
    rng = np.random.default_rng(config.random_state)
    train_ids: list[Any] = []
    test_ids: list[Any] = []

    # Split each assigned region independently by spatial groups.
    for region_value, region_data in data.groupby(_ASSIGNED_REGION_COL, sort=True):
        n_region_groups = int(region_data[_GROUP_COL].nunique())

        # Put single-grid regions entirely into test with a warning.
        if n_region_groups == 1:
            warnings.warn(
                f"Region {region_value!r} has a single spatial group; "
                "all rows for that region were assigned to test.",
                UserWarning,
                stacklevel=2,
            )
            test_ids.extend(region_data[_INTERNAL_ID_COL].tolist())
            continue

        # Validate region-level test_size before invoking GroupShuffleSplit.
        _validate_region_group_test_size(
            region_value=region_value,
            n_region_groups=n_region_groups,
            test_size=config.test_size,
        )

        # Use one derived seed per region for deterministic region-local splits.
        region_seed = int(rng.integers(0, 2**32 - 1))
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=config.test_size,
            random_state=region_seed,
        )
        train_pos, test_pos = next(
            splitter.split(region_data, groups=region_data[_GROUP_COL])
        )
        train_ids.extend(region_data.iloc[train_pos][_INTERNAL_ID_COL].tolist())
        test_ids.extend(region_data.iloc[test_pos][_INTERNAL_ID_COL].tolist())

    return train_ids, test_ids


def _validate_region_group_test_size(
    *,
    region_value: Any,
    n_region_groups: int,
    test_size: int | float,
) -> None:
    """Reject region-level split settings that would leave train or test empty."""
    # Validate region-level split cardinality after config-level checks.
    n_test_groups = (
        test_size
        if isinstance(test_size, int)
        else int(math.ceil(n_region_groups * test_size))
    )
    if n_test_groups >= n_region_groups:
        raise ValueError(
            f"Region {region_value!r} has {n_region_groups} spatial groups; "
            f"test_size={test_size} would leave no training groups."
        )
    if n_test_groups <= 0:
        raise ValueError(
            f"Region {region_value!r} has {n_region_groups} spatial groups; "
            f"test_size={test_size} would leave an empty split."
        )


def _finalize_output(
    data: Any,
    train_ids: Sequence[Any],
    test_ids: Sequence[Any],
    config: _SpatialSplitConfig,
) -> tuple[Any, Any]:
    """Build final train/test DataFrames and remove internal columns."""
    # Select rows by the internal ID column.
    train_mask = data[_INTERNAL_ID_COL].isin(train_ids)
    test_mask = data[_INTERNAL_ID_COL].isin(test_ids)
    train_df = data.loc[train_mask].copy()
    test_df = data.loc[test_mask].copy()
    test_df = _filter_test_grid_edges(test_df, config)

    if train_df.empty or test_df.empty:
        raise ValueError(
            "Final train_df and test_df must both contain at least one row; "
            f"got train_df={len(train_df)} rows and test_df={len(test_df)} rows."
        )

    # Verify train/test index and spatial group isolation invariants before
    # removing split bookkeeping columns from the public outputs.
    _validate_split_invariants(train_df, test_df, config)
    _warn_if_test_has_unseen_labels(train_df, test_df, config)

    if config.keep_grid_id:
        train_df[_PUBLIC_GRID_ID_COL] = train_df[_GROUP_COL]
        test_df[_PUBLIC_GRID_ID_COL] = test_df[_GROUP_COL]

    # Drop internal bookkeeping, intermediate grid/centroid, and split columns.
    drop_columns = list(_INTERNAL_RESERVED_COLUMNS)
    train_df = train_df.drop(columns=drop_columns, errors="ignore")
    test_df = test_df.drop(columns=drop_columns, errors="ignore")

    return train_df, test_df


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


def _warn_if_test_has_unseen_labels(
    train_df: Any,
    test_df: Any,
    config: _SpatialSplitConfig,
) -> None:
    """Warn when test labels contain values absent from train labels."""
    if config.label_col is None:
        return

    train_labels = set(train_df[config.label_col].dropna().unique())
    test_labels = set(test_df[config.label_col].dropna().unique())
    unseen_labels = sorted(test_labels.difference(train_labels), key=str)
    if unseen_labels:
        sample_labels = unseen_labels[:5]
        warnings.warn(
            "test labels contain values absent from train labels: "
            f"{len(unseen_labels)} labels; sample labels: {sample_labels}.",
            UserWarning,
            stacklevel=2,
        )


def _validate_split_invariants(
    train_df: Any,
    test_df: Any,
    config: _SpatialSplitConfig,
) -> None:
    """Verify that train/test rows and spatial groups do not overlap."""
    # Raise an internal error if train/test indices overlap.
    index_overlap = set(train_df.index).intersection(test_df.index)
    if index_overlap:
        raise RuntimeError(
            f"Internal split error: overlapping indices {index_overlap}."
        )

    # Raise an internal error if train/test spatial groups overlap.
    group_overlap = set(train_df[_GROUP_COL]).intersection(test_df[_GROUP_COL])
    if group_overlap:
        raise RuntimeError(
            f"Internal split error: overlapping spatial groups {group_overlap}."
        )


def _load_duckdb_spatial(con: duckdb.DuckDBPyConnection) -> None:
    """Load DuckDB spatial, installing it only when needed."""
    # Try loading first to avoid installation work when extension is present.
    try:
        con.execute("LOAD spatial")
        return
    except duckdb.Error:
        pass

    # Fallback: install then load when the extension is not already available.
    try:
        con.execute("INSTALL spatial")
        con.execute("LOAD spatial")
    except duckdb.Error as exc:
        # Normalize low-level DuckDB errors into a single actionable runtime error.
        raise RuntimeError(
            "DuckDB spatial extension installation or loading failed. "
            "Check network access, DuckDB extension availability, and runtime permissions."
        ) from exc
