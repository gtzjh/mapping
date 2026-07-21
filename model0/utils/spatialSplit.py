"""Reusable spatial train/test splitting by fixed grid and region."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Sequence
from numbers import Real
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


logger = logging.getLogger(__name__)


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
_GRID_MIN_X_COL = "_spatialsplit_grid_min_x"
_GRID_MIN_Y_COL = "_spatialsplit_grid_min_y"
_GRID_MAX_X_COL = "_spatialsplit_grid_max_x"
_GRID_MAX_Y_COL = "_spatialsplit_grid_max_y"
_PROJECTED_ORDER_COL = "_spatialsplit_projection_order"
CoordinateValues = tuple[pd.Series, pd.Series]
_ACTIVE_RESERVED_COLUMNS = frozenset(
    {
        _INTERNAL_ID_COL,
        _X_COORD_COL,
        _Y_COORD_COL,
        _X_BIN_COL,
        _Y_BIN_COL,
        _GROUP_COL,
        _ASSIGNED_REGION_COL,
        _PROJECTED_ORDER_COL,
    }
)
_LEGACY_RESERVED_COLUMNS = frozenset(
    {
        _CENTER_X_COL,
        _CENTER_Y_COL,
        _GRID_MIN_X_COL,
        _GRID_MIN_Y_COL,
        _GRID_MAX_X_COL,
        _GRID_MAX_Y_COL,
    }
)
_INTERNAL_RESERVED_COLUMNS = _ACTIVE_RESERVED_COLUMNS | _LEGACY_RESERVED_COLUMNS


def _warn(message: str) -> None:
    """Report a user-facing spatial split warning through the module logger."""
    logger.warning(f"{message}")


def _validate_positive_finite_real(value: object, parameter_name: str) -> float:
    """Return a positive finite real value as a float."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{parameter_name} must be a real number.")
    try:
        normalized = float(value)
    except OverflowError as error:
        raise ValueError(
            f"{parameter_name} must be a positive finite number."
        ) from error
    if not math.isfinite(normalized) or normalized <= 0:
        raise ValueError(f"{parameter_name} must be a positive finite number.")
    return normalized


def _validate_positive_int(value: object, parameter_name: str) -> int:
    """Return an integer value of at least one."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{parameter_name} must be an integer.")
    if value < 1:
        raise ValueError(f"{parameter_name} must be at least 1.")
    return value


def _validate_required_string(value: object, parameter_name: str) -> str:
    """Return a non-blank string value."""
    if not isinstance(value, str):
        raise TypeError(f"{parameter_name} must be a string.")
    if not value.strip():
        raise ValueError(f"{parameter_name} must not be blank.")
    return value


def _validate_optional_string(value: object, parameter_name: str) -> str | None:
    """Return None or a non-blank string value."""
    if value is None:
        return None
    return _validate_required_string(value, parameter_name)


def _validate_boolean(value: object, parameter_name: str) -> bool:
    """Return a boolean value."""
    if not isinstance(value, bool):
        raise TypeError(f"{parameter_name} must be a boolean.")
    return value


def _validate_test_size(value: object) -> int | float:
    """Return a valid group-count or group-fraction test size."""
    if isinstance(value, bool):
        raise TypeError("test_size must be an integer or real number.")
    if isinstance(value, int):
        return _validate_positive_int(value, "test_size")
    if not isinstance(value, Real):
        raise TypeError("test_size must be an integer or real number.")
    try:
        normalized = float(value)
    except OverflowError as error:
        raise ValueError("test_size must be a finite float in (0, 1).") from error
    if not math.isfinite(normalized) or not 0 < normalized < 1:
        raise ValueError("test_size must be a finite float in (0, 1).")
    return normalized


def _validate_region_config(
    region_path: object,
    region_col: object,
) -> tuple[Path | None, str | None]:
    """Validate an optional region path and required region attribute pair."""
    if region_path is None and region_col is None:
        return None, None
    if region_path is None or region_col is None:
        raise ValueError("region_path and region_col must be provided together.")
    if not isinstance(region_path, (str, Path)):
        raise TypeError("region_path must be a string or Path.")
    normalized_path = Path(region_path)
    if not normalized_path.is_file():
        raise ValueError("region_path must refer to an existing file.")
    return normalized_path, _validate_required_string(region_col, "region_col")


def _validate_dataframe_contract(
    df: object,
    *,
    lon_col: str,
    lat_col: str,
    label_col: str | None,
    keep_grid_id: bool,
    drop_na_coords: bool,
) -> CoordinateValues:
    """Validate DataFrame columns, reserved names, and row identity."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if lon_col == lat_col:
        raise ValueError("lon_col and lat_col must refer to different columns.")

    required_columns = [lon_col, lat_col]
    if label_col is not None:
        required_columns.append(label_col)
    missing = pd.Index(required_columns).difference(df.columns)
    collisions = _INTERNAL_RESERVED_COLUMNS.intersection(df.columns)
    if not missing.empty:
        raise ValueError(
            f"Required column is missing: {', '.join(missing.astype(str))}"
        )
    if collisions:
        raise ValueError(
            "Input DataFrame already contains reserved internal columns: "
            f"{', '.join(sorted(collisions))}"
        )
    if keep_grid_id and _PUBLIC_GRID_ID_COL in df.columns:
        raise ValueError(
            "Input DataFrame already contains the public grid ID output column "
            f"{_PUBLIC_GRID_ID_COL!r}."
        )
    if not df.index.is_unique:
        raise ValueError("df.index must be unique.")

    rows_kept_for_label = (
        pd.Series(True, index=df.index) if label_col is None else ~df[label_col].isna()
    )
    missing_coords = df[[lon_col, lat_col]].isna().any(axis=1) & rows_kept_for_label
    if missing_coords.any() and not drop_na_coords:
        raise ValueError(
            f"Found {int(missing_coords.sum())} rows with missing lon/lat coordinates."
        )
    checked_rows = rows_kept_for_label & ~missing_coords
    values_by_column: dict[str, pd.Series] = {}
    for column, label, lower, upper in (
        (lon_col, "longitude", -180, 180),
        (lat_col, "latitude", -90, 90),
    ):
        source_values = df.loc[checked_rows, column]
        values = pd.to_numeric(source_values, errors="coerce")
        values_by_column[column] = values
        non_numeric = values.isna() & source_values.notna()
        if non_numeric.any():
            raise ValueError(f"Column {column!r} contains non-numeric values.")
        invalid = ~values.between(lower, upper, inclusive="both")
        if invalid.any():
            raise ValueError(
                f"Invalid {label} values: {int(invalid.sum())} rows outside "
                f"[{lower}, {upper}]; sample indices: {list(values.index[invalid][:5])}."
            )
    return values_by_column[lon_col], values_by_column[lat_col]


class SpatialSplitter:
    """Split lon/lat samples by a reusable spatial grid definition."""

    def __init__(
        self,
        grid_size: float,
        crs: int | None = None,
        region_path: str | Path | None = None,
        region_col: str | None = None,
    ) -> None:
        self.grid_size = _validate_positive_finite_real(grid_size, "grid_size")
        self.crs = None if crs is None else _validate_positive_int(crs, "crs")
        self.region_path, self.region_col = _validate_region_config(
            region_path,
            region_col,
        )
        self.x_origin = _LON_ORIGIN if self.crs is None else 0.0
        self.y_origin = _LAT_ORIGIN if self.crs is None else 0.0

    def split(
        self,
        df: Any,
        lon_col: str,
        lat_col: str,
        *,
        test_size: int | float = 0.2,
        random_state: int = 42,
        label_col: str | None = None,
        keep_grid_id: bool = False,
        drop_na_coords: bool = True,
        buffer_distance: float | None = None,
    ) -> tuple[Any, Any]:
        """Split a DataFrame into train/test sets by reusable spatial grids."""
        lon_col = _validate_required_string(lon_col, "lon_col")
        lat_col = _validate_required_string(lat_col, "lat_col")
        label_col = _validate_optional_string(label_col, "label_col")
        test_size = _validate_test_size(test_size)
        if isinstance(random_state, bool) or not isinstance(random_state, int):
            raise TypeError("random_state must be an integer.")
        keep_grid_id = _validate_boolean(keep_grid_id, "keep_grid_id")
        drop_na_coords = _validate_boolean(drop_na_coords, "drop_na_coords")
        buffer_distance = (
            None
            if buffer_distance is None
            else _validate_positive_finite_real(buffer_distance, "buffer_distance")
        )
        logger.info(
            f"Starting spatial split for {len(df)} rows with grid_size={self.grid_size}, "
            f"test_size={test_size}, and crs={self.crs}."
        )
        coordinate_values = _validate_dataframe_contract(
            df,
            lon_col=lon_col,
            lat_col=lat_col,
            label_col=label_col,
            keep_grid_id=keep_grid_id,
            drop_na_coords=drop_na_coords,
        )
        data = _prepare_input_dataframe(
            df,
            lon_col=lon_col,
            lat_col=lat_col,
            label_col=label_col,
            coordinate_values=coordinate_values,
        )
        data = _generate_grid(
            data,
            splitter=self,
            lon_col=lon_col,
            lat_col=lat_col,
            warn_singleton_groups=True,
        )
        data = _add_region_assignments_if_configured(data, self)
        logger.info(
            f"Prepared {len(data)} rows across {data[_GROUP_COL].nunique()} spatial grids."
        )
        train_ids, test_ids = _split_by_group_pool(
            data,
            test_size=test_size,
            random_state=random_state,
            has_regions=self.region_path is not None,
        )
        train_df, test_df = _finalize_output(
            data,
            train_ids,
            test_ids,
            splitter=self,
            keep_grid_id=keep_grid_id,
            label_col=label_col,
            buffer_distance=buffer_distance,
        )
        logger.info(
            f"Completed spatial split with {len(train_df)} train rows and "
            f"{len(test_df)} test rows."
        )
        return train_df, test_df

    def assign_grid_ids(
        self,
        df: Any,
        lon_col: str,
        lat_col: str,
        *,
        drop_na_coords: bool = True,
    ) -> Any:
        """Return grid IDs indexed by the input rows retained during preparation."""
        lon_col = _validate_required_string(lon_col, "lon_col")
        lat_col = _validate_required_string(lat_col, "lat_col")
        drop_na_coords = _validate_boolean(drop_na_coords, "drop_na_coords")
        coordinate_values = _validate_dataframe_contract(
            df,
            lon_col=lon_col,
            lat_col=lat_col,
            label_col=None,
            keep_grid_id=False,
            drop_na_coords=drop_na_coords,
        )
        data = _prepare_input_dataframe(
            df,
            lon_col=lon_col,
            lat_col=lat_col,
            label_col=None,
            coordinate_values=coordinate_values,
        )
        data = _generate_grid(
            data,
            splitter=self,
            lon_col=lon_col,
            lat_col=lat_col,
            warn_singleton_groups=False,
        )
        data = _add_region_assignments_if_configured(data, self)
        grid_ids = data[_GROUP_COL].copy()
        grid_ids.name = _PUBLIC_GRID_ID_COL
        grid_ids.index.name = df.index.name
        return grid_ids

    def assign_folds(
        self,
        df: Any,
        lon_col: str,
        lat_col: str,
        n_splits: int,
        label_col: str,
        *,
        random_state: int = 42,
        drop_na_coords: bool = True,
    ) -> Any:
        """Return row-indexed spatial fold assignments by reusable grids."""
        lon_col = _validate_required_string(lon_col, "lon_col")
        lat_col = _validate_required_string(lat_col, "lat_col")
        label_col = _validate_required_string(label_col, "label_col")
        n_splits = _validate_positive_int(n_splits, "n_splits")
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2.")
        if isinstance(random_state, bool) or not isinstance(random_state, int):
            raise TypeError("random_state must be an integer.")
        drop_na_coords = _validate_boolean(drop_na_coords, "drop_na_coords")
        logger.info(
            f"Starting spatial fold assignment for {len(df)} rows with "
            f"n_splits={n_splits} and grid_size={self.grid_size}."
        )
        coordinate_values = _validate_dataframe_contract(
            df,
            lon_col=lon_col,
            lat_col=lat_col,
            label_col=label_col,
            keep_grid_id=False,
            drop_na_coords=drop_na_coords,
        )
        data = _prepare_input_dataframe(
            df,
            lon_col=lon_col,
            lat_col=lat_col,
            label_col=label_col,
            coordinate_values=coordinate_values,
        )
        data = _generate_grid(
            data,
            splitter=self,
            lon_col=lon_col,
            lat_col=lat_col,
            warn_singleton_groups=False,
        )
        data = _add_region_assignments_if_configured(data, self)
        has_regions = self.region_path is not None
        grid_metadata = _build_fold_grid_metadata(
            data,
            label_col=label_col,
            n_splits=n_splits,
            has_regions=has_regions,
        )
        grid_folds = _assign_spatial_fold_groups(
            grid_metadata,
            n_splits=n_splits,
            random_state=random_state,
            has_regions=has_regions,
        )
        _warn_about_fold_class_coverage(grid_metadata, grid_folds, n_splits=n_splits)
        folds = _expand_fold_assignments(data, grid_folds)
        _validate_fold_assignment_contract(folds)
        logger.info(
            f"Completed spatial fold assignment for {len(folds)} rows across "
            f"{len(grid_metadata)} spatial grids."
        )
        return folds


def _prepare_input_dataframe(
    df: Any,
    *,
    lon_col: str,
    lat_col: str,
    label_col: str | None,
    coordinate_values: CoordinateValues,
) -> Any:
    """Prepare input rows for spatial grouping."""
    # Work on a copy to avoid mutating caller-owned input data.
    data = df.copy()

    # Persist stable row identifiers used through split/merge stages.
    data[_INTERNAL_ID_COL] = data.index.to_numpy()

    # Drop rows with missing labels before any coordinate-based filtering.
    if label_col is not None:
        missing_label_mask = data[label_col].isna()
        if missing_label_count := int(missing_label_mask.sum()):
            _warn(
                f"Dropped {missing_label_count} rows with missing labels in {label_col!r}."
            )
            data = data.loc[~missing_label_mask].copy()
        if data.empty:
            raise ValueError(
                f"All rows were removed due to missing labels in {label_col!r}."
            )

    # Drop rows with missing coordinates and emit an explicit warning count.
    missing_mask = data[[lon_col, lat_col]].isna().any(axis=1)
    if missing_count := int(missing_mask.sum()):
        _warn(f"Dropped {missing_count} rows with missing lon/lat coordinates.")
        data = data.loc[~missing_mask].copy()

    # Assign prevalidated numeric coordinates after rows have been filtered.
    lon_values, lat_values = coordinate_values
    data[lon_col] = lon_values.loc[data.index]
    data[lat_col] = lat_values.loc[data.index]
    return data


def _generate_grid(
    data: Any,
    *,
    splitter: SpatialSplitter,
    lon_col: str,
    lat_col: str,
    warn_singleton_groups: bool,
) -> Any:
    """Add internal grid coordinates, bins, and spatial group column."""
    result = _add_grid_coordinates(
        data, splitter=splitter, lon_col=lon_col, lat_col=lat_col
    )
    result[_X_BIN_COL] = _compute_grid_bin(
        result[_X_COORD_COL],
        origin=splitter.x_origin,
        grid_size=splitter.grid_size,
    )
    result[_Y_BIN_COL] = _compute_grid_bin(
        result[_Y_COORD_COL],
        origin=splitter.y_origin,
        grid_size=splitter.grid_size,
    )

    if splitter.crs is None:
        result.loc[np.isclose(result[_X_COORD_COL], 180), _X_BIN_COL] = int(
            math.ceil((180 - splitter.x_origin) / splitter.grid_size) - 1
        )
        result.loc[np.isclose(result[_Y_COORD_COL], 90), _Y_BIN_COL] = int(
            math.ceil((90 - splitter.y_origin) / splitter.grid_size) - 1
        )

    result[_GROUP_COL] = (
        result[_X_BIN_COL].astype(str) + "_" + result[_Y_BIN_COL].astype(str)
    )

    if warn_singleton_groups:
        group_sizes = result[_GROUP_COL].value_counts()
        if (group_sizes == 1).any() and (group_sizes > 1).any():
            _warn("One or more spatial groups contain a single sample.")
    return result


def _add_grid_coordinates(
    data: Any,
    *,
    splitter: SpatialSplitter,
    lon_col: str,
    lat_col: str,
) -> Any:
    """Add x/y grid coordinate columns in the active grid CRS."""
    if splitter.crs is None:
        result = data.copy()
        result[_X_COORD_COL] = result[lon_col]
        result[_Y_COORD_COL] = result[lat_col]
        return result
    return _add_projected_grid_coordinates_duckdb(
        data, splitter=splitter, lon_col=lon_col, lat_col=lat_col
    )


def _add_projected_grid_coordinates_duckdb(
    data: Any,
    *,
    splitter: SpatialSplitter,
    lon_col: str,
    lat_col: str,
) -> Any:
    """Project lon/lat point coordinates to the active grid CRS."""
    q_lon = _quote_ident(lon_col)
    q_lat = _quote_ident(lat_col)
    q_x = _quote_ident(_X_COORD_COL)
    q_y = _quote_ident(_Y_COORD_COL)
    q_order = _quote_ident(_PROJECTED_ORDER_COL)
    target_crs = _target_crs_name(splitter.crs)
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


def _target_crs_name(crs: int | None) -> str:
    """Return the active grid CRS name used by DuckDB spatial."""
    return "EPSG:4326" if crs is None else f"EPSG:{crs}"


def _geojson_has_top_level_crs(path: Path) -> bool:
    """Return whether a GeoJSON object declares valid top-level CRS metadata."""
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    if not isinstance(parsed, dict):
        return False

    crs = parsed.get("crs")
    if not isinstance(crs, dict) or crs.get("type") != "name":
        return False

    properties = crs.get("properties")
    if not isinstance(properties, dict):
        return False

    name = properties.get("name")
    return isinstance(name, str) and bool(name.strip())


def _compute_grid_bin(
    values: Any,
    *,
    origin: float,
    grid_size: float,
) -> Any:
    """Compute grid bins with floor-based indexing."""
    return np.floor((values - origin) / grid_size).astype(int)


def _build_grid_polygon_table(
    data: Any,
    splitter: SpatialSplitter,
) -> Any:
    """Return one grid polygon bounds row per unique spatial group."""
    # Deduplicate by group and internal x/y bins.
    grid_table = data[[_GROUP_COL, _X_BIN_COL, _Y_BIN_COL]].drop_duplicates()
    grid_table = grid_table.copy()

    grid_table[_GRID_MIN_X_COL] = splitter.x_origin + (
        grid_table[_X_BIN_COL] * splitter.grid_size
    )
    grid_table[_GRID_MIN_Y_COL] = splitter.y_origin + (
        grid_table[_Y_BIN_COL] * splitter.grid_size
    )
    grid_table[_GRID_MAX_X_COL] = splitter.x_origin + (
        (grid_table[_X_BIN_COL] + 1) * splitter.grid_size
    )
    grid_table[_GRID_MAX_Y_COL] = splitter.y_origin + (
        (grid_table[_Y_BIN_COL] + 1) * splitter.grid_size
    )

    if splitter.crs is None:
        grid_table[_GRID_MIN_X_COL] = grid_table[_GRID_MIN_X_COL].clip(
            lower=-180,
            upper=180,
        )
        grid_table[_GRID_MAX_X_COL] = grid_table[_GRID_MAX_X_COL].clip(
            lower=-180,
            upper=180,
        )
        grid_table[_GRID_MIN_Y_COL] = grid_table[_GRID_MIN_Y_COL].clip(
            lower=-90,
            upper=90,
        )
        grid_table[_GRID_MAX_Y_COL] = grid_table[_GRID_MAX_Y_COL].clip(
            lower=-90,
            upper=90,
        )
    return grid_table[
        [
            _GROUP_COL,
            _GRID_MIN_X_COL,
            _GRID_MIN_Y_COL,
            _GRID_MAX_X_COL,
            _GRID_MAX_Y_COL,
        ]
    ]


def _assign_region_by_grid_area_duckdb(
    grid_table: Any,
    splitter: SpatialSplitter,
) -> Any:
    """Read regions with DuckDB and assign each grid to its largest overlap."""
    # Pre-quote dynamic identifiers for SQL safety and compatibility.
    q_group = _quote_ident(_GROUP_COL)
    q_min_x = _quote_ident(_GRID_MIN_X_COL)
    q_min_y = _quote_ident(_GRID_MIN_Y_COL)
    q_max_x = _quote_ident(_GRID_MAX_X_COL)
    q_max_y = _quote_ident(_GRID_MAX_Y_COL)
    if splitter.region_path is None or splitter.region_col is None:
        raise ValueError(
            "Region assignment requires a configured region path and column."
        )
    q_region = _quote_ident(splitter.region_col)
    path = str(splitter.region_path)
    target_crs = _target_crs_name(splitter.crs)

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
            [splitter.region_col, path],
        ).fetchone()
        if metadata_row is None:
            raise ValueError("Region file metadata could not be read.")
        has_region_col, geom_col, source_crs = metadata_row

        # Validate required region attributes and explicit CRS availability.
        if not has_region_col:
            raise ValueError(
                f"region_col {splitter.region_col!r} not found in region file."
            )
        if not geom_col:
            raise ValueError("Region file must contain a geometry column.")
        if not source_crs:
            raise ValueError("Region file must define an explicit CRS.")
        has_geojson_crs = splitter.region_path.suffix.lower() not in (
            ".geojson",
            ".json",
        )
        if not has_geojson_crs:
            has_geojson_crs = _geojson_has_top_level_crs(splitter.region_path)
        if not has_geojson_crs:
            raise ValueError("Region file must define an explicit CRS.")

        # Register grid polygons and compute one assigned region per grid.
        con.register("grid_polygons", grid_table)
        sql_params: list[Any] = [source_crs, target_crs]
        sql_params.append(path)
        sql = f"""
            WITH
            grids AS (
                SELECT
                    {q_group} AS spatial_group_value,
                    ST_MakeEnvelope(
                        {q_min_x},
                        {q_min_y},
                        {q_max_x},
                        {q_max_y}
                    ) AS grid_geom
                FROM grid_polygons
            ),
            regions AS (
                SELECT
                    {q_region} AS region_value,
                    ST_Transform(
                        {_quote_ident(geom_col)},
                        ?,
                        ?,
                        true
                    ) AS region_geom
                FROM ST_Read(?)
                WHERE {q_region} IS NOT NULL
            ),
            grid_region_overlaps AS (
                SELECT
                    g.spatial_group_value,
                    r.region_value,
                    ST_Area(ST_Intersection(g.grid_geom, r.region_geom))
                        AS overlap_area
                FROM grids g
                JOIN regions r
                    ON ST_Intersects(g.grid_geom, r.region_geom)
            ),
            positive_overlaps AS (
                SELECT
                    spatial_group_value,
                    region_value,
                    overlap_area
                FROM grid_region_overlaps
                WHERE overlap_area > 0
            ),
            ranked AS (
                SELECT
                    spatial_group_value,
                    region_value,
                    overlap_area,
                    ROW_NUMBER() OVER (
                        PARTITION BY spatial_group_value
                        ORDER BY overlap_area DESC, region_value ASC
                    ) AS rn,
                    COUNT(*) OVER (
                        PARTITION BY spatial_group_value, overlap_area
                    ) AS n_area_ties
                FROM positive_overlaps
            )
            SELECT
                spatial_group_value AS {q_group},
                region_value AS {_quote_ident(_ASSIGNED_REGION_COL)},
                n_area_ties
            FROM ranked
            WHERE rn = 1
        """
        grid_region = con.execute(sql, sql_params).fetchdf()
    finally:
        # Always close the connection, including validation/query failures.
        con.close()

    # Return an empty frame with stable columns when no grid polygons matched.
    if grid_region.empty:
        return pd.DataFrame(columns=[_GROUP_COL, _ASSIGNED_REGION_COL])

    # Warn when multiple regions tie for largest area and sorted tie-break is used.
    largest_area_ties = grid_region["n_area_ties"] > 1
    if largest_area_ties.any():
        sample_groups = grid_region.loc[largest_area_ties, _GROUP_COL].head(5).tolist()
        _warn(
            "Found largest-area region ties for "
            f"{int(largest_area_ties.sum())} spatial grids; selected the first "
            f"region after sorting by {splitter.region_col!r}. "
            f"Sample groups: {sample_groups}.",
        )
    return grid_region[[_GROUP_COL, _ASSIGNED_REGION_COL]]


def _add_region_assignments_if_configured(data: Any, splitter: SpatialSplitter) -> Any:
    """Attach configured region assignments to generated spatial grids."""
    if splitter.region_path is None:
        return data

    grid_table = _build_grid_polygon_table(data, splitter)
    grid_region = _assign_region_by_grid_area_duckdb(grid_table, splitter)
    return _merge_region_assignments(data, grid_region)


def _quote_ident(name: str) -> str:
    """Quote a DuckDB SQL identifier."""
    # Escape embedded double quotes and wrap the identifier in double quotes.
    return '"' + name.replace('"', '""') + '"'


def _merge_region_assignments(
    data: Any,
    grid_region: Any,
) -> Any:
    """Attach assigned regions to samples and log unmatched-grid removals."""
    # Merge grid-level region assignments back to sample rows.
    grid_region_indexed = grid_region.set_index(_GROUP_COL)
    result = data.join(grid_region_indexed, on=_GROUP_COL)

    # Warn and remove rows whose grid-region overlap did not match any region.
    unmatched_mask = result[_ASSIGNED_REGION_COL].isna()
    if unmatched_mask.any():
        unmatched_groups = result.loc[unmatched_mask, _GROUP_COL].nunique()
        unmatched_rows = int(unmatched_mask.sum())
        _warn(
            "Dropped unmatched spatial grids with no region assignment: "
            f"{unmatched_groups} grids and {unmatched_rows} rows.",
        )
        result = result.loc[~unmatched_mask].copy()

    # Fail fast if all rows were removed during unmatched-grid filtering.
    if result.empty:
        raise ValueError("All rows were removed as unmatched region assignments.")
    return result


def _split_by_group_pool(
    data: Any,
    *,
    test_size: int | float,
    random_state: int,
    has_regions: bool,
) -> tuple[list[Any], list[Any]]:
    """Split internal row IDs by spatial grid within global or region pools."""
    rng = np.random.default_rng(random_state)
    train_ids: list[Any] = []
    test_ids: list[Any] = []

    if not has_regions:
        pools = [(None, data)]
    else:
        pools = list(data.groupby(_ASSIGNED_REGION_COL, sort=True))

    for pool_value, pool_data in pools:
        n_pool_groups = int(pool_data[_GROUP_COL].nunique())
        n_test_groups = _test_group_count(n_pool_groups, test_size)
        is_region_pool = has_regions

        if n_pool_groups == 1:
            if is_region_pool:
                warning_message = (
                    f"Region {pool_value!r} has a single spatial grid; "
                    "all rows for that region were assigned to test."
                )
            else:
                warning_message = (
                    "The global split pool has a single spatial grid; "
                    "all rows were assigned to test."
                )
            _warn(warning_message)
            test_ids.extend(pool_data[_INTERNAL_ID_COL].tolist())
            continue

        if _pool_test_size_leaves_empty(n_pool_groups, n_test_groups):
            if is_region_pool:
                _warn(
                    f"Region {pool_value!r} has {n_pool_groups} spatial grids; "
                    f"test_size={test_size} would leave an empty split, "
                    "so all rows for that region were assigned to test.",
                )
                test_ids.extend(pool_data[_INTERNAL_ID_COL].tolist())
                continue

            _validate_group_pool_test_size(
                group_value=pool_value,
                n_group_pool_groups=n_pool_groups,
                test_size=test_size,
                n_test_groups=n_test_groups,
            )

        pool_seed = int(rng.integers(0, 2**32 - 1))
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=test_size,
            random_state=pool_seed,
        )
        train_pos, test_pos = next(
            splitter.split(pool_data, groups=pool_data[_GROUP_COL])
        )
        train_ids.extend(pool_data.iloc[train_pos][_INTERNAL_ID_COL].tolist())
        test_ids.extend(pool_data.iloc[test_pos][_INTERNAL_ID_COL].tolist())

    return train_ids, test_ids


def _pool_test_size_leaves_empty(
    n_group_pool_groups: int,
    n_test_groups: int,
) -> bool:
    """Return whether a pool-level split would leave train or test empty."""
    return n_test_groups >= n_group_pool_groups or n_test_groups <= 0


def _test_group_count(n_groups: int, test_size: int | float) -> int:
    """Return the number of spatial groups requested for the test split."""
    if isinstance(test_size, int):
        return test_size
    return int(math.ceil(n_groups * test_size))


def _validate_group_pool_test_size(
    *,
    group_value: Any,
    n_group_pool_groups: int,
    test_size: int | float,
    n_test_groups: int,
) -> None:
    """Reject pool-level split settings that would leave train or test empty."""
    if _pool_test_size_leaves_empty(n_group_pool_groups, n_test_groups):
        if n_test_groups <= 0:
            raise ValueError(
                f"Group {group_value!r} has {n_group_pool_groups} spatial groups; "
                f"test_size={test_size} would leave an empty split."
            )
        raise ValueError(
            f"Group {group_value!r} has {n_group_pool_groups} spatial groups; "
            f"test_size={test_size} would leave no training groups."
        )


def _finalize_output(
    data: Any,
    train_ids: Sequence[Any],
    test_ids: Sequence[Any],
    *,
    splitter: SpatialSplitter,
    keep_grid_id: bool,
    label_col: str | None,
    buffer_distance: float | None,
) -> tuple[Any, Any]:
    """Build final train/test DataFrames and remove internal columns."""
    # Select rows by the internal ID column.
    train_mask = data[_INTERNAL_ID_COL].isin(train_ids)
    test_mask = data[_INTERNAL_ID_COL].isin(test_ids)
    train_df = data.loc[train_mask].copy()
    test_df = data.loc[test_mask].copy()
    test_df = _filter_test_grid_edges(
        test_df, splitter=splitter, buffer_distance=buffer_distance
    )

    if train_df.empty or test_df.empty:
        raise ValueError(
            "Final train_df and test_df must both contain at least one row; "
            f"got train_df={len(train_df)} rows and test_df={len(test_df)} rows."
        )

    # Verify train/test index and spatial group isolation invariants before
    # removing split bookkeeping columns from the public outputs.
    _validate_split_invariants(train_df, test_df)
    _warn_if_test_has_unseen_labels(train_df, test_df, label_col=label_col)

    if keep_grid_id:
        train_df[_PUBLIC_GRID_ID_COL] = train_df[_GROUP_COL]
        test_df[_PUBLIC_GRID_ID_COL] = test_df[_GROUP_COL]

    # Drop internal bookkeeping, intermediate grid geometry, and split columns.
    drop_columns = list(_INTERNAL_RESERVED_COLUMNS)
    train_df = train_df.drop(columns=drop_columns, errors="ignore")
    test_df = test_df.drop(columns=drop_columns, errors="ignore")

    return train_df, test_df


def _build_fold_grid_metadata(
    data: Any,
    *,
    label_col: str,
    n_splits: int,
    has_regions: bool,
) -> Any:
    """Build one row per spatial grid for fold assignment."""
    rows = []
    group_columns = [_GROUP_COL]
    if has_regions:
        group_columns.append(_ASSIGNED_REGION_COL)

    groupby_columns: str | list[str]
    groupby_columns = group_columns[0] if len(group_columns) == 1 else group_columns
    for group_key, group_data in data.groupby(groupby_columns, sort=True):
        if not has_regions:
            grid_id = group_key
            region_value = None
        else:
            grid_id, region_value = group_key
        labels = frozenset(group_data[label_col].dropna().unique())
        rows.append(
            {
                _GROUP_COL: grid_id,
                _ASSIGNED_REGION_COL: region_value,
                "labels": labels,
            }
        )

    metadata = pd.DataFrame(rows)
    if metadata.empty:
        raise ValueError("No spatial grids remain after filtering.")
    if len(metadata) < n_splits:
        raise ValueError(
            f"Found {len(metadata)} spatial grids, fewer than n_splits={n_splits}."
        )
    return metadata


def _assign_spatial_fold_groups(
    grid_metadata: Any,
    *,
    n_splits: int,
    random_state: int,
    has_regions: bool,
) -> dict[str, int]:
    """Assign grid IDs to fold IDs with class-aware balanced greediness."""
    rng = np.random.default_rng(random_state)
    fold_labels = [set() for _ in range(n_splits)]
    fold_counts = [0 for _ in range(n_splits)]
    assignments: dict[str, int] = {}

    if not has_regions:
        pools = [(None, grid_metadata)]
    else:
        pools = list(grid_metadata.groupby(_ASSIGNED_REGION_COL, sort=True))

    for region_value, pool in pools:
        if len(pool) < n_splits:
            _warn(
                f"Region {region_value!r} has {len(pool)} spatial grids, fewer "
                f"than n_splits={n_splits}; some folds will not receive "
                "a grid from this region.",
            )
        capacities = _regional_fold_capacities(
            n_grids=len(pool),
            n_splits=n_splits,
            fold_counts=fold_counts,
            rng=rng,
        )
        assigned_in_pool = [0 for _ in range(n_splits)]
        pool_indices = _ordered_grid_metadata_indices(pool, rng)
        for row_index in pool_indices:
            row = pool.loc[row_index]
            labels = set(row["labels"])
            eligible_folds = [
                fold_id
                for fold_id, capacity in enumerate(capacities)
                if assigned_in_pool[fold_id] < capacity
            ]
            fold_id = _choose_fold_for_grid(
                labels=labels,
                eligible_folds=eligible_folds,
                fold_labels=fold_labels,
                fold_counts=fold_counts,
                rng=rng,
            )
            assignments[row[_GROUP_COL]] = fold_id
            assigned_in_pool[fold_id] += 1
            fold_counts[fold_id] += 1
            fold_labels[fold_id].update(labels)
    return assignments


def _regional_fold_capacities(
    *,
    n_grids: int,
    n_splits: int,
    fold_counts: Sequence[int],
    rng: np.random.Generator,
) -> list[int]:
    """Return fold capacities for one global or regional grid pool."""
    base = n_grids // n_splits
    remainder = n_grids % n_splits
    capacities = [base for _ in range(n_splits)]
    if remainder == 0:
        return capacities

    random_ranks = rng.permutation(n_splits)
    fold_order = sorted(
        range(n_splits),
        key=lambda fold_id: (fold_counts[fold_id], int(random_ranks[fold_id])),
    )
    for fold_id in fold_order[:remainder]:
        capacities[fold_id] += 1
    return capacities


def _ordered_grid_metadata_indices(
    pool: Any,
    rng: np.random.Generator,
) -> list[Any]:
    """Order grids so rarer classes are assigned first."""
    class_counts: dict[Any, int] = {}
    for labels in pool["labels"]:
        for label in labels:
            class_counts[label] = class_counts.get(label, 0) + 1

    random_ranks = dict(zip(pool.index, rng.permutation(len(pool)), strict=True))

    def sort_key(row_index: Any) -> tuple[int, int, int]:
        labels = pool.loc[row_index, "labels"]
        rarest_count = min((class_counts[label] for label in labels), default=0)
        return (rarest_count, -len(labels), int(random_ranks[row_index]))

    return sorted(pool.index.tolist(), key=sort_key)


def _choose_fold_for_grid(
    *,
    labels: set[Any],
    eligible_folds: Sequence[int],
    fold_labels: Sequence[set[Any]],
    fold_counts: Sequence[int],
    rng: np.random.Generator,
) -> int:
    """Choose the eligible fold that gains the most class coverage."""
    if not eligible_folds:
        raise RuntimeError("Internal fold assignment error: no eligible folds.")

    random_ranks = dict(
        zip(eligible_folds, rng.permutation(len(eligible_folds)), strict=True)
    )
    return min(
        eligible_folds,
        key=lambda fold_id: (
            -len(labels.difference(fold_labels[fold_id])),
            fold_counts[fold_id],
            int(random_ranks[fold_id]),
        ),
    )


def _warn_about_fold_class_coverage(
    grid_metadata: Any,
    grid_folds: dict[str, int],
    *,
    n_splits: int,
) -> None:
    """Warn when classes cannot or do not appear in every fold."""
    all_labels: set[Any] = set().union(*grid_metadata["labels"].tolist())
    class_grid_counts = {
        label: int(grid_metadata["labels"].map(lambda labels: label in labels).sum())
        for label in all_labels
    }
    rare_labels = sorted(
        [
            label
            for label, grid_count in class_grid_counts.items()
            if grid_count < n_splits
        ],
        key=str,
    )
    if rare_labels:
        _warn(
            "Some classes appear in fewer spatial grids than n_splits and cannot "
            f"cover every fold: {rare_labels[:5]}.",
        )

    labels_by_fold = [set() for _ in range(n_splits)]
    for _, row in grid_metadata.iterrows():
        labels_by_fold[grid_folds[row[_GROUP_COL]]].update(row["labels"])
    missing_by_fold = {
        fold_id: sorted(all_labels.difference(labels), key=str)
        for fold_id, labels in enumerate(labels_by_fold)
        if all_labels.difference(labels)
    }
    if missing_by_fold:
        _warn(
            f"Some spatial folds do not contain every class: {missing_by_fold}.",
        )


def _expand_fold_assignments(data: Any, grid_folds: dict[str, int]) -> Any:
    """Expand grid-level fold IDs to a row-indexed fold assignment Series."""
    assignment = data[[_INTERNAL_ID_COL, _GROUP_COL]].copy()
    assignment["fold"] = assignment[_GROUP_COL].map(grid_folds)
    folds = pd.Series(
        assignment["fold"].to_numpy(dtype=np.int64),
        index=data[_INTERNAL_ID_COL],
        name=None,
    )
    folds.index.name = data.index.name
    return folds


def _validate_fold_assignment_contract(fold_assignment: Any) -> None:
    """Validate the public Series contract returned by assign_folds()."""
    if not isinstance(fold_assignment, pd.Series):
        raise TypeError("Spatial fold assignment must be a pandas Series.")
    if fold_assignment.name is not None:
        raise ValueError("Spatial fold assignment Series must be unnamed.")
    if not fold_assignment.index.is_unique:
        raise ValueError("Spatial fold assignment index must be unique.")
    if fold_assignment.empty:
        raise ValueError("Spatial fold assignment must not be empty.")
    if fold_assignment.isna().any():
        raise ValueError("Spatial fold assignment contains missing values.")


def _filter_test_grid_edges(
    test_df: Any,
    *,
    splitter: SpatialSplitter,
    buffer_distance: float | None,
) -> Any:
    """Remove test rows that fall inside the configured grid-edge buffer."""
    if buffer_distance is None:
        return test_df

    if buffer_distance >= splitter.grid_size / 2:
        _warn(
            "buffer_distance is greater than or equal to half the grid size; "
            "test-set edge filtering may remove all test rows.",
        )

    left = splitter.x_origin + test_df[_X_BIN_COL] * splitter.grid_size
    right = left + splitter.grid_size
    bottom = splitter.y_origin + test_df[_Y_BIN_COL] * splitter.grid_size
    top = bottom + splitter.grid_size
    edge_distance = pd.concat(
        [
            test_df[_X_COORD_COL] - left,
            right - test_df[_X_COORD_COL],
            test_df[_Y_COORD_COL] - bottom,
            top - test_df[_Y_COORD_COL],
        ],
        axis=1,
    ).min(axis=1)
    edge_mask = edge_distance < buffer_distance
    dropped_count = int(edge_mask.sum())
    if dropped_count:
        _warn(
            f"Dropped {dropped_count} test rows within buffer_distance of test grid edges."
        )
    return test_df.loc[~edge_mask].copy()


def _warn_if_test_has_unseen_labels(
    train_df: Any,
    test_df: Any,
    *,
    label_col: str | None,
) -> None:
    """Warn when test labels contain values absent from train labels."""
    if label_col is None:
        return

    train_labels = set(train_df[label_col].dropna().unique())
    test_labels = set(test_df[label_col].dropna().unique())
    unseen_labels = sorted(test_labels.difference(train_labels), key=str)
    if unseen_labels:
        sample_labels = unseen_labels[:5]
        _warn(
            "test labels contain values absent from train labels: "
            f"{len(unseen_labels)} labels; sample labels: {sample_labels}.",
        )


def _validate_split_invariants(
    train_df: Any,
    test_df: Any,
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
