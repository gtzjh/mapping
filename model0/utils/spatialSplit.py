"""Reusable spatial train/test splitting by fixed grid and region."""  # noqa: N999

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import platform
import tempfile
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyogrio
import pyproj
import shapely
from sklearn.model_selection import GroupShuffleSplit

logger = logging.getLogger(__name__)

REGION_CACHE_DIR = Path(__file__).resolve().parents[2] / 'results/cache/spatial_split'
INTERSECTION_WORKERS = 4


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


class SpatialSplitter:
    """Split lon/lat samples by a reusable spatial grid definition."""

    def __init__(
        self,
        grid_size: float,
        crs: int | None = None,
        region_path: str | Path | None = None,
        region_col: str | None = None,
    ) -> None:
        self.grid_size = float(grid_size)
        self.crs = crs
        self.region_path = None if region_path is None else Path(region_path)
        self.region_col = region_col
        self.x_origin = _LON_ORIGIN if self.crs is None else 0.0
        self.y_origin = _LAT_ORIGIN if self.crs is None else 0.0
        self._region_context = None
        self._grid_context = None
        self._grid_regions = {}

    def split(
        self,
        df: Any,
        lon_col: str,
        lat_col: str,
        *,
        test_size: int | float = 0.2,  # noqa: PYI041 - Keep the public count/fraction API.
        random_state: int = 42,
        label_col: str | None = None,
        keep_grid_id: bool = False,
        drop_na_coords: bool = True,
        buffer_distance: float | None = None,
    ) -> tuple[Any, Any]:
        """Split a DataFrame into train/test sets by reusable spatial grids."""
        test_size = test_size if isinstance(test_size, int) else float(test_size)
        buffer_distance = None if buffer_distance is None else float(buffer_distance)
        logger.info(
            f"Starting spatial split for {len(df)} rows with grid_size={self.grid_size}, "
            f"test_size={test_size}, and crs={self.crs}."
        )
        data = self._prepare_data(
            df,
            lon_col=lon_col,
            lat_col=lat_col,
            label_col=label_col,
            keep_grid_id=keep_grid_id,
            drop_na_coords=drop_na_coords,
            warn_singleton_groups=True,
        )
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
        data = self._prepare_data(
            df,
            lon_col=lon_col,
            lat_col=lat_col,
            drop_na_coords=drop_na_coords,
        )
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
        logger.info(
            f"Starting spatial fold assignment for {len(df)} rows with "
            f"n_splits={n_splits} and grid_size={self.grid_size}."
        )
        data = self._prepare_data(
            df,
            lon_col=lon_col,
            lat_col=lat_col,
            label_col=label_col,
            drop_na_coords=drop_na_coords,
        )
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

    def _prepare_data(
        self,
        df: Any,
        lon_col: str,
        lat_col: str,
        *,
        label_col: str | None = None,
        keep_grid_id: bool = False,
        drop_na_coords: bool = True,
        warn_singleton_groups: bool = False,
    ) -> Any:
        """Check and filter input rows, then assign spatial grids and regions."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame.")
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

        missing_labels = (
            pd.Series(False, index=df.index)
            if label_col is None
            else df[label_col].isna()
        )
        missing_label_count = int(missing_labels.sum())
        missing_coords = df[[lon_col, lat_col]].isna().any(axis=1) & ~missing_labels
        missing_coord_count = int(missing_coords.sum())
        if missing_coord_count and not drop_na_coords:
            raise ValueError(
                f"Found {missing_coord_count} rows with missing lon/lat coordinates."
            )
        data = df.copy()
        data[_INTERNAL_ID_COL] = data.index.to_numpy()
        if missing_label_count:
            data = data.loc[~missing_labels].copy()
        if missing_coord_count:
            data = data.loc[~missing_coords.loc[data.index]].copy()
        for column, label, lower, upper in (
            (lon_col, "longitude", -180, 180),
            (lat_col, "latitude", -90, 90),
        ):
            source_values = data[column]
            values = pd.to_numeric(source_values, errors="coerce")
            non_numeric = values.isna() & source_values.notna()
            if non_numeric.any():
                raise ValueError(f"Column {column!r} contains non-numeric values.")
            invalid = ~values.between(lower, upper, inclusive="both")
            if invalid.any():
                raise ValueError(
                    f"Invalid {label} values: {int(invalid.sum())} rows outside "
                    f"[{lower}, {upper}]; sample indices: {list(values.index[invalid][:5])}."
                )
            data[column] = values

        if label_col is not None:
            if missing_label_count:
                logger.warning(
                    f"Dropped {missing_label_count} rows with missing labels in {label_col!r}."
                )
            if missing_label_count == len(df):
                raise ValueError(
                    f"All rows were removed due to missing labels in {label_col!r}."
                )
        if missing_coord_count:
            logger.warning(f"Dropped {missing_coord_count} rows with missing lon/lat coordinates.")
        data = _generate_grid(
            data,
            splitter=self,
            lon_col=lon_col,
            lat_col=lat_col,
            warn_singleton_groups=warn_singleton_groups,
        )
        if self.region_path is not None:
            grid_table = _build_grid_polygon_table(data, self)
            grid_region = _assign_region_by_grid_area(grid_table, self)
            data = _merge_region_assignments(data, grid_region)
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
    if splitter.crs is None:
        result = data.copy()
        result[_X_COORD_COL] = result[lon_col]
        result[_Y_COORD_COL] = result[lat_col]
    else:
        result = _add_projected_grid_coordinates(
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
            logger.warning("One or more spatial groups contain a single sample.")
    return result


def _add_projected_grid_coordinates(
    data: Any,
    *,
    splitter: SpatialSplitter,
    lon_col: str,
    lat_col: str,
) -> Any:
    """Project lon/lat point coordinates to the active grid CRS."""
    result = data.copy()
    transformer = pyproj.Transformer.from_crs(
        "EPSG:4326", _target_crs_name(splitter.crs), always_xy=True
    )
    x, y = transformer.transform(
        data[lon_col].to_numpy(), data[lat_col].to_numpy(), errcheck=True
    )
    result[_X_COORD_COL], result[_Y_COORD_COL] = x, y
    return result


def _target_crs_name(crs: int | None) -> str:
    """Return the active grid CRS name."""
    return "EPSG:4326" if crs is None else f"EPSG:{crs}"


def _geojson_has_top_level_crs(path: Path) -> bool:
    """Return whether a GeoJSON object declares valid top-level CRS metadata."""
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    if not isinstance(parsed, dict) or not isinstance(parsed.get("crs"), dict):
        return False
    crs = parsed["crs"]
    properties = crs.get("properties")
    name = properties.get("name") if isinstance(properties, dict) else None
    return crs.get("type") == "name" and isinstance(name, str) and bool(name.strip())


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
    grid_table = data[[_GROUP_COL, _X_BIN_COL, _Y_BIN_COL]].drop_duplicates().copy()
    for lower, upper, bin_column, origin, limit in (
        (_GRID_MIN_X_COL, _GRID_MAX_X_COL, _X_BIN_COL, splitter.x_origin, 180),
        (_GRID_MIN_Y_COL, _GRID_MAX_Y_COL, _Y_BIN_COL, splitter.y_origin, 90),
    ):
        grid_table[lower] = origin + grid_table[bin_column] * splitter.grid_size
        grid_table[upper] = origin + (grid_table[bin_column] + 1) * splitter.grid_size
        if splitter.crs is None:
            grid_table[[lower, upper]] = grid_table[[lower, upper]].clip(-limit, limit)
    columns = [_GROUP_COL, _GRID_MIN_X_COL, _GRID_MIN_Y_COL,
               _GRID_MAX_X_COL, _GRID_MAX_Y_COL]
    return grid_table[columns]


def _source_manifest(path):
    """Track all source components, including absent Shapefile sidecars."""
    paths = [path]
    if path.suffix.lower() == ".shp":
        entries = sorted(path.parent.iterdir())
        for suffix in (".shx", ".dbf", ".prj", ".cpg"):
            expected = path.with_suffix(suffix)
            matches = [
                item for item in entries
                if item.name.casefold() == expected.name.casefold()
            ]
            paths.extend(matches or [expected])
    manifest = []
    for component in paths:
        try:
            stat = component.stat()
            manifest.append((str(component), stat.st_size, stat.st_mtime_ns))
        except FileNotFoundError:
            if component == path:
                raise
            manifest.append((str(component), None, None))
    return manifest


def _region_context(splitter):
    """Load one content-keyed boundary context and its part index."""
    path = splitter.region_path.resolve()
    target = _target_crs_name(splitter.crs)
    manifest = _source_manifest(path)
    identity = (str(path), target, splitter.region_col, manifest)
    if splitter._region_context is not None and splitter._region_context[0] == identity:
        return splitter._region_context[1:]
    digest = hashlib.sha256()
    # Version 2 prevents reuse of region IDs rounded by the former NumPy reader.
    versions = (
        2, platform.python_version(), gpd.__version__, pyogrio.__version__,
        pyproj.__version__, pyproj.proj_version_str, shapely.__version__,
        shapely.geos_version_string, pa.__version__,
    )
    digest.update(json.dumps((identity[:3], versions)).encode())
    for component, size, _ in manifest:
        digest.update(json.dumps((component, size is not None)).encode())
        if size is not None:
            with open(component, "rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
    fingerprint = digest.hexdigest()
    cache = Path(REGION_CACHE_DIR) / (fingerprint + ".parquet")
    regions = None
    try:
        if cache.exists():
            regions = gpd.read_parquet(cache)
            if (
                splitter.region_col not in regions.columns or regions.crs is None
                or regions.crs != pyproj.CRS(target)
            ):
                raise ValueError("Invalid boundary cache columns or CRS.")
            if not np.isfinite(shapely.get_coordinates(regions.geometry)).all():
                raise ValueError("Region cache contains non-finite coordinates.")
    except (
        OSError, ValueError, TypeError, AttributeError, pa.ArrowException,
        shapely.errors.GEOSException,
    ) as exc:
        logger.warning(f"Cannot read region cache {cache}: {exc}; read the source.")
        regions = None
    if regions is None:
        regions = gpd.read_file(
            path, engine="pyogrio", use_arrow=True,
            arrow_to_pandas_kwargs={"types_mapper": pd.ArrowDtype},
        )
        if splitter.region_col not in regions.columns:
            raise ValueError(f"region_col {splitter.region_col!r} not found in region file.")
        if not isinstance(regions, gpd.GeoDataFrame):
            raise ValueError("Region file must contain a geometry column.")
        if regions.crs is None or (
            path.suffix.lower() in (".geojson", ".json")
            and not _geojson_has_top_level_crs(path)
        ):
            raise ValueError("Region file must define an explicit CRS.")
        regions = regions.loc[
            regions[splitter.region_col].notna(),
            [splitter.region_col, regions.geometry.name],
        ].to_crs(target)
        if not np.isfinite(shapely.get_coordinates(regions.geometry)).all():
            raise ValueError("Region projection produced non-finite coordinates.")
        if _source_manifest(path) != manifest:
            raise RuntimeError("Region source changed during cache construction.")
        task_dir = None
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            temp_root = Path(__file__).resolve().parents[2] / ".tmp"
            temp_root.mkdir(exist_ok=True)
            task_dir = Path(tempfile.mkdtemp(prefix="spatial-cache-", dir=temp_root))
            temporary = task_dir / cache.name
            regions.to_parquet(temporary, index=False)
            if _source_manifest(path) != manifest:
                raise RuntimeError("Region source changed during cache construction.")
            os.replace(temporary, cache)
        except (OSError, ValueError, TypeError, AttributeError, pa.ArrowException) as exc:
            logger.warning(f"Cannot write region cache {cache}: {exc}; use memory.")
        finally:
            if task_dir is not None:
                try:
                    (task_dir / cache.name).unlink(missing_ok=True)
                    task_dir.rmdir()
                except OSError as exc:
                    logger.warning(f"Cannot remove region cache temporary files {task_dir}: {exc}")
    if _source_manifest(path) != manifest:
        raise RuntimeError("Region source changed during cache construction.")
    geometry = regions.geometry.to_numpy()
    parts, feature_ids = shapely.get_parts(geometry, return_index=True)
    tree = shapely.STRtree(parts)
    splitter._region_context = (
        identity, fingerprint, geometry,
        regions[splitter.region_col].to_numpy(), tree, feature_ids,
    )
    return splitter._region_context[1:]


def _assign_region_by_grid_area(grid_table: Any, splitter: SpatialSplitter) -> Any:
    """Assign grids by full-feature area and reuse known grid results."""
    fingerprint, geometry, names, tree, feature_ids = _region_context(splitter)
    context = (
        fingerprint, splitter.crs, splitter.grid_size, splitter.x_origin,
        splitter.y_origin, splitter.region_col,
    )
    if splitter._grid_context != context:
        splitter._grid_regions.clear()
        splitter._grid_context = context
    cache = splitter._grid_regions
    new = grid_table.loc[~grid_table[_GROUP_COL].isin(cache)]
    bounds = (_GRID_MIN_X_COL, _GRID_MIN_Y_COL, _GRID_MAX_X_COL, _GRID_MAX_Y_COL)
    grids = shapely.box(*(new[column].to_numpy() for column in bounds))
    grid_ids, part_ids = tree.query(grids, predicate="intersects")
    pairs = np.unique(np.column_stack((grid_ids, feature_ids[part_ids])), axis=0)
    updates = {group: (None, 0) for group in new[_GROUP_COL]}
    if len(pairs):
        grids.flags.writeable = geometry.flags.writeable = pairs.flags.writeable = False

        def intersect(indices):
            overlap = shapely.intersection(
                grids[pairs[indices, 0]], geometry[pairs[indices, 1]]
            )
            return shapely.area(overlap)

        indices = np.arange(len(pairs))
        if INTERSECTION_WORKERS == 1:
            areas = intersect(indices)
        else:
            with ThreadPoolExecutor(max_workers=INTERSECTION_WORKERS) as pool:
                chunks = np.array_split(indices, INTERSECTION_WORKERS)
                areas = np.concatenate(list(pool.map(intersect, chunks)))
        positive = areas > 0
        overlaps = pd.DataFrame({
            _GROUP_COL: new[_GROUP_COL].to_numpy()[pairs[positive, 0]],
            _ASSIGNED_REGION_COL: names[pairs[positive, 1]],
            "area": areas[positive],
        })
        overlaps["n_area_ties"] = overlaps.groupby([_GROUP_COL, "area"])[
            _GROUP_COL
        ].transform("size")
        winners = overlaps.sort_values(
            [_GROUP_COL, "area", _ASSIGNED_REGION_COL], ascending=[True, False, True]
        ).drop_duplicates(_GROUP_COL)
        for group, name, _, ties in winners.itertuples(index=False, name=None):
            updates[group] = (name, ties)
    cache.update(updates)
    matched = [
        (group, *cache[group]) for group in grid_table[_GROUP_COL]
        if cache[group][0] is not None
    ]
    result = pd.DataFrame(
        matched, columns=[_GROUP_COL, _ASSIGNED_REGION_COL, "n_area_ties"]
    )
    result = result.loc[result[_ASSIGNED_REGION_COL].notna()].sort_values(_GROUP_COL)
    ties = result["n_area_ties"] > 1
    if ties.any():
        sample_groups = result.loc[ties, _GROUP_COL].head(5).tolist()
        logger.warning(
            "Found largest-area region ties for "
            f"{int(ties.sum())} spatial grids; selected the first "
            f"region after sorting by {splitter.region_col!r}. "
            f"Sample groups: {sample_groups}."
        )
    return result[[_GROUP_COL, _ASSIGNED_REGION_COL]].reset_index(drop=True)


def _merge_region_assignments(
    data: Any,
    grid_region: Any,
) -> Any:
    """Attach assigned regions to samples and log unmatched-grid removals."""
    grid_region_indexed = grid_region.set_index(_GROUP_COL)
    result = data.join(grid_region_indexed, on=_GROUP_COL)

    unmatched_mask = result[_ASSIGNED_REGION_COL].isna()
    if unmatched_mask.any():
        unmatched_groups = result.loc[unmatched_mask, _GROUP_COL].nunique()
        unmatched_rows = int(unmatched_mask.sum())
        logger.warning(
            "Dropped unmatched spatial grids with no region assignment: "
            f"{unmatched_groups} grids and {unmatched_rows} rows.",
        )
        result = result.loc[~unmatched_mask].copy()

    if result.empty:
        raise ValueError("All rows were removed as unmatched region assignments.")
    return result


def _split_by_group_pool(
    data: Any,
    *,
    test_size: float,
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
        if n_pool_groups == 1:
            if has_regions:
                warning_message = (
                    f"Region {pool_value!r} has a single spatial grid; "
                    "all rows for that region were assigned to test."
                )
            else:
                warning_message = (
                    "The global split pool has a single spatial grid; "
                    "all rows were assigned to test."
                )
        elif n_test_groups >= n_pool_groups or n_test_groups <= 0:
            if not has_regions:
                outcome = "an empty split" if n_test_groups <= 0 else "no training groups"
                raise ValueError(
                    f"Group {pool_value!r} has {n_pool_groups} spatial groups; "
                    f"test_size={test_size} would leave {outcome}."
                )
            warning_message = (
                f"Region {pool_value!r} has {n_pool_groups} spatial grids; "
                f"test_size={test_size} would leave an empty split, "
                "so all rows for that region were assigned to test."
            )
        else:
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
            continue

        logger.warning(warning_message)
        test_ids.extend(pool_data[_INTERNAL_ID_COL].tolist())

    return train_ids, test_ids


def _test_group_count(n_groups: int, test_size: float) -> int:
    """Return the number of spatial groups requested for the test split."""
    if isinstance(test_size, int):
        return test_size
    return math.ceil(n_groups * test_size)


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

    _validate_split_invariants(train_df, test_df)
    _warn_if_test_has_unseen_labels(train_df, test_df, label_col=label_col)

    if keep_grid_id:
        train_df[_PUBLIC_GRID_ID_COL] = train_df[_GROUP_COL]
        test_df[_PUBLIC_GRID_ID_COL] = test_df[_GROUP_COL]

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
    group_columns = [_GROUP_COL]
    if has_regions:
        group_columns.append(_ASSIGNED_REGION_COL)
    metadata = (
        data.groupby(group_columns, sort=True)
        .agg(labels=(label_col, lambda values: frozenset(values.dropna().unique())))
        .reset_index()
    )
    if not has_regions:
        metadata.insert(1, _ASSIGNED_REGION_COL, None)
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
            logger.warning(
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
    class_counts = Counter(label for labels in pool["labels"] for label in labels)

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
    class_grid_counts = Counter(
        label for labels in grid_metadata["labels"] for label in labels
    )
    rare_labels = sorted(
        [
            label
            for label in all_labels
            if class_grid_counts[label] < n_splits
        ],
        key=str,
    )
    if rare_labels:
        logger.warning(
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
        logger.warning(
            f"Some spatial folds do not contain every class: {missing_by_fold}.",
        )


def _expand_fold_assignments(data: Any, grid_folds: dict[str, int]) -> Any:
    """Expand grid-level fold IDs to a row-indexed fold assignment Series."""
    folds = pd.Series(
        data[_GROUP_COL].map(grid_folds).to_numpy(dtype=np.int64),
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
        logger.warning(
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
        logger.warning(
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
        logger.warning(
            "test labels contain values absent from train labels: "
            f"{len(unseen_labels)} labels; sample labels: {sample_labels}.",
        )


def _validate_split_invariants(
    train_df: Any,
    test_df: Any,
) -> None:
    """Verify that train/test rows and spatial groups do not overlap."""
    index_overlap = set(train_df.index).intersection(test_df.index)
    if index_overlap:
        raise RuntimeError(
            f"Internal split error: overlapping indices {index_overlap}."
        )

    group_overlap = set(train_df[_GROUP_COL]).intersection(test_df[_GROUP_COL])
    if group_overlap:
        raise RuntimeError(
            f"Internal split error: overlapping spatial groups {group_overlap}."
        )
