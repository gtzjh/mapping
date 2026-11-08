"""Reusable spatial train/test splitting by fixed grid and region."""  # noqa: N999

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import chain
import json
import logging
import math
import os
from pathlib import Path
import platform
import sys
import tempfile
from typing import Any

import geopandas as gpd
from joblib import cpu_count
import numpy as np
import pandas as pd
import pyarrow as pa
from pyarrow import ArrowException as ArrowError
import pyogrio
import pyproj
import shapely
from sklearn.model_selection import GroupShuffleSplit

logger = logging.getLogger(__name__)
_CACHE_ERRORS = (OSError, ValueError, TypeError, AttributeError, ArrowError)
_READ_CACHE_ERRORS = (*_CACHE_ERRORS, shapely.errors.GEOSException)

_ENTRY_FILE = getattr(sys.modules["__main__"], "__file__", None)
REGION_CACHE_DIR = (
    Path(_ENTRY_FILE).resolve().parent if _ENTRY_FILE else Path.cwd()
) / ".cache/spatial_split"
# Use half the CPUs available under affinity and container limits.
INTERSECTION_WORKERS = max(1, cpu_count() // 2)

_LON_ORIGIN = -180.0
_LAT_ORIGIN = -90.0
_INTERNAL_ID_COL = _ROW = "_spatialsplit_internal_id"
_X_COORD_COL = _X = "_spatialsplit_x"
_Y_COORD_COL = _Y = "_spatialsplit_y"
_X_BIN_COL = _XB = "_spatialsplit_x_bin"
_Y_BIN_COL = _YB = "_spatialsplit_y_bin"
_GROUP_COL = _GROUP = "_spatialsplit_group"
_PUBLIC_GRID_ID_COL = _GRID_ID = "grid_id"
_ASSIGNED_REGION_COL = _REGION = "_spatialsplit_region"
_CENTER_X_COL = _CX = "_spatialsplit_center_x"
_CENTER_Y_COL = _CY = "_spatialsplit_center_y"
_GRID_MIN_X_COL = _XMIN = "_spatialsplit_grid_min_x"
_GRID_MIN_Y_COL = _YMIN = "_spatialsplit_grid_min_y"
_GRID_MAX_X_COL = _XMAX = "_spatialsplit_grid_max_x"
_GRID_MAX_Y_COL = _YMAX = "_spatialsplit_grid_max_y"
_PROJECTED_ORDER_COL = _ORDER = "_spatialsplit_projection_order"
# Reserve internal and former output columns for input compatibility.
_INTERNAL_RESERVED_COLUMNS = _RESERVED = frozenset(
    f"_spatialsplit_{name}"
    for name in (
        "internal_id x y x_bin y_bin group region projection_order "
        "center_x center_y grid_min_x grid_min_y grid_max_x grid_max_y"
    ).split()
)


class SpatialSplitter:
    """Split lon/lat samples by a reusable spatial grid definition."""

    def __init__(
        self,
        grid_size: float,
        crs: int | None = None,
        region_path: str | Path | None = None,
        region_col: str | None = None,
    ) -> None:
        """Store the fixed grid and optional region definition."""
        self.grid_size = float(grid_size)
        self.crs = crs
        self.region_path = None if region_path is None else Path(region_path)
        self.region_col = region_col
        self.x_origin = _LON_ORIGIN if self.crs is None else 0.0
        self.y_origin = _LAT_ORIGIN if self.crs is None else 0.0
        self._region_context = self._grid_context = None
        self._grid_regions = {}

    def split(  # pylint: disable=R0913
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
        """Split a DataFrame by reusable spatial grids."""
        data = self._prepare_data(
            df,
            lon_col,
            lat_col,
            label_col=label_col,
            keep_grid_id=keep_grid_id,
            drop_na_coords=drop_na_coords,
            warn_singleton_groups=True,
        )
        parts = _split_pool(
            data,
            test_size if isinstance(test_size, int) else float(test_size),
            random_state,
            self.region_path is not None,
        )
        if buffer_distance is not None:
            buffer_distance = float(buffer_distance)
        train, test = (data.loc[data[_ROW].isin(ids)].copy() for ids in parts)
        test = _filter_edges(test, self, buffer_distance)
        if train.empty or test.empty:
            raise ValueError(
                "Final train_df and test_df must both contain "
                "at least one row; "
                f"got train_df={len(train)} rows and "
                f"test_df={len(test)} rows."
            )
        if label_col is not None:
            _warn_unseen(train, test, label_col)
        if keep_grid_id:
            for frame in (train, test):
                frame[_GRID_ID] = frame[_GROUP]
        return tuple(
            frame.drop(columns=list(_RESERVED), errors="ignore")
            for frame in (train, test)
        )

    def assign_grid_ids(
        self,
        df: Any,
        lon_col: str,
        lat_col: str,
        *,
        drop_na_coords: bool = True,
    ) -> Any:
        """Return grid IDs indexed by retained input rows."""
        data = self._prepare_data(
            df, lon_col, lat_col, drop_na_coords=drop_na_coords
        )
        grid_ids = data[_GROUP].rename(_GRID_ID)
        grid_ids.index.name = df.index.name
        return grid_ids

    def assign_folds(  # pylint: disable=R0913,R0917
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
        """Return row-indexed fold assignments by spatial grid."""
        data = self._prepare_data(
            df,
            lon_col,
            lat_col,
            label_col=label_col,
            drop_na_coords=drop_na_coords,
        )
        has_regions = self.region_path is not None
        metadata = _build_fold_grid_metadata(
            data, label_col, n_splits, has_regions
        )
        grid_folds = _assign_spatial_fold_groups(
            metadata, n_splits, random_state, has_regions
        )
        _warn_about_fold_class_coverage(metadata, grid_folds, n_splits)
        folds = pd.Series(
            data[_GROUP].map(grid_folds).to_numpy(dtype=np.int64),
            index=data[_ROW],
            name=None,
        )
        folds.index.name = data.index.name
        return folds

    def _prepare_data(
        self, df: Any, lon_col: str, lat_col: str, **options: Any
    ) -> Any:
        warn = options.pop("warn_singleton_groups", False)
        data = self._prepare_grid(df, lon_col, lat_col, **options)
        if warn:
            group_sizes = data[_GROUP].value_counts()
            if (group_sizes == 1).any() and (group_sizes > 1).any():
                logger.warning(
                    "One or more spatial groups contain a single sample."
                )
        if self.region_path is not None:
            table = _build_grid_polygon_table(data, self)
            grid_region = _assign_region_by_grid_area(table, self)
            data = data.join(grid_region.set_index(_GROUP), on=_GROUP)
            unmatched = data[_REGION].isna()
            if unmatched.any():
                n_groups = data.loc[unmatched, _GROUP].nunique()
                n_rows = int(unmatched.sum())
                logger.warning(
                    "Dropped unmatched spatial grids with no region "
                    "assignment: %s grids and %s rows.",
                    n_groups,
                    n_rows,
                )
                data = data.loc[~unmatched]
            if data.empty:
                raise ValueError(
                    "All rows were removed as unmatched region assignments."
                )
        return data

    def _prepare_grid(
        self,
        df: Any,
        lon_col: str,
        lat_col: str,
        *,
        label_col: str | None = None,
        keep_grid_id: bool = False,
        drop_na_coords: bool = True,
    ) -> Any:
        _validate(df, (lon_col, lat_col), label_col, keep_grid_id)
        data, n_labels, n_coords = _filter_rows(
            df, (lon_col, lat_col), label_col, drop_na_coords
        )
        if n_labels:
            logger.warning(
                "Dropped %s rows with missing labels in %r.",
                n_labels,
                label_col,
            )
        if label_col is not None and n_labels == len(df):
            raise ValueError(
                "All rows were removed due to missing labels "
                f"in {label_col!r}."
            )
        if n_coords:
            logger.warning(
                "Dropped %s rows with missing lon/lat coordinates.", n_coords
            )
        return _grid(data, self, lon_col, lat_col)

    def region_context(self) -> Any:
        """Return projected region geometry and its search index."""
        path = self.region_path.resolve()
        target = f"EPSG:{self.crs if self.crs is not None else 4326}"
        manifest = _source_manifest(path)
        identity = (str(path), target, self.region_col, manifest)
        if self._region_context and self._region_context[0] == identity:
            return self._region_context[1:]
        fingerprint = _fingerprint(identity, manifest)
        cache = Path(REGION_CACHE_DIR) / (fingerprint + ".parquet")
        regions = None
        try:
            if cache.exists():
                regions = _load_cache(cache, target, self.region_col)
        except _READ_CACHE_ERRORS as exc:
            logger.warning(
                "Cannot read region cache %s: %s; read the source.", cache, exc
            )
        if regions is None:
            regions = _read_source(path, target, self.region_col)
            _check_source(path, manifest)
            try:
                _write_cache(regions, cache, path, manifest)
            except _CACHE_ERRORS as exc:
                logger.warning(
                    "Cannot write region cache %s: %s; use memory.", cache, exc
                )
        _check_source(path, manifest)
        geometry = regions.geometry.to_numpy()
        parts, feature_ids = shapely.get_parts(geometry, return_index=True)
        tree = shapely.STRtree(parts)
        state = (
            fingerprint,
            geometry,
            regions[self.region_col].to_numpy(),
            tree,
            feature_ids,
        )
        self._region_context = (identity, *state)
        return state

    def assign_regions(self, table: Any) -> Any:
        """Assign each new grid to its largest overlapping region."""
        fingerprint, geometry, names, tree, feature_ids = _region_context(self)
        context = (fingerprint, self.crs, self.grid_size)
        context += (self.x_origin, self.y_origin, self.region_col)
        if self._grid_context != context:
            self._grid_regions.clear()
            self._grid_context = context
        cache = self._grid_regions
        new = table.loc[~table[_GROUP].isin(cache)]
        cache.update(
            _updates(new, geometry, names, tree, feature_ids=feature_ids)
        )
        matched = [
            (group, *cache[group])
            for group in table[_GROUP]
            if cache[group][0] is not None
        ]
        result = pd.DataFrame(matched, columns=[_GROUP, _REGION, "ties"])
        result = result.loc[result[_REGION].notna()].sort_values(_GROUP)
        ties = result["ties"] > 1
        if ties.any():
            sample_groups = result.loc[ties, _GROUP].head(5).tolist()
            logger.warning(
                "Found largest-area region ties for %s spatial grids; "
                "selected the first region after sorting by %r. "
                "Sample groups: %s.",
                int(ties.sum()),
                self.region_col,
                sample_groups,
            )
        return result[[_GROUP, _REGION]].reset_index(drop=True)


def _region_context(splitter: SpatialSplitter) -> Any:
    return splitter.region_context()


def _assign_region_by_grid_area(table: Any, splitter: SpatialSplitter) -> Any:
    return splitter.assign_regions(table)


def _validate(
    df: Any, xy: tuple[str, str], label: str | None, keep: bool
) -> None:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    required = [*xy, label] if label is not None else list(xy)
    missing = pd.Index(required).difference(df.columns)
    collisions = _RESERVED.intersection(df.columns)
    if not missing.empty:
        raise ValueError(
            f"Required column is missing: {', '.join(missing.astype(str))}"
        )
    if collisions:
        raise ValueError(
            "Input DataFrame already contains reserved internal columns: "
            f"{', '.join(sorted(collisions))}"
        )
    if keep and _GRID_ID in df.columns:
        raise ValueError(
            "Input DataFrame already contains the public "
            "grid ID output column "
            f"{_GRID_ID!r}."
        )
    if not df.index.is_unique:
        raise ValueError("df.index must be unique.")


def _filter_rows(
    df: Any, xy: tuple[str, str], label: str | None, drop: bool
) -> tuple[Any, int, int]:
    missing_labels = (
        df[label].isna()
        if label is not None
        else pd.Series(False, index=df.index)
    )
    n_labels = int(missing_labels.sum())
    bad_coords = df[list(xy)].isna().any(axis=1) & ~missing_labels
    n_coords = int(bad_coords.sum())
    if n_coords and not drop:
        raise ValueError(
            f"Found {n_coords} rows with missing lon/lat coordinates."
        )
    data = df
    # Separate filters preserve index metadata such as freq.
    if n_labels:
        data = data.loc[~missing_labels]
    if n_coords:
        data = data.loc[~bad_coords.loc[data.index]]
    data = data.copy()
    data[_ROW] = data.index.to_numpy()
    for col, axis, limit in zip(xy, ("longitude", "latitude"), (180, 90)):
        values = pd.to_numeric(data[col], errors="coerce")
        if (values.isna() & data[col].notna()).any():
            raise ValueError(f"Column {col!r} contains non-numeric values.")
        invalid = ~values.between(-limit, limit, inclusive="both")
        if invalid.any():
            sample = list(values.index[invalid][:5])
            raise ValueError(
                f"Invalid {axis} values: {int(invalid.sum())} rows outside "
                f"[{-limit}, {limit}]; sample indices: {sample}."
            )
        data[col] = values
    return data, n_labels, n_coords


def _grid(
    data: Any, splitter: SpatialSplitter, lon_col: str, lat_col: str
) -> Any:
    if splitter.crs is None:
        data[_X] = data[lon_col]
        data[_Y] = data[lat_col]
    else:
        transformer = pyproj.Transformer.from_crs(
            "EPSG:4326", f"EPSG:{splitter.crs}", always_xy=True
        )
        data[_X], data[_Y] = transformer.transform(
            data[lon_col].to_numpy(), data[lat_col].to_numpy(), errcheck=True
        )
    for column, bin_id, origin, limit in (
        (_X, _XB, splitter.x_origin, 180),
        (_Y, _YB, splitter.y_origin, 90),
    ):
        data[bin_id] = np.floor(
            (data[column] - origin) / splitter.grid_size
        ).astype(int)
        if splitter.crs is None:
            data.loc[np.isclose(data[column], limit), bin_id] = int(
                math.ceil((limit - origin) / splitter.grid_size) - 1
            )
    data[_GROUP] = data[_XB].astype(str) + "_" + data[_YB].astype(str)
    return data


def _warn_unseen(train: Any, test: Any, label: str) -> None:
    labels = [set(frame[label].dropna().unique()) for frame in (train, test)]
    unseen = sorted(labels[1] - labels[0], key=str)
    if unseen:
        logger.warning(
            "test labels contain values absent from train labels: "
            "%s labels; sample labels: %s.",
            len(unseen),
            unseen[:5],
        )


def _geojson_has_top_level_crs(path: Path) -> bool:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    match parsed:
        case {"crs": {"type": "name", "properties": {"name": str(name)}}}:
            return bool(name.strip())
    return False


def _build_grid_polygon_table(data: Any, splitter: SpatialSplitter) -> Any:
    table = data[[_GROUP, _XB, _YB]].drop_duplicates()
    for lower, upper, bin_column, origin, limit in (
        (_XMIN, _XMAX, _XB, splitter.x_origin, 180),
        (_YMIN, _YMAX, _YB, splitter.y_origin, 90),
    ):
        table[lower] = origin + table[bin_column] * splitter.grid_size
        table[upper] = origin + (table[bin_column] + 1) * splitter.grid_size
        if splitter.crs is None:
            table[[lower, upper]] = table[[lower, upper]].clip(-limit, limit)
    return table[[_GROUP, _XMIN, _YMIN, _XMAX, _YMAX]]


def _source_manifest(path: Path):
    paths = [path]
    if path.suffix.lower() == ".shp":
        entries = sorted(path.parent.iterdir())
        for suffix in (".shx", ".dbf", ".prj", ".cpg"):
            expected = path.with_suffix(suffix)
            name = expected.name.casefold()
            matches = [
                item for item in entries if item.name.casefold() == name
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


def _fingerprint(identity: Any, manifest: Any) -> str:
    digest = hashlib.sha256()
    # Version 2 excludes IDs rounded by the former NumPy reader.
    versions = (2, platform.python_version())
    versions += (gpd.__version__, pyogrio.__version__)
    versions += (pyproj.__version__, pyproj.proj_version_str)
    versions += (shapely.__version__, shapely.geos_version_string)
    versions += (pa.__version__,)
    digest.update(json.dumps((identity[:3], versions)).encode())
    for component, size, _ in manifest:
        digest.update(json.dumps((component, size is not None)).encode())
        if size is not None:
            with open(component, "rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
    return digest.hexdigest()


def _load_cache(cache: Path, target: str, column: str | None) -> Any:
    regions = gpd.read_parquet(cache)
    if column not in regions.columns or regions.crs != pyproj.CRS(target):
        raise ValueError("Invalid boundary cache columns or CRS.")
    if not np.isfinite(shapely.get_coordinates(regions.geometry)).all():
        raise ValueError("Region cache contains non-finite coordinates.")
    return regions


def _read_source(path: Path, target: str, column: str | None) -> Any:
    regions = gpd.read_file(
        path,
        engine="pyogrio",
        use_arrow=True,
        arrow_to_pandas_kwargs={"types_mapper": pd.ArrowDtype},
    )
    if column not in regions.columns:
        raise ValueError(f"region_col {column!r} not found in region file.")
    if not isinstance(regions, gpd.GeoDataFrame):
        raise ValueError("Region file must contain a geometry column.")
    if regions.crs is None or (
        path.suffix.lower() in (".geojson", ".json")
        and not _geojson_has_top_level_crs(path)
    ):
        raise ValueError("Region file must define an explicit CRS.")
    regions = regions.loc[
        regions[column].notna(), [column, regions.geometry.name]
    ].to_crs(target)
    if not np.isfinite(shapely.get_coordinates(regions.geometry)).all():
        raise ValueError("Region projection produced non-finite coordinates.")
    return regions


def _check_source(path: Path, manifest: Any) -> None:
    if _source_manifest(path) != manifest:
        raise RuntimeError("Region source changed during cache construction.")


def _write_cache(frame: Any, cache: Path, path: Path, manifest: Any) -> None:
    cache.parent.mkdir(parents=True, exist_ok=True)
    temp_root = Path(__file__).resolve().parents[2] / ".tmp"
    temp_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="spatial-cache-", dir=temp_root
    ) as task_dir:
        temporary = Path(task_dir) / cache.name
        frame.to_parquet(temporary, index=False)
        _check_source(path, manifest)
        os.replace(temporary, cache)


def _areas(grids: Any, geometry: Any, pairs: Any) -> Any:
    def intersect(indices: np.ndarray) -> Any:
        overlap = shapely.intersection(
            grids[pairs[indices, 0]], geometry[pairs[indices, 1]]
        )
        return shapely.area(overlap)

    indices = np.arange(len(pairs))
    if INTERSECTION_WORKERS == 1:
        return intersect(indices)
    with ThreadPoolExecutor(max_workers=INTERSECTION_WORKERS) as pool:
        chunks = np.array_split(indices, INTERSECTION_WORKERS)
        return np.concatenate(list(pool.map(intersect, chunks)))


def _updates(
    new: Any, geometry: Any, names: Any, tree: Any, *, feature_ids: Any
) -> dict[Any, tuple[Any, int]]:
    updates = {group: (None, 0) for group in new[_GROUP]}
    grids = shapely.box(*new[[_XMIN, _YMIN, _XMAX, _YMAX]].to_numpy().T)
    hits = tree.query(grids, predicate="intersects")
    pairs = np.unique(np.column_stack((hits[0], feature_ids[hits[1]])), axis=0)
    if not len(pairs):
        return updates
    grids.flags.writeable = geometry.flags.writeable = (
        pairs.flags.writeable
    ) = False
    areas = _areas(grids, geometry, pairs)
    positive = areas > 0
    scores = pd.DataFrame(
        {
            _GROUP: new[_GROUP].to_numpy()[pairs[positive, 0]],
            _REGION: names[pairs[positive, 1]],
            "area": areas[positive],
        }
    )
    scores["ties"] = scores.groupby([_GROUP, "area"])[_GROUP].transform("size")
    for row in (
        scores.sort_values(
            [_GROUP, "area", _REGION], ascending=[True, False, True]
        )
        .drop_duplicates(_GROUP)
        .itertuples(index=False, name=None)
    ):
        updates[row[0]] = (row[1], row[3])
    return updates


def _split_pool(
    data: Any, size: float, seed: int, regional: bool
) -> tuple[list[Any], list[Any]]:
    rng = np.random.default_rng(seed)
    train_ids: list[Any] = []
    test_ids: list[Any] = []
    for region, pool in (
        data.groupby(_REGION, sort=True) if regional else [(None, data)]
    ):
        groups = int(pool[_GROUP].nunique())
        test_groups = (
            size if isinstance(size, int) else math.ceil(groups * size)
        )
        if groups == 1:
            reason = "a single spatial grid; "
        elif test_groups >= groups or test_groups <= 0:
            if not regional:
                outcome = (
                    "an empty split"
                    if test_groups <= 0
                    else "no training groups"
                )
                raise ValueError(
                    f"Group {region!r} has {groups} "
                    "spatial groups; "
                    f"test_size={size} would leave {outcome}."
                )
            reason = (
                f"{groups} spatial grids; "
                f"test_size={size} would leave an empty split, so "
            )
        else:
            train_pos, test_pos = next(
                GroupShuffleSplit(
                    n_splits=1,
                    test_size=size,
                    random_state=int(rng.integers(0, 2**32 - 1)),
                ).split(pool, groups=pool[_GROUP])
            )
            train_ids.extend(pool.iloc[train_pos][_ROW].tolist())
            test_ids.extend(pool.iloc[test_pos][_ROW].tolist())
            continue
        logger.warning(
            "%s has %s%s were assigned to test.",
            f"Region {region!r}" if regional else "The global split pool",
            reason,
            "all rows for that region" if regional else "all rows",
        )
        test_ids.extend(pool[_ROW].tolist())
    return train_ids, test_ids


def _build_fold_grid_metadata(
    data: Any, label_col: str, n_splits: int, has_regions: bool
) -> Any:
    columns = [_GROUP, _REGION] if has_regions else [_GROUP]
    metadata = (
        data.groupby(columns, sort=True)[label_col]
        .agg(lambda values: frozenset(values.dropna().unique()))
        .rename("labels")
        .reset_index()
    )
    if not has_regions:
        metadata.insert(1, _REGION, None)
    if metadata.empty:
        raise ValueError("No spatial grids remain after filtering.")
    if len(metadata) < n_splits:
        raise ValueError(
            f"Found {len(metadata)} spatial grids, "
            f"fewer than n_splits={n_splits}."
        )
    return metadata


def _fold_groups(
    data: Any, n: int, seed: int, regions: bool
) -> dict[str, int]:
    rng = np.random.default_rng(seed)
    coverage = [set() for _ in range(n)]
    counts = [0 for _ in range(n)]
    assignments: dict[str, int] = {}
    for region, pool in (
        data.groupby(_REGION, sort=True) if regions else [(None, data)]
    ):
        if len(pool) < n:
            logger.warning(
                "Region %r has %s spatial grids, fewer than n_splits=%s; "
                "some folds will not receive a grid from this region.",
                region,
                len(pool),
                n,
            )
        remaining = np.full(len(counts), len(pool) // n)
        if len(pool) % n:
            remaining[
                np.lexsort((rng.permutation(n), counts))[: len(pool) % n]
            ] += 1
        for group, labels in pool.loc[
            _grid_order(pool, rng), [_GROUP, "labels"]
        ].itertuples(index=False, name=None):
            eligible = np.flatnonzero(remaining)
            if not len(eligible):
                raise RuntimeError(
                    "Internal fold assignment error: no eligible folds."
                )
            fold = int(
                min(
                    zip(eligible, rng.permutation(len(eligible)), strict=True),
                    key=lambda item: (
                        -len(labels.difference(coverage[item[0]])),
                        counts[item[0]],
                        int(item[1]),
                    ),
                )[0]
            )
            assignments[group] = fold
            remaining[fold] -= 1
            counts[fold] += 1
            coverage[fold].update(labels)
    return assignments


def _grid_order(pool: Any, rng: np.random.Generator) -> list[Any]:
    class_counts = Counter(chain.from_iterable(pool["labels"]))
    ranks = dict(zip(pool.index, rng.permutation(len(pool)), strict=True))

    def sort_key(row_index: Any) -> tuple[int, int, int]:
        labels = pool.loc[row_index, "labels"]
        rarest_count = min(map(class_counts.get, labels), default=0)
        return (rarest_count, -len(labels), int(ranks[row_index]))

    return sorted(pool.index.tolist(), key=sort_key)


def _warn_folds(metadata: Any, folds: dict[str, int], n: int) -> None:
    all_labels: set[Any] = set().union(*metadata["labels"].tolist())
    class_counts = Counter(chain.from_iterable(metadata["labels"]))
    rare = sorted(
        [label for label in all_labels if class_counts[label] < n], key=str
    )
    if rare:
        logger.warning(
            "Some classes appear in fewer spatial grids than n_splits "
            "and cannot cover every fold: %s.",
            rare[:5],
        )
    labels_by_fold = [set() for _ in range(n)]
    for _, row in metadata.iterrows():
        labels_by_fold[folds[row[_GROUP]]].update(row["labels"])
    missing = {
        fold: sorted(all_labels.difference(labels), key=str)
        for fold, labels in enumerate(labels_by_fold)
        if all_labels.difference(labels)
    }
    if missing:
        logger.warning(
            "Some spatial folds do not contain every class: %s.", missing
        )


def _assign_spatial_fold_groups(
    data: Any, n_splits: int, random_state: int, has_regions: bool
) -> dict[str, int]:
    return _fold_groups(data, n_splits, random_state, has_regions)


def _warn_about_fold_class_coverage(
    metadata: Any, grid_folds: dict[str, int], n_splits: int
) -> None:
    _warn_folds(metadata, grid_folds, n_splits)


def _filter_edges(
    test: Any, splitter: SpatialSplitter, buffer_distance: float | None
) -> Any:
    if buffer_distance is None:
        return test
    if buffer_distance >= splitter.grid_size / 2:
        logger.warning(
            "buffer_distance is greater than or equal to half the grid size; "
            "test-set edge filtering may remove all test rows."
        )
    left = splitter.x_origin + test[_XB] * splitter.grid_size
    bottom = splitter.y_origin + test[_YB] * splitter.grid_size
    xy = test[[_X, _Y]]
    lo = pd.DataFrame({_X: left, _Y: bottom})
    distances = pd.concat([xy - lo, lo + splitter.grid_size - xy], axis=1).min(
        axis=1
    )
    edge_mask = distances < buffer_distance
    dropped = int(edge_mask.sum())
    if dropped:
        logger.warning(
            "Dropped %s test rows within buffer_distance of test grid edges.",
            dropped,
        )
    return test.loc[~edge_mask].copy()
