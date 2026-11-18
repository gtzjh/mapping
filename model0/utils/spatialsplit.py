"""Split samples and assign folds using shared spatial grids."""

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
import tempfile
from typing import Any

import geopandas as gpd
from joblib import cpu_count
import numpy as np
import pandas as pd
import pyarrow as pa
from pyarrow import ArrowException
import pyarrow.parquet as pq
import pyproj
import shapely
from sklearn.model_selection import GroupShuffleSplit

logger = logging.getLogger(__name__)
_CACHE_ERRORS = (
    OSError,
    ValueError,
    TypeError,
    AttributeError,
    ArrowException,
)
_READ_CACHE_ERRORS = (*_CACHE_ERRORS, shapely.errors.GEOSException)

# 项目缓存根目录；未设置或为空时使用模块自身的默认缓存目录。
_CACHE_ROOT = os.getenv("MAPPING_CACHE_ROOT")
REGION_CACHE_DIR = (
    Path(_CACHE_ROOT).expanduser().resolve() / ".cache-spatial-split"
    if _CACHE_ROOT
    else Path(__file__).resolve().parent / ".cache-spatial-split"
)

# -1 使用全部可用逻辑 CPU；正整数指定并行度。
_NUM_CPUS = int(os.getenv("MAPPING_NUM_CPUS") or "-1")
INTERSECTION_WORKERS = cpu_count() if _NUM_CPUS == -1 else _NUM_CPUS

_LON_ORIGIN = -180.0
_LAT_ORIGIN = -90.0
_X = "_spatialsplit_x"
_Y = "_spatialsplit_y"
_XB = "_spatialsplit_x_bin"
_YB = "_spatialsplit_y_bin"
_GROUP_COL = "_spatialsplit_group"
_GRID_ID = "grid_id"
_ASSIGNED_REGION_COL = "_spatialsplit_region"
_XMIN = "_spatialsplit_grid_min_x"
_YMIN = "_spatialsplit_grid_min_y"
_XMAX = "_spatialsplit_grid_max_x"
_YMAX = "_spatialsplit_grid_max_y"
# Reserve internal columns added to the sample data.
_RESERVED = frozenset((_X, _Y, _XB, _YB, _GROUP_COL, _ASSIGNED_REGION_COL))


def spatialsplit(
    df: Any,
    lon_col: str,
    lat_col: str,
    *,
    grid_size: float,
    label_col: str,
    n_splits: int = 10,
    **options: Any,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split samples and append int64 training fold assignments.

    Prepare coordinates, grids and regions once, select test grids, then
    assign folds using only the retained training rows. Split and fold
    selection each initialize their random generator from random_state.

    Options retain the original defaults: crs=None, region_path=None,
    region_col=None, test_size=0.2, random_state=42, keep_grid_id=False,
    drop_na_coords=True, buffer_distance=None, and fold_col="fold".
    The region source is GeoParquet. Distances use the grid's units.
    Region geometry caches follow MAPPING_CACHE_ROOT. Intersection
    parallelism follows MAPPING_NUM_CPUS.

    Args:
        df: Sample table with a unique index and numeric coordinates.
        lon_col: Longitude column in degrees.
        lat_col: Latitude column in degrees.
        grid_size: Grid edge length in degrees or projected units.
        label_col: Label column used to balance training folds.
        n_splits: Number of spatial folds in the training subset.
        **options: Region, split and output options listed above.

    Returns:
        Training and test tables retaining indices and column types.
        Training has a final int64 fold_col column numbered from zero.
        Input columns must differ from generated internal column names.
    """
    configuration = dict(
        grid_size=float(grid_size),
        crs=options.get("crs"),
        region_path=options.get("region_path"),
        region_col=options.get("region_col"),
        x_origin=_LON_ORIGIN if options.get("crs") is None else 0.0,
        y_origin=_LAT_ORIGIN if options.get("crs") is None else 0.0,
    )
    data = _prepare_data(
        df,
        lon_col,
        lat_col,
        configuration,
        label_col=label_col,
        warn_singleton_groups=True,
        **options,
    )
    train, test = _split_prepared(
        data, configuration, label_col=label_col, **options
    )
    folds = _assign_folds(
        train,
        n_splits,
        label_col,
        random_state=options.get("random_state", 42),
        regional=configuration["region_path"] is not None,
    )
    train, test = _finish_frames(
        train, test, options.get("keep_grid_id", False)
    )
    train.insert(len(train.columns), options.get("fold_col", "fold"), folds)
    return train, test


def _prepare_grid(
    df: Any, lon_col: str, lat_col: str, configuration: dict, **options: Any
) -> Any:
    label_col = options.get("label_col")
    data, n_labels, n_coords = _filter_rows(
        df, (lon_col, lat_col), label_col, options.get("drop_na_coords", True)
    )
    if n_labels:
        logger.warning(
            "Dropped %s rows with missing labels in %r.", n_labels, label_col
        )
    if label_col is not None and n_labels == len(df):
        raise ValueError(
            f"All rows were removed due to missing labels in {label_col!r}."
        )
    if n_coords and options.get("drop_na_coords", True):
        logger.warning(
            "Dropped %s rows with missing lon/lat coordinates.", n_coords
        )
    return _grid(data, configuration, lon_col, lat_col)


def _prepare_data(
    df: Any, lon_col: str, lat_col: str, configuration: dict, **options: Any
) -> Any:
    data = _prepare_grid(df, lon_col, lat_col, configuration, **options)
    if options.get("warn_singleton_groups", False):
        group_sizes = data[_GROUP_COL].value_counts()
        if (group_sizes == 1).any() and (group_sizes > 1).any():
            logger.warning(
                "One or more spatial groups contain a single sample."
            )
    if configuration["region_path"] is not None:
        grid_region = _assign_regions(
            _build_grid_polygon_table(data, configuration), configuration
        )
        data = data.join(grid_region.set_index(_GROUP_COL), on=_GROUP_COL)
        unmatched = data[_ASSIGNED_REGION_COL].isna()
        if unmatched.any():
            logger.warning(
                "Dropped unmatched spatial grids with no region "
                "assignment: %s grids and %s rows.",
                data.loc[unmatched, _GROUP_COL].nunique(),
                int(unmatched.sum()),
            )
            data = data.loc[~unmatched]
        if data.empty:
            raise ValueError(
                "All rows were removed as unmatched region assignments."
            )
    return data


def _split_prepared(
    data: Any, configuration: dict, **options: Any
) -> tuple[Any, Any]:
    size = options.get("test_size", 0.2)
    test_mask = data[_GROUP_COL].isin(
        _split_pool(
            data,
            size if isinstance(size, int) else float(size),
            options.get("random_state", 42),
            configuration["region_path"] is not None,
        )
    )
    train = data.loc[~test_mask].copy()
    test = data.loc[test_mask].copy()
    distance = options.get("buffer_distance")
    test = _filter_edges(
        test, configuration, None if distance is None else float(distance)
    )
    if train.empty or test.empty:
        raise ValueError(
            "Final train_df and test_df must both contain at least one row; "
            f"got train_df={len(train)} rows and test_df={len(test)} rows."
        )
    if options.get("label_col") is not None:
        _warn_unseen(train, test, options["label_col"])
    return train, test


def _assign_folds(
    data: Any,
    n_splits: int,
    label_col: str,
    *,
    random_state: int = 42,
    regional: bool = False,
) -> pd.Series:
    metadata = _build_fold_grid_metadata(data, label_col, n_splits, regional)
    grid_folds = _fold_groups(metadata, n_splits, random_state, regional)
    _warn_folds(metadata, grid_folds, n_splits)
    return pd.Series(
        data[_GROUP_COL].map(grid_folds).to_numpy(dtype=np.int64),
        index=data.index,
        name=None,
    )


def _finish_frames(
    train: Any, test: Any, keep_grid_id: bool
) -> tuple[Any, Any]:
    if keep_grid_id:
        for frame in (train, test):
            frame[_GRID_ID] = frame[_GROUP_COL]
    return tuple(
        frame.drop(columns=list(_RESERVED), errors="ignore")
        for frame in (train, test)
    )


def _region_context(configuration: dict) -> tuple:
    path = Path(configuration["region_path"]).resolve()
    crs = configuration["crs"]
    target = f"EPSG:{4326 if crs is None else crs}"
    column = configuration["region_col"]
    manifest = _source_manifest(path)
    identity = (str(path), target, column, manifest)
    fingerprint = _fingerprint(identity, manifest)
    cache = Path(REGION_CACHE_DIR) / f"{fingerprint}.parquet"
    regions = None
    try:
        if cache.exists():
            regions = _load_cache(cache, target, column)
    except _READ_CACHE_ERRORS as exc:
        logger.warning(
            "Cannot read region cache %s: %s; read the source.", cache, exc
        )
    if regions is None:
        regions = _read_source(path, target, column)
        _check_source(path, manifest)
        if not _parquet_matches_target(path, target, column):
            try:
                _write_cache(regions, cache, path, manifest)
            except _CACHE_ERRORS as exc:
                logger.warning(
                    "Cannot write region cache %s: %s; use memory.", cache, exc
                )
    _check_source(path, manifest)
    geometry = regions.geometry.to_numpy()
    parts, feature_ids = shapely.get_parts(geometry, return_index=True)
    return (
        fingerprint,
        geometry,
        regions[column].to_numpy(),
        shapely.STRtree(parts),
        feature_ids,
    )


def _assign_regions(table: Any, configuration: dict) -> Any:
    _, geometry, names, tree, feature_ids = _region_context(configuration)
    assignments = _updates(
        table, geometry, names, tree, feature_ids=feature_ids
    )
    matched = [
        (group, *assignments[group])
        for group in table[_GROUP_COL]
        if assignments[group][0] is not None
    ]
    result = pd.DataFrame(
        matched, columns=[_GROUP_COL, _ASSIGNED_REGION_COL, "ties"]
    )
    result = result.loc[result[_ASSIGNED_REGION_COL].notna()].sort_values(
        _GROUP_COL
    )
    ties = result["ties"] > 1
    if ties.any():
        logger.warning(
            "Found largest-area region ties for %s spatial grids; "
            "selected the first region after sorting by %r. "
            "Sample groups: %s.",
            int(ties.sum()),
            configuration["region_col"],
            result.loc[ties, _GROUP_COL].head(5).tolist(),
        )
    return result[[_GROUP_COL, _ASSIGNED_REGION_COL]].reset_index(drop=True)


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
    data = df
    # Separate filters preserve index metadata such as freq.
    if n_labels:
        data = data.loc[~missing_labels]
    if n_coords and drop:
        data = data.loc[~bad_coords.loc[data.index]]
    data = data.copy()
    for col in xy:
        data[col] = pd.to_numeric(data[col], errors="raise")
    return data, n_labels, n_coords


def _grid(data: Any, configuration: dict, lon_col: str, lat_col: str) -> Any:
    if configuration["crs"] is None:
        data[_X] = data[lon_col]
        data[_Y] = data[lat_col]
    else:
        transformer = pyproj.Transformer.from_crs(
            "EPSG:4326", f"EPSG:{configuration['crs']}", always_xy=True
        )
        data[_X], data[_Y] = transformer.transform(
            data[lon_col].to_numpy(), data[lat_col].to_numpy(), errcheck=True
        )
    for column, bin_id, origin, limit in (
        (_X, _XB, configuration["x_origin"], 180),
        (_Y, _YB, configuration["y_origin"], 90),
    ):
        data[bin_id] = np.floor(
            (data[column] - origin) / configuration["grid_size"]
        ).astype(int)
        if configuration["crs"] is None:
            data.loc[np.isclose(data[column], limit), bin_id] = int(
                math.ceil((limit - origin) / configuration["grid_size"]) - 1
            )
    data[_GROUP_COL] = data[_XB].astype(str) + "_" + data[_YB].astype(str)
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


def _build_grid_polygon_table(data: Any, configuration: dict) -> Any:
    table = data[[_GROUP_COL, _XB, _YB]].drop_duplicates()
    for lower, upper, bin_column, origin, limit in (
        (_XMIN, _XMAX, _XB, configuration["x_origin"], 180),
        (_YMIN, _YMAX, _YB, configuration["y_origin"], 90),
    ):
        table[lower] = origin + table[bin_column] * configuration["grid_size"]
        table[upper] = (
            origin + (table[bin_column] + 1) * configuration["grid_size"]
        )
        if configuration["crs"] is None:
            table[[lower, upper]] = table[[lower, upper]].clip(-limit, limit)
    return table[[_GROUP_COL, _XMIN, _YMIN, _XMAX, _YMAX]]


def _source_manifest(path: Path):
    stat = path.stat()
    return [(str(path), stat.st_size, stat.st_mtime_ns)]


def _fingerprint(identity: Any, manifest: Any) -> str:
    digest = hashlib.sha256()
    # GeoParquet-only sources use a dedicated cache format.
    versions = (4, platform.python_version(), gpd.__version__)
    versions += (pyproj.__version__, pyproj.proj_version_str)
    versions += (shapely.__version__, shapely.geos_version_string)
    versions += (pa.__version__,)
    digest.update(json.dumps((identity[:3], versions)).encode())
    for component, _size, _modified in manifest:
        digest.update(json.dumps(component).encode())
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


def _parquet_has_explicit_crs(path: Path) -> bool:
    metadata = json.loads(pq.read_schema(path).metadata[b"geo"])
    return (
        metadata["columns"][metadata["primary_column"]].get("crs") is not None
    )


def _parquet_matches_target(
    path: Path, target: str, column: str | None
) -> bool:
    schema = pq.read_schema(path)
    metadata = json.loads(schema.metadata[b"geo"])
    geometry = metadata["primary_column"]
    return set(schema.names) == {column, geometry} and pyproj.CRS(
        metadata["columns"][geometry]["crs"]
    ) == pyproj.CRS(target)


def _read_source(path: Path, target: str, column: str | None) -> Any:
    """Read GeoParquet boundaries with an explicit source CRS."""
    regions = gpd.read_parquet(path)
    if regions.crs is None or not _parquet_has_explicit_crs(path):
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
    updates = {group: (None, 0) for group in new[_GROUP_COL]}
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
            _GROUP_COL: new[_GROUP_COL].to_numpy()[pairs[positive, 0]],
            _ASSIGNED_REGION_COL: names[pairs[positive, 1]],
            "area": areas[positive],
        }
    )
    scores["ties"] = scores.groupby([_GROUP_COL, "area"])[
        _GROUP_COL
    ].transform("size")
    for row in (
        scores.sort_values(
            [_GROUP_COL, "area", _ASSIGNED_REGION_COL],
            ascending=[True, False, True],
        )
        .drop_duplicates(_GROUP_COL)
        .itertuples(index=False, name=None)
    ):
        updates[row[0]] = (row[1], row[3])
    return updates


def _split_pool(data: Any, size: float, seed: int, regional: bool) -> set[str]:
    rng = np.random.default_rng(seed)
    test_groups: set[str] = set()
    for region, pool in (
        data.groupby(_ASSIGNED_REGION_COL, sort=True)
        if regional
        else [(None, data)]
    ):
        groups = int(pool[_GROUP_COL].nunique())
        n_test_groups = (
            size if isinstance(size, int) else math.ceil(groups * size)
        )
        if groups == 1:
            reason = "a single spatial grid; "
        elif n_test_groups <= 0 and not regional:
            raise ValueError(
                f"Group {region!r} has {groups} "
                "spatial groups; "
                f"test_size={size} would leave an empty split."
            )
        elif n_test_groups >= groups or (regional and n_test_groups <= 0):
            reason = (
                f"{groups} spatial grids; "
                f"test_size={size} would leave an empty split, so "
            )
        else:
            _, test_pos = next(
                GroupShuffleSplit(
                    n_splits=1,
                    test_size=size,
                    random_state=int(rng.integers(0, 2**32 - 1)),
                ).split(pool, groups=pool[_GROUP_COL])
            )
            test_groups.update(pool.iloc[test_pos][_GROUP_COL].unique())
            continue
        logger.warning(
            "%s has %s%s were assigned to test.",
            f"Region {region!r}" if regional else "The global split pool",
            reason,
            "all rows for that region" if regional else "all rows",
        )
        test_groups.update(pool[_GROUP_COL].unique())
    return test_groups


def _build_fold_grid_metadata(
    data: Any, label_col: str, n_splits: int, has_regions: bool
) -> Any:
    columns = (
        [_GROUP_COL, _ASSIGNED_REGION_COL] if has_regions else [_GROUP_COL]
    )
    metadata = (
        data.groupby(columns, sort=True)[label_col]
        .agg(frozenset)
        .rename("labels")
        .reset_index()
    )
    if not has_regions:
        metadata.insert(1, _ASSIGNED_REGION_COL, None)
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
        data.groupby(_ASSIGNED_REGION_COL, sort=True)
        if regions
        else [(None, data)]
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
            _grid_order(pool, rng), [_GROUP_COL, "labels"]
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
    class_counts = Counter(chain.from_iterable(metadata["labels"]))
    all_labels = set(class_counts)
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
    for group, labels in metadata[[_GROUP_COL, "labels"]].itertuples(
        index=False, name=None
    ):
        labels_by_fold[folds[group]].update(labels)
    missing = {}
    for fold, labels in enumerate(labels_by_fold):
        absent = all_labels.difference(labels)
        if absent:
            missing[fold] = sorted(absent, key=str)
    if missing:
        logger.warning(
            "Some spatial folds do not contain every class: %s.", missing
        )


def _filter_edges(
    test: Any, configuration: dict, buffer_distance: float | None
) -> Any:
    if buffer_distance is None:
        return test
    if buffer_distance >= configuration["grid_size"] / 2:
        logger.warning(
            "buffer_distance is greater than or equal to half the grid size; "
            "test-set edge filtering may remove all test rows."
        )
    left = configuration["x_origin"] + test[_XB] * configuration["grid_size"]
    bottom = configuration["y_origin"] + test[_YB] * configuration["grid_size"]
    xy = test[[_X, _Y]]
    lo = pd.DataFrame({_X: left, _Y: bottom})
    distances = pd.concat(
        [xy - lo, lo + configuration["grid_size"] - xy], axis=1
    ).min(axis=1)
    edge_mask = distances < buffer_distance
    dropped = int(edge_mask.sum())
    if dropped:
        logger.warning(
            "Dropped %s test rows within buffer_distance of test grid edges.",
            dropped,
        )
    return test.loc[~edge_mask].copy()
