"""Filter grid edges before splitting samples and assigning folds."""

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
from typing import TYPE_CHECKING

import geopandas
from joblib import cpu_count
import numpy as np
import pandas as pd
import pyarrow as pa
from pyarrow import ArrowException
import pyarrow.parquet as pq
import pyproj
import shapely
from sklearn.model_selection import GroupShuffleSplit

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)
_CACHE_ERRORS = (
    OSError,
    ValueError,
    TypeError,
    AttributeError,
    ArrowException,
)
_READ_CACHE_ERRORS = (
    *_CACHE_ERRORS,
    pyproj.exceptions.CRSError,
    shapely.errors.GEOSException,
)
_WGS84 = pyproj.CRS.from_epsg(4326)

# 项目缓存根目录。未设置或为空时使用模块自身的默认缓存目录。
_CACHE_ROOT = os.getenv("MAPPING_CACHE_ROOT")
REGION_CACHE_DIR = (
    Path(_CACHE_ROOT).expanduser().resolve() / ".cache-spatial-split"
    if _CACHE_ROOT
    else Path(__file__).resolve().parent / ".cache-spatial-split"
)

# -1 使用全部可用逻辑 CPU。正整数指定并行度。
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
    df: pd.DataFrame,
    lon_col: str,
    lat_col: str,
    *,
    grid_size: float,
    label_col: str,
    n_splits: int = 10,
    crs: int | str | None = None,
    region_path: str | Path | None = None,
    region_col: str | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    keep_grid_id: bool = False,
    drop_na_coords: bool = True,
    buffer_distance: float | None = None,
    fold_col: str = "fold",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split samples and append int64 training fold assignments.

    Prepare coordinates and grids, filter all grid edges, then assign
    regions, select test grids and assign folds to retained training
    rows. Split and fold selection each seed their random generator
    with random_state.

    Region geometry caches follow MAPPING_CACHE_ROOT. Intersection
    parallelism follows MAPPING_NUM_CPUS.

    Args:
        df: Sample table with a unique index and numeric coordinates.
        lon_col: Longitude column in degrees.
        lat_col: Latitude column in degrees.
        grid_size: Grid edge length in degrees or projected units.
        label_col: Label column used to balance training folds.
        n_splits: Number of spatial folds in the training subset.
        crs: EPSG number, numeric string, or CRS text for projection.
            None selects the geographic grid in degrees.
        region_path: GeoParquet boundary file for regional splitting.
        region_col: Boundary attribute that identifies each region.
        test_size: Integer test grid count or fractional share per pool.
        random_state: Seed for selecting test grids and assigning folds.
        keep_grid_id: Whether to write computed grid IDs to grid_id.
        drop_na_coords: Whether to drop rows with missing coordinates.
        buffer_distance: Inward setback from grid edges in grid units.
            Points exactly at that distance are kept. None disables it.
        fold_col: Name of the appended training fold column.

    Returns:
        Training and test tables retaining indices and column types.
        Training has a final int64 fold_col column numbered from zero.
        Input columns must differ from generated internal column names.
    """
    data = _prepare_data(
        df,
        lon_col,
        lat_col,
        grid_size=float(grid_size),
        label_col=label_col,
        crs=crs,
        region_path=region_path,
        region_col=region_col,
        drop_na_coords=drop_na_coords,
        buffer_distance=buffer_distance,
        warn_singleton_groups=True,
    )
    train, test = _split_prepared(
        data,
        test_size=test_size,
        random_state=random_state,
        regional=region_path is not None,
        label_col=label_col,
    )
    folds = _assign_folds(
        train,
        n_splits,
        label_col,
        random_state=random_state,
        regional=region_path is not None,
    )
    train, test = _finish_frames(train, test, keep_grid_id)
    train.insert(len(train.columns), fold_col, folds)
    return train, test


def _prepare_grid(
    df: pd.DataFrame,
    lon_col: str,
    lat_col: str,
    *,
    grid_size: float,
    crs: pyproj.CRS | None = None,
    label_col: str | None = None,
    drop_na_coords: bool = True,
) -> pd.DataFrame:
    data, n_labels, n_coords = _filter_rows(
        df, (lon_col, lat_col), label_col, drop_na_coords
    )
    if n_labels:
        logger.warning(
            "Dropped %s rows with missing labels in %r.", n_labels, label_col
        )
    if label_col is not None and n_labels == len(df):
        message = (
            f"All rows were removed due to missing labels in {label_col!r}."
        )
        raise ValueError(message)
    if n_coords and drop_na_coords:
        logger.warning(
            "Dropped %s rows with missing lon/lat coordinates.", n_coords
        )
    return _grid(data, lon_col, lat_col, grid_size=grid_size, crs=crs)


def _prepare_data(
    df: pd.DataFrame,
    lon_col: str,
    lat_col: str,
    *,
    grid_size: float,
    label_col: str | None = None,
    crs: int | str | None = None,
    region_path: str | Path | None = None,
    region_col: str | None = None,
    drop_na_coords: bool = True,
    buffer_distance: float | None = None,
    warn_singleton_groups: bool = False,
) -> pd.DataFrame:
    grid_crs = pyproj.CRS.from_user_input(crs) if crs is not None else None
    data = _prepare_grid(
        df,
        lon_col,
        lat_col,
        grid_size=grid_size,
        crs=grid_crs,
        label_col=label_col,
        drop_na_coords=drop_na_coords,
    )
    data = _filter_edges(
        data,
        grid_size=grid_size,
        crs=grid_crs,
        buffer_distance=(
            None if buffer_distance is None else float(buffer_distance)
        ),
    )
    if warn_singleton_groups:
        _warn_singleton_groups(data)
    if region_path is not None:
        grid_region = _assign_regions(
            _build_grid_polygon_table(data, grid_size=grid_size, crs=grid_crs),
            region_path=region_path,
            crs=grid_crs,
            region_col=region_col,
        )
        data = _join_regions(data, grid_region.set_index(_GROUP_COL))
    return data


def _warn_singleton_groups(data: pd.DataFrame) -> None:
    group_sizes = data[_GROUP_COL].value_counts()
    if (group_sizes == 1).any() and (group_sizes > 1).any():
        logger.warning("One or more spatial groups contain a single sample.")


def _join_regions(data: pd.DataFrame, regions: pd.DataFrame) -> pd.DataFrame:
    unmatched = ~data[_GROUP_COL].isin(regions.index)
    if unmatched.any():
        logger.warning(
            "Dropped unmatched spatial grids with no region "
            "assignment: %s grids and %s rows.",
            data.loc[unmatched, _GROUP_COL].nunique(),
            int(unmatched.sum()),
        )
        data = data.loc[~unmatched]
    if data.empty:
        message = "All rows were removed as unmatched region assignments."
        raise ValueError(message)
    return data.join(regions, on=_GROUP_COL)


def _split_prepared(
    data: pd.DataFrame,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
    regional: bool = False,
    label_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    test_mask = data[_GROUP_COL].isin(
        _split_pool(
            data,
            test_size if isinstance(test_size, int) else float(test_size),
            random_state,
            regional,
        )
    )
    train = data.loc[~test_mask].copy()
    test = data.loc[test_mask].copy()
    if train.empty or test.empty:
        message = (
            "Final train_df and test_df must both contain at least one row; "
            f"got train_df={len(train)} rows and test_df={len(test)} rows."
        )
        raise ValueError(message)
    if label_col is not None:
        _warn_unseen(train, test, label_col)
    return train, test


def _assign_folds(
    data: pd.DataFrame,
    n_splits: int,
    label_col: str,
    *,
    random_state: int = 42,
    regional: bool = False,
) -> pd.Series[int]:
    metadata = _build_fold_grid_metadata(data, label_col, n_splits, regional)
    grid_folds = _fold_groups(metadata, n_splits, random_state, regional)
    _warn_folds(metadata, grid_folds, n_splits)
    return pd.Series(
        data[_GROUP_COL].map(grid_folds).to_numpy(dtype=np.int64),
        index=data.index,
        name=None,
    )


def _finish_frames(
    train: pd.DataFrame, test: pd.DataFrame, keep_grid_id: bool
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if keep_grid_id:
        for frame in (train, test):
            frame[_GRID_ID] = frame[_GROUP_COL]
    reserved = list(_RESERVED)
    return (
        train.drop(columns=reserved, errors="ignore"),
        test.drop(columns=reserved, errors="ignore"),
    )


def _region_frame(
    region_path: str | Path,
    *,
    crs: pyproj.CRS | None = None,
    region_col: str | None = None,
) -> geopandas.GeoDataFrame:
    path = Path(region_path).resolve()
    target = _WGS84 if crs is None else crs
    manifest = _source_manifest(path)
    fingerprint = _fingerprint(path, target, region_col)
    cache = Path(REGION_CACHE_DIR) / f"{fingerprint}.parquet"
    regions = _read_cached_regions(cache, target, region_col)
    if regions is None:
        regions = _read_source(path, target, region_col)
        _check_source(path, manifest)
        if not _parquet_matches_target(path, target, region_col):
            _publish_regions(regions, cache, path, manifest)
    _check_source(path, manifest)
    return regions


def _read_cached_regions(
    cache: Path, target: pyproj.CRS, column: str | None
) -> geopandas.GeoDataFrame | None:
    try:
        if cache.exists():
            return _load_cache(cache, target, column)
    except _READ_CACHE_ERRORS as exc:
        logger.warning(
            "Cannot read region cache %s: %s; read the source.", cache, exc
        )
    return None


def _publish_regions(
    frame: geopandas.GeoDataFrame,
    cache: Path,
    path: Path,
    manifest: tuple[int, int],
) -> None:
    try:
        _write_cache(frame, cache, path, manifest)
    except _CACHE_ERRORS as exc:
        logger.warning(
            "Cannot write region cache %s: %s; use memory.", cache, exc
        )


def _assign_regions(
    table: pd.DataFrame,
    *,
    region_path: str | Path,
    crs: pyproj.CRS | None = None,
    region_col: str | None = None,
) -> pd.DataFrame:
    regions = _region_frame(region_path, crs=crs, region_col=region_col)
    scores = _region_scores(table, regions, region_col)
    scores["ties"] = scores.groupby([_GROUP_COL, "area"])[
        _GROUP_COL
    ].transform("size")
    result = scores.sort_values(
        [_GROUP_COL, "area", _ASSIGNED_REGION_COL],
        ascending=[True, False, True],
    ).drop_duplicates(_GROUP_COL)
    result = result.loc[result[_ASSIGNED_REGION_COL].notna()]
    ties = result["ties"] > 1
    if ties.any():
        logger.warning(
            "Found largest-area region ties for %s spatial grids; "
            "selected the first region after sorting by %r. "
            "Sample groups: %s.",
            int(ties.sum()),
            region_col,
            result.loc[ties, _GROUP_COL].head(5).tolist(),
        )
    return result[[_GROUP_COL, _ASSIGNED_REGION_COL]].reset_index(drop=True)


def _filter_rows(
    df: pd.DataFrame, xy: tuple[str, str], label: str | None, drop: bool
) -> tuple[pd.DataFrame, int, int]:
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


def _grid(
    data: pd.DataFrame,
    lon_col: str,
    lat_col: str,
    *,
    grid_size: float,
    crs: pyproj.CRS | None = None,
) -> pd.DataFrame:
    if crs is None:
        data[_X] = data[lon_col]
        data[_Y] = data[lat_col]
    else:
        transformer = pyproj.Transformer.from_crs(_WGS84, crs, always_xy=True)
        data[_X], data[_Y] = transformer.transform(
            data[lon_col].to_numpy(), data[lat_col].to_numpy(), errcheck=True
        )
    for column, bin_id, origin, limit in (
        (_X, _XB, _LON_ORIGIN if crs is None else 0.0, 180),
        (_Y, _YB, _LAT_ORIGIN if crs is None else 0.0, 90),
    ):
        data[bin_id] = np.floor((data[column] - origin) / grid_size).astype(
            int
        )
        if crs is None:
            last_bin = math.ceil((limit - origin) / grid_size) - 1
            rounded_past_limit = (data[column] <= limit) & (
                data[bin_id] > last_bin
            )
            data.loc[rounded_past_limit, bin_id] = last_bin
    data[_GROUP_COL] = data[_XB].astype(str) + "_" + data[_YB].astype(str)
    return data


def _warn_unseen(train: pd.DataFrame, test: pd.DataFrame, label: str) -> None:
    labels = [set(frame[label].dropna().unique()) for frame in (train, test)]
    unseen = sorted(labels[1] - labels[0], key=str)
    if unseen:
        logger.warning(
            "test labels contain values absent from train labels: "
            "%s labels; sample labels: %s.",
            len(unseen),
            unseen[:5],
        )


def _build_grid_polygon_table(
    data: pd.DataFrame, *, grid_size: float, crs: pyproj.CRS | None = None
) -> pd.DataFrame:
    table = data[[_GROUP_COL, _XB, _YB]].drop_duplicates()
    for lower, upper, bin_column, origin, limit in (
        (_XMIN, _XMAX, _XB, _LON_ORIGIN if crs is None else 0.0, 180),
        (_YMIN, _YMAX, _YB, _LAT_ORIGIN if crs is None else 0.0, 90),
    ):
        table[lower], table[upper] = _axis_bounds(
            table[bin_column],
            grid_size,
            origin,
            limit if crs is None else None,
        )
    return table[[_GROUP_COL, _XMIN, _YMIN, _XMAX, _YMAX]]


def _axis_bounds(
    bins: pd.Series[int], size: float, origin: float, limit: int | None
) -> tuple[pd.Series[float], pd.Series[float]]:
    lower = origin + bins * size
    upper = origin + (bins + 1) * size
    if limit is not None:
        lower = lower.clip(-limit, limit)
        upper = upper.clip(-limit, limit)
    return lower, upper


def _source_manifest(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def _fingerprint(path: Path, target: pyproj.CRS, column: str | None) -> str:
    digest = hashlib.sha256()
    # GeoParquet-only sources use a dedicated cache format.
    versions = (
        5,
        platform.python_version(),
        geopandas.__version__,
        pyproj.__version__,
        pyproj.proj_version_str,
        shapely.__version__,
        shapely.geos_version_string,
        pa.__version__,
    )
    identity = (str(path), target.to_string(), column)
    digest.update(json.dumps((identity, versions)).encode())
    digest.update(json.dumps(str(path)).encode())
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_cache(
    cache: Path, target: pyproj.CRS, column: str | None
) -> geopandas.GeoDataFrame:
    regions = geopandas.read_parquet(cache)
    if column not in regions.columns or regions.crs != target:
        message = "Invalid boundary cache columns or CRS."
        raise ValueError(message)
    if not np.isfinite(shapely.get_coordinates(regions.geometry)).all():
        message = "Region cache contains non-finite coordinates."
        raise ValueError(message)
    return regions


def _parquet_has_explicit_crs(path: Path) -> bool:
    metadata = json.loads(pq.read_schema(path).metadata[b"geo"])
    return (
        metadata["columns"][metadata["primary_column"]].get("crs") is not None
    )


def _parquet_matches_target(
    path: Path, target: pyproj.CRS, column: str | None
) -> bool:
    schema = pq.read_schema(path)
    metadata = json.loads(schema.metadata[b"geo"])
    geometry = metadata["primary_column"]
    return (
        set(schema.names) == {column, geometry}
        and pyproj.CRS(metadata["columns"][geometry]["crs"]) == target
    )


def _nullable_integer_dtype(arrow_type: pa.DataType) -> pd.ArrowDtype | None:
    return (
        pd.ArrowDtype(arrow_type) if pa.types.is_integer(arrow_type) else None
    )


def _read_source(
    path: Path, target: pyproj.CRS, column: str | None
) -> geopandas.GeoDataFrame:
    """Read GeoParquet boundaries with an explicit source CRS."""
    regions = geopandas.read_parquet(
        path, to_pandas_kwargs={"types_mapper": _nullable_integer_dtype}
    )
    if regions.crs is None or not _parquet_has_explicit_crs(path):
        message = "Region file must define an explicit CRS."
        raise ValueError(message)
    regions = regions.loc[
        regions[column].notna(), [column, regions.geometry.name]
    ].to_crs(target)
    if not np.isfinite(shapely.get_coordinates(regions.geometry)).all():
        message = "Region projection produced non-finite coordinates."
        raise ValueError(message)
    return regions


def _check_source(path: Path, manifest: tuple[int, int]) -> None:
    if _source_manifest(path) != manifest:
        message = "Region source changed during cache construction."
        raise RuntimeError(message)


def _write_cache(
    frame: geopandas.GeoDataFrame,
    cache: Path,
    path: Path,
    manifest: tuple[int, int],
) -> None:
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="spatial-cache-", dir=cache.parent
    ) as task_dir:
        temporary = Path(task_dir) / cache.name
        frame.to_parquet(temporary, index=False)
        _check_source(path, manifest)
        temporary.replace(cache)


def _areas(
    grids: NDArray[np.object_],
    geometry: NDArray[np.object_],
    pairs: NDArray[np.intp],
) -> NDArray[np.float64]:
    def intersect(indices: NDArray[np.intp]) -> NDArray[np.float64]:
        overlap = shapely.intersection(
            grids[pairs[indices, 0]], geometry[pairs[indices, 1]]
        )
        areas: NDArray[np.float64] = shapely.area(overlap)
        return areas

    indices = np.arange(len(pairs))
    if INTERSECTION_WORKERS == 1:
        return intersect(indices)
    with ThreadPoolExecutor(max_workers=INTERSECTION_WORKERS) as pool:
        chunks = np.array_split(indices, INTERSECTION_WORKERS)
        return np.concatenate(list(pool.map(intersect, chunks)))


def _region_scores(
    table: pd.DataFrame,
    regions: geopandas.GeoDataFrame,
    region_col: str | None,
) -> pd.DataFrame:
    geometry = regions.geometry.to_numpy()
    parts, feature_ids = shapely.get_parts(geometry, return_index=True)
    grids = shapely.box(*table[[_XMIN, _YMIN, _XMAX, _YMAX]].to_numpy().T)
    hits = shapely.STRtree(parts).query(grids, predicate="intersects")
    # Query parts for candidates, then compare the full source features.
    pairs = np.unique(np.column_stack((hits[0], feature_ids[hits[1]])), axis=0)
    if not len(pairs):
        return pd.DataFrame(columns=[_GROUP_COL, _ASSIGNED_REGION_COL, "area"])
    areas = _areas(grids, geometry, pairs)
    positive = areas > 0
    return pd.DataFrame(
        {
            _GROUP_COL: table[_GROUP_COL].to_numpy()[pairs[positive, 0]],
            _ASSIGNED_REGION_COL: regions[region_col].to_numpy()[
                pairs[positive, 1]
            ],
            "area": areas[positive],
        }
    )


def _split_pool(
    data: pd.DataFrame, size: float, seed: int, regional: bool
) -> set[str]:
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
            message = (
                f"Group {region!r} has {groups} "
                "spatial groups; "
                f"test_size={size} would leave an empty split."
            )
            raise ValueError(message)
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
    data: pd.DataFrame, label_col: str, n_splits: int, has_regions: bool
) -> pd.DataFrame:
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
        message = "No spatial grids remain after filtering."
        raise ValueError(message)
    if len(metadata) < n_splits:
        message = (
            f"Found {len(metadata)} spatial grids, "
            f"fewer than n_splits={n_splits}."
        )
        raise ValueError(message)
    return metadata


def _fold_groups(
    data: pd.DataFrame, n: int, seed: int, regions: bool
) -> dict[str, int]:
    rng = np.random.default_rng(seed)
    coverage: list[set[object]] = [set() for _ in range(n)]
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
                np.lexsort((rng.permutation(n), np.asarray(counts)))[
                    : len(pool) % n
                ]
            ] += 1
        for group, labels in pool.loc[
            _grid_order(pool, rng), [_GROUP_COL, "labels"]
        ].itertuples(index=False, name=None):
            fold = _choose_fold(labels, coverage, counts, remaining, rng)
            assignments[group] = fold
            remaining[fold] -= 1
            counts[fold] += 1
            coverage[fold].update(labels)
    return assignments


def _choose_fold(
    labels: frozenset[object],
    coverage: list[set[object]],
    counts: list[int],
    remaining: NDArray[np.int_],
    rng: np.random.Generator,
) -> int:
    eligible = np.flatnonzero(remaining)
    if not len(eligible):
        message = "Internal fold assignment error: no eligible folds."
        raise RuntimeError(message)
    return int(
        min(
            zip(eligible, rng.permutation(len(eligible)), strict=True),
            key=lambda item: (
                -len(labels.difference(coverage[item[0]])),
                counts[item[0]],
                int(item[1]),
            ),
        )[0]
    )


def _grid_order(pool: pd.DataFrame, rng: np.random.Generator) -> list[int]:
    label_sets: list[frozenset[object]] = pool["labels"].to_list()
    class_counts = Counter(chain.from_iterable(label_sets))
    indices: list[int] = pool.index.tolist()
    row_labels = dict(zip(indices, label_sets, strict=True))
    ranks = dict(zip(indices, rng.permutation(len(pool)), strict=True))

    def sort_key(row_index: int) -> tuple[int, int, int]:
        labels = row_labels[row_index]
        rarest_count = min(
            (class_counts[label] for label in labels), default=0
        )
        return (rarest_count, -len(labels), int(ranks[row_index]))

    return sorted(indices, key=sort_key)


def _warn_folds(metadata: pd.DataFrame, folds: dict[str, int], n: int) -> None:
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
    labels_by_fold: list[set[object]] = [set() for _ in range(n)]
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
    data: pd.DataFrame,
    *,
    grid_size: float,
    crs: pyproj.CRS | None = None,
    buffer_distance: float | None = None,
) -> pd.DataFrame:
    if buffer_distance is None:
        return data
    if buffer_distance >= grid_size / 2:
        logger.warning(
            "buffer_distance is greater than or equal to half the grid size; "
            "grid-edge filtering may remove all rows."
        )
    left, right = _axis_bounds(
        data[_XB],
        grid_size,
        _LON_ORIGIN if crs is None else 0.0,
        180 if crs is None else None,
    )
    bottom, top = _axis_bounds(
        data[_YB],
        grid_size,
        _LAT_ORIGIN if crs is None else 0.0,
        90 if crs is None else None,
    )
    xy = data[[_X, _Y]]
    lo = pd.DataFrame({_X: left, _Y: bottom})
    hi = pd.DataFrame({_X: right, _Y: top})
    distances = pd.concat([xy - lo, hi - xy], axis=1).min(axis=1)
    edge_mask = distances < buffer_distance
    dropped = int(edge_mask.sum())
    if dropped:
        logger.warning(
            "Dropped %s rows within buffer_distance of grid edges.",
            dropped,
        )
        if dropped == len(data):
            message = "All rows were removed by grid-edge buffer filtering."
            raise ValueError(message)
    return data.loc[~edge_mask].copy()
