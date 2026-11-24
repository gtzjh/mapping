"""Check region geometry, cache lifetime, and cache failure behavior."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import errno
from functools import partial
from importlib import import_module
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import NoReturn, TYPE_CHECKING

import geopandas
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyproj import CRS
from pyproj.exceptions import CRSError
import pytest
import shapely
from test_spatialsplit import folds_with
from test_spatialsplit import grid_ids_with
from test_spatialsplit import prepare_with
from test_spatialsplit import settings
from test_spatialsplit import split_by_region
from test_spatialsplit import split_with

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType

    from shapely.geometry.base import BaseGeometry
    from test_spatialsplit import SplitSettings
    from utils import spatialsplit as spatial
else:
    spatial = import_module("model0.utils.spatialsplit")

_build_grid_polygon_table: partial[pd.DataFrame] = partial(
    vars(spatial)["_build_grid_polygon_table"]
)
GROUP_COL = "_spatialsplit_group"
REGION_COL = "_spatialsplit_region"
X_BIN_COL = "_spatialsplit_x_bin"
Y_BIN_COL = "_spatialsplit_y_bin"
GRID_MIN_X_COL = "_spatialsplit_grid_min_x"
GRID_MIN_Y_COL = "_spatialsplit_grid_min_y"
GRID_MAX_X_COL = "_spatialsplit_grid_max_x"
GRID_MAX_Y_COL = "_spatialsplit_grid_max_y"


@pytest.fixture(autouse=True, name="cache_dir")
def _cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "cache"
    monkeypatch.setattr(spatial, "REGION_CACHE_DIR", path)
    return path


def source(
    tmp_path: Path,
    geometry: Sequence[BaseGeometry | None] | None = None,
    names: Sequence[str | int | None] | None = None,
) -> Path:
    """Write a GeoParquet source with an extra field for caching."""
    if geometry is None:
        geometry = [shapely.box(0, 0, 3, 1)]
    if names is None:
        names = ["A"] * len(geometry)
    path = tmp_path / "regions.parquet"
    values = pa.array(np.asarray(names, dtype=object))
    # The extra field exercises selected-column cache publication.
    geopandas.GeoDataFrame(
        {
            "region": pd.Series(values, dtype=pd.ArrowDtype(values.type)),
            "unused": ["source attribute"] * len(geometry),
        },
        geometry=geometry,
        crs=4326,
    ).to_parquet(path, index=False)
    return path


def assign(
    splitter: SplitSettings, xs: Sequence[float] = (0.2,)
) -> pd.DataFrame:
    """Return grid and region assignments for the given longitudes."""
    data = pd.DataFrame({"lon": xs, "lat": [0.2] * len(xs)})
    return assign_data(splitter, data)


def assign_data(splitter: SplitSettings, data: pd.DataFrame) -> pd.DataFrame:
    """Read unique region choices for a test table."""
    prepared = prepare_with(splitter, data, "lon", "lat")
    return (
        prepared[[GROUP_COL, REGION_COL]]
        .drop_duplicates()
        .sort_values(GROUP_COL)
        .reset_index(drop=True)
    )


@pytest.mark.parametrize(
    "case",
    [
        (
            [
                shapely.MultiPolygon(
                    [shapely.box(0, 0, 0.25, 1), shapely.box(0.75, 0, 1, 1)]
                ),
                shapely.box(0.3, 0, 0.7, 1),
            ],
            ["A", "B"],
            "A",
            False,
        ),
        (
            [
                shapely.box(0, 0, 0.3, 1),
                shapely.box(0.7, 0, 1, 1),
                shapely.box(0.25, 0, 0.75, 1),
            ],
            ["A", "A", "B"],
            "B",
            False,
        ),
        (
            [shapely.box(0, 0, 0.5, 1), shapely.box(0.5, 0, 1, 1)],
            ["B", "A"],
            "A",
            True,
        ),
        (
            [None, shapely.Polygon(), shapely.box(0, 0, 1, 1)],
            ["N", "E", "A"],
            "A",
            False,
        ),
        (
            [
                shapely.GeometryCollection(
                    [shapely.GeometryCollection([shapely.box(0, 0, 1, 1)])]
                )
            ],
            ["A"],
            "A",
            False,
        ),
        (
            [
                shapely.Polygon(
                    [(-1, -1), (2, -1), (2, 2), (-1, 2)],
                    holes=[[(0, 0), (0, 1), (1, 1), (1, 0)]],
                ),
                shapely.box(0, 0, 1, 1),
            ],
            ["B", "A"],
            "A",
            False,
        ),
    ],
)
def test_full_feature_area(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: tuple[list[BaseGeometry | None], list[str], str, bool],
) -> None:
    """Exercise multipart, tied, empty, nested and holed features."""
    geometry, names, expected, tie = case
    monkeypatch.setattr(spatial, "INTERSECTION_WORKERS", 1)
    splitter = settings(
        1, region_path=source(tmp_path, geometry, names), region_col="region"
    )
    result = assign(splitter)
    np.testing.assert_equal(result[REGION_COL].tolist(), [expected])
    np.testing.assert_equal("largest-area region ties" in caplog.text, tie)
    if tie:
        caplog.clear()
        result = assign(splitter)
        np.testing.assert_equal(result[REGION_COL].tolist(), [expected])
        np.testing.assert_equal(
            bool("largest-area region ties" in caplog.text), True
        )


@pytest.mark.parametrize("workers", [4, 8])
def test_parallel_intersection_preserves_region_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    """Pick the same largest-overlap region across worker counts."""
    geometry = [
        shapely.box(0, 0, 0.2, 1),
        shapely.box(0.1, 0, 0.4, 1),
        shapely.box(0.2, 0, 0.6, 1),
        shapely.box(0.3, 0, 0.8, 1),
    ]
    monkeypatch.setattr(spatial, "INTERSECTION_WORKERS", workers)
    splitter = settings(
        1,
        region_path=source(tmp_path, geometry, ["A", "B", "C", "D"]),
        region_col="region",
    )
    np.testing.assert_equal(assign(splitter)[REGION_COL].tolist(), ["D"])


def test_disk_hits_across_independent_calls(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read warm cache calls without reopening the source."""
    path = source(tmp_path)
    first = settings(1, region_path=path, region_col="region")
    expected = assign(first)
    np.testing.assert_equal(len(list(cache_dir.glob("*.parquet"))), 1)

    def fail(_path: Path, _target: CRS, _column: str | None) -> NoReturn:
        pytest.fail("Source read repeated")

    monkeypatch.setattr(spatial, "_read_source", fail)
    second = settings(1, region_path=path, region_col="region")
    pd.testing.assert_frame_equal(assign(second), expected)
    pd.testing.assert_frame_equal(assign(first), expected)
    pd.testing.assert_frame_equal(assign(second), expected)


def test_source_change_invalidates_cache(
    tmp_path: Path, cache_dir: Path
) -> None:
    """Detect edits that leave the source file size unchanged."""
    path = source(tmp_path)
    splitter = settings(1, region_path=path, region_col="region")
    assign(splitter)
    old = path.stat()
    table = pq.read_table(path)
    column = table.schema.get_field_index("region")
    table = table.set_column(
        column,
        table.schema.field(column),
        pa.array(["B"], type=table.schema.field(column).type),
    )
    pq.write_table(table, path)
    np.testing.assert_equal(path.stat().st_size, old.st_size)
    np.testing.assert_equal(assign(splitter)[REGION_COL].tolist(), ["B"])
    np.testing.assert_equal(len(list(cache_dir.glob("*.parquet"))), 2)


@pytest.mark.parametrize("failure", ["corrupt", "read"])
def test_cache_failure_returns_source_result(
    tmp_path: Path,
    cache_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    *,
    failure: str,
) -> None:
    """Recover the region result after corruption or read denial."""
    path = source(tmp_path)
    expected = assign(settings(1, region_path=path, region_col="region"))

    def fail(_cache: Path, _target: CRS, _column: str | None) -> NoReturn:
        message = "test cache denied"
        raise PermissionError(message)

    if failure == "corrupt":
        next(cache_dir.glob("*.parquet")).write_bytes(b"broken")
    else:
        monkeypatch.setattr(spatial, "_load_cache", fail)
    actual = assign(settings(1, region_path=path, region_col="region"))
    pd.testing.assert_frame_equal(actual, expected)
    np.testing.assert_equal(bool("cache" in caplog.text.lower()), True)


def test_concurrent_publish(tmp_path: Path, cache_dir: Path) -> None:
    """Read a complete shared cache after two writers finish."""
    path = source(tmp_path)

    def run(_: int) -> pd.DataFrame:
        return assign(settings(1, region_path=path, region_col="region"))

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(run, range(2)))
    pd.testing.assert_frame_equal(results[0], results[1])
    np.testing.assert_equal(
        len(geopandas.read_parquet(next(cache_dir.glob("*.parquet")))), 1
    )


def test_source_change_during_build_is_visible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache_dir: Path
) -> None:
    """Reject a source that changes during projection."""
    path = source(tmp_path)
    original = geopandas.read_parquet

    def change(
        source_path: Path, *, to_pandas_kwargs: dict[str, object] | None = None
    ) -> geopandas.GeoDataFrame:
        result = original(source_path, to_pandas_kwargs=to_pandas_kwargs)
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
        return result

    monkeypatch.setattr(geopandas, "read_parquet", change)
    with pytest.raises(RuntimeError, match="changed"):
        assign(settings(1, region_path=path, region_col="region"))
    np.testing.assert_equal(bool(not list(cache_dir.glob("*.parquet"))), True)


@pytest.mark.parametrize(
    "edge", [shapely.box(1, 0, 2, 1), shapely.box(1, 1, 2, 2)]
)
def test_zero_area_contact_stays_unmatched(
    tmp_path: Path, edge: BaseGeometry
) -> None:
    """Treat grid-edge and grid-corner contact as no area overlap."""
    splitter = settings(
        1, region_path=source(tmp_path, [edge]), region_col="region"
    )
    for _ in range(2):
        with pytest.raises(ValueError, match="unmatched"):
            assign(splitter)


def test_numeric_regions_keep_sort_order_and_type(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Use numeric ordering to resolve equally overlapping regions."""
    path = source(tmp_path, [shapely.box(0, 0, 1, 1)] * 2, [10, 2])
    splitter = settings(1, region_path=path, region_col="region")
    result = assign(splitter, (0.2, 8.2))
    np.testing.assert_equal(result[REGION_COL].tolist(), [2])
    np.testing.assert_equal(
        bool("largest-area region ties" in caplog.text), True
    )


def test_region_aware_public_methods_preserve_rows_and_types(
    tmp_path: Path,
) -> None:
    """Keep input columns and row order through region assignment."""
    path = source(
        tmp_path,
        [shapely.box(0, 0, 2, 1), shapely.box(2, 0, 4, 1)],
        ["west", "east"],
    )
    data = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 2.2, 3.2, 8.2],
            "lat": [0.2] * 5,
            "label": ["a", "b", "a", "b", "a"],
            "feature": pd.array([1, None, 3, 4, 5], dtype="Int64"),
        },
        index=pd.Index([10, 20, 30, 40, 50], name="sample_id"),
    )
    splitter = settings(1, region_path=path, region_col="region")

    grid_ids = grid_ids_with(splitter, data, "lon", "lat")
    train, test = split_with(
        splitter, data, "lon", "lat", test_size=1, label_col="label"
    )
    folds = folds_with(splitter, train, "lon", "lat", 2, "label")

    np.testing.assert_equal(grid_ids.index.tolist(), [10, 20, 30, 40])
    np.testing.assert_equal(
        set(train.index) | set(test.index), {10, 20, 30, 40}
    )
    np.testing.assert_equal(len(train.loc[train["lon"] < 2]), 1)
    np.testing.assert_equal(len(train.loc[train["lon"] >= 2]), 1)
    np.testing.assert_equal(len(test.loc[test["lon"] < 2]), 1)
    np.testing.assert_equal(len(test.loc[test["lon"] >= 2]), 1)
    for frame in (train, test):
        pd.testing.assert_frame_equal(
            frame, data.loc[frame.index], check_exact=True
        )
    pd.testing.assert_index_equal(folds.index, train.index, exact=True)


def _module_file(module: ModuleType) -> Path:
    path = module.__file__
    if path is None:
        pytest.fail("Cannot locate the spatialsplit source")
    return Path(path)


def test_no_duckdb_in_production() -> None:
    """Keep the geospatial test reference out of production."""
    np.testing.assert_equal(
        bool(
            "duckdb"
            not in _module_file(spatial).read_text(encoding="utf-8").lower()
        ),
        True,
    )


def test_nonfinite_projection_does_not_publish(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject non-finite projected values before publication."""
    path = source(tmp_path)

    def invalid_projection(
        _frame: geopandas.GeoDataFrame, _crs: CRS
    ) -> geopandas.GeoDataFrame:
        return geopandas.GeoDataFrame(
            {"region": ["A"]},
            geometry=[shapely.Point(float("inf"), 0)],
            crs=4326,
        )

    monkeypatch.setattr(geopandas.GeoDataFrame, "to_crs", invalid_projection)
    with pytest.raises(ValueError, match="non-finite"):
        assign(settings(1, region_path=path, region_col="region"))
    np.testing.assert_equal(bool(not list(cache_dir.glob("*.parquet"))), True)


def test_invalid_cache_geometry_rebuilds(
    tmp_path: Path, cache_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Rebuild the region cache after an invalid cached geometry."""
    path = source(tmp_path)
    expected = assign(settings(1, region_path=path, region_col="region"))
    cache = next(cache_dir.glob("*.parquet"))
    bad = geopandas.GeoDataFrame(
        {"region": ["A"]}, geometry=[shapely.Point(float("inf"), 0)], crs=4326
    )
    bad.to_parquet(cache)
    actual = assign(settings(1, region_path=path, region_col="region"))
    pd.testing.assert_frame_equal(actual, expected)
    np.testing.assert_equal(
        bool("Cannot read region cache" in caplog.text), True
    )


@pytest.mark.parametrize(
    "operation", ["read_parquet", "to_crs", "intersection"]
)
def test_source_geometry_errors_propagate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    operation: str,
) -> None:
    """Surface input and intersection geometry errors."""
    path = source(tmp_path)

    def fail(
        _first: object,
        _second: object = None,
        *,
        to_pandas_kwargs: object = None,
    ) -> NoReturn:
        del to_pandas_kwargs
        message = "source geometry error"
        raise shapely.errors.GEOSException(message)

    owner = {
        "read_parquet": geopandas,
        "to_crs": geopandas.GeoDataFrame,
        "intersection": shapely,
    }[operation]
    monkeypatch.setattr(owner, operation, fail)
    with pytest.raises(
        shapely.errors.GEOSException, match="source geometry error"
    ):
        assign(settings(1, region_path=path, region_col="region"))
    np.testing.assert_equal(
        bool("Cannot read region cache" not in caplog.text), True
    )


@pytest.mark.parametrize("crs", [None, 3035])
@pytest.mark.parametrize("grid_size", [0.3, 1.0, 13.7])
def test_grid_bounds_keep_exact_formulas_and_column_order(
    crs: int | None, grid_size: float
) -> None:
    """Check bounds and columns with geographic or projected origins."""
    x_origin, y_origin = (-180.0, -90.0) if crs is None else (0.0, 0.0)
    bins = np.array([-2001, -1, 0, 1, 2001], dtype=np.int64)
    data = pd.DataFrame(
        {
            GROUP_COL: list("abcde"),
            X_BIN_COL: bins,
            Y_BIN_COL: bins[::-1],
        }
    )
    expected = pd.DataFrame({GROUP_COL: data[GROUP_COL]})
    for column, origin, values, offset, limit in (
        (GRID_MIN_X_COL, x_origin, bins, 0, 180),
        (GRID_MIN_Y_COL, y_origin, bins[::-1], 0, 90),
        (GRID_MAX_X_COL, x_origin, bins, 1, 180),
        (GRID_MAX_Y_COL, y_origin, bins[::-1], 1, 90),
    ):
        expected[column] = origin + (values + offset) * grid_size
        if crs is None:
            expected[column] = expected[column].clip(-limit, limit)
    pd.testing.assert_frame_equal(
        _build_grid_polygon_table(
            data,
            grid_size=grid_size,
            crs=None if crs is None else CRS.from_epsg(crs),
        ),
        expected,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "large",
    [
        [9007199254740993, 9007199254740995],
        [9007199254740992, 9007199254740993],
    ],
)
def test_nullable_large_integer_regions_preserve_values_and_pools(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, large: list[int]
) -> None:
    """Compare the pools from small and exact large integer IDs."""
    data = pd.DataFrame(
        {"lon": np.arange(8) + 0.2, "lat": [0.2] * 8, "label": ["a", "b"] * 4}
    )
    outputs = []
    for name, ids in (("small", [1, 2]), ("large", large)):
        (tmp_path / name).mkdir()
        path = source(
            tmp_path / name,
            [
                shapely.box(0, 0, 4, 1),
                shapely.box(4, 0, 8, 1),
                shapely.box(0, 0, 4, 1),
                shapely.box(0, 0, 8, 1),
            ],
            [ids[0], ids[1], ids[1], None],
        )
        first = settings(1, region_path=path, region_col="region")
        for splitter in (
            first,
            first,
            settings(1, region_path=path, region_col="region"),
        ):
            caplog.clear()
            prepared = assign_data(splitter, data)
            pd.testing.assert_series_equal(
                prepared[REGION_COL],
                pd.Series(
                    [ids[0]] * 4 + [ids[1]] * 4,
                    name=REGION_COL,
                    dtype="int64",
                ),
                check_exact=True,
            )
            np.testing.assert_equal(
                bool("region ties for 4 spatial grids" in caplog.text), True
            )
            train, test = split_with(splitter, data, "lon", "lat", test_size=1)
            np.testing.assert_equal(len(test), 2)
            np.testing.assert_equal(int(test["lon"].lt(4).sum()), 1)
            np.testing.assert_equal(int(test["lon"].ge(4).sum()), 1)
            folds = folds_with(splitter, train, "lon", "lat", 2, "label")
            outputs.append(
                (
                    train,
                    test,
                    folds,
                    [
                        record.getMessage()
                        for record in caplog.records
                        if record.name == spatial.__name__
                    ],
                )
            )
    for actual in outputs[1:]:
        pd.testing.assert_frame_equal(
            actual[0], outputs[0][0], check_exact=True
        )
        pd.testing.assert_frame_equal(
            actual[1], outputs[0][1], check_exact=True
        )
        pd.testing.assert_series_equal(
            actual[2], outputs[0][2], check_exact=True
        )
        np.testing.assert_equal(actual[3], outputs[0][3])


def test_unmatched_grid_preserves_large_region_pools(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Keep adjacent large IDs distinct after an outside grid drops."""
    path = source(
        tmp_path,
        [shapely.box(0, 0, 4, 1), shapely.box(4, 0, 8, 1)],
        [2**53, 2**53 + 1],
    )
    samples = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 2.2, 10.2, 3.2, 4.2, 5.2, 6.2, 7.2],
            "lat": [0.2] * 9,
            "label": ["a", "b", "a", "b", "b", "a", "b", "a", "b"],
        },
        index=pd.Index([30, 10, 20, 90, 40, 60, 80, 70, 50], name="sample"),
    )

    expected_train, expected_test = split_by_region(
        samples.drop(index=90), path
    )
    actual_train, actual_test = split_by_region(samples, path)

    np.testing.assert_equal((len(actual_train), len(actual_test)), (6, 2))
    np.testing.assert_equal(len(actual_test.loc[actual_test["lon"] < 4]), 1)
    np.testing.assert_equal(len(actual_test.loc[actual_test["lon"] >= 4]), 1)
    pd.testing.assert_frame_equal(
        actual_train, expected_train, check_exact=True
    )
    pd.testing.assert_frame_equal(actual_test, expected_test, check_exact=True)
    np.testing.assert_equal(bool("1 grids and 1 rows" in caplog.text), True)


def test_invalid_cache_crs_rebuilds_but_source_crs_error_surfaces(
    tmp_path: Path, cache_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Recover a bad cache CRS and surface a bad source CRS."""
    path = source(tmp_path)
    samples = pd.DataFrame({"lon": [0.2, 1.2, 2.2], "lat": 0.2, "label": "a"})

    expected = split_by_region(samples, path)
    cache = next(cache_dir.glob("*.parquet"))
    table = pq.read_table(cache)
    metadata = dict(table.schema.metadata)
    geo = json.loads(metadata[b"geo"])
    geo["columns"][geo["primary_column"]]["crs"] = "invalid CRS for regression"
    metadata[b"geo"] = json.dumps(geo).encode()
    broken = table.replace_schema_metadata(metadata)
    pq.write_table(broken, cache)

    actual = split_by_region(samples, path)
    for frame, wanted in zip(actual, expected, strict=True):
        pd.testing.assert_frame_equal(frame, wanted, check_exact=True)
    np.testing.assert_equal(
        bool("Cannot read region cache" in caplog.text), True
    )

    caplog.clear()
    stat = cache.stat()
    for frame, wanted in zip(
        split_by_region(samples, path), expected, strict=True
    ):
        pd.testing.assert_frame_equal(frame, wanted, check_exact=True)
    np.testing.assert_equal(
        bool("Cannot read region cache" not in caplog.text), True
    )
    np.testing.assert_equal(cache.stat().st_mtime_ns, stat.st_mtime_ns)

    invalid_source = tmp_path / "invalid-source.parquet"
    pq.write_table(broken, invalid_source)
    with pytest.raises(CRSError, match="invalid CRS for regression"):
        split_by_region(samples, invalid_source)


def test_malformed_wkb_geoparquet_rebuilds(
    tmp_path: Path, cache_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Rebuild unreadable cached geometry from the original source."""
    path = source(tmp_path)
    expected = assign(settings(1, region_path=path, region_col="region"))
    cache = next(cache_dir.glob("*.parquet"))
    table = pq.read_table(cache)
    index = table.schema.get_field_index("geometry")
    table = table.set_column(
        index, table.schema.field(index), pa.array([b"bad WKB"])
    )
    pq.write_table(table, cache)
    actual = assign(settings(1, region_path=path, region_col="region"))
    pd.testing.assert_frame_equal(actual, expected)
    np.testing.assert_equal(
        bool("Cannot read region cache" in caplog.text), True
    )
    np.testing.assert_equal(len(geopandas.read_parquet(cache)), 1)


@pytest.mark.parametrize("failure", [None, "write", "publish"])
def test_publication_removes_temporary_task_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str | None
) -> None:
    """Inject filesystem failures and look for orphaned temp files."""
    path = source(tmp_path)
    samples = pd.DataFrame({"lon": [0.2, 1.2, 2.2], "lat": 0.2, "label": "a"})

    expected_train, expected_test = split_by_region(samples, path)
    cache = tmp_path / "other-filesystem" / "cache"
    monkeypatch.setattr(spatial, "REGION_CACHE_DIR", cache)
    written: list[Path] = []
    replace = os.replace
    to_parquet = geopandas.GeoDataFrame.to_parquet

    def publish(temporary: Path, destination: Path) -> None:
        if temporary.parent.parent != destination.parent:
            message = "simulated cross-device replacement"
            raise OSError(errno.EXDEV, message)
        if failure == "publish":
            message = "test publication denied"
            raise PermissionError(message)
        replace(temporary, destination)

    def write(
        frame: geopandas.GeoDataFrame, temporary: Path, *, index: bool
    ) -> None:
        written.append(temporary)
        if failure == "write":
            message = "test write denied"
            raise PermissionError(message)
        to_parquet(frame, temporary, index=index)

    monkeypatch.setattr(os, "replace", publish)
    monkeypatch.setattr(geopandas.GeoDataFrame, "to_parquet", write)
    train, test = split_by_region(samples, path)
    pd.testing.assert_frame_equal(train, expected_train, check_exact=True)
    pd.testing.assert_frame_equal(test, expected_test, check_exact=True)
    np.testing.assert_equal(len(written), 1)
    np.testing.assert_equal(bool(not written[0].parent.exists()), True)
    files = list(cache.iterdir())
    if failure is not None:
        np.testing.assert_equal(bool(not files), True)
    else:
        np.testing.assert_equal(len(files), 1)
        np.testing.assert_equal(files[0].suffix, ".parquet")
        np.testing.assert_equal(len(geopandas.read_parquet(files[0])), 1)
        train, test = split_by_region(samples, path)
        pd.testing.assert_frame_equal(train, expected_train, check_exact=True)
        pd.testing.assert_frame_equal(test, expected_test, check_exact=True)
        np.testing.assert_equal(len(written), 1)


def test_projected_public_methods_preserve_input_types_and_nanoseconds() -> (
    None
):
    """Keep nanosecond timestamps and dtypes after projection."""
    data = pd.DataFrame(
        {
            "lon": np.arange(12) + 0.2,
            "lat": [50.2] * 12,
            "label": ["a", "b"] * 6,
            "nullable": pd.Series([1, None, 3] * 4, dtype="Int64"),
            "text": pd.Series(["x", None, "y"] * 4, dtype="string"),
            "category": pd.Categorical(
                ["x", "y"] * 6, categories=["y", "x", "unused"], ordered=True
            ),
            "clock": pd.date_range(
                "2024-01-01", periods=12, tz="Asia/Shanghai"
            )
            + pd.to_timedelta(np.arange(12) + 1, unit="ns"),
        }
    )
    original = data.copy(deep=True)
    splitter = settings(100000, crs=3857)
    grid_ids = grid_ids_with(splitter, data, "lon", "lat")
    pd.testing.assert_index_equal(grid_ids.index, original.index)
    pd.testing.assert_frame_equal(data, original, check_exact=True)
    train, test = split_with(
        splitter, data, "lon", "lat", label_col="label", test_size=0.25
    )
    for frame in (train, test):
        pd.testing.assert_frame_equal(
            frame, original.loc[frame.index], check_exact=True
        )
    folds = folds_with(splitter, train, "lon", "lat", 2, "label")
    pd.testing.assert_index_equal(folds.index, train.index)
    pd.testing.assert_frame_equal(
        train, original.loc[folds.index], check_exact=True
    )
    pd.testing.assert_frame_equal(data, original, check_exact=True)


def load_spatial_module(tmp_path: Path) -> ModuleType:
    """Load a separate module copy to test import-time settings."""
    module_path = tmp_path / "module" / "spatial_defaults_test.py"
    module_path.parent.mkdir()
    module_path.write_bytes(_module_file(spatial).read_bytes())
    spec = importlib.util.spec_from_file_location(
        "spatial_defaults_test", module_path
    )
    if spec is None or spec.loader is None:
        pytest.fail("Cannot load the isolated spatialsplit module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("entry", "available_cpus", "expected_workers"),
    [("script", 120, 120), ("interactive", 3, 3), ("stdin", 1, 1)],
)
def test_defaults_follow_module_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    entry: str,
    available_cpus: int,
    expected_workers: int,
) -> None:
    """Anchor the cache to the module regardless of entry point."""
    monkeypatch.delenv("MAPPING_CACHE_ROOT", raising=False)
    monkeypatch.delenv("MAPPING_NUM_CPUS", raising=False)
    monkeypatch.setattr("joblib.cpu_count", lambda: available_cpus)
    entry_module = sys.modules["__main__"]
    launch_dir = tmp_path / "launch"
    launch_dir.mkdir()
    monkeypatch.chdir(launch_dir)
    if entry == "script":
        script = tmp_path / "app" / "main.py"
        script.parent.mkdir()
        monkeypatch.setattr(
            entry_module, "__file__", str(script), raising=False
        )
    elif entry == "interactive":
        monkeypatch.delattr(entry_module, "__file__", raising=False)
    else:
        monkeypatch.setattr(entry_module, "__file__", "<stdin>", raising=False)
    module = load_spatial_module(tmp_path)
    np.testing.assert_equal(
        _module_file(module).parent / ".cache-spatial-split",
        module.REGION_CACHE_DIR,
    )
    np.testing.assert_equal(expected_workers, module.INTERSECTION_WORKERS)
    np.testing.assert_equal(bool(not module.REGION_CACHE_DIR.exists()), True)
    splitter = settings(
        1, region_path=source(tmp_path), region_col="region", module=module
    )
    assign(splitter)
    np.testing.assert_equal(
        len(list(module.REGION_CACHE_DIR.glob("*.parquet"))), 1
    )


@pytest.mark.parametrize(
    ("cache_root", "cpu_setting", "expected_workers"),
    [
        ("", "", 8),
        (None, "-1", 8),
        (None, "1", 1),
        (None, "4", 4),
        ("shared", None, 8),
        ("shared", "4", 4),
    ],
)
def test_environment_config_controls_cache_and_workers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    cache_root: str | None,
    cpu_setting: str | None,
    expected_workers: int,
) -> None:
    """Check explicit, empty and default cache and CPU settings."""
    monkeypatch.delenv("MAPPING_CACHE_ROOT", raising=False)
    monkeypatch.delenv("MAPPING_NUM_CPUS", raising=False)
    monkeypatch.setattr("joblib.cpu_count", lambda: 8)
    if cache_root is not None:
        monkeypatch.setenv(
            "MAPPING_CACHE_ROOT",
            str(tmp_path / cache_root) if cache_root else "",
        )
    if cpu_setting is not None:
        monkeypatch.setenv("MAPPING_NUM_CPUS", cpu_setting)
    module = load_spatial_module(tmp_path)
    expected_cache = (
        tmp_path / cache_root / ".cache-spatial-split"
        if cache_root
        else _module_file(module).parent / ".cache-spatial-split"
    )
    np.testing.assert_equal(expected_cache, module.REGION_CACHE_DIR)
    np.testing.assert_equal(expected_workers, module.INTERSECTION_WORKERS)
    np.testing.assert_equal(bool(not expected_cache.exists()), True)
    path = source(tmp_path)
    expected = assign(
        settings(1, region_path=path, region_col="region", module=module)
    )
    np.testing.assert_equal(len(list(expected_cache.glob("*.parquet"))), 1)

    def fail_source_read(
        _path: Path, _target: CRS, _column: str | None
    ) -> NoReturn:
        pytest.fail("Configured disk cache was not reused")

    monkeypatch.setattr(module, "_read_source", fail_source_read)
    actual = assign(
        settings(1, region_path=path, region_col="region", module=module)
    )
    pd.testing.assert_frame_equal(actual, expected)
