"""Check region geometry, cache lifetime, and cache failure behavior."""

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import shapely

import model0.utils.spatialSplit
from model0.utils.spatialSplit import _build_grid_polygon_table
from model0.utils.spatialSplit import _geojson_has_top_level_crs
from model0.utils.spatialSplit import _source_manifest

spatial = model0.utils.spatialSplit
GROUP_COL = "_spatialsplit_group"
REGION_COL = "_spatialsplit_region"
X_BIN_COL = "_spatialsplit_x_bin"
Y_BIN_COL = "_spatialsplit_y_bin"
GRID_MIN_X_COL = "_spatialsplit_grid_min_x"
GRID_MIN_Y_COL = "_spatialsplit_grid_min_y"
GRID_MAX_X_COL = "_spatialsplit_grid_max_x"
GRID_MAX_Y_COL = "_spatialsplit_grid_max_y"


@pytest.fixture(autouse=True)
def cache_dir(tmp_path, monkeypatch):
    path = tmp_path / "cache"
    monkeypatch.setattr(spatial, "REGION_CACHE_DIR", path)
    return path


def source(tmp_path, geometry=None, names=None, suffix=".geojson"):
    if geometry is None:
        geometry = [shapely.box(0, 0, 3, 1)]
    if names is None:
        names = ["A"] * len(geometry)
    path = tmp_path / ("regions" + suffix)
    gpd.GeoDataFrame({"region": names}, geometry=geometry, crs=4326).to_file(
        path
    )
    return path


def assign(splitter, xs=(0.2,)):
    data = pd.DataFrame({"lon": xs, "lat": [0.2] * len(xs)})
    return assign_data(splitter, data)


def assign_data(splitter, data):
    grid_ids = splitter.assign_grid_ids(data, "lon", "lat")
    groups = grid_ids.drop_duplicates()
    bins = groups.str.split("_", expand=True).astype(int)
    table = pd.DataFrame(
        {
            GROUP_COL: groups.to_numpy(),
            X_BIN_COL: bins[0].to_numpy(),
            Y_BIN_COL: bins[1].to_numpy(),
        }
    )
    return splitter.assign_regions(_build_grid_polygon_table(table, splitter))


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
def test_full_feature_area(tmp_path, monkeypatch, caplog, case):
    geometry, names, expected, tie = case
    monkeypatch.setattr(spatial, "INTERSECTION_WORKERS", 1)
    splitter = spatial.SpatialSplitter(
        1, region_path=source(tmp_path, geometry, names), region_col="region"
    )
    result = assign(splitter)
    assert result[REGION_COL].tolist() == [expected]
    assert ("largest-area region ties" in caplog.text) == tie
    if tie:
        caplog.clear()
        result = assign(splitter)
        assert result[REGION_COL].tolist() == [expected]
        assert "largest-area region ties" in caplog.text


@pytest.mark.parametrize("workers", [4, 8])
def test_parallel_intersection_preserves_region_choice(
    tmp_path, monkeypatch, workers
):
    geometry = [
        shapely.box(0, 0, 0.2, 1),
        shapely.box(0.1, 0, 0.4, 1),
        shapely.box(0.2, 0, 0.6, 1),
        shapely.box(0.3, 0, 0.8, 1),
    ]
    monkeypatch.setattr(spatial, "INTERSECTION_WORKERS", workers)
    splitter = spatial.SpatialSplitter(
        1,
        region_path=source(tmp_path, geometry, ["A", "B", "C", "D"]),
        region_col="region",
    )
    assert assign(splitter)[REGION_COL].tolist() == ["D"]


def test_disk_and_instance_hits(tmp_path, cache_dir, monkeypatch):
    path = source(tmp_path)
    first = spatial.SpatialSplitter(1, region_path=path, region_col="region")
    expected = assign(first)
    assert len(list(cache_dir.glob("*.parquet"))) == 1

    def fail(*_args, **_kwargs):
        raise AssertionError("Source read or intersection repeated")

    monkeypatch.setattr(gpd, "read_file", fail)
    second = spatial.SpatialSplitter(1, region_path=path, region_col="region")
    pd.testing.assert_frame_equal(assign(second), expected)
    monkeypatch.setattr(shapely, "intersection", fail)
    pd.testing.assert_frame_equal(assign(first), expected)
    pd.testing.assert_frame_equal(assign(second), expected)


def test_only_new_grids_are_computed(tmp_path, monkeypatch, caplog):
    splitter = spatial.SpatialSplitter(
        1, region_path=source(tmp_path), region_col="region"
    )
    assign(splitter, (0.2, 9.2))
    original = shapely.intersection
    counts = []

    def record(left, right):
        counts.append(len(left))
        return original(left, right)

    monkeypatch.setattr(shapely, "intersection", record)
    caplog.clear()
    assign(splitter, (0.2, 1.2, 9.2, 9.3))
    assert sum(counts) == 1
    assert "1 grids and 2 rows" in caplog.text


@pytest.mark.parametrize("same_instance", [False, True])
def test_source_change_invalidates_cache(tmp_path, cache_dir, same_instance):
    path = source(tmp_path)
    splitter = spatial.SpatialSplitter(
        1, region_path=path, region_col="region"
    )
    assign(splitter)
    old = path.stat()
    text = path.read_text().replace('"A"', '"B"')
    path.write_text(text)
    if not same_instance:
        os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
        splitter = spatial.SpatialSplitter(
            1, region_path=path, region_col="region"
        )
    assert assign(splitter)[REGION_COL].tolist() == ["B"]
    assert len(list(cache_dir.glob("*.parquet"))) == 2


@pytest.mark.parametrize(
    "change", ["grid_size", "x_origin", "crs", "region_col"]
)
def test_configuration_change_invalidates_cache(tmp_path, change):
    path = source(tmp_path)
    splitter = spatial.SpatialSplitter(
        1, region_path=path, region_col="region"
    )
    assign(splitter)
    if change == "region_col":
        splitter.region_col = "missing"
        with pytest.raises(ValueError, match="not found"):
            assign(splitter)
        return
    setattr(
        splitter,
        change,
        {"grid_size": 2, "x_origin": -179.5, "crs": 3857}[change],
    )
    fresh = spatial.SpatialSplitter(
        splitter.grid_size,
        crs=splitter.crs,
        region_path=path,
        region_col="region",
    )
    fresh.x_origin, fresh.y_origin = splitter.x_origin, splitter.y_origin
    pd.testing.assert_frame_equal(assign(splitter), assign(fresh))


@pytest.mark.parametrize("failure", ["corrupt", "read"])
def test_cache_failure_returns_source_result(
    tmp_path, cache_dir, monkeypatch, caplog, *, failure
):
    path = source(tmp_path)
    expected = assign(
        spatial.SpatialSplitter(1, region_path=path, region_col="region")
    )

    def fail(*_args, **_kwargs):
        raise PermissionError("test cache denied")

    if failure == "corrupt":
        next(cache_dir.glob("*.parquet")).write_bytes(b"broken")
    else:
        monkeypatch.setattr(gpd, "read_parquet", fail)
    actual = assign(
        spatial.SpatialSplitter(1, region_path=path, region_col="region")
    )
    pd.testing.assert_frame_equal(actual, expected)
    assert "cache" in caplog.text.lower()


def test_concurrent_publish(tmp_path, cache_dir):
    path = source(tmp_path)

    def run(_):
        return assign(
            spatial.SpatialSplitter(1, region_path=path, region_col="region")
        )

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(run, range(2)))
    pd.testing.assert_frame_equal(*results)
    assert len(gpd.read_parquet(next(cache_dir.glob("*.parquet")))) == 1


def test_source_change_during_build_is_visible(
    tmp_path, monkeypatch, cache_dir
):
    path = source(tmp_path)
    original = gpd.read_file

    def change(*args, **kwargs):
        result = original(*args, **kwargs)
        path.write_text(path.read_text() + " ")
        return result

    monkeypatch.setattr(gpd, "read_file", change)
    with pytest.raises(RuntimeError, match="changed"):
        assign(
            spatial.SpatialSplitter(1, region_path=path, region_col="region")
        )
    assert not list(cache_dir.glob("*.parquet"))


def test_sidecar_content_is_part_of_fingerprint(tmp_path):
    path = source(tmp_path, suffix=".shp")
    before = spatial.SpatialSplitter(
        1, region_path=path, region_col="region"
    ).region_context()[0]
    sidecar = path.with_suffix(".dbf")
    # Append permitted bytes without changing the source geometry.
    with sidecar.open("ab") as stream:
        stream.write(b" ")
    after = spatial.SpatialSplitter(
        1, region_path=path, region_col="region"
    ).region_context()[0]
    assert before != after


@pytest.mark.parametrize(
    "edge", [shapely.box(1, 0, 2, 1), shapely.box(1, 1, 2, 2)]
)
def test_zero_area_contact_stays_unmatched(tmp_path, edge):
    splitter = spatial.SpatialSplitter(
        1, region_path=source(tmp_path, [edge]), region_col="region"
    )
    for _ in range(2):
        with pytest.raises(ValueError, match="unmatched"):
            assign(splitter)


def test_numeric_regions_keep_sort_order_and_type(tmp_path, caplog):
    path = source(tmp_path, [shapely.box(0, 0, 1, 1)] * 2, [10, 2])
    splitter = spatial.SpatialSplitter(
        1, region_path=path, region_col="region"
    )
    result = assign(splitter, (0.2, 8.2))
    assert result[REGION_COL].tolist() == [2]
    assert "largest-area region ties" in caplog.text


def test_region_aware_public_methods_preserve_rows_and_types(tmp_path):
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
    splitter = spatial.SpatialSplitter(
        1, region_path=path, region_col="region"
    )

    grid_ids = splitter.assign_grid_ids(data, "lon", "lat")
    train, test = splitter.split(
        data, "lon", "lat", test_size=1, label_col="label"
    )
    folds = splitter.assign_folds(train, "lon", "lat", 2, "label")

    assert grid_ids.index.tolist() == [10, 20, 30, 40]
    assert set(train.index) | set(test.index) == {10, 20, 30, 40}
    assert len(train.loc[train["lon"] < 2]) == 1
    assert len(train.loc[train["lon"] >= 2]) == 1
    assert len(test.loc[test["lon"] < 2]) == 1
    assert len(test.loc[test["lon"] >= 2]) == 1
    for frame in (train, test):
        pd.testing.assert_frame_equal(
            frame, data.loc[frame.index], check_exact=True
        )
    pd.testing.assert_index_equal(folds.index, train.index, exact=True)


def test_no_duckdb_in_production():
    assert (
        "duckdb"
        not in Path(spatial.__file__).read_text(encoding="utf-8").lower()
    )


def test_manifest_keeps_actual_component_names(tmp_path):
    names = ["regions.SHP", "regions.ShX", "regions.DBF", "regions.PRJ"]
    for name in names:
        (tmp_path / name).write_bytes(b"source")
    manifest = _source_manifest(tmp_path / names[0])
    actual = [
        Path(path).name for path, size, _ in manifest if size is not None
    ]
    assert actual == names
    assert manifest[-1] == (str(tmp_path / "regions.cpg"), None, None)
    (tmp_path / "regions.CPG").write_bytes(b"UTF-8")
    assert (
        Path(_source_manifest(tmp_path / names[0])[-1][0]).name
        == "regions.CPG"
    )


@pytest.mark.parametrize(
    ("component", "new_instance"),
    [
        (".SHP", False),
        (".DBF", False),
        (".PRJ", False),
        (".SHX", False),
        (".CPG", False),
        (".SHP", True),
    ],
)
def test_uppercase_component_change_invalidates(
    tmp_path, component, new_instance
):
    path = source(tmp_path, suffix=".shp")
    for item in tuple(tmp_path.glob("regions.*")):
        item.rename(item.with_suffix(item.suffix.upper()))
    path = path.with_suffix(".SHP")
    splitter = spatial.SpatialSplitter(
        1, region_path=path, region_col="region"
    )
    before = splitter.region_context()[0]
    with path.with_suffix(component).open("ab") as stream:
        stream.write(b" ")
    if new_instance:
        splitter = spatial.SpatialSplitter(
            1, region_path=path, region_col="region"
        )
    assert splitter.region_context()[0] != before


def test_nonfinite_projection_does_not_publish(
    tmp_path, cache_dir, monkeypatch
):
    path = source(tmp_path)

    def invalid_projection(_frame, *_args, **_kwargs):
        return gpd.GeoDataFrame(
            {"region": ["A"]},
            geometry=[shapely.Point(float("inf"), 0)],
            crs=4326,
        )

    monkeypatch.setattr(gpd.GeoDataFrame, "to_crs", invalid_projection)
    with pytest.raises(ValueError, match="non-finite"):
        assign(
            spatial.SpatialSplitter(1, region_path=path, region_col="region")
        )
    assert not list(cache_dir.glob("*.parquet"))


def test_invalid_cache_geometry_rebuilds(tmp_path, cache_dir, caplog):
    path = source(tmp_path)
    expected = assign(
        spatial.SpatialSplitter(1, region_path=path, region_col="region")
    )
    cache = next(cache_dir.glob("*.parquet"))
    bad = gpd.GeoDataFrame(
        {"region": ["A"]}, geometry=[shapely.Point(float("inf"), 0)], crs=4326
    )
    bad.to_parquet(cache)
    actual = assign(
        spatial.SpatialSplitter(1, region_path=path, region_col="region")
    )
    pd.testing.assert_frame_equal(actual, expected)
    assert "Cannot read region cache" in caplog.text


@pytest.mark.parametrize("operation", ["read_file", "to_crs", "intersection"])
def test_source_geometry_errors_propagate(
    tmp_path, monkeypatch, caplog, operation
):
    path = source(tmp_path)

    def fail(*_args, **_kwargs):
        raise shapely.errors.GEOSException("source geometry error")

    owner = {
        "read_file": gpd,
        "to_crs": gpd.GeoDataFrame,
        "intersection": shapely,
    }[operation]
    monkeypatch.setattr(owner, operation, fail)
    with pytest.raises(
        shapely.errors.GEOSException, match="source geometry error"
    ):
        assign(
            spatial.SpatialSplitter(1, region_path=path, region_col="region")
        )
    assert "Cannot read region cache" not in caplog.text


@pytest.mark.parametrize("crs", [None, 3035])
@pytest.mark.parametrize("grid_size", [0.3, 1.0, 13.7])
def test_grid_bounds_keep_exact_formulas_and_column_order(crs, grid_size):
    splitter = spatial.SpatialSplitter(grid_size, crs=crs)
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
        (GRID_MIN_X_COL, splitter.x_origin, bins, 0, 180),
        (GRID_MIN_Y_COL, splitter.y_origin, bins[::-1], 0, 90),
        (GRID_MAX_X_COL, splitter.x_origin, bins, 1, 180),
        (GRID_MAX_Y_COL, splitter.y_origin, bins[::-1], 1, 90),
    ):
        expected[column] = origin + (values + offset) * grid_size
        if crs is None:
            expected[column] = expected[column].clip(-limit, limit)
    pd.testing.assert_frame_equal(
        _build_grid_polygon_table(data, splitter),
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
    tmp_path, caplog, large
):
    data = pd.DataFrame(
        {"lon": np.arange(8) + 0.2, "lat": [0.2] * 8, "label": ["a", "b"] * 4}
    )
    outputs = []
    for name, ids in (("small", [1, 2]), ("large", large)):
        path = tmp_path / f"{name}.geojson"
        path.write_text(
            json.dumps(
                {
                    "type": "FeatureCollection",
                    "crs": {
                        "type": "name",
                        "properties": {"name": "EPSG:4326"},
                    },
                    "features": [
                        {
                            "type": "Feature",
                            "properties": {"region": value},
                            "geometry": shapely.geometry.mapping(
                                shapely.box(left, 0, right, 1)
                            ),
                        }
                        for left, right, value in (
                            (0, 4, ids[0]),
                            (4, 8, ids[1]),
                            (0, 4, ids[1]),
                            (0, 8, None),
                        )
                    ],
                }
            )
        )
        first = spatial.SpatialSplitter(
            1, region_path=path, region_col="region"
        )
        for splitter in (
            first,
            first,
            spatial.SpatialSplitter(1, region_path=path, region_col="region"),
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
            assert "region ties for 4 spatial grids" in caplog.text
            train, test = splitter.split(data, "lon", "lat", test_size=1)
            assert len(test) == 2
            assert int(test["lon"].lt(4).sum()) == 1
            assert int(test["lon"].ge(4).sum()) == 1
            folds = splitter.assign_folds(train, "lon", "lat", 2, "label")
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
        assert actual[3] == outputs[0][3]


def test_malformed_wkb_geoparquet_rebuilds(tmp_path, cache_dir, caplog):
    path = source(tmp_path)
    expected = assign(
        spatial.SpatialSplitter(1, region_path=path, region_col="region")
    )
    cache = next(cache_dir.glob("*.parquet"))
    table = pq.read_table(cache)
    index = table.schema.get_field_index("geometry")
    table = table.set_column(
        index, table.schema.field(index), pa.array([b"bad WKB"])
    )
    pq.write_table(table, cache)
    actual = assign(
        spatial.SpatialSplitter(1, region_path=path, region_col="region")
    )
    pd.testing.assert_frame_equal(actual, expected)
    assert "Cannot read region cache" in caplog.text
    assert len(gpd.read_parquet(cache)) == 1


@pytest.mark.parametrize("failure", [None, "write", "publish"])
def test_publication_removes_temporary_task_directory(
    tmp_path, monkeypatch, failure
):
    path = source(tmp_path)
    created = []
    original = spatial.tempfile.mkdtemp

    def record(*args, **kwargs):
        directory = original(*args, **kwargs)
        created.append(Path(directory))
        return directory

    def fail(*_args, **_kwargs):
        raise PermissionError("test publication denied")

    monkeypatch.setattr(spatial.tempfile, "mkdtemp", record)
    if failure == "write":
        monkeypatch.setattr(gpd.GeoDataFrame, "to_parquet", fail)
    elif failure == "publish":
        monkeypatch.setattr(os, "replace", fail)
    actual = assign(
        spatial.SpatialSplitter(1, region_path=path, region_col="region")
    )
    assert actual[REGION_COL].tolist() == ["A"]
    assert len(created) == 1
    assert (
        created[0].parent
        == Path(spatial.__file__).resolve().parents[2] / ".tmp"
    )
    assert not created[0].exists()


def test_projected_public_methods_preserve_input_types_and_nanoseconds():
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
    splitter = spatial.SpatialSplitter(100000, crs=3857)
    grid_ids = splitter.assign_grid_ids(data, "lon", "lat")
    pd.testing.assert_index_equal(grid_ids.index, original.index)
    pd.testing.assert_frame_equal(data, original, check_exact=True)
    train, test = splitter.split(
        data, "lon", "lat", label_col="label", test_size=0.25
    )
    for frame in (train, test):
        pd.testing.assert_frame_equal(
            frame, original.loc[frame.index], check_exact=True
        )
    folds = splitter.assign_folds(train, "lon", "lat", 2, "label")
    pd.testing.assert_index_equal(folds.index, train.index)
    pd.testing.assert_frame_equal(
        train, original.loc[folds.index], check_exact=True
    )
    pd.testing.assert_frame_equal(data, original, check_exact=True)


@pytest.mark.parametrize(
    "metadata",
    [
        None,
        {},
        {"crs": {"type": "name"}},
        {"crs": {"type": "name", "properties": {"name": "  "}}},
        {"crs": {"type": "link", "properties": {"name": "EPSG:4326"}}},
    ],
)
def test_geojson_malformed_crs_metadata_is_false(tmp_path, metadata):
    path = tmp_path / "metadata.geojson"
    path.write_text(json.dumps(metadata))
    assert _geojson_has_top_level_crs(path) is False


def test_geojson_crs_parse_errors_and_file_errors_stay_distinct(tmp_path):
    path = tmp_path / "metadata.geojson"
    path.write_text("{broken JSON")
    assert _geojson_has_top_level_crs(path) is False
    path.write_text(
        json.dumps(
            {"crs": {"type": "name", "properties": {"name": " EPSG:4326 "}}}
        )
    )
    assert _geojson_has_top_level_crs(path) is True
    path.unlink()
    with pytest.raises(FileNotFoundError):
        _geojson_has_top_level_crs(path)


def load_spatial_module(tmp_path):
    module_path = tmp_path / "module" / "spatial_defaults_test.py"
    module_path.parent.mkdir()
    module_path.write_bytes(Path(spatial.__file__).read_bytes())
    spec = importlib.util.spec_from_file_location(
        "spatial_defaults_test", module_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("entry", "available_cpus", "expected_workers"),
    [("script", 120, 120), ("interactive", 3, 3), ("stdin", 1, 1)],
)
def test_defaults_follow_module_directory(
    tmp_path,
    monkeypatch,
    *,
    entry,
    available_cpus,
    expected_workers,
):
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
    assert (
        module.REGION_CACHE_DIR
        == Path(module.__file__).parent / ".cache-spatial-split"
    )
    assert module.INTERSECTION_WORKERS == expected_workers
    assert not module.REGION_CACHE_DIR.exists()
    splitter = module.SpatialSplitter(
        1, region_path=source(tmp_path), region_col="region"
    )
    assign(splitter)
    assert len(list(module.REGION_CACHE_DIR.glob("*.parquet"))) == 1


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
    tmp_path, monkeypatch, *, cache_root, cpu_setting, expected_workers
):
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
        else Path(module.__file__).parent / ".cache-spatial-split"
    )
    assert module.REGION_CACHE_DIR == expected_cache
    assert module.INTERSECTION_WORKERS == expected_workers
    assert not expected_cache.exists()
    path = source(tmp_path)
    expected = assign(
        module.SpatialSplitter(1, region_path=path, region_col="region")
    )
    assert len(list(expected_cache.glob("*.parquet"))) == 1

    def fail_source_read(*_args, **_kwargs):
        pytest.fail("Configured disk cache was not reused")

    monkeypatch.setattr(gpd, "read_file", fail_source_read)
    actual = assign(
        module.SpatialSplitter(1, region_path=path, region_col="region")
    )
    pd.testing.assert_frame_equal(actual, expected)
