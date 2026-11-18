from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path

import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
from pyproj import Transformer
import pytest
from shapely.geometry import shape

import model0.utils.spatialsplit
from model0.utils.spatialsplit import _assign_folds as assign_prepared_folds
from model0.utils.spatialsplit import _assign_regions
from model0.utils.spatialsplit import _build_fold_grid_metadata
from model0.utils.spatialsplit import _prepare_data

split_module = model0.utils.spatialsplit


def settings(
    grid_size,
    crs=None,
    region_path=None,
    region_col=None,
    *,
    module=split_module,
):
    return dict(
        grid_size=float(grid_size),
        crs=crs,
        region_path=region_path,
        region_col=region_col,
        x_origin=-180.0 if crs is None else 0.0,
        y_origin=-90.0 if crs is None else 0.0,
        module=module,
    )


def call_helper(config, name, *args, **kwargs):
    function = getattr(config["module"], name)
    return function(*args, **kwargs)


def prepare_with(config, df, lon_col, lat_col, **kwargs):
    return call_helper(
        config,
        "_prepare_data",
        df,
        lon_col,
        lat_col,
        grid_size=config["grid_size"],
        crs=config["crs"],
        region_path=config["region_path"],
        region_col=config["region_col"],
        **kwargs,
    )


def split_with(config, df, lon_col, lat_col, **kwargs):
    data = prepare_with(
        config, df, lon_col, lat_col, warn_singleton_groups=True, **kwargs
    )
    train, test = call_helper(
        config,
        "_split_prepared",
        data,
        test_size=kwargs.get("test_size", 0.2),
        random_state=kwargs.get("random_state", 42),
        regional=config["region_path"] is not None,
        label_col=kwargs.get("label_col"),
    )
    return call_helper(
        config,
        "_finish_frames",
        train,
        test,
        kwargs.get("keep_grid_id", False),
    )


def folds_with(config, df, lon_col, lat_col, *fold_args, **kwargs):
    n_splits, label_col = fold_args or (
        kwargs["n_splits"],
        kwargs["label_col"],
    )
    kwargs["label_col"] = label_col
    data = prepare_with(config, df, lon_col, lat_col, **kwargs)
    return call_helper(
        config,
        "_assign_folds",
        data,
        n_splits,
        label_col,
        random_state=kwargs.get("random_state", 42),
        regional=config["region_path"] is not None,
    )


def grid_ids_with(config, df, lon_col, lat_col, **kwargs):
    data = prepare_with(config, df, lon_col, lat_col, **kwargs)
    result = data["_spatialsplit_group"].rename("grid_id")
    result.index.name = df.index.name
    return result


def context_with(config):
    return call_helper(
        config,
        "_region_context",
        config["region_path"],
        crs=config["crs"],
        region_col=config["region_col"],
    )


METHODS = {
    "split": split_with,
    "assign_grid_ids": grid_ids_with,
    "assign_folds": folds_with,
}


@pytest.fixture(autouse=True)
def isolated_region_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(
        split_module, "REGION_CACHE_DIR", tmp_path / "spatial-cache"
    )


def _rectangle_polygon(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
) -> dict[str, object]:
    return {
        "type": "Polygon",
        "coordinates": [
            [
                [min_lon, min_lat],
                [max_lon, min_lat],
                [max_lon, max_lat],
                [min_lon, max_lat],
                [min_lon, min_lat],
            ]
        ],
    }


def _write_regions(
    tmp_path: Path,
    regions: list[tuple[str, dict[str, object]]],
    *,
    crs: str | None = "EPSG:4326",
    region_col: str = "region",
    filename: str = "regions.parquet",
) -> Path:
    values = pa.array([name for name, _ in regions])
    path = tmp_path / filename
    gpd.GeoDataFrame(
        {region_col: pd.Series(values, dtype=pd.ArrowDtype(values.type))},
        geometry=[shape(geometry) for _, geometry in regions],
        crs=crs,
    ).to_parquet(path, index=False)
    return path


@pytest.fixture
def two_region_path(tmp_path: Path) -> Path:
    return _write_regions(
        tmp_path,
        [
            ("Region_A", _rectangle_polygon(0, 0, 10, 10)),
            ("Region_B", _rectangle_polygon(10, 0, 20, 10)),
        ],
    )


@pytest.fixture
def many_grid_df() -> pd.DataFrame:
    rows = []
    for offset in range(5):
        rows.append(
            {
                "sample_id": f"a-{offset}",
                "lon": 0.2 + offset,
                "lat": 1.2,
                "value": offset,
            }
        )
        rows.append(
            {
                "sample_id": f"b-{offset}",
                "lon": 10.2 + offset,
                "lat": 1.2,
                "value": 100 + offset,
            }
        )
    return pd.DataFrame(rows)


def _split(
    df: pd.DataFrame,
    *,
    grid_size: float = 1.0,
    crs: int | None = None,
    region_path: Path | None = None,
    region_col: str | None = None,
    **overrides: object,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    kwargs = {
        "lon_col": "lon",
        "lat_col": "lat",
        "test_size": 0.4,
        "random_state": 42,
    }
    kwargs.update(overrides)
    return split_with(
        settings(
            grid_size=grid_size,
            crs=crs,
            region_path=region_path,
            region_col=region_col,
        ),
        df,
        **kwargs,
    )


def _assign_folds(
    df: pd.DataFrame,
    *,
    grid_size: float = 1.0,
    crs: int | None = None,
    region_path: Path | None = None,
    region_col: str | None = None,
    **overrides: object,
) -> pd.Series:
    kwargs = {
        "lon_col": "lon",
        "lat_col": "lat",
        "n_splits": 4,
        "label_col": "label",
        "random_state": 42,
    }
    kwargs.update(overrides)
    return folds_with(
        settings(
            grid_size=grid_size,
            crs=crs,
            region_path=region_path,
            region_col=region_col,
        ),
        df,
        **kwargs,
    )


def _combined(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([train_df, test_df]).sort_index()


def _grid_keys(
    df: pd.DataFrame,
    *,
    x_origin: float = -180.0,
    y_origin: float = -90.0,
    grid_size: float = 1.0,
) -> set[str]:
    x_bins = ((df["lon"] - x_origin) / grid_size).map(math.floor).astype(str)
    y_bins = ((df["lat"] - y_origin) / grid_size).map(math.floor).astype(str)
    return set(x_bins + "_" + y_bins)


def _project_points(points: pd.DataFrame, crs: int) -> pd.DataFrame:
    con = duckdb.connect(database=":memory:")
    try:
        con.execute("LOAD spatial")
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


def _assert_core_split_invariants(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    assert set(train_df.index).isdisjoint(test_df.index)
    assert _grid_keys(train_df).isdisjoint(_grid_keys(test_df))


def _assert_warning_logged(
    caplog: pytest.LogCaptureFixture, message: str
) -> None:
    assert any(
        record.name == split_module.__name__ and message in record.getMessage()
        for record in caplog.records
    )


def test_assign_grid_ids_returns_index_aligned_stable_series() -> None:
    df = pd.DataFrame(
        {
            "lon": [2.2, 0.2, 1.2],
            "lat": [1.2, 1.2, 1.2],
        },
        index=pd.Index([30, 10, 20], name="sample_id"),
    )
    splitter = settings(grid_size=1.0)

    grid_ids = grid_ids_with(splitter, df, lon_col="lon", lat_col="lat")

    expected = pd.Series(
        ["182_91", "180_91", "181_91"],
        index=df.index,
        name="grid_id",
    )
    pd.testing.assert_series_equal(grid_ids, expected)


@pytest.mark.parametrize(
    "index",
    [
        pd.RangeIndex(3, name="sample_id"),
        pd.date_range("2020-01-01", periods=3, name="sample_id"),
    ],
)
def test_assign_grid_ids_preserves_index_metadata_without_filtering(
    index: pd.Index,
) -> None:
    df = pd.DataFrame({"lon": [0.2, 1.2, 2.2], "lat": [1.2] * 3}, index=index)

    grid_ids = grid_ids_with(
        settings(grid_size=1.0), df, lon_col="lon", lat_col="lat"
    )

    pd.testing.assert_index_equal(grid_ids.index, index, exact=True)
    if isinstance(index, pd.DatetimeIndex):
        assert grid_ids.index.freq == index.freq


def test_assign_grid_ids_reuses_missing_coordinate_policy() -> None:
    df = pd.DataFrame(
        {"lon": [0.2, None, 1.2], "lat": [1.2, 1.2, 1.2]},
        index=[4, 5, 6],
    )
    splitter = settings(grid_size=1.0)

    grid_ids = grid_ids_with(splitter, df, lon_col="lon", lat_col="lat")

    assert grid_ids.index.tolist() == [4, 6]
    with pytest.raises(ValueError):
        grid_ids_with(
            splitter,
            df,
            lon_col="lon",
            lat_col="lat",
            drop_na_coords=False,
        )


def test_assign_grid_ids_preserves_filtered_datetime_frequency() -> None:
    index = pd.date_range("2020-01-01", periods=4, name="sample_id")
    df = pd.DataFrame(
        {"lon": [0.2, 1.2, None, 3.2], "lat": [1.2] * 4}, index=index
    )
    expected = df.loc[df["lon"].notna()].index

    grid_ids = grid_ids_with(
        settings(grid_size=1.0), df, lon_col="lon", lat_col="lat"
    )

    pd.testing.assert_index_equal(grid_ids.index, expected, exact=True)
    assert grid_ids.index.freq == expected.freq


def test_assign_folds_returns_lightweight_assignment_series() -> None:
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 2.2, 3.2],
            "lat": [1.2, 1.2, 1.2, 1.2],
            "label": ["a", "b", "a", "b"],
            "feature": [10, 11, 12, 13],
        },
        index=["row_0", "row_1", "row_2", "row_3"],
    )
    df.index.name = "sample_id"

    assignment = _assign_folds(df, n_splits=2)

    assert isinstance(assignment, pd.Series)
    assert assignment.name is None
    assert assignment.index.tolist() == df.index.tolist()
    assert assignment.index.name == "sample_id"
    assert assignment.index.is_unique
    assert not assignment.empty
    assert not assignment.isna().any()
    assert set(assignment) == {0, 1}
    assert pd.api.types.is_integer_dtype(assignment)


@pytest.mark.parametrize("has_regions", [False, True])
def test_fold_grid_metadata_preserves_grid_order_labels_and_regions(
    has_regions: bool,
) -> None:
    data = pd.DataFrame(
        {
            "_spatialsplit_group": ["g2", "g0", "g2", "g1", "g0"],
            "_spatialsplit_region": ["B", "A", "B", "A", "A"],
            "label": ["b", "a", "b", "c", "d"],
        },
        index=[50, 10, 40, 30, 20],
    )

    metadata = _build_fold_grid_metadata(
        data, label_col="label", n_splits=2, has_regions=has_regions
    )

    expected = pd.DataFrame(
        {
            "_spatialsplit_group": ["g0", "g1", "g2"],
            "_spatialsplit_region": ["A", "A", "B"]
            if has_regions
            else [None] * 3,
            "labels": [
                frozenset({"a", "d"}),
                frozenset({"c"}),
                frozenset({"b"}),
            ],
        }
    )
    pd.testing.assert_frame_equal(metadata, expected)


def test_assign_folds_grid_atomicity_and_balance() -> None:
    df = pd.DataFrame(
        {
            "lon": [0.2, 0.8, 1.2, 2.2, 3.2, 4.2, 5.2, 6.2, 7.2],
            "lat": [1.2] * 9,
            "label": ["a", "a", "b", "a", "b", "a", "b", "a", "b"],
        }
    )

    assignment = _assign_folds(df, n_splits=4)
    grid_keys = pd.Series(
        [
            "180_91",
            "180_91",
            "181_91",
            "182_91",
            "183_91",
            "184_91",
            "185_91",
            "186_91",
            "187_91",
        ],
        index=df.index,
    )

    fold_counts_by_grid = (
        pd.DataFrame({"grid": grid_keys, "fold": assignment})
        .drop_duplicates()
        .groupby("fold")["grid"]
        .nunique()
    )
    fold_counts_per_grid = (
        pd.DataFrame({"grid": grid_keys, "fold": assignment})
        .groupby("grid")["fold"]
        .nunique()
    )

    assert set(assignment) == set(range(4))
    assert fold_counts_per_grid.max() == 1
    assert fold_counts_by_grid.max() - fold_counts_by_grid.min() <= 1


# type: ignore[arg-type]


@pytest.mark.parametrize(
    ("method_name", "options"),
    [
        ("split", {"label_col": "label"}),
        ("assign_grid_ids", {}),
        ("assign_folds", {"label_col": "label", "n_splits": 2}),
    ],
)
def test_public_methods_coerce_each_coordinate_column_once(
    many_grid_df: pd.DataFrame,
    method_name: str,
    options: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = many_grid_df.assign(label="known")
    original_df = df.copy(deep=True)
    original = split_module.pd.to_numeric
    calls: list[str | None] = []

    def counting_to_numeric(
        value: object, *args: object, **kwargs: object
    ) -> object:
        calls.append(getattr(value, "name", None))
        return original(value, *args, **kwargs)

    monkeypatch.setattr(split_module.pd, "to_numeric", counting_to_numeric)
    METHODS[method_name](
        settings(grid_size=1.0), df, lon_col="lon", lat_col="lat", **options
    )

    assert calls == ["lon", "lat"]
    pd.testing.assert_frame_equal(df, original_df)


def test_prepare_data_preserves_filtered_dtypes_and_row_order(
    caplog: pytest.LogCaptureFixture,
) -> None:
    df = pd.DataFrame(
        {
            "lon": ["2", "0", "1", "18446744073709551615", None],
            "lat": pd.array([1, 1, 1, 1, 1], dtype="int32"),
            "label": ["b", "a", "b", None, "b"],
            "feature": pd.array([10, None, 30, 40, 50], dtype="Int64"),
        },
        index=pd.Index([30, 10, 20, 50, 40], name="sample_id"),
    )
    original = df.copy(deep=True)

    train, test = _split(df, label_col="label", test_size=1)

    expected = df.iloc[:3].copy()
    expected["lon"] = expected["lon"].astype("int64")
    assert set(train.index) | set(test.index) == set(expected.index)
    for frame in (train, test):
        pd.testing.assert_frame_equal(
            frame[df.columns], expected.loc[frame.index]
        )
        assert frame.index.tolist() == [
            index for index in expected.index if index in frame.index
        ]
    pd.testing.assert_frame_equal(df, original)
    _assert_warning_logged(caplog, "Dropped 1 rows with missing labels")
    _assert_warning_logged(
        caplog, "Dropped 1 rows with missing lon/lat coordinates"
    )


def test_prepare_data_filters_labels_before_coords_for_index() -> None:
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 2.2, None, None, None, None],
            "lat": [1.2] * 7,
            "label": ["a", "a", None, "a", "a", "a", "a"],
        },
        index=pd.date_range("2020-01-01", periods=7, name="sample_id"),
    )
    expected = df.loc[df["label"].notna()].copy()
    expected = expected.loc[expected["lon"].notna()].copy()

    train, test = _split(df, label_col="label", test_size=1)
    assignment = _assign_folds(df, n_splits=2)
    assert set(train.index) | set(test.index) == set(expected.index)
    for frame in (train, test):
        assert isinstance(frame.index, pd.DatetimeIndex)
        assert frame.index.name == expected.index.name
        pd.testing.assert_frame_equal(
            frame[df.columns], expected.loc[frame.index]
        )
    pd.testing.assert_index_equal(assignment.index, expected.index, exact=True)
    assert assignment.index.freq == expected.index.freq


def test_group_none_splits_all_grids_globally(
    many_grid_df: pd.DataFrame,
) -> None:
    train_df, test_df = _split(many_grid_df, test_size=2)

    assert test_df["lon"].nunique() == 2
    assert len(train_df) + len(test_df) == len(many_grid_df)
    _assert_core_split_invariants(train_df, test_df)


@pytest.mark.parametrize(
    ("n_groups", "test_size", "expected"),
    [(5, 2, 2), (5, 0.2, 1), (5, 0.21, 2)],
)
def test_split_uses_integer_and_fractional_group_counts(
    n_groups: int,
    test_size: float,
    expected: int,
) -> None:
    df = pd.DataFrame(
        {"lon": [value + 0.2 for value in range(n_groups)], "lat": 1.2}
    )
    train_df, test_df = _split(df, test_size=test_size)

    assert len(_grid_keys(test_df)) == expected
    assert len(_grid_keys(train_df)) == n_groups - expected
    _assert_core_split_invariants(train_df, test_df)


def test_region_split_stratifies_each_region_when_possible(
    two_region_path: Path,
) -> None:
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 2.2, 10.2, 11.2, 12.2],
            "lat": [1.2] * 6,
        }
    )

    train_df, test_df = _split(
        df,
        region_path=two_region_path,
        region_col="region",
        test_size=1,
    )
    train_regions = train_df["lon"].map(lambda lon: "A" if lon < 10 else "B")
    test_regions = test_df["lon"].map(lambda lon: "A" if lon < 10 else "B")

    assert set(train_regions) == {"A", "B"}
    assert set(test_regions) == {"A", "B"}
    assert test_df.loc[test_regions == "A", "lon"].nunique() == 1
    assert test_df.loc[test_regions == "B", "lon"].nunique() == 1
    _assert_core_split_invariants(train_df, test_df)


@pytest.mark.parametrize(
    ("tiny_lons", "test_size", "warning"),
    [
        ([0.2], 1, "single spatial grid"),
        ([0.2, 1.2], 2, "would leave an empty split"),
    ],
)
def test_region_split_assigns_unsplittable_region_to_test(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    *,
    tiny_lons: list[float],
    test_size: int,
    warning: str,
) -> None:
    region_path = _write_regions(
        tmp_path,
        [
            ("Tiny", _rectangle_polygon(0, 0, 5, 5)),
            ("Wide", _rectangle_polygon(10, 0, 20, 5)),
        ],
    )
    df = pd.DataFrame(
        {
            "lon": [*tiny_lons, 10.2, 11.2, 12.2],
            "lat": [1.2] * (len(tiny_lons) + 3),
        }
    )

    train_df, test_df = _split(
        df,
        region_path=region_path,
        region_col="region",
        test_size=test_size,
    )

    _assert_warning_logged(caplog, warning)
    assert train_df["lon"].tolist()
    assert test_df["lon"].tolist()
    assert set(tiny_lons).isdisjoint(train_df["lon"])
    assert set(tiny_lons).issubset(test_df["lon"])
    _assert_core_split_invariants(train_df, test_df)


def test_region_split_drops_unmatched_grids_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    region_path = _write_regions(
        tmp_path, [("Region_A", _rectangle_polygon(0, 0, 10, 10))]
    )
    df = pd.DataFrame(
        {
            "lon": [1.2, 2.2, 30.2],
            "lat": [1.2, 1.2, 1.2],
        },
        index=["matched_a", "matched_b", "unmatched"],
    )

    train_df, test_df = _split(
        df,
        region_path=region_path,
        region_col="region",
        test_size=1,
    )

    _assert_warning_logged(caplog, "unmatched")
    combined = _combined(train_df, test_df)
    assert combined.index.tolist() == ["matched_a", "matched_b"]
    _assert_core_split_invariants(train_df, test_df)


def test_preserves_user_columns_named_like_old_bookkeeping(
    many_grid_df: pd.DataFrame,
) -> None:
    df = many_grid_df.assign(
        spatial_group="user-owned-group",
        assigned_region="user-owned-region",
    )
    train_df, test_df = _split(df)
    combined = _combined(train_df, test_df)
    assert set(combined["spatial_group"]) == {"user-owned-group"}
    assert set(combined["assigned_region"]) == {"user-owned-region"}


@pytest.mark.parametrize("keep_grid_id", [False, True])
@pytest.mark.parametrize("regional", [False, True])
def test_preserves_nonconflicting_user_columns(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
    keep_grid_id: bool,
    regional: bool,
) -> None:
    baseline = many_grid_df.assign(label="a")
    df = baseline.assign(
        _spatialsplit_internal_id=baseline["sample_id"],
        _spatialsplit_projection_order=baseline["value"],
        _spatialsplit_center_x=baseline["lon"],
        _spatialsplit_center_y=baseline["lat"],
        _spatialsplit_grid_min_x=baseline["sample_id"],
        _spatialsplit_grid_min_y=baseline["value"],
        _spatialsplit_grid_max_x=baseline["lon"],
        _spatialsplit_grid_max_y=baseline["lat"],
    )
    original = df.copy(deep=True)
    splitter = settings(
        grid_size=1.0,
        region_path=two_region_path if regional else None,
        region_col="region" if regional else None,
    )
    expected_split = split_with(
        splitter,
        baseline,
        "lon",
        "lat",
        test_size=0.4,
        keep_grid_id=keep_grid_id,
    )
    actual_split = split_with(
        splitter, df, "lon", "lat", test_size=0.4, keep_grid_id=keep_grid_id
    )
    for actual, expected in zip(actual_split, expected_split, strict=True):
        pd.testing.assert_frame_equal(
            actual.drop(columns="grid_id", errors="ignore"),
            original.loc[expected.index],
        )
        if keep_grid_id:
            pd.testing.assert_series_equal(
                actual["grid_id"], expected["grid_id"]
            )
    pd.testing.assert_series_equal(
        grid_ids_with(splitter, df, "lon", "lat"),
        grid_ids_with(splitter, baseline, "lon", "lat"),
    )
    pd.testing.assert_series_equal(
        folds_with(splitter, df, "lon", "lat", 4, "label"),
        folds_with(splitter, baseline, "lon", "lat", 4, "label"),
    )
    pd.testing.assert_frame_equal(df, original)


def test_preserves_user_grid_id_column_when_grid_id_output_disabled(
    many_grid_df: pd.DataFrame,
) -> None:
    df = many_grid_df.assign(grid_id="user-owned-grid")
    train_df, test_df = _split(df)
    combined = _combined(train_df, test_df)
    assert set(combined["grid_id"]) == {"user-owned-grid"}


def test_assign_folds_rejects_grid_count_smaller_than_n_splits() -> None:
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 2.2],
            "lat": [1.2, 1.2, 1.2],
            "label": ["a", "b", "a"],
        }
    )

    with pytest.raises(ValueError, match="fewer than n_splits"):
        _assign_folds(df, n_splits=4)


def test_uses_dataframe_index_without_dropping_original_column(
    many_grid_df: pd.DataFrame,
) -> None:
    df = many_grid_df.set_index("sample_id", drop=False)
    train_df, test_df = _split(df)
    assert train_df.index.name == "sample_id"
    assert test_df.index.name == "sample_id"
    assert "sample_id" in train_df.columns
    assert "sample_id" in test_df.columns


def test_drops_missing_coordinates_with_warning(
    many_grid_df: pd.DataFrame, caplog: pytest.LogCaptureFixture
) -> None:
    df = many_grid_df.copy()
    df.loc[0, "lon"] = None
    train_df, test_df = _split(df, drop_na_coords=True)
    _assert_warning_logged(caplog, "missing")
    assert 0 not in set(train_df.index) | set(test_df.index)


def test_drops_missing_labels_with_warning(
    many_grid_df: pd.DataFrame, caplog: pytest.LogCaptureFixture
) -> None:
    df = many_grid_df.assign(species="known")
    df.loc[0, "species"] = None

    train_df, test_df = _split(df, label_col="species")
    _assert_warning_logged(caplog, "missing labels")

    combined = _combined(train_df, test_df)
    assert 0 not in set(combined.index)
    assert combined["species"].isna().sum() == 0


def test_assign_folds_drops_missing_labels_and_coordinates_with_warnings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, None, 3.2],
            "lat": [1.2, 1.2, 1.2, 1.2],
            "label": ["a", None, "b", "b"],
        },
        index=["kept_a", "missing_label", "missing_coord", "kept_b"],
    )

    assignment = _assign_folds(df, n_splits=2)

    _assert_warning_logged(caplog, "missing labels")
    _assert_warning_logged(caplog, "missing lon/lat coordinates")
    assert assignment.index.tolist() == ["kept_a", "kept_b"]


def test_label_col_none_does_not_drop_missing_labels(
    many_grid_df: pd.DataFrame,
) -> None:
    df = many_grid_df.assign(species="known")
    df.loc[0, "species"] = None

    train_df, test_df = _split(df, label_col=None)

    combined = _combined(train_df, test_df)
    assert 0 in set(combined.index)
    assert combined["species"].isna().sum() == 1


def test_all_missing_labels_raise_after_warning(
    many_grid_df: pd.DataFrame, caplog: pytest.LogCaptureFixture
) -> None:
    df = many_grid_df.assign(species=None)

    with pytest.raises(ValueError, match="missing labels"):
        _split(df, label_col="species")
    _assert_warning_logged(caplog, "missing labels")


@pytest.mark.parametrize("invalid_lon", [999, None])
@pytest.mark.parametrize("drop_na_coords", [True, False])
def test_missing_label_rows_are_removed_before_coordinate_validation(
    many_grid_df: pd.DataFrame,
    caplog: pytest.LogCaptureFixture,
    invalid_lon: float | None,
    drop_na_coords: bool,
) -> None:
    df = many_grid_df.assign(species="known")
    df.loc[0, "species"] = None
    df.loc[0, "lon"] = invalid_lon

    train_df, test_df = _split(
        df, label_col="species", drop_na_coords=drop_na_coords
    )
    _assert_warning_logged(caplog, "Dropped 1 rows with missing labels")
    assert "missing lon/lat coordinates" not in caplog.text

    combined = _combined(train_df, test_df)
    assert 0 not in set(combined.index)


def test_missing_label_coordinate_rows_do_not_widen_surviving_coordinate_dtype(
    caplog: pytest.LogCaptureFixture,
) -> None:
    df = pd.DataFrame(
        {
            "lon": [0, 1, 2, 3, "18446744073709551615"],
            "lat": [0, 0, 0, 0, 0],
            "species": ["known", "known", "known", "known", None],
        }
    )

    train_df, test_df = _split(df, label_col="species")
    _assert_warning_logged(caplog, "missing labels")

    combined = _combined(train_df, test_df)
    assert combined.index.tolist() == [0, 1, 2, 3]
    assert combined["lon"].dtype == "int64"


def test_assign_folds_spreads_multiclass_labels_when_possible() -> None:
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 2.2, 3.2, 4.2, 5.2, 6.2, 7.2, 8.2],
            "lat": [1.2] * 9,
            "label": ["a", "b", "c", "a", "b", "c", "a", "b", "c"],
        }
    )

    assignment = _assign_folds(df, n_splits=3, random_state=7)
    labels_by_fold = (
        df.assign(fold=assignment).groupby("fold")["label"].agg(set)
    )

    assert set(labels_by_fold.index) == {0, 1, 2}
    assert labels_by_fold.map(lambda labels: labels == {"a", "b", "c"}).all()


def test_assign_folds_warns_when_class_cannot_cover_every_fold(
    caplog: pytest.LogCaptureFixture,
) -> None:
    df = pd.DataFrame(
        {
            "lon": [0.2, 0.3, 0.4, 1.2, 2.2, 3.2, 4.2],
            "lat": [1.2] * 7,
            "label": ["rare"] * 3 + ["common"] * 4,
        }
    )

    assignment = _assign_folds(df, n_splits=3)
    _assert_warning_logged(caplog, "fewer spatial grids")
    _assert_warning_logged(caplog, "cannot cover every fold: ['rare']")

    assert set(assignment) == {0, 1, 2}


def test_assign_folds_region_aware_balances_each_region_across_global_folds(
    two_region_path: Path,
) -> None:
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 2.2, 10.2, 11.2, 12.2],
            "lat": [1.2] * 6,
            "label": ["a", "b", "a", "a", "b", "a"],
        }
    )

    assignment = _assign_folds(
        df,
        n_splits=3,
        region_path=two_region_path,
        region_col="region",
    )
    combined = df.assign(fold=assignment)
    matched_region = combined["lon"].map(
        lambda lon: "Region_A" if lon < 10 else "Region_B"
    )
    regions_by_fold = (
        combined.assign(matched_region=matched_region)
        .groupby("fold")["matched_region"]
        .agg(set)
    )

    assert set(assignment) == {0, 1, 2}
    assert regions_by_fold.map(
        lambda regions: regions == {"Region_A", "Region_B"}
    ).all()


def test_assign_folds_region_aware_warns_when_region_has_too_few_grids(
    two_region_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    df = pd.DataFrame(
        {
            "lon": [0.2, 10.2, 11.2, 12.2],
            "lat": [1.2, 1.2, 1.2, 1.2],
            "label": ["a", "a", "b", "a"],
        }
    )

    assignment = _assign_folds(
        df,
        n_splits=3,
        region_path=two_region_path,
        region_col="region",
    )
    _assert_warning_logged(caplog, "fewer than n_splits")

    assert set(assignment) == {0, 1, 2}


def test_assign_folds_region_aware_drops_unmatched_grids_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    region_path = _write_regions(
        tmp_path, [("Region_A", _rectangle_polygon(0, 0, 10, 10))]
    )
    df = pd.DataFrame(
        {
            "lon": [1.2, 2.2, 30.2],
            "lat": [1.2, 1.2, 1.2],
            "label": ["a", "b", "a"],
        },
        index=["matched_a", "matched_b", "unmatched"],
    )

    assignment = _assign_folds(
        df,
        n_splits=2,
        region_path=region_path,
        region_col="region",
    )
    _assert_warning_logged(caplog, "unmatched")

    assert assignment.index.tolist() == ["matched_a", "matched_b"]
    assert set(assignment) == {0, 1}


def test_points_in_same_grid_stay_in_same_split() -> None:
    df = pd.DataFrame(
        {
            "lon": [0.2, 0.8, 2.2],
            "lat": [1.3, 1.7, 1.3],
        }
    )
    train_df, test_df = _split(df, test_size=1)
    train_indices = set(train_df.index)
    test_indices = set(test_df.index)
    same_grid_in_train = {0, 1}.issubset(train_indices)

    assert same_grid_in_train or {0, 1}.issubset(test_indices)
    assert (2 in train_indices) != same_grid_in_train


def test_grid_boundary_points_follow_floor_rule() -> None:
    df = pd.DataFrame({"lon": [0.0, 1.0], "lat": [1.0, 1.0]})
    grid_ids = grid_ids_with(
        settings(grid_size=1.0), df, lon_col="lon", lat_col="lat"
    )
    assert grid_ids.tolist() == ["180_91", "181_91"]


def test_buffer_distance_filters_training_and_test_grid_edges(
    caplog: pytest.LogCaptureFixture,
) -> None:
    df = pd.DataFrame(
        {
            "sample_id": [
                "train-left-edge",
                "train-interior",
                "test-left-edge",
                "test-exact-buffer",
                "test-interior",
            ],
            "lon": [0.0625, 0.50, 1.0625, 1.125, 1.50],
            "lat": 0.50,
        }
    )

    train_df, test_df = split_with(
        settings(grid_size=1.0),
        df,
        lon_col="lon",
        lat_col="lat",
        test_size=1,
        random_state=42,
        buffer_distance=0.125,
        keep_grid_id=True,
    )
    _assert_warning_logged(caplog, "Dropped 2 rows")

    assert set(train_df["sample_id"]) == {"train-interior"}
    assert set(test_df["sample_id"]) == {"test-exact-buffer", "test-interior"}
    assert set(test_df["grid_id"]) == {"181_90"}


def test_buffer_distance_filters_all_four_edges_without_adjacency_checks(
    caplog: pytest.LogCaptureFixture,
) -> None:
    df = pd.DataFrame(
        [
            {"sample_id": f"{grid}-{name}", "lon": grid + x, "lat": grid + y}
            for grid in (0, 1, 4)
            for name, x, y in (
                ("left-edge", 0.0625, 0.5),
                ("right-edge", 0.9375, 0.5),
                ("bottom-edge", 0.5, 0.0625),
                ("top-edge", 0.5, 0.9375),
                ("at-left", 0.125, 0.5),
                ("at-right", 0.875, 0.5),
                ("at-bottom", 0.5, 0.125),
                ("at-top", 0.5, 0.875),
                ("center", 0.5, 0.5),
            )
        ]
    )

    train_df, test_df = split_with(
        settings(grid_size=1.0),
        df,
        lon_col="lon",
        lat_col="lat",
        test_size=2,
        random_state=42,
        buffer_distance=0.125,
    )
    _assert_warning_logged(caplog, "Dropped 12 rows")

    assert len(train_df) == 5
    assert len(test_df) == 10
    pd.testing.assert_frame_equal(
        _combined(train_df, test_df),
        df.loc[~df["sample_id"].str.endswith("edge")],
    )


def test_buffer_distance_warns_when_at_least_half_grid_size(
    caplog: pytest.LogCaptureFixture,
) -> None:
    df = pd.DataFrame(
        {
            "lon": [0.50, 1.49, 1.50, 1.51],
            "lat": [0.50, 0.50, 0.50, 0.50],
        }
    )

    train_df, test_df = split_with(
        settings(grid_size=1.0),
        df,
        lon_col="lon",
        lat_col="lat",
        test_size=1,
        random_state=42,
        buffer_distance=0.50,
    )
    _assert_warning_logged(caplog, "half the grid size")

    assert not train_df.empty
    assert not test_df.empty
    assert set(test_df["lon"]) == {1.50}


@pytest.mark.parametrize("regional", [False, True])
@pytest.mark.parametrize(
    ("buffer_distance", "offset"), [(0.125, 0.0625), (0.625, 0.5)]
)
def test_buffer_distance_reports_all_rows_removed_before_region_lookup(
    caplog, tmp_path, *, regional, buffer_distance, offset
) -> None:
    df = pd.DataFrame({"lon": [offset, 1 + offset], "lat": 0.5})

    with pytest.raises(ValueError, match="grid-edge buffer filtering"):
        split_with(
            settings(
                grid_size=1.0,
                region_path=tmp_path / "missing.parquet" if regional else None,
                region_col="region" if regional else None,
            ),
            df,
            lon_col="lon",
            lat_col="lat",
            test_size=1,
            random_state=42,
            buffer_distance=buffer_distance,
        )
    _assert_warning_logged(caplog, "Dropped 2 rows")
    if buffer_distance > 0.5:
        _assert_warning_logged(caplog, "half the grid size")


def test_buffer_removes_empty_grids_before_regions_and_split(
    tmp_path, monkeypatch
):
    source = pd.DataFrame(
        {"lon": [0.5, 1.0625, 2.5, 3.5, 4.5], "lat": 0.5, "label": "a"}
    )
    observed_bounds = []

    def regions(table, **kwargs):
        observed_bounds.extend(
            table[
                [
                    "_spatialsplit_grid_min_x",
                    "_spatialsplit_grid_min_y",
                    "_spatialsplit_grid_max_x",
                    "_spatialsplit_grid_max_y",
                ]
            ]
            .to_numpy()
            .tolist()
        )
        return _assign_regions(table, **kwargs)

    monkeypatch.setattr(split_module, "_assign_regions", regions)
    train, test = split_module.spatialsplit(
        source,
        "lon",
        "lat",
        grid_size=1,
        label_col="label",
        n_splits=2,
        test_size=0.5,
        buffer_distance=0.125,
        region_path=_write_regions(
            tmp_path, [("A", _rectangle_polygon(0, 0, 5, 1))]
        ),
        region_col="region",
    )

    assert observed_bounds == [
        [0, 0, 1, 1],
        [2, 0, 3, 1],
        [3, 0, 4, 1],
        [4, 0, 5, 1],
    ]
    assert len(train) == len(test) == 2
    assert set(train.index) | set(test.index) == {0, 2, 3, 4}
    assert train["fold"].nunique() == 2


@pytest.mark.parametrize("crs", [None, 3035])
def test_buffer_distance_separates_test_and_training_folds(crs):
    scale = 1 if crs is None else 10000
    setback = scale / 8
    margin = 0 if crs is None else 1
    points = np.array(
        [
            (grid_x * scale + x, grid_y * scale + y)
            for grid_x in range(4)
            for grid_y in range(3)
            for x, y in (
                (setback + margin, setback + margin),
                (setback + margin, scale - setback - margin),
                (scale - setback - margin, setback + margin),
                (scale - setback - margin, scale - setback - margin),
                (setback / 2, scale / 2),
            )
        ]
    )
    if crs is not None:
        points += (4000000, 3000000)
    source = pd.DataFrame(points, columns=["lon", "lat"]).assign(label="a")
    if crs is not None:
        source[["lon", "lat"]] = np.column_stack(
            Transformer.from_crs(crs, 4326, always_xy=True).transform(
                source["lon"], source["lat"]
            )
        )
    train, test = split_module.spatialsplit(
        source,
        "lon",
        "lat",
        grid_size=scale,
        label_col="label",
        n_splits=3,
        crs=crs,
        buffer_distance=setback,
        test_size=0.25,
        keep_grid_id=True,
    )
    retained = pd.concat([train, test])
    coordinates = (
        retained[["lon", "lat"]].to_numpy()
        if crs is None
        else _project_points(retained, crs).to_numpy()
    )
    roles = retained["fold"].fillna(-1).to_numpy()
    distances = np.linalg.norm(
        coordinates[:, None, :] - coordinates[None, :, :], axis=2
    )

    assert len(train) == 36
    assert len(test) == 12
    assert set(retained.index) == {
        index for index in range(60) if index % 5 != 4
    }
    assert train["fold"].nunique() == 3
    assert train.groupby("grid_id")["fold"].nunique().eq(1).all()
    assert (
        distances[roles[:, None] != roles[None, :]].min() >= 2 * setback - 1e-5
    )


def test_buffer_distance_emits_no_drop_warning_when_no_rows_filtered(
    caplog: pytest.LogCaptureFixture,
) -> None:
    df = pd.DataFrame(
        {
            "lon": [0.50, 1.50],
            "lat": [0.50, 0.50],
        }
    )

    train_df, test_df = split_with(
        settings(grid_size=1.0),
        df,
        lon_col="lon",
        lat_col="lat",
        test_size=1,
        random_state=42,
        buffer_distance=0.10,
    )

    assert not train_df.empty
    assert not test_df.empty
    assert not any(
        "Dropped" in record.getMessage() for record in caplog.records
    )


def test_lon_lat_max_values_are_clamped_to_last_valid_grid() -> None:
    df = pd.DataFrame(
        {"lon": [178.9, 179.9, 180.0], "lat": [88.9, 89.9, 90.0]}
    )
    grid_ids = grid_ids_with(
        settings(grid_size=1.0), df, lon_col="lon", lat_col="lat"
    )
    assert grid_ids.tolist() == ["358_178", "359_179", "359_179"]


@pytest.mark.parametrize(
    ("lons", "lats", "test_size"),
    [
        ([179.9, 180.0], [89.9, 90.0], 1),
        ([0.2, 1.2], [0.2, 0.2], 2),
    ],
)
def test_rejects_empty_final_train_or_test(lons, lats, test_size) -> None:
    df = pd.DataFrame({"lon": lons, "lat": lats})
    with pytest.raises(ValueError, match="train_df=0"):
        split_with(
            settings(grid_size=1.0),
            df,
            lon_col="lon",
            lat_col="lat",
            test_size=test_size,
        )


def test_nonpositive_test_size_keeps_global_empty_split_error() -> None:
    df = pd.DataFrame({"lon": [0.2, 1.2], "lat": [0.2, 0.2]})
    with pytest.raises(
        ValueError, match="test_size=0 would leave an empty split"
    ):
        _split(df, test_size=0)


@pytest.mark.parametrize("method_name", ["assign_grid_ids", "assign_folds"])
def test_assignment_methods_skip_singleton_group_counts(
    method_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = pd.DataFrame(
        {"lon": [0.2, 1.2, 2.2], "lat": [1.2, 1.2, 1.2], "label": ["a"] * 3}
    )
    splitter = settings(grid_size=1.0)

    def fail_value_counts(*_args: object, **_kwargs: object) -> object:
        raise AssertionError(
            "value_counts should not run for fold preparation"
        )

    monkeypatch.setattr(pd.Series, "value_counts", fail_value_counts)
    options = (
        {"label_col": "label", "n_splits": 2}
        if method_name == "assign_folds"
        else {}
    )
    METHODS[method_name](
        splitter,
        data,
        lon_col="lon",
        lat_col="lat",
        **options,
    )


def test_warns_when_test_contains_labels_absent_from_train(
    many_grid_df: pd.DataFrame, caplog: pytest.LogCaptureFixture
) -> None:
    baseline_train, baseline_test = _split(many_grid_df)
    df = many_grid_df.assign(species="shared")
    df.loc[baseline_test.index[0], "species"] = "test_only"

    assert not baseline_train.empty
    _split(df, label_col="species")
    _assert_warning_logged(
        caplog, "test labels contain values absent from train"
    )
    _assert_warning_logged(caplog, "test_only")


def test_does_not_warn_for_train_only_labels(
    many_grid_df: pd.DataFrame, caplog: pytest.LogCaptureFixture
) -> None:
    baseline_train, _ = _split(many_grid_df)
    df = many_grid_df.assign(species="shared")
    df.loc[baseline_train.index[0], "species"] = "train_only"

    _split(df, label_col="species")

    assert not any(
        "test labels" in record.getMessage() for record in caplog.records
    )


def test_projected_crs_split_uses_meter_grid() -> None:
    df = pd.DataFrame(
        {
            "lon": [0.2, 0.3, 1.2, 10.2, 10.3, 11.2],
            "lat": [1.2, 1.3, 1.2, 1.2, 1.3, 1.2],
        }
    )

    train_df, test_df = _split(
        df,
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


def test_assign_folds_projected_crs_uses_projected_grid_coordinates() -> None:
    df = pd.DataFrame(
        {
            "lon": [0.0, 0.02, 10.0, 10.02],
            "lat": [50.0, 50.0, 50.0, 50.0],
            "label": ["a", "b", "a", "b"],
        }
    )
    projected = _project_points(df[["lon", "lat"]], crs=3035)
    grid_keys = (
        (projected["x"] / 10_000).map(math.floor).astype(str)
        + "_"
        + (projected["y"] / 10_000).map(math.floor).astype(str)
    )

    assignment = _assign_folds(df, grid_size=10_000, crs=3035, n_splits=2)
    fold_counts_per_grid = (
        pd.DataFrame({"grid": grid_keys, "fold": assignment})
        .groupby("grid")["fold"]
        .nunique()
    )

    assert set(assignment) == {0, 1}
    assert fold_counts_per_grid.max() == 1


def test_projected_preparation_preserves_non_default_index_alignment() -> None:
    df = pd.DataFrame(
        {
            "lon": [10.2, 0.2, 11.2, 1.2],
            "lat": [1.2, 1.2, 1.2, 1.2],
        },
        index=[30, 10, 40, 20],
    )
    original = df.copy(deep=True)
    splitter = settings(grid_size=100_000, crs=3857)
    grid_ids = grid_ids_with(splitter, df, lon_col="lon", lat_col="lat")
    expected = _project_points(df[["lon", "lat"]], crs=3857)
    expected.index = df.index
    expected_ids = (
        (expected["x"] / 100_000).map(math.floor).astype(str)
        + "_"
        + (expected["y"] / 100_000).map(math.floor).astype(str)
    ).rename("grid_id")
    pd.testing.assert_series_equal(grid_ids, expected_ids)
    pd.testing.assert_frame_equal(df, original, check_exact=True)


def test_reused_splitter_keeps_grid_ids_stable() -> None:
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 2.2, 10.2, 11.2, 12.2],
            "lat": [1.2] * 6,
        }
    )
    splitter = settings(grid_size=1.0)

    train_df, test_df = split_with(
        splitter,
        df,
        lon_col="lon",
        lat_col="lat",
        test_size=1,
        keep_grid_id=True,
        random_state=7,
    )
    subset_train, subset_test = split_with(
        splitter,
        pd.concat([train_df, test_df]).sort_index().drop(columns=["grid_id"]),
        lon_col="lon",
        lat_col="lat",
        test_size=1,
        keep_grid_id=True,
        random_state=9,
    )

    first_ids = pd.concat([train_df, test_df]).sort_index()["grid_id"]
    second_ids = pd.concat([subset_train, subset_test]).sort_index()["grid_id"]
    pd.testing.assert_series_equal(first_ids, second_ids)


def test_output_fields_and_row_counts(
    many_grid_df: pd.DataFrame,
) -> None:
    train_df, test_df = _split(many_grid_df)
    combined = _combined(train_df, test_df)
    assert set(many_grid_df.columns).issubset(combined.columns)
    assert not {
        "_spatialsplit_x",
        "_spatialsplit_y",
        "_spatialsplit_x_bin",
        "_spatialsplit_y_bin",
        "_spatialsplit_group",
        "_spatialsplit_region",
        "grid_id",
        "spatial_group",
        "assigned_region",
    }.intersection(combined.columns)
    assert len(train_df) + len(test_df) == len(many_grid_df)


def test_keep_grid_id_outputs_public_grid_column(
    many_grid_df: pd.DataFrame,
) -> None:
    train_df, test_df = _split(many_grid_df, keep_grid_id=True)
    combined = _combined(train_df, test_df)

    assert "grid_id" in train_df.columns
    assert "grid_id" in test_df.columns
    assert set(combined["grid_id"]) == _grid_keys(combined)
    assert set(train_df["grid_id"]).isdisjoint(test_df["grid_id"])
    assert not {
        "_spatialsplit_x",
        "_spatialsplit_y",
        "_spatialsplit_x_bin",
        "_spatialsplit_y_bin",
        "_spatialsplit_group",
        "_spatialsplit_region",
    }.intersection(combined.columns)


def test_same_random_state_is_reproducible(
    many_grid_df: pd.DataFrame,
) -> None:
    train_1, test_1 = _split(many_grid_df, random_state=7)
    train_2, test_2 = _split(many_grid_df, random_state=7)
    assert list(train_1.index) == list(train_2.index)
    assert list(test_1.index) == list(test_2.index)


def test_different_random_state_can_change_split(
    many_grid_df: pd.DataFrame,
) -> None:
    train_1, test_1 = _split(many_grid_df, random_state=7)
    train_2, test_2 = _split(many_grid_df, random_state=9)
    assert list(train_1.index) != list(train_2.index) or list(
        test_1.index
    ) != list(test_2.index)


def test_function_contract_and_no_custom_classes():
    tree = ast.parse(Path(split_module.__file__).read_text(encoding="utf-8"))
    assert not any(isinstance(node, ast.ClassDef) for node in ast.walk(tree))
    assert not hasattr(split_module, "SpatialSplitter")
    parameters = inspect.signature(split_module.spatialsplit).parameters
    assert list(parameters) == [
        "df",
        "lon_col",
        "lat_col",
        "grid_size",
        "label_col",
        "n_splits",
        "kwargs",
    ]
    assert parameters["n_splits"].default == 10
    assert parameters["kwargs"].kind == inspect.Parameter.VAR_KEYWORD


def test_public_result_matches_frozen_legacy_example():
    data = pd.DataFrame(
        dict(
            lon=[i + 0.2 for i in range(12)],
            lat=[1.2] * 12,
            label=["a", "b"] * 6,
        ),
        index=pd.Index(range(100, 112), name="sample_id"),
    )
    original = data.copy(deep=True)
    train, test = split_module.spatialsplit(
        data,
        "lon",
        "lat",
        grid_size=1,
        label_col="label",
        n_splits=3,
        test_size=0.25,
        random_state=42,
        buffer_distance=None,
    )
    expected_train = original.loc[
        [100, 101, 102, 104, 105, 106, 107, 108, 111]
    ]
    expected_train = expected_train.assign(
        fold=pd.Series(
            [2, 1, 2, 0, 2, 0, 0, 1, 1],
            index=expected_train.index,
            dtype="int64",
        )
    )
    pd.testing.assert_frame_equal(train, expected_train, check_exact=True)
    pd.testing.assert_frame_equal(
        test, original.loc[[103, 109, 110]], check_exact=True
    )
    pd.testing.assert_frame_equal(data, original, check_exact=True)


@pytest.mark.parametrize("regional", [False, True])
def test_public_call_prepares_once_and_folds_only_training_rows(
    many_grid_df, two_region_path, monkeypatch, regional
):
    source = many_grid_df.assign(label="a")
    counts = {"prepare": 0, "regions": 0}
    old_prepare = _prepare_data
    old_regions = _assign_regions
    old_folds = assign_prepared_folds
    folded_indices = []

    def prepare(*args, **kwargs):
        counts["prepare"] += 1
        return old_prepare(*args, **kwargs)

    def regions(*args, **kwargs):
        counts["regions"] += 1
        return old_regions(*args, **kwargs)

    def folds(data, *args, **kwargs):
        folded_indices.extend(data.index.tolist())
        return old_folds(data, *args, **kwargs)

    monkeypatch.setattr(split_module, "_prepare_data", prepare)
    monkeypatch.setattr(split_module, "_assign_regions", regions)
    monkeypatch.setattr(split_module, "_assign_folds", folds)
    train, test = split_module.spatialsplit(
        source,
        "lon",
        "lat",
        grid_size=1,
        label_col="label",
        n_splits=2,
        region_path=two_region_path if regional else None,
        region_col="region" if regional else None,
        test_size=0.4,
    )
    assert counts == {"prepare": 1, "regions": int(regional)}
    assert folded_indices == train.index.tolist()
    assert set(folded_indices).isdisjoint(test.index)
    assert train["fold"].dtype == "int64"
    assert list(train.columns) == [*source.columns, "fold"]
    assert list(test.columns) == list(source.columns)


def test_custom_fold_column_preserves_existing_user_fold(many_grid_df):
    source = many_grid_df.assign(label="a", fold="user-owned")
    train, test = split_module.spatialsplit(
        source,
        "lon",
        "lat",
        grid_size=1,
        label_col="label",
        n_splits=2,
        fold_col="cv",
    )
    assert train["fold"].eq("user-owned").all()
    assert test["fold"].eq("user-owned").all()
    assert train["cv"].dtype == "int64"
    assert "cv" not in test
    with pytest.raises(ValueError, match="already exists"):
        split_module.spatialsplit(
            source, "lon", "lat", grid_size=1, label_col="label", n_splits=2
        )


def test_public_defaults_keep_ten_training_folds():
    data = pd.DataFrame(
        dict(
            lon=[i + 0.2 for i in range(20)], lat=[1.2] * 20, label=["a"] * 20
        )
    )
    train, test = split_module.spatialsplit(
        data, "lon", "lat", grid_size=1, label_col="label"
    )
    assert sorted(train["fold"].unique()) == list(range(10))
    assert len(test) == 4


def test_independent_calls_keep_their_own_grid_configuration(many_grid_df):
    source = many_grid_df.assign(label="a")
    first = split_module.spatialsplit(
        source,
        "lon",
        "lat",
        grid_size=1,
        label_col="label",
        n_splits=2,
        keep_grid_id=True,
    )
    changed = split_module.spatialsplit(
        source,
        "lon",
        "lat",
        grid_size=0.5,
        label_col="label",
        n_splits=2,
        keep_grid_id=True,
    )
    repeated = split_module.spatialsplit(
        source,
        "lon",
        "lat",
        grid_size=1,
        label_col="label",
        n_splits=2,
        keep_grid_id=True,
    )
    for actual, expected in zip(repeated, first, strict=True):
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert set(first[0]["grid_id"]).isdisjoint(changed[0]["grid_id"])
