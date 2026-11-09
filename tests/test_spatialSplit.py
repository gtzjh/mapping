from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import duckdb
import pandas as pd
import pytest

import model0.utils.spatialSplit
from model0.utils.spatialSplit import _build_fold_grid_metadata
from model0.utils.spatialSplit import SpatialSplitter

split_module = model0.utils.spatialSplit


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
    filename: str = "regions.geojson",
) -> Path:
    region_geojson: dict[str, object] = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {region_col: name},
                "geometry": geometry,
            }
            for name, geometry in regions
        ],
    }
    if crs is not None:
        region_geojson["crs"] = {"type": "name", "properties": {"name": crs}}
    path = tmp_path / filename
    path.write_text(json.dumps(region_geojson), encoding="utf-8")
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
    return SpatialSplitter(
        grid_size=grid_size,
        crs=crs,
        region_path=region_path,
        region_col=region_col,
    ).split(df, **kwargs)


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
    return SpatialSplitter(
        grid_size=grid_size,
        crs=crs,
        region_path=region_path,
        region_col=region_col,
    ).assign_folds(df, **kwargs)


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


def test_public_api_exposes_spatial_splitter_only() -> None:
    assert hasattr(split_module, "SpatialSplitter")
    assert not hasattr(split_module, "train_test_spatialsplit")


def test_spatial_splitter_constructor_owns_grid_and_region_definition() -> (
    None
):
    signature = inspect.signature(SpatialSplitter)
    assert list(signature.parameters) == [
        "grid_size",
        "crs",
        "region_path",
        "region_col",
    ]
    assert signature.parameters["crs"].default is None
    assert signature.parameters["region_path"].default is None
    assert signature.parameters["region_col"].default is None


def test_spatial_split_method_exposes_per_split_options() -> None:
    signature = inspect.signature(SpatialSplitter.split)
    assert list(signature.parameters) == [
        "self",
        "df",
        "lon_col",
        "lat_col",
        "test_size",
        "random_state",
        "label_col",
        "keep_grid_id",
        "drop_na_coords",
        "buffer_distance",
    ]
    assert "grid_size" not in signature.parameters
    assert "crs" not in signature.parameters
    assert "group" not in signature.parameters
    assert signature.parameters["label_col"].default is None
    assert signature.parameters["keep_grid_id"].default is False
    assert signature.parameters["drop_na_coords"].default is True
    assert signature.parameters["buffer_distance"].default is None


def test_assign_folds_method_exposes_fold_options() -> None:
    signature = inspect.signature(SpatialSplitter.assign_folds)
    assert list(signature.parameters) == [
        "self",
        "df",
        "lon_col",
        "lat_col",
        "n_splits",
        "label_col",
        "random_state",
        "drop_na_coords",
    ]
    assert signature.parameters["random_state"].default == 42
    assert signature.parameters["drop_na_coords"].default is True
    assert not hasattr(SpatialSplitter, "group_folds")


def test_assign_grid_ids_returns_index_aligned_stable_series() -> None:
    df = pd.DataFrame(
        {
            "lon": [2.2, 0.2, 1.2],
            "lat": [1.2, 1.2, 1.2],
        },
        index=pd.Index([30, 10, 20], name="sample_id"),
    )
    splitter = SpatialSplitter(grid_size=1.0)

    grid_ids = splitter.assign_grid_ids(df, lon_col="lon", lat_col="lat")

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

    grid_ids = SpatialSplitter(grid_size=1.0).assign_grid_ids(
        df, lon_col="lon", lat_col="lat"
    )

    pd.testing.assert_index_equal(grid_ids.index, index, exact=True)
    if isinstance(index, pd.DatetimeIndex):
        assert grid_ids.index.freq == index.freq


def test_assign_grid_ids_reuses_missing_coordinate_policy() -> None:
    df = pd.DataFrame(
        {"lon": [0.2, None, 1.2], "lat": [1.2, 1.2, 1.2]},
        index=[4, 5, 6],
    )
    splitter = SpatialSplitter(grid_size=1.0)

    grid_ids = splitter.assign_grid_ids(df, lon_col="lon", lat_col="lat")

    assert grid_ids.index.tolist() == [4, 6]
    with pytest.raises(ValueError, match="missing lon/lat"):
        splitter.assign_grid_ids(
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

    grid_ids = SpatialSplitter(grid_size=1.0).assign_grid_ids(
        df, lon_col="lon", lat_col="lat"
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


def test_rejects_non_dataframe() -> None:
    with pytest.raises(TypeError, match="DataFrame"):
        _split([])  # type: ignore[arg-type]


@pytest.mark.parametrize("missing_col", ["lon", "lat"])
def test_rejects_missing_coordinate_columns(
    many_grid_df: pd.DataFrame,
    missing_col: str,
) -> None:
    df = many_grid_df.drop(columns=[missing_col])
    with pytest.raises(ValueError, match=missing_col):
        _split(df)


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
    getattr(SpatialSplitter(grid_size=1.0), method_name)(
        df, lon_col="lon", lat_col="lat", **options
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


def test_rejects_missing_label_column(
    many_grid_df: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="species_missing"):
        _split(many_grid_df, label_col="species_missing")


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
    splitter = SpatialSplitter(
        grid_size=1.0,
        region_path=two_region_path if regional else None,
        region_col="region" if regional else None,
    )
    expected_split = splitter.split(
        baseline, "lon", "lat", test_size=0.4, keep_grid_id=keep_grid_id
    )
    actual_split = splitter.split(
        df, "lon", "lat", test_size=0.4, keep_grid_id=keep_grid_id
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
        splitter.assign_grid_ids(df, "lon", "lat"),
        splitter.assign_grid_ids(baseline, "lon", "lat"),
    )
    pd.testing.assert_series_equal(
        splitter.assign_folds(df, "lon", "lat", 4, "label"),
        splitter.assign_folds(baseline, "lon", "lat", 4, "label"),
    )
    pd.testing.assert_frame_equal(df, original)


def test_preserves_user_grid_id_column_when_grid_id_output_disabled(
    many_grid_df: pd.DataFrame,
) -> None:
    df = many_grid_df.assign(grid_id="user-owned-grid")
    train_df, test_df = _split(df)
    combined = _combined(train_df, test_df)
    assert set(combined["grid_id"]) == {"user-owned-grid"}


def test_rejects_user_grid_id_column_when_grid_id_output_enabled(
    many_grid_df: pd.DataFrame,
) -> None:
    df = many_grid_df.assign(grid_id="user-owned-grid")
    with pytest.raises(ValueError, match="grid_id"):
        _split(df, keep_grid_id=True)


@pytest.mark.parametrize(
    "reserved_name",
    [
        "_spatialsplit_x",
        "_spatialsplit_y",
        "_spatialsplit_x_bin",
        "_spatialsplit_y_bin",
        "_spatialsplit_group",
        "_spatialsplit_region",
    ],
)
def test_rejects_input_columns_that_use_internal_reserved_names(
    many_grid_df: pd.DataFrame,
    reserved_name: str,
) -> None:
    df = many_grid_df.assign(**{reserved_name: "existing"})
    with pytest.raises(ValueError, match=reserved_name):
        _split(df)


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


def test_accepts_lonlat_and_projected_grid_configurations() -> None:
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


def test_constructor_accepts_integer_grid_size() -> None:
    splitter = SpatialSplitter(grid_size=1)
    assert splitter.grid_size == 1.0
    assert isinstance(splitter.grid_size, float)


def test_rejects_missing_region_field(
    many_grid_df: pd.DataFrame, two_region_path: Path
) -> None:
    with pytest.raises(ValueError, match="region_col.*not found"):
        _split(many_grid_df, region_path=two_region_path, region_col="missing")


def test_uses_dataframe_index_without_dropping_original_column(
    many_grid_df: pd.DataFrame,
) -> None:
    df = many_grid_df.set_index("sample_id", drop=False)
    train_df, test_df = _split(df)
    assert train_df.index.name == "sample_id"
    assert test_df.index.name == "sample_id"
    assert "sample_id" in train_df.columns
    assert "sample_id" in test_df.columns


def test_rejects_non_unique_dataframe_index(
    many_grid_df: pd.DataFrame,
) -> None:
    df = many_grid_df.copy()
    df.index = [0] * len(df)
    with pytest.raises(ValueError, match="index"):
        _split(df)


def test_drops_missing_coordinates_with_warning(
    many_grid_df: pd.DataFrame, caplog: pytest.LogCaptureFixture
) -> None:
    df = many_grid_df.copy()
    df.loc[0, "lon"] = None
    train_df, test_df = _split(df, drop_na_coords=True)
    _assert_warning_logged(caplog, "missing")
    assert 0 not in set(train_df.index) | set(test_df.index)


def test_rejects_missing_coordinates_when_requested(
    many_grid_df: pd.DataFrame,
) -> None:
    df = many_grid_df.copy()
    df.loc[0, "lat"] = None
    with pytest.raises(ValueError, match="missing"):
        _split(df, drop_na_coords=False)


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


def test_assign_folds_rejects_geojson_with_only_feature_property_crs(
    tmp_path: Path,
) -> None:
    region_geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"region": "Region_A", "crs": "EPSG:4326"},
                "geometry": _rectangle_polygon(0, 0, 10, 10),
            },
            {
                "type": "Feature",
                "properties": {"region": "Region_B", "crs": "EPSG:4326"},
                "geometry": _rectangle_polygon(10, 0, 20, 10),
            },
        ],
    }
    region_path = tmp_path / "regions.geojson"
    region_path.write_text(json.dumps(region_geojson), encoding="utf-8")
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 10.2, 11.2],
            "lat": [1.2, 1.2, 1.2, 1.2],
            "label": ["a", "b", "a", "b"],
        }
    )

    with pytest.raises(ValueError, match="explicit CRS"):
        _assign_folds(
            df,
            n_splits=2,
            region_path=region_path,
            region_col="region",
        )


@pytest.mark.parametrize(
    "crs",
    [
        None,
        {"type": "name", "properties": {"name": "   "}},
    ],
)
def test_assign_folds_rejects_malformed_top_level_geojson_crs(
    tmp_path: Path,
    crs: object,
) -> None:
    region_geojson = {
        "type": "FeatureCollection",
        "crs": crs,
        "features": [
            {
                "type": "Feature",
                "properties": {"region": "Region_A"},
                "geometry": _rectangle_polygon(0, 0, 10, 10),
            },
            {
                "type": "Feature",
                "properties": {"region": "Region_B"},
                "geometry": _rectangle_polygon(10, 0, 20, 10),
            },
        ],
    }
    region_path = tmp_path / "regions.geojson"
    region_path.write_text(json.dumps(region_geojson), encoding="utf-8")
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 10.2, 11.2],
            "lat": [1.2, 1.2, 1.2, 1.2],
            "label": ["a", "b", "a", "b"],
        }
    )

    with pytest.raises(ValueError, match="explicit CRS"):
        _assign_folds(
            df,
            n_splits=2,
            region_path=region_path,
            region_col="region",
        )


@pytest.mark.parametrize(
    ("column", "value", "expected_message"),
    [
        ("lon", 181, "longitude"),
        ("lon", -181, "longitude"),
        ("lat", 91, "latitude"),
        ("lat", -91, "latitude"),
    ],
)
def test_rejects_out_of_range_coordinates(
    many_grid_df: pd.DataFrame,
    column: str,
    value: float,
    expected_message: str,
) -> None:
    df = many_grid_df.copy()
    df.loc[0, column] = value
    with pytest.raises(ValueError, match=expected_message):
        _split(df)


def test_rejects_non_numeric_coordinates(
    many_grid_df: pd.DataFrame,
) -> None:
    df = many_grid_df.copy()
    df["lon"] = df["lon"].astype(object)
    df.loc[0, "lon"] = "abc"
    with pytest.raises(ValueError, match="lon"):
        _split(df)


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
    grid_ids = SpatialSplitter(grid_size=1.0).assign_grid_ids(
        df, lon_col="lon", lat_col="lat"
    )
    assert grid_ids.tolist() == ["180_91", "181_91"]


def test_buffer_distance_filters_only_test_grid_edges(
    caplog: pytest.LogCaptureFixture,
) -> None:
    df = pd.DataFrame(
        {
            "sample_id": [
                "train-left-edge",
                "test-left-edge",
                "test-exact-buffer",
                "test-interior",
            ],
            "lon": [0.05, 1.05, 1.10, 1.50],
            "lat": [0.50, 0.50, 0.50, 0.50],
        }
    )

    train_df, test_df = SpatialSplitter(grid_size=1.0).split(
        df,
        lon_col="lon",
        lat_col="lat",
        test_size=1,
        random_state=42,
        buffer_distance=0.10,
        keep_grid_id=True,
    )
    _assert_warning_logged(caplog, "Dropped 1 test rows")

    assert "train-left-edge" in set(train_df["sample_id"])
    assert set(test_df["sample_id"]) == {"test-exact-buffer", "test-interior"}
    assert set(test_df["grid_id"]) == {"181_90"}


def test_buffer_distance_filters_all_four_edges_without_adjacency_checks(
    caplog: pytest.LogCaptureFixture,
) -> None:
    df = pd.DataFrame(
        {
            "sample_id": [
                "train-grid",
                "left-edge",
                "right-edge",
                "bottom-edge",
                "top-edge",
                "center",
                "isolated-test-left-edge",
                "isolated-test-center",
            ],
            "lon": [0.50, 1.05, 1.95, 1.50, 1.50, 1.50, 4.05, 4.50],
            "lat": [0.50, 1.50, 1.50, 1.05, 1.95, 1.50, 4.50, 4.50],
        }
    )

    train_df, test_df = SpatialSplitter(grid_size=1.0).split(
        df,
        lon_col="lon",
        lat_col="lat",
        test_size=2,
        random_state=42,
        buffer_distance=0.10,
    )
    _assert_warning_logged(caplog, "Dropped 5 test rows")

    assert "train-grid" in set(train_df["sample_id"])
    assert set(test_df["sample_id"]) == {"center", "isolated-test-center"}


def test_buffer_distance_warns_when_at_least_half_grid_size(
    caplog: pytest.LogCaptureFixture,
) -> None:
    df = pd.DataFrame(
        {
            "lon": [0.50, 1.49, 1.50, 1.51],
            "lat": [0.50, 0.50, 0.50, 0.50],
        }
    )

    train_df, test_df = SpatialSplitter(grid_size=1.0).split(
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


def test_buffer_distance_raises_when_all_test_rows_are_filtered(
    caplog: pytest.LogCaptureFixture,
) -> None:
    df = pd.DataFrame(
        {
            "lon": [0.50, 1.05],
            "lat": [0.50, 0.50],
        }
    )

    with pytest.raises(ValueError, match="test_df=0"):
        SpatialSplitter(grid_size=1.0).split(
            df,
            lon_col="lon",
            lat_col="lat",
            test_size=1,
            random_state=42,
            buffer_distance=0.10,
        )
    _assert_warning_logged(caplog, "Dropped 1 test rows")


def test_buffer_distance_emits_no_drop_warning_when_no_rows_filtered(
    caplog: pytest.LogCaptureFixture,
) -> None:
    df = pd.DataFrame(
        {
            "lon": [0.50, 1.50],
            "lat": [0.50, 0.50],
        }
    )

    train_df, test_df = SpatialSplitter(grid_size=1.0).split(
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
    grid_ids = SpatialSplitter(grid_size=1.0).assign_grid_ids(
        df, lon_col="lon", lat_col="lat"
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
        SpatialSplitter(grid_size=1.0).split(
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
    splitter = SpatialSplitter(grid_size=1.0)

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
    getattr(splitter, method_name)(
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
    splitter = SpatialSplitter(grid_size=100_000, crs=3857)
    grid_ids = splitter.assign_grid_ids(df, lon_col="lon", lat_col="lat")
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
    splitter = SpatialSplitter(grid_size=1.0)

    train_df, test_df = splitter.split(
        df,
        lon_col="lon",
        lat_col="lat",
        test_size=1,
        keep_grid_id=True,
        random_state=7,
    )
    subset_train, subset_test = splitter.split(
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
