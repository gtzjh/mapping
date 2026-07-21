from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import duckdb
import pandas as pd
import pytest

import model0.utils.spatialSplit as split_module
from model0.utils.spatialSplit import (
    SpatialSplitter,
    _add_projected_grid_coordinates_duckdb,
    _assign_region_by_grid_area_duckdb,
    _build_grid_polygon_table,
)


def _rectangle_polygon(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
) -> dict[str, object]:
    """Build a GeoJSON polygon for an axis-aligned rectangular region."""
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
    """Write region polygons to a temporary GeoJSON file and return its path."""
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
    """Return a two-region boundary file used by most split tests."""
    return _write_regions(
        tmp_path,
        [
            ("Region_A", _rectangle_polygon(0, 0, 10, 10)),
            ("Region_B", _rectangle_polygon(10, 0, 20, 10)),
        ],
    )


@pytest.fixture
def many_grid_df() -> pd.DataFrame:
    """Create a sample DataFrame that spans multiple spatial grids per region."""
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
    """Call SpatialSplitter.split with defaults that keep tests concise."""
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
    """Call SpatialSplitter.assign_folds with concise defaults."""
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


def _prepare_region_helper_data(
    df: pd.DataFrame,
    region_path: Path,
    *,
    grid_size: float = 1.0,
    crs: int | None = None,
    lon_col: str = "lon",
    lat_col: str = "lat",
    region_col: str = "region",
) -> tuple[SpatialSplitter, pd.DataFrame]:
    """Build a splitter and prepared data for region helper tests."""
    splitter = SpatialSplitter(
        grid_size=grid_size,
        crs=crs,
        region_path=region_path,
        region_col=region_col,
    )
    coordinate_values = split_module._validate_dataframe_contract(
        df,
        lon_col=lon_col,
        lat_col=lat_col,
        label_col=None,
        keep_grid_id=False,
        drop_na_coords=True,
    )
    data = split_module._prepare_input_dataframe(
        df,
        lon_col=lon_col,
        lat_col=lat_col,
        label_col=None,
        coordinate_values=coordinate_values,
    )
    return splitter, data


def _combined(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """Recombine split outputs and restore deterministic row ordering."""
    return pd.concat([train_df, test_df]).sort_index()


def _grid_keys(
    df: pd.DataFrame,
    *,
    x_origin: float = -180.0,
    y_origin: float = -90.0,
    grid_size: float = 1.0,
) -> set[str]:
    """Compute expected lon/lat grid keys from public lon/lat output columns."""
    x_bins = ((df["lon"] - x_origin) / grid_size).map(math.floor).astype(str)
    y_bins = ((df["lat"] - y_origin) / grid_size).map(math.floor).astype(str)
    return set(x_bins + "_" + y_bins)


def _project_points(points: pd.DataFrame, crs: int) -> pd.DataFrame:
    """Return projected x/y coordinates for lon/lat points using DuckDB spatial."""
    con = duckdb.connect(database=":memory:")
    try:
        split_module._load_duckdb_spatial(con)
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
    """Assert index and derived spatial-group separation between outputs."""
    assert set(train_df.index).isdisjoint(test_df.index)
    assert _grid_keys(train_df).isdisjoint(_grid_keys(test_df))


def _assert_warning_logged(caplog: pytest.LogCaptureFixture, message: str) -> None:
    """Assert that spatialSplit reported a warning containing ``message``."""
    assert any(
        record.name == split_module.__name__ and message in record.getMessage()
        for record in caplog.records
    )


def test_public_api_exposes_spatial_splitter_only() -> None:
    """Expose the reusable splitter and remove the old one-shot function."""
    assert hasattr(split_module, "SpatialSplitter")
    assert not hasattr(split_module, "train_test_spatialsplit")


def test_utils_package_lazily_exports_spatial_splitter() -> None:
    """Expose SpatialSplitter from model0.utils without the legacy function."""
    import model0.utils as utils

    assert "SpatialSplitter" not in utils.__dict__
    assert "SpatialSplitter" in utils.__all__
    assert "train_test_spatialsplit" not in utils.__all__
    assert utils.SpatialSplitter is SpatialSplitter
    assert not hasattr(utils, "train_test_spatialsplit")


def test_spatial_splitter_constructor_owns_grid_and_region_definition() -> None:
    """Keep reusable grid and optional region settings on the splitter constructor."""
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
    """Expose split-specific options without caller-provided group pools."""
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


def test_split_rejects_removed_group_keyword(many_grid_df: pd.DataFrame) -> None:
    """Reject removed caller-provided group pools at the split API boundary."""
    with pytest.raises(TypeError, match="group"):
        _split(many_grid_df, **{"group": "split_region"})


def test_assign_folds_method_exposes_fold_options() -> None:
    """Expose spatial fold assignment options without region path arguments."""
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
    """Expose prepared grid IDs without performing a train/test split."""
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


def test_assign_grid_ids_reuses_missing_coordinate_policy() -> None:
    """Keep returned IDs aligned to rows retained by spatial preparation."""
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


def test_assign_folds_returns_lightweight_assignment_series() -> None:
    """Return only original row index and integer spatial fold assignments."""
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
    assert set(assignment) == {0, 1}
    assert pd.api.types.is_integer_dtype(assignment)


@pytest.mark.parametrize(
    ("fold_assignment", "error_type", "match"),
    [
        (
            pd.DataFrame({"fold": [0, 1]}, index=[0, 1]),
            TypeError,
            "pandas Series",
        ),
        (
            pd.Series([0, 1], index=[0, 1], name="fold"),
            ValueError,
            "must be unnamed",
        ),
        (
            pd.Series([0, 1], index=[0, 0]),
            ValueError,
            "unique",
        ),
        (
            pd.Series([], dtype="int64"),
            ValueError,
            "empty",
        ),
        (
            pd.Series([0, None], index=[0, 1]),
            ValueError,
            "missing values",
        ),
    ],
)
def test_assign_folds_validates_assignment_series_before_return(
    fold_assignment: object,
    error_type: type[Exception],
    match: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate fold assignment shape and values at the assign_folds boundary."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2],
            "lat": [1.2, 1.2],
            "label": ["a", "b"],
        },
        index=[0, 1],
    )
    splitter = SpatialSplitter(grid_size=1.0)

    monkeypatch.setattr(
        split_module,
        "_expand_fold_assignments",
        lambda data, grid_folds: fold_assignment,
    )

    with pytest.raises(error_type, match=match):
        splitter.assign_folds(
            df,
            lon_col="lon",
            lat_col="lat",
            n_splits=2,
            label_col="label",
        )


def test_fold_grid_metadata_does_not_store_row_ids() -> None:
    """Keep fold metadata limited to assignment inputs."""
    data = pd.DataFrame(
        {
            "_spatialsplit_group": ["g0", "g1"],
            "_spatialsplit_region": [None, None],
            "_spatialsplit_internal_id": [10, 11],
            "label": ["a", "b"],
        }
    )

    metadata = split_module._build_fold_grid_metadata(
        data,
        label_col="label",
        n_splits=2,
        has_regions=False,
    )

    assert set(metadata.columns) == {
        "_spatialsplit_group",
        "_spatialsplit_region",
        "labels",
    }


def test_assign_folds_keeps_each_grid_in_one_fold_and_balances_grid_counts() -> None:
    """Assign each grid atomically and balance fold grid counts."""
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


@pytest.mark.parametrize(
    "hidden_parameter",
    [
        "index_col",
        "lon_origin",
        "lat_origin",
        "group_col",
        "assigned_region_col",
    ],
)
def test_rejects_hidden_configuration_keywords(
    many_grid_df: pd.DataFrame,
    hidden_parameter: str,
) -> None:
    """Reject formerly public internal parameters as unexpected keywords."""
    with pytest.raises(TypeError, match=hidden_parameter):
        _split(many_grid_df, **{hidden_parameter: "ignored"})


def test_rejects_non_dataframe() -> None:
    """Raise a type error when the input is not a DataFrame."""
    with pytest.raises(TypeError, match="DataFrame"):
        _split([])  # type: ignore[arg-type]


@pytest.mark.parametrize("missing_col", ["lon", "lat"])
def test_rejects_missing_coordinate_columns(
    many_grid_df: pd.DataFrame,
    missing_col: str,
) -> None:
    """Raise a value error when lon or lat columns are missing."""
    df = many_grid_df.drop(columns=[missing_col])
    with pytest.raises(ValueError, match=missing_col):
        _split(df)


def test_split_coerces_each_coordinate_column_once(
    many_grid_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate and prepare each coordinate column with one numeric coercion."""
    original = split_module.pd.to_numeric
    calls: list[str | None] = []

    def counting_to_numeric(value: object, *args: object, **kwargs: object) -> object:
        calls.append(getattr(value, "name", None))
        return original(value, *args, **kwargs)

    monkeypatch.setattr(split_module.pd, "to_numeric", counting_to_numeric)
    _split(many_grid_df)

    assert calls == ["lon", "lat"]


def test_rejects_missing_label_column(
    many_grid_df: pd.DataFrame,
) -> None:
    """Raise a value error when label_col is requested but missing."""
    with pytest.raises(ValueError, match="species_missing"):
        _split(many_grid_df, label_col="species_missing")


@pytest.mark.parametrize("label_col", ["", "   "])
def test_rejects_blank_label_col(
    many_grid_df: pd.DataFrame,
    label_col: str,
) -> None:
    """Raise a value error when label_col is blank."""
    with pytest.raises(ValueError, match="label_col"):
        _split(many_grid_df, label_col=label_col)


def test_group_none_splits_all_grids_globally(many_grid_df: pd.DataFrame) -> None:
    """Use one global split pool when no group column is requested."""
    train_df, test_df = _split(many_grid_df, test_size=2)

    assert test_df["lon"].nunique() == 2
    assert len(train_df) + len(test_df) == len(many_grid_df)
    _assert_core_split_invariants(train_df, test_df)


@pytest.mark.parametrize(
    ("n_groups", "test_size", "expected"),
    [(5, 2, 2), (5, 0.2, 1), (5, 0.21, 2)],
)
def test_test_group_count_uses_group_count_semantics(
    n_groups: int,
    test_size: int | float,
    expected: int,
) -> None:
    """Count requested test groups from integer and fractional sizes."""
    assert split_module._test_group_count(n_groups, test_size) == expected


def test_region_split_stratifies_each_region_when_possible(
    two_region_path: Path,
) -> None:
    """Split each region independently when every region has enough grids."""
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


def test_region_split_assigns_unsplittable_region_to_test(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Assign regions that cannot be split non-empty entirely to test."""
    region_path = _write_regions(
        tmp_path,
        [
            ("Tiny", _rectangle_polygon(0, 0, 5, 5)),
            ("Wide", _rectangle_polygon(10, 0, 20, 5)),
        ],
    )
    df = pd.DataFrame(
        {
            "lon": [0.2, 10.2, 11.2, 12.2],
            "lat": [1.2, 1.2, 1.2, 1.2],
        }
    )

    train_df, test_df = _split(
        df,
        region_path=region_path,
        region_col="region",
        test_size=1,
    )

    _assert_warning_logged(caplog, "single spatial grid")
    assert train_df["lon"].tolist()
    assert test_df["lon"].tolist()
    assert 0.2 not in set(train_df["lon"])
    assert 0.2 in set(test_df["lon"])
    _assert_core_split_invariants(train_df, test_df)


def test_region_split_drops_unmatched_grids_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Drop region-aware split rows whose grid-region overlap has no match."""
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


def test_integer_test_size_cannot_consume_all_global_groups(
    many_grid_df: pd.DataFrame,
) -> None:
    """Reject a global integer test_size that would leave no training grids."""
    with pytest.raises(ValueError, match="test_size"):
        _split(many_grid_df, test_size=10)


def test_preserves_user_columns_named_like_old_bookkeeping(
    many_grid_df: pd.DataFrame,
) -> None:
    """Keep user columns that share names with formerly public split columns."""
    df = many_grid_df.assign(
        spatial_group="user-owned-group",
        assigned_region="user-owned-region",
    )
    train_df, test_df = _split(df)
    combined = _combined(train_df, test_df)
    assert set(combined["spatial_group"]) == {"user-owned-group"}
    assert set(combined["assigned_region"]) == {"user-owned-region"}


def test_preserves_user_grid_id_column_when_grid_id_output_disabled(
    many_grid_df: pd.DataFrame,
) -> None:
    """Keep a user-owned grid_id column when public grid output is disabled."""
    df = many_grid_df.assign(grid_id="user-owned-grid")
    train_df, test_df = _split(df)
    combined = _combined(train_df, test_df)
    assert set(combined["grid_id"]) == {"user-owned-grid"}


def test_rejects_user_grid_id_column_when_grid_id_output_enabled(
    many_grid_df: pd.DataFrame,
) -> None:
    """Raise a value error instead of overwriting a user-owned grid_id column."""
    df = many_grid_df.assign(grid_id="user-owned-grid")
    with pytest.raises(ValueError, match="grid_id"):
        _split(df, keep_grid_id=True)


@pytest.mark.parametrize(
    "reserved_name",
    [
        "_spatialsplit_internal_id",
        "_spatialsplit_x",
        "_spatialsplit_y",
        "_spatialsplit_x_bin",
        "_spatialsplit_y_bin",
        "_spatialsplit_group",
        "_spatialsplit_region",
        "_spatialsplit_center_x",
        "_spatialsplit_center_y",
        "_spatialsplit_grid_min_x",
        "_spatialsplit_grid_min_y",
        "_spatialsplit_grid_max_x",
        "_spatialsplit_grid_max_y",
    ],
)
def test_rejects_input_columns_that_use_internal_reserved_names(
    many_grid_df: pd.DataFrame,
    reserved_name: str,
) -> None:
    """Raise a value error when user columns collide with internal names."""
    assert (
        split_module._ACTIVE_RESERVED_COLUMNS | split_module._LEGACY_RESERVED_COLUMNS
        == split_module._INTERNAL_RESERVED_COLUMNS
    )
    df = many_grid_df.assign(**{reserved_name: "existing"})
    with pytest.raises(ValueError, match=reserved_name):
        _split(df)


@pytest.mark.parametrize(
    ("test_size", "exception_type"),
    [
        (0, ValueError),
        (-1, ValueError),
        (1.0, ValueError),
        (0.0, ValueError),
        (math.nan, ValueError),
        (math.inf, ValueError),
        (-math.inf, ValueError),
        ("0.2", TypeError),
        (True, TypeError),
    ],
)
def test_rejects_invalid_test_size(
    many_grid_df: pd.DataFrame,
    test_size: object,
    exception_type: type[Exception],
) -> None:
    """Reject invalid test_size values with native exceptions."""
    with pytest.raises(exception_type, match="test_size"):
        _split(many_grid_df, test_size=test_size)


def test_assign_folds_rejects_grid_count_smaller_than_n_splits() -> None:
    """Raise when there are not enough grids for non-empty fold groups."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 2.2],
            "lat": [1.2, 1.2, 1.2],
            "label": ["a", "b", "a"],
        }
    )

    with pytest.raises(ValueError, match="fewer than n_splits"):
        _assign_folds(df, n_splits=4)


@pytest.mark.parametrize(
    ("n_splits", "exception_type"),
    [
        (0, ValueError),
        (1, ValueError),
        (2.0, TypeError),
        ("5", TypeError),
        (True, TypeError),
    ],
)
def test_assign_folds_rejects_invalid_n_splits(
    n_splits: object,
    exception_type: type[Exception],
) -> None:
    """Require an integer fold count of at least two."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2],
            "lat": [1.2, 1.2],
            "label": ["a", "b"],
        }
    )

    with pytest.raises(exception_type, match="n_splits"):
        _assign_folds(df, n_splits=n_splits)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("buffer_distance", "exception_type"),
    [
        (0, ValueError),
        (-1, ValueError),
        (math.nan, ValueError),
        (math.inf, ValueError),
        (-math.inf, ValueError),
        ("10", TypeError),
        (True, TypeError),
    ],
)
def test_rejects_invalid_buffer_distance(
    many_grid_df: pd.DataFrame,
    buffer_distance: object,
    exception_type: type[Exception],
) -> None:
    """Reject invalid buffer_distance values with native exceptions."""
    with pytest.raises(exception_type, match="buffer_distance"):
        _split(
            many_grid_df,
            buffer_distance=buffer_distance,
        )


@pytest.mark.parametrize(
    ("grid_size", "exception_type"),
    [
        (0, ValueError),
        (-1, ValueError),
        (math.nan, ValueError),
        (math.inf, ValueError),
        (-math.inf, ValueError),
        ("1.0", TypeError),
        (True, TypeError),
    ],
)
def test_rejects_invalid_grid_size(
    grid_size: object,
    exception_type: type[Exception],
) -> None:
    """Reject invalid grid_size values with native exceptions."""
    with pytest.raises(exception_type, match="grid_size"):
        SpatialSplitter(grid_size=grid_size)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("crs", "exception_type"),
    [
        ("EPSG:3035", TypeError),
        (3035.0, TypeError),
        (True, TypeError),
        (0, ValueError),
        (-1, ValueError),
    ],
)
def test_rejects_invalid_crs(crs: object, exception_type: type[Exception]) -> None:
    """Accept only positive integer WKID CRS values or None."""
    with pytest.raises(exception_type, match="crs"):
        SpatialSplitter(grid_size=1.0, crs=crs)  # type: ignore[arg-type]


def test_constructor_requires_region_arguments_together(two_region_path: Path) -> None:
    """Require constructor-level region_path and region_col as a pair."""
    with pytest.raises(ValueError, match="provided together"):
        SpatialSplitter(grid_size=1.0, region_path=two_region_path)
    with pytest.raises(ValueError, match="provided together"):
        SpatialSplitter(grid_size=1.0, region_col="region")


@pytest.mark.parametrize("region_col", ["", "   "])
def test_constructor_rejects_blank_region_col(
    two_region_path: Path,
    region_col: str,
) -> None:
    """Reject blank region attribute names at construction time."""
    with pytest.raises(ValueError, match="region_col"):
        SpatialSplitter(
            grid_size=1.0,
            region_path=two_region_path,
            region_col=region_col,
        )


def test_accepts_lonlat_and_projected_grid_configurations() -> None:
    """Accept lon/lat degree grids and integer projected CRS grids."""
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
    """Allow integer grid sizes by normalizing them to float."""
    splitter = SpatialSplitter(grid_size=1)
    assert splitter.grid_size == 1.0


@pytest.mark.parametrize("hidden_parameter", ["lon_step", "lat_step"])
def test_rejects_old_grid_step_keywords(
    many_grid_df: pd.DataFrame,
    hidden_parameter: str,
) -> None:
    """Reject old per-call grid step parameters as unexpected keywords."""
    with pytest.raises(TypeError, match=hidden_parameter):
        _split(many_grid_df, **{hidden_parameter: 1.0})


@pytest.mark.parametrize("test_size", [0.2, 1, 3])
def test_accepts_valid_test_size(
    many_grid_df: pd.DataFrame,
    test_size: float | int,
) -> None:
    """Accept valid test_size values and preserve split invariants."""
    train_df, test_df = _split(many_grid_df, test_size=test_size)
    _assert_core_split_invariants(train_df, test_df)


def test_uses_dataframe_index_without_dropping_original_column(
    many_grid_df: pd.DataFrame,
) -> None:
    """Use the input DataFrame index while preserving regular columns."""
    df = many_grid_df.set_index("sample_id", drop=False)
    train_df, test_df = _split(df)
    assert train_df.index.name == "sample_id"
    assert test_df.index.name == "sample_id"
    assert "sample_id" in train_df.columns
    assert "sample_id" in test_df.columns


def test_rejects_non_unique_dataframe_index(
    many_grid_df: pd.DataFrame,
) -> None:
    """Raise a value error when default DataFrame index is not unique."""
    df = many_grid_df.copy()
    df.index = [0] * len(df)
    with pytest.raises(ValueError, match="index"):
        _split(df)


def test_drops_missing_coordinates_with_warning(
    many_grid_df: pd.DataFrame, caplog: pytest.LogCaptureFixture
) -> None:
    """Drop rows with missing coordinates and emit a warning when configured."""
    df = many_grid_df.copy()
    df.loc[0, "lon"] = None
    train_df, test_df = _split(df, drop_na_coords=True)
    _assert_warning_logged(caplog, "missing")
    assert 0 not in set(train_df.index) | set(test_df.index)


def test_rejects_missing_coordinates_when_requested(
    many_grid_df: pd.DataFrame,
) -> None:
    """Raise a value error for missing coordinates when dropping is disabled."""
    df = many_grid_df.copy()
    df.loc[0, "lat"] = None
    with pytest.raises(ValueError, match="missing"):
        _split(df, drop_na_coords=False)


def test_drops_missing_labels_with_warning(
    many_grid_df: pd.DataFrame, caplog: pytest.LogCaptureFixture
) -> None:
    """Drop rows with missing labels and emit a warning."""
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
    """Drop invalid rows and return assignments only for retained indices."""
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
    """Keep missing labels when label_col is not enabled."""
    df = many_grid_df.assign(species="known")
    df.loc[0, "species"] = None

    train_df, test_df = _split(df, label_col=None)

    combined = _combined(train_df, test_df)
    assert 0 in set(combined.index)
    assert combined["species"].isna().sum() == 1


def test_all_missing_labels_raise_after_warning(
    many_grid_df: pd.DataFrame, caplog: pytest.LogCaptureFixture
) -> None:
    """Raise an error when missing-label filtering removes every row."""
    df = many_grid_df.assign(species=None)

    with pytest.raises(ValueError, match="missing labels"):
        _split(df, label_col="species")
    _assert_warning_logged(caplog, "missing labels")


def test_missing_label_rows_are_removed_before_coordinate_validation(
    many_grid_df: pd.DataFrame, caplog: pytest.LogCaptureFixture
) -> None:
    """Remove missing-label rows before validating their coordinates."""
    df = many_grid_df.assign(species="known")
    df.loc[0, "species"] = None
    df.loc[0, "lon"] = 999

    train_df, test_df = _split(df, label_col="species")
    _assert_warning_logged(caplog, "missing labels")

    combined = _combined(train_df, test_df)
    assert 0 not in set(combined.index)


def test_missing_label_coordinate_rows_do_not_widen_surviving_coordinate_dtype(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Exclude missing-label coordinates before numeric dtype inference."""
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
    """Use label_col generically and cover all classes in every fold when possible."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 2.2, 3.2, 4.2, 5.2, 6.2, 7.2, 8.2],
            "lat": [1.2] * 9,
            "label": ["a", "b", "c", "a", "b", "c", "a", "b", "c"],
        }
    )

    assignment = _assign_folds(df, n_splits=3, random_state=7)
    labels_by_fold = df.assign(fold=assignment).groupby("fold")["label"].agg(set)

    assert set(labels_by_fold.index) == {0, 1, 2}
    assert labels_by_fold.map(lambda labels: labels == {"a", "b", "c"}).all()


def test_assign_folds_warns_when_class_cannot_cover_every_fold(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Warn but continue when a class appears in too few spatial grids."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 2.2, 3.2, 4.2],
            "lat": [1.2] * 5,
            "label": ["rare", "common", "common", "common", "common"],
        }
    )

    assignment = _assign_folds(df, n_splits=3)
    _assert_warning_logged(caplog, "fewer spatial grids")

    assert set(assignment) == {0, 1, 2}


def test_assign_folds_uses_constructor_region_arguments(
    two_region_path: Path,
) -> None:
    """Do not expose region_path or region_col on assign_folds itself."""
    signature = inspect.signature(SpatialSplitter.assign_folds)
    assert "region_path" not in signature.parameters
    assert "region_col" not in signature.parameters
    assert "region_simplify_tolerance" not in signature.parameters

    splitter = SpatialSplitter(
        grid_size=1.0,
        region_path=two_region_path,
        region_col="region",
    )
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 10.2, 11.2],
            "lat": [1.2, 1.2, 1.2, 1.2],
            "label": ["a", "b", "a", "b"],
        }
    )

    assignment = splitter.assign_folds(
        df,
        lon_col="lon",
        lat_col="lat",
        n_splits=2,
        label_col="label",
    )

    assert set(assignment) == {0, 1}


def test_assign_folds_region_aware_balances_each_region_across_global_folds(
    two_region_path: Path,
) -> None:
    """Distribute grids from each matched region into the same global fold IDs."""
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
    """Warn when a region cannot contribute grids to every fold."""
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
    """Drop region-aware fold rows whose grid-region overlap has no match."""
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
    """Require GeoJSON CRS metadata on the top-level object, not properties."""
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
        "EPSG:4326",
        {},
        {"type": "name"},
        {"type": "name", "properties": {}},
        {"type": "name", "properties": {"name": "   "}},
    ],
)
def test_assign_folds_rejects_malformed_top_level_geojson_crs(
    tmp_path: Path,
    crs: object,
) -> None:
    """Require top-level GeoJSON CRS metadata to be a named CRS object."""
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
    """Raise a value error for coordinates outside legal lon/lat ranges."""
    df = many_grid_df.copy()
    df.loc[0, column] = value
    with pytest.raises(ValueError, match=expected_message):
        _split(df)


def test_rejects_non_numeric_coordinates(
    many_grid_df: pd.DataFrame,
) -> None:
    """Raise a value error when coordinate columns contain non-numeric data."""
    df = many_grid_df.copy()
    df["lon"] = df["lon"].astype(object)
    df.loc[0, "lon"] = "abc"
    with pytest.raises(ValueError, match="lon"):
        _split(df)


def test_rejects_same_lon_and_lat_column(
    many_grid_df: pd.DataFrame,
) -> None:
    """Raise a value error when lon_col and lat_col refer to one column."""
    with pytest.raises(ValueError, match="lon_col"):
        _split(many_grid_df, lat_col="lon")


def test_points_in_same_grid_stay_in_same_split() -> None:
    """Keep points from the same lon/lat grid in the same split."""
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
    """Place boundary points into bins using floor-based grid indexing."""
    df = pd.DataFrame({"lon": [0.0, 1.0], "lat": [1.0, 1.0]})
    train_df, test_df = _split(df, test_size=1)
    assert len(train_df) == 1
    assert len(test_df) == 1
    assert set(train_df.index).isdisjoint(test_df.index)


def test_buffer_distance_filters_only_test_grid_edges(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Remove only test rows that are strictly inside the edge buffer."""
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
    """Filter edge rows from every test grid without inspecting neighboring grids."""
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
    """Warn and continue when buffer_distance can erase the grid interior."""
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
    """Raise the final empty-test error if edge filtering removes every test row."""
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
    """Do not emit a drop-count warning when filtering removes no test rows."""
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
    assert not any("Dropped" in record.getMessage() for record in caplog.records)


def test_lon_lat_max_values_are_clamped_to_last_valid_grid() -> None:
    """Clamp lon=180 and lat=90 to the last valid spatial grid."""
    df = pd.DataFrame({"lon": [178.9, 179.9, 180.0], "lat": [88.9, 89.9, 90.0]})
    train_df, test_df = SpatialSplitter(grid_size=1.0).split(
        df,
        lon_col="lon",
        lat_col="lat",
        test_size=1,
    )
    combined = _combined(train_df, test_df)
    assert set(combined.index) == {0, 1, 2}


def test_lonlat_partial_last_bins_stay_inside_bounds() -> None:
    """Keep partial edge-bin grid handling inside valid lon/lat bounds."""
    df = pd.DataFrame(
        {
            "lon": [172.1, 179.9],
            "lat": [82.1, 89.9],
        }
    )

    train_df, test_df = SpatialSplitter(grid_size=7.0).split(
        df,
        lon_col="lon",
        lat_col="lat",
        test_size=1,
    )

    assert set(_combined(train_df, test_df).index) == {0, 1}


def test_rejects_empty_final_train_or_test() -> None:
    """Raise a value error when the final split would leave train or test empty."""
    df = pd.DataFrame({"lon": [179.9, 180.0], "lat": [89.9, 90.0]})
    with pytest.raises(ValueError, match="train_df"):
        SpatialSplitter(grid_size=1.0).split(
            df,
            lon_col="lon",
            lat_col="lat",
            test_size=1,
        )


def test_generate_grid_skips_group_counts_when_singleton_warning_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not scan group sizes when the singleton warning is disabled."""
    data = pd.DataFrame({"lon": [0.2, 1.2, 2.2], "lat": [1.2, 1.2, 1.2]})
    splitter = SpatialSplitter(grid_size=1.0)

    def fail_value_counts(*args: object, **kwargs: object) -> object:
        raise AssertionError("value_counts should not run for fold preparation")

    monkeypatch.setattr(pd.Series, "value_counts", fail_value_counts)
    split_module._generate_grid(
        data,
        splitter=splitter,
        lon_col="lon",
        lat_col="lat",
        warn_singleton_groups=False,
    )


def test_assigns_grid_to_largest_overlap_region(tmp_path: Path) -> None:
    """Assign each grid to the region with the largest polygon overlap."""
    region_path = _write_regions(
        tmp_path,
        [
            ("Region_A", _rectangle_polygon(0.45, 0.45, 0.55, 0.55)),
            ("Region_B", _rectangle_polygon(0, 0, 1, 1)),
        ],
    )
    df = pd.DataFrame({"lon": [0.2], "lat": [0.2]})
    splitter, data = _prepare_region_helper_data(df, region_path)
    data = split_module._generate_grid(
        data,
        splitter=splitter,
        lon_col="lon",
        lat_col="lat",
        warn_singleton_groups=False,
    )
    grid_table = _build_grid_polygon_table(data, splitter)

    grid_region = _assign_region_by_grid_area_duckdb(
        grid_table,
        splitter,
    ).set_index("_spatialsplit_group")
    assert grid_region.loc["180_90", "_spatialsplit_region"] == "Region_B"


def test_largest_area_ties_warn_and_choose_sorted_first(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Warn on largest-area ties and pick the alphabetically first region label."""
    region_path = _write_regions(
        tmp_path,
        [
            ("Region_B", _rectangle_polygon(0, 0, 1, 1)),
            ("Region_A", _rectangle_polygon(0, 0, 1, 1)),
        ],
    )
    df = pd.DataFrame({"lon": [0.2], "lat": [0.2]})
    splitter, data = _prepare_region_helper_data(df, region_path)
    data = split_module._generate_grid(
        data,
        splitter=splitter,
        lon_col="lon",
        lat_col="lat",
        warn_singleton_groups=False,
    )
    grid_table = _build_grid_polygon_table(data, splitter)

    grid_region = _assign_region_by_grid_area_duckdb(grid_table, splitter)
    _assert_warning_logged(caplog, "largest-area")
    assert grid_region.loc[0, "_spatialsplit_region"] == "Region_A"


def test_warns_when_test_contains_labels_absent_from_train(
    many_grid_df: pd.DataFrame, caplog: pytest.LogCaptureFixture
) -> None:
    """Warn when the test split contains a label absent from train."""
    baseline_train, baseline_test = _split(many_grid_df)
    df = many_grid_df.assign(species="shared")
    df.loc[baseline_test.index[0], "species"] = "test_only"

    assert not baseline_train.empty
    _split(df, label_col="species")
    _assert_warning_logged(caplog, "test labels contain values absent from train")
    _assert_warning_logged(caplog, "test_only")


def test_does_not_warn_for_train_only_labels(
    many_grid_df: pd.DataFrame, caplog: pytest.LogCaptureFixture
) -> None:
    """Do not warn when labels are absent from test but present in train."""
    baseline_train, _ = _split(many_grid_df)
    df = many_grid_df.assign(species="shared")
    df.loc[baseline_train.index[0], "species"] = "train_only"

    _split(df, label_col="species")

    assert not any("test labels" in record.getMessage() for record in caplog.records)


def test_projected_crs_split_uses_meter_grid() -> None:
    """Transform lon/lat points to projected CRS before grid assignment."""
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
    """Use projected CRS coordinates when assigning spatial fold groups."""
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


def test_projected_coordinate_helper_preserves_non_default_index_alignment() -> None:
    """Restore projected coordinates to their original non-default row indexes."""
    df = pd.DataFrame(
        {
            "lon": [10.2, 0.2, 11.2, 1.2],
            "lat": [1.2, 1.2, 1.2, 1.2],
        },
        index=[30, 10, 40, 20],
    )
    splitter = SpatialSplitter(grid_size=100_000, crs=3857)
    projected = _add_projected_grid_coordinates_duckdb(
        df,
        splitter=splitter,
        lon_col="lon",
        lat_col="lat",
    )
    expected = _project_points(df[["lon", "lat"]], crs=3857)
    expected.index = df.index

    assert list(projected.index) == [30, 10, 40, 20]
    pd.testing.assert_series_equal(
        projected["_spatialsplit_x"],
        expected["x"].rename("_spatialsplit_x"),
    )
    pd.testing.assert_series_equal(
        projected["_spatialsplit_y"],
        expected["y"].rename("_spatialsplit_y"),
    )


def test_reused_splitter_keeps_grid_ids_stable() -> None:
    """Reuse one splitter across overlapping data without changing grid IDs."""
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
    """Preserve user columns, hide split bookkeeping, and keep row totals stable."""
    train_df, test_df = _split(many_grid_df)
    combined = _combined(train_df, test_df)
    assert set(many_grid_df.columns).issubset(combined.columns)
    assert not {
        "_spatialsplit_internal_id",
        "_spatialsplit_x",
        "_spatialsplit_y",
        "_spatialsplit_x_bin",
        "_spatialsplit_y_bin",
        "_spatialsplit_center_x",
        "_spatialsplit_center_y",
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
    """Return public grid IDs while continuing to hide internal split columns."""
    train_df, test_df = _split(many_grid_df, keep_grid_id=True)
    combined = _combined(train_df, test_df)

    assert "grid_id" in train_df.columns
    assert "grid_id" in test_df.columns
    assert set(combined["grid_id"]) == _grid_keys(combined)
    assert set(train_df["grid_id"]).isdisjoint(test_df["grid_id"])
    assert not {
        "_spatialsplit_internal_id",
        "_spatialsplit_x",
        "_spatialsplit_y",
        "_spatialsplit_x_bin",
        "_spatialsplit_y_bin",
        "_spatialsplit_center_x",
        "_spatialsplit_center_y",
        "_spatialsplit_group",
        "_spatialsplit_region",
    }.intersection(combined.columns)


def test_same_random_state_is_reproducible(
    many_grid_df: pd.DataFrame,
) -> None:
    """Produce identical splits when random_state is unchanged."""
    train_1, test_1 = _split(many_grid_df, random_state=7)
    train_2, test_2 = _split(many_grid_df, random_state=7)
    assert list(train_1.index) == list(train_2.index)
    assert list(test_1.index) == list(test_2.index)


def test_different_random_state_can_change_split(
    many_grid_df: pd.DataFrame,
) -> None:
    """Allow different random_state values to produce different splits."""
    train_1, test_1 = _split(many_grid_df, random_state=7)
    train_2, test_2 = _split(many_grid_df, random_state=9)
    assert list(train_1.index) != list(train_2.index) or list(test_1.index) != list(
        test_2.index
    )
