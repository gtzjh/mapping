from __future__ import annotations

import inspect
import json
import math
import warnings
from pathlib import Path
from typing import cast

import duckdb
import pandas as pd
import pytest
from pydantic import ValidationError

import model0.utils.spatialSplit as split_module
from model0.utils.spatialSplit import (
    SpatialSplitter,
    _add_projected_grid_coordinates_duckdb,
    _assign_region_by_grid_centroid_duckdb,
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
    region_path: Path,
    *,
    grid_size: float = 1.0,
    crs: int | None = None,
    **overrides: object,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Call SpatialSplitter with defaults that keep tests concise."""
    kwargs = {
        "lon_col": "lon",
        "lat_col": "lat",
        "region_path": region_path,
        "region_col": "region",
        "test_size": 0.4,
        "random_state": 42,
    }
    kwargs.update(overrides)
    return SpatialSplitter(grid_size=grid_size, crs=crs).split(df, **kwargs)


def _group_folds(
    df: pd.DataFrame,
    *,
    grid_size: float = 1.0,
    crs: int | None = None,
    **overrides: object,
) -> pd.Series:
    """Call SpatialSplitter.group_folds with concise defaults."""
    kwargs = {
        "lon_col": "lon",
        "lat_col": "lat",
        "n_splits": 4,
        "label_col": "label",
        "random_state": 42,
    }
    kwargs.update(overrides)
    return SpatialSplitter(grid_size=grid_size, crs=crs).group_folds(df, **kwargs)


def _config(
    df: pd.DataFrame,
    region_path: Path,
    *,
    grid_size: float = 1.0,
    crs: int | None = None,
    lon_col: str = "lon",
    lat_col: str = "lat",
    region_col: str = "region",
    test_size: int | float = 0.4,
    random_state: int = 42,
) -> split_module._SpatialSplitConfig:
    """Build a validated split config with the same defaults as _split."""
    splitter = SpatialSplitter(grid_size=grid_size, crs=crs)
    return split_module._SpatialSplitConfig(
        df=df,
        lon_col=lon_col,
        lat_col=lat_col,
        region_path=region_path,
        region_col=region_col,
        grid_size=splitter.grid_size,
        crs=splitter.crs,
        x_origin=splitter.x_origin,
        y_origin=splitter.y_origin,
        test_size=test_size,
        random_state=random_state,
    )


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


def test_spatial_splitter_constructor_owns_grid_definition() -> None:
    """Keep reusable grid settings on the splitter constructor."""
    signature = inspect.signature(SpatialSplitter)
    assert list(signature.parameters) == ["grid_size", "crs"]
    assert signature.parameters["crs"].default is None


def test_spatial_split_method_exposes_per_split_options() -> None:
    """Expose split-specific options on SpatialSplitter.split."""
    signature = inspect.signature(SpatialSplitter.split)
    assert "grid_size" not in signature.parameters
    assert "crs" not in signature.parameters
    assert signature.parameters["label_col"].default is None
    assert signature.parameters["keep_grid_id"].default is False
    assert signature.parameters["buffer_distance"].default is None


def test_group_folds_method_exposes_fold_options() -> None:
    """Expose spatial fold assignment options without changing split options."""
    signature = inspect.signature(SpatialSplitter.group_folds)
    assert list(signature.parameters) == [
        "self",
        "df",
        "lon_col",
        "lat_col",
        "n_splits",
        "label_col",
        "random_state",
        "drop_na_coords",
        "region_path",
        "region_col",
        "region_simplify_tolerance",
    ]
    assert signature.parameters["random_state"].default == 42
    assert signature.parameters["drop_na_coords"].default is True
    assert signature.parameters["region_path"].default is None
    assert signature.parameters["region_col"].default is None
    assert signature.parameters["region_simplify_tolerance"].default is None


def test_group_folds_returns_lightweight_assignment_series() -> None:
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

    assignment = _group_folds(df, n_splits=2)

    assert isinstance(assignment, pd.Series)
    assert assignment.name is None
    assert assignment.index.tolist() == df.index.tolist()
    assert assignment.index.name == "sample_id"
    assert set(assignment) == {0, 1}
    assert pd.api.types.is_integer_dtype(assignment)


def test_group_folds_keeps_each_grid_in_one_fold_and_balances_grid_counts() -> None:
    """Assign each grid atomically and balance fold grid counts."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 0.8, 1.2, 2.2, 3.2, 4.2, 5.2, 6.2, 7.2],
            "lat": [1.2] * 9,
            "label": ["a", "a", "b", "a", "b", "a", "b", "a", "b"],
        }
    )

    assignment = _group_folds(df, n_splits=4)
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
    two_region_path: Path,
    hidden_parameter: str,
) -> None:
    """Reject formerly public internal parameters as unexpected keywords."""
    with pytest.raises(TypeError, match=hidden_parameter):
        _split(many_grid_df, two_region_path, **{hidden_parameter: "ignored"})


def test_rejects_non_dataframe(two_region_path: Path) -> None:
    """Raise a validation error when the input is not a DataFrame."""
    with pytest.raises(ValidationError, match="DataFrame"):
        _split(cast(pd.DataFrame, []), two_region_path)


@pytest.mark.parametrize("missing_col", ["lon", "lat"])
def test_rejects_missing_coordinate_columns(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
    missing_col: str,
) -> None:
    """Raise a validation error when lon or lat columns are missing."""
    df = many_grid_df.drop(columns=[missing_col])
    with pytest.raises(ValidationError, match=missing_col):
        _split(df, two_region_path)


def test_rejects_missing_label_column(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
) -> None:
    """Raise a validation error when label_col is requested but missing."""
    with pytest.raises(ValidationError, match="species_missing"):
        _split(many_grid_df, two_region_path, label_col="species_missing")


@pytest.mark.parametrize("label_col", ["", "   "])
def test_rejects_blank_label_col(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
    label_col: str,
) -> None:
    """Raise a validation error when label_col is blank."""
    with pytest.raises(ValidationError, match="label_col"):
        _split(many_grid_df, two_region_path, label_col=label_col)


def test_preserves_user_columns_named_like_old_bookkeeping(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
) -> None:
    """Keep user columns that share names with formerly public split columns."""
    df = many_grid_df.assign(
        spatial_group="user-owned-group",
        assigned_region="user-owned-region",
    )
    train_df, test_df = _split(df, two_region_path)
    combined = _combined(train_df, test_df)
    assert set(combined["spatial_group"]) == {"user-owned-group"}
    assert set(combined["assigned_region"]) == {"user-owned-region"}


def test_preserves_user_grid_id_column_when_grid_id_output_disabled(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
) -> None:
    """Keep a user-owned grid_id column when public grid output is disabled."""
    df = many_grid_df.assign(grid_id="user-owned-grid")
    train_df, test_df = _split(df, two_region_path)
    combined = _combined(train_df, test_df)
    assert set(combined["grid_id"]) == {"user-owned-grid"}


def test_rejects_user_grid_id_column_when_grid_id_output_enabled(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
) -> None:
    """Raise a validation error instead of overwriting a user-owned grid_id column."""
    df = many_grid_df.assign(grid_id="user-owned-grid")
    with pytest.raises(ValidationError, match="grid_id"):
        _split(df, two_region_path, keep_grid_id=True)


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
    ],
)
def test_rejects_input_columns_that_use_internal_reserved_names(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
    reserved_name: str,
) -> None:
    """Raise a validation error when user columns collide with internal names."""
    df = many_grid_df.assign(**{reserved_name: "existing"})
    with pytest.raises(ValidationError, match=reserved_name):
        _split(df, two_region_path)


@pytest.mark.parametrize("test_size", [0, -1, 1.0, 0.0, "0.2", True])
def test_rejects_invalid_test_size(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
    test_size: object,
) -> None:
    """Raise a validation error for invalid test_size values."""
    with pytest.raises(ValidationError, match="test_size"):
        _split(many_grid_df, two_region_path, test_size=test_size)


def test_group_folds_rejects_grid_count_smaller_than_n_splits() -> None:
    """Raise when there are not enough grids for non-empty fold groups."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 2.2],
            "lat": [1.2, 1.2, 1.2],
            "label": ["a", "b", "a"],
        }
    )

    with pytest.raises(ValueError, match="fewer than n_splits"):
        _group_folds(df, n_splits=4)


@pytest.mark.parametrize("n_splits", [0, 1, "5", True])
def test_group_folds_rejects_invalid_n_splits(n_splits: object) -> None:
    """Require an integer fold count of at least two."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2],
            "lat": [1.2, 1.2],
            "label": ["a", "b"],
        }
    )

    with pytest.raises(ValidationError, match="n_splits"):
        _group_folds(df, n_splits=cast(int, n_splits))


@pytest.mark.parametrize(
    "buffer_distance",
    [0, -1, math.nan, math.inf, -math.inf, "10", True],
)
def test_rejects_invalid_buffer_distance(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
    buffer_distance: object,
) -> None:
    """Raise a validation error when buffer_distance is invalid."""
    with pytest.raises(ValidationError, match="buffer_distance"):
        _split(
            many_grid_df,
            two_region_path,
            buffer_distance=cast(float, buffer_distance),
        )


@pytest.mark.parametrize("grid_size", [0, -1, math.nan, math.inf, "1.0", True])
def test_rejects_invalid_grid_size(grid_size: object) -> None:
    """Raise a validation error when grid_size is invalid."""
    with pytest.raises(ValidationError, match="grid_size"):
        SpatialSplitter(grid_size=cast(float, grid_size))


@pytest.mark.parametrize("crs", ["EPSG:3035", 3035.0, True, 0, -1])
def test_rejects_invalid_crs(crs: object) -> None:
    """Accept only positive integer WKID CRS values or None."""
    with pytest.raises(ValidationError, match="crs"):
        SpatialSplitter(grid_size=1.0, crs=cast(int, crs))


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
    two_region_path: Path,
    hidden_parameter: str,
) -> None:
    """Reject old per-call grid step parameters as unexpected keywords."""
    with pytest.raises(TypeError, match=hidden_parameter):
        _split(many_grid_df, two_region_path, **{hidden_parameter: 1.0})


@pytest.mark.parametrize("test_size", [0.2, 1, 3])
def test_accepts_valid_test_size(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
    test_size: float | int,
) -> None:
    """Accept valid test_size values and preserve split invariants."""
    train_df, test_df = _split(many_grid_df, two_region_path, test_size=test_size)
    _assert_core_split_invariants(train_df, test_df)


def test_uses_dataframe_index_without_dropping_original_column(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
) -> None:
    """Use the input DataFrame index while preserving regular columns."""
    df = many_grid_df.set_index("sample_id", drop=False)
    train_df, test_df = _split(df, two_region_path)
    assert train_df.index.name == "sample_id"
    assert test_df.index.name == "sample_id"
    assert "sample_id" in train_df.columns
    assert "sample_id" in test_df.columns


def test_rejects_non_unique_dataframe_index(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
) -> None:
    """Raise a validation error when default DataFrame index is not unique."""
    df = many_grid_df.copy()
    df.index = [0] * len(df)
    with pytest.raises(ValidationError, match="index"):
        _split(df, two_region_path)


def test_drops_missing_coordinates_with_warning(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
) -> None:
    """Drop rows with missing coordinates and emit a warning when configured."""
    df = many_grid_df.copy()
    df.loc[0, "lon"] = None
    with pytest.warns(UserWarning, match="missing"):
        train_df, test_df = _split(df, two_region_path, drop_na_coords=True)
    assert 0 not in set(train_df.index) | set(test_df.index)


def test_rejects_missing_coordinates_when_requested(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
) -> None:
    """Raise a validation error for missing coordinates when dropping is disabled."""
    df = many_grid_df.copy()
    df.loc[0, "lat"] = None
    with pytest.raises(ValidationError, match="missing"):
        _split(df, two_region_path, drop_na_coords=False)


def test_drops_missing_labels_with_warning(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
) -> None:
    """Drop rows with missing labels and emit a warning."""
    df = many_grid_df.assign(species="known")
    df.loc[0, "species"] = None

    with pytest.warns(UserWarning, match="missing labels"):
        train_df, test_df = _split(df, two_region_path, label_col="species")

    combined = _combined(train_df, test_df)
    assert 0 not in set(combined.index)
    assert combined["species"].isna().sum() == 0


def test_group_folds_drops_missing_labels_and_coordinates_with_warnings() -> None:
    """Drop invalid rows and return assignments only for retained indices."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, None, 3.2],
            "lat": [1.2, 1.2, 1.2, 1.2],
            "label": ["a", None, "b", "b"],
        },
        index=["kept_a", "missing_label", "missing_coord", "kept_b"],
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assignment = _group_folds(df, n_splits=2)

    messages = [str(item.message) for item in caught]
    assert any("missing labels" in message for message in messages)
    assert any("missing lon/lat coordinates" in message for message in messages)
    assert assignment.index.tolist() == ["kept_a", "kept_b"]


def test_label_col_none_does_not_drop_missing_labels(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
) -> None:
    """Keep missing labels when label_col is not enabled."""
    df = many_grid_df.assign(species="known")
    df.loc[0, "species"] = None

    train_df, test_df = _split(df, two_region_path, label_col=None)

    combined = _combined(train_df, test_df)
    assert 0 in set(combined.index)
    assert combined["species"].isna().sum() == 1


def test_all_missing_labels_raise_after_warning(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
) -> None:
    """Raise an error when missing-label filtering removes every row."""
    df = many_grid_df.assign(species=None)

    with pytest.warns(UserWarning, match="missing labels"):
        with pytest.raises(ValueError, match="missing labels"):
            _split(df, two_region_path, label_col="species")


def test_missing_label_rows_are_removed_before_coordinate_validation(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
) -> None:
    """Remove missing-label rows before validating their coordinates."""
    df = many_grid_df.assign(species="known")
    df.loc[0, "species"] = None
    df.loc[0, "lon"] = 999

    with pytest.warns(UserWarning, match="missing labels"):
        train_df, test_df = _split(df, two_region_path, label_col="species")

    combined = _combined(train_df, test_df)
    assert 0 not in set(combined.index)


def test_group_folds_spreads_multiclass_labels_when_possible() -> None:
    """Use label_col generically and cover all classes in every fold when possible."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 2.2, 3.2, 4.2, 5.2, 6.2, 7.2, 8.2],
            "lat": [1.2] * 9,
            "label": ["a", "b", "c", "a", "b", "c", "a", "b", "c"],
        }
    )

    assignment = _group_folds(df, n_splits=3, random_state=7)
    labels_by_fold = df.assign(fold=assignment).groupby("fold")["label"].agg(set)

    assert set(labels_by_fold.index) == {0, 1, 2}
    assert labels_by_fold.map(lambda labels: labels == {"a", "b", "c"}).all()


def test_group_folds_warns_when_class_cannot_cover_every_fold() -> None:
    """Warn but continue when a class appears in too few spatial grids."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 2.2, 3.2, 4.2],
            "lat": [1.2] * 5,
            "label": ["rare", "common", "common", "common", "common"],
        }
    )

    with pytest.warns(UserWarning, match="fewer spatial grids"):
        assignment = _group_folds(df, n_splits=3)

    assert set(assignment) == {0, 1, 2}


def test_group_folds_rejects_partial_region_arguments(
    two_region_path: Path,
) -> None:
    """Require region_path and region_col to be provided together."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 1.2, 2.2, 3.2],
            "lat": [1.2, 1.2, 1.2, 1.2],
            "label": ["a", "b", "a", "b"],
        }
    )

    with pytest.raises(ValidationError, match="provided together"):
        _group_folds(df, n_splits=2, region_path=two_region_path)
    with pytest.raises(ValidationError, match="provided together"):
        _group_folds(df, n_splits=2, region_col="region")


def test_group_folds_region_aware_balances_each_region_across_global_folds(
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

    assignment = _group_folds(
        df,
        n_splits=3,
        region_path=two_region_path,
        region_col="region",
    )
    combined = df.assign(fold=assignment)
    matched_region = combined["lon"].map(
        lambda lon: "Region_A" if lon < 10 else "Region_B"
    )
    regions_by_fold = combined.assign(matched_region=matched_region).groupby(
        "fold"
    )["matched_region"].agg(set)

    assert set(assignment) == {0, 1, 2}
    assert regions_by_fold.map(lambda regions: regions == {"Region_A", "Region_B"}).all()


def test_group_folds_region_aware_warns_when_region_has_too_few_grids(
    two_region_path: Path,
) -> None:
    """Warn when a region cannot contribute grids to every fold."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 10.2, 11.2, 12.2],
            "lat": [1.2, 1.2, 1.2, 1.2],
            "label": ["a", "a", "b", "a"],
        }
    )

    with pytest.warns(UserWarning, match="fewer than n_splits"):
        assignment = _group_folds(
            df,
            n_splits=3,
            region_path=two_region_path,
            region_col="region",
        )

    assert set(assignment) == {0, 1, 2}


def test_group_folds_region_aware_drops_unmatched_grids_with_warning(
    tmp_path: Path,
) -> None:
    """Drop region-aware fold rows whose grid centroid has no region match."""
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

    with pytest.warns(UserWarning, match="unmatched"):
        assignment = _group_folds(
            df,
            n_splits=2,
            region_path=region_path,
            region_col="region",
        )

    assert assignment.index.tolist() == ["matched_a", "matched_b"]
    assert set(assignment) == {0, 1}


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
    two_region_path: Path,
    column: str,
    value: float,
    expected_message: str,
) -> None:
    """Raise a validation error for coordinates outside legal lon/lat ranges."""
    df = many_grid_df.copy()
    df.loc[0, column] = value
    with pytest.raises(ValidationError, match=expected_message):
        _split(df, two_region_path)


def test_rejects_non_numeric_coordinates(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
) -> None:
    """Raise a validation error when coordinate columns contain non-numeric data."""
    df = many_grid_df.copy()
    df["lon"] = df["lon"].astype(object)
    df.loc[0, "lon"] = "abc"
    with pytest.raises(ValidationError, match="lon"):
        _split(df, two_region_path)


def test_rejects_same_lon_and_lat_column(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
) -> None:
    """Raise a validation error when lon_col and lat_col refer to one column."""
    with pytest.raises(ValidationError, match="lon_col"):
        _split(many_grid_df, two_region_path, lat_col="lon")


def test_points_in_same_grid_stay_in_same_split(tmp_path: Path) -> None:
    """Keep points from the same lon/lat grid in the same split."""
    region_path = _write_regions(
        tmp_path, [("Region_A", _rectangle_polygon(0, 0, 10, 10))]
    )
    df = pd.DataFrame(
        {
            "lon": [0.2, 0.8, 2.2],
            "lat": [1.3, 1.7, 1.3],
        }
    )
    with pytest.warns(UserWarning, match="single"):
        train_df, test_df = _split(df, region_path, test_size=1)
    train_indices = set(train_df.index)
    test_indices = set(test_df.index)
    same_grid_in_train = {0, 1}.issubset(train_indices)

    assert same_grid_in_train or {0, 1}.issubset(test_indices)
    assert (2 in train_indices) != same_grid_in_train


def test_grid_boundary_points_follow_floor_rule(tmp_path: Path) -> None:
    """Place boundary points into bins using floor-based grid indexing."""
    region_path = _write_regions(
        tmp_path, [("Region_A", _rectangle_polygon(0, 0, 10, 10))]
    )
    df = pd.DataFrame({"lon": [0.0, 1.0], "lat": [1.0, 1.0]})
    train_df, test_df = _split(df, region_path, test_size=1)
    assert len(train_df) == 1
    assert len(test_df) == 1
    assert set(train_df.index).isdisjoint(test_df.index)


def test_buffer_distance_filters_only_test_grid_edges(tmp_path: Path) -> None:
    """Remove only test rows that are strictly inside the edge buffer."""
    region_path = _write_regions(
        tmp_path,
        [("Region_A", _rectangle_polygon(0, 0, 4, 1))],
    )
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

    with pytest.warns(UserWarning, match="Dropped 1 test rows"):
        train_df, test_df = SpatialSplitter(grid_size=1.0).split(
            df,
            lon_col="lon",
            lat_col="lat",
            region_path=region_path,
            region_col="region",
            test_size=1,
            random_state=42,
            buffer_distance=0.10,
            keep_grid_id=True,
        )

    assert "train-left-edge" in set(train_df["sample_id"])
    assert set(test_df["sample_id"]) == {"test-exact-buffer", "test-interior"}
    assert set(test_df["grid_id"]) == {"181_90"}


def test_buffer_distance_filters_all_four_edges_without_adjacency_checks(
    tmp_path: Path,
) -> None:
    """Filter edge rows from every test grid without inspecting neighboring grids."""
    region_path = _write_regions(
        tmp_path,
        [("Region_A", _rectangle_polygon(0, 0, 5, 5))],
    )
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

    with pytest.warns(UserWarning, match="Dropped 5 test rows"):
        train_df, test_df = SpatialSplitter(grid_size=1.0).split(
            df,
            lon_col="lon",
            lat_col="lat",
            region_path=region_path,
            region_col="region",
            test_size=2,
            random_state=42,
            buffer_distance=0.10,
        )

    assert "train-grid" in set(train_df["sample_id"])
    assert set(test_df["sample_id"]) == {"center", "isolated-test-center"}


def test_buffer_distance_warns_when_at_least_half_grid_size(tmp_path: Path) -> None:
    """Warn and continue when buffer_distance can erase the grid interior."""
    region_path = _write_regions(
        tmp_path,
        [("Region_A", _rectangle_polygon(0, 0, 3, 1))],
    )
    df = pd.DataFrame(
        {
            "lon": [0.50, 1.49, 1.50, 1.51],
            "lat": [0.50, 0.50, 0.50, 0.50],
        }
    )

    with pytest.warns(UserWarning, match="half the grid size"):
        train_df, test_df = SpatialSplitter(grid_size=1.0).split(
            df,
            lon_col="lon",
            lat_col="lat",
            region_path=region_path,
            region_col="region",
            test_size=1,
            random_state=42,
            buffer_distance=0.50,
        )

    assert not train_df.empty
    assert not test_df.empty
    assert set(test_df["lon"]) == {1.50}


def test_buffer_distance_raises_when_all_test_rows_are_filtered(
    tmp_path: Path,
) -> None:
    """Raise the final empty-test error if edge filtering removes every test row."""
    region_path = _write_regions(
        tmp_path,
        [("Region_A", _rectangle_polygon(0, 0, 3, 1))],
    )
    df = pd.DataFrame(
        {
            "lon": [0.50, 1.05],
            "lat": [0.50, 0.50],
        }
    )

    with pytest.warns(UserWarning, match="Dropped 1 test rows"):
        with pytest.raises(ValueError, match="test_df=0"):
            SpatialSplitter(grid_size=1.0).split(
                df,
                lon_col="lon",
                lat_col="lat",
                region_path=region_path,
                region_col="region",
                test_size=1,
                random_state=42,
                buffer_distance=0.10,
            )


def test_buffer_distance_emits_no_drop_warning_when_no_rows_filtered(
    tmp_path: Path,
) -> None:
    """Do not emit a drop-count warning when filtering removes no test rows."""
    region_path = _write_regions(
        tmp_path,
        [("Region_A", _rectangle_polygon(0, 0, 3, 1))],
    )
    df = pd.DataFrame(
        {
            "lon": [0.50, 1.50],
            "lat": [0.50, 0.50],
        }
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        train_df, test_df = SpatialSplitter(grid_size=1.0).split(
            df,
            lon_col="lon",
            lat_col="lat",
            region_path=region_path,
            region_col="region",
            test_size=1,
            random_state=42,
            buffer_distance=0.10,
        )

    assert not train_df.empty
    assert not test_df.empty
    assert not any("Dropped" in str(warning.message) for warning in caught)


def test_lon_lat_max_values_are_clamped_to_last_valid_grid(tmp_path: Path) -> None:
    """Clamp lon=180 and lat=90 to the last valid spatial grid."""
    region_path = _write_regions(
        tmp_path,
        [("World", _rectangle_polygon(-180, -90, 180, 90))],
    )
    df = pd.DataFrame({"lon": [178.9, 179.9, 180.0], "lat": [88.9, 89.9, 90.0]})
    train_df, test_df = SpatialSplitter(grid_size=1.0).split(
        df,
        lon_col="lon",
        lat_col="lat",
        region_path=region_path,
        region_col="region",
        test_size=1,
    )
    combined = _combined(train_df, test_df)
    assert set(combined.index) == {0, 1, 2}


def test_lonlat_partial_last_bin_centers_stay_inside_bounds(tmp_path: Path) -> None:
    """Keep partial edge-bin centroids inside valid lon/lat bounds."""
    region_path = _write_regions(
        tmp_path,
        [("World", _rectangle_polygon(-180, -90, 180, 90))],
    )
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
        region_path=region_path,
        region_col="region",
        test_size=1,
    )

    assert set(_combined(train_df, test_df).index) == {0, 1}


def test_rejects_empty_final_train_or_test(tmp_path: Path) -> None:
    """Raise a value error when the final split would leave train or test empty."""
    region_path = _write_regions(
        tmp_path,
        [("World", _rectangle_polygon(-180, -90, 180, 90))],
    )
    df = pd.DataFrame({"lon": [179.9, 180.0], "lat": [89.9, 90.0]})
    with pytest.warns(UserWarning, match="single"):
        with pytest.raises(ValueError, match="train_df"):
            SpatialSplitter(grid_size=1.0).split(
                df,
                lon_col="lon",
                lat_col="lat",
                region_path=region_path,
                region_col="region",
                test_size=1,
            )


def test_rejects_missing_region_path(
    many_grid_df: pd.DataFrame, tmp_path: Path
) -> None:
    """Raise a validation error when region_path does not exist."""
    with pytest.raises(ValidationError, match="region_path"):
        _split(many_grid_df, tmp_path / "missing.geojson")


@pytest.mark.parametrize("region_path", [None, 123])
def test_rejects_invalid_region_path_type(
    many_grid_df: pd.DataFrame,
    region_path: object,
) -> None:
    """Raise a validation error for non-path region_path inputs."""
    with pytest.raises(ValidationError, match="region_path"):
        _split(many_grid_df, cast(Path, region_path))


def test_rejects_region_path_directory(
    many_grid_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Raise a validation error when region_path points to a directory."""
    with pytest.raises(ValidationError, match="region_path"):
        _split(many_grid_df, tmp_path)


def test_rejects_missing_region_column(
    many_grid_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Raise a value error when region_col is absent in the boundary file."""
    region_path = _write_regions(
        tmp_path,
        [("Region_A", _rectangle_polygon(0, 0, 10, 10))],
        region_col="name",
    )
    with pytest.raises(ValueError, match="region"):
        _split(many_grid_df, region_path)


def test_rejects_region_file_without_crs(
    many_grid_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Raise a value error when the region file has no explicit CRS."""
    region_path = _write_regions(
        tmp_path,
        [("Region_A", _rectangle_polygon(0, 0, 10, 10))],
        crs=None,
    )
    with pytest.raises(ValueError, match="CRS"):
        _split(many_grid_df, region_path)


def test_assigns_grid_centers_to_expected_regions(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
) -> None:
    """Assign each grid centroid to the expected region polygon."""
    grid_table = pd.DataFrame(
        {
            "_spatialsplit_group": ["180_91", "190_91"],
            "_spatialsplit_center_x": [0.5, 10.5],
            "_spatialsplit_center_y": [1.5, 1.5],
        }
    )
    grid_region = _assign_region_by_grid_centroid_duckdb(
        grid_table,
        _config(many_grid_df, two_region_path),
    ).set_index("_spatialsplit_group")
    assert grid_region.loc["180_91", "_spatialsplit_region"] == "Region_A"
    assert grid_region.loc["190_91", "_spatialsplit_region"] == "Region_B"


def test_multiple_region_matches_warn_and_choose_sorted_first(tmp_path: Path) -> None:
    """Warn on multiple matches and pick the alphabetically first region label."""
    region_path = _write_regions(
        tmp_path,
        [
            ("Region_B", _rectangle_polygon(0, 0, 10, 10)),
            ("Region_A", _rectangle_polygon(0, 0, 10, 10)),
        ],
    )
    df = pd.DataFrame({"lon": [1.2, 2.2], "lat": [1.2, 1.2]})
    grid_table = pd.DataFrame(
        {
            "_spatialsplit_group": ["181_91"],
            "_spatialsplit_center_x": [1.5],
            "_spatialsplit_center_y": [1.5],
        }
    )
    with pytest.warns(UserWarning, match="multiple"):
        grid_region = _assign_region_by_grid_centroid_duckdb(
            grid_table,
            _config(df, region_path),
        )
    assert grid_region.loc[0, "_spatialsplit_region"] == "Region_A"


def test_unmatched_grids_are_dropped_with_warning(tmp_path: Path) -> None:
    """Drop rows from grids without region matches and emit a warning."""
    region_path = _write_regions(
        tmp_path, [("Region_A", _rectangle_polygon(0, 0, 10, 10))]
    )
    df = pd.DataFrame({"lon": [1.2, 2.2, 30.2], "lat": [1.2, 1.2, 1.2]})
    with pytest.warns(UserWarning, match="unmatched"):
        train_df, test_df = _split(df, region_path, test_size=1)
    combined = _combined(train_df, test_df)
    assert list(combined["lon"]) == [1.2, 2.2]


def test_all_unmatched_grids_raise_error(tmp_path: Path) -> None:
    """Raise a value error when all rows are unmatched to regions."""
    region_path = _write_regions(
        tmp_path, [("Region_A", _rectangle_polygon(0, 0, 10, 10))]
    )
    df = pd.DataFrame({"lon": [30.2, 31.2], "lat": [1.2, 1.2]})
    with pytest.raises(ValueError, match="unmatched"):
        _split(df, region_path, test_size=1)


def test_each_multi_grid_region_has_train_and_test_groups(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
) -> None:
    """Ensure each multi-grid region contributes rows to both train and test."""
    train_df, test_df = _split(many_grid_df, two_region_path, test_size=0.4)
    assert not train_df.loc[train_df["lon"] < 10].empty
    assert not test_df.loc[test_df["lon"] < 10].empty
    assert not train_df.loc[train_df["lon"] >= 10].empty
    assert not test_df.loc[test_df["lon"] >= 10].empty
    _assert_core_split_invariants(train_df, test_df)


def test_integer_test_size_controls_test_group_count_per_region(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
) -> None:
    """Use integer test_size as a per-region test-group count."""
    train_df, test_df = _split(many_grid_df, two_region_path, test_size=2)
    assert test_df.loc[test_df["lon"] < 10, "lon"].nunique() == 2
    assert test_df.loc[test_df["lon"] >= 10, "lon"].nunique() == 2
    _assert_core_split_invariants(train_df, test_df)


def test_integer_test_size_cannot_consume_all_region_groups(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
) -> None:
    """Raise an error when integer test_size would leave no train groups."""
    with pytest.raises(ValueError, match="test_size"):
        _split(many_grid_df, two_region_path, test_size=5)


def test_warns_when_test_contains_labels_absent_from_train(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
) -> None:
    """Warn when the test split contains a label absent from train."""
    baseline_train, baseline_test = _split(many_grid_df, two_region_path)
    df = many_grid_df.assign(species="shared")
    df.loc[baseline_test.index[0], "species"] = "test_only"

    assert not baseline_train.empty
    with pytest.warns(UserWarning, match="test.*train.*test_only"):
        _split(df, two_region_path, label_col="species")


def test_does_not_warn_for_train_only_labels(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
) -> None:
    """Do not warn when labels are absent from test but present in train."""
    baseline_train, _ = _split(many_grid_df, two_region_path)
    df = many_grid_df.assign(species="shared")
    df.loc[baseline_train.index[0], "species"] = "train_only"

    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        _split(df, two_region_path, label_col="species")

    messages = [str(record.message) for record in records]
    assert not any("test labels" in message for message in messages)


def test_region_simplify_tolerance_runs_in_duckdb(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
) -> None:
    """Accept a region simplify tolerance and preserve split invariants."""
    train_df, test_df = _split(
        many_grid_df,
        two_region_path,
        region_simplify_tolerance=0.0,
    )
    _assert_core_split_invariants(train_df, test_df)


@pytest.mark.parametrize("tolerance", [-0.1, math.nan, math.inf])
def test_rejects_invalid_region_simplify_tolerance(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
    tolerance: float,
) -> None:
    """Raise a validation error for invalid simplify tolerances."""
    with pytest.raises(ValidationError, match="region_simplify_tolerance"):
        _split(
            many_grid_df,
            two_region_path,
            region_simplify_tolerance=tolerance,
        )


def test_projected_crs_split_uses_meter_grid_and_region_assignment(
    two_region_path: Path,
) -> None:
    """Transform lon/lat points to projected CRS before grid assignment."""
    df = pd.DataFrame(
        {
            "lon": [0.2, 0.3, 1.2, 10.2, 10.3, 11.2],
            "lat": [1.2, 1.3, 1.2, 1.2, 1.3, 1.2],
        }
    )

    train_df, test_df = _split(
        df,
        two_region_path,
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


def test_group_folds_projected_crs_uses_projected_grid_coordinates() -> None:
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

    assignment = _group_folds(df, grid_size=10_000, crs=3035, n_splits=2)
    fold_counts_per_grid = (
        pd.DataFrame({"grid": grid_keys, "fold": assignment})
        .groupby("grid")["fold"]
        .nunique()
    )

    assert set(assignment) == {0, 1}
    assert fold_counts_per_grid.max() == 1


def test_projected_coordinate_helper_preserves_non_default_index_alignment(
    two_region_path: Path,
) -> None:
    """Restore projected coordinates to their original non-default row indexes."""
    df = pd.DataFrame(
        {
            "lon": [10.2, 0.2, 11.2, 1.2],
            "lat": [1.2, 1.2, 1.2, 1.2],
        },
        index=[30, 10, 40, 20],
    )
    config = _config(df, two_region_path, grid_size=100_000, crs=3857)
    projected = _add_projected_grid_coordinates_duckdb(df, config)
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


def test_reused_splitter_keeps_grid_ids_stable(two_region_path: Path) -> None:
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
        region_path=two_region_path,
        region_col="region",
        test_size=1,
        keep_grid_id=True,
        random_state=7,
    )
    subset_train, subset_test = splitter.split(
        pd.concat([train_df, test_df]).sort_index().drop(columns=["grid_id"]),
        lon_col="lon",
        lat_col="lat",
        region_path=two_region_path,
        region_col="region",
        test_size=1,
        keep_grid_id=True,
        random_state=9,
    )

    first_ids = pd.concat([train_df, test_df]).sort_index()["grid_id"]
    second_ids = pd.concat([subset_train, subset_test]).sort_index()["grid_id"]
    pd.testing.assert_series_equal(first_ids, second_ids)


def test_single_grid_region_goes_to_test_with_warning(tmp_path: Path) -> None:
    """Assign single-grid regions entirely to test and emit a warning."""
    region_path = _write_regions(
        tmp_path,
        [
            ("Region_A", _rectangle_polygon(0, 0, 10, 10)),
            ("Region_B", _rectangle_polygon(10, 0, 20, 10)),
        ],
    )
    df = pd.DataFrame(
        {
            "lon": [0.2, 10.2, 11.2, 12.2, 13.2, 14.2],
            "lat": [1.2] * 6,
        }
    )
    with pytest.warns(UserWarning, match="single"):
        train_df, test_df = _split(df, region_path, test_size=1)
    assert 0.2 not in set(train_df["lon"])
    assert set(test_df.loc[test_df["lon"] < 10, "lon"]) == {0.2}
    _assert_core_split_invariants(train_df, test_df)


def test_output_fields_and_row_counts(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
) -> None:
    """Preserve user columns, hide split bookkeeping, and keep row totals stable."""
    train_df, test_df = _split(many_grid_df, two_region_path)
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
    two_region_path: Path,
) -> None:
    """Return public grid IDs while continuing to hide internal split columns."""
    train_df, test_df = _split(many_grid_df, two_region_path, keep_grid_id=True)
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
    two_region_path: Path,
) -> None:
    """Produce identical splits when random_state is unchanged."""
    train_1, test_1 = _split(many_grid_df, two_region_path, random_state=7)
    train_2, test_2 = _split(many_grid_df, two_region_path, random_state=7)
    assert list(train_1.index) == list(train_2.index)
    assert list(test_1.index) == list(test_2.index)


def test_different_random_state_can_change_split(
    many_grid_df: pd.DataFrame,
    two_region_path: Path,
) -> None:
    """Allow different random_state values to produce different splits."""
    train_1, test_1 = _split(many_grid_df, two_region_path, random_state=7)
    train_2, test_2 = _split(many_grid_df, two_region_path, random_state=9)
    assert list(train_1.index) != list(train_2.index) or list(test_1.index) != list(
        test_2.index
    )
