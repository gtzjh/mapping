from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL0_DIR = PROJECT_ROOT / "model0"
if str(MODEL0_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL0_DIR))

import data_clean2  # noqa: E402


EXPECTED_OUTPUT_COLUMNS = (
    "year",
    "decimalLatitude",
    "decimalLongitude",
    "family",
    "genus",
    "species",
    "lifeform",
    *(f"A{i:02d}" for i in range(64)),
    "ECO_NAME",
    "BIOME_NAME",
    "REALM",
)


def test_public_api_exposes_cleaner_without_top_level_data_clean() -> None:
    assert hasattr(data_clean2, "Cleaner")
    assert not hasattr(data_clean2, "data_clean")


def test_path_constants_use_pipeline_directories() -> None:
    assert data_clean2.STEP4_DIR == Path("sync/step4_clean")
    assert data_clean2.STEP9_DIR == Path("sync/step9_tag_ecoregion")
    assert data_clean2.STEP12_DIR == Path("sync/step12_extract")
    assert data_clean2.PARQUET_FILE_PATTERN == "global_*.parquet"


@pytest.mark.parametrize("target_level", ["species", "genus", "family"])
def test_cleaner_accepts_supported_target_levels(target_level: data_clean2.TargetLevel) -> None:
    cleaner = data_clean2.Cleaner(target_level=target_level)

    assert cleaner.target_level == target_level


def test_cleaner_rejects_invalid_target_level() -> None:
    with pytest.raises(ValueError, match="target_level"):
        data_clean2.Cleaner(target_level="order")


def test_clean_public_signature_matches_scaffold_spec() -> None:
    signature = inspect.signature(data_clean2.Cleaner.clean)

    assert list(signature.parameters) == [
        "self",
        "year",
        "bounding_box",
        "lifeform",
        "max_coordinate_uncertainty_in_meters",
        "minimum_records",
    ]
    assert signature.parameters["year"].default is None
    assert signature.parameters["bounding_box"].default is None
    assert signature.parameters["lifeform"].default is None
    assert signature.parameters["max_coordinate_uncertainty_in_meters"].default == 10
    assert signature.parameters["minimum_records"].default == 10
    assert all(
        parameter.kind is inspect.Parameter.KEYWORD_ONLY
        for name, parameter in signature.parameters.items()
        if name != "self"
    )


def test_clean_normalizes_public_config_and_caches_same_parameters() -> None:
    cleaner = data_clean2.Cleaner(target_level="species")
    first = cleaner.clean(
        year=[2024, 2023],
        bounding_box={"lon_max": 30, "lat_min": -10, "lat_max": None},
        lifeform="tree",
        max_coordinate_uncertainty_in_meters=5,
        minimum_records=3,
    )

    assert cleaner._clean_config == data_clean2.CleanConfig(
        year=(2024, 2023),
        bounding_box=(("lat_min", -10.0), ("lon_max", 30.0)),
        lifeform="tree",
        max_coordinate_uncertainty_in_meters=5.0,
        minimum_records=3,
    )

    first.loc["synthetic", data_clean2.YEAR_COLUMN] = 2024
    second = cleaner.clean(
        year=[2024, 2023],
        bounding_box={"lon_max": 30, "lat_min": -10, "lat_max": None},
        lifeform="tree",
        max_coordinate_uncertainty_in_meters=5,
        minimum_records=3,
    )

    assert second.empty


def test_clean_rejects_changed_parameters_after_cache() -> None:
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaner.clean(year=(2024,))

    with pytest.raises(RuntimeError, match="different config"):
        cleaner.clean(year=(2023,))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"year": "2024"}, "year"),
        ({"year": [2024, True]}, "year"),
        ({"year": [2024, 2023.5]}, "year"),
        ({"minimum_records": 0}, "minimum_records"),
        ({"minimum_records": True}, "minimum_records"),
        ({"minimum_records": 1.5}, "minimum_records"),
        ({"max_coordinate_uncertainty_in_meters": -1}, "max_coordinate_uncertainty_in_meters"),
        ({"max_coordinate_uncertainty_in_meters": True}, "max_coordinate_uncertainty_in_meters"),
        ({"max_coordinate_uncertainty_in_meters": float("nan")}, "max_coordinate_uncertainty_in_meters"),
        ({"max_coordinate_uncertainty_in_meters": float("inf")}, "max_coordinate_uncertainty_in_meters"),
        ({"max_coordinate_uncertainty_in_meters": float("-inf")}, "max_coordinate_uncertainty_in_meters"),
        ({"bounding_box": {"region": 1}}, "unsupported"),
        ({"bounding_box": {"lat_min": "north"}}, "numeric"),
        ({"bounding_box": {"lat_min": -91.0}}, "latitude"),
        ({"bounding_box": {"lat_max": 91.0}}, "latitude"),
        ({"bounding_box": {"lon_min": -181.0}}, "longitude"),
        ({"bounding_box": {"lon_max": 181.0}}, "longitude"),
        ({"bounding_box": {"lat_min": 10.0, "lat_max": 0.0}}, "min.*max"),
        ({"bounding_box": {"lon_min": 20.0, "lon_max": 0.0}}, "min.*max"),
    ],
)
def test_clean_validates_public_parameters(kwargs: dict[str, object], message: str) -> None:
    cleaner = data_clean2.Cleaner(target_level="species")

    with pytest.raises(ValueError, match=message):
        cleaner.clean(**kwargs)


def test_sparse_public_signature_matches_scaffold_spec() -> None:
    signature = inspect.signature(data_clean2.Cleaner.sparse)

    assert list(signature.parameters) == [
        "self",
        "target_taxon",
        "negative_sample_ratio",
        "negative_stratified_col",
        "exclude_target_genus",
        "random_state",
    ]
    assert signature.parameters["target_taxon"].default is inspect.Parameter.empty
    assert signature.parameters["negative_sample_ratio"].default is None
    assert signature.parameters["negative_stratified_col"].default == data_clean2.SPECIES_COLUMN
    assert signature.parameters["exclude_target_genus"].default is False
    assert signature.parameters["random_state"].default == 0
    assert all(
        parameter.kind is inspect.Parameter.KEYWORD_ONLY
        for name, parameter in signature.parameters.items()
        if name != "self"
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"target_taxon": ""}, "target_taxon"),
        ({"target_taxon": "   "}, "target_taxon"),
        ({"target_taxon": []}, "target_taxon"),
        ({"target_taxon": [""]}, "target_taxon"),
        ({"target_taxon": ["   "]}, "target_taxon"),
        ({"target_taxon": ["Quercus robur", 1]}, "target_taxon"),
        ({"negative_sample_ratio": -0.1}, "negative_sample_ratio"),
        ({"negative_sample_ratio": True}, "negative_sample_ratio"),
        ({"negative_sample_ratio": 0.5}, "negative_sample_ratio"),
        ({"negative_stratified_col": "realm"}, "negative_stratified_col"),
    ],
)
def test_sparse_validates_public_parameters(kwargs: dict[str, object], message: str) -> None:
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaner.clean()

    sparse_kwargs = {"target_taxon": "Quercus robur", **kwargs}

    with pytest.raises(ValueError, match=message):
        cleaner.sparse(**sparse_kwargs)


@pytest.mark.parametrize(
    "target_taxon",
    ["Quercus robur", ["Quercus robur"], ("Quercus robur", "Quercus petraea")],
)
def test_sparse_accepts_target_taxon_forms_and_public_options(
    target_taxon: str | list[str] | tuple[str, ...],
) -> None:
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaner.clean()

    sparse = cleaner.sparse(
        target_taxon=target_taxon,
        negative_sample_ratio=0,
        exclude_target_genus=True,
        random_state=42,
    )

    assert sparse.empty


def test_sparse_strips_target_taxon_values_for_validation() -> None:
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaner.clean()

    sparse = cleaner.sparse(target_taxon=[" Quercus robur "])

    assert sparse.empty


def test_empty_output_frame_uses_id_index_and_output_columns() -> None:
    frame = data_clean2.empty_output_frame()

    assert frame.index.name == data_clean2.INDEX_COLUMN
    assert frame.index.dtype == object
    assert data_clean2.OUTPUT_COLUMNS == EXPECTED_OUTPUT_COLUMNS
    assert tuple(frame.columns) == EXPECTED_OUTPUT_COLUMNS
    assert data_clean2.LULC_COLUMN not in frame.columns
    assert data_clean2.COORDINATE_UNCERTAINTY_COLUMN not in frame.columns
    assert data_clean2.URBAN_COLUMN not in frame.columns
