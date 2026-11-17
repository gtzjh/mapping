from __future__ import annotations

from copy import deepcopy
import importlib
import inspect
from pathlib import Path
import sys
from unittest.mock import Mock

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL0_DIR = PROJECT_ROOT / "model0"
if str(MODEL0_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL0_DIR))

data_clean2 = importlib.import_module("data_clean")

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


def write_parquet(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def patch_input_dirs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> dict[str, Path]:
    paths = {
        "step4": tmp_path / "sync" / "step4_clean",
        "step9": tmp_path / "sync" / "step9_tag_ecoregion",
        "step12": tmp_path / "sync" / "step12_extract",
    }
    monkeypatch.setattr(data_clean2, "STEP4_DIR", paths["step4"])
    monkeypatch.setattr(data_clean2, "STEP9_DIR", paths["step9"])
    monkeypatch.setattr(data_clean2, "STEP12_DIR", paths["step12"])
    return paths


@pytest.fixture(autouse=True)
def isolate_default_input_dirs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    if request.node.name == "test_path_constants_use_pipeline_directories":
        return
    patch_input_dirs(monkeypatch, tmp_path / "isolated_default")


def step4_row(row_id: str, **values: object) -> dict[str, object]:
    defaults = {
        "year": 2024,
        "lat": 45.0,
        "lon": 10.0,
        "uncertainty": 5.0,
        "family": "Family",
        "genus": "Genus",
        "species": "Species",
        "lifeform": "tree",
    } | values
    return {
        data_clean2.INDEX_COLUMN: row_id,
        data_clean2.YEAR_COLUMN: defaults["year"],
        data_clean2.LATITUDE_COLUMN: defaults["lat"],
        data_clean2.LONGITUDE_COLUMN: defaults["lon"],
        data_clean2.COORDINATE_UNCERTAINTY_COLUMN: defaults["uncertainty"],
        data_clean2.FAMILY_COLUMN: defaults["family"],
        data_clean2.GENUS_COLUMN: defaults["genus"],
        data_clean2.SPECIES_COLUMN: defaults["species"],
        data_clean2.LIFEFORM_COLUMN: defaults["lifeform"],
        "countryCode": "FR",
        "datasetKey": "dataset",
        "scientificName": defaults["species"],
    }


def step9_row(row_id: str, **values: object) -> dict[str, object]:
    defaults = {
        "lat": 45.0,
        "lon": 10.0,
        "eco": "eco",
        "biome": "biome",
        "realm": "realm",
    } | values
    return {
        data_clean2.INDEX_COLUMN: row_id,
        data_clean2.LATITUDE_COLUMN: defaults["lat"],
        data_clean2.LONGITUDE_COLUMN: defaults["lon"],
        data_clean2.ECO_NAME_COLUMN: defaults["eco"],
        data_clean2.BIOME_NAME_COLUMN: defaults["biome"],
        data_clean2.REALM_COLUMN: defaults["realm"],
    }


def step12_row(row_id: str, **values: object) -> dict[str, object]:
    defaults = {
        "year": 2024,
        "lat": 45.0,
        "lon": 10.0,
        "lulc": 2,
        "feature_value": 1.0,
    } | values
    return {
        data_clean2.INDEX_COLUMN: row_id,
        data_clean2.YEAR_COLUMN: defaults["year"],
        data_clean2.LATITUDE_COLUMN: defaults["lat"],
        data_clean2.LONGITUDE_COLUMN: defaults["lon"],
        **{
            column: defaults["feature_value"]
            for column in data_clean2.FEATURE_COLUMNS
        },
        data_clean2.LULC_COLUMN: defaults["lulc"],
    }


def write_complete_sources(
    paths: dict[str, Path],
    *,
    step4_rows: list[dict[str, object]],
    step9_rows: list[dict[str, object]],
    step12_rows: list[dict[str, object]],
    year: int = 2024,
) -> None:
    write_parquet(paths["step4"] / f"global_{year}.parquet", step4_rows)
    write_parquet(paths["step9"] / f"global_{year}.parquet", step9_rows)
    write_parquet(paths["step12"] / f"global_{year}.parquet", step12_rows)


def test_public_api_exposes_function_without_custom_classes() -> None:
    assert inspect.isfunction(data_clean2.clean_data)
    assert not hasattr(data_clean2, "Cleaner")
    assert not hasattr(data_clean2, "data_clean")
    assert [
        value
        for value in vars(data_clean2).values()
        if inspect.isclass(value) and value.__module__ == data_clean2.__name__
    ] == []


def test_path_constants_use_pipeline_directories() -> None:
    assert data_clean2.STEP4_DIR == Path("sync/step8_spThin")
    assert data_clean2.STEP9_DIR == Path("sync/step9_tag_ecoregion")
    assert data_clean2.STEP12_DIR == Path("sync/step12_extract")
    assert data_clean2.PARQUET_FILE_PATTERN == "global_*.parquet"


@pytest.mark.parametrize("target_level", ["species", "genus", "family"])
def test_clean_accepts_supported_target_levels(
    target_level: data_clean2.TargetLevel,
) -> None:
    cleaned = data_clean2.clean_data(target_level=target_level)
    pd.testing.assert_frame_equal(cleaned, data_clean2.empty_output_frame())


def test_clean_public_signature_matches_scaffold_spec() -> None:
    signature = inspect.signature(data_clean2.clean_data)

    assert list(signature.parameters) == [
        "target_level",
        "year",
        "bounding_box",
        "lifeform",
        "exclude_taxa",
        "rules",
    ]
    assert (
        signature.parameters["target_level"].default is inspect.Parameter.empty
    )
    assert signature.parameters["year"].default is None
    assert signature.parameters["bounding_box"].default is None
    assert signature.parameters["lifeform"].default is None
    assert signature.parameters["exclude_taxa"].default is None
    assert signature.parameters["rules"].default is None
    assert all(
        parameter.kind is inspect.Parameter.KEYWORD_ONLY
        for parameter in signature.parameters.values()
    )


def test_clean_normalizes_public_config_and_keeps_calls_independent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[step4_row("target")],
        step9_rows=[step9_row("target")],
        step12_rows=[step12_row("target")],
    )

    first = data_clean2.clean_data(
        target_level="species",
        year=[2024],
        bounding_box={"lon_max": 30, "lat_min": -10, "lat_max": None},
        lifeform=["tree", "tree"],
        exclude_taxa=[" Absent species ", "Absent species"],
        rules={
            "max_coordinate_uncertainty_in_meters": 5,
            "minimum_records": 1,
            "strict_lifeform_filter": True,
        },
    )
    assert first.index.tolist() == ["target"]
    expected = first.copy()
    first.loc["target", data_clean2.SPECIES_COLUMN] = "Mutated species"
    second = data_clean2.clean_data(
        target_level="species",
        year=(2024,),
        bounding_box={"lat_min": -10.0, "lon_max": 30.0},
        lifeform=("tree",),
        exclude_taxa=("Absent species",),
        rules={
            "max_coordinate_uncertainty_in_meters": 5.0,
            "minimum_records": 1,
            "strict_lifeform_filter": True,
        },
    )
    pd.testing.assert_frame_equal(second, expected)


def test_clean_retries_after_initial_read_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[step4_row("target", species="Target species")],
        step9_rows=[step9_row("target")],
        step12_rows=[step12_row("target")],
    )
    original_dataset = data_clean2.ds.dataset
    should_fail = True

    def fail_once(*args: object, **kwargs: object) -> object:
        nonlocal should_fail
        if should_fail:
            should_fail = False
            raise OSError("transient read failure")
        return original_dataset(*args, **kwargs)

    monkeypatch.setattr(data_clean2.ds, "dataset", fail_once)

    with pytest.raises(OSError, match="transient read failure"):
        data_clean2.clean_data(
            target_level="species", year=(2024,), rules={"minimum_records": 1}
        )

    cleaned = data_clean2.clean_data(
        target_level="species", year=(2024,), rules={"minimum_records": 1}
    )

    assert cleaned.index.tolist() == ["target"]


def test_empty_output_frame_uses_id_index_and_output_columns() -> None:
    frame = data_clean2.empty_output_frame()

    assert frame.index.name == data_clean2.INDEX_COLUMN
    assert frame.index.dtype == object
    assert data_clean2.OUTPUT_COLUMNS == EXPECTED_OUTPUT_COLUMNS
    assert tuple(frame.columns) == EXPECTED_OUTPUT_COLUMNS
    assert not hasattr(data_clean2, "URBAN_COLUMN")
    assert data_clean2.LULC_COLUMN not in frame.columns
    assert data_clean2.COORDINATE_UNCERTAINTY_COLUMN not in frame.columns
    assert "URBAN" not in frame.columns


def test_clean_reads_three_sources_and_uses_step4_coordinates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(
                "shared-a", lat=45.0, lon=10.0, species="Target species"
            ),
            step4_row(
                "shared-b", lat=46.0, lon=11.0, species="Target species"
            ),
            step4_row(
                "step4-only", lat=47.0, lon=12.0, species="Target species"
            ),
        ],
        step9_rows=[
            step9_row(
                "shared-a",
                lat=44.0,
                lon=9.0,
                eco="eco-a",
                biome="biome-a",
                realm="realm-a",
            ),
            step9_row(
                "shared-b",
                lat=44.5,
                lon=9.5,
                eco="eco-b",
                biome="biome-b",
                realm="realm-b",
            ),
            step9_row("step9-only", eco="eco-c"),
        ],
        step12_rows=[
            step12_row("shared-a", lat=43.0, lon=8.0, feature_value=0.1),
            step12_row("shared-b", lat=43.5, lon=8.5, feature_value=0.2),
            step12_row("step12-only", feature_value=0.3),
        ],
    )

    cleaned = data_clean2.clean_data(
        target_level="species",
        year=(2024,),
        bounding_box={
            "lat_min": 40.0,
            "lat_max": 50.0,
            "lon_min": 0.0,
            "lon_max": 20.0,
        },
        rules={"minimum_records": 1},
    )

    assert cleaned.index.name == data_clean2.INDEX_COLUMN
    assert cleaned.index.tolist() == ["shared-a", "shared-b"]
    assert cleaned.columns.tolist() == list(data_clean2.OUTPUT_COLUMNS)
    assert cleaned[data_clean2.LATITUDE_COLUMN].tolist() == [45.0, 46.0]
    assert cleaned[data_clean2.LONGITUDE_COLUMN].tolist() == [10.0, 11.0]
    assert cleaned[data_clean2.ECO_NAME_COLUMN].tolist() == ["eco-a", "eco-b"]
    assert cleaned[data_clean2.BIOME_NAME_COLUMN].tolist() == [
        "biome-a",
        "biome-b",
    ]
    assert cleaned[data_clean2.REALM_COLUMN].tolist() == ["realm-a", "realm-b"]
    assert cleaned[data_clean2.FEATURE_COLUMNS[0]].tolist() == [0.1, 0.2]
    assert data_clean2.LULC_COLUMN not in cleaned.columns
    assert data_clean2.COORDINATE_UNCERTAINTY_COLUMN not in cleaned.columns


def test_clean_filters_by_global_year_filename_rows_and_bounding_box(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row("kept", species="Kept species"),
            step4_row(
                "step4-row-year-filtered",
                year=2023,
                species="Old step4 species",
            ),
            step4_row("step9-outside-bbox", species="Outside step9 species"),
            step4_row(
                "step12-row-year-filtered", species="Old step12 species"
            ),
            step4_row(
                "step9-wrong-filename", species="Wrong filename species"
            ),
        ],
        step9_rows=[
            step9_row("kept", eco="kept-eco"),
            step9_row("step4-row-year-filtered", eco="step4-old-eco"),
            step9_row(
                "step9-outside-bbox", lat=55.0, lon=10.0, eco="outside-eco"
            ),
            step9_row("step12-row-year-filtered", eco="step12-old-eco"),
        ],
        step12_rows=[
            step12_row("kept", feature_value=24.0),
            step12_row("step4-row-year-filtered", feature_value=23.0),
            step12_row("step9-outside-bbox", feature_value=55.0),
            step12_row(
                "step12-row-year-filtered", year=2023, feature_value=12.0
            ),
            step12_row("step9-wrong-filename", feature_value=9.0),
        ],
    )
    nonmatching_rows = [
        step4_row("ignored-nonmatching", species="Ignored species")
    ]
    write_parquet(paths["step4"] / "other_2024.parquet", nonmatching_rows)
    write_parquet(
        paths["step9"] / "other_2024.parquet",
        [step9_row("ignored-nonmatching")],
    )
    write_parquet(
        paths["step12"] / "other_2024.parquet",
        [step12_row("ignored-nonmatching")],
    )
    write_parquet(
        paths["step9"] / "global_2023.parquet",
        [step9_row("step9-wrong-filename")],
    )

    cleaned = data_clean2.clean_data(
        target_level="species",
        year=(2024,),
        bounding_box={
            "lat_min": 40.0,
            "lat_max": 50.0,
            "lon_min": 0.0,
            "lon_max": 20.0,
        },
        rules={"minimum_records": 1},
    )

    assert cleaned.index.tolist() == ["kept"]
    assert cleaned.loc["kept", data_clean2.SPECIES_COLUMN] == "Kept species"
    assert cleaned.loc["kept", data_clean2.ECO_NAME_COLUMN] == "kept-eco"
    assert cleaned.loc["kept", data_clean2.FEATURE_COLUMNS[0]] == 24.0


def test_clean_returns_empty_when_source_missing_requested_year_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[step4_row("kept-2024", year=2024, species="Kept species")],
        step9_rows=[step9_row("kept-2024")],
        step12_rows=[step12_row("kept-2024", year=2024)],
        year=2024,
    )
    write_parquet(
        paths["step9"] / "global_2023.parquet", [step9_row("kept-2023")]
    )
    write_parquet(
        paths["step12"] / "global_2023.parquet",
        [step12_row("kept-2023", year=2023)],
    )

    with caplog.at_level("WARNING", logger=data_clean2.__name__):
        cleaned = data_clean2.clean_data(
            target_level="species",
            year=(2023, 2024),
            rules={"minimum_records": 1},
        )

    assert cleaned.empty
    assert cleaned.index.name == data_clean2.INDEX_COLUMN
    assert cleaned.columns.tolist() == list(data_clean2.OUTPUT_COLUMNS)
    assert "Missing requested yearly parquet files" in caplog.text


def test_clean_missing_requested_source_file_returns_empty_and_warns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_parquet(
        paths["step4"] / "global_2024.parquet",
        [step4_row("kept-2024", species="Kept species")],
    )
    write_parquet(
        paths["step9"] / "global_2024.parquet", [step9_row("kept-2024")]
    )

    with caplog.at_level("WARNING", logger=data_clean2.__name__):
        cleaned = data_clean2.clean_data(
            target_level="species", year=(2024,), rules={"minimum_records": 1}
        )

    assert cleaned.empty
    assert cleaned.index.name == data_clean2.INDEX_COLUMN
    assert cleaned.columns.tolist() == list(data_clean2.OUTPUT_COLUMNS)
    assert "Missing requested yearly parquet files" in caplog.text
    assert "step12=0" in caplog.text


@pytest.mark.parametrize(
    ("uncertainty", "lulc", "options"),
    [
        (20.0, 2, {}),
        (5.0, 2, {"exclude_taxa": ["Species"]}),
        (5.0, 99, {}),
        (5.0, 11, {"rules": {"strict_lifeform_filter": True}}),
        (5.0, 2, {"rules": {"minimum_records": 2}}),
    ],
    ids=[
        "uncertainty",
        "exclusions",
        "lulc",
        "strict-lifeform",
        "minimum-records",
    ],
)
def test_clean_preserves_empty_output_schema_after_filters(
    *,
    uncertainty: float,
    lulc: int,
    options: dict[str, object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[step4_row("filtered", uncertainty=uncertainty)],
        step9_rows=[step9_row("filtered")],
        step12_rows=[step12_row("filtered", lulc=lulc)],
    )

    clean_options = options | {
        "rules": {"minimum_records": 1} | options.get("rules", {})
    }
    cleaned = data_clean2.clean_data(
        target_level="species", year=(2024,), **clean_options
    )
    expected = data_clean2.empty_output_frame()

    pd.testing.assert_frame_equal(cleaned, expected)
    cleaned.loc["synthetic", data_clean2.YEAR_COLUMN] = 2024
    pd.testing.assert_frame_equal(
        data_clean2.clean_data(
            target_level="species", year=(2024,), **clean_options
        ),
        expected,
    )


def test_clean_applies_uncertainty_lulc_and_minimum_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    step4_rows = [
        step4_row(
            "tree-a",
            species="Kept tree",
            family="Fagaceae",
            genus="Quercus",
            lifeform="tree",
            uncertainty="5",
        ),
        step4_row(
            "tree-b",
            species="Kept tree",
            family="Fagaceae",
            genus="Quercus",
            lifeform="tree",
            uncertainty="5",
        ),
        step4_row(
            "herb-a",
            species="Kept herb",
            family="Poaceae",
            genus="Poa",
            lifeform="herb",
            uncertainty="5",
        ),
        step4_row(
            "herb-b",
            species="Kept herb",
            family="Poaceae",
            genus="Poa",
            lifeform="herb",
            uncertainty="5",
        ),
        step4_row(
            "shrub-a",
            species="Sparse shrub",
            family="Rosaceae",
            genus="Rosa",
            lifeform="shrub",
            uncertainty="5",
        ),
        step4_row(
            "tree-lulc-11",
            species="Kept tree",
            lifeform="tree",
            uncertainty="5",
        ),
        step4_row(
            "tree-nonretained-lulc",
            species="Kept tree",
            lifeform="tree",
            uncertainty="5",
        ),
        step4_row(
            "tree-missing-uncertainty",
            species="Missing uncertainty",
            uncertainty=None,
        ),
        step4_row(
            "tree-text-uncertainty",
            species="Text uncertainty",
            uncertainty="unknown",
        ),
    ]
    row_ids = [row[data_clean2.INDEX_COLUMN] for row in step4_rows]
    step12_lulc = {
        "tree-a": 2,
        "tree-b": 2,
        "herb-a": 11,
        "herb-b": 11,
        "shrub-a": 11,
        "tree-lulc-11": 11,
        "tree-nonretained-lulc": 1,
        "tree-missing-uncertainty": 2,
        "tree-text-uncertainty": 2,
    }
    feature_values = {
        "tree-a": 1.0,
        "tree-b": 2.0,
        "herb-a": 3.0,
        "herb-b": 4.0,
        "shrub-a": 5.0,
        "tree-lulc-11": 6.0,
        "tree-nonretained-lulc": 9.0,
        "tree-missing-uncertainty": 7.0,
        "tree-text-uncertainty": 8.0,
    }
    write_complete_sources(
        paths,
        step4_rows=step4_rows,
        step9_rows=[step9_row(row_id) for row_id in row_ids],
        step12_rows=[
            step12_row(
                row_id,
                lulc=step12_lulc[row_id],
                feature_value=feature_values[row_id],
            )
            for row_id in row_ids
        ],
    )

    with caplog.at_level("INFO", logger=data_clean2.__name__):
        cleaned = data_clean2.clean_data(
            target_level="species",
            year=(2024,),
            rules={
                "max_coordinate_uncertainty_in_meters": 10,
                "minimum_records": 2,
            },
        )

    assert cleaned.index.tolist() == [
        "herb-a",
        "herb-b",
        "tree-a",
        "tree-b",
        "tree-lulc-11",
    ]
    assert cleaned[data_clean2.SPECIES_COLUMN].tolist() == [
        "Kept herb",
        "Kept herb",
        "Kept tree",
        "Kept tree",
        "Kept tree",
    ]
    assert cleaned[data_clean2.LIFEFORM_COLUMN].tolist() == [
        "herb",
        "herb",
        "tree",
        "tree",
        "tree",
    ]
    assert cleaned[data_clean2.FEATURE_COLUMNS[0]].tolist() == [
        3.0,
        4.0,
        1.0,
        2.0,
        6.0,
    ]
    assert data_clean2.LULC_COLUMN not in cleaned.columns
    assert data_clean2.COORDINATE_UNCERTAINTY_COLUMN not in cleaned.columns
    assert "coordinate uncertainty dropped 2 records" in caplog.text
    assert "LULC classes dropped 1 records" in caplog.text
    assert (
        "minimum records for species dropped 1 taxa and 1 records"
        in caplog.text
    )


def test_clean_strict_lifeform_filter_requires_matching_lulc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    step4_rows = [
        step4_row("tree-2", species="Tree species", lifeform="tree"),
        step4_row("tree-11", species="Tree species", lifeform="tree"),
        step4_row("shrub-2", species="Shrub species", lifeform="shrub"),
        step4_row("shrub-11", species="Shrub species", lifeform="shrub"),
        step4_row("herb-2", species="Herb species", lifeform="herb"),
        step4_row("herb-11", species="Herb species", lifeform="herb"),
    ]
    row_ids = [row[data_clean2.INDEX_COLUMN] for row in step4_rows]
    lulc_by_id = {
        "tree-2": 2,
        "tree-11": 11,
        "shrub-2": 2,
        "shrub-11": 11,
        "herb-2": 2,
        "herb-11": 11,
    }
    write_complete_sources(
        paths,
        step4_rows=step4_rows,
        step9_rows=[step9_row(row_id) for row_id in row_ids],
        step12_rows=[
            step12_row(row_id, lulc=lulc_by_id[row_id]) for row_id in row_ids
        ],
    )

    cleaned = data_clean2.clean_data(
        target_level="species",
        year=(2024,),
        rules={"minimum_records": 1, "strict_lifeform_filter": True},
    )

    assert cleaned.index.tolist() == ["herb-11", "shrub-11", "tree-2"]


@pytest.mark.parametrize(
    ("target_level", "expected_ids"),
    [
        ("species", ["a", "b"]),
        ("genus", ["a", "b", "c"]),
        ("family", ["a", "b", "c", "d"]),
    ],
)
def test_clean_minimum_records_uses_target_level(
    *,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    target_level: data_clean2.TargetLevel,
    expected_ids: list[str],
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    rows = [
        step4_row("a", family="F1", genus="G1", species="S1", uncertainty="5"),
        step4_row("b", family="F1", genus="G1", species="S1", uncertainty="5"),
        step4_row("c", family="F1", genus="G1", species="S2", uncertainty="5"),
        step4_row("d", family="F1", genus="G2", species="S3", uncertainty="5"),
        step4_row("e", family="F2", genus="G3", species="S4", uncertainty="5"),
    ]
    row_ids = [row[data_clean2.INDEX_COLUMN] for row in rows]
    write_complete_sources(
        paths,
        step4_rows=rows,
        step9_rows=[step9_row(row_id) for row_id in row_ids],
        step12_rows=[step12_row(row_id, lulc=2) for row_id in row_ids],
    )

    with caplog.at_level("INFO", logger=data_clean2.__name__):
        cleaned = data_clean2.clean_data(
            target_level=target_level,
            year=(2024,),
            rules={"minimum_records": 2},
        )

    assert cleaned.index.tolist() == expected_ids
    assert f"minimum records for {target_level} dropped" in caplog.text


@pytest.mark.parametrize(
    "case",
    [
        ("species", ["genus-match", "kept"], "species", (2, 0)),
        ("genus", ["kept", "species-match-only"], "genus", (0, 2)),
    ],
)
@pytest.mark.parametrize(
    "exclude_taxa",
    [
        [" Excluded species", "Excluded genus", "Excluded species"],
        (" Excluded species", "Excluded genus", "Excluded species"),
    ],
)
def test_clean_excludes_taxa_at_target_level_and_logs_record_counts(
    *,
    case: tuple,
    exclude_taxa: list[str] | tuple[str, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    target_level, expected_ids, target_column, expected_drop_counts = case
    paths = patch_input_dirs(monkeypatch, tmp_path)
    step4_rows = [
        step4_row(
            "species-match",
            genus="Excluded genus",
            species="Excluded species",
        ),
        step4_row(
            "genus-match",
            genus="Excluded genus",
            species="Kept species",
        ),
        step4_row(
            "species-match-only",
            genus="Kept genus",
            species="Excluded species",
        ),
        step4_row(
            "kept",
            genus="Kept genus",
            species="Kept species",
        ),
    ]
    write_complete_sources(
        paths,
        step4_rows=step4_rows,
        step9_rows=[
            step9_row(row[data_clean2.INDEX_COLUMN]) for row in step4_rows
        ],
        step12_rows=[
            step12_row(row[data_clean2.INDEX_COLUMN]) for row in step4_rows
        ],
    )

    with caplog.at_level("INFO", logger=data_clean2.__name__):
        cleaned = data_clean2.clean_data(
            target_level=target_level,
            year=(2024,),
            exclude_taxa=exclude_taxa,
            rules={"minimum_records": 1},
        )
    first_run_log = caplog.text

    pd.testing.assert_frame_equal(
        data_clean2.clean_data(
            target_level=target_level,
            year=(2024,),
            exclude_taxa=("Excluded species", "Excluded genus"),
            rules={"minimum_records": 1},
        ),
        cleaned,
    )
    assert cleaned.index.tolist() == expected_ids
    for taxon, dropped_records in zip(
        ("Excluded species", "Excluded genus"),
        expected_drop_counts,
        strict=True,
    ):
        assert (
            f"exclude_taxa {target_column}={taxon!r} "
            f"dropped {dropped_records} "
            f"records ({dropped_records / 4 * 100:.2f}% of 4 total records)."
            in first_run_log
        )
        assert (
            first_run_log.count(
                f"exclude_taxa {target_column}={taxon!r} dropped"
            )
            == 1
        )
    assert (
        "exclude_taxa total dropped 2 records (50.00% of 4 total records)."
        in first_run_log
    )


def test_clean_reads_sources_again_for_same_parameters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[step4_row("shared-a", species="Target species")],
        step9_rows=[step9_row("shared-a")],
        step12_rows=[step12_row("shared-a", lulc=2, feature_value=1.0)],
    )

    first = data_clean2.clean_data(
        target_level="species", year=(2024,), rules={"minimum_records": 1}
    )
    first.loc["shared-a", data_clean2.SPECIES_COLUMN] = "Mutated species"
    monkeypatch.setattr(data_clean2, "STEP4_DIR", tmp_path / "missing_step4")
    monkeypatch.setattr(data_clean2, "STEP9_DIR", tmp_path / "missing_step9")
    monkeypatch.setattr(data_clean2, "STEP12_DIR", tmp_path / "missing_step12")
    second = data_clean2.clean_data(
        target_level="species", year=(2024,), rules={"minimum_records": 1}
    )

    pd.testing.assert_frame_equal(second, data_clean2.empty_output_frame())


@pytest.mark.parametrize(
    "has_source_rows", [False, True], ids=["empty", "nonempty"]
)
def test_clean_accepts_different_parameters_on_later_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    has_source_rows: bool,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    if has_source_rows:
        write_complete_sources(
            paths,
            step4_rows=[step4_row("shared-a", species="Target species")],
            step9_rows=[step9_row("shared-a")],
            step12_rows=[step12_row("shared-a", lulc=2)],
        )

    result = data_clean2.clean_data(
        target_level="species", year=(2024,), rules={"minimum_records": 1}
    )
    assert result.empty == (not has_source_rows)

    second = data_clean2.clean_data(
        target_level="genus", year=(2023,), rules={"minimum_records": 2}
    )
    pd.testing.assert_frame_equal(second, data_clean2.empty_output_frame())


def test_clean_lifeform_parameter_prefilters_step4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(
                "shrub-a",
                species="Kept shrub",
                family="Rosaceae",
                genus="Rosa",
                lifeform="shrub",
            ),
            step4_row(
                "shrub-b",
                species="Kept shrub",
                family="Rosaceae",
                genus="Rosa",
                lifeform="shrub",
            ),
            step4_row(
                "herb-a",
                species="Kept herb",
                family="Poaceae",
                genus="Poa",
                lifeform="herb",
            ),
            step4_row(
                "herb-b",
                species="Kept herb",
                family="Poaceae",
                genus="Poa",
                lifeform="herb",
            ),
            step4_row(
                "tree-a",
                species="Kept tree",
                family="Fagaceae",
                genus="Quercus",
                lifeform="tree",
            ),
            step4_row(
                "tree-b",
                species="Kept tree",
                family="Fagaceae",
                genus="Quercus",
                lifeform="tree",
            ),
        ],
        step9_rows=[
            step9_row("shrub-a"),
            step9_row("shrub-b"),
            step9_row("herb-a"),
            step9_row("herb-b"),
            step9_row("tree-a"),
            step9_row("tree-b"),
        ],
        step12_rows=[
            step12_row("shrub-a", lulc=11, feature_value=0.5),
            step12_row("shrub-b", lulc=11, feature_value=0.75),
            step12_row("herb-a", lulc=11, feature_value=1.0),
            step12_row("herb-b", lulc=11, feature_value=2.0),
            step12_row("tree-a", lulc=2, feature_value=3.0),
            step12_row("tree-b", lulc=2, feature_value=4.0),
        ],
    )

    cleaned = data_clean2.clean_data(
        target_level="species",
        year=(2024,),
        lifeform="herb",
        rules={"minimum_records": 2},
    )

    assert cleaned.index.tolist() == ["herb-a", "herb-b"]
    assert cleaned[data_clean2.LIFEFORM_COLUMN].tolist() == ["herb", "herb"]
    assert cleaned[data_clean2.FEATURE_COLUMNS[0]].tolist() == [1.0, 2.0]


@pytest.mark.parametrize(
    "empty_source", [False, True], ids=["all-null", "empty"]
)
def test_clean_single_lifeform_filter_handles_all_null_source_values(
    empty_source: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[step4_row("null-lifeform", lifeform=None)],
        step9_rows=[step9_row("null-lifeform")],
        step12_rows=[step12_row("null-lifeform")],
    )
    if empty_source:
        step4_file = paths["step4"] / "global_2024.parquet"
        pd.read_parquet(step4_file).iloc[:0].to_parquet(
            step4_file, index=False
        )

    cleaned = data_clean2.clean_data(
        target_level="species",
        year=(2024,),
        lifeform="tree",
        rules={"minimum_records": 1},
    )

    pd.testing.assert_frame_equal(cleaned, data_clean2.empty_output_frame())


def test_clean_lifeform_sequence_prefilters_shrub_and_herb_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row("shrub-a", species="Kept shrub", lifeform="shrub"),
            step4_row("shrub-b", species="Kept shrub", lifeform="shrub"),
            step4_row("herb-a", species="Kept herb", lifeform="herb"),
            step4_row("herb-b", species="Kept herb", lifeform="herb"),
            step4_row("tree-a", species="Kept tree", lifeform="tree"),
            step4_row("tree-b", species="Kept tree", lifeform="tree"),
        ],
        step9_rows=[
            step9_row("shrub-a"),
            step9_row("shrub-b"),
            step9_row("herb-a"),
            step9_row("herb-b"),
            step9_row("tree-a"),
            step9_row("tree-b"),
        ],
        step12_rows=[
            step12_row("shrub-a", lulc=11),
            step12_row("shrub-b", lulc=11),
            step12_row("herb-a", lulc=11),
            step12_row("herb-b", lulc=11),
            step12_row("tree-a", lulc=2),
            step12_row("tree-b", lulc=2),
        ],
    )

    cleaned = data_clean2.clean_data(
        target_level="species",
        year=(2024,),
        lifeform=("shrub", "herb", "shrub"),
        rules={"minimum_records": 2},
    )

    pd.testing.assert_frame_equal(
        data_clean2.clean_data(
            target_level="species",
            year=[2024],
            lifeform=["shrub", "herb"],
            rules={"minimum_records": 2},
        ),
        cleaned,
    )
    assert cleaned.index.tolist() == ["herb-a", "herb-b", "shrub-a", "shrub-b"]
    assert cleaned[data_clean2.LIFEFORM_COLUMN].tolist() == [
        "herb",
        "herb",
        "shrub",
        "shrub",
    ]


@pytest.mark.parametrize("lifeform", [["shrub", "herb", "shrub"], [], ()])
def test_clean_lifeform_list_and_empty_sequences(
    lifeform: list[str] | tuple[str, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    step4_rows = [
        step4_row("shrub", species="Shrub", lifeform="shrub"),
        step4_row("herb", species="Herb", lifeform="herb"),
        step4_row("tree", species="Tree", lifeform="tree"),
    ]
    write_complete_sources(
        paths,
        step4_rows=step4_rows,
        step9_rows=[
            step9_row(row[data_clean2.INDEX_COLUMN]) for row in step4_rows
        ],
        step12_rows=[
            step12_row(row[data_clean2.INDEX_COLUMN]) for row in step4_rows
        ],
    )

    cleaned = data_clean2.clean_data(
        target_level="species",
        year=(2024,),
        lifeform=lifeform,
        rules={"minimum_records": 1},
    )

    expected = ["herb", "shrub"] if lifeform else ["herb", "shrub", "tree"]
    assert cleaned[data_clean2.LIFEFORM_COLUMN].tolist() == expected


@pytest.mark.parametrize(
    ("options", "expected_groups"),
    [
        ({}, ["base"]),
        ({"rules": None}, ["base"]),
        ({"rules": {}}, ["base"]),
        (
            {"rules": {"max_coordinate_uncertainty_in_meters": 11}},
            ["base", "uncertain"],
        ),
        ({"rules": {"minimum_records": 2}}, ["base", "sparse"]),
        ({"rules": {"strict_lifeform_filter": True}}, []),
    ],
)
def test_clean_rule_defaults_and_partial_overrides(
    options, expected_groups, monkeypatch, tmp_path
):
    paths = patch_input_dirs(monkeypatch, tmp_path)
    rows = [
        step4_row(f"{group}-{i}", species=group, uncertainty=uncertainty)
        for group, count, uncertainty in (
            ("base", 3, 10),
            ("sparse", 2, 5),
            ("uncertain", 3, 11),
        )
        for i in range(count)
    ]
    ids = [row["id"] for row in rows]
    write_complete_sources(
        paths,
        step4_rows=rows,
        step9_rows=[step9_row(row_id) for row_id in ids],
        step12_rows=[step12_row(row_id, lulc=11) for row_id in ids],
    )
    cleaned = data_clean2.clean_data(target_level="species", **options)
    assert cleaned.index.tolist() == sorted(
        row["id"] for row in rows if row["species"] in expected_groups
    )
    if not expected_groups:
        pd.testing.assert_frame_equal(
            cleaned, data_clean2.empty_output_frame()
        )


def test_clean_does_not_mutate_selection_or_rules(monkeypatch, tmp_path):
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[step4_row("target")],
        step9_rows=[step9_row("target")],
        step12_rows=[step12_row("target")],
    )
    options = {
        "year": [2024],
        "bounding_box": {"lon_max": "30", "lat_min": "-10", "lat_max": None},
        "lifeform": ["tree", "tree"],
        "exclude_taxa": [" Absent ", "Absent"],
        "rules": {"minimum_records": 1},
    }
    before = deepcopy(options)
    cleaned = data_clean2.clean_data(target_level="species", **options)
    assert cleaned.index.tolist() == ["target"]
    assert options == before


def test_clean_sees_replaced_source_data(monkeypatch, tmp_path):
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[step4_row("target", species="Before")],
        step9_rows=[step9_row("target")],
        step12_rows=[step12_row("target")],
    )
    first = data_clean2.clean_data(
        target_level="species", rules={"minimum_records": 1}
    )
    write_parquet(
        paths["step4"] / "global_2024.parquet",
        [step4_row("target", species="After")],
    )
    second = data_clean2.clean_data(
        target_level="species", rules={"minimum_records": 1}
    )
    assert first.loc["target", "species"] == "Before"
    assert second.loc["target", "species"] == "After"
    assert first is not second


def test_clean_checks_all_source_files_before_reading(monkeypatch, tmp_path):
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_parquet(
        paths["step4"] / "global_2024.parquet", [step4_row("target")]
    )
    reader = Mock(side_effect=AssertionError("read before source precheck"))
    monkeypatch.setattr(data_clean2.ds, "dataset", reader)
    cleaned = data_clean2.clean_data(target_level="species", year=[2024])
    pd.testing.assert_frame_equal(cleaned, data_clean2.empty_output_frame())
    reader.assert_not_called()


def test_clean_strict_filter_handles_missing_and_unknown_lifeforms(
    monkeypatch, tmp_path, caplog
):
    paths = patch_input_dirs(monkeypatch, tmp_path)
    rows = [
        step4_row("tree", lifeform="tree"),
        step4_row("shrub", lifeform="shrub"),
        step4_row("herb", lifeform="herb"),
        step4_row("unknown", lifeform="vine"),
        step4_row("missing", lifeform=None),
        step4_row("missing-lulc", lifeform="tree"),
    ]
    lulc = {"tree": 2, "shrub": 11, "herb": 11, "unknown": 2, "missing": 11}
    write_complete_sources(
        paths,
        step4_rows=rows,
        step9_rows=[step9_row(row["id"]) for row in rows],
        step12_rows=[
            step12_row(row["id"], lulc=lulc.get(row["id"])) for row in rows
        ],
    )
    with caplog.at_level("INFO", logger=data_clean2.__name__):
        cleaned = data_clean2.clean_data(
            target_level="species",
            rules={"minimum_records": 1, "strict_lifeform_filter": True},
        )
    assert cleaned.index.tolist() == ["herb", "shrub", "tree"]
    messages = caplog.messages
    lulc_message = "LULC classes dropped 1 records (16.67% of 6 records)."
    strict_message = (
        "strict lifeform/LULC dropped 2 records (40.00% of 5 records)."
    )
    assert messages.index(lulc_message) < messages.index(strict_message)


@pytest.mark.parametrize("target_level", ["species", "genus", "family"])
def test_clean_minimum_records_counts_missing_taxon_names(
    target_level, monkeypatch, tmp_path
):
    paths = patch_input_dirs(monkeypatch, tmp_path)
    rows = [
        step4_row(str(i)) | {target_level: None if i < 3 else "Sparse"}
        for i in range(5)
    ]
    write_complete_sources(
        paths,
        step4_rows=rows,
        step9_rows=[step9_row(row["id"]) for row in rows],
        step12_rows=[step12_row(row["id"]) for row in rows],
    )
    cleaned = data_clean2.clean_data(target_level=target_level)
    assert cleaned.index.tolist() == ["0", "1", "2"]
    assert cleaned[target_level].isna().all()


def test_clean_preserves_many_to_many_inner_joins(monkeypatch, tmp_path):
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[step4_row("same", lat=latitude) for latitude in (45, 46)],
        step9_rows=[step9_row("same", eco=eco) for eco in ("e1", "e2")],
        step12_rows=[
            step12_row("same", feature_value=value) for value in (1, 2)
        ],
    )
    cleaned = data_clean2.clean_data(target_level="species")
    assert cleaned.index.tolist() == ["same"] * 8
    assert sorted(
        cleaned[["decimalLatitude", "ECO_NAME", "A00"]].itertuples(
            index=False, name=None
        )
    ) == [
        (latitude, eco, value)
        for latitude in (45, 46)
        for eco in ("e1", "e2")
        for value in (1, 2)
    ]


def test_clean_step9_uses_filename_year_without_row_year_filter(
    monkeypatch, tmp_path
):
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[step4_row("target")],
        step9_rows=[step9_row("target") | {"year": 1990}],
        step12_rows=[step12_row("target")],
    )
    cleaned = data_clean2.clean_data(
        target_level="species", year=[2024], rules={"minimum_records": 1}
    )
    assert cleaned.index.tolist() == ["target"]
    assert cleaned.loc["target", "year"] == 2024
