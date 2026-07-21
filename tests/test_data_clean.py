from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL0_DIR = PROJECT_ROOT / "model0"
if str(MODEL0_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL0_DIR))

import data_clean as data_clean2  # noqa: E402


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


def step4_row(
    row_id: str,
    *,
    year: int = 2024,
    lat: float = 45.0,
    lon: float = 10.0,
    uncertainty: object = 5.0,
    family: str = "Family",
    genus: str = "Genus",
    species: str = "Species",
    lifeform: str = "tree",
) -> dict[str, object]:
    return {
        data_clean2.INDEX_COLUMN: row_id,
        data_clean2.YEAR_COLUMN: year,
        data_clean2.LATITUDE_COLUMN: lat,
        data_clean2.LONGITUDE_COLUMN: lon,
        data_clean2.COORDINATE_UNCERTAINTY_COLUMN: uncertainty,
        data_clean2.FAMILY_COLUMN: family,
        data_clean2.GENUS_COLUMN: genus,
        data_clean2.SPECIES_COLUMN: species,
        data_clean2.LIFEFORM_COLUMN: lifeform,
        "countryCode": "FR",
        "datasetKey": "dataset",
        "scientificName": species,
    }


def step9_row(
    row_id: str,
    *,
    lat: float = 45.0,
    lon: float = 10.0,
    eco: str = "eco",
    biome: str = "biome",
    realm: str = "realm",
) -> dict[str, object]:
    return {
        data_clean2.INDEX_COLUMN: row_id,
        data_clean2.LATITUDE_COLUMN: lat,
        data_clean2.LONGITUDE_COLUMN: lon,
        data_clean2.ECO_NAME_COLUMN: eco,
        data_clean2.BIOME_NAME_COLUMN: biome,
        data_clean2.REALM_COLUMN: realm,
    }


def step12_row(
    row_id: str,
    *,
    year: int = 2024,
    lat: float = 45.0,
    lon: float = 10.0,
    lulc: int = 2,
    feature_value: float = 1.0,
) -> dict[str, object]:
    return {
        data_clean2.INDEX_COLUMN: row_id,
        data_clean2.YEAR_COLUMN: year,
        data_clean2.LATITUDE_COLUMN: lat,
        data_clean2.LONGITUDE_COLUMN: lon,
        **{column: feature_value for column in data_clean2.FEATURE_COLUMNS},
        data_clean2.LULC_COLUMN: lulc,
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


def test_public_api_exposes_cleaner_without_top_level_data_clean() -> None:
    assert hasattr(data_clean2, "Cleaner")
    assert not hasattr(data_clean2, "data_clean")


def test_path_constants_use_pipeline_directories() -> None:
    assert data_clean2.STEP4_DIR == Path("sync/step4_clean")
    assert data_clean2.STEP9_DIR == Path("sync/step9_tag_ecoregion")
    assert data_clean2.STEP12_DIR == Path("sync/step12_extract")
    assert data_clean2.PARQUET_FILE_PATTERN == "global_*.parquet"


@pytest.mark.parametrize("target_level", ["species", "genus", "family"])
def test_cleaner_accepts_supported_target_levels(
    target_level: data_clean2.TargetLevel,
) -> None:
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
        "exclude_taxa",
        "max_coordinate_uncertainty_in_meters",
        "minimum_records",
        "strict_lifeform_filter",
    ]
    assert signature.parameters["year"].default is None
    assert signature.parameters["bounding_box"].default is None
    assert signature.parameters["lifeform"].default is None
    assert signature.parameters["exclude_taxa"].default is None
    assert signature.parameters["max_coordinate_uncertainty_in_meters"].default == 10
    assert signature.parameters["minimum_records"].default == 3
    assert signature.parameters["strict_lifeform_filter"].default is False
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
        strict_lifeform_filter=True,
    )

    assert not hasattr(data_clean2, "CleanConfig")
    assert cleaner._clean_config == (
        (2024, 2023),
        (("lat_min", -10.0), ("lon_max", 30.0)),
        "tree",
        None,
        5.0,
        3,
        True,
    )

    first.loc["synthetic", data_clean2.YEAR_COLUMN] = 2024
    second = cleaner.clean(
        year=[2024, 2023],
        bounding_box={"lon_max": 30, "lat_min": -10, "lat_max": None},
        lifeform="tree",
        max_coordinate_uncertainty_in_meters=5,
        minimum_records=3,
        strict_lifeform_filter=True,
    )

    assert second.empty


def test_clean_rejects_changed_parameters_after_cache() -> None:
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaner.clean(year=(2024,))

    with pytest.raises(RuntimeError, match="different config"):
        cleaner.clean(year=(2023,))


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
    original_read_dataset = data_clean2._read_dataset
    should_fail = True

    def fail_once(*args: object, **kwargs: object) -> pd.DataFrame:
        nonlocal should_fail
        if should_fail:
            should_fail = False
            raise OSError("transient read failure")
        return original_read_dataset(*args, **kwargs)

    monkeypatch.setattr(data_clean2, "_read_dataset", fail_once)
    cleaner = data_clean2.Cleaner(target_level="species")

    with pytest.raises(OSError, match="transient read failure"):
        cleaner.clean(year=(2024,), minimum_records=1)

    cleaned = cleaner.clean(year=(2024,), minimum_records=1)

    assert cleaned.index.tolist() == ["target"]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"year": "2024"}, "year"),
        ({"year": [2024, True]}, "year"),
        ({"year": [2024, 2023.5]}, "year"),
        ({"minimum_records": 0}, "minimum_records"),
        ({"minimum_records": True}, "minimum_records"),
        ({"minimum_records": 1.5}, "minimum_records"),
        ({"strict_lifeform_filter": 1}, "strict_lifeform_filter"),
        ({"lifeform": "rangeland"}, "lifeform"),
        ({"lifeform": " Tree "}, "lifeform"),
        ({"lifeform": ["tree", "flower"]}, "lifeform"),
        ({"lifeform": ("tree", 1)}, "lifeform"),
        ({"lifeform": {"tree"}}, "lifeform"),
        ({"exclude_taxa": "Quercus robur"}, "exclude_taxa"),
        ({"exclude_taxa": {"Quercus robur"}}, "exclude_taxa"),
        ({"exclude_taxa": ["Quercus robur", 1]}, "exclude_taxa"),
        ({"exclude_taxa": ["Quercus robur", "   "]}, "exclude_taxa"),
        (
            {"max_coordinate_uncertainty_in_meters": -1},
            "max_coordinate_uncertainty_in_meters",
        ),
        (
            {"max_coordinate_uncertainty_in_meters": True},
            "max_coordinate_uncertainty_in_meters",
        ),
        (
            {"max_coordinate_uncertainty_in_meters": float("nan")},
            "max_coordinate_uncertainty_in_meters",
        ),
        (
            {"max_coordinate_uncertainty_in_meters": float("inf")},
            "max_coordinate_uncertainty_in_meters",
        ),
        (
            {"max_coordinate_uncertainty_in_meters": float("-inf")},
            "max_coordinate_uncertainty_in_meters",
        ),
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
def test_clean_validates_public_parameters(
    kwargs: dict[str, object], message: str
) -> None:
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
    assert signature.parameters["negative_sample_ratio"].annotation == "int | None"
    assert (
        signature.parameters["negative_stratified_col"].default
        == data_clean2.SPECIES_COLUMN
    )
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
        ({"negative_sample_ratio": 0}, "negative_sample_ratio"),
        ({"negative_sample_ratio": -2}, "negative_sample_ratio"),
        ({"negative_sample_ratio": 0.5}, "negative_sample_ratio"),
        ({"negative_sample_ratio": [1, 1, 1]}, "negative_sample_ratio"),
        ({"negative_sample_ratio": {"tree": 1, "shrub": 1}}, "negative_sample_ratio"),
        (
            {"negative_sample_ratio": {"tree": 1, "shrub": 1, "herb": 1, "grass": 1}},
            "negative_sample_ratio",
        ),
        (
            {"negative_sample_ratio": {"tree": 0, "shrub": 1, "herb": 1}},
            "negative_sample_ratio",
        ),
        (
            {"negative_sample_ratio": {"tree": -1, "shrub": 1, "herb": 1}},
            "negative_sample_ratio",
        ),
        (
            {"negative_sample_ratio": {"tree": 1.5, "shrub": 1, "herb": 1}},
            "negative_sample_ratio",
        ),
        (
            {"negative_sample_ratio": {"tree": True, "shrub": 1, "herb": 1}},
            "negative_sample_ratio",
        ),
        ({"negative_stratified_col": "realm"}, "negative_stratified_col"),
    ],
)
def test_sparse_validates_public_parameters(
    kwargs: dict[str, object], message: str
) -> None:
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaner.clean()

    sparse_kwargs = {"target_taxon": "Quercus robur", **kwargs}

    with pytest.raises(ValueError, match=message):
        cleaner.sparse(**sparse_kwargs)


def test_sparse_validates_negative_sample_ratio_before_clean() -> None:
    cleaner = data_clean2.Cleaner(target_level="species")

    with pytest.raises(ValueError, match="negative_sample_ratio"):
        cleaner.sparse(
            target_taxon="Target species",
            negative_sample_ratio={"tree": 1, "shrub": 1, "herb": 1},
        )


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
        negative_sample_ratio=1,
        exclude_target_genus=True,
        random_state=42,
    )

    assert sparse.empty


def test_sparse_strips_target_taxon_values_for_validation() -> None:
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaner.clean()

    sparse = cleaner.sparse(target_taxon=[" Quercus robur "])

    assert sparse.empty


def test_sparse_before_clean_raises_runtime_error() -> None:
    cleaner = data_clean2.Cleaner(target_level="species")

    with pytest.raises(
        RuntimeError, match="clean\\(\\) must be called before sparse\\(\\)"
    ):
        cleaner.sparse(target_taxon="Target species")


def test_sparse_no_positive_target_returns_empty_and_warns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[step4_row("background", species="Background species")],
        step9_rows=[step9_row("background")],
        step12_rows=[step12_row("background")],
    )
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaner.clean(year=(2024,), minimum_records=1)

    with caplog.at_level("WARNING", logger=data_clean2.__name__):
        sparse = cleaner.sparse(target_taxon="Missing species")

    assert sparse.empty
    assert sparse.index.name == data_clean2.INDEX_COLUMN
    assert sparse.columns.tolist() == list(data_clean2.OUTPUT_COLUMNS)
    assert "label" not in sparse.columns
    assert "No positive target records found" in caplog.text


def test_sparse_without_negative_sampling_returns_full_cleaned_pool_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row("background", species="Background species"),
            step4_row("target", species="Target species"),
        ],
        step9_rows=[step9_row("background"), step9_row("target")],
        step12_rows=[step12_row("background"), step12_row("target")],
    )
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaned = cleaner.clean(year=(2024,), minimum_records=1)

    sparse = cleaner.sparse(target_taxon="Target species")

    assert sparse.index.tolist() == cleaned.index.tolist()
    assert sparse.columns.tolist() == cleaned.columns.tolist()
    assert sparse.columns.tolist() == list(data_clean2.OUTPUT_COLUMNS)
    assert "label" not in sparse.columns

    sparse.loc["target", data_clean2.SPECIES_COLUMN] = "Mutated species"
    second_sparse = cleaner.sparse(target_taxon="Target species")

    assert second_sparse.loc["target", data_clean2.SPECIES_COLUMN] == "Target species"


def test_sparse_target_taxon_can_equal_background_label(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row("background-label-target", species="background"),
            step4_row("other-background", species="Other species"),
        ],
        step9_rows=[
            step9_row("background-label-target"),
            step9_row("other-background"),
        ],
        step12_rows=[
            step12_row("background-label-target"),
            step12_row("other-background"),
        ],
    )
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaned = cleaner.clean(year=(2024,), minimum_records=1)
    sampler_call: dict[str, object] = {}

    class SpySampler:
        def __init__(self, dataset: pd.DataFrame, random_state: int) -> None:
            sampler_call["dataset"] = dataset.copy()
            sampler_call["random_state"] = random_state

        def stratified_subsample(
            self, target_num: int, stratified_col: str
        ) -> pd.DataFrame:
            dataset = sampler_call["dataset"]
            assert isinstance(dataset, pd.DataFrame)
            sampler_call["target_num"] = target_num
            sampler_call["stratified_col"] = stratified_col
            return dataset.copy()

    monkeypatch.setattr(data_clean2, "Sampler", SpySampler, raising=False)

    with caplog.at_level("WARNING", logger=data_clean2.__name__):
        sparse = cleaner.sparse(
            target_taxon="background",
            negative_sample_ratio=1,
        )

    assert cleaned.index.tolist() == ["background-label-target", "other-background"]
    assert cleaned.columns.tolist() == list(data_clean2.OUTPUT_COLUMNS)
    assert "label" not in cleaned.columns
    assert sparse.index.tolist() == cleaned.index.tolist()
    assert sparse.columns.tolist() == list(data_clean2.OUTPUT_COLUMNS)
    assert "label" not in sparse.columns
    sampled_view = sampler_call["dataset"]
    assert isinstance(sampled_view, pd.DataFrame)
    assert sampled_view.index.tolist() == ["other-background"]
    assert sampler_call["target_num"] == 1
    assert sampler_call["random_state"] == 0
    assert sampler_call["stratified_col"] == data_clean2.SPECIES_COLUMN
    assert "No positive target records found" not in caplog.text


def test_sparse_downsamples_by_lifeform_with_lightweight_view_and_full_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(
                "target-tree-1",
                family="Fam",
                genus="Target",
                species="Target species",
                lifeform="tree",
            ),
            step4_row(
                "target-tree-2",
                family="Fam",
                genus="Target",
                species="Target species",
                lifeform="tree",
            ),
            step4_row(
                "target-shrub-1",
                family="Fam",
                genus="Target",
                species="Target species",
                lifeform="shrub",
            ),
            step4_row(
                "target-herb-1",
                family="Fam",
                genus="Target",
                species="Target species",
                lifeform="herb",
            ),
            step4_row(
                "negative-tree-1",
                family="Fam",
                genus="Other",
                species="Tree negative 1",
                lifeform="tree",
            ),
            step4_row(
                "negative-tree-2",
                family="Fam",
                genus="Another",
                species="Tree negative 2",
                lifeform="tree",
            ),
            step4_row(
                "negative-shrub-1",
                family="Fam",
                genus="Other",
                species="Shrub negative 1",
                lifeform="shrub",
            ),
            step4_row(
                "negative-shrub-2",
                family="Fam",
                genus="Another",
                species="Shrub negative 2",
                lifeform="shrub",
            ),
            step4_row(
                "negative-herb-1",
                family="Fam",
                genus="Other",
                species="Herb negative 1",
                lifeform="herb",
            ),
            step4_row(
                "negative-herb-2",
                family="Fam",
                genus="Another",
                species="Herb negative 2",
                lifeform="herb",
            ),
        ],
        step9_rows=[
            step9_row("target-tree-1"),
            step9_row("target-tree-2"),
            step9_row("target-shrub-1"),
            step9_row("target-herb-1"),
            step9_row("negative-tree-1"),
            step9_row("negative-tree-2"),
            step9_row("negative-shrub-1"),
            step9_row("negative-shrub-2"),
            step9_row("negative-herb-1"),
            step9_row("negative-herb-2"),
        ],
        step12_rows=[
            step12_row("target-tree-1", lulc=2, feature_value=1.1),
            step12_row("target-tree-2", lulc=2, feature_value=2.2),
            step12_row("target-shrub-1", lulc=11, feature_value=3.3),
            step12_row("target-herb-1", lulc=11, feature_value=4.4),
            step12_row("negative-tree-1", lulc=2, feature_value=5.5),
            step12_row("negative-tree-2", lulc=2, feature_value=6.6),
            step12_row("negative-shrub-1", lulc=11, feature_value=7.7),
            step12_row("negative-shrub-2", lulc=11, feature_value=8.8),
            step12_row("negative-herb-1", lulc=11, feature_value=9.9),
            step12_row("negative-herb-2", lulc=11, feature_value=10.1),
        ],
    )
    sampler_calls: list[dict[str, object]] = []

    class SpySampler:
        def __init__(self, dataset: pd.DataFrame, random_state: int) -> None:
            self.dataset = dataset.copy()
            self.call = {
                "dataset": self.dataset,
                "random_state": random_state,
            }
            sampler_calls.append(self.call)

        def stratified_subsample(
            self, target_num: int, stratified_col: str
        ) -> pd.DataFrame:
            self.call["target_num"] = target_num
            self.call["stratified_col"] = stratified_col
            return self.dataset.iloc[[0]].copy()

    monkeypatch.setattr(data_clean2, "Sampler", SpySampler, raising=False)
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaner.clean(year=(2024,), minimum_records=1)

    sparse = cleaner.sparse(
        target_taxon="Target species",
        negative_sample_ratio=2,
        negative_stratified_col="species",
        random_state=99,
    )

    assert [
        call["dataset"][data_clean2.LIFEFORM_COLUMN].unique().item()
        for call in sampler_calls
    ] == [
        "tree",
        "shrub",
        "herb",
    ]
    assert [call["target_num"] for call in sampler_calls] == [4, 2, 2]
    assert [call["random_state"] for call in sampler_calls] == [99, 99, 99]
    assert [call["stratified_col"] for call in sampler_calls] == [
        data_clean2.SPECIES_COLUMN,
        data_clean2.SPECIES_COLUMN,
        data_clean2.SPECIES_COLUMN,
    ]
    for call in sampler_calls:
        sampled_view = call["dataset"]
        assert isinstance(sampled_view, pd.DataFrame)
        assert sampled_view.columns.tolist() == [
            data_clean2.FAMILY_COLUMN,
            data_clean2.GENUS_COLUMN,
            data_clean2.SPECIES_COLUMN,
            data_clean2.LIFEFORM_COLUMN,
        ]
        assert data_clean2.YEAR_COLUMN not in sampled_view.columns
        assert data_clean2.LATITUDE_COLUMN not in sampled_view.columns
        assert data_clean2.LONGITUDE_COLUMN not in sampled_view.columns
        assert data_clean2.ECO_NAME_COLUMN not in sampled_view.columns
        assert data_clean2.FEATURE_COLUMNS[0] not in sampled_view.columns
    assert sparse.index.tolist() == [
        "negative-herb-1",
        "negative-shrub-1",
        "negative-tree-1",
        "target-herb-1",
        "target-shrub-1",
        "target-tree-1",
        "target-tree-2",
    ]
    assert sparse.columns.tolist() == list(data_clean2.OUTPUT_COLUMNS)
    assert "label" not in sparse.columns
    assert sparse.loc[
        ["negative-tree-1", "negative-shrub-1", "negative-herb-1"],
        data_clean2.FEATURE_COLUMNS[0],
    ].tolist() == [5.5, 7.7, 9.9]
    assert sparse.loc[
        ["target-tree-1", "target-tree-2", "target-shrub-1", "target-herb-1"],
        data_clean2.FEATURE_COLUMNS[0],
    ].tolist() == [1.1, 2.2, 3.3, 4.4]


def test_sparse_warns_for_zero_positive_lifeform_with_background_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(
                "target-tree",
                family="Fam",
                genus="Target",
                species="Target species",
                lifeform="tree",
            ),
            step4_row(
                "negative-tree",
                family="Fam",
                genus="Other",
                species="Tree negative",
                lifeform="tree",
            ),
            step4_row(
                "negative-shrub",
                family="Fam",
                genus="Other",
                species="Shrub negative",
                lifeform="shrub",
            ),
        ],
        step9_rows=[
            step9_row("target-tree"),
            step9_row("negative-tree"),
            step9_row("negative-shrub"),
        ],
        step12_rows=[
            step12_row("target-tree", lulc=2),
            step12_row("negative-tree", lulc=2),
            step12_row("negative-shrub", lulc=11),
        ],
    )
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaner.clean(year=(2024,), minimum_records=1)

    with caplog.at_level("WARNING", logger=data_clean2.__name__):
        sparse = cleaner.sparse(
            target_taxon="Target species",
            negative_sample_ratio=1,
        )

    assert sparse.index.tolist() == ["negative-tree", "target-tree"]
    assert "Skipping shrub background sampling" in caplog.text
    assert "Skipping herb background sampling" not in caplog.text


def test_sparse_does_not_warn_for_zero_positive_lifeform_without_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(
                "target-tree",
                family="Fam",
                genus="Target",
                species="Target species",
                lifeform="tree",
            ),
            step4_row(
                "negative-tree",
                family="Fam",
                genus="Other",
                species="Tree negative",
                lifeform="tree",
            ),
        ],
        step9_rows=[
            step9_row("target-tree"),
            step9_row("negative-tree"),
        ],
        step12_rows=[
            step12_row("target-tree", lulc=2),
            step12_row("negative-tree", lulc=2),
        ],
    )
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaner.clean(year=(2024,), minimum_records=1, lifeform="tree")

    with caplog.at_level("WARNING", logger=data_clean2.__name__):
        sparse = cleaner.sparse(
            target_taxon="Target species",
            negative_sample_ratio=1,
        )

    assert sparse.index.tolist() == ["negative-tree", "target-tree"]
    assert "Skipping shrub background sampling" not in caplog.text
    assert "Skipping herb background sampling" not in caplog.text


def test_sparse_preserves_same_genus_background_without_reducing_lifeform_quota(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(
                "target-tree",
                family="Fam",
                genus="Target",
                species="Target species",
                lifeform="tree",
            ),
            step4_row(
                "same-genus-tree",
                family="Fam",
                genus="Target",
                species="Other target tree",
                lifeform="tree",
            ),
            step4_row(
                "same-genus-shrub",
                family="Fam",
                genus="Target",
                species="Other target shrub",
                lifeform="shrub",
            ),
            step4_row(
                "same-genus-herb",
                family="Fam",
                genus="Target",
                species="Other target herb",
                lifeform="herb",
            ),
            step4_row(
                "other-tree",
                family="Fam",
                genus="Other",
                species="Other tree",
                lifeform="tree",
            ),
        ],
        step9_rows=[
            step9_row("target-tree"),
            step9_row("same-genus-tree"),
            step9_row("same-genus-shrub"),
            step9_row("same-genus-herb"),
            step9_row("other-tree"),
        ],
        step12_rows=[
            step12_row("target-tree", lulc=2),
            step12_row("same-genus-tree", lulc=2),
            step12_row("same-genus-shrub", lulc=11),
            step12_row("same-genus-herb", lulc=11),
            step12_row("other-tree", lulc=2),
        ],
    )
    sampler_calls: list[dict[str, object]] = []

    class SpySampler:
        def __init__(self, dataset: pd.DataFrame, random_state: int) -> None:
            self.dataset = dataset.copy()
            self.call = {
                "dataset": self.dataset,
                "random_state": random_state,
            }
            sampler_calls.append(self.call)

        def stratified_subsample(
            self, target_num: int, stratified_col: str
        ) -> pd.DataFrame:
            self.call["target_num"] = target_num
            self.call["stratified_col"] = stratified_col
            return self.dataset.copy()

    monkeypatch.setattr(data_clean2, "Sampler", SpySampler, raising=False)
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaner.clean(year=(2024,), minimum_records=1)

    sparse = cleaner.sparse(
        target_taxon="Target species",
        negative_sample_ratio=1,
        exclude_target_genus=True,
        random_state=99,
    )

    assert len(sampler_calls) == 1
    sampler_call = sampler_calls[0]
    sampled_view = sampler_call["dataset"]
    assert isinstance(sampled_view, pd.DataFrame)
    assert sampled_view.index.tolist() == ["other-tree"]
    assert sampler_call["target_num"] == 1
    assert sampler_call["random_state"] == 99
    assert sampler_call["stratified_col"] == data_clean2.SPECIES_COLUMN
    assert sparse.index.tolist() == [
        "other-tree",
        "same-genus-herb",
        "same-genus-shrub",
        "same-genus-tree",
        "target-tree",
    ]
    assert sparse.columns.tolist() == list(data_clean2.OUTPUT_COLUMNS)
    assert "label" not in sparse.columns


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
            step4_row("shared-a", lat=45.0, lon=10.0, species="Target species"),
            step4_row("shared-b", lat=46.0, lon=11.0, species="Target species"),
            step4_row("step4-only", lat=47.0, lon=12.0, species="Target species"),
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

    cleaned = data_clean2.Cleaner(target_level="species").clean(
        year=(2024,),
        bounding_box={
            "lat_min": 40.0,
            "lat_max": 50.0,
            "lon_min": 0.0,
            "lon_max": 20.0,
        },
        minimum_records=1,
    )

    assert cleaned.index.name == data_clean2.INDEX_COLUMN
    assert cleaned.index.tolist() == ["shared-a", "shared-b"]
    assert cleaned.columns.tolist() == list(data_clean2.OUTPUT_COLUMNS)
    assert cleaned[data_clean2.LATITUDE_COLUMN].tolist() == [45.0, 46.0]
    assert cleaned[data_clean2.LONGITUDE_COLUMN].tolist() == [10.0, 11.0]
    assert cleaned[data_clean2.ECO_NAME_COLUMN].tolist() == ["eco-a", "eco-b"]
    assert cleaned[data_clean2.BIOME_NAME_COLUMN].tolist() == ["biome-a", "biome-b"]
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
                "step4-row-year-filtered", year=2023, species="Old step4 species"
            ),
            step4_row("step9-outside-bbox", species="Outside step9 species"),
            step4_row("step12-row-year-filtered", species="Old step12 species"),
            step4_row("step9-wrong-filename", species="Wrong filename species"),
        ],
        step9_rows=[
            step9_row("kept", eco="kept-eco"),
            step9_row("step4-row-year-filtered", eco="step4-old-eco"),
            step9_row("step9-outside-bbox", lat=55.0, lon=10.0, eco="outside-eco"),
            step9_row("step12-row-year-filtered", eco="step12-old-eco"),
        ],
        step12_rows=[
            step12_row("kept", feature_value=24.0),
            step12_row("step4-row-year-filtered", feature_value=23.0),
            step12_row("step9-outside-bbox", feature_value=55.0),
            step12_row("step12-row-year-filtered", year=2023, feature_value=12.0),
            step12_row("step9-wrong-filename", feature_value=9.0),
        ],
    )
    nonmatching_rows = [step4_row("ignored-nonmatching", species="Ignored species")]
    write_parquet(paths["step4"] / "other_2024.parquet", nonmatching_rows)
    write_parquet(
        paths["step9"] / "other_2024.parquet", [step9_row("ignored-nonmatching")]
    )
    write_parquet(
        paths["step12"] / "other_2024.parquet", [step12_row("ignored-nonmatching")]
    )
    write_parquet(
        paths["step9"] / "global_2023.parquet", [step9_row("step9-wrong-filename")]
    )

    cleaned = data_clean2.Cleaner(target_level="species").clean(
        year=(2024,),
        bounding_box={
            "lat_min": 40.0,
            "lat_max": 50.0,
            "lon_min": 0.0,
            "lon_max": 20.0,
        },
        minimum_records=1,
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
    write_parquet(paths["step9"] / "global_2023.parquet", [step9_row("kept-2023")])
    write_parquet(
        paths["step12"] / "global_2023.parquet",
        [step12_row("kept-2023", year=2023)],
    )

    with caplog.at_level("WARNING", logger=data_clean2.__name__):
        cleaned = data_clean2.Cleaner(target_level="species").clean(
            year=(2023, 2024),
            minimum_records=1,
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
    write_parquet(paths["step9"] / "global_2024.parquet", [step9_row("kept-2024")])

    with caplog.at_level("WARNING", logger=data_clean2.__name__):
        cleaned = data_clean2.Cleaner(target_level="species").clean(
            year=(2024,),
            minimum_records=1,
        )

    assert cleaned.empty
    assert cleaned.index.name == data_clean2.INDEX_COLUMN
    assert cleaned.columns.tolist() == list(data_clean2.OUTPUT_COLUMNS)
    assert "Missing requested yearly parquet files" in caplog.text
    assert "step12=0" in caplog.text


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
            "tree-lulc-11", species="Kept tree", lifeform="tree", uncertainty="5"
        ),
        step4_row(
            "tree-nonretained-lulc",
            species="Kept tree",
            lifeform="tree",
            uncertainty="5",
        ),
        step4_row(
            "tree-missing-uncertainty", species="Missing uncertainty", uncertainty=None
        ),
        step4_row(
            "tree-text-uncertainty", species="Text uncertainty", uncertainty="unknown"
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
        cleaned = data_clean2.Cleaner(target_level="species").clean(
            year=(2024,),
            max_coordinate_uncertainty_in_meters=10,
            minimum_records=2,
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
    assert cleaned[data_clean2.FEATURE_COLUMNS[0]].tolist() == [3.0, 4.0, 1.0, 2.0, 6.0]
    assert data_clean2.LULC_COLUMN not in cleaned.columns
    assert data_clean2.COORDINATE_UNCERTAINTY_COLUMN not in cleaned.columns
    assert "coordinate uncertainty dropped 2 records" in caplog.text
    assert "LULC classes dropped 1 records" in caplog.text
    assert "minimum records for species dropped 1 taxa and 1 records" in caplog.text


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
        step12_rows=[step12_row(row_id, lulc=lulc_by_id[row_id]) for row_id in row_ids],
    )

    cleaned = data_clean2.Cleaner(target_level="species").clean(
        year=(2024,),
        minimum_records=1,
        strict_lifeform_filter=True,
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
        cleaned = data_clean2.Cleaner(target_level=target_level).clean(
            year=(2024,),
            minimum_records=2,
        )

    assert cleaned.index.tolist() == expected_ids
    assert f"minimum records for {target_level} dropped" in caplog.text


@pytest.mark.parametrize(
    ("target_level", "expected_ids", "target_column", "expected_drop_counts"),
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
    target_level: data_clean2.TargetLevel,
    expected_ids: list[str],
    target_column: str,
    expected_drop_counts: tuple[int, int],
    exclude_taxa: list[str] | tuple[str, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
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
        step9_rows=[step9_row(row[data_clean2.INDEX_COLUMN]) for row in step4_rows],
        step12_rows=[step12_row(row[data_clean2.INDEX_COLUMN]) for row in step4_rows],
    )

    cleaner = data_clean2.Cleaner(target_level=target_level)
    with caplog.at_level("INFO", logger=data_clean2.__name__):
        cleaned = cleaner.clean(
            year=(2024,),
            exclude_taxa=exclude_taxa,
            minimum_records=1,
        )

    assert cleaner._clean_config is not None
    assert cleaner._clean_config[3] == ("Excluded species", "Excluded genus")
    assert cleaned.index.tolist() == expected_ids
    for taxon, dropped_records in zip(
        ("Excluded species", "Excluded genus"), expected_drop_counts, strict=True
    ):
        assert (
            f"exclude_taxa {target_column}={taxon!r} dropped {dropped_records} "
            f"records ({dropped_records / 4 * 100:.2f}% of 4 total records)."
            in caplog.text
        )
    assert (
        "exclude_taxa total dropped 2 records (50.00% of 4 total records)."
        in caplog.text
    )


def test_clean_reuses_cache_for_same_parameters_and_returns_copy(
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
    cleaner = data_clean2.Cleaner(target_level="species")

    first = cleaner.clean(year=(2024,), minimum_records=1)
    first.loc["shared-a", data_clean2.SPECIES_COLUMN] = "Mutated species"
    monkeypatch.setattr(data_clean2, "STEP4_DIR", tmp_path / "missing_step4")
    monkeypatch.setattr(data_clean2, "STEP9_DIR", tmp_path / "missing_step9")
    monkeypatch.setattr(data_clean2, "STEP12_DIR", tmp_path / "missing_step12")
    second = cleaner.clean(year=(2024,), minimum_records=1)

    assert second.loc["shared-a", data_clean2.SPECIES_COLUMN] == "Target species"


def test_clean_rejects_changed_parameters_after_cache_exists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[step4_row("shared-a", species="Target species")],
        step9_rows=[step9_row("shared-a")],
        step12_rows=[step12_row("shared-a", lulc=2)],
    )
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaner.clean(year=(2024,), minimum_records=1)

    with pytest.raises(RuntimeError, match="different config"):
        cleaner.clean(year=(2023,), minimum_records=1)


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

    cleaned = data_clean2.Cleaner(target_level="species").clean(
        year=(2024,),
        lifeform="herb",
        minimum_records=2,
    )

    assert cleaned.index.tolist() == ["herb-a", "herb-b"]
    assert cleaned[data_clean2.LIFEFORM_COLUMN].tolist() == ["herb", "herb"]
    assert cleaned[data_clean2.FEATURE_COLUMNS[0]].tolist() == [1.0, 2.0]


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

    cleaner = data_clean2.Cleaner(target_level="species")
    cleaned = cleaner.clean(
        year=(2024,),
        lifeform=("shrub", "herb", "shrub"),
        minimum_records=2,
    )

    assert cleaner._clean_config is not None
    assert cleaner._clean_config[2] == ("shrub", "herb")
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
        step9_rows=[step9_row(row[data_clean2.INDEX_COLUMN]) for row in step4_rows],
        step12_rows=[step12_row(row[data_clean2.INDEX_COLUMN]) for row in step4_rows],
    )

    cleaned = data_clean2.Cleaner(target_level="species").clean(
        year=(2024,),
        lifeform=lifeform,
        minimum_records=1,
    )

    expected = ["herb", "shrub"] if lifeform else ["herb", "shrub", "tree"]
    assert cleaned[data_clean2.LIFEFORM_COLUMN].tolist() == expected
