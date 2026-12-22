"""Test source cleaning and excluded-taxon sampling contracts."""

from __future__ import annotations

import argparse
from copy import deepcopy
import inspect
import logging
import os
from pathlib import Path
import random
import re
from subprocess import run  # ruff: ignore[suspicious-subprocess-import]
import sys
from unittest.mock import call
from unittest.mock import create_autospec

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

from datapreparation import data_clean as data_clean2

RuleValues = dict[str, float | int | bool]

TAXONOMY_COLUMNS = ["family", "genus", "species"]
EXPECTED_OUTPUT_COLUMNS = (
    "year",
    "decimalLatitude",
    "decimalLongitude",
    *TAXONOMY_COLUMNS,
    "lifeform",
    *(f"A{i:02d}" for i in range(64)),
    "ECO_NAME",
    "BIOME_NAME",
    "REALM",
    "target",
)


def check(condition: bool, message: str) -> None:
    """Fail with context even when Python optimization is enabled."""
    if not condition:
        pytest.fail(message)


def write_parquet(path: Path, rows: list[dict[str, object]]) -> None:
    """Write Parquet rows without a DataFrame index column."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def patch_input_dirs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> dict[str, Path]:
    """Point the public source directories at an isolated test tree."""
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
    """Keep tests independent of local pipeline files."""
    if request.node.name == "test_path_constants_use_pipeline_directories":
        return
    patch_input_dirs(monkeypatch, tmp_path / "isolated_default")


def step4_row(
    *,
    row_id: str,
    year: int = 2024,
    lat: float = 45.0,
    lon: float = 10.0,
    uncertainty: float | str | None = 5.0,
    family: str = "Family",
    genus: str = "Genus",
    species: str = "Species",
    lifeform: str | None = "tree",
    country_code: str = "FR",
) -> dict[str, object]:
    """Build a record with the occurrence-source columns."""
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
        "countryCode": country_code,
        "datasetKey": "dataset",
        "scientificName": species,
    }


def step9_row(
    *,
    row_id: str,
    lat: float = 45.0,
    lon: float = 10.0,
    eco: str = "eco",
    biome: str = "biome",
    realm: str = "realm",
) -> dict[str, object]:
    """Build a record with the ecoregion-source columns."""
    return {
        data_clean2.INDEX_COLUMN: row_id,
        data_clean2.LATITUDE_COLUMN: lat,
        data_clean2.LONGITUDE_COLUMN: lon,
        data_clean2.ECO_NAME_COLUMN: eco,
        data_clean2.BIOME_NAME_COLUMN: biome,
        data_clean2.REALM_COLUMN: realm,
    }


def step12_row(
    *,
    row_id: str,
    year: int = 2024,
    lat: float = 45.0,
    lon: float = 10.0,
    lulc: int | None = 2,
    feature_value: float = 1.0,
) -> dict[str, object]:
    """Build a record with the embedding-source columns."""
    return {
        data_clean2.INDEX_COLUMN: row_id,
        data_clean2.YEAR_COLUMN: year,
        data_clean2.LATITUDE_COLUMN: lat,
        data_clean2.LONGITUDE_COLUMN: lon,
        **dict.fromkeys(data_clean2.FEATURE_COLUMNS, feature_value),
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
    """Write the three source files for a single year."""
    write_parquet(paths["step4"] / f"global_{year}.parquet", step4_rows)
    write_parquet(paths["step9"] / f"global_{year}.parquet", step9_rows)
    write_parquet(paths["step12"] / f"global_{year}.parquet", step12_rows)


@pytest.mark.parametrize("invalid_id", [None, "", "  "])
def test_reject_missing_source_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid_id: str | None
) -> None:
    """Reject null IDs before they become ordinary strings."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[step4_row(row_id="001") | {"id": invalid_id}],
        step9_rows=[step9_row(row_id="001")],
        step12_rows=[step12_row(row_id="001")],
    )
    with pytest.raises(ValueError, match=r"Step8.*id"):
        data_clean2.clean_data(target_taxa=["Species"])


def test_public_api_exposes_function_without_custom_classes() -> None:
    """Expose the cleaning function and keep the module procedural."""
    check(
        inspect.isfunction(data_clean2.clean_data),
        "Expected clean_data function",
    )
    check(not hasattr(data_clean2, "Cleaner"), "Unexpected Cleaner export")
    check(
        not hasattr(data_clean2, "data_clean"), "Unexpected data_clean export"
    )
    classes = [
        name
        for name, candidate in inspect.getmembers(data_clean2, inspect.isclass)
        if candidate.__module__ == data_clean2.__name__
    ]
    check(not classes, f"Unexpected cleaning classes: {classes}")


def test_path_constants_use_pipeline_directories() -> None:
    """Use the configured pipeline directories and filename pattern."""
    check(
        Path("sync/step8_spThin") == data_clean2.STEP4_DIR,
        "Unexpected pipeline source path or filename pattern",
    )
    check(
        Path("sync/step9_tag_ecoregion") == data_clean2.STEP9_DIR,
        "Unexpected pipeline source path or filename pattern",
    )
    check(
        Path("sync/step12_extract") == data_clean2.STEP12_DIR,
        "Unexpected pipeline source path or filename pattern",
    )
    check(
        data_clean2.PARQUET_FILE_PATTERN == "global_*.parquet",
        "Unexpected pipeline source path or filename pattern",
    )


def write_taxonomy(
    paths: dict[str, Path], taxa: list[tuple[str, str, str]]
) -> None:
    """Write all three sources with padded IDs."""
    ids = [f"{i:03d}" for i in range(1, len(taxa) + 1)]
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(row_id=key, family=family, genus=genus, species=species)
            for key, (family, genus, species) in zip(ids, taxa, strict=True)
        ],
        step9_rows=[step9_row(row_id=key, eco=f"eco-{key}") for key in ids],
        step12_rows=[
            step12_row(row_id=key, feature_value=float(key)) for key in ids
        ],
    )


MIXED_TAXA = [
    ("Poaceae", "Poa", "Poa annua"),
    ("Asteraceae", "Artemisia", "Artemisia"),
    ("Plantaginaceae", "Plantago", "Plantago lanceolata"),
    ("Plantaginaceae", "Plantago", "Plantago major"),
]


def test_mixed_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Match mixed ranks, including a shared genus and species name."""
    write_taxonomy(patch_input_dirs(monkeypatch, tmp_path), MIXED_TAXA)
    targets = [" Poaceae ", "Artemisia", "Artemisia", "Plantago lanceolata"]
    out = data_clean2.clean_data(
        target_taxa=targets, rules={"minimum_records": 0}
    )
    np.testing.assert_array_equal(out.index, ["001", "002", "003", "004"])
    np.testing.assert_array_equal(
        out["target"], ["Poaceae", "Artemisia", targets[-1], "background"]
    )
    np.testing.assert_array_equal(out[TAXONOMY_COLUMNS], MIXED_TAXA)


@pytest.mark.parametrize(
    ("names", "excluded", "offending"),
    [
        ([], [], ["target"]),
        ([" "], [], ["target"]),
        (["Poa"], [" "], ["exclude"]),
        ([" background "], [], ["background"]),
        (["Poa"], ["background"], ["background"]),
        (["Poa"], [" Poa "], ["Poa"]),
        (["Asteraceae", "Artemisia"], [], ["Asteraceae", "Artemisia"]),
        (["Artemisia"], ["Poaceae", "Poa"], ["Poaceae", "Poa"]),
        (["Poaceae"], ["Poa"], ["Poaceae", "Poa"]),
    ],
)
def test_name_conflicts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    names: list[str],
    excluded: list[str],
    offending: list[str],
) -> None:
    """Reject invalid and overlapping names before exclusions."""
    write_taxonomy(patch_input_dirs(monkeypatch, tmp_path), MIXED_TAXA)
    with pytest.raises(ValueError, match=offending[0]) as error:
        data_clean2.clean_data(
            target_taxa=names, exclude_taxa=excluded, keep_ratio=0
        )
    check(
        all(s in str(error.value) for s in offending),
        f"Missing offending names: {error.value}",
    )


def test_sampling_and_target_minimum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pool independently sampled exclusions as background."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_taxon_sampling_sources(paths)
    sampled = data_clean2.clean_data(
        target_taxa=["Outside"],
        exclude_taxa=["A", "B", "Tiny", "Absent"],
        keep_ratio=0.5,
        rules={"minimum_records": 0},
    )
    kept_counts = {
        name: int(sampled["species"].eq(name).sum())
        for name in ("A", "B", "Tiny", "Outside")
    }
    check(
        kept_counts == {"A": 6, "B": 3, "Tiny": 0, "Outside": 4},
        f"Sampling: {kept_counts}",
    )
    expected_ids = sorted(
        f"{name}-{i:02d}"
        for name, size, keep in (("A", 13, 6), ("B", 7, 3), ("Outside", 4, 4))
        for i in np.random.default_rng(42).choice(
            size, size=keep, replace=False
        )
    )
    np.testing.assert_array_equal(sampled.index, expected_ids)
    np.testing.assert_array_equal(
        sampled["target"], ["background"] * 9 + ["Outside"] * 4
    )

    write_taxonomy(
        paths,
        [
            MIXED_TAXA[0],
            ("Poaceae", "Lolium", "Lolium perenne"),
            *MIXED_TAXA[1:3],
        ],
    )
    merged = data_clean2.clean_data(
        target_taxa=["Poaceae"], rules={"minimum_records": 2}
    )
    check(
        merged["target"].value_counts().to_dict()
        == {"Poaceae": 2, "background": 2},
        "Final target minimum",
    )


def test_clean_public_signature_matches_scaffold_spec() -> None:
    """Keep the public keyword-only signature and explicit defaults."""
    parameters = inspect.signature(data_clean2.clean_data).parameters
    defaults = {
        "target_taxa": inspect.Parameter.empty,
        "year": None,
        "bounding_box": None,
        "lifeform": None,
        "exclude_taxa": None,
        "keep_ratio": 0.0,
        "rules": None,
    }
    check(
        list(parameters) == list(defaults),
        f"Unexpected parameters: {parameters}",
    )
    for name, default in defaults.items():
        parameter = parameters[name]
        check(
            parameter.kind is inspect.Parameter.KEYWORD_ONLY,
            f"{name} must be keyword-only",
        )
        check(parameter.default == default, f"Unexpected default for {name}")


def write_taxon_sampling_sources(
    paths: dict[str, Path], rank: str = "species"
) -> None:
    """Write unequal taxon groups with identifiable source payloads."""
    records = [
        (f"{taxon}-{number:02d}", taxon)
        for taxon, count in (("A", 13), ("B", 7), ("Tiny", 1), ("Outside", 4))
        for number in range(count)
    ]
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(
                row_id=row_id,
                species="Other level",
                genus="Other level",
                family="Other level",
            )
            | {rank: taxon}
            for row_id, taxon in records
        ],
        step9_rows=[
            step9_row(row_id=row_id, eco=f"eco-{row_id}")
            for row_id, _ in records
        ],
        step12_rows=[
            step12_row(row_id=row_id, feature_value=number)
            for number, (row_id, _) in enumerate(records)
        ],
    )


@pytest.mark.parametrize("rank", ["species", "genus", "family"])
@pytest.mark.parametrize(
    ("keep_ratio", "expected_counts"),
    [
        (0.0, {"Outside": 4}),
        (0.1, {"A": 1, "Outside": 4}),
        (0.5, {"A": 6, "B": 3, "Outside": 4}),
        (1.0, {"A": 13, "B": 7, "Tiny": 1, "Outside": 4}),
    ],
)
def test_keep_ratio_samples_each_matching_taxon_and_preserves_other_rows(
    rank: str,
    keep_ratio: float,
    expected_counts: dict[str, int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Round each taxon down and preserve unrelated rows and data."""
    write_taxon_sampling_sources(patch_input_dirs(monkeypatch, tmp_path), rank)
    original = data_clean2.clean_data(
        target_taxa=["Outside"],
        rules={"minimum_records": 1},
    )
    sampled = data_clean2.clean_data(
        target_taxa=["Outside"],
        exclude_taxa=("A", "B", "Tiny", "Absent"),
        keep_ratio=keep_ratio,
        rules={"minimum_records": 1},
    )

    counts = sampled[rank].value_counts().to_dict()
    check(counts == expected_counts, f"Unexpected sample counts: {counts}")
    check(sampled.index.is_monotonic_increasing, "Sample has unsorted IDs")
    pd.testing.assert_frame_equal(sampled, original.loc[sampled.index])
    pd.testing.assert_frame_equal(
        sampled.loc[sampled[rank].eq("Outside")],
        original.loc[original[rank].eq("Outside")],
    )
    pd.testing.assert_frame_equal(
        data_clean2.clean_data(
            target_taxa=["Outside"], rules={"minimum_records": 1}
        ),
        original,
    )


@pytest.mark.parametrize("keep_ratio", [0.0, 0.1, 0.5, 1.0])
@pytest.mark.parametrize("exclude_taxa", [None, ()])
def test_keep_ratio_without_exclusions_preserves_all_rows(
    keep_ratio: float,
    exclude_taxa: tuple[str, ...] | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Leave every record intact when the exclusion list is absent."""
    write_taxon_sampling_sources(patch_input_dirs(monkeypatch, tmp_path))
    original = data_clean2.clean_data(
        target_taxa=["Outside"],
        rules={"minimum_records": 1},
    )
    sampled = data_clean2.clean_data(
        target_taxa=["Outside"],
        exclude_taxa=exclude_taxa,
        keep_ratio=keep_ratio,
        rules={"minimum_records": 1},
    )
    pd.testing.assert_frame_equal(sampled, original)


def test_keep_ratio_is_reproducible_and_independent_per_taxon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeat selections independently for each listed taxon."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_taxon_sampling_sources(paths)
    sampled = data_clean2.clean_data(
        target_taxa=["Outside"],
        exclude_taxa=("A", "B"),
        keep_ratio=0.5,
        rules={"minimum_records": 1},
    )
    counts = sampled["species"].value_counts().to_dict()
    check(
        counts == {"A": 6, "Outside": 4, "B": 3, "Tiny": 1},
        f"Unexpected sample counts: {counts}",
    )
    for exclusions in (("A", "B"), ("B", "A")):
        pd.testing.assert_frame_equal(
            sampled,
            data_clean2.clean_data(
                target_taxa=["Outside"],
                exclude_taxa=exclusions,
                keep_ratio=0.5,
                rules={"minimum_records": 1},
            ),
        )
    step4_file = paths["step4"] / "global_2024.parquet"
    step4 = pd.read_parquet(step4_file)
    for taxon in ("A", "B"):
        step4.loc[step4["species"].eq(taxon)].to_parquet(
            step4_file, index=False
        )
        independent = data_clean2.clean_data(
            target_taxa=["Outside"],
            exclude_taxa=(taxon,),
            keep_ratio=0.5,
            rules={"minimum_records": 1},
        )
        pd.testing.assert_frame_equal(
            sampled.loc[sampled["species"].eq(taxon)],
            independent,
        )


def test_keep_ratio_preserves_global_random_states(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sample without consuming either global RNG state."""
    write_taxon_sampling_sources(patch_input_dirs(monkeypatch, tmp_path))
    python_state = random.getstate()
    numpy_state = deepcopy(np.random.get_bit_generator().state)

    sampled = data_clean2.clean_data(
        target_taxa=["Outside"],
        exclude_taxa=("A", "B"),
        keep_ratio=0.5,
        rules={"minimum_records": 1},
    )

    check(
        sampled["species"].eq("A").sum() == 6, "Expected six sampled A records"
    )
    check(random.getstate() == python_state, "Python RNG state changed")
    np.testing.assert_equal(np.random.get_bit_generator().state, numpy_state)


@pytest.mark.parametrize(
    "keep_ratio", [-0.1, 1.1, float("nan"), float("inf"), -float("inf")]
)
@pytest.mark.parametrize("exclude_taxa", [None, [], ["A"], (), ("A",)])
def test_clean_rejects_invalid_keep_ratio_before_loading_sources(
    keep_ratio: float,
    exclude_taxa: data_clean2.ExcludedTaxa,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate ratios before finding or reading Parquet files."""
    glob = create_autospec(Path.glob)
    dataset = create_autospec(ds.dataset)
    monkeypatch.setattr(Path, "glob", glob)
    monkeypatch.setattr(ds, "dataset", dataset)

    with pytest.raises(ValueError, match="keep_ratio"):
        data_clean2.clean_data(
            target_taxa=["Outside"],
            exclude_taxa=exclude_taxa,
            keep_ratio=keep_ratio,
        )
    glob.assert_not_called()
    dataset.assert_not_called()


def test_keep_ratio_logs_actual_drops_and_retained_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Report actual retained and dropped records per taxon."""
    write_taxon_sampling_sources(patch_input_dirs(monkeypatch, tmp_path))
    with caplog.at_level("INFO", logger=data_clean2.__name__):
        sampled = data_clean2.clean_data(
            target_taxa=["Outside"],
            exclude_taxa=("A", "B", "Tiny", "Absent"),
            keep_ratio=0.5,
            rules={"minimum_records": 1},
        )

    check(len(sampled) == 13, f"Expected 13 retained rows, got {len(sampled)}")
    for taxon, dropped, retained in (
        ("A", 7, 6),
        ("B", 4, 3),
        ("Tiny", 1, 0),
        ("Absent", 0, 0),
    ):
        stage = f"exclude_taxa name={taxon!r}"
        check(
            f"{stage} dropped {dropped} records" in caplog.text,
            f"Missing drop count for {taxon}",
        )
        check(
            f"{stage} retained {retained} records." in caplog.messages,
            f"Missing retained count for {taxon}",
        )
    check(
        "exclude_taxa total dropped 12 records" in caplog.text,
        "Missing total drop count",
    )


def test_clean_normalizes_public_config_and_keeps_calls_independent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Normalize selections and return fresh output frames."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[step4_row(row_id="target")],
        step9_rows=[step9_row(row_id="target")],
        step12_rows=[step12_row(row_id="target")],
    )

    first = data_clean2.clean_data(
        target_taxa=["Target species"],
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
    np.testing.assert_array_equal(first.index.tolist(), ["target"])
    expected = first.copy()
    first.loc["target", data_clean2.SPECIES_COLUMN] = "Mutated species"
    second = data_clean2.clean_data(
        target_taxa=["Target species"],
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
    """Read each source afresh on a call after a transient failure."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[step4_row(row_id="target", species="Target species")],
        step9_rows=[step9_row(row_id="target")],
        step12_rows=[step12_row(row_id="target")],
    )
    source_files = [
        [paths[name] / "global_2024.parquet"]
        for name in ("step4", "step9", "step12")
    ]
    datasets = [ds.dataset(files, format="parquet") for files in source_files]
    dataset = create_autospec(
        ds.dataset, side_effect=[OSError("transient read failure"), *datasets]
    )
    monkeypatch.setattr(ds, "dataset", dataset)

    with pytest.raises(OSError, match="transient read failure"):
        data_clean2.clean_data(
            target_taxa=["Target species"],
            year=(2024,),
            rules={"minimum_records": 1},
        )

    cleaned = data_clean2.clean_data(
        target_taxa=["Target species"],
        year=(2024,),
        rules={"minimum_records": 1},
    )

    np.testing.assert_array_equal(cleaned.index.tolist(), ["target"])
    expected_reads = [call(files, format="parquet") for files in source_files]
    check(
        dataset.call_args_list == [expected_reads[0], *expected_reads],
        f"Unexpected dataset reads: {dataset.call_args_list}",
    )


def test_empty_output_frame_uses_id_index_and_output_columns() -> None:
    """Use the public output columns and ID index for empty results."""
    frame = data_clean2.empty_output_frame()

    check(
        frame.index.name == data_clean2.INDEX_COLUMN,
        "Unexpected output columns or index metadata",
    )
    check(
        frame.index.dtype == object,
        "Unexpected output columns or index metadata",
    )
    check(
        data_clean2.OUTPUT_COLUMNS == EXPECTED_OUTPUT_COLUMNS,
        "Unexpected output columns or index metadata",
    )
    check(
        tuple(frame.columns) == EXPECTED_OUTPUT_COLUMNS,
        "Unexpected output columns or index metadata",
    )
    check(
        not hasattr(data_clean2, "URBAN_COLUMN"),
        "Unexpected exported column constant",
    )
    check(
        data_clean2.LULC_COLUMN not in frame.columns,
        "Unexpected output columns or index metadata",
    )
    check(
        data_clean2.COORDINATE_UNCERTAINTY_COLUMN not in frame.columns,
        "Unexpected output columns or index metadata",
    )
    check(
        "URBAN" not in frame.columns,
        "Unexpected output columns or index metadata",
    )


def test_clean_reads_three_sources_and_uses_step4_coordinates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Join all three sources and preserve Step4 coordinates and IDs."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(
                row_id="shared-a",
                lat=45.0,
                lon=10.0,
                species="Target species",
                country_code="NA",
            ),
            step4_row(
                row_id="shared-b", lat=46.0, lon=11.0, species="Target species"
            ),
            step4_row(
                row_id="step4-only",
                lat=47.0,
                lon=12.0,
                species="Target species",
            ),
        ],
        step9_rows=[
            step9_row(
                row_id="shared-a",
                lat=44.0,
                lon=9.0,
                eco="eco-a",
                biome="biome-a",
                realm="realm-a",
            ),
            step9_row(
                row_id="shared-b",
                lat=44.5,
                lon=9.5,
                eco="eco-b",
                biome="biome-b",
                realm="realm-b",
            ),
            step9_row(row_id="step9-only", eco="eco-c"),
        ],
        step12_rows=[
            step12_row(
                row_id="shared-a", lat=43.0, lon=8.0, feature_value=0.1
            ),
            step12_row(
                row_id="shared-b", lat=43.5, lon=8.5, feature_value=0.2
            ),
            step12_row(row_id="step12-only", feature_value=0.3),
        ],
    )

    cleaned = data_clean2.clean_data(
        target_taxa=["Target species"],
        year=(2024,),
        bounding_box={
            "lat_min": 40.0,
            "lat_max": 50.0,
            "lon_min": 0.0,
            "lon_max": 20.0,
        },
        rules={"minimum_records": 1},
    )

    check(
        cleaned.index.name == data_clean2.INDEX_COLUMN,
        "Unexpected cleaned record IDs or index order",
    )
    np.testing.assert_array_equal(
        cleaned.index.tolist(), ["shared-a", "shared-b"]
    )
    np.testing.assert_array_equal(
        cleaned.columns.tolist(), list(data_clean2.OUTPUT_COLUMNS)
    )
    np.testing.assert_array_equal(
        cleaned[data_clean2.LATITUDE_COLUMN].tolist(), [45.0, 46.0]
    )
    np.testing.assert_array_equal(
        cleaned[data_clean2.LONGITUDE_COLUMN].tolist(), [10.0, 11.0]
    )
    np.testing.assert_array_equal(
        cleaned[data_clean2.ECO_NAME_COLUMN].tolist(), ["eco-a", "eco-b"]
    )
    np.testing.assert_array_equal(
        cleaned[data_clean2.BIOME_NAME_COLUMN].tolist(),
        [
            "biome-a",
            "biome-b",
        ],
    )
    np.testing.assert_array_equal(
        cleaned[data_clean2.REALM_COLUMN].tolist(), ["realm-a", "realm-b"]
    )
    np.testing.assert_array_equal(
        cleaned[data_clean2.FEATURE_COLUMNS[0]].tolist(), [0.1, 0.2]
    )
    check(
        data_clean2.LULC_COLUMN not in cleaned.columns,
        "Unexpected input-only column in the cleaned output",
    )
    check(
        data_clean2.COORDINATE_UNCERTAINTY_COLUMN not in cleaned.columns,
        "Unexpected input-only column in the cleaned output",
    )


def test_clean_filters_by_global_year_filename_rows_and_bounding_box(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Filter the filename, row year, and coordinates at each source."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(row_id="kept", species="Kept species"),
            step4_row(
                row_id="step4-row-year-filtered",
                year=2023,
                species="Old step4 species",
            ),
            step4_row(
                row_id="step9-outside-bbox", species="Outside step9 species"
            ),
            step4_row(
                row_id="step12-row-year-filtered", species="Old step12 species"
            ),
            step4_row(
                row_id="step9-wrong-filename", species="Wrong filename species"
            ),
        ],
        step9_rows=[
            step9_row(row_id="kept", eco="kept-eco"),
            step9_row(row_id="step4-row-year-filtered", eco="step4-old-eco"),
            step9_row(
                row_id="step9-outside-bbox",
                lat=55.0,
                lon=10.0,
                eco="outside-eco",
            ),
            step9_row(row_id="step12-row-year-filtered", eco="step12-old-eco"),
        ],
        step12_rows=[
            step12_row(row_id="kept", feature_value=24.0),
            step12_row(row_id="step4-row-year-filtered", feature_value=23.0),
            step12_row(row_id="step9-outside-bbox", feature_value=55.0),
            step12_row(
                row_id="step12-row-year-filtered",
                year=2023,
                feature_value=12.0,
            ),
            step12_row(row_id="step9-wrong-filename", feature_value=9.0),
        ],
    )
    nonmatching_rows = [
        step4_row(row_id="ignored-nonmatching", species="Ignored species")
    ]
    write_parquet(paths["step4"] / "other_2024.parquet", nonmatching_rows)
    write_parquet(
        paths["step9"] / "other_2024.parquet",
        [step9_row(row_id="ignored-nonmatching")],
    )
    write_parquet(
        paths["step12"] / "other_2024.parquet",
        [step12_row(row_id="ignored-nonmatching")],
    )
    write_parquet(
        paths["step9"] / "global_2023.parquet",
        [step9_row(row_id="step9-wrong-filename")],
    )

    cleaned = data_clean2.clean_data(
        target_taxa=["Target species"],
        year=(2024,),
        bounding_box={
            "lat_min": 40.0,
            "lat_max": 50.0,
            "lon_min": 0.0,
            "lon_max": 20.0,
        },
        rules={"minimum_records": 1},
    )

    np.testing.assert_array_equal(cleaned.index.tolist(), ["kept"])
    check(
        cleaned.loc["kept", data_clean2.SPECIES_COLUMN] == "Kept species",
        "Unexpected cleaned record payload",
    )
    check(
        cleaned.loc["kept", data_clean2.ECO_NAME_COLUMN] == "kept-eco",
        "Unexpected cleaned record payload",
    )
    np.testing.assert_equal(
        cleaned.loc["kept", data_clean2.FEATURE_COLUMNS[0]], 24.0
    )


def test_clean_returns_empty_when_source_missing_requested_year_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Return an empty frame if any requested year lacks a source."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(row_id="kept-2024", year=2024, species="Kept species")
        ],
        step9_rows=[step9_row(row_id="kept-2024")],
        step12_rows=[step12_row(row_id="kept-2024", year=2024)],
        year=2024,
    )
    write_parquet(
        paths["step9"] / "global_2023.parquet", [step9_row(row_id="kept-2023")]
    )
    write_parquet(
        paths["step12"] / "global_2023.parquet",
        [step12_row(row_id="kept-2023", year=2023)],
    )

    with caplog.at_level("WARNING", logger=data_clean2.__name__):
        cleaned = data_clean2.clean_data(
            target_taxa=["Target species"],
            year=(2023, 2024),
            rules={"minimum_records": 1},
        )

    check(cleaned.empty, "Unexpected number of retained records")
    check(
        cleaned.index.name == data_clean2.INDEX_COLUMN,
        "Unexpected cleaned record IDs or index order",
    )
    np.testing.assert_array_equal(
        cleaned.columns.tolist(), list(data_clean2.OUTPUT_COLUMNS)
    )
    check(
        "Missing requested yearly parquet files" in caplog.text,
        "Expected filter counts in the cleaning log",
    )
    check(
        "step8=1 missing=(2023,)" in caplog.text.lower(),
        "Expected Step8 to identify the missing year",
    )


def test_clean_missing_requested_source_file_returns_empty_and_warns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Log which source is missing and return an empty frame."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_parquet(
        paths["step4"] / "global_2024.parquet",
        [step4_row(row_id="kept-2024", species="Kept species")],
    )
    write_parquet(
        paths["step9"] / "global_2024.parquet", [step9_row(row_id="kept-2024")]
    )

    with caplog.at_level("WARNING", logger=data_clean2.__name__):
        cleaned = data_clean2.clean_data(
            target_taxa=["Target species"],
            year=(2024,),
            rules={"minimum_records": 1},
        )

    check(cleaned.empty, "Unexpected number of retained records")
    check(
        cleaned.index.name == data_clean2.INDEX_COLUMN,
        "Unexpected cleaned record IDs or index order",
    )
    np.testing.assert_array_equal(
        cleaned.columns.tolist(), list(data_clean2.OUTPUT_COLUMNS)
    )
    check(
        "Missing requested yearly parquet files" in caplog.text,
        "Expected filter counts in the cleaning log",
    )
    check(
        "step12=0" in caplog.text, "Expected filter counts in the cleaning log"
    )


@pytest.mark.parametrize(
    ("uncertainty", "lulc", "exclude_taxa", "rules"),
    [
        (20.0, 2, None, {"minimum_records": 1}),
        (5.0, 2, ["Species"], {"minimum_records": 1}),
        (5.0, 99, None, {"minimum_records": 1}),
        (
            5.0,
            11,
            None,
            {"minimum_records": 1, "strict_lifeform_filter": True},
        ),
        (5.0, 2, None, {"minimum_records": 2}),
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
    exclude_taxa: list[str] | None,
    rules: RuleValues,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the empty schema and return fresh frames after filtering."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[step4_row(row_id="filtered", uncertainty=uncertainty)],
        step9_rows=[step9_row(row_id="filtered")],
        step12_rows=[step12_row(row_id="filtered", lulc=lulc)],
    )

    cleaned = data_clean2.clean_data(
        target_taxa=["Target species"],
        year=(2024,),
        exclude_taxa=exclude_taxa,
        rules=rules,
    )
    expected = data_clean2.empty_output_frame()

    pd.testing.assert_frame_equal(cleaned, expected)
    cleaned.loc["synthetic", data_clean2.YEAR_COLUMN] = 2024
    pd.testing.assert_frame_equal(
        data_clean2.clean_data(
            target_taxa=["Target species"],
            year=(2024,),
            exclude_taxa=exclude_taxa,
            rules=rules,
        ),
        expected,
    )


def test_clean_applies_uncertainty_lulc_and_minimum_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Apply uncertainty, land cover, and taxon-size filtering."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    step4_rows = [
        step4_row(
            row_id="tree-a",
            species="Kept tree",
            family="Fagaceae",
            genus="Quercus",
            lifeform="tree",
            uncertainty="5",
        ),
        step4_row(
            row_id="tree-b",
            species="Kept tree",
            family="Fagaceae",
            genus="Quercus",
            lifeform="tree",
            uncertainty="5",
        ),
        step4_row(
            row_id="herb-a",
            species="Kept herb",
            family="Poaceae",
            genus="Poa",
            lifeform="herb",
            uncertainty="5",
        ),
        step4_row(
            row_id="herb-b",
            species="Kept herb",
            family="Poaceae",
            genus="Poa",
            lifeform="herb",
            uncertainty="5",
        ),
        step4_row(
            row_id="shrub-a",
            species="Sparse shrub",
            family="Rosaceae",
            genus="Rosa",
            lifeform="shrub",
            uncertainty="5",
        ),
        step4_row(
            row_id="tree-lulc-11",
            species="Kept tree",
            lifeform="tree",
            uncertainty="5",
        ),
        step4_row(
            row_id="tree-nonretained-lulc",
            species="Kept tree",
            lifeform="tree",
            uncertainty="5",
        ),
        step4_row(
            row_id="tree-missing-uncertainty",
            species="Missing uncertainty",
            uncertainty=None,
        ),
        step4_row(
            row_id="tree-text-uncertainty",
            species="Text uncertainty",
            uncertainty="unknown",
        ),
    ]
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
    row_ids = tuple(step12_lulc)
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
        step9_rows=[step9_row(row_id=row_id) for row_id in row_ids],
        step12_rows=[
            step12_row(
                row_id=row_id,
                lulc=step12_lulc[row_id],
                feature_value=feature_values[row_id],
            )
            for row_id in row_ids
        ],
    )

    with caplog.at_level("INFO", logger=data_clean2.__name__):
        cleaned = data_clean2.clean_data(
            target_taxa=["Kept tree", "Kept herb"],
            year=(2024,),
            rules={
                "max_coordinate_uncertainty_in_meters": 10,
                "minimum_records": 2,
            },
        )

    np.testing.assert_array_equal(
        cleaned.index.tolist(),
        [
            "herb-a",
            "herb-b",
            "tree-a",
            "tree-b",
            "tree-lulc-11",
        ],
    )
    np.testing.assert_array_equal(
        cleaned[data_clean2.SPECIES_COLUMN].tolist(),
        [
            "Kept herb",
            "Kept herb",
            "Kept tree",
            "Kept tree",
            "Kept tree",
        ],
    )
    np.testing.assert_array_equal(
        cleaned[data_clean2.LIFEFORM_COLUMN].tolist(),
        [
            "herb",
            "herb",
            "tree",
            "tree",
            "tree",
        ],
    )
    np.testing.assert_array_equal(
        cleaned[data_clean2.FEATURE_COLUMNS[0]].tolist(),
        [
            3.0,
            4.0,
            1.0,
            2.0,
            6.0,
        ],
    )
    check(
        data_clean2.LULC_COLUMN not in cleaned.columns,
        "Unexpected input-only column in the cleaned output",
    )
    check(
        data_clean2.COORDINATE_UNCERTAINTY_COLUMN not in cleaned.columns,
        "Unexpected input-only column in the cleaned output",
    )
    check(
        "coordinate uncertainty dropped 2 records" in caplog.text,
        "Expected filter counts in the cleaning log",
    )
    check(
        "LULC classes dropped 1 records" in caplog.text,
        "Expected filter counts in the cleaning log",
    )
    check(
        "minimum records for target dropped 1 taxa and 1 records"
        in caplog.text,
        "Expected filter counts in the cleaning log",
    )


@pytest.mark.parametrize("strict_rule", [True, 1.5])
def test_clean_strict_lifeform_filter_requires_matching_lulc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    strict_rule: bool | float,
) -> None:
    """Require matching land cover when the strict rule is truthy."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    step4_rows = [
        step4_row(row_id="tree-2", species="Tree species", lifeform="tree"),
        step4_row(row_id="tree-11", species="Tree species", lifeform="tree"),
        step4_row(row_id="shrub-2", species="Shrub species", lifeform="shrub"),
        step4_row(
            row_id="shrub-11", species="Shrub species", lifeform="shrub"
        ),
        step4_row(row_id="herb-2", species="Herb species", lifeform="herb"),
        step4_row(row_id="herb-11", species="Herb species", lifeform="herb"),
    ]
    lulc_by_id = {
        "tree-2": 2,
        "tree-11": 11,
        "shrub-2": 2,
        "shrub-11": 11,
        "herb-2": 2,
        "herb-11": 11,
    }
    row_ids = tuple(lulc_by_id)
    write_complete_sources(
        paths,
        step4_rows=step4_rows,
        step9_rows=[step9_row(row_id=row_id) for row_id in row_ids],
        step12_rows=[
            step12_row(row_id=row_id, lulc=lulc_by_id[row_id])
            for row_id in row_ids
        ],
    )

    cleaned = data_clean2.clean_data(
        target_taxa=["Outside"],
        year=(2024,),
        rules={"minimum_records": 1, "strict_lifeform_filter": strict_rule},
    )

    np.testing.assert_array_equal(
        cleaned.index.tolist(), ["herb-11", "shrub-11", "tree-2"]
    )


@pytest.mark.parametrize(
    ("targets", "expected_ids"),
    [
        (["S1", "S2", "S3", "S4"], ["a", "b"]),
        (["G1", "G2", "G3"], ["a", "b", "c"]),
        (["F1", "F2"], ["a", "b", "c", "d"]),
    ],
)
def test_clean_minimum_records_uses_requested_taxa(
    *,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    targets: list[str],
    expected_ids: list[str],
) -> None:
    """Count records at the selected taxonomic level."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    taxa = (
        ("a", "F1", "G1", "S1"),
        ("b", "F1", "G1", "S1"),
        ("c", "F1", "G1", "S2"),
        ("d", "F1", "G2", "S3"),
        ("e", "F2", "G3", "S4"),
    )
    rows = [
        step4_row(
            row_id=row_id,
            family=family,
            genus=genus,
            species=species,
            uncertainty="5",
        )
        for row_id, family, genus, species in taxa
    ]
    row_ids = [row_id for row_id, _, _, _ in taxa]
    write_complete_sources(
        paths,
        step4_rows=rows,
        step9_rows=[step9_row(row_id=row_id) for row_id in row_ids],
        step12_rows=[step12_row(row_id=row_id, lulc=2) for row_id in row_ids],
    )

    with caplog.at_level("INFO", logger=data_clean2.__name__):
        cleaned = data_clean2.clean_data(
            target_taxa=targets,
            year=(2024,),
            rules={"minimum_records": 2},
        )

    np.testing.assert_array_equal(cleaned.index.tolist(), expected_ids)
    check(
        "minimum records for target dropped" in caplog.text,
        "Expected filter counts in the cleaning log",
    )


@pytest.mark.parametrize(
    "exclude_taxa",
    [
        [" Excluded species", "Excluded genus", "Excluded species"],
        (" Excluded species", "Excluded genus", "Excluded species"),
    ],
)
def test_clean_excludes_taxa_across_ranks_and_logs_record_counts(
    *,
    exclude_taxa: list[str] | tuple[str, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Log exclusions once per taxon across all levels."""
    expected_ids = ["kept", "other"]
    expected_drop_counts = (1, 1)
    paths = patch_input_dirs(monkeypatch, tmp_path)
    taxa = (
        ("other", "Other genus", "Other species"),
        ("genus-match", "Excluded genus", "Kept species"),
        ("species-match-only", "Kept genus", "Excluded species"),
        ("kept", "Kept genus", "Kept species"),
    )
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(row_id=row_id, genus=genus, species=species)
            for row_id, genus, species in taxa
        ],
        step9_rows=[step9_row(row_id=row_id) for row_id, _, _ in taxa],
        step12_rows=[step12_row(row_id=row_id) for row_id, _, _ in taxa],
    )

    with caplog.at_level("INFO", logger=data_clean2.__name__):
        cleaned = data_clean2.clean_data(
            target_taxa=["Outside"],
            year=(2024,),
            exclude_taxa=exclude_taxa,
            rules={"minimum_records": 1},
        )
    first_run_log = caplog.text

    pd.testing.assert_frame_equal(
        data_clean2.clean_data(
            target_taxa=["Outside"],
            year=(2024,),
            exclude_taxa=("Excluded species", "Excluded genus"),
            rules={"minimum_records": 1},
        ),
        cleaned,
    )
    np.testing.assert_array_equal(cleaned.index.tolist(), expected_ids)
    for taxon, dropped_records in zip(
        ("Excluded species", "Excluded genus"),
        expected_drop_counts,
        strict=True,
    ):
        check(
            f"exclude_taxa name={taxon!r} "
            f"dropped {dropped_records} "
            f"records ({dropped_records / 4 * 100:.2f}% of 4 total records)."
            in first_run_log,
            "Expected filter counts in the cleaning log",
        )
        check(
            first_run_log.count(f"exclude_taxa name={taxon!r} dropped") == 1,
            "Expected filter counts in the cleaning log",
        )
    check(
        "exclude_taxa total dropped 2 records (50.00% of 4 total records)."
        in first_run_log,
        "Expected filter counts in the cleaning log",
    )


def test_clean_keep_ratio_normalizes_repeated_exclusions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Normalize names once while preserving source associations."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    row_ids = [
        f"{taxon}-{number}"
        for taxon, count in (("A", 10), ("B", 10), ("Outside", 2))
        for number in range(count)
    ]
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(row_id=row_id, species=row_id.split("-")[0])
            for row_id in row_ids
        ],
        step9_rows=[step9_row(row_id=row_id) for row_id in row_ids],
        step12_rows=[
            step12_row(row_id=row_id, feature_value=number)
            for number, row_id in enumerate(row_ids)
        ],
    )
    exclusions = [" A ", "B", "A", " B "]
    before = exclusions.copy()
    sampled = data_clean2.clean_data(
        target_taxa=["Outside"],
        exclude_taxa=exclusions,
        keep_ratio=0.5,
        rules={"minimum_records": 1},
    )

    check(
        sampled["species"].value_counts().to_dict()
        == {"A": 5, "B": 5, "Outside": 2},
        "Unexpected number of retained records per taxon",
    )
    check(exclusions == before, "The supplied exclusion list changed")
    check(
        sampled.index.is_monotonic_increasing,
        "Unexpected cleaned record IDs or index order",
    )
    check(
        tuple(sampled.columns) == EXPECTED_OUTPUT_COLUMNS,
        "Unexpected output columns or index metadata",
    )
    for normalized in (("A", "B"), ("B", "A")):
        pd.testing.assert_frame_equal(
            sampled,
            data_clean2.clean_data(
                target_taxa=["Outside"],
                exclude_taxa=normalized,
                keep_ratio=0.5,
                rules={"minimum_records": 1},
            ),
        )
    check(
        sampled.loc["Outside-0", "A00"] == 20,
        "An excluded taxon changed an unrelated feature value",
    )
    check(
        sampled.loc["Outside-1", "A00"] == 21,
        "An excluded taxon changed an unrelated feature value",
    )


def test_clean_keep_ratio_samples_across_years_without_stratification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Round each taxon count after pooling all requested years."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    source_years: dict[str, int] = {}
    for year in (2023, 2024):
        row_ids = [f"{year}-{number}" for number in range(5)]
        source_years.update(dict.fromkeys(row_ids, year))
        write_complete_sources(
            paths,
            step4_rows=[
                step4_row(
                    row_id=row_id, year=year, species="A", lat=40 + number
                )
                for number, row_id in enumerate(row_ids)
            ],
            step9_rows=[step9_row(row_id=row_id) for row_id in row_ids],
            step12_rows=[
                step12_row(row_id=row_id, year=year) for row_id in row_ids
            ],
            year=year,
        )

    original = data_clean2.clean_data(
        target_taxa=["Outside"],
        year=(2023, 2024),
        rules={"minimum_records": 1},
    )
    sampled = data_clean2.clean_data(
        target_taxa=["Outside"],
        year=(2023, 2024),
        exclude_taxa=("A",),
        keep_ratio=0.1,
        rules={"minimum_records": 1},
    )

    # Each year has only five rows: per-year rounding would keep none.
    check(len(sampled) == 1, "Unexpected number of sampled records")
    pd.testing.assert_frame_equal(sampled, original.loc[sampled.index])
    np.testing.assert_array_equal(
        sampled["year"].tolist(),
        [source_years[row_id] for row_id in sampled.index],
    )
    np.testing.assert_array_equal(sampled["species"].tolist(), ["A"])


def test_clean_keep_ratio_uses_the_three_source_join_population(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sample from records shared by all three sources."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(row_id=f"a-{number}", species="A") for number in range(9)
        ],
        step9_rows=[step9_row(row_id=f"a-{number}") for number in range(7)],
        step12_rows=[step12_row(row_id=f"a-{number}") for number in range(5)],
    )

    sampled = data_clean2.clean_data(
        target_taxa=["Outside"],
        exclude_taxa=("A",),
        keep_ratio=0.5,
        rules={"minimum_records": 1},
    )

    check(len(sampled) == 2, "Unexpected number of sampled records")
    check(
        set(sampled.index) <= {f"a-{number}" for number in range(5)},
        "Unexpected cleaned record IDs or index order",
    )


def test_clean_keep_ratio_still_applies_default_minimum_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Drop retained taxa that fall below the minimum count."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    row_ids = ["A-0", "A-1", "A-2", "A-3", "A-4", "B-0", "B-1", "B-2"]
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(row_id=row_id, species=row_id.split("-")[0])
            for row_id in row_ids
        ],
        step9_rows=[step9_row(row_id=row_id) for row_id in row_ids],
        step12_rows=[step12_row(row_id=row_id) for row_id in row_ids],
    )
    before_minimum = data_clean2.clean_data(
        target_taxa=["B"],
        exclude_taxa=("A",),
        keep_ratio=0.5,
        rules={"minimum_records": 1},
    )
    check(
        before_minimum["species"].value_counts().to_dict() == {"B": 3, "A": 2},
        "Unexpected number of retained records per taxon",
    )

    with caplog.at_level("INFO", logger=data_clean2.__name__):
        cleaned = data_clean2.clean_data(
            target_taxa=["B"], exclude_taxa=("A",), keep_ratio=0.5
        )

    np.testing.assert_array_equal(
        cleaned.index.tolist(), ["B-0", "B-1", "B-2"]
    )
    check(
        "minimum records for target dropped 1 taxa and 2 records"
        in caplog.text,
        "Expected filter counts in the cleaning log",
    )


def test_clean_keep_ratio_precedes_lulc_and_strict_lifeform_filters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Apply ordinary land-cover filters after sampling."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    row_ids = [f"a-{number}" for number in range(8)]
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(row_id=row_id, species="A") for row_id in row_ids
        ],
        step9_rows=[step9_row(row_id=row_id) for row_id in row_ids],
        step12_rows=[step12_row(row_id=row_id, lulc=11) for row_id in row_ids],
    )

    with caplog.at_level("INFO", logger=data_clean2.__name__):
        cleaned = data_clean2.clean_data(
            target_taxa=["Outside"],
            exclude_taxa=("A",),
            keep_ratio=0.5,
            rules={"minimum_records": 1, "strict_lifeform_filter": True},
        )

    expected_messages = [
        "exclude_taxa name='A' retained 4 records.",
        "LULC classes dropped 0 records (0.00% of 4 records).",
        "strict lifeform/LULC dropped 4 records (100.00% of 4 records).",
    ]
    messages = [
        message for message in caplog.messages if message in expected_messages
    ]
    check(
        messages == expected_messages,
        f"Unexpected filtering sequence: {messages}",
    )
    pd.testing.assert_frame_equal(cleaned, data_clean2.empty_output_frame())


@pytest.mark.parametrize(
    ("keep_ratio", "expected_excluded"), [(0.0, 0), (0.5, 4), (1.0, 8)]
)
def test_clean_keep_ratio_samples_joined_rows_with_duplicate_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    keep_ratio: float,
    expected_excluded: int,
) -> None:
    """Sample joined rows while preserving duplicate IDs."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(row_id="same", species="A", lat=latitude)
            for latitude in (45, 46)
        ]
        + [step4_row(row_id="same", species="Outside", lat=47)],
        step9_rows=[step9_row(row_id="same", eco=eco) for eco in ("e1", "e2")],
        step12_rows=[
            step12_row(row_id="same", feature_value=value) for value in (1, 2)
        ],
    )
    sampled = data_clean2.clean_data(
        target_taxa=["Outside"],
        exclude_taxa=("A",),
        keep_ratio=keep_ratio,
        rules={"minimum_records": 1},
    )

    np.testing.assert_array_equal(
        sampled.index.tolist(), ["same"] * (expected_excluded + 4)
    )
    check(
        sampled["species"].value_counts().to_dict()
        == (
            {"A": expected_excluded, "Outside": 4}
            if expected_excluded
            else {"Outside": 4}
        ),
        "Unexpected number of retained records per taxon",
    )
    columns = ["species", "decimalLatitude", "ECO_NAME", "A00"]
    actual = list(sampled[columns].itertuples(index=False, name=None))
    allowed = {
        (taxon, latitude, eco, value)
        for taxon, latitudes in (("A", (45, 46)), ("Outside", (47,)))
        for latitude in latitudes
        for eco in ("e1", "e2")
        for value in (1, 2)
    }
    check(
        len(set(actual)) == len(actual),
        "Sampled payloads must be unique and come from joined sources",
    )
    check(
        set(actual) <= allowed,
        "Sampled payloads must be unique and come from joined sources",
    )
    check(
        all(
            sampled[column].equals(sampled["A00"])
            for column in data_clean2.FEATURE_COLUMNS
        ),
        "Feature columns differ from their shared source value",
    )
    check(
        tuple(sampled.columns) == EXPECTED_OUTPUT_COLUMNS,
        "Unexpected output columns or index metadata",
    )


def test_clean_reads_sources_again_for_same_parameters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read the current sources when identical parameters are reused."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[step4_row(row_id="shared-a", species="Target species")],
        step9_rows=[step9_row(row_id="shared-a")],
        step12_rows=[step12_row(row_id="shared-a", lulc=2, feature_value=1.0)],
    )

    first = data_clean2.clean_data(
        target_taxa=["Outside"], year=(2024,), rules={"minimum_records": 1}
    )
    first.loc["shared-a", data_clean2.SPECIES_COLUMN] = "Mutated species"
    monkeypatch.setattr(data_clean2, "STEP4_DIR", tmp_path / "missing_step4")
    monkeypatch.setattr(data_clean2, "STEP9_DIR", tmp_path / "missing_step9")
    monkeypatch.setattr(data_clean2, "STEP12_DIR", tmp_path / "missing_step12")
    second = data_clean2.clean_data(
        target_taxa=["Outside"], year=(2024,), rules={"minimum_records": 1}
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
    """Use the current taxonomic level, year, and cleaning rules."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    if has_source_rows:
        write_complete_sources(
            paths,
            step4_rows=[
                step4_row(row_id="shared-a", species="Target species")
            ],
            step9_rows=[step9_row(row_id="shared-a")],
            step12_rows=[step12_row(row_id="shared-a", lulc=2)],
        )

    result = data_clean2.clean_data(
        target_taxa=["Outside"], year=(2024,), rules={"minimum_records": 1}
    )
    check(
        result.empty == (not has_source_rows),
        "Unexpected number of retained records",
    )

    second = data_clean2.clean_data(
        target_taxa=["Outside"], year=(2023,), rules={"minimum_records": 2}
    )
    pd.testing.assert_frame_equal(second, data_clean2.empty_output_frame())


def test_clean_lifeform_parameter_prefilters_step4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the selected lifeform before joining sources."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(
                row_id="shrub-a",
                species="Kept shrub",
                family="Rosaceae",
                genus="Rosa",
                lifeform="shrub",
            ),
            step4_row(
                row_id="shrub-b",
                species="Kept shrub",
                family="Rosaceae",
                genus="Rosa",
                lifeform="shrub",
            ),
            step4_row(
                row_id="herb-a",
                species="Kept herb",
                family="Poaceae",
                genus="Poa",
                lifeform="herb",
            ),
            step4_row(
                row_id="herb-b",
                species="Kept herb",
                family="Poaceae",
                genus="Poa",
                lifeform="herb",
            ),
            step4_row(
                row_id="tree-a",
                species="Kept tree",
                family="Fagaceae",
                genus="Quercus",
                lifeform="tree",
            ),
            step4_row(
                row_id="tree-b",
                species="Kept tree",
                family="Fagaceae",
                genus="Quercus",
                lifeform="tree",
            ),
        ],
        step9_rows=[
            step9_row(row_id="shrub-a"),
            step9_row(row_id="shrub-b"),
            step9_row(row_id="herb-a"),
            step9_row(row_id="herb-b"),
            step9_row(row_id="tree-a"),
            step9_row(row_id="tree-b"),
        ],
        step12_rows=[
            step12_row(row_id="shrub-a", lulc=11, feature_value=0.5),
            step12_row(row_id="shrub-b", lulc=11, feature_value=0.75),
            step12_row(row_id="herb-a", lulc=11, feature_value=1.0),
            step12_row(row_id="herb-b", lulc=11, feature_value=2.0),
            step12_row(row_id="tree-a", lulc=2, feature_value=3.0),
            step12_row(row_id="tree-b", lulc=2, feature_value=4.0),
        ],
    )

    cleaned = data_clean2.clean_data(
        target_taxa=["Kept shrub", "Kept herb", "Kept tree"],
        year=(2024,),
        lifeform="herb",
        rules={"minimum_records": 2},
    )

    np.testing.assert_array_equal(cleaned.index.tolist(), ["herb-a", "herb-b"])
    np.testing.assert_array_equal(
        cleaned[data_clean2.LIFEFORM_COLUMN].tolist(), ["herb", "herb"]
    )
    np.testing.assert_array_equal(
        cleaned[data_clean2.FEATURE_COLUMNS[0]].tolist(), [1.0, 2.0]
    )


@pytest.mark.parametrize(
    "empty_source", [False, True], ids=["all-null", "empty"]
)
def test_clean_single_lifeform_filter_handles_all_null_source_values(
    empty_source: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Handle empty and all-null lifeform columns."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[step4_row(row_id="null-lifeform", lifeform=None)],
        step9_rows=[step9_row(row_id="null-lifeform")],
        step12_rows=[step12_row(row_id="null-lifeform")],
    )
    if empty_source:
        step4_file = paths["step4"] / "global_2024.parquet"
        pd.read_parquet(step4_file).iloc[:0].to_parquet(
            step4_file, index=False
        )

    cleaned = data_clean2.clean_data(
        target_taxa=["Kept shrub", "Kept herb", "Kept tree"],
        year=(2024,),
        lifeform="tree",
        rules={"minimum_records": 1},
    )

    pd.testing.assert_frame_equal(cleaned, data_clean2.empty_output_frame())


def test_clean_lifeform_sequence_prefilters_shrub_and_herb_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prefilter for multiple lifeforms and ignore repeated values."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(
                row_id="shrub-a", species="Kept shrub", lifeform="shrub"
            ),
            step4_row(
                row_id="shrub-b", species="Kept shrub", lifeform="shrub"
            ),
            step4_row(row_id="herb-a", species="Kept herb", lifeform="herb"),
            step4_row(row_id="herb-b", species="Kept herb", lifeform="herb"),
            step4_row(row_id="tree-a", species="Kept tree", lifeform="tree"),
            step4_row(row_id="tree-b", species="Kept tree", lifeform="tree"),
        ],
        step9_rows=[
            step9_row(row_id="shrub-a"),
            step9_row(row_id="shrub-b"),
            step9_row(row_id="herb-a"),
            step9_row(row_id="herb-b"),
            step9_row(row_id="tree-a"),
            step9_row(row_id="tree-b"),
        ],
        step12_rows=[
            step12_row(row_id="shrub-a", lulc=11),
            step12_row(row_id="shrub-b", lulc=11),
            step12_row(row_id="herb-a", lulc=11),
            step12_row(row_id="herb-b", lulc=11),
            step12_row(row_id="tree-a", lulc=2),
            step12_row(row_id="tree-b", lulc=2),
        ],
    )

    cleaned = data_clean2.clean_data(
        target_taxa=["Kept shrub", "Kept herb", "Kept tree"],
        year=(2024,),
        lifeform=("shrub", "herb", "shrub"),
        rules={"minimum_records": 2},
    )

    pd.testing.assert_frame_equal(
        data_clean2.clean_data(
            target_taxa=["Kept shrub", "Kept herb", "Kept tree"],
            year=[2024],
            lifeform=["shrub", "herb"],
            rules={"minimum_records": 2},
        ),
        cleaned,
    )
    np.testing.assert_array_equal(
        cleaned.index.tolist(), ["herb-a", "herb-b", "shrub-a", "shrub-b"]
    )
    np.testing.assert_array_equal(
        cleaned[data_clean2.LIFEFORM_COLUMN].tolist(),
        [
            "herb",
            "herb",
            "shrub",
            "shrub",
        ],
    )


@pytest.mark.parametrize("lifeform", [["shrub", "herb", "shrub"], [], ()])
def test_clean_lifeform_list_and_empty_sequences(
    lifeform: list[data_clean2.Lifeform] | tuple[data_clean2.Lifeform, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Accept multiple lifeforms and skip filtering for empty inputs."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    row_ids = ("shrub", "herb", "tree")
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(row_id=row_id, species=row_id.title(), lifeform=row_id)
            for row_id in row_ids
        ],
        step9_rows=[step9_row(row_id=row_id) for row_id in row_ids],
        step12_rows=[step12_row(row_id=row_id) for row_id in row_ids],
    )

    cleaned = data_clean2.clean_data(
        target_taxa=["Kept shrub", "Kept herb", "Kept tree"],
        year=(2024,),
        lifeform=lifeform,
        rules={"minimum_records": 1},
    )

    expected = ["herb", "shrub"] if lifeform else ["herb", "shrub", "tree"]
    np.testing.assert_array_equal(
        cleaned[data_clean2.LIFEFORM_COLUMN].tolist(), expected
    )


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
    options: dict[str, RuleValues | None],
    expected_groups: list[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Use the defaults independently for each omitted cleaning rule."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    records = [
        (f"{group}-{i}", group, uncertainty)
        for group, count, uncertainty in (
            ("base", 3, 10),
            ("sparse", 2, 5),
            ("uncertain", 3, 11),
        )
        for i in range(count)
    ]
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(row_id=row_id, species=group, uncertainty=uncertainty)
            for row_id, group, uncertainty in records
        ],
        step9_rows=[step9_row(row_id=row_id) for row_id, _, _ in records],
        step12_rows=[
            step12_row(row_id=row_id, lulc=11) for row_id, _, _ in records
        ],
    )
    if "rules" in options:
        cleaned = data_clean2.clean_data(
            target_taxa=["base", "sparse", "uncertain"], rules=options["rules"]
        )
    else:
        cleaned = data_clean2.clean_data(
            target_taxa=["base", "sparse", "uncertain"]
        )
    expected_ids = sorted(
        row_id for row_id, group, _ in records if group in expected_groups
    )
    np.testing.assert_array_equal(cleaned.index.tolist(), expected_ids)
    if not expected_groups:
        pd.testing.assert_frame_equal(
            cleaned, data_clean2.empty_output_frame()
        )


def test_clean_does_not_mutate_selection_or_rules(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Leave caller-owned configuration unchanged after cleaning."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[step4_row(row_id="target")],
        step9_rows=[step9_row(row_id="target")],
        step12_rows=[step12_row(row_id="target")],
    )
    year = [2024]
    bounding_box = {"lon_max": "30", "lat_min": "-10", "lat_max": None}
    lifeform: list[data_clean2.Lifeform] = ["tree", "tree"]
    exclude_taxa = [" Absent ", "Absent"]
    rules: RuleValues = {"minimum_records": 1}
    options = (year, bounding_box, lifeform, exclude_taxa, rules)
    before = deepcopy(options)
    cleaned = data_clean2.clean_data(
        target_taxa=["Kept shrub", "Kept herb", "Kept tree"],
        year=year,
        bounding_box=bounding_box,
        lifeform=lifeform,
        exclude_taxa=exclude_taxa,
        keep_ratio=0.0,
        rules=rules,
    )
    np.testing.assert_array_equal(cleaned.index.tolist(), ["target"])
    check(options == before, "Input selections or rules changed")


def test_clean_sees_replaced_source_data(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Observe replacement data when cleaning the same source again."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[step4_row(row_id="target", species="Before")],
        step9_rows=[step9_row(row_id="target")],
        step12_rows=[step12_row(row_id="target")],
    )
    first = data_clean2.clean_data(
        target_taxa=["Kept shrub", "Kept herb", "Kept tree"],
        rules={"minimum_records": 1},
    )
    write_parquet(
        paths["step4"] / "global_2024.parquet",
        [step4_row(row_id="target", species="After")],
    )
    second = data_clean2.clean_data(
        target_taxa=["Kept shrub", "Kept herb", "Kept tree"],
        rules={"minimum_records": 1},
    )
    check(
        first.loc["target", "species"] == "Before",
        "Unexpected cleaned record payload",
    )
    check(
        second.loc["target", "species"] == "After",
        "Unexpected cleaned record payload",
    )
    check(first is not second, "Repeated calls must return separate frames")


def test_clean_checks_all_source_files_before_reading(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Skip reads when the requested year lacks a source file."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_parquet(
        paths["step4"] / "global_2024.parquet", [step4_row(row_id="target")]
    )

    dataset = create_autospec(ds.dataset)
    monkeypatch.setattr(ds, "dataset", dataset)
    cleaned = data_clean2.clean_data(
        target_taxa=["Kept shrub", "Kept herb", "Kept tree"], year=[2024]
    )
    pd.testing.assert_frame_equal(cleaned, data_clean2.empty_output_frame())
    dataset.assert_not_called()


def test_clean_strict_filter_handles_missing_and_unknown_lifeforms(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Drop missing land cover before strict lifeform matching."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    records = (
        ("tree", "tree", 2),
        ("shrub", "shrub", 11),
        ("herb", "herb", 11),
        ("unknown", "vine", 2),
        ("missing", None, 11),
        ("missing-lulc", "tree", None),
    )
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(row_id=row_id, lifeform=lifeform)
            for row_id, lifeform, _ in records
        ],
        step9_rows=[step9_row(row_id=row_id) for row_id, _, _ in records],
        step12_rows=[
            step12_row(row_id=row_id, lulc=lulc) for row_id, _, lulc in records
        ],
    )
    with caplog.at_level("INFO", logger=data_clean2.__name__):
        cleaned = data_clean2.clean_data(
            target_taxa=["Kept shrub", "Kept herb", "Kept tree"],
            rules={"minimum_records": 1, "strict_lifeform_filter": True},
        )
    np.testing.assert_array_equal(
        cleaned.index.tolist(), ["herb", "shrub", "tree"]
    )
    messages = caplog.messages
    lulc_message = "LULC classes dropped 1 records (16.67% of 6 records)."
    strict_message = (
        "strict lifeform/LULC dropped 2 records (40.00% of 5 records)."
    )
    check(
        messages.index(lulc_message) < messages.index(strict_message),
        "Expected the LULC filter to run before strict lifeform filtering",
    )


@pytest.mark.parametrize("rank", ["species", "genus", "family"])
def test_clean_minimum_records_counts_missing_taxon_names(
    rank: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Count null taxon names as one group for minimum records."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    row_ids = [str(number) for number in range(5)]
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(row_id=row_id) | {rank: None if number < 3 else "Sparse"}
            for number, row_id in enumerate(row_ids)
        ],
        step9_rows=[step9_row(row_id=row_id) for row_id in row_ids],
        step12_rows=[step12_row(row_id=row_id) for row_id in row_ids],
    )
    cleaned = data_clean2.clean_data(target_taxa=["Sparse"])
    np.testing.assert_array_equal(cleaned.index.tolist(), ["0", "1", "2"])
    check(
        cleaned[rank].isna().all(),
        "Expected to retain the group with missing taxon names",
    )


def test_clean_minimum_records_uses_fractional_threshold(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Require four records when minimum_records is 3.5."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    groups = [
        (f"{taxon}-{number}", taxon)
        for taxon, count in (("Three", 3), ("Four", 4))
        for number in range(count)
    ]
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(row_id=row_id, species=taxon) for row_id, taxon in groups
        ],
        step9_rows=[step9_row(row_id=row_id) for row_id, _ in groups],
        step12_rows=[step12_row(row_id=row_id) for row_id, _ in groups],
    )
    cleaned = data_clean2.clean_data(
        target_taxa=["Four", "Three"], rules={"minimum_records": 3.5}
    )
    np.testing.assert_array_equal(
        cleaned.index.tolist(), [f"Four-{number}" for number in range(4)]
    )


def test_clean_preserves_many_to_many_inner_joins(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Keep joined payloads for IDs duplicated in all three sources."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row(row_id="same", lat=latitude) for latitude in (45, 46)
        ],
        step9_rows=[step9_row(row_id="same", eco=eco) for eco in ("e1", "e2")],
        step12_rows=[
            step12_row(row_id="same", feature_value=value) for value in (1, 2)
        ],
    )
    cleaned = data_clean2.clean_data(
        target_taxa=["Kept shrub", "Kept herb", "Kept tree"]
    )
    np.testing.assert_array_equal(cleaned.index.tolist(), ["same"] * 8)
    check(
        sorted(
            cleaned[["decimalLatitude", "ECO_NAME", "A00"]].itertuples(
                index=False, name=None
            )
        )
        == [
            (latitude, eco, value)
            for latitude in (45, 46)
            for eco in ("e1", "e2")
            for value in (1, 2)
        ],
        "Unexpected joined latitude, ecoregion, or feature values",
    )


def test_clean_step9_uses_filename_year_without_row_year_filter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Use the Step9 filename year even when its row year differs."""
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[step4_row(row_id="target")],
        step9_rows=[step9_row(row_id="target") | {"year": 1990}],
        step12_rows=[step12_row(row_id="target")],
    )
    cleaned = data_clean2.clean_data(
        target_taxa=["Kept shrub", "Kept herb", "Kept tree"],
        year=[2024],
        rules={"minimum_records": 1},
    )
    np.testing.assert_array_equal(cleaned.index.tolist(), ["target"])
    check(
        cleaned.loc["target", "year"] == 2024,
        "Unexpected cleaned record payload",
    )


def pair_options(tmp_path: Path) -> argparse.Namespace:
    """Use non-default settings to catch ignored split parameters."""
    return argparse.Namespace(
        run_dir=tmp_path,
        year=[2024],
        lifeform=["tree"],
        target_taxon=[" Poaceae "],
        exclude_taxon=[],
        keep_ratio=0.001,
        bounding_box=None,
        max_coordinate_uncertainty_in_meters=10,
        minimum_class_records=0,
        strict_lifeform_filter=True,
        spatial_grid_size=12000,
        spatial_crs=3035,
        spatial_buffer_distance=250,
        test_size=0.25,
        train_fold_count=9,
        random_state=17,
    )


def install_split(monkeypatch: pytest.MonkeyPatch, failure: str = "") -> None:
    """Leave the first eighteen samples in nine fixed folds."""

    def split(
        frame: pd.DataFrame,
        *,
        lon_col: str,
        lat_col: str,
        grid_size: float,
        crs: int,
        region_path: str,
        region_col: str,
        test_size: float,
        label_col: str,
        random_state: int,
        buffer_distance: float,
        n_splits: int,
        fold_col: str,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        check(
            failure not in {"missing", "minimum", "duplicate", "blank"},
            "Late validation",
        )
        check(set(frame.columns) == {lon_col, lat_col, label_col}, "Inputs")
        check(
            label_col == "target" and fold_col == "spatial_fold",
            "Split roles",
        )
        check(
            (grid_size, crs, test_size, random_state, buffer_distance)
            == (12000, 3035, 0.25, 17, 250),
            "Spatial parameters",
        )
        check(
            Path(region_path)
            == Path("sync/GISData/Ecoregions2017_3035.parquet")
            and region_col == "ECO_NAME",
            "Region source",
        )
        train, test = frame.iloc[:18].copy(), frame.iloc[18:]
        train[fold_col] = np.repeat(np.arange(n_splits, dtype="int64"), 2)
        if failure == "empty test":
            test = test.iloc[:0]
        elif failure == "overlap":
            test = frame.iloc[:1]
        elif failure == "wrong folds":
            train[fold_col] += 1
        return train, test

    monkeypatch.setattr(data_clean2, "spatialsplit", split)


def cli_options(tmp_path: Path) -> dict[str, list[str]]:
    """Supply all options, including an empty exclusion list."""
    return {
        "--run-dir": [str(tmp_path)],
        "--year": ["2024"],
        "--lifeform": ["shrub", "tree"],
        "--target-taxon": [" Poaceae "],
        "--exclude-taxon": [],
        "--keep-ratio": ["0.001"],
        "--bounding-box": [
            '{"lat_min": 35, "lat_max": 70, "lon_min": -10, "lon_max": 40}'
        ],
        "--max-coordinate-uncertainty-in-meters": ["10"],
        "--minimum-class-records": ["0"],
        "--strict-lifeform-filter": ["true"],
        "--spatial-grid-size": ["12000"],
        "--spatial-crs": ["3035"],
        "--spatial-buffer-distance": ["250"],
        "--test-size": ["0.25"],
        "--train-fold-count": ["9"],
        "--random-state": ["17"],
    }


def cli_args(options: dict[str, list[str]]) -> list[str]:
    """Expand the argument groups to individual shell words."""
    return [arg for key, values in options.items() for arg in (key, *values)]


@pytest.mark.parametrize("missing", list(cli_options(Path())))
def test_prepare_requires_explicit_options(
    tmp_path: Path, missing: str, capsys: pytest.CaptureFixture
) -> None:
    """No experiment setting may silently fall back to a CLI default."""
    options = cli_options(tmp_path)
    del options[missing]
    with pytest.raises(SystemExit) as error:
        data_clean2.main(cli_args(options))
    check(error.value.code == 2, "Expected a usage error")
    check(missing in capsys.readouterr().err.splitlines()[-1], missing)


def test_publish_pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify physical columns and all source fields in both files."""
    write_taxonomy(
        patch_input_dirs(monkeypatch, tmp_path),
        MIXED_TAXA[:2] * 9 + [MIXED_TAXA[1]],
    )
    cleaned = data_clean2.clean_data(
        target_taxa=["Poaceae"], rules={"minimum_records": 0}
    )
    install_split(monkeypatch)
    data_clean2.main(cli_args(cli_options(tmp_path)))
    data_dir = tmp_path / "data"
    check(
        sorted(p.name for p in data_dir.iterdir())
        == ["test.parquet", "train.parquet"],
        "Pair",
    )
    train = pd.read_parquet(data_dir / "train.parquet")
    test = pd.read_parquet(data_dir / "test.parquet")
    check((train.shape, test.shape) == ((18, 77), (1, 76)), "Physical columns")
    for name, columns in (("train", ["spatial_fold"]), ("test", [])):
        with pq.ParquetFile(data_dir / f"{name}.parquet") as parquet:
            np.testing.assert_array_equal(
                parquet.schema.names,
                ["id", *EXPECTED_OUTPUT_COLUMNS, *columns],
            )
    check(train["spatial_fold"].dtype == np.dtype("int64"), "Fold type")
    np.testing.assert_array_equal(
        train.spatial_fold, np.repeat(np.arange(9), 2)
    )
    pd.testing.assert_frame_equal(
        train.set_index("id").drop(columns="spatial_fold"), cleaned.iloc[:18]
    )
    pd.testing.assert_frame_equal(test.set_index("id"), cleaned.iloc[18:])
    check(set(train.id).isdisjoint(test.id), "Overlapping IDs")


def test_cli_logs_published_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    """Report the published counts once in each output."""
    write_taxonomy(
        patch_input_dirs(monkeypatch, tmp_path),
        MIXED_TAXA[:2] * 9 + [MIXED_TAXA[1]],
    )
    install_split(monkeypatch)
    package = logging.getLogger("datapreparation")
    monkeypatch.setattr(package, "handlers", [logging.StreamHandler()])
    monkeypatch.setattr(package, "propagate", False)
    data_clean2.main(cli_args(cli_options(tmp_path)))
    path = tmp_path / "clean.log"
    check(path.is_file(), "Successful run missing clean.log")
    log = path.read_text(encoding="utf-8")
    check(log == capsys.readouterr().err, "Console and file differ")
    check(log.count("Step8 candidate records") == 1, "Source log")
    check(
        bool(
            re.search(r"\d{4}-\d\d-\d\d .* INFO .*train=18\b.*test=1\b", log)
        ),
        "Missing published row counts",
    )
    logging.getLogger(data_clean2.__name__).warning("after publication")
    check(
        capsys.readouterr().err.strip() == "after publication",
        "Caller stream handler was lost or duplicated",
    )
    check(path.read_text(encoding="utf-8") == log, "Log still attached")
    path.rename(tmp_path / "finished.log")


def test_cli_preserves_split_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture,
) -> None:
    """Keep spatial warnings and errors isolated to the failed run."""
    write_taxonomy(patch_input_dirs(monkeypatch, tmp_path), MIXED_TAXA)
    monkeypatch.setattr(data_clean2, "REGION_PATH", str(tmp_path / "unused"))
    options = cli_options(tmp_path)
    options["--exclude-taxon"] = ["排除项"]
    options["--spatial-buffer-distance"] = ["10000"]
    with pytest.raises(ValueError, match="grid-edge"):
        data_clean2.main(cli_args(options))
    check(
        {p.name for p in tmp_path.iterdir()} == {"clean.log", "sync"},
        "Expected only the clean log alongside source data",
    )
    path = tmp_path / "clean.log"
    log = path.read_text(encoding="utf-8")
    for output in (log, capsys.readouterr().err):
        check("排除项" in output, "Missing UTF-8 cleaning diagnostics")
        check("WARNING buffer_distance" in output, "Missing split warning")
        check(" ERROR " in output and "ValueError:" in output, "Error log")
    logging.getLogger("datapreparation.utils.spatialsplit").warning("later")
    check("later" in caplog.messages, "Caller logging was disrupted")
    check(path.read_text(encoding="utf-8") == log, "Log still attached")
    path.rename(tmp_path / "failed.log")


def test_module_reports_exception_once(tmp_path: Path) -> None:
    """Keep one traceback when the launcher invokes python -m."""
    options = cli_options(tmp_path)
    options["--exclude-taxon"] = ["Poaceae"]
    root = Path(__file__).resolve().parents[2]
    result = run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [
            sys.executable,
            "-m",
            "datapreparation.data_clean",
            *cli_args(options),
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(root), "PYTHONUTF8": "1"},
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    check(result.returncode != 0, "Expected a failed process")
    log = (tmp_path / "clean.log").read_text(encoding="utf-8")
    for output in (log, result.stderr):
        check(output.count("Traceback") == 1, output)
        check("ValueError: Shared targets" in output, output)


def fail_second_write(monkeypatch: pytest.MonkeyPatch) -> None:
    """Raise a disk error after one file has really been written."""
    original = pd.DataFrame.to_parquet

    def write(frame: pd.DataFrame, path: Path, *, index: bool) -> None:
        if path.name == "test.parquet":
            check(
                (path.parent / "train.parquet").exists(), "First write missing"
            )
            message = "second write"
            raise OSError(message)
        original(frame, path, index=index)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", write)


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        ("missing", "Missing taxon"),
        ("minimum", "Poaceae"),
        ("coverage", "Poaceae"),
        ("duplicate", "id"),
        ("blank", "id"),
        ("write", "second write"),
        ("empty test", "test"),
        ("single class", "class"),
        ("overlap", "id"),
        ("wrong folds", "fold"),
        ("sparse background", "background"),
    ],
)
def test_prepare_rejects_incomplete_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str, reason: str
) -> None:
    """Fail before publishing a corrupt or incomplete data directory."""
    options = pair_options(tmp_path)
    paths = patch_input_dirs(monkeypatch, tmp_path)
    taxa = MIXED_TAXA[:2] * 9 + [MIXED_TAXA[1]]
    if failure == "missing":
        options.target_taxon.append("Missing taxon")
    elif failure == "minimum":
        options.minimum_class_records = 10
    elif failure == "coverage":
        taxa = [MIXED_TAXA[1]] * 19
        taxa[0] = taxa[16] = MIXED_TAXA[0]
    elif failure == "sparse background":
        taxa = [MIXED_TAXA[0]] * 19
        taxa[0] = taxa[16] = MIXED_TAXA[1]
    elif failure == "single class":
        taxa = [MIXED_TAXA[0]] * 19
    write_taxonomy(paths, taxa)
    if failure in {"duplicate", "blank"}:
        path = paths["step9"] / "global_2024.parquet"
        regions = pd.read_parquet(path)
        regions.loc[1, "id"] = "001" if failure == "duplicate" else " "
        regions.to_parquet(path, index=False)
    if failure == "write":
        fail_second_write(monkeypatch)

    install_split(monkeypatch, failure)
    with pytest.raises(
        OSError if failure == "write" else ValueError, match=reason
    ):
        data_clean2.prepare(options)
    check(
        list(tmp_path.iterdir()) == [tmp_path / "sync"], "Partial publication"
    )


def test_publish_pair_preserves_existing_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refuse to overwrite existing experiment data."""
    write_taxonomy(
        patch_input_dirs(monkeypatch, tmp_path),
        MIXED_TAXA[:2] * 9 + [MIXED_TAXA[1]],
    )
    install_split(monkeypatch)
    directory = tmp_path / "data"
    directory.mkdir()
    marker = directory / "train.parquet"
    marker.write_bytes(b"previous run")
    with pytest.raises(FileExistsError):
        data_clean2.prepare(pair_options(tmp_path))
    check(
        marker.read_bytes() == b"previous run"
        and list(directory.iterdir()) == [marker],
        "Existing data changed",
    )


def test_publish_pair_filters_single_fold_background(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Drop undercovered background on both sides without refolding."""
    options = pair_options(tmp_path)
    options.target_taxon.append("Artemisia")
    taxa = MIXED_TAXA[:2] * 9 + [MIXED_TAXA[0], MIXED_TAXA[2]]
    taxa[0] = MIXED_TAXA[2]
    write_taxonomy(patch_input_dirs(monkeypatch, tmp_path), taxa)
    install_split(monkeypatch)
    data_clean2.prepare(options)
    train = pd.read_parquet(tmp_path / "data/train.parquet")
    test = pd.read_parquet(tmp_path / "data/test.parquet")
    np.testing.assert_array_equal(train.id, [f"{i:03d}" for i in range(2, 19)])
    np.testing.assert_array_equal(
        train.spatial_fold, np.repeat(np.arange(9), 2)[1:]
    )
    np.testing.assert_array_equal(test.id, ["019"])


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--strict-lifeform-filter", '"false"'),
        ("--strict-lifeform-filter", "1"),
        ("--year", "-2024"),
        ("--bounding-box", '{"lon_mni": 45}'),
        ("--bounding-box", "[]"),
        ("--bounding-box", '{"lon_min": true}'),
        ("--train-fold-count", "2"),
        ("--spatial-buffer-distance", "-1"),
    ],
)
def test_prepare_requires_typed_filters(
    tmp_path: Path,
    option: str,
    value: str,
    capsys: pytest.CaptureFixture,
) -> None:
    """Do not silently reinterpret invalid filter options."""
    options = cli_options(tmp_path)
    options[option] = [value]
    with pytest.raises(SystemExit) as error:
        data_clean2.main(cli_args(options))
    check(
        error.value.code == 2
        and option in capsys.readouterr().err.splitlines()[-1],
        "Expected the invalid filter to be identified by the parser",
    )
