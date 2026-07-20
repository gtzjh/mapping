from pathlib import Path
import logging
import sys

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datapreparation import step2_2_fetch_allergenic_speciesKey as allergen_step  # noqa: E402


def test_normalize_species_name_resolves_betula_synonym(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(
        allergen_step.species,
        "name_backbone",
        lambda name, kingdom: {
            "usage": {
                "key": 7783329,
                "rank": "SPECIES",
                "taxonomicStatus": "SYNONYM",
                "acceptedUsageKey": 7783328,
            },
            "classification": [
                {"key": "6", "rank": "KINGDOM"},
                {"key": "5331916", "rank": "SPECIES"},
            ],
        },
    )
    monkeypatch.setattr(
        allergen_step.species,
        "name_usage",
        lambda key: {
            "rank": "SPECIES",
            "taxonomicStatus": "ACCEPTED",
            "canonicalName": "Betula pendula",
        },
    )
    caplog.set_level(logging.INFO, logger=allergen_step.logger.name)

    assert (
        allergen_step.normalize_species_name("Betula verrucosa (Betula pendula)")
        == "Betula pendula"
    )
    assert (
        "GBIF normalization succeeded: 'Betula verrucosa (Betula pendula)' -> "
        "'Betula pendula'" in caplog.messages
    )


@pytest.mark.parametrize(
    ("backbone_result", "name_usage_result"),
    [
        (RuntimeError("GBIF unavailable"), None),
        ({"usage": {"speciesKey": 12}}, {"rank": "GENUS"}),
        ({"unexpected": "payload"}, None),
    ],
)
def test_normalize_species_name_falls_back_to_source_value(
    monkeypatch: pytest.MonkeyPatch,
    backbone_result: object,
    name_usage_result: object,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def fake_backbone(name: str, kingdom: str) -> object:
        if isinstance(backbone_result, Exception):
            raise backbone_result
        return backbone_result

    monkeypatch.setattr(allergen_step.species, "name_backbone", fake_backbone)
    monkeypatch.setattr(
        allergen_step.species,
        "name_usage",
        lambda key: name_usage_result,
    )
    caplog.set_level(logging.INFO, logger=allergen_step.logger.name)

    source_name = "Unresolved species"
    assert allergen_step.normalize_species_name(source_name) == source_name
    assert allergen_step.normalize_species_name("") == ""
    assert any(
        message.startswith("GBIF normalization fallback: 'Unresolved species' kept")
        for message in caplog.messages
    )


def test_main_matches_catalog_with_normalized_species_name_once_per_raw_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path = tmp_path / "allergen_data.csv"
    explicit_output_path = tmp_path / "allergen_data_explicit.csv"
    species_key_output_path = tmp_path / "allergen_data_speciesKey.csv"
    catalog_path = tmp_path / "candidate_species.parquet"
    source_name = "Betula verrucosa (Betula pendula)"
    pd.DataFrame(
        [
            {
                "species_name": source_name,
                "route_of_allergen_exposure": "Airway",
                "allergenicity": "Positive IgE response",
            },
            {
                "species_name": source_name,
                "route_of_allergen_exposure": "Airway",
                "allergenicity": "Second positive response",
            },
        ]
    ).to_csv(input_path, index=False)
    catalog_df = pd.DataFrame(
        [
            {
                "family": "Betulaceae",
                "genus": "Betula",
                "speciesKey": 5331916,
                "species": "Betula pendula",
            }
        ]
    )
    normalized_calls: list[str] = []

    def fake_normalize(name: object) -> object:
        normalized_calls.append(str(name))
        return "Betula pendula"

    monkeypatch.setattr(allergen_step, "ALLERGEN_DATA_PATH", input_path)
    monkeypatch.setattr(allergen_step, "EXPLICIT_OUTPUT_PATH", explicit_output_path)
    monkeypatch.setattr(
        allergen_step, "SPECIES_KEY_OUTPUT_PATH", species_key_output_path
    )
    monkeypatch.setattr(allergen_step, "SPECIES_CATALOG_PATH", catalog_path)
    monkeypatch.setattr(allergen_step, "normalize_species_name", fake_normalize)
    monkeypatch.setattr(pd, "read_parquet", lambda path, columns: catalog_df[columns])

    allergen_step.main()

    explicit_df = pd.read_csv(explicit_output_path)
    species_key_df = pd.read_csv(species_key_output_path)
    assert normalized_calls == [source_name]
    assert explicit_df["species_name"].tolist() == [source_name, source_name]
    assert explicit_df["normalized_species_name"].tolist() == [
        "Betula pendula",
        "Betula pendula",
    ]
    assert species_key_df["species"].tolist() == ["Betula pendula"]
