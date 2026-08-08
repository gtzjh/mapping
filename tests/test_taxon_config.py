from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TAXON_CONFIG_PATH = PROJECT_ROOT / "model0" / "taxon_config.py"

spec = importlib.util.spec_from_file_location(
    "taxon_config_under_test", TAXON_CONFIG_PATH
)
assert spec is not None
assert spec.loader is not None
taxon_config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(taxon_config)


def _write_yaml(config_path: Path, config: object) -> Path:
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return config_path


def test_load_target_taxon_reads_grouped_species_in_order(tmp_path: Path) -> None:
    config_path = _write_yaml(
        tmp_path / "target_taxon.yaml",
        {
            "target_species": {
                "tree": ["Quercus robur", "Fagus sylvatica"],
                "shrub": ["Rosa canina"],
                "herb": ["Trifolium pratense"],
            }
        },
    )

    result = taxon_config.load_target_taxon("species", config_path)

    assert list(result) == ["tree", "shrub", "herb"]
    assert result == {
        "tree": ("Quercus robur", "Fagus sylvatica"),
        "shrub": ("Rosa canina",),
        "herb": ("Trifolium pratense",),
    }


def test_load_target_taxon_reads_grouped_genus_in_order(tmp_path: Path) -> None:
    config_path = _write_yaml(
        tmp_path / "target_taxon.yaml",
        {
            "target_genus": {
                "tree": ["Acer", "Quercus"],
                "shrub": ["Sambucus"],
                "herb": ["Urtica"],
            }
        },
    )

    result = taxon_config.load_target_taxon("genus", config_path)

    assert list(result) == ["tree", "shrub", "herb"]
    assert result == {
        "tree": ("Acer", "Quercus"),
        "shrub": ("Sambucus",),
        "herb": ("Urtica",),
    }


def test_load_target_taxon_reads_default_grouped_species_config() -> None:
    result = taxon_config.load_target_taxon("species")

    assert list(result) == ["tree", "shrub", "herb"]
    assert result["tree"][:2] == ("Alnus glutinosa", "Artemisia tridentata")
    assert result["shrub"][:1] == ("Artemisia californica",)
    assert result["herb"][:1] == ("Amaranthus retroflexus",)


def test_load_target_taxon_reads_default_grouped_genus_config() -> None:
    result = taxon_config.load_target_taxon("genus")

    assert list(result) == ["tree", "shrub", "herb"]
    assert result["tree"][:2] == ("Alnus", "Quercus")
    assert result["shrub"] == ()
    assert result["herb"][:1] == ("Artemisia",)


@pytest.mark.parametrize("taxon_level", ["species", "genus"])
def test_load_target_taxon_normalizes_empty_lifeform_to_tuple(
    tmp_path: Path,
    taxon_level: str,
) -> None:
    config_path = _write_yaml(
        tmp_path / "target_taxon.yaml",
        {f"target_{taxon_level}": {"tree": ["Acer"], "shrub": None}},
    )

    assert taxon_config.load_target_taxon(taxon_level, config_path) == {
        "tree": ("Acer",),
        "shrub": (),
    }


@pytest.mark.parametrize(
    ("taxon_level", "config", "message"),
    [
        ("species", ["not", "a", "mapping"], r"Target taxon config must be a mapping:"),
        (
            "species",
            {"target_species": ["Quercus robur"]},
            r"target_species .* must be a mapping",
        ),
        (
            "genus",
            {"target_genus": ["Quercus"]},
            r"target_genus .* must be a mapping",
        ),
        ("species", {1: ["Quercus robur"]}, r"target_species .* must be a mapping"),
        (
            "species",
            {"target_species": {1: ["Quercus robur"]}},
            r"Lifeform keys in .* must be strings\.",
        ),
        (
            "genus",
            {"target_genus": {"tree": "Quercus"}},
            r"target_genus\[tree\] .* must be a list of strings\.",
        ),
        (
            "species",
            {"target_species": {"tree": ["Quercus robur", 42]}},
            r"target_species\[tree\] .* must be a list of strings\.",
        ),
    ],
)
def test_load_target_taxon_rejects_invalid_config(
    tmp_path: Path,
    taxon_level: str,
    config: object,
    message: str,
) -> None:
    config_path = _write_yaml(tmp_path / "target_taxon.yaml", config)

    with pytest.raises(ValueError, match=message):
        taxon_config.load_target_taxon(taxon_level, config_path)
