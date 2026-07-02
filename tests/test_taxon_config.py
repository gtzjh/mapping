from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TAXON_CONFIG_PATH = PROJECT_ROOT / "model0" / "taxon_config.py"

spec = importlib.util.spec_from_file_location("taxon_config_under_test", TAXON_CONFIG_PATH)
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


def test_load_target_species_by_lifeform_reads_grouped_species_in_order(
    tmp_path: Path,
) -> None:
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

    result = taxon_config.load_target_species_by_lifeform(config_path)

    assert list(result) == ["tree", "shrub", "herb"]
    assert result == {
        "tree": ("Quercus robur", "Fagus sylvatica"),
        "shrub": ("Rosa canina",),
        "herb": ("Trifolium pratense",),
    }


def test_load_target_species_by_lifeform_reads_default_grouped_config() -> None:
    result = taxon_config.load_target_species_by_lifeform()

    assert result["tree"][:2] == ("Juniperus oxycedrus", "Olea europaea")
    assert result["shrub"] == ()
    assert result["herb"][:1] == ("Parietaria judaica",)


def test_load_target_taxon_reads_flat_family_and_genus_lists(tmp_path: Path) -> None:
    config_path = _write_yaml(
        tmp_path / "target_taxon.yaml",
        {
            "target_family": ["Fagaceae", "Rosaceae"],
            "target_genus": ["Quercus", "Rosa"],
        },
    )

    assert taxon_config.load_target_taxon("family", config_path) == (
        "Fagaceae",
        "Rosaceae",
    )
    assert taxon_config.load_target_taxon("genus", config_path) == ("Quercus", "Rosa")


def test_load_target_taxon_species_rejects_grouped_species_yaml(
    tmp_path: Path,
) -> None:
    config_path = _write_yaml(
        tmp_path / "target_taxon.yaml",
        {"target_species": {"tree": ["Quercus robur"]}},
    )

    with pytest.raises(
        ValueError,
        match=r"target_species .* must be a list of strings\.",
    ):
        taxon_config.load_target_taxon("species", config_path)


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (["not", "a", "mapping"], r"Target taxon config must be a mapping:"),
        ({"target_species": ["Quercus robur"]}, r"target_species .* must be a mapping"),
        ({1: ["Quercus robur"]}, r"target_species .* must be a mapping"),
        (
            {"target_species": {1: ["Quercus robur"]}},
            r"Lifeform keys in .* must be strings\.",
        ),
        (
            {"target_species": {"tree": "Quercus robur"}},
            r"target_species\[tree\] .* must be a list of strings\.",
        ),
        (
            {"target_species": {"tree": ["Quercus robur", 42]}},
            r"target_species\[tree\] .* must be a list of strings\.",
        ),
    ],
)
def test_load_target_species_by_lifeform_rejects_invalid_config(
    tmp_path: Path,
    config: object,
    message: str,
) -> None:
    config_path = _write_yaml(tmp_path / "target_taxon.yaml", config)

    with pytest.raises(ValueError, match=message):
        taxon_config.load_target_species_by_lifeform(config_path)
