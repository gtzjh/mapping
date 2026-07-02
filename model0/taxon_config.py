"""从 target_taxon.yaml 读取目标分类清单。"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml  # type: ignore[import-untyped]


_DEFAULT_CONFIG_PATH = Path(__file__).with_name("target_taxon.yaml")

_TAXON_LEVEL_KEYS: dict[str, str] = {
    "family": "target_family",
    "genus": "target_genus",
    "species": "target_species",
}


def load_target_taxon(
    taxon_level: Literal["species", "genus", "family"],
    config_path: Path = _DEFAULT_CONFIG_PATH,
) -> tuple[str, ...]:
    """从 YAML 读取指定层级（family / genus / species）的目标分类清单。"""

    key = _TAXON_LEVEL_KEYS[taxon_level]
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(f"Target taxon config must be a mapping: {config_path}")

    value = config.get(key)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{key} in {config_path} must be a list of strings.")

    return tuple(value)


def load_target_species_by_lifeform(
    config_path: Path = _DEFAULT_CONFIG_PATH,
) -> dict[str, tuple[str, ...]]:
    """从 YAML 读取按 lifeform 分组的目标物种清单。"""

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(f"Target taxon config must be a mapping: {config_path}")

    value = config.get("target_species")
    if not isinstance(value, dict):
        raise ValueError(
            f"target_species in {config_path} must be a mapping of lifeform names "
            "to lists of strings."
        )

    species_by_lifeform: dict[str, tuple[str, ...]] = {}
    for lifeform, species in value.items():
        if not isinstance(lifeform, str):
            raise ValueError(f"Lifeform keys in {config_path} must be strings.")
        if species is None:
            species_by_lifeform[lifeform] = ()
            continue
        if not isinstance(species, list) or not all(
            isinstance(item, str) for item in species
        ):
            raise ValueError(
                f"target_species[{lifeform}] in {config_path} must be a list of strings."
            )
        species_by_lifeform[lifeform] = tuple(species)

    return species_by_lifeform
