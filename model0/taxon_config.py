"""从 target_taxon.yaml 读取 model0 目标 species / genus 分组清单。"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml  # type: ignore[import-untyped]


_DEFAULT_CONFIG_PATH = Path(__file__).with_name("target_taxon.yaml")

TargetLevel = Literal["species", "genus"]

_TAXON_LEVEL_KEYS: dict[TargetLevel, str] = {
    "genus": "target_genus",
    "species": "target_species",
}


def load_target_taxon(
    taxon_level: TargetLevel,
    config_path: Path = _DEFAULT_CONFIG_PATH,
) -> dict[str, tuple[str, ...]]:
    """从 YAML 读取指定层级按 lifeform 分组的目标分类清单。"""

    key = _TAXON_LEVEL_KEYS[taxon_level]
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(f"Target taxon config must be a mapping: {config_path}")

    value = config.get(key)
    if not isinstance(value, dict):
        raise ValueError(
            f"{key} in {config_path} must be a mapping of lifeform names "
            "to lists of strings."
        )

    taxon_by_lifeform: dict[str, tuple[str, ...]] = {}
    for lifeform, taxa in value.items():
        if not isinstance(lifeform, str):
            raise ValueError(f"Lifeform keys in {config_path} must be strings.")
        if taxa is None:
            taxon_by_lifeform[lifeform] = ()
            continue
        if not isinstance(taxa, list) or not all(isinstance(item, str) for item in taxa):
            raise ValueError(
                f"{key}[{lifeform}] in {config_path} must be a list of strings."
            )
        taxon_by_lifeform[lifeform] = tuple(taxa)

    return taxon_by_lifeform
