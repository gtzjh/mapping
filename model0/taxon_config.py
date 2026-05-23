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
