"""从 YAML 读取 model0 目标与剔除的 species / genus 清单。"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml  # type: ignore[import-untyped]


_DEFAULT_CONFIG_PATH = Path(__file__).with_name("target_taxon.yaml")
_DEFAULT_EXCLUDE_CONFIG_PATH = Path(__file__).with_name("exclude_taxon.yaml")

TargetLevel = Literal["species", "genus"]


def load_target_taxon(
    taxon_level: TargetLevel,
    config_path: Path = _DEFAULT_CONFIG_PATH,
) -> dict[str, tuple[str, ...]]:
    """从 YAML 读取指定层级按 lifeform 分组的目标分类清单。"""

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(f"Target taxon config must be a mapping: {config_path}")

    value = config.get(taxon_level)
    if not isinstance(value, dict):
        raise ValueError(
            f"{taxon_level} in {config_path} must be a mapping of lifeform names "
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
                f"{taxon_level}[{lifeform}] in {config_path} must be a list of strings."
            )
        taxon_by_lifeform[lifeform] = tuple(taxa)

    return taxon_by_lifeform


def load_exclude_taxon(
    taxon_level: TargetLevel,
    config_path: Path = _DEFAULT_EXCLUDE_CONFIG_PATH,
) -> tuple[str, ...] | None:
    """从 YAML 读取指定层级需要剔除的分类清单；清洗与去重由 Cleaner 负责。"""

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(f"Exclude taxon config must be a mapping: {config_path}")

    taxa = config.get(taxon_level)
    if taxa is None:
        return None
    if not isinstance(taxa, list) or not all(isinstance(item, str) for item in taxa):
        raise ValueError(f"{taxon_level} in {config_path} must be a list of strings.")
    return tuple(taxa)
