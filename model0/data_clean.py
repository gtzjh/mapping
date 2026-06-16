"""model0 全局数据清理与负样本下采样。

本模块负责在单个目标分类器的数据划分前完成全局预处理：读取 parquet、
按年份/大洲/经纬度筛选、基于 YAML 目标池创建临时标签，并按完整目标池
统一下采样负样本。返回数据不包含临时 ``label`` 列，后续每个 taxon 的
训练标签由 ``data_loader`` 单独生成。
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd

from utils import Sampler


TargetLevel = Literal["species", "genus", "family"]

# 输入列
INDEX_COLUMN = "id"
YEAR_COLUMN = "year"
CONTINENT_COLUMN = "continent"
SPECIES_COLUMN = "species"
GENUS_COLUMN = "genus"
FAMILY_COLUMN = "family"
LABEL_COLUMN = "label"
LATITUDE_COLUMN = "decimalLatitude"
LONGITUDE_COLUMN = "decimalLongitude"
URBAN_COLUMN = "URBAN"
FEATURE_COLUMNS = tuple(f"A{i:02d}" for i in range(64))

# 目标分类级别
TARGET_LEVEL_SPECIES = SPECIES_COLUMN
TARGET_LEVEL_GENUS = GENUS_COLUMN
TARGET_LEVEL_FAMILY = FAMILY_COLUMN

# 负样本统一标签
BACKGROUND_LABEL = "background"


def read_parquet_files(dataset_path: Path | str) -> pd.DataFrame:
    """从 parquet 文件或目录读取 model0 清理阶段需要的字段。"""

    required_input_columns = (
        INDEX_COLUMN,
        YEAR_COLUMN,
        CONTINENT_COLUMN,
        URBAN_COLUMN,
        LATITUDE_COLUMN,
        LONGITUDE_COLUMN,
        FAMILY_COLUMN,
        GENUS_COLUMN,
        SPECIES_COLUMN,
        *FEATURE_COLUMNS,
    )

    df = pd.read_parquet(dataset_path, columns=list(required_input_columns))
    df.set_index(INDEX_COLUMN, inplace=True)
    return df


def filters(
    dataset: pd.DataFrame,
    *,
    year: list[int] | tuple[int, ...] | None,
    continent: str | list[str] | tuple[str, ...] | set[str] | None,
    bounding_box: dict[str, float | None] | None = None,
) -> pd.DataFrame:
    """应用年份、大洲和经纬度范围过滤条件。"""

    filtered = dataset

    if year is not None:
        year_values = pd.to_numeric(filtered[YEAR_COLUMN], errors="coerce")
        filtered = filtered.loc[year_values.isin(year)]

    if continent is not None:
        continent_values = (continent,) if isinstance(continent, str) else continent
        filtered = filtered.loc[filtered[CONTINENT_COLUMN].isin(continent_values)]

    if bounding_box:
        if (lat_min := bounding_box.get("lat_min")) is not None:
            filtered = filtered.loc[filtered[LATITUDE_COLUMN] >= lat_min]
        if (lat_max := bounding_box.get("lat_max")) is not None:
            filtered = filtered.loc[filtered[LATITUDE_COLUMN] <= lat_max]
        if (lon_min := bounding_box.get("lon_min")) is not None:
            filtered = filtered.loc[filtered[LONGITUDE_COLUMN] >= lon_min]
        if (lon_max := bounding_box.get("lon_max")) is not None:
            filtered = filtered.loc[filtered[LONGITUDE_COLUMN] <= lon_max]

    return filtered


def create_y_label(
    dataset: pd.DataFrame,
    target_level: TargetLevel,
    target_taxon: str | list[str] | tuple[str, ...],
    *,
    family_col: str = FAMILY_COLUMN,
    genus_col: str = GENUS_COLUMN,
    species_col: str = SPECIES_COLUMN,
    label_col: str = LABEL_COLUMN,
    background_label: str = BACKGROUND_LABEL,
) -> pd.DataFrame:
    """生成临时 ``label`` 列，用于识别全局目标池和背景样本。"""

    target_taxa = (target_taxon,) if isinstance(target_taxon, str) else target_taxon

    level_col = {
        TARGET_LEVEL_SPECIES: species_col,
        TARGET_LEVEL_GENUS: genus_col,
        TARGET_LEVEL_FAMILY: family_col,
    }[target_level]

    output = dataset.copy()
    output.loc[:, label_col] = background_label

    target_mask = output[level_col].isin(target_taxa)
    output.loc[target_mask, label_col] = output.loc[target_mask, level_col]

    return output


def sparse_by_stratified_target(
    dataset: pd.DataFrame,
    *,
    label_col: str,
    target_taxon: str | list[str] | tuple[str, ...],
    family_col: str,
    stratified_col: str,
    negative_sample_ratio: int = 10,
    exclude_target_family: bool = True,
    random_state: int = 0,
) -> pd.DataFrame:
    """按目标样本倍数对负样本进行分层下采样。"""

    target_taxa = (target_taxon,) if isinstance(target_taxon, str) else target_taxon

    target_mask = dataset[label_col].isin(target_taxa)

    target_records = dataset.loc[target_mask]
    negative_records = dataset.loc[~target_mask]
    sample_target = len(target_records) * negative_sample_ratio

    preserved_negatives = negative_records.iloc[0:0].copy()
    sampling_candidates = negative_records

    if exclude_target_family:
        target_families = pd.Index(target_records[family_col].dropna().unique())

        same_family_mask = negative_records[family_col].isin(target_families)
        preserved_negatives = negative_records.loc[same_family_mask]
        sampling_candidates = negative_records.loc[~same_family_mask]

    sampled_negatives = Sampler(
        dataset=sampling_candidates,
        random_state=random_state,
    ).stratified_subsample(
        target_num=sample_target,
        stratified_col=stratified_col,
    )

    return (
        pd.concat([target_records, preserved_negatives, sampled_negatives])
        .sort_index()
        .copy()
    )


def data_clean(
    dataset_path: Path | str,
    year: list[int] | tuple[int, ...] | None = None,
    continent: str | list[str] | tuple[str, ...] | set[str] | None = None,
    bounding_box: dict[str, float | None] | None = None,
    *,
    target_level: TargetLevel,
    target_taxon: str | list[str] | tuple[str, ...],
    negative_sample_ratio: int = 10,
    negative_stratified_col: str = SPECIES_COLUMN,
    random_state: int = 0,
) -> pd.DataFrame:
    """读取并清理 model0 全局数据，返回无 ``label`` 列的下采样数据。

    ``random_state`` 仅在显式传入时控制全局负样本下采样；默认值为 0，
    因此 ``main.pipeline()`` 使用默认值即可保持固定、可复现的清理结果。
    """

    dataset = read_parquet_files(dataset_path)
    dataset = filters(
        dataset,
        year=year,
        continent=continent,
        bounding_box=bounding_box,
    )
    dataset = create_y_label(
        dataset,
        target_level,
        target_taxon,
    )
    sampled_dataset = sparse_by_stratified_target(
        dataset,
        label_col=LABEL_COLUMN,
        target_taxon=target_taxon,
        family_col=FAMILY_COLUMN,
        stratified_col=negative_stratified_col,
        negative_sample_ratio=negative_sample_ratio,
        random_state=random_state,
    )

    return sampled_dataset.drop(columns=[LABEL_COLUMN])
