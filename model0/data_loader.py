"""组装 model0 的多分类训练集、验证集和测试集：

1. 读取 GBIF_after_GEE parquet，按年份、大洲和经纬度范围筛选
2. 根据指定的目标级别生成标签列：
   - species：目标物种→种名，其余→background
   - genus：目标属→属名，其余→background
   - family：目标科→科名，其余→background
3. 在完整标注数据集上统一下采样负样本
4. 使用空间隔离策略先划分初始训练/测试集
5. 初始训练集不区分数据来源，再划分训练/验证集
6. 最终输出仅保留特征列（A00-A63）和标签列，顺序为训练、验证、测试
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import pandas as pd

from taxon_config import load_target_taxon
from utils import Sampler, train_test_spatialsplit


TargetLevel = Literal["species", "genus", "family"]

logger = logging.getLogger(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler()],
    )


# 输入列
INDEX_COLUMN = "id"
YEAR_COLUMN = "year"
CONTINENT_COLUMN = "continent"
SPECIES_COLUMN = "species"
GENUS_COLUMN = "genus"
FAMILY_COLUMN = "family"
LABEL_COLUMN = "label"
GRID_ID_COLUMN = "grid_id"
LATITUDE_COLUMN = "decimalLatitude"
LONGITUDE_COLUMN = "decimalLongitude"
URBAN_COLUMN = "URBAN"
FEATURE_COLUMNS = tuple(f"A{i:02d}" for i in range(64))

# 输出列
BASE_OUTPUT_COLUMNS = (
    LATITUDE_COLUMN,
    LONGITUDE_COLUMN,
    *FEATURE_COLUMNS,
    FAMILY_COLUMN,
    GENUS_COLUMN,
    SPECIES_COLUMN,
)
OUTPUT_COLUMNS = (
    *BASE_OUTPUT_COLUMNS,
    LABEL_COLUMN,
)

# 目标分类级别
TARGET_LEVEL_SPECIES = SPECIES_COLUMN  # 与 species 列同名
TARGET_LEVEL_GENUS = GENUS_COLUMN      # 与 genus 列同名
TARGET_LEVEL_FAMILY = FAMILY_COLUMN    # 与 family 列同名

# 负样本统一标签
BACKGROUND_LABEL = "background"


def read_parquet_files(dataset_path: Path) -> pd.DataFrame:
    """从目录读取全部 parquet 文件，仅保留必要字段。"""

    # 需要的字符串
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
    """应用年份、大洲和经纬度范围过滤条件。

    bounding_box 可包含以下可选键：``lon_min``、``lon_max``、``lat_min``、``lat_max``。
    缺失的键视为不限制该方向的范围。
    """

    filtered = dataset

    # year 可能来自不同 parquet schema，先转为数值再比较。
    if year is not None:
        year_values = pd.to_numeric(filtered[YEAR_COLUMN], errors="coerce")
        filtered = filtered.loc[year_values.isin(year)]

    # 按大洲筛选
    if continent is not None:
        continent_values = (continent,) if isinstance(continent, str) else continent
        filtered = filtered.loc[filtered[CONTINENT_COLUMN].isin(continent_values)]

    # 按经纬度范围筛选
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
    """生成 `label` 列，作为训练时使用的因变量。

    三种模式的标签构成（非目标行统一标记为 ``background``）：

    * ``species``：目标物种 → species 名；其余 → ``background``。
    * ``genus``：目标属 → genus 名；其余 → ``background``。
    * ``family``：目标科 → family 名；其余 → ``background``。

    Args:
        dataset: 已筛选完成的原始特征数据。
        target_level: 标签粒度，``'species'``、``'genus'`` 或 ``'family'``。
        target_taxon: 目标分类名称，支持单个字符串、字符串列表或字符串元组。
        family_col: 科名列名。
        genus_col: 属名列名。
        species_col: 种名列名。
        label_col: 输出标签列名。
        background_label: 背景类的标签字符串。

    Returns:
        增加了 ``label`` 列且只保留训练所需列的数据框。
    """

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

def sparse_negatives_by_grid(
    dataset: pd.DataFrame,
    *,
    label_col: str,
    target_taxon: tuple[str, ...],
    group_id_col: str,
    keep_records_per_group: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """对数据集负样本按空间网格进行稀疏化。

    以 label_col 中是否属于 target_taxon 区分正负样本，正样本全部保留，
    负样本按 group_id_col 分组并限制每组最多保留 keep_records_per_group 条。

    Args:
        dataset: 已含 label_col 的数据框。
        label_col: 标签列名。
        target_taxon: 目标分类名称，用于从 label_col 中识别正样本记录。
        group_id_col: 对负样本进行网格稀疏化时依据的分组列。
        keep_records_per_group: 每个空间网格最多保留的负样本记录数。
        random_state: 传给 Sampler.sparse_by_group 的随机种子，默认为 42。

    Returns:
        稀疏化后的数据框，索引与原始输入保持一致。
    """

    target_mask = dataset[label_col].isin(target_taxon)
    target_records = dataset.loc[target_mask]
    negative_records = dataset.loc[~target_mask]

    # 正样本全部保留，只限制每个网格中的负样本数量。
    sampled_negatives = Sampler(
        dataset=negative_records,
        random_state=random_state,
    ).sparse_by_group(
        keep_records=keep_records_per_group,
        group_id_col=group_id_col,
    )

    return pd.concat([target_records, sampled_negatives]).sort_index().copy()


def sparse_by_stratified_target(
    dataset: pd.DataFrame,
    *,
    label_col: str,
    target_taxon: str | list[str] | tuple[str, ...],
    family_col: str,
    stratified_col: str,
    negative_sample_ratio: int = 10,
    exclude_target_family: bool = True,
    random_state: int = 42,
) -> pd.DataFrame:
    """按目标样本倍数对负样本进行分层下采样。

    目标样本全部保留。默认情况下，与目标样本同科的非目标负样本也全部保留，
    只有非同科负样本会按 stratified_col 调用 Sampler.stratified_subsample()
    下采样。若 exclude_target_family 为 False，则所有非目标负样本都会进入
    分层下采样。

    Args:
        dataset: 已含标签列、科名列和分层列的数据框。
        label_col: 标签列名，用于识别目标样本。
        target_taxon: 目标分类名称，用于从 label_col 中识别目标样本。
        family_col: 科名列名，用于推断目标科并保留同科非目标样本。
        stratified_col: 传给 Sampler.stratified_subsample 的分层列名。
        negative_sample_ratio: 负样本采样目标倍数。
        exclude_target_family: 是否从采样候选中排除并完整保留同科非目标样本。
        random_state: 传给 Sampler.stratified_subsample 的随机种子。

    Returns:
        目标样本、可完整保留的负样本和分层下采样负样本合并后的数据框副本。

    """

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


def log_description(
    dataset: pd.DataFrame,
) -> None:
    """打印最终标签记录数。"""
    species_counts = (
        dataset[LABEL_COLUMN]
        .value_counts(dropna=False)
        .rename_axis(LABEL_COLUMN)
        .reset_index(name="records")
    )
    logger.info(f"\n{species_counts.to_string(index=False)}")


def load_dataset(
    dataset_path: Path | str,
    year: list[int] | tuple[int, ...] | None = None,
    continent: str | list[str] | tuple[str, ...] | set[str] | None = None,
    bounding_box: dict[str, float | None] | None = None,
    *,
    target_level: TargetLevel,
    target_taxon: str | list[str] | tuple[str, ...],
    # negative_keep_records_per_grid: int = 100,
    negative_sample_ratio: int = 10,
    negative_stratified_col: str = SPECIES_COLUMN,
    grid_step: float = 0.1,
    random_state: int = 42,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """加载并组装 model0 训练数据。

    Args:
        dataset_path: parquet 数据目录或文件路径，支持 ``Path`` 或字符串。
        year: 可选年份筛选，支持整数列表、整数元组或 ``None``。
        continent: 可选大洲筛选，支持字符串、字符串列表、字符串元组、字符串集合或
            ``None``。
        bounding_box: 可选经纬度范围筛选，支持包含 ``lon_min``、``lon_max``、
            ``lat_min``、``lat_max`` 的字典或 ``None``。
        target_level: 标签粒度，必须显式指定为 ``species``、``genus`` 或 ``family``。
        target_taxon: 目标学名，支持单个字符串、字符串列表或字符串元组。
        negative_keep_records_per_grid: 保留给稀疏化逻辑的每网格负样本上限，
            当前 load_dataset 主流程不启用该参数。
        negative_sample_ratio: 完整标注数据集中非同科负样本的采样倍数，目标数量为
            目标样本数乘以该正整数，默认为 10。
        negative_stratified_col: 完整标注数据集负样本分层下采样使用的列名，默认按物种列分层。
        grid_step: 空间划分时使用的方形经纬度网格边长，默认为 0.1 度。
        random_state: 传给空间切分和负样本下采样流程的随机种子，默认为 42。

    Returns:
        训练集、验证集和测试集，均仅保留特征列与 ``label`` 列。
    """

    # 读取 parquet 数据。
    dataset = read_parquet_files(dataset_path)

    # 年份、大洲、经纬度筛选
    dataset = filters(
        dataset,
        year=year,
        continent=continent,
        bounding_box=bounding_box,
    )

    # 构建标签
    dataset = create_y_label(
        dataset,
        target_level,
        target_taxon,
    )

    # 完整数据先进行目标倍数分层负样本下采样，再划分训练、验证和测试集。
    dataset = sparse_by_stratified_target(
        dataset,
        label_col=LABEL_COLUMN,
        target_taxon=target_taxon,
        family_col=FAMILY_COLUMN,
        stratified_col=negative_stratified_col,
        negative_sample_ratio=negative_sample_ratio,
        random_state=random_state,
    )

    # 划分空间上隔离的初始训练和测试集
    train_df, test_df = train_test_spatialsplit(
        df=dataset,
        lon_col=LONGITUDE_COLUMN,
        lat_col=LATITUDE_COLUMN,
        region_path="data/GISData/regions/ISO3166A2_4326.shp",
        region_col="ISO_A2_EH",
        lon_step=grid_step,
        lat_step=grid_step,
        test_size=0.2,
        label_col=LABEL_COLUMN,
        keep_grid_id=True,
        random_state=random_state,
    )

    # 在初始训练集的基础上，划分空间上隔离的训练和验证集，不按数据来源过滤。
    train_df, val_df = train_test_spatialsplit(
        df=train_df,
        lon_col=LONGITUDE_COLUMN,
        lat_col=LATITUDE_COLUMN,
        region_path="data/GISData/regions/ISO3166A2_4326.shp",
        region_col="ISO_A2_EH",
        lon_step=grid_step,
        lat_step=grid_step,
        test_size=0.25,
        label_col=LABEL_COLUMN,
        random_state=random_state,
    )

    # 描述性统计
    logger.info("Training set:")
    log_description(dataset=train_df)

    logger.info("Validation set:")
    log_description(dataset=val_df)

    logger.info("Test set:")
    log_description(dataset=test_df)

    # 只保留 FEATURE_COLUMNS + LABEL_COLUMN
    return (
        train_df.loc[:, [*FEATURE_COLUMNS, LABEL_COLUMN]],
        val_df.sort_index().loc[:, [*FEATURE_COLUMNS, LABEL_COLUMN]],
        test_df.sort_index().loc[:, [*FEATURE_COLUMNS, LABEL_COLUMN]],
    )


if __name__ == "__main__":
    _BOUNDING_BOX: dict[str, float | None] = {
        "lon_min": -10.000,
        "lon_max": 50.000,
        "lat_min": 35.0000,
        "lat_max": 70.000,
    }
    # 网格步长
    _GRID_STEP = 0.1
    # 随机种子
    _RANDOM_STATE = 42

    _level: TargetLevel = "species"
    taxon_tuple = load_target_taxon(_level)

    load_dataset(
        "data/GBIF_after_GEE/global_2024.parquet",
        year=(2024,),
        continent=("Europe"),
        bounding_box=_BOUNDING_BOX,
        target_level=_level,
        target_taxon=taxon_tuple,
        grid_step=_GRID_STEP,
        random_state=_RANDOM_STATE,
    )
