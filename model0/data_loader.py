"""组装单个 model0 目标分类器的训练集、验证集和测试集：

1. 接收已由 ``data_clean.data_clean`` 完成全局清理和下采样的数据框
2. 根据当前目标分类单元生成训练标签列：
   - species：目标物种→种名，其余→background
   - genus：目标属→属名，其余→background
   - family：目标科→科名，其余→background
3. 使用 10 km 投影网格和 100 m 缓冲区先划分初始训练/测试集
4. 初始训练集继续按相同空间规则划分训练/验证集
5. 可选生成最终训练集空间分组列，供 AutoGluon 分组 bagging 使用
6. 输出训练集按配置保留特征、标签和可选分组列；验证/测试集仅保留特征和标签
"""

from __future__ import annotations

import logging
from typing import Literal, TypedDict

import pandas as pd

from utils.spatialSplit import SpatialSplitter

logger = logging.getLogger(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler()],
    )


TargetLevel = Literal["species", "genus", "family"]


class TestDatasets(TypedDict):
    test_full: pd.DataFrame
    test_urban: pd.DataFrame


class LoadedDataset(TypedDict):
    train: pd.DataFrame
    val: pd.DataFrame
    test: TestDatasets

# 输入列
SPECIES_COLUMN = "species"
GENUS_COLUMN = "genus"
FAMILY_COLUMN = "family"
LABEL_COLUMN = "label"
LATITUDE_COLUMN = "decimalLatitude"
LONGITUDE_COLUMN = "decimalLongitude"
URBAN_COLUMN = "URBAN"
FEATURE_COLUMNS = tuple(f"A{i:02d}" for i in range(64))

# 负样本统一标签
BACKGROUND_LABEL = "background"

GRID_ID_COLUMN = "grid_id"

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

# 空间划分默认配置
REGION_PATH = "sync/GISData/regions/ISO3166A2_4326.shp"  # 国家/地区边界文件路径
REGION_COLUMN = "ISO_A2_EH"                              # 边界文件中的 ISO alpha-2 区域列
DEFAULT_SPATIAL_GRID_SIZE = 10_000                       # 投影坐标网格边长，单位：米
DEFAULT_SPATIAL_CRS = 3035                               # 空间划分使用的投影 CRS
DEFAULT_SPATIAL_BUFFER_DISTANCE = 100                    # 测试/验证缓冲区距离，单位：米
DEFAULT_TEST_SIZE = 0.2                                  # 初始测试集比例
DEFAULT_VALIDATION_SIZE = 0.125                          # 初始训练侧验证集比例
DEFAULT_TRAIN_FOLD_COUNT = 5                             # 训练集空间 fold 数量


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
    dataset: pd.DataFrame,
    *,
    target_level: TargetLevel,
    target_taxon: str | list[str] | tuple[str, ...],
    spatial_grid_size: float = DEFAULT_SPATIAL_GRID_SIZE,
    spatial_crs: int = DEFAULT_SPATIAL_CRS,
    spatial_buffer_distance: float = DEFAULT_SPATIAL_BUFFER_DISTANCE,
    test_size: float = DEFAULT_TEST_SIZE,
    validation_size: float = DEFAULT_VALIDATION_SIZE,
    train_fold_count: int = DEFAULT_TRAIN_FOLD_COUNT,
    train_group_col: str | None = None,
    random_state: int = 42,
) -> LoadedDataset:
    """组装单个目标分类器的 model0 训练数据。

    Args:
        dataset: 已由 ``data_clean.data_clean`` 完成全局读取、过滤和负样本下采样
            的数据框，不应包含 ``label`` 列。
        target_level: 标签粒度，必须显式指定为 ``species``、``genus`` 或 ``family``。
        target_taxon: 目标学名，支持单个字符串、字符串列表或字符串元组。
        spatial_grid_size: 空间划分时使用的投影网格边长，默认 10,000 米。
        spatial_crs: 空间划分和 fold 分组使用的投影 CRS，默认 EPSG:3035。
        spatial_buffer_distance: 测试/验证 split 周围排除训练点的缓冲距离，默认 100 米。
        test_size: 初始测试集比例，默认 0.2。
        validation_size: 初始训练侧验证集比例，默认 0.125。
        train_fold_count: 最终训练集空间 fold 数量，默认 5。
        train_group_col: 可选训练集空间分组列名。为 ``None`` 时不生成 fold 分组列。
        random_state: 传给空间切分流程的随机种子，默认为 42。

    Returns:
        包含训练集、验证集和测试集映射的字典。``train`` 为训练集；
        ``val`` 为阈值校准用验证集；``test`` 为测试集字典，包含
        ``test_full`` 完整 held-out 测试集和 ``test_urban`` 城市样点
        held-out 测试集。训练集保留特征列、
        ``label`` 和可选分组列；验证集和测试集仅保留特征列与 ``label``。
    """

    # 构建标签
    dataset = create_y_label(
        dataset,
        target_level,
        target_taxon,
    )

    # 构建空间网格
    splitter = SpatialSplitter(
        grid_size=spatial_grid_size,
        crs=spatial_crs,
        region_path=REGION_PATH,
        region_col=REGION_COLUMN,
    )

    # 划分空间上隔离的初始训练和测试集。
    initial_train_df, test_df = splitter.split(
        dataset,
        lon_col=LONGITUDE_COLUMN,
        lat_col=LATITUDE_COLUMN,
        test_size=test_size,
        label_col=LABEL_COLUMN,
        random_state=random_state,
        buffer_distance=spatial_buffer_distance,
    )

    # 在初始训练集的基础上，继续划分空间上隔离的训练和验证集。
    train_df, val_df = splitter.split(
        initial_train_df,
        lon_col=LONGITUDE_COLUMN,
        lat_col=LATITUDE_COLUMN,
        test_size=validation_size,
        label_col=LABEL_COLUMN,
        random_state=random_state,
        buffer_distance=spatial_buffer_distance,
    )

    train_output_columns = [*FEATURE_COLUMNS, LABEL_COLUMN]
    if train_group_col is not None:
        if train_group_col in train_df.columns:
            raise ValueError(
                f"Training data already contains group column {train_group_col!r}."
            )

        fold_assignment = splitter.assign_folds(
            train_df,
            lon_col=LONGITUDE_COLUMN,
            lat_col=LATITUDE_COLUMN,
            n_splits=train_fold_count,
            label_col=LABEL_COLUMN,
            random_state=random_state,
        )
        if not isinstance(fold_assignment, pd.Series):
            raise TypeError("Spatial fold assignment must be a pandas Series.")
        if fold_assignment.name is not None:
            raise ValueError("Spatial fold assignment Series must be unnamed.")
        if not fold_assignment.index.is_unique:
            raise ValueError("Spatial fold assignment index must be unique.")
        if fold_assignment.empty:
            raise ValueError("Spatial fold assignment must not be empty.")
        outside_index = fold_assignment.index.difference(train_df.index)
        if not outside_index.empty:
            raise ValueError(
                "Spatial fold assignment index contains rows outside training data."
            )
        if fold_assignment.isna().any():
            raise ValueError("Spatial fold assignment contains missing values.")
        if fold_assignment.nunique() != train_fold_count:
            raise ValueError(
                "Spatial fold assignment must contain exactly "
                f"{train_fold_count} unique folds."
            )

        train_df = train_df.loc[fold_assignment.index].copy()
        train_df.loc[:, train_group_col] = fold_assignment.astype("int64")
        train_output_columns.append(train_group_col)

    # 描述性统计
    logger.info("Training set:")
    log_description(dataset=train_df)

    logger.info("Validation set:")
    log_description(dataset=val_df)

    logger.info("Test set:")
    log_description(dataset=test_df)

    test_output_columns = [*FEATURE_COLUMNS, LABEL_COLUMN]
    urban_mask = test_df[URBAN_COLUMN]
    if urban_mask.isna().any():
        raise ValueError(f"{URBAN_COLUMN!r} must not contain missing values.")
    if not pd.api.types.is_bool_dtype(urban_mask):
        raise ValueError(f"{URBAN_COLUMN!r} must be boolean.")
    test_urban_df = test_df.loc[urban_mask, :]

    # 只保留 FEATURE_COLUMNS + LABEL_COLUMN
    return {
        "train": train_df.loc[:, train_output_columns],
        "val": val_df.loc[:, [*FEATURE_COLUMNS, LABEL_COLUMN]],
        "test": {
            "test_full": test_df.loc[:, test_output_columns],
            "test_urban": test_urban_df.loc[:, test_output_columns],
        },
    }
