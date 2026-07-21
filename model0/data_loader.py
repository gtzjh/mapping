"""组装 model0 二分类或多分类训练集、验证集和测试集：

1. 接收已由 ``data_clean.data_clean`` 完成全局清理和下采样的数据框
2. 根据训练模式生成标签列：
   - species：目标物种→种名，其余→background
   - genus：目标属→属名，其余→background
   - family：目标科→科名，其余→background
   - 多分类：直接使用选定分类层级的值，不创建 background 类
3. 使用 10 km 投影网格和 500 m 缓冲区先划分初始训练/测试集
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
TARGET_LEVEL_GENUS = GENUS_COLUMN  # 与 genus 列同名
TARGET_LEVEL_FAMILY = FAMILY_COLUMN  # 与 family 列同名

# 空间划分默认配置
REGION_PATH = "sync/GISData/Ecoregions2017.shp"  # 国家/地区边界文件路径
REGION_COLUMN = "ECO_NAME"  # 边界文件中的 ISO alpha-2 区域列
DEFAULT_SPATIAL_GRID_SIZE = 10_000  # 投影坐标网格边长，单位：米
DEFAULT_SPATIAL_CRS = 3035  # 空间划分使用的投影 CRS
DEFAULT_SPATIAL_BUFFER_DISTANCE = 500  # 测试/验证缓冲区距离，单位：米
DEFAULT_TEST_SIZE = 0.2  # 初始测试集比例
DEFAULT_VALIDATION_SIZE = 0.25  # 初始训练侧验证集比例
DEFAULT_TRAIN_FOLD_COUNT = 5  # 训练集空间 fold 数量
DEFAULT_MINIMUM_CLASS_GRID_COUNT = 10  # 多分类输入中每类最少空间网格数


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


def create_multiclass_y_label(
    dataset: pd.DataFrame,
    target_level: TargetLevel,
    *,
    family_col: str = FAMILY_COLUMN,
    genus_col: str = GENUS_COLUMN,
    species_col: str = SPECIES_COLUMN,
    label_col: str = LABEL_COLUMN,
) -> pd.DataFrame:
    """Copy the selected taxonomic level directly into the model label column."""
    level_col = {
        TARGET_LEVEL_SPECIES: species_col,
        TARGET_LEVEL_GENUS: genus_col,
        TARGET_LEVEL_FAMILY: family_col,
    }[target_level]

    output = dataset.copy()
    output.loc[:, label_col] = output[level_col]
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


def _build_spatial_splitter(
    *,
    spatial_grid_size: float,
    spatial_crs: int,
) -> SpatialSplitter:
    return SpatialSplitter(
        grid_size=spatial_grid_size,
        crs=spatial_crs,
        region_path=REGION_PATH,
        region_col=REGION_COLUMN,
    )


def _assign_train_folds(
    splitter: SpatialSplitter,
    train_df: pd.DataFrame,
    *,
    train_fold_count: int,
    random_state: int,
) -> pd.Series:
    fold_assignment = splitter.assign_folds(
        train_df,
        lon_col=LONGITUDE_COLUMN,
        lat_col=LATITUDE_COLUMN,
        n_splits=train_fold_count,
        label_col=LABEL_COLUMN,
        random_state=random_state,
    )
    outside_index = fold_assignment.index.difference(train_df.index)
    if not outside_index.empty:
        raise ValueError(
            "Spatial fold assignment index contains rows outside training data."
        )
    if fold_assignment.nunique() != train_fold_count:
        raise ValueError(
            "Spatial fold assignment must contain exactly "
            f"{train_fold_count} unique folds."
        )
    return fold_assignment


def _split_labeled_dataset(
    dataset: pd.DataFrame,
    *,
    splitter: SpatialSplitter,
    spatial_buffer_distance: float,
    test_size: float,
    validation_size: float,
    train_fold_count: int,
    train_group_col: str | None,
    random_state: int,
    always_assign_folds: bool = False,
) -> tuple[LoadedDataset, pd.Series | None]:
    initial_train_df, test_df = splitter.split(
        dataset,
        lon_col=LONGITUDE_COLUMN,
        lat_col=LATITUDE_COLUMN,
        test_size=test_size,
        label_col=LABEL_COLUMN,
        random_state=random_state,
        buffer_distance=spatial_buffer_distance,
    )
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
    fold_assignment = None
    if train_group_col is not None or always_assign_folds:
        if train_group_col is not None and train_group_col in train_df.columns:
            raise ValueError(
                f"Training data already contains group column {train_group_col!r}."
            )
        fold_assignment = _assign_train_folds(
            splitter,
            train_df,
            train_fold_count=train_fold_count,
            random_state=random_state,
        )
        if train_group_col is not None:
            train_df = train_df.loc[fold_assignment.index].copy()
            train_df.loc[:, train_group_col] = fold_assignment.astype("int64")
            train_output_columns.append(train_group_col)

    logger.info("Training set:")
    log_description(dataset=train_df)
    logger.info("Validation set:")
    log_description(dataset=val_df)
    logger.info("Test set:")
    log_description(dataset=test_df)

    loaded_dataset: LoadedDataset = {
        "train": train_df.loc[:, train_output_columns],
        "val": val_df.loc[:, [*FEATURE_COLUMNS, LABEL_COLUMN]],
        "test": {
            "test_full": test_df.loc[:, [*FEATURE_COLUMNS, LABEL_COLUMN]],
        },
    }
    return loaded_dataset, fold_assignment


def _validate_multiclass_labels(dataset: pd.DataFrame) -> pd.Index:
    labels = dataset[LABEL_COLUMN]
    if labels.isna().any():
        raise ValueError("Multiclass labels must not contain missing values.")
    blank_mask = labels.map(lambda value: isinstance(value, str) and not value.strip())
    if blank_mask.any():
        raise ValueError("Multiclass labels must not contain blank values.")
    if labels.eq(BACKGROUND_LABEL).any():
        raise ValueError(f"Multiclass labels must not contain {BACKGROUND_LABEL!r}.")

    classes = pd.Index(labels.unique())
    if len(classes) < 2:
        raise ValueError("Multiclass data must contain at least two classes.")
    return classes


def _validate_minimum_class_grid_count(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("minimum_class_grid_count must be an integer.")
    if value < 1:
        raise ValueError("minimum_class_grid_count must be at least 1.")
    return value


def _validate_input_grid_coverage(
    dataset: pd.DataFrame,
    grid_ids: pd.Series,
    *,
    classes: pd.Index,
    minimum_class_grid_count: int,
) -> None:
    outside_index = grid_ids.index.difference(dataset.index)
    if not outside_index.empty:
        raise ValueError("Spatial grid assignment contains rows outside input data.")

    coverage = (
        dataset.loc[grid_ids.index]
        .assign(**{GRID_ID_COLUMN: grid_ids})
        .groupby(LABEL_COLUMN, dropna=False)[GRID_ID_COLUMN]
        .nunique()
        .reindex(classes, fill_value=0)
    )
    insufficient = coverage[coverage < minimum_class_grid_count]
    if not insufficient.empty:
        details = ", ".join(
            f"{label!r}: {count}" for label, count in insufficient.items()
        )
        raise ValueError(
            "Each multiclass label must occur in at least "
            f"{minimum_class_grid_count} input spatial grids; found {details}."
        )


def _validate_multiclass_splits(
    loaded_dataset: LoadedDataset,
    fold_assignment: pd.Series,
    *,
    input_classes: pd.Index,
) -> None:
    train_df = loaded_dataset["train"]
    train_classes = set(train_df[LABEL_COLUMN].unique())
    missing_from_train = [
        label for label in input_classes if label not in train_classes
    ]
    if missing_from_train:
        raise ValueError(
            "Input classes absent from training data: "
            f"{sorted(missing_from_train, key=str)}."
        )

    for split_name, split_df in (
        ("validation", loaded_dataset["val"]),
        ("test", loaded_dataset["test"]["test_full"]),
    ):
        unseen = set(split_df[LABEL_COLUMN].unique()).difference(train_classes)
        if unseen:
            raise ValueError(
                f"{split_name.capitalize()} labels unseen in training data: "
                f"{sorted(unseen, key=str)}."
            )

    fold_counts = (
        train_df.loc[train_df.index.intersection(fold_assignment.index)]
        .assign(_fold=fold_assignment)
        .groupby(LABEL_COLUMN)["_fold"]
        .nunique()
        .reindex(input_classes, fill_value=0)
    )
    insufficient = fold_counts[fold_counts < 2]
    if not insufficient.empty:
        details = ", ".join(
            f"{label!r}: {count}" for label, count in insufficient.items()
        )
        raise ValueError(
            "Each multiclass label must be present in at least two training folds; "
            f"found {details}."
        )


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
        spatial_buffer_distance: 测试/验证 split 周围排除训练点的缓冲距离，默认 500 米。
        test_size: 初始测试集比例，默认 0.2。
        validation_size: 初始训练侧验证集比例，默认 0.25。
        train_fold_count: 最终训练集空间 fold 数量，默认 5。
        train_group_col: 可选训练集空间分组列名。为 ``None`` 时不生成 fold 分组列。
        random_state: 传给空间切分流程的随机种子，默认为 42。

    Returns:
        包含训练集、验证集和测试集映射的字典。``train`` 为训练集；
        ``val`` 为阈值校准用验证集；``test`` 为测试集字典，包含
        ``test_full`` 完整 held-out 测试集。训练集保留特征列、
        ``label`` 和可选分组列；验证集和测试集仅保留特征列与 ``label``。
    """

    dataset = create_y_label(
        dataset,
        target_level,
        target_taxon,
    )
    splitter = _build_spatial_splitter(
        spatial_grid_size=spatial_grid_size,
        spatial_crs=spatial_crs,
    )
    loaded_dataset, _ = _split_labeled_dataset(
        dataset,
        splitter=splitter,
        spatial_buffer_distance=spatial_buffer_distance,
        test_size=test_size,
        validation_size=validation_size,
        train_fold_count=train_fold_count,
        train_group_col=train_group_col,
        random_state=random_state,
    )
    return loaded_dataset


def load_multiclass_dataset(
    dataset: pd.DataFrame,
    *,
    target_level: TargetLevel,
    minimum_class_grid_count: int = DEFAULT_MINIMUM_CLASS_GRID_COUNT,
    spatial_grid_size: float = DEFAULT_SPATIAL_GRID_SIZE,
    spatial_crs: int = DEFAULT_SPATIAL_CRS,
    spatial_buffer_distance: float = DEFAULT_SPATIAL_BUFFER_DISTANCE,
    test_size: float = DEFAULT_TEST_SIZE,
    validation_size: float = DEFAULT_VALIDATION_SIZE,
    train_fold_count: int = DEFAULT_TRAIN_FOLD_COUNT,
    train_group_col: str | None = None,
    random_state: int = 42,
) -> LoadedDataset:
    """Build spatially isolated multiclass train, validation, and test data.

    Labels are copied directly from ``target_level``. Every input class must have
    at least ``minimum_class_grid_count`` spatial grids, survive in training, and
    occur in at least two generated training folds. Validation and test labels
    must also have been observed in training.
    """
    minimum_class_grid_count = _validate_minimum_class_grid_count(
        minimum_class_grid_count
    )
    dataset = create_multiclass_y_label(dataset, target_level)
    input_classes = _validate_multiclass_labels(dataset)
    splitter = _build_spatial_splitter(
        spatial_grid_size=spatial_grid_size,
        spatial_crs=spatial_crs,
    )
    grid_ids = splitter.assign_grid_ids(
        dataset,
        lon_col=LONGITUDE_COLUMN,
        lat_col=LATITUDE_COLUMN,
    )
    _validate_input_grid_coverage(
        dataset,
        grid_ids,
        classes=input_classes,
        minimum_class_grid_count=minimum_class_grid_count,
    )
    loaded_dataset, fold_assignment = _split_labeled_dataset(
        dataset,
        splitter=splitter,
        spatial_buffer_distance=spatial_buffer_distance,
        test_size=test_size,
        validation_size=validation_size,
        train_fold_count=train_fold_count,
        train_group_col=train_group_col,
        random_state=random_state,
        always_assign_folds=True,
    )
    if fold_assignment is None:
        raise RuntimeError("Multiclass training fold assignment was not generated.")
    _validate_multiclass_splits(
        loaded_dataset,
        fold_assignment,
        input_classes=input_classes,
    )
    return loaded_dataset
