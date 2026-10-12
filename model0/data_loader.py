"""组装 model0 二分类或多分类空间隔离数据集：

1. 接收已由 ``data_clean.data_clean`` 完成全局清理和下采样的数据框
2. 根据训练模式生成标签列：
   - species：目标物种→种名，其余→background
   - genus：目标属→属名，其余→background
   - family：目标科→科名，其余→background
   - 多分类：未指定目标时直接使用选定分类层级的值；指定目标时目标各自一类，其余→background
3. 二分类依次划分训练/测试和训练/验证，多分类只划分一次训练/测试
4. 多分类训练集固定生成空间 fold，并同步删除只覆盖 0 或 1 个训练 fold 的类别
5. 可选输出训练集空间分组列，供 AutoGluon 分组 bagging 使用
6. 二分类返回 train/val/test，多分类返回 train/test
"""

from __future__ import annotations

import logging
from typing import Literal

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
DEFAULT_MULTICLASS_TRAIN_FOLD_COUNT = 10  # 多分类训练集空间 fold 数量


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
    missing_index = train_df.index.difference(fold_assignment.index)
    if not missing_index.empty:
        raise ValueError("Spatial fold assignment is missing rows from training data.")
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
) -> tuple[dict[str, pd.DataFrame], pd.Series | None]:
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
    if train_group_col is not None:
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

    loaded_dataset: dict[str, pd.DataFrame] = {
        "train": train_df.loc[:, train_output_columns],
        "val": val_df.loc[:, [*FEATURE_COLUMNS, LABEL_COLUMN]],
        "test": test_df.loc[:, [*FEATURE_COLUMNS, LABEL_COLUMN]],
    }
    return loaded_dataset, fold_assignment


def _create_multiclass_labels(
    dataset: pd.DataFrame,
    target_level: TargetLevel,
    target_taxa: list[str] | tuple[str, ...] | None,
) -> pd.DataFrame:
    """Label per taxon, or targets plus ``background`` when targets are given.

    ``None`` delegates to ``create_multiclass_y_label``; otherwise delegates to
    ``create_y_label`` with ``target_taxa``.
    """
    if target_taxa is None:
        return create_multiclass_y_label(dataset, target_level)
    return create_y_label(dataset, target_level, target_taxa)


def _validate_multiclass_labels(
    dataset: pd.DataFrame, *, allow_background: bool = False
) -> pd.Index:
    """Validate multiclass labels; ``background`` is rejected unless allowed."""
    labels = dataset[LABEL_COLUMN]
    if labels.isna().any():
        raise ValueError("Multiclass labels must not contain missing values.")
    blank_mask = labels.map(lambda value: isinstance(value, str) and not value.strip())
    if blank_mask.any():
        raise ValueError("Multiclass labels must not contain blank values.")
    if not allow_background and labels.eq(BACKGROUND_LABEL).any():
        raise ValueError(f"Multiclass labels must not contain {BACKGROUND_LABEL!r}.")

    classes = pd.Index(labels.unique())
    if len(classes) < 2:
        raise ValueError("Multiclass data must contain at least two classes.")
    return classes


def _filter_multiclass_splits(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    fold_assignment: pd.Series,
    *,
    input_classes: pd.Index,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Filter 0/1-fold classes from both splits using training coverage only."""
    if not fold_assignment.index.is_unique:
        raise ValueError("Multiclass fold assignment index must be unique.")
    split_train_df = train_df
    train_df = train_df.loc[fold_assignment.index].copy()
    fold_counts = (
        train_df.assign(_fold=fold_assignment)
        .groupby(LABEL_COLUMN)["_fold"]
        .nunique()
        .reindex(input_classes, fill_value=0)
    )
    removed = fold_counts[fold_counts <= 1]
    retained_classes = fold_counts.index[fold_counts >= 2]

    if not removed.empty:
        details = []
        for label in sorted(removed.index, key=str):
            details.append(
                f"{label!r} (folds={int(removed[label])}, "
                f"train_rows={int(split_train_df[LABEL_COLUMN].eq(label).sum())}, "
                f"test_rows={int(test_df[LABEL_COLUMN].eq(label).sum())})"
            )
        logger.warning(
            "Removed multiclass labels with fewer than two training folds: %s.",
            "; ".join(details),
        )

    train_df = train_df.loc[train_df[LABEL_COLUMN].isin(retained_classes)].copy()
    test_df = test_df.loc[test_df[LABEL_COLUMN].isin(retained_classes)].copy()
    fold_assignment = fold_assignment.loc[train_df.index]
    return train_df, test_df, fold_assignment


def _validate_multiclass_splits(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    fold_assignment: pd.Series,
    *,
    train_fold_count: int,
) -> None:
    """Enforce the final multiclass train/test and fold contract."""
    if train_df.empty:
        raise ValueError(
            "Multiclass training data must not be empty after fold-coverage filtering."
        )
    if test_df.empty:
        raise ValueError(
            "Multiclass test data must not be empty after fold-coverage filtering."
        )
    train_classes = pd.Index(train_df[LABEL_COLUMN].unique())
    if len(train_classes) < 2:
        raise ValueError(
            "Multiclass training data must retain at least two classes after "
            "fold-coverage filtering."
        )
    unseen_test_classes = pd.Index(test_df[LABEL_COLUMN].unique()).difference(
        train_classes
    )
    if not unseen_test_classes.empty:
        raise ValueError(
            "Multiclass test labels must be a subset of training labels; found "
            f"{sorted(unseen_test_classes, key=str)}."
        )
    if not train_df.index.equals(fold_assignment.index):
        raise ValueError(
            "Multiclass training rows and fold assignment must have identical "
            "aligned indices."
        )

    fold_counts = (
        train_df.assign(_fold=fold_assignment)
        .groupby(LABEL_COLUMN)["_fold"]
        .nunique()
        .reindex(train_classes, fill_value=0)
    )
    insufficient = fold_counts[fold_counts < 2]
    if not insufficient.empty:
        details = ", ".join(
            f"{label!r}: {int(count)}" for label, count in insufficient.items()
        )
        raise ValueError(
            "Each retained multiclass label must occur in at least two training "
            f"folds; found {details}."
        )
    actual_fold_count = fold_assignment.nunique()
    if actual_fold_count != train_fold_count:
        raise ValueError(
            "Multiclass training data must retain exactly "
            f"{train_fold_count} nonempty folds after class filtering; found "
            f"{actual_fold_count}."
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
) -> dict[str, pd.DataFrame]:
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
        包含训练集、验证集和测试集数据框的字典。``train`` 为训练集；
        ``val`` 为阈值校准用验证集；``test`` 为完整 held-out 测试集。
        训练集保留特征列、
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
    spatial_grid_size: float = DEFAULT_SPATIAL_GRID_SIZE,
    spatial_crs: int = DEFAULT_SPATIAL_CRS,
    spatial_buffer_distance: float = DEFAULT_SPATIAL_BUFFER_DISTANCE,
    test_size: float = DEFAULT_TEST_SIZE,
    train_fold_count: int = DEFAULT_MULTICLASS_TRAIN_FOLD_COUNT,
    train_group_col: str | None = None,
    random_state: int = 42,
    target_taxa: list[str] | tuple[str, ...] | None = None,
) -> dict[str, pd.DataFrame]:
    """Build one spatially isolated multiclass train/test split.

    Without ``target_taxa``, labels are copied directly from ``target_level``.
    With ``target_taxa``, each target taxon keeps its own label and all other rows
    become ``background``. Training folds are always assigned once. Classes
    occurring in fewer than two training folds are removed from both splits based only on training-fold coverage; folds are not reassigned
    after filtering.

    Args:
        dataset: Cleaned feature data whose selected taxonomic column supplies labels.
        target_level: Label granularity: ``species``, ``genus``, or ``family``.
        spatial_grid_size: Projected spatial grid edge length in metres.
        spatial_crs: Projected CRS used for splitting and fold assignment.
        spatial_buffer_distance: Buffer excluded around held-out test grids in metres.
        test_size: Held-out test fraction or spatial-grid count.
        train_fold_count: Required number of nonempty training folds, default 10.
        train_group_col: Optional output column containing training fold identifiers.
        random_state: Random seed passed to splitting and fold assignment.
        target_taxa: Optional target taxa at ``target_level``; non-target rows are
            merged into ``background``. ``None`` keeps one class per taxon.

    Returns:
        A ``train``/``test`` mapping. Both contain features and ``label``; ``train``
        also contains ``train_group_col`` when requested.

    Raises:
        ValueError: If final splits, classes, alignment, or fold coverage violate
            the multiclass contract.
    """
    dataset = _create_multiclass_labels(dataset, target_level, target_taxa)
    input_classes = _validate_multiclass_labels(
        dataset, allow_background=target_taxa is not None
    )
    splitter = _build_spatial_splitter(
        spatial_grid_size=spatial_grid_size,
        spatial_crs=spatial_crs,
    )
    train_df, test_df = splitter.split(
        dataset,
        lon_col=LONGITUDE_COLUMN,
        lat_col=LATITUDE_COLUMN,
        test_size=test_size,
        label_col=LABEL_COLUMN,
        random_state=random_state,
        buffer_distance=spatial_buffer_distance,
    )
    if train_df.empty:
        raise ValueError("Multiclass training data must not be empty after splitting.")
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
    train_df, test_df, fold_assignment = _filter_multiclass_splits(
        train_df,
        test_df,
        fold_assignment,
        input_classes=input_classes,
    )
    _validate_multiclass_splits(
        train_df,
        test_df,
        fold_assignment,
        train_fold_count=train_fold_count,
    )

    train_output_columns = [*FEATURE_COLUMNS, LABEL_COLUMN]
    if train_group_col is not None:
        train_df.loc[:, train_group_col] = fold_assignment.astype("int64")
        train_output_columns.append(train_group_col)

    logger.info("Training set:")
    log_description(dataset=train_df)
    logger.info("Test set:")
    log_description(dataset=test_df)
    return {
        "train": train_df.loc[:, train_output_columns],
        "test": test_df.loc[:, [*FEATURE_COLUMNS, LABEL_COLUMN]],
    }
