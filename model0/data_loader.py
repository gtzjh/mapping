"""Build model0 multiclass datasets with spatial separation.

输入为已清理的数据框，使用 species、genus 或 family 生成标签。
指定目标时，目标各自成类，其余合为 background。
一次调用空间划分函数，取得 train/test 和训练表中的 fold。
按训练 fold 覆盖数，同步删除两侧覆盖不足两个 fold 的类别，
不重新分配 fold。
输出保留 A00–A63 和 label；可选训练分组列为 int64。
保留原始行索引，不修改输入。
"""

from __future__ import annotations

import logging
from typing import Literal

import pandas as pd

from model0.utils.spatialsplit import spatialsplit

logger = logging.getLogger(__name__)

TargetLevel = Literal["species", "genus", "family"]

# 输入和输出列
_SPECIES_COLUMN = "species"
_GENUS_COLUMN = "genus"
_FAMILY_COLUMN = "family"
_LABEL_COLUMN = "label"
_LATITUDE_COLUMN = "decimalLatitude"
_LONGITUDE_COLUMN = "decimalLongitude"
_FEATURE_COLUMNS = tuple(f"A{i:02d}" for i in range(64))
_BACKGROUND_LABEL = "background"  # 指定目标时，合并非目标类别。

# 空间划分默认配置
_REGION_PATH = "sync/GISData/Ecoregions2017_3035.parquet"  # 规范化生态区边界
_REGION_COLUMN = "ECO_NAME"  # 边界文件中的生态区名称列
_DEFAULT_SPATIAL_GRID_SIZE = 10_000  # 投影坐标网格边长，单位：米
_DEFAULT_SPATIAL_CRS = 3035  # 空间划分使用的投影 CRS
_DEFAULT_SPATIAL_BUFFER_DISTANCE = 500  # 所有网格每侧向内退让距离，单位：米
_DEFAULT_TEST_SIZE = 0.2  # 初始测试集比例
_DEFAULT_MULTICLASS_TRAIN_FOLD_COUNT = 10  # 训练集空间 fold 数量


def load(
    dataset: pd.DataFrame,
    *,
    target_level: TargetLevel,
    spatial_grid_size: float = _DEFAULT_SPATIAL_GRID_SIZE,
    spatial_crs: int | str | None = _DEFAULT_SPATIAL_CRS,
    spatial_buffer_distance: float | None = _DEFAULT_SPATIAL_BUFFER_DISTANCE,
    test_size: float = _DEFAULT_TEST_SIZE,
    train_fold_count: int = _DEFAULT_MULTICLASS_TRAIN_FOLD_COUNT,
    train_group_col: str | None = None,
    random_state: int = 42,
    target_taxa: list[str] | tuple[str, ...] | None = None,
) -> dict[str, pd.DataFrame]:
    """Build a spatial train/test split without changing input data.

    Use each taxon as a label when target_taxa is None. Otherwise,
    retain target labels and map other rows to background. Assign folds
    once, then remove classes covering fewer than two training folds
    from both splits. Retain features, labels and source indices in the
    row order returned by fold assignment.

    Args:
        dataset: Cleaned samples with coordinates and A00-A63 features.
        target_level: Taxonomic column used to generate labels.
        spatial_grid_size: Grid side length in projected CRS units.
        spatial_crs: Projected CRS used for spatial splitting.
        spatial_buffer_distance: Inward setback from every grid edge.
            None disables edge filtering.
        test_size: Initial proportion of grids reserved for testing.
        train_fold_count: Number of nonempty training folds.
        train_group_col: Optional output column for training fold IDs.
        random_state: Seed for spatial splitting and fold assignment.
        target_taxa: Labels to retain; other taxa become background.

    Returns:
        Training and test frames; train may include an int64 group.
    """
    dataset, input_classes = _prepare_labels(
        dataset, target_level, target_taxa
    )
    fold_col = "_spatialsplit_fold"
    while fold_col in dataset.columns:
        fold_col = f"_{fold_col}"
    train_df, test_df = spatialsplit(
        dataset,
        lon_col=_LONGITUDE_COLUMN,
        lat_col=_LATITUDE_COLUMN,
        grid_size=spatial_grid_size,
        crs=spatial_crs,
        region_path=_REGION_PATH,
        region_col=_REGION_COLUMN,
        test_size=test_size,
        label_col=_LABEL_COLUMN,
        random_state=random_state,
        buffer_distance=spatial_buffer_distance,
        n_splits=train_fold_count,
        fold_col=fold_col,
    )
    folds = train_df.pop(fold_col).rename(None)
    train_df, test_df, folds = _filter_fold_classes(
        train_df,
        test_df,
        folds,
        input_classes,
        train_fold_count=train_fold_count,
    )
    if train_group_col is not None:
        train_df[train_group_col] = folds.astype("int64")

    _log_class_counts(train_df, test_df)
    return {"train": train_df, "test": test_df}


def _prepare_labels(
    dataset: pd.DataFrame,
    target_level: TargetLevel,
    target_taxa: list[str] | tuple[str, ...] | None,
) -> tuple[pd.DataFrame, pd.Index]:
    """Return labeled data and the original class order."""
    labels = dataset[target_level]
    if target_taxa is not None:
        labels = labels.astype(object).where(
            labels.isin(target_taxa), _BACKGROUND_LABEL
        )
    input_classes = pd.Index(labels.unique())
    if input_classes.hasnans:
        raise ValueError("Multiclass labels must not contain missing values.")
    if any(
        isinstance(label, str) and not label.strip() for label in input_classes
    ):
        raise ValueError("Multiclass labels must not contain blank values.")
    if target_taxa is None and _BACKGROUND_LABEL in input_classes:
        raise ValueError(
            f"Multiclass labels must not contain {_BACKGROUND_LABEL!r}."
        )
    if len(input_classes) < 2:
        raise ValueError("Multiclass data must contain at least two classes.")
    return dataset.assign(**{_LABEL_COLUMN: labels}), input_classes


def _filter_fold_classes(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    folds: pd.Series,
    input_classes: pd.Index,
    *,
    train_fold_count: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Filter classes and return both splits with their folds."""
    if not folds.index.symmetric_difference(train_df.index).empty:
        raise ValueError(
            "Spatial fold assignment must cover exactly the training rows."
        )
    train_df = train_df.loc[folds.index]
    fold_counts = (
        folds.groupby(train_df[_LABEL_COLUMN], observed=True)
        .nunique()
        .reindex(input_classes, fill_value=0)
    )
    removed = fold_counts[fold_counts < 2]
    if not removed.empty:
        logger.warning(
            "Removed multiclass labels with fewer than two "
            "training folds: %s.",
            removed.to_dict(),
        )
    retained_classes = fold_counts.index[fold_counts >= 2]
    if len(retained_classes) < 2:
        raise ValueError(
            "Multiclass training data must retain at least two classes after "
            "fold-coverage filtering."
        )

    output_columns = [*_FEATURE_COLUMNS, _LABEL_COLUMN]
    train_df = train_df.loc[
        train_df[_LABEL_COLUMN].isin(retained_classes), output_columns
    ].copy()
    test_df = test_df.loc[
        test_df[_LABEL_COLUMN].isin(retained_classes), output_columns
    ]
    folds = folds.loc[train_df.index]
    if test_df.empty:
        raise ValueError(
            "Multiclass test data must not be empty after "
            "fold-coverage filtering."
        )
    actual_fold_count = folds.nunique()
    if actual_fold_count != train_fold_count:
        raise ValueError(
            "Multiclass training data must retain exactly "
            f"{train_fold_count} nonempty folds after class filtering; found "
            f"{actual_fold_count}."
        )
    return train_df, test_df, folds


def _log_class_counts(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Log training and test label counts in the original order."""
    for name, frame in (("Training", train_df), ("Test", test_df)):
        logger.info(
            "%s set:\n%s",
            name,
            frame[_LABEL_COLUMN].value_counts().to_string(),
        )
