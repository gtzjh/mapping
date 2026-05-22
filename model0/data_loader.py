"""组装 model0 的多分类训练集、验证集和测试集：

1. 读取 GBIF_after_GEE parquet，按年份、大洲和经纬度范围筛选
2. 根据指定的目标级别生成标签列：
   - species：目标物种→种名，其余→background
   - genus：目标属→属名，其余→background
   - family：目标科→科名，其余→background
3. 使用空间隔离策略划分初始训练/测试集，并从初始测试集生成非 iNaturalist、
   iNaturalist 和城市测试集
4. 仅基于初始训练集中的 iNaturalist 数据划分训练/验证集，并对最终各数据集负样本按网格稀疏化
5. 最终输出仅保留特征列（A00-A63）和标签列
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal, cast

import pandas as pd

from taxon_config import load_target_taxon
from utils import Sampler
from utils import train_test_spatialsplit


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
DATASETKEY_COLUMN = "datasetKey"
URBAN_COLUMN = "URBAN"
FEATURE_COLUMNS = tuple(f"A{i:02d}" for i in range(64))

# iNaturalist 在 GBIF 中的 datasetKey，用于按数据来源划分训练/测试集合。
INATURALIST_DATASET_KEY = "50c9509d-22c7-4a22-a47d-8c48425ef4a7"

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

# 负样本统一标签
BACKGROUND_LABEL = "background"


def validate(
    dataset_path: Path | str,
    year: list[int] | tuple[int, ...] | None,
    continent: str | list[str] | tuple[str, ...] | set[str] | None,
    target_level: str,
    target_taxon: str | list[str] | tuple[str, ...],
    bounding_box: dict[str, float | None] | None,
) -> tuple[
    Path,
    tuple[int, ...] | None,
    tuple[str, ...] | None,
    TargetLevel,
    tuple[str, ...],
    dict[str, float | None] | None,
]:
    """整理 load_dataset 输入，避免在主流程里处理类型分支。"""

    dataset_path = Path(dataset_path)
    normalized_year = None if year is None else tuple(dict.fromkeys(year))

    if target_level not in ("species", "genus", "family"):
        raise ValueError("target_level must be 'species', 'genus', or 'family'.")
    normalized_target_level = cast(TargetLevel, target_level)

    normalized_continent = _normalize_string_values(continent)
    normalized_target_taxon = _normalize_string_values(target_taxon)
    if not normalized_target_taxon:
        raise ValueError("target_taxon must specify at least one scientific name.")

    # 全空 bbox 等价于不做经纬度筛选。
    normalized_bounding_box: dict[str, float | None] | None = bounding_box
    if bounding_box is not None and all(
        bounding_box.get(key) is None
        for key in ("lon_min", "lon_max", "lat_min", "lat_max")
    ):
        normalized_bounding_box = None

    return (
        dataset_path,
        normalized_year,
        normalized_continent,
        normalized_target_level,
        normalized_target_taxon,
        normalized_bounding_box,
    )


def _normalize_string_values(
    value: str | list[str] | tuple[str, ...] | set[str] | None,
) -> tuple[str, ...] | None:
    """把字符串筛选条件统一转成去重 tuple。"""
    if value is None:
        return None
    seq = (
        (value,)
        if isinstance(value, str)
        else (sorted(value) if isinstance(value, set) else value)
    )
    return tuple(dict.fromkeys(item.strip() for item in seq if item.strip()))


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
        DATASETKEY_COLUMN,
        *FEATURE_COLUMNS,
    )

    try:
        df = pd.read_parquet(dataset_path, columns=list(required_input_columns))
        df.set_index(INDEX_COLUMN, inplace=True)
        return df
    except Exception as exc:
        raise ValueError(
            f"Failed to read parquet files from {dataset_path}: {exc}"
        ) from exc


def filters(
    dataset: pd.DataFrame,
    *,
    year: tuple[int, ...] | None,
    continent: tuple[str, ...] | None,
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
        filtered = filtered.loc[filtered[CONTINENT_COLUMN].isin(continent)]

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

    # 如果筛选后为空，则抛出错误
    if filtered.empty:
        raise ValueError("Loaded dataset is empty.")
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

    if target_level not in (
        TARGET_LEVEL_SPECIES,
        TARGET_LEVEL_GENUS,
        TARGET_LEVEL_FAMILY,
    ):
        raise ValueError("target_level must be 'species', 'genus', or 'family'.")
    normalized_target_taxon = _normalize_string_values(target_taxon)
    if not normalized_target_taxon:
        raise ValueError("target_taxon must specify at least one scientific name.")

    level_col = {
        TARGET_LEVEL_SPECIES: species_col,
        TARGET_LEVEL_GENUS: genus_col,
        TARGET_LEVEL_FAMILY: family_col,
    }[target_level]

    output = dataset.copy()
    output.loc[:, label_col] = background_label

    target_mask = output[level_col].isin(normalized_target_taxon)
    if not target_mask.any():
        raise ValueError(f"No target {target_level} samples found.")

    output.loc[target_mask, label_col] = output.loc[target_mask, level_col]

    return output


def sparse_negatives_by_grid(
    dataset: pd.DataFrame,
    *,
    label_col: str,
    target_taxon: tuple[str, ...],
    group_id_col: str,
    keep_records_per_group: int = 1000,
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

    Returns:
        稀疏化后的数据框，索引与原始输入保持一致。
    """

    target_mask = dataset[label_col].isin(target_taxon)
    target_records = dataset.loc[target_mask]
    negative_records = dataset.loc[~target_mask]

    # 正样本全部保留，只限制每个网格中的负样本数量。
    sampled_negatives = Sampler(dataset=negative_records).sparse_by_group(
        keep_records=keep_records_per_group,
        group_id_col=group_id_col,
    )

    return pd.concat([target_records, sampled_negatives]).sort_index().copy()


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
    negative_keep_records_per_grid: int = 1000,
    grid_step: float = 0.1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """加载并组装 model0 训练数据。

    Args:
        dataset_path: parquet 数据目录或文件路径。
        year: 可选年份筛选。
        continent: 可选大洲筛选。
        bounding_box: 可选经纬度范围筛选。
        target_level: 标签粒度，必须显式指定为 ``species``、``genus`` 或 ``family``。
        target_taxon: 目标学名，支持单个字符串、字符串列表或字符串元组。
        negative_keep_records_per_grid: 每个空间网格最多保留的负样本记录数，默认为 1000。
        grid_step: 空间划分时使用的方形经纬度网格边长，默认为 0.1 度。

    Returns:
        训练集、验证集、非 iNaturalist 测试集、iNaturalist 测试集和城市测试集，
        均仅保留特征列与 ``label`` 列。
    """

    # 校验输入
    (
        dataset_path,
        year,
        continent,
        target_level,
        target_taxon,
        bounding_box,
    ) = validate(
        dataset_path=dataset_path,
        year=year,
        continent=continent,
        target_level=target_level,
        target_taxon=target_taxon,
        bounding_box=bounding_box,
    )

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

    # 划分空间上隔离的初始训练和测试集
    initial_train_df, initial_test_df = train_test_spatialsplit(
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
    )

    # 从初始测试集中生成三个评估视图，城市测试集可与来源测试集重叠。
    test_non_inaturalist_data = initial_test_df.loc[
        initial_test_df[DATASETKEY_COLUMN] != INATURALIST_DATASET_KEY
    ]
    test_inaturalist_data = initial_test_df.loc[
        initial_test_df[DATASETKEY_COLUMN] == INATURALIST_DATASET_KEY
    ]
    test_urban_data = initial_test_df.loc[initial_test_df[URBAN_COLUMN].eq(True)]

    # 训练和验证只使用初始训练集中的 iNaturalist 数据。
    train_source_df = initial_train_df.loc[
        initial_train_df[DATASETKEY_COLUMN] == INATURALIST_DATASET_KEY
    ]

    # 在训练集的基础上，划分空间上隔离的训练和验证集
    train_data, val_data = train_test_spatialsplit(
        df=train_source_df,
        lon_col=LONGITUDE_COLUMN,
        lat_col=LATITUDE_COLUMN,
        region_path="data/GISData/regions/ISO3166A2_4326.shp",
        region_col="ISO_A2_EH",
        lon_step=grid_step,
        lat_step=grid_step,
        test_size=0.25,
        label_col=LABEL_COLUMN,
    )

    # 对训练集负样本按空间网格稀疏化。
    train_data = sparse_negatives_by_grid(
        train_data,
        label_col=LABEL_COLUMN,
        target_taxon=target_taxon,
        group_id_col=GRID_ID_COLUMN,
        keep_records_per_group=negative_keep_records_per_grid,
    )

    # 对验证集负样本按空间网格稀疏化。
    val_data = sparse_negatives_by_grid(
        val_data,
        label_col=LABEL_COLUMN,
        target_taxon=target_taxon,
        group_id_col=GRID_ID_COLUMN,
        keep_records_per_group=negative_keep_records_per_grid,
    )

    # 对非iNaturalist测试集负样本按空间网格稀疏化。
    test_non_inaturalist_data = sparse_negatives_by_grid(
        test_non_inaturalist_data,
        label_col=LABEL_COLUMN,
        target_taxon=target_taxon,
        group_id_col=GRID_ID_COLUMN,
        keep_records_per_group=negative_keep_records_per_grid,
    )

    # 对iNaturalist测试集负样本按空间网格稀疏化。
    test_inaturalist_data = sparse_negatives_by_grid(
        test_inaturalist_data,
        label_col=LABEL_COLUMN,
        target_taxon=target_taxon,
        group_id_col=GRID_ID_COLUMN,
        keep_records_per_group=negative_keep_records_per_grid,
    )

    # 对城市测试集负样本按空间网格稀疏化。
    test_urban_data = sparse_negatives_by_grid(
        test_urban_data,
        label_col=LABEL_COLUMN,
        target_taxon=target_taxon,
        group_id_col=GRID_ID_COLUMN,
        keep_records_per_group=negative_keep_records_per_grid,
    )

    # 描述性统计
    logger.info("Training set:")
    log_description(dataset=train_data)

    logger.info("Validation set:")
    log_description(dataset=val_data)

    logger.info("Non-iNaturalist test set:")
    log_description(dataset=test_non_inaturalist_data)

    logger.info("iNaturalist test set:")
    log_description(dataset=test_inaturalist_data)

    logger.info("Urban test set:")
    log_description(dataset=test_urban_data)

    # 只保留 FEATURE_COLUMNS + LABEL_COLUMN
    return (
        train_data.loc[:, [*FEATURE_COLUMNS, LABEL_COLUMN]],
        val_data.loc[:, [*FEATURE_COLUMNS, LABEL_COLUMN]],
        test_non_inaturalist_data.loc[:, [*FEATURE_COLUMNS, LABEL_COLUMN]],
        test_inaturalist_data.loc[:, [*FEATURE_COLUMNS, LABEL_COLUMN]],
        test_urban_data.loc[:, [*FEATURE_COLUMNS, LABEL_COLUMN]],
    )


if __name__ == "__main__":
    _BOUNDING_BOX: dict[str, float | None] = {
        "lon_min": -10.0,
        "lon_max": 50.0,
        "lat_min": 35.0,
        "lat_max": 70.0,
    }

    _level: TargetLevel = "species"
    taxon_tuple = load_target_taxon(_level)

    load_dataset(
        "data/GBIF_after_GEE/global_2024.parquet",
        year=(2024,),
        continent=("Europe"),
        bounding_box=_BOUNDING_BOX,
        target_level=_level,
        target_taxon=taxon_tuple,
        negative_keep_records_per_grid=5,
    )
