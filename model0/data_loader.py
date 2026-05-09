"""用于组装 model0 的多分类训练数据。

从 GBIF_after_GEE parquet 目录读取样本，使用 pandas 按年份和大洲筛选。
保留原始 family、genus、species 列，并额外生成 label 列：
目标物种记录直接使用 species 名称作为标签，与目标物种同属的非目标记录
标记为 same_genus，同科不同属标记为 same_family，不同科的其他记录标记为 background；
只对 background 进行按 species 分层下采样，采样目标为正类数量的指定倍数，same_genus 和 same_family 保持原始数量。
所有输入参数的校验和规范化由 DataLoaderConfig 统一完成。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from utils import sample_records, train_test_spatialsplit


logger = logging.getLogger(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler()],
    )


DEFAULT_ALLERGENIC_SPECIES_PATH = Path("data/allergen_data_speciesKey.csv")
SAME_GENUS_LABEL = "same_genus"
SAME_FAMILY_LABEL = "same_family"
BACKGROUND_LABEL = "background"
NEGATIVE_LABELS = frozenset((SAME_GENUS_LABEL, SAME_FAMILY_LABEL, BACKGROUND_LABEL))
NEGATIVE_SAMPLE_MULTIPLIER = 3

INDEX_COLUMN = "id"
YEAR_COLUMN = "year"
CONTINENT_COLUMN = "continent"
SPECIES_COLUMN = "species"
FAMILY_COLUMN = "family"
GENUS_COLUMN = "genus"
LABEL_COLUMN = "label"
LATITUDE_COLUMN = "decimalLatitude"
LONGITUDE_COLUMN = "decimalLongitude"
FEATURE_COLUMNS = tuple(f"A{i:02d}" for i in range(64))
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
REQUIRED_INPUT_COLUMNS = (
    INDEX_COLUMN,
    YEAR_COLUMN,
    CONTINENT_COLUMN,
    LATITUDE_COLUMN,
    LONGITUDE_COLUMN,
    FAMILY_COLUMN,
    GENUS_COLUMN,
    SPECIES_COLUMN,
    *FEATURE_COLUMNS,
)

SELECTED_SPECIES = (
    "Juniperus oxycedrus",
    "Juglans regia",
    "Olea europaea",
    "Castanea sativa",
    "Corylus avellana",
    "Quercus ilex",
    "Alnus glutinosa",
    "Plantago lanceolata",
    "Betula pendula",
    "Parietaria judaica",
    "Daucus carota",    
    "Ligustrum vulgare",
    "Syringa vulgaris",
    "Prunus avium",
    "Chenopodium album",
    "Amaranthus retroflexus",
    "Sinapis alba",
    "Papaver somniferum",
    "Brassica rapa",
    "Fagopyrum esculentum",
    "Sorghum halepense",
    # 下面这些是在此前的测试中发现训练、验证和测试集都精度很低，模型没有学到任何东西
    # "Malus domestica",
    # "Dactylis glomerata",
    # "Ambrosia artemisiifolia",
    # "Artemisia vulgaris",
    # "Holcus lanatus",
    # "Phleum pratense",
    # "Poa pratensis",
    # "Lolium perenne",
)


def _normalize_unique_str_tuple(
    value: str | list[str] | tuple[str, ...] | set[str] | None,
    *,
    field_name: str,
) -> tuple[str, ...] | None:
    """将字符串或字符串序列规范化为去重后的 tuple。"""
    if value is None:
        return None
    if isinstance(value, str):
        values = (value,)
    elif isinstance(value, set):
        values = sorted(value)
    elif isinstance(value, (list, tuple)):
        values = value
    else:
        raise ValueError(f"{field_name} must be a string or a sequence of strings.")

    normalized_values: list[str] = []
    for item in values:
        if not isinstance(item, str):
            raise ValueError(f"{field_name} must contain only strings.")
        item = item.strip()
        if not item:
            raise ValueError(f"{field_name} cannot contain empty strings.")
        normalized_values.append(item)

    if not normalized_values:
        raise ValueError(f"{field_name} cannot be empty.")
    return tuple(dict.fromkeys(normalized_values))


class DataLoaderConfig(BaseModel):
    """model0 数据加载器的输入参数校验与规范化模型。"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    dataset_path: Path
    year: Annotated[tuple[int, ...] | None, Field(min_length=1)] = None
    continent: tuple[str, ...] | None = None
    selected_species: tuple[str, ...] | None = None
    bounding_box: dict[str, float | None] | None = None

    @field_validator("dataset_path", mode="before")
    @classmethod
    def _validate_dataset_path(cls, v: Path | str) -> Path:
        p = Path(v)
        if not p.exists():
            raise ValueError(f"Dataset directory does not exist: {p}")
        if not p.is_dir():
            raise ValueError(f"Dataset path is not a directory: {p}")
        return p

    @field_validator("year", mode="after")
    @classmethod
    def _dedup_year(cls, v: tuple[int, ...] | None) -> tuple[int, ...] | None:
        if v is None:
            return None
        seen: set[int] = set()
        return tuple(x for x in v if not (x in seen or seen.add(x)))

    @field_validator("continent", "selected_species", mode="before")
    @classmethod
    def _coerce_string_filter(cls, v, info) -> tuple[str, ...] | None:
        return _normalize_unique_str_tuple(v, field_name=info.field_name)

    @field_validator("bounding_box", mode="after")
    @classmethod
    def _validate_bounding_box(
        cls, v: dict[str, float | None] | None
    ) -> dict[str, float | None] | None:
        if v is None:
            return None
        allowed = {"lon_min", "lon_max", "lat_min", "lat_max"}
        unknown = set(v) - allowed
        if unknown:
            raise ValueError(f"bounding_box 包含未知键：{unknown}，允许的键为 {allowed}")
        # 四个值全为 None，等价于不筛选
        if all(v.get(k) is None for k in allowed):
            return None
        lat_min, lat_max = v.get("lat_min"), v.get("lat_max")
        if lat_min is not None and lat_max is not None and lat_min > lat_max:
            raise ValueError("bounding_box: lat_min 不能大于 lat_max")
        lon_min, lon_max = v.get("lon_min"), v.get("lon_max")
        if lon_min is not None and lon_max is not None and lon_min > lon_max:
            raise ValueError("bounding_box: lon_min 不能大于 lon_max")
        return v


def read_parquet_files(dataset_path: Path) -> pd.DataFrame:
    """从目录读取全部 parquet 文件，仅保留必要字段。"""
    try:
        df = pd.read_parquet(dataset_path, columns=list(REQUIRED_INPUT_COLUMNS))
        df.set_index(INDEX_COLUMN, inplace=True)
        return df
    except Exception as exc:
        raise ValueError(
            f"Failed to read parquet files from {dataset_path}: {exc}"
        ) from exc


def get_allergenic_species(
    species_path: Path | str = DEFAULT_ALLERGENIC_SPECIES_PATH,
) -> set[str]:
    """读取致敏物种清单，返回去空、去重后的 species set。"""
    species_path = Path(species_path)
    if not species_path.exists():
        raise ValueError(f"Allergenic species file does not exist: {species_path}")

    try:
        species_df = pd.read_csv(
            species_path,
            usecols=[SPECIES_COLUMN],
            dtype={SPECIES_COLUMN: "string"},
            keep_default_na=False,
        )
    except ValueError as exc:
        raise ValueError(
            f"Missing required 'species' column in {species_path}"
        ) from exc

    species_series = species_df[SPECIES_COLUMN].str.strip()
    species_set = set(species_series[species_series != ""].tolist())
    logger.info(f"Loaded {len(species_set)} allergenic species from {species_path}")
    return species_set


def resolve_positive_species(
    allergenic_species: set[str],
    selected_species: tuple[str, ...] | None,
) -> tuple[str, ...]:
    """根据致敏清单和用户选择解析最终正类物种。"""
    normalized_allergenic_species = {
        species.strip() for species in allergenic_species if species.strip()
    }
    if not normalized_allergenic_species:
        raise ValueError("Allergenic species list is empty.")

    if selected_species is None:
        return tuple(sorted(normalized_allergenic_species))

    selected_species = set(selected_species)
    unknown_species = sorted(selected_species - normalized_allergenic_species)
    if unknown_species:
        raise ValueError(
            "selected_species_list contains species not found in allergenic list: "
            f"{unknown_species}"
        )
    return tuple(sorted(selected_species))


def apply_filters(
    dataset: pd.DataFrame,
    *,
    year: tuple[int, ...] | None,
    continent: tuple[str, ...] | None,
    bounding_box: dict[str, float] | None = None,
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

    if continent is not None:
        filtered = filtered.loc[filtered[CONTINENT_COLUMN].isin(continent)]

    if bounding_box:
        if (lat_min := bounding_box.get("lat_min")) is not None:
            filtered = filtered.loc[filtered[LATITUDE_COLUMN] >= lat_min]
        if (lat_max := bounding_box.get("lat_max")) is not None:
            filtered = filtered.loc[filtered[LATITUDE_COLUMN] <= lat_max]
        if (lon_min := bounding_box.get("lon_min")) is not None:
            filtered = filtered.loc[filtered[LONGITUDE_COLUMN] >= lon_min]
        if (lon_max := bounding_box.get("lon_max")) is not None:
            filtered = filtered.loc[filtered[LONGITUDE_COLUMN] <= lon_max]

    if filtered.empty:
        raise ValueError("Loaded dataset is empty.")
    return filtered


def map_species_labels(
    dataset: pd.DataFrame,
    positive_species: tuple[str, ...],
) -> pd.DataFrame:
    """保留原始物种信息，并按目标物种关系生成训练标签。"""
    output = dataset.loc[:, BASE_OUTPUT_COLUMNS].copy()

    # 先从筛选后的数据中解析目标物种对应的属和科。
    target_mask = output[SPECIES_COLUMN].isin(positive_species)
    target_taxa = output.loc[target_mask, [FAMILY_COLUMN, GENUS_COLUMN]]
    target_families = target_taxa[FAMILY_COLUMN].dropna().drop_duplicates()
    target_genera = target_taxa[GENUS_COLUMN].dropna().drop_duplicates()

    if target_families.empty or target_genera.empty:
        raise ValueError(
            "No target species samples found; cannot assign taxonomy labels."
        )

    # 目标物种保留 species 名称；其余样本再按同属、同科、背景依次标注。
    same_genus_mask = output[GENUS_COLUMN].isin(target_genera) & ~target_mask
    same_family_mask = (
        output[FAMILY_COLUMN].isin(target_families) & ~same_genus_mask & ~target_mask
    )

    output.loc[:, LABEL_COLUMN] = BACKGROUND_LABEL
    output.loc[target_mask, LABEL_COLUMN] = output.loc[target_mask, SPECIES_COLUMN]
    output.loc[same_family_mask, LABEL_COLUMN] = SAME_FAMILY_LABEL
    output.loc[same_genus_mask, LABEL_COLUMN] = SAME_GENUS_LABEL

    return output.loc[:, OUTPUT_COLUMNS]


def log_species_counts(
    dataset: pd.DataFrame,
    positive_species: tuple[str, ...],
) -> None:
    """打印最终标签记录数，并提示筛选后缺失的目标物种。"""
    species_counts = (
        dataset[LABEL_COLUMN]
        .value_counts(dropna=False)
        .rename_axis(LABEL_COLUMN)
        .reset_index(name="records")
    )
    logger.info(f"Final label counts:\n{species_counts.to_string(index=False)}")


def load_dataset(
    dataset_path: Path | str,
    year: list[int] | tuple[int, ...] | None = None,
    continent: str | list[str] | tuple[str, ...] | set[str] | None = None,
    bounding_box: dict[str, float] | None = None,
    selected_species: str | list[str] | tuple[str, ...] | set[str] | None = None,
) -> tuple:
    """加载并组装 model0 训练数据。

    Parameters
    ----------
    bounding_box:
        经纬度范围筛选，可包含 ``lon_min``、``lon_max``、``lat_min``、``lat_max``
        中的任意子集，缺失的键不限制该方向。为 ``None`` 时不进行地理范围筛选。
    """
    config = DataLoaderConfig(
        dataset_path=dataset_path,
        year=year,
        continent=continent,
        selected_species=selected_species,
        bounding_box=bounding_box,
    )

    # 先解析物种清单
    allergenic_species = get_allergenic_species()
    positive_species = resolve_positive_species(
        allergenic_species=allergenic_species,
        selected_species=config.selected_species,
    )

    # 读取 parquet 数据。
    dataset = read_parquet_files(config.dataset_path)

    # 年份、大洲、经纬度筛选
    dataset = apply_filters(dataset, year=config.year, continent=config.continent, bounding_box=config.bounding_box)

    # 构建标签
    dataset = map_species_labels(dataset, positive_species)

    # 保留 same_genus / same_family；只对 background 按 species 分层下采样。
    negative_mask = dataset[LABEL_COLUMN].isin(NEGATIVE_LABELS)
    positive_records = dataset.loc[~negative_mask]
    same_genus_records = dataset.loc[dataset[LABEL_COLUMN] == SAME_GENUS_LABEL]
    same_family_records = dataset.loc[dataset[LABEL_COLUMN] == SAME_FAMILY_LABEL]
    background_records = dataset.loc[dataset[LABEL_COLUMN] == BACKGROUND_LABEL]
    target_background_count = len(positive_records) * NEGATIVE_SAMPLE_MULTIPLIER
    sampled_background_records = sample_records(
        background_records,
        target_num=target_background_count,
        stratified_col=SPECIES_COLUMN,
    )
    dataset = pd.concat(
        [
            positive_records,
            same_genus_records,
            same_family_records,
            sampled_background_records,
        ]
    ).sort_index()

    # 划分空间上隔离的训练和测试集
    train_df, test_df = train_test_spatialsplit(
        df=dataset,
        lon_col=LONGITUDE_COLUMN,
        lat_col=LATITUDE_COLUMN,
        region_path="data/GISData/regions/ISO3166A2_4326.shp",
        region_col="ISO_A2_EH",
        lon_step=0.05,
        lat_step=0.05,
        test_size=0.2,
        label_col=LABEL_COLUMN
    )

    # 划分空间上隔离的训练和验证集
    train_df, val_df = train_test_spatialsplit(
        df=train_df,
        lon_col=LONGITUDE_COLUMN,
        lat_col=LATITUDE_COLUMN,
        region_path="data/GISData/regions/ISO3166A2_4326.shp",
        region_col="ISO_A2_EH",
        lon_step=0.05,
        lat_step=0.05,
        test_size=0.25,
        label_col=LABEL_COLUMN
    )

    # 描述性统计
    logger.info("Training set:")
    log_species_counts(dataset=train_df, positive_species=positive_species)

    logger.info("Validation set:")
    log_species_counts(dataset=val_df, positive_species=positive_species)

    logger.info("Test set:")
    log_species_counts(dataset=test_df, positive_species=positive_species)

    # 只保留 FEATURE_COLUMNS + LABEL_COLUMN
    return (
        train_df[list(FEATURE_COLUMNS) + [LABEL_COLUMN]],
        val_df[list(FEATURE_COLUMNS) + [LABEL_COLUMN]],
        test_df[list(FEATURE_COLUMNS) + [LABEL_COLUMN]]
    )


if __name__ == "__main__":

    _BOUNDING_BOX = {
        "lon_min": None,
        "lon_max": 50.0,
        "lat_min": None,
        "lat_max": None, 
    }

    for i in SELECTED_SPECIES:
        load_dataset(
            dataset_path=Path("data/GBIF_after_GEE/"),
            year=(2024,),
            continent=("Europe"),
            bounding_box=_BOUNDING_BOX,
            selected_species=i
        )
