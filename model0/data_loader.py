"""用于组装 model0 的多分类训练数据。

从 GBIF_after_GEE parquet 目录读取样本，使用 pandas 按年份和大洲筛选。
保留原始 family、genus、species 列，并额外生成 label 列：
选中的致敏物种复制 species 到 label，其余记录统一映射为 negative。
所有输入参数的校验和规范化由 DataLoaderConfig 统一完成。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from utils import train_test_spatialsplit


logger = logging.getLogger(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler()],
    )


DEFAULT_ALLERGENIC_SPECIES_PATH = Path("data/allergen_data_speciesKey.csv")
NEGATIVE_LABEL = "negative"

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

SELECTED_SPECIES_LIST = (
    "Plantago lanceolata",
    "Dactylis glomerata",
    "Corylus avellana",
    "Holcus lanatus",
    "Alnus glutinosa",
    "Artemisia vulgaris",
    "Daucus carota",
    "Betula pendula",
    "Castanea sativa",
    "Juglans regia",
    "Phleum pratense",
    "Poa pratensis",
    "Lolium perenne",
    "Ambrosia artemisiifolia",
    "Ligustrum vulgare",
    "Prunus avium",
    "Chenopodium album",
    "Amaranthus retroflexus",
    "Syringa vulgaris",
    "Malus domestica",
    "Quercus ilex",
)

StringFilter = str | list[str] | tuple[str, ...] | set[str] | None
YearSequence = list[int] | tuple[int, ...] | None


def _normalize_unique_str_tuple(
    value: StringFilter,
    *,
    field_name: str,
) -> tuple[str, ...] | None:
    """将字符串或字符串序列规范化为去重后的 tuple。"""
    match value:
        case None:
            return None
        case str():
            raw_values = [value]
        case set():
            raw_values = sorted(value)
        case list() | tuple():
            raw_values = list(value)
        case _:
            raise ValueError(f"{field_name} must be a string or a sequence of strings.")

    seen: set[str] = set()
    normalized: list[str] = []
    for item in raw_values:
        if not isinstance(item, str):
            raise ValueError(f"{field_name} must contain only strings.")
        item = item.strip()
        if not item:
            raise ValueError(f"{field_name} cannot contain empty strings.")
        if item not in seen:
            normalized.append(item)
            seen.add(item)

    if not normalized:
        raise ValueError(f"{field_name} cannot be empty.")
    return tuple(normalized)


class DataLoaderConfig(BaseModel):
    """model0 数据加载器的输入参数校验与规范化模型。"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    dataset_path: Path
    year: Annotated[tuple[int, ...] | None, Field(min_length=1)] = None
    continent: tuple[str, ...] | None = None
    selected_species_list: tuple[str, ...] | None = None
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

    @field_validator("continent", "selected_species_list", mode="before")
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
    selected_species_list: tuple[str, ...] | None,
) -> tuple[str, ...]:
    """根据致敏清单和用户选择解析最终正类物种。"""
    normalized_allergenic_species = {
        species.strip() for species in allergenic_species if species.strip()
    }
    if not normalized_allergenic_species:
        raise ValueError("Allergenic species list is empty.")

    if selected_species_list is None:
        return tuple(sorted(normalized_allergenic_species))

    selected_species = set(selected_species_list)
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

    if filtered.empty: raise ValueError("Loaded dataset is empty.")
    return filtered


def map_species_labels(
    dataset: pd.DataFrame,
    positive_species: tuple[str, ...],
) -> pd.DataFrame:
    """保留原始 species，并生成二次映射后的 label 列。"""
    output = dataset.loc[:, BASE_OUTPUT_COLUMNS].copy()
    positive_mask = output[SPECIES_COLUMN].isin(positive_species)
    output.loc[:, LABEL_COLUMN] = NEGATIVE_LABEL
    output.loc[positive_mask, LABEL_COLUMN] = output.loc[positive_mask, SPECIES_COLUMN]
    output = output.loc[:, OUTPUT_COLUMNS]
    return output


def select_taxonomic_candidate_pool(
    dataset: pd.DataFrame,
    *,
    taxonomic_level: Literal["family", "genus"] | None = "family",
    label_column: str = LABEL_COLUMN,
    family_column: str = FAMILY_COLUMN,
    genus_column: str = GENUS_COLUMN,
    negative_label: str = NEGATIVE_LABEL,
) -> pd.DataFrame:
    """返回与正样本同科或同属的全部记录，包括原始正样本本身。

    Parameters
    ----------
    taxonomic_level:
        ``"family"`` 表示按科筛选（默认），``"genus"`` 表示按属筛选，
        ``None`` 表示不筛选，直接返回原始数据集。
    """
    if taxonomic_level is None:
        return dataset

    assert label_column in dataset.columns, f"Missing label column: {label_column}"
    assert family_column in dataset.columns, f"Missing family column: {family_column}"
    assert genus_column in dataset.columns, f"Missing genus column: {genus_column}"

    group_column = family_column if taxonomic_level == "family" else genus_column

    positive_mask = dataset[label_column].notna() & dataset[label_column].ne(
        negative_label
    )
    positive_groups = dataset.loc[positive_mask, group_column].drop_duplicates()
    if positive_groups.empty:
        raise ValueError(
            f"No positive samples found; cannot select {taxonomic_level} candidates."
        )

    logger.info(
        f"Candidate pool: level={taxonomic_level}, "
        f"{taxonomic_level}_count={len(positive_groups)}"
    )
    return dataset.loc[dataset[group_column].isin(positive_groups)].copy()


def log_species_counts(
    dataset: pd.DataFrame,
    positive_species: tuple[str, ...],
) -> None:
    """打印最终类别记录数，并提示筛选后缺失的正类。"""
    species_counts = (
        dataset[LABEL_COLUMN]
        .value_counts(dropna=False)
        .rename_axis(LABEL_COLUMN)
        .reset_index(name="records")
    )
    logger.info(f"Final label counts:\n{species_counts.to_string(index=False)}")

    # 对被年份或大洲筛选掉的正类只提醒，不阻断训练数据加载。
    present_species = set(dataset[LABEL_COLUMN].dropna().unique().tolist())
    missing_positive_species = sorted(set(positive_species) - present_species)
    if missing_positive_species:
        logger.warning(
            "Positive species absent after filtering: "
            f"count={len(missing_positive_species)}, species={missing_positive_species}"
        )


def load_dataset(
    dataset_path: Path | str,
    year: YearSequence = None,
    continent: StringFilter = None,
    bounding_box: dict[str, float] | None = None,
    selected_species_list: StringFilter = None,
    taxonomic_level: Literal["family", "genus"] = "family"
) -> pd.DataFrame:
    """加载并组装 model0 训练数据。

    Parameters
    ----------
    taxonomic_level:
        候选池的分类层级。``"family"`` 保留与正样本同科的记录（默认），
        ``"genus"`` 保留与正样本同属的记录。
    bounding_box:
        经纬度范围筛选，可包含 ``lon_min``、``lon_max``、``lat_min``、``lat_max``
        中的任意子集，缺失的键不限制该方向。为 ``None`` 时不进行地理范围筛选。
    """
    config = DataLoaderConfig(
        dataset_path=dataset_path,
        year=year,
        continent=continent,
        selected_species_list=selected_species_list,
        bounding_box=bounding_box,
    )

    # 先解析物种清单
    allergenic_species = get_allergenic_species()
    positive_species = resolve_positive_species(
        allergenic_species=allergenic_species,
        selected_species_list=config.selected_species_list,
    )

    # 读取 parquet 数据。
    dataset = read_parquet_files(config.dataset_path)

    # 年份、大洲、经纬度筛选
    dataset = apply_filters(dataset, year=config.year, continent=config.continent, bounding_box=config.bounding_box)

    # 修改标签
    dataset = map_species_labels(dataset, positive_species)

    # 使用网格划分训练和测试集
    train_df, test_df = train_test_spatialsplit(
        df=dataset,
        lon_col=LONGITUDE_COLUMN,
        lat_col=LATITUDE_COLUMN,
        region_path="data/GISData/regions/ISO3166A2_4326.shp",
        region_col="ISO_A2_EH",
        lon_step=0.05,
        lat_step=0.05,
        test_size=0.2,
    )

    # 按指定分类层级筛选候选池
    dataset = select_taxonomic_candidate_pool(train_df, taxonomic_level=taxonomic_level)

    # 描述性统计
    logger.info("Training set:")
    log_species_counts(dataset=train_df, positive_species=positive_species)

    logger.info("Test set:")
    log_species_counts(dataset=test_df, positive_species=positive_species)

    # 只保留 FEATURE_COLUMNS + LABEL_COLUMN
    return (
        train_df[list(FEATURE_COLUMNS) + [LABEL_COLUMN]],
        test_df[list(FEATURE_COLUMNS) + [LABEL_COLUMN]]
    )


if __name__ == "__main__":

    _BOUNDING_BOX = {
        "lon_min": None,
        "lon_max": 50.0,
        "lat_min": None,
        "lat_max": None,
    }

    load_dataset(
        dataset_path=Path("data/GBIF_after_GEE/"),
        year=(2024,),
        continent=("Europe"),
        bounding_box=_BOUNDING_BOX,
        selected_species_list=SELECTED_SPECIES_LIST,
        taxonomic_level="genus"
    )
