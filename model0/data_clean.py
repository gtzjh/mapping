"""model0 全局数据清理、负样本下采样与辅助属性拼接。

本模块负责在单个目标分类器的数据划分前完成共享预处理：读取 Step7
parquet 数据、按年份文件和记录字段/大洲/经纬度筛选，并可在物种级模型中
按候选物种 ``lifeform`` 先限制训练池。清理阶段会基于当前完整目标池创建
临时 ``label``，将目标池记录全部保留，再按目标记录数倍数对背景记录做
分层下采样；同属背景记录默认仍参与下采样，可通过
``exclude_target_genus=True`` 将其全部保留并仅下采样不同属背景记录。
下采样后按 ``id`` 从 Step9 年度生态区汇总文件拼接 ``ECO_NAME``、
``BIOME_NAME``、``REALM``，并补充候选物种 ``lifeform``。返回数据不包含
临时 ``label`` 列，后续每个 taxon 的训练标签由 ``data_loader`` 单独生成。
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from utils import Sampler


TargetLevel = Literal["species", "genus", "family"]
YearFilter = list[int] | tuple[int, ...] | None
LifeformFilter = str | None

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
ECOREGION_DIR = Path("sync/step9_tag_ecoregion")
ECOREGION_FILE_PATTERN = "global_*.parquet"
ECO_NAME_COLUMN = "ECO_NAME"
BIOME_NAME_COLUMN = "BIOME_NAME"
REALM_COLUMN = "REALM"
ECOREGION_COLUMNS = (
    ECO_NAME_COLUMN,
    BIOME_NAME_COLUMN,
    REALM_COLUMN,
)
CANDIDATE_SPECIES_PATH = Path(
    "sync/step1_3_combine_species/candidate_species.parquet"
)
LIFEFORM_COLUMN = "lifeform"
CANDIDATE_SPECIES_COLUMNS = (
    SPECIES_COLUMN,
    LIFEFORM_COLUMN,
)
PARQUET_FILE_PATTERN = "*.parquet"

# 目标分类级别
TARGET_LEVEL_SPECIES = SPECIES_COLUMN
TARGET_LEVEL_GENUS = GENUS_COLUMN
TARGET_LEVEL_FAMILY = FAMILY_COLUMN

# 负样本统一标签
BACKGROUND_LABEL = "background"
ECOREGION_SUMMARY_SPECIES = (
    "Juniperus oxycedrus",
    "Olea europaea",
    "Parietaria judaica",
)


def _matches_year_suffix(parquet_file: Path, year: list[int] | tuple[int, ...]) -> bool:
    year_suffixes = tuple(f"_{year_value}" for year_value in year)
    return parquet_file.stem.endswith(year_suffixes)


def _select_parquet_input_by_year(
    dataset_path: Path | str,
    year: list[int] | tuple[int, ...],
    *,
    parquet_file_pattern: str = PARQUET_FILE_PATTERN,
) -> Path | list[Path]:
    """Return only yearly parquet files matching the configured year filter."""

    path = Path(dataset_path)
    if not path.is_dir():
        return path

    return sorted(
        parquet_file
        for parquet_file in path.glob(parquet_file_pattern)
        if _matches_year_suffix(parquet_file, year)
    )


def read_parquet_files(dataset_path: Path | str, year: YearFilter = None) -> pd.DataFrame:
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

    if year is None:
        df = pd.read_parquet(dataset_path, columns=list(required_input_columns))
    else:
        selected_input = _select_parquet_input_by_year(dataset_path, year)
        if not selected_input:
            df = pd.DataFrame(columns=list(required_input_columns))
            df.set_index(INDEX_COLUMN, inplace=True)
            return df

        table = ds.dataset(selected_input, format="parquet").to_table(
            columns=list(required_input_columns),
            filter=ds.field(YEAR_COLUMN).isin(year),
        )
        df = table.to_pandas()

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
    genus_col: str,
    stratified_col: str,
    negative_sample_ratio: int = 10,
    exclude_target_genus: bool = False,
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

    if exclude_target_genus:
        target_genera = pd.Index(target_records[genus_col].dropna().unique())

        same_genus_mask = negative_records[genus_col].isin(target_genera)
        preserved_negatives = negative_records.loc[same_genus_mask]
        sampling_candidates = negative_records.loc[~same_genus_mask]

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


def join_ecoregion_columns(
    sampled_dataset: pd.DataFrame,
    *,
    ecoregion_dir: Path | str | None = None,
    year: YearFilter = None,
) -> pd.DataFrame:
    """Join Step9 ecoregion metadata by ``id`` and keep matched sampled rows."""

    if ecoregion_dir is None:
        ecoregion_dir = ECOREGION_DIR

    ecoregion_path = Path(ecoregion_dir)
    if not ecoregion_path.is_dir():
        ecoregion_files: list[Path] = []
    elif year is None:
        ecoregion_files = sorted(ecoregion_path.glob(ECOREGION_FILE_PATTERN))
    else:
        selected_ecoregion_files = _select_parquet_input_by_year(
            ecoregion_path,
            year,
            parquet_file_pattern=ECOREGION_FILE_PATTERN,
        )
        ecoregion_files = (
            [selected_ecoregion_files]
            if isinstance(selected_ecoregion_files, Path)
            else selected_ecoregion_files
        )
    if not ecoregion_files:
        raise FileNotFoundError(
            f"No {ECOREGION_FILE_PATTERN} files found in {ecoregion_path}"
        )

    if sampled_dataset.empty:
        return sampled_dataset.assign(
            **{column: pd.Series(dtype="string") for column in ECOREGION_COLUMNS}
        )

    target_ids = pd.Index(sampled_dataset.index.map(str), name=INDEX_COLUMN)
    target_id_values = target_ids.unique().tolist()
    matched_frames: list[pd.DataFrame] = []
    seen_ids: set[str] = set()
    selected_columns = [INDEX_COLUMN, *ECOREGION_COLUMNS]

    for ecoregion_file in ecoregion_files:
        remaining_ids = [value for value in target_id_values if value not in seen_ids]
        if not remaining_ids:
            break

        id_filter = pc.field(INDEX_COLUMN).isin(
            pa.array(remaining_ids, type=pa.string())
        )
        table = ds.dataset(ecoregion_file, format="parquet").to_table(
            columns=selected_columns,
            filter=id_filter,
        )
        if table.num_rows == 0:
            continue

        frame = table.to_pandas()
        frame[INDEX_COLUMN] = frame[INDEX_COLUMN].astype(str)
        frame = frame.loc[~frame[INDEX_COLUMN].isin(seen_ids)]
        if frame.empty:
            continue

        frame = frame.drop_duplicates(subset=[INDEX_COLUMN], keep="first")
        matched_frames.append(frame)
        seen_ids.update(frame[INDEX_COLUMN])

    if not matched_frames:
        return sampled_dataset.iloc[0:0].assign(
            **{column: pd.Series(dtype="string") for column in ECOREGION_COLUMNS}
        )

    ecoregion = pd.concat(matched_frames, ignore_index=True)
    ecoregion = ecoregion.set_index(INDEX_COLUMN)

    output = sampled_dataset.copy()
    join_key = f"__{INDEX_COLUMN}_ecoregion_key"
    output[join_key] = output.index.map(str)
    joined = output.merge(
        ecoregion,
        how="inner",
        left_on=join_key,
        right_index=True,
        sort=False,
    )
    return joined.drop(columns=[join_key])


def join_lifeform_columns(
    sampled_dataset: pd.DataFrame,
    *,
    candidate_species_path: Path | str | None = None,
) -> pd.DataFrame:
    """Join candidate species lifeform by ``species`` and keep matched rows."""

    if candidate_species_path is None:
        candidate_species_path = CANDIDATE_SPECIES_PATH

    candidate_path = Path(candidate_species_path)
    if not candidate_path.exists():
        raise FileNotFoundError(f"Candidate species parquet not found: {candidate_path}")

    candidate_dataset = ds.dataset(candidate_path, format="parquet")
    missing_columns = sorted(
        set(CANDIDATE_SPECIES_COLUMNS).difference(candidate_dataset.schema.names)
    )
    if missing_columns:
        raise ValueError(
            "Candidate species parquet missing required columns: "
            f"{missing_columns}"
        )

    if sampled_dataset.empty:
        return sampled_dataset.assign(
            **{LIFEFORM_COLUMN: pd.Series(dtype="string")}
        )

    lifeform_lookup = candidate_dataset.to_table(
        columns=list(CANDIDATE_SPECIES_COLUMNS),
    ).to_pandas()
    lifeform_lookup = lifeform_lookup.drop_duplicates(
        subset=[SPECIES_COLUMN],
        keep="first",
    )
    lifeform_lookup = lifeform_lookup.set_index(SPECIES_COLUMN)

    return sampled_dataset.merge(
        lifeform_lookup[[LIFEFORM_COLUMN]],
        how="inner",
        left_on=SPECIES_COLUMN,
        right_index=True,
        sort=False,
    )


def filter_lifeform(dataset: pd.DataFrame, lifeform: str) -> pd.DataFrame:
    """Keep records matching the requested candidate species lifeform."""

    return dataset.loc[dataset[LIFEFORM_COLUMN] == lifeform].copy()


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
    exclude_target_genus: bool = False,
    random_state: int = 0,
    lifeform: LifeformFilter = None,
) -> pd.DataFrame:
    """读取、清理并拼接生态区信息，返回无 ``label`` 列的下采样数据。

    ``random_state`` 仅在显式传入时控制全局负样本下采样；默认值为 0，
    因此 ``main.pipeline()`` 使用默认值即可保持固定、可复现的清理结果。
    ``lifeform`` 显式传入时会在创建标签和负样本下采样前限制候选物种池。
    """

    dataset = read_parquet_files(dataset_path, year=year)
    dataset = filters(
        dataset,
        year=None,
        continent=continent,
        bounding_box=bounding_box,
    )
    if lifeform is not None:
        dataset = join_lifeform_columns(
            dataset,
            candidate_species_path=CANDIDATE_SPECIES_PATH,
        )
        dataset = filter_lifeform(dataset, lifeform)

    dataset = create_y_label(
        dataset,
        target_level,
        target_taxon,
    )
    sampled_dataset = sparse_by_stratified_target(
        dataset,
        label_col=LABEL_COLUMN,
        target_taxon=target_taxon,
        genus_col=GENUS_COLUMN,
        stratified_col=negative_stratified_col,
        negative_sample_ratio=negative_sample_ratio,
        exclude_target_genus=exclude_target_genus,
        random_state=random_state,
    )
    sampled_dataset = join_ecoregion_columns(
        sampled_dataset,
        ecoregion_dir=ECOREGION_DIR,
        year=year,
    )
    if lifeform is None:
        sampled_dataset = join_lifeform_columns(
            sampled_dataset,
            candidate_species_path=CANDIDATE_SPECIES_PATH,
        )

    return sampled_dataset.drop(columns=[LABEL_COLUMN])

def summarize_ecoregion_counts(
    dataset: pd.DataFrame,
    *,
    ecoregion_col: str = ECO_NAME_COLUMN,
) -> pd.DataFrame:
    """统计每个生态区名称对应的记录数。"""

    return (
        dataset[ecoregion_col]
        .value_counts(dropna=False)
        .rename_axis(ecoregion_col)
        .reset_index(name="n_records")
    )


def summarize_species_counts_by_ecoregion(
    dataset: pd.DataFrame,
    *,
    species_names: tuple[str, ...] = ECOREGION_SUMMARY_SPECIES,
    ecoregion_col: str = ECO_NAME_COLUMN,
    species_col: str = SPECIES_COLUMN,
) -> pd.DataFrame:
    """统计每个生态区内指定物种的记录数。"""

    ecoregion_counts = summarize_ecoregion_counts(
        dataset,
        ecoregion_col=ecoregion_col,
    )
    ecoregion_order = ecoregion_counts[ecoregion_col]

    target_records = dataset.loc[
        dataset[species_col].isin(species_names),
        [ecoregion_col, species_col],
    ]
    species_counts = (
        target_records.groupby([ecoregion_col, species_col], dropna=False)
        .size()
        .unstack(fill_value=0)
    )

    species_counts = species_counts.reindex(
        index=ecoregion_order,
        columns=species_names,
        fill_value=0,
    )
    return species_counts.reset_index()


'''
if __name__ == "__main__":
    from taxon_config import load_target_taxon

    TARGET_LEVEL: TargetLevel = "species"                 # 目标分类级别："species" / "genus" / "family"

    # For data_clean
    DATASET_PATH = Path("sync/step7_after_GEE/")  # 训练数据目录，需包含 parquet 文件
    YEAR = (2024,)                                # 年份筛选，None 表示不限制
    CONTINENT = ("Europe",)                       # 大洲筛选，None 表示不限制
    NEGATIVE_SAMPLE_RATIO = 3                     # 不同属负样本被下采样到正样本的多少倍
    BOUNDING_BOX: dict[str, float | None] = {     # 经纬度边界框筛选，None 表示不限制该方向
        "lon_min": -10.000,
        "lon_max": 50.000,
        "lat_min": 35.0000,
        "lat_max": 70.000,
    }

    target_taxa = load_target_taxon(TARGET_LEVEL)

    # 加载清洗后的数据
    cleaned_dataset = data_clean(
        dataset_path=DATASET_PATH,
        year=YEAR,
        continent=CONTINENT,
        bounding_box=BOUNDING_BOX,
        target_level=TARGET_LEVEL,
        target_taxon=target_taxa,
        negative_sample_ratio=NEGATIVE_SAMPLE_RATIO,
    )

    # 汇总统计每个 ECO_NAME 类别分别包含多少记录
    ecoregion_counts = summarize_ecoregion_counts(cleaned_dataset)
    print(ecoregion_counts.to_string(index=False))

    # 汇总统计每个 ECO_NAME 类别中目标物种分别包含多少记录
    species_ecoregion_counts = summarize_species_counts_by_ecoregion(cleaned_dataset)
    print(species_ecoregion_counts.to_string(index=False))
'''
