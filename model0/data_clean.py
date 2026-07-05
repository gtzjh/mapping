"""model0 全局数据清理、可选负样本下采样与辅助属性拼接。

本模块负责在单个目标分类器的数据划分前完成共享预处理：读取 Step7
parquet 数据、按年份文件和记录字段/大洲/经纬度筛选，并可在物种级模型中
按候选物种 ``lifeform`` 先限制训练池。清理阶段会基于当前完整目标池创建
临时 ``label``，将目标池记录全部保留；当 ``negative_sample_ratio`` 为整数
时，再按目标记录数倍数对背景记录做分层下采样。当
``negative_sample_ratio=None`` 时，不进行负样本下采样，保留当前清理池中的
全部目标和背景记录。同属背景记录在采样模式下默认仍参与下采样，可通过
``exclude_target_genus=True`` 将其全部保留并仅下采样不同属背景记录。
下采样或完整保留后，按 ``id`` 从 Step9 年度生态区汇总文件拼接
``ECO_NAME``、``BIOME_NAME``、``REALM``，并补充候选物种 ``lifeform``。
返回数据不包含临时 ``label`` 列，后续每个 taxon 的训练标签由
``data_loader`` 单独生成。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from utils import Sampler


logger = logging.getLogger(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler()],
    )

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


BACKGROUND_LABEL = "background"  # 负样本统一标签
RECORD_THRESHOLD = 3             # 保留物种的最低记录数量
NEGATIVE_SAMPLE_RATIO = 5        # 下采样比例
RANDOM_STATE = 0                 # 默认随机种子，用来控制下采样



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


def read_parquet_files(dataset_path: Path | str, year: list[int] | tuple[int, ...] | None = None) -> pd.DataFrame:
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
    year: list[int] | tuple[int, ...] | None = None,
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


def drop_sparse_taxa(
    dataset: pd.DataFrame,
    *,
    target_level: TargetLevel,
    record_threshold: int,
) -> pd.DataFrame:
    """Drop taxa whose record count is less than or equal to the threshold."""

    level_col = {
        TARGET_LEVEL_SPECIES: SPECIES_COLUMN,
        TARGET_LEVEL_GENUS: GENUS_COLUMN,
        TARGET_LEVEL_FAMILY: FAMILY_COLUMN,
    }[target_level]

    if dataset.empty:
        logger.warning(
            "drop_sparse_taxa dropped 0 %s taxa "
            "(0.00%% of 0 total %s taxa) and 0 records "
            "(0.00%% of 0 total records).",
            target_level,
            target_level,
        )
        return dataset.copy()

    taxon_counts = dataset[level_col].value_counts(dropna=False)
    kept_taxa = taxon_counts.loc[taxon_counts > record_threshold].index
    filtered = dataset.loc[dataset[level_col].isin(kept_taxa)].copy().sort_index()

    total_taxa = len(taxon_counts)
    dropped_taxa = total_taxa - len(kept_taxa)
    total_records = len(dataset)
    dropped_records = total_records - len(filtered)
    dropped_taxa_ratio = dropped_taxa / total_taxa * 100 if total_taxa else 0.0
    dropped_record_ratio = (
        dropped_records / total_records * 100 if total_records else 0.0
    )
    logger.info(
        "drop_sparse_taxa dropped %s %s taxa "
        "(%.2f%% of %s total %s taxa) and %s records "
        "(%.2f%% of %s total records).",
        dropped_taxa,
        target_level,
        dropped_taxa_ratio,
        total_taxa,
        target_level,
        dropped_records,
        dropped_record_ratio,
        total_records,
    )
    return filtered


def data_clean(
    dataset_path: Path | str,
    year: list[int] | tuple[int, ...] | None = None,
    continent: str | list[str] | tuple[str, ...] | set[str] | None = None,
    bounding_box: dict[str, float | None] | None = None,
    *,
    target_level: TargetLevel,
    target_taxon: str | list[str] | tuple[str, ...],
    negative_sample_ratio: int | None = None,
    negative_stratified_col: str = SPECIES_COLUMN,
    exclude_target_genus: bool = False,
    random_state: int = RANDOM_STATE,
    lifeform: str | None = None,
    record_threshold: int = RECORD_THRESHOLD,
) -> pd.DataFrame:
    """读取、清理并拼接生态区信息。

    Args:
        dataset_path: Step7 parquet 文件或目录路径。
        year: 需要读取的年份列表；为 ``None`` 时读取全部年份。
        continent: 需要保留的大洲名称；为 ``None`` 时不按大洲筛选。
        bounding_box: 经纬度筛选边界，键为 ``lon_min``、``lon_max``、
            ``lat_min`` 和 ``lat_max``；值为 ``None`` 的边界不生效。
        target_level: 用于创建临时标签和稀疏 taxon 过滤的分类级别。
        target_taxon: 需要标记为目标样本的 taxon 名称。
        negative_sample_ratio: 背景负样本下采样到目标记录数的倍数；为 ``None``
            时不进行下采样并保留全部背景记录。默认值为 ``None``。
        negative_stratified_col: 负样本分层下采样使用的列名。
        exclude_target_genus: 是否保留目标属内背景记录并仅下采样其他背景记录。
        random_state: 全局负样本下采样随机种子；默认值 0 可保持清理结果可复现。
        lifeform: 候选物种生活型筛选条件；显式传入时会在创建标签和负样本
            下采样前限制候选物种池。
        record_threshold: 稀疏 taxon 记录数阈值；会在创建标签和下采样前
            删除当前 ``target_level`` 下记录数小于等于该阈值的 taxon，
            默认值 3 会删除单记录 taxon。

    Returns:
        无临时 ``label`` 列的下采样数据。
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

    dataset = drop_sparse_taxa(
        dataset,
        target_level=target_level,
        record_threshold=record_threshold,
    )
    dataset = create_y_label(
        dataset,
        target_level,
        target_taxon,
    )
    if negative_sample_ratio is None:
        sampled_dataset = dataset
    else:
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


if __name__ == "__main__":
    from taxon_config import load_target_taxon

    dataset_path = Path("sync/step7_after_GEE/")
    year = (2024,)
    continent = ("Europe",)
    target_level: Literal["species", "genus"] = "genus"
    negative_sample_ratio = None
    exclude_target_genus = False
    record_threshold = 100
    bounding_box: dict[str, float | None] = {
        "lon_min": -10.000,
        "lon_max": 50.000,
        "lat_min": 35.0000,
        "lat_max": 70.000,
    }

    for lifeform, target_taxa in load_target_taxon(target_level).items():

        cleaned_dataset = data_clean(
            dataset_path=dataset_path,
            year=year,
            continent=continent,
            bounding_box=bounding_box,
            target_level=target_level,
            target_taxon=target_taxa,
            lifeform=lifeform,
            negative_sample_ratio=negative_sample_ratio,
            exclude_target_genus=exclude_target_genus,
            record_threshold=record_threshold,
        )

        genus_counts = (
            cleaned_dataset[GENUS_COLUMN]
            .value_counts()
            .rename_axis(GENUS_COLUMN)
            .reset_index(name="count")
        )
        output_path = Path(f"{lifeform}.csv")
        genus_counts.to_csv(output_path, index=False)
        print(f"Wrote {output_path} with {len(genus_counts)} genus rows.")
