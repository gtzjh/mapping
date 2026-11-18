"""生成致敏物种 speciesKey 映射表.

用途：
从 Allergen.org 过敏原记录中筛选 Airway 暴露记录，并生成致敏物种
speciesKey 映射表。

核心流程：
1. 读取 `sync/step2_1_allergen_query/allergen_data.csv`
2. 筛选 `route_of_allergen_exposure == "Airway"` 的记录
3. 删除 `allergenicity` 为空或仅为缺失占位文本的记录
4. 使用 GBIF 规范化 `species_name`，并将原名和规范名写到
   `sync/step2_2_fetch_allergenic_speciesKey/allergen_data_explicit.csv`
5. 提取 Airway 记录中的 `normalized_species_name` 列表
6. 从候选物种表按规范名匹配并导出，输入为
   `sync/step1_3_combine_species/candidate_species.parquet`，输出为
   `sync/step2_2_fetch_allergenic_speciesKey/allergen_data_speciesKey.csv`

参考文档：
- Allergen.org 过敏原记录字段

输入：
- `sync/step2_1_allergen_query/allergen_data.csv`
- `sync/step1_3_combine_species/candidate_species.parquet`

输出：
- `sync/step2_2_fetch_allergenic_speciesKey/allergen_data_explicit.csv`
目录 `sync/step2_2_fetch_allergenic_speciesKey/` 下的
`allergen_data_speciesKey.csv` 和
`step2_2_fetch_allergenic_speciesKey.log`。

需配置参数：
- `AIRWAY_ROUTE_VALUE`
- `EMPTY_ALLERGENICITY_PATTERN`
- `GBIF_KINGDOM`

注意：
仅筛选 route_of_allergen_exposure 是 Airway 的记录作为致敏植物；GBIF
规范化失败时保留原始物种名。
"""

import logging
from pathlib import Path

import pandas as pd
from pygbif import species

# 项目根目录，默认值为当前脚本的上级目录。
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# 同步数据目录，默认值为项目根目录下的 sync。
DATA_DIR = PROJECT_ROOT / "sync"
# 本步骤输出目录，默认值为 sync/step2_2_fetch_allergenic_speciesKey。
OUTPUT_DIR = DATA_DIR / "step2_2_fetch_allergenic_speciesKey"
# Allergen.org 过敏原记录输入 CSV。
ALLERGEN_DATA_PATH = DATA_DIR / "step2_1_allergen_query" / "allergen_data.csv"
# 候选物种目录输入 Parquet。
SPECIES_CATALOG_PATH = (
    DATA_DIR / "step1_3_combine_species" / "candidate_species.parquet"
)
# 筛选后的 Airway 过敏原记录输出 CSV，保留原文件名以兼容下游流程。
EXPLICIT_OUTPUT_PATH = OUTPUT_DIR / "allergen_data_explicit.csv"
# 致敏物种 speciesKey 映射输出 CSV。
SPECIES_KEY_OUTPUT_PATH = OUTPUT_DIR / "allergen_data_speciesKey.csv"
# Allergen.org 暴露途径字段名称。
ROUTE_OF_ALLERGEN_EXPOSURE_COLUMN = "route_of_allergen_exposure"
# Allergen.org 致敏性说明字段名称。
ALLERGENICITY_COLUMN = "allergenicity"
# 作为致敏植物来源的暴露途径取值。
AIRWAY_ROUTE_VALUE = "Airway"
# 整项匹配缺失占位文本，忽略大小写，允许末尾的句号或感叹号。
EMPTY_ALLERGENICITY_PATTERN = (
    r"(?i)(?:no\s+data(?:\s+found)?|"
    r"not\s+(?:provided|available)|n/?a|unknown|none)[.!]?"
)
# GBIF 学名匹配限定的界，默认值为 Plantae。
GBIF_KINGDOM = "Plantae"

OUTPUT_COLUMNS = ["family", "genus", "speciesKey", "species"]


# ====================================================================
LOG_DIR = OUTPUT_DIR
LOG_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE_PATH = LOG_DIR / "step2_2_fetch_allergenic_speciesKey.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE_PATH, mode="a", encoding="utf-8"),
        logging.StreamHandler(),
    ],
    force=True,
)
logger = logging.getLogger(__name__)
# ====================================================================


def _get_gbif_usage_data(backbone_result: object) -> dict | None:
    """从 GBIF name_backbone 响应中提取学名使用记录."""
    if not isinstance(backbone_result, dict):
        return None
    usage_data = backbone_result.get("usage", backbone_result)
    return usage_data if isinstance(usage_data, dict) else None


def _get_gbif_species_key(
    backbone_result: object, usage_data: dict
) -> int | str | None:
    """从 GBIF 结果中取得种级 key，优先使用直接的 speciesKey."""
    species_key = usage_data.get("speciesKey")
    if species_key is not None:
        return species_key

    classification_sets = []
    if isinstance(backbone_result, dict):
        classification_sets.append(backbone_result.get("classification"))
    classification_sets.append(usage_data.get("classification"))
    for classification in classification_sets:
        if not isinstance(classification, list):
            continue
        for taxon in classification:
            if not isinstance(taxon, dict) or taxon.get("rank") != "SPECIES":
                continue
            species_key = taxon.get("key")
            if species_key is not None:
                return species_key

    return None


def _request_species_usage(species_name: str) -> tuple[bool, object]:
    """Request species usage and retain distinct fallback outcomes."""
    backbone_result = species.name_backbone(species_name, kingdom=GBIF_KINGDOM)
    usage_data = _get_gbif_usage_data(backbone_result)
    if usage_data is None:
        logger.info(
            "GBIF normalization fallback: '%s' kept "
            "(invalid backbone response)",
            species_name,
        )
        return False, None

    species_key = _get_gbif_species_key(backbone_result, usage_data)
    if species_key is None:
        logger.info(
            "GBIF normalization fallback: '%s' kept (no species-level key)",
            species_name,
        )
        return False, None

    return True, species.name_usage(key=int(species_key))


def normalize_species_name(species_name: object) -> object:
    """用 GBIF 规范化学名；无法确认种级接受名时保留原值."""
    if not isinstance(species_name, str) or not species_name.strip():
        return species_name

    try:
        has_species_usage, species_usage = _request_species_usage(species_name)
    except Exception as exc:
        logger.warning(
            "GBIF normalization fallback: '%s' kept after request failure: %s",
            species_name,
            exc,
            exc_info=True,
        )
        return species_name

    if not has_species_usage:
        return species_name

    if not isinstance(species_usage, dict):
        logger.info(
            "GBIF normalization fallback: '%s' kept "
            "(invalid species response)",
            species_name,
        )
        return species_name
    status = species_usage.get("taxonomicStatus") or species_usage.get(
        "status"
    )
    canonical_name = species_usage.get("canonicalName")
    if (
        species_usage.get("rank") == "SPECIES"
        and status == "ACCEPTED"
        and isinstance(canonical_name, str)
        and canonical_name.strip()
    ):
        normalized_name = canonical_name.strip()
        logger.info(
            "GBIF normalization succeeded: '%s' -> '%s'",
            species_name,
            normalized_name,
        )
        return normalized_name

    logger.info(
        "GBIF normalization fallback: '%s' kept (no accepted species result)",
        species_name,
    )
    return species_name


def main() -> None:
    """执行数据处理主流程."""
    # 读取致敏蛋白原始数据。
    allergen_df = pd.read_csv(ALLERGEN_DATA_PATH, encoding="utf-8")
    original_row_count = len(allergen_df)
    if ROUTE_OF_ALLERGEN_EXPOSURE_COLUMN not in allergen_df.columns:
        raise ValueError(
            f"Required column missing from {ALLERGEN_DATA_PATH}: "
            f"{ROUTE_OF_ALLERGEN_EXPOSURE_COLUMN}"
        )
    if ALLERGENICITY_COLUMN not in allergen_df.columns:
        raise ValueError(
            f"Required column missing from {ALLERGEN_DATA_PATH}: "
            f"{ALLERGENICITY_COLUMN}"
        )

    airway_allergen_df = allergen_df[
        allergen_df[ROUTE_OF_ALLERGEN_EXPOSURE_COLUMN] == AIRWAY_ROUTE_VALUE
    ].copy()
    normalized_allergenicity = (
        airway_allergen_df[ALLERGENICITY_COLUMN]
        .fillna("")
        .astype(str)
        .str.strip()
    )
    missing_allergenicity = normalized_allergenicity.eq("") | (
        normalized_allergenicity.str.fullmatch(
            EMPTY_ALLERGENICITY_PATTERN, na=False
        )
    )
    removed_allergenicity_count = int(missing_allergenicity.sum())
    airway_allergen_df = airway_allergen_df.loc[~missing_allergenicity].copy()

    logger.info("Original allergen rows: %s", original_row_count)
    logger.info(
        "Airway allergen rows before allergenicity filtering: %s",
        len(normalized_allergenicity),
    )
    logger.info(
        "Removed empty allergenicity rows: %s", removed_allergenicity_count
    )
    logger.info(
        "Airway allergen rows after allergenicity filtering: %s",
        len(airway_allergen_df),
    )

    source_species_names = airway_allergen_df["species_name"]
    unique_species_names = (
        source_species_names.loc[
            source_species_names.notna()
            & source_species_names.astype(str).str.strip().ne("")
        ]
        .drop_duplicates()
        .tolist()
    )
    normalized_species_names = {
        species_name: normalize_species_name(species_name)
        for species_name in unique_species_names
    }
    normalized_name_series = source_species_names.map(normalized_species_names)
    airway_allergen_df["normalized_species_name"] = (
        normalized_name_series.where(
            normalized_name_series.notna(), source_species_names
        )
    )
    normalized_name_count = sum(
        normalized_name != source_name
        for source_name, normalized_name in normalized_species_names.items()
    )
    logger.info(
        "GBIF-normalized species names: %s of %s",
        normalized_name_count,
        len(unique_species_names),
    )

    # 保存筛选后的 Airway 过敏原记录，保留文件名以兼容下游流程。
    airway_allergen_df.to_csv(
        EXPLICIT_OUTPUT_PATH, index=False, encoding="utf-8"
    )

    # 提取 Airway 记录对应的物种名列表。
    allergenic_species_list = (
        airway_allergen_df["normalized_species_name"]
        .dropna()
        .astype(str)
        .drop_duplicates()
        .tolist()
    )

    # 读取物种目录并匹配目标物种的 speciesKey 信息。
    species_catalog_df = pd.read_parquet(
        SPECIES_CATALOG_PATH, columns=OUTPUT_COLUMNS
    )
    species_key_df = species_catalog_df[
        species_catalog_df["species"].isin(allergenic_species_list)
    ][OUTPUT_COLUMNS].reset_index(drop=True)

    # 保存目标致敏植物的 speciesKey 结果表。
    species_key_df.to_csv(
        SPECIES_KEY_OUTPUT_PATH, index=False, encoding="utf-8"
    )

    # 输出本次处理统计信息。
    logger.info("Processed rows: %s", len(airway_allergen_df))
    logger.info("Airway species count: %s", len(allergenic_species_list))
    logger.info("Saved speciesKey rows: %s", len(species_key_df))


if __name__ == "__main__":
    main()
