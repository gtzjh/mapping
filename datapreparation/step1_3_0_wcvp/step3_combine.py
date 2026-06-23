# 用途：
#   合并 WCVP 与 GIFT 已分类生活型数据，生成 GBIF 验证用中间缓存。
# 流程：
#   读取两份已分类 CSV 并校验列；合并后按 family/genus/taxon_name 去重；
#   为每行生成 row_hash；写出 WCVP_combined.csv。
# 参考文档：
#   datapreparation/step1_3_0_wcvp/README.md；
#   datapreparation/step1_3_0_wcvp/README_WCVP.xlsx。
# 输入目录与命名：
#   sync/step1_3_0_wcvp/classified_lifeform_from_wcvp.csv；
#   sync/step1_3_0_wcvp/classified_lifeform_from_GIFT.csv。
# 输出目录与命名：
#   sync/step1_3_0_wcvp/WCVP_combined.csv。
# 需配置参数：
#   CLASSIFIED_INPUT_PATH、GIFT_CLASSIFIED_INPUT_PATH、CACHE_PATH。
# 重要说明：
#   row_hash 基于业务字段生成，供 step4 断点续传识别已处理记录。

from pathlib import Path
import hashlib
import logging

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "sync" / "step1_3_0_wcvp"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler()],
    force=True,
)

CLASSIFIED_INPUT_PATH = DATA_DIR / "classified_lifeform_from_wcvp.csv"
GIFT_CLASSIFIED_INPUT_PATH = DATA_DIR / "classified_lifeform_from_GIFT.csv"
CACHE_PATH = DATA_DIR / "WCVP_combined.csv"
LOGGER = logging.getLogger(__name__)


def _load_and_validate_csv(
    path: Path,
    required_columns: set[str],
    select_columns: list[str],
    rename_map: dict[str, str],
) -> pd.DataFrame:
    """读取 CSV，校验必要列，选取子集并重命名。"""
    df = pd.read_csv(path, encoding="utf-8")
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise KeyError(f"缺少必要列: {sorted(missing_columns)}，文件: {path}")
    return df.loc[:, select_columns].copy().rename(columns=rename_map)


def load_wcvp_classified_part(path: Path) -> pd.DataFrame:
    """读取 step1 输出。"""
    return _load_and_validate_csv(
        path,
        required_columns={"family", "genus", "taxon_name", "lifeform_description"},
        select_columns=["family", "genus", "taxon_name", "lifeform_description"],
        rename_map={"lifeform_description": "WCVP_TRAIT"},
    )


def load_gift_classified_part(path: Path) -> pd.DataFrame:
    """读取 step2 输出。"""
    return _load_and_validate_csv(
        path,
        required_columns={"family", "genus", "taxon_name", "lifeform_description", "lifeform_category"},
        select_columns=["family", "genus", "taxon_name", "lifeform_description", "lifeform_category"],
        rename_map={"lifeform_description": "WCVP_TRAIT", "lifeform_category": "GIFT_TRAIT"},
    )


def build_final_target_list(
    wcvp_df: pd.DataFrame, gift_df: pd.DataFrame
) -> pd.DataFrame:
    """合并两部分并按物种唯一键去重。"""
    merged_df = pd.concat([wcvp_df, gift_df], ignore_index=True)
    merged_df.dropna(subset=["family", "genus", "taxon_name"], inplace=True)

    merged_df["family"] = merged_df["family"].astype(str).str.strip()
    merged_df["genus"] = merged_df["genus"].astype(str).str.strip()
    merged_df["taxon_name"] = merged_df["taxon_name"].astype(str).str.strip()

    final_df = merged_df.drop_duplicates(
        subset=["family", "genus", "taxon_name"], keep="first"
    ).copy()
    final_df.sort_values(by=["family", "genus", "taxon_name"], inplace=True)
    return final_df


def _generate_hash(row: pd.Series, columns: list[str]) -> str:
    """基于行内全部业务字段生成短哈希编码。"""
    payload = "|".join(
        f"{col}={'' if pd.isna(row.get(col)) else str(row.get(col))}"
        for col in columns
    )
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=8).hexdigest()


def build_hash_index(df: pd.DataFrame) -> pd.DataFrame:
    """为数据生成 row_hash 列，并将其设置为索引。"""
    indexed_df = df.copy()
    source_columns = list(indexed_df.columns)
    indexed_df["row_hash"] = indexed_df.apply(
        lambda row: _generate_hash(row, source_columns), axis=1
    )
    indexed_df.set_index("row_hash", inplace=True, drop=True)
    return indexed_df


if __name__ == "__main__":
    if not CLASSIFIED_INPUT_PATH.exists():
        raise FileNotFoundError(f"未找到输入文件: {CLASSIFIED_INPUT_PATH}")
    if not GIFT_CLASSIFIED_INPUT_PATH.exists():
        raise FileNotFoundError(f"未找到输入文件: {GIFT_CLASSIFIED_INPUT_PATH}")

    wcvp_classified_part = load_wcvp_classified_part(CLASSIFIED_INPUT_PATH)
    gift_classified_part = load_gift_classified_part(GIFT_CLASSIFIED_INPUT_PATH)
    final_species_df = build_final_target_list(wcvp_classified_part, gift_classified_part)
    final_species_df = build_hash_index(final_species_df)

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    final_species_df.to_csv(CACHE_PATH, index=True)

    LOGGER.info("wcvp_classified_part rows: %s", len(wcvp_classified_part))
    LOGGER.info("gift_classified_part rows: %s", len(gift_classified_part))
    LOGGER.info("final_species_df rows: %s", len(final_species_df))
    LOGGER.info("cache saved to: %s", CACHE_PATH)
