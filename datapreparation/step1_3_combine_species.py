"""
用途：
  合并 WCVP/GIFT 与 Pollination 扩展物种清单，生成候选物种表。
流程：
  1. 读取 sync/step1_3_0_wcvp/selected_species_from_wcvp_and_GIFT.csv。
  2. 读取 sync/step1_2_expand_species/expand_species.parquet。
  3. WCVP 仅保留 gbif_status == ACCEPTED 且 speciesKey 非空的记录。
  4. Pollination 仅保留 speciesKey 非空的记录。
  5. Pollination 优先拼接，按 speciesKey 去重后写出候选表。
参考文档：
  WCVP/GIFT 预处理输出字段；GBIF speciesKey 字段约定。
输入目录与命名：
  sync/step1_3_0_wcvp/selected_species_from_wcvp_and_GIFT.csv；
  sync/step1_2_expand_species/expand_species.parquet。
输出目录与命名：
  sync/step1_3_combine_species/candidate_species.parquet；
  日志写入 sync/step1_3_combine_species/step1_3_combine_species.log。
需配置参数：
  WCVP_INPUT、POLL_INPUT、OUTPUT、OUTPUT_COLUMNS。
重要说明：
  读取 WCVP CSV 时 keep_default_na=False，避免把合法字符串代码误当缺失。
"""

import logging
import sys
import time
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
WCVP_INPUT = PROJECT_ROOT / "sync" / "step1_3_0_wcvp" / "selected_species_from_wcvp_and_GIFT.csv"
POLL_INPUT = PROJECT_ROOT / "sync" / "step1_2_expand_species" / "expand_species.parquet"
OUTPUT_DIR = PROJECT_ROOT / "sync" / "step1_3_combine_species"
LOG_DIR = OUTPUT_DIR
OUTPUT = OUTPUT_DIR / "candidate_species.parquet"
LOG_FILE = LOG_DIR / "step1_3_combine_species.log"
OUTPUT_COLUMNS = ["family", "genus", "species", "speciesKey"]


LOG_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler(LOG_FILE, encoding="utf-8"), logging.StreamHandler()],
)


def load_wcvp_data(wcvp_path: Path) -> pd.DataFrame:
    """Load and filter WCVP data."""
    logging.info("Loading WCVP data from: %s", wcvp_path)
    wcvp_df = pd.read_csv(
        wcvp_path,
        usecols=["family", "genus", "taxon_name", "speciesKey", "gbif_status"],
        dtype={"family": str, "genus": str, "taxon_name": str, "speciesKey": "Int64", "gbif_status": str},
        keep_default_na=False,
    )

    wcvp_before = len(wcvp_df)
    wcvp_df = wcvp_df[wcvp_df["gbif_status"] == "ACCEPTED"]
    wcvp_after = len(wcvp_df)
    filtered_status = wcvp_before - wcvp_after
    logging.info("Filtered WCVP by gbif_status == ACCEPTED: removed %s rows", filtered_status)

    wcvp_before = len(wcvp_df)
    wcvp_df = wcvp_df.dropna(subset=["speciesKey"])
    wcvp_after = len(wcvp_df)
    filtered_null = wcvp_before - wcvp_after
    logging.info("Dropped WCVP rows with null speciesKey: removed %s rows", filtered_null)

    wcvp_df = wcvp_df.rename(columns={"taxon_name": "species"})
    wcvp_df["scientificName"] = None
    wcvp_df = wcvp_df[OUTPUT_COLUMNS]

    logging.info("WCVP final count: %s rows", len(wcvp_df))
    return wcvp_df


def load_pollination_data(poll_path: Path) -> pd.DataFrame:
    """Load and filter Pollination data."""
    logging.info("Loading Pollination data from: %s", poll_path)
    poll_df = pd.read_parquet(poll_path, columns=OUTPUT_COLUMNS)

    poll_before = len(poll_df)
    poll_df = poll_df.dropna(subset=["speciesKey"])
    poll_after = len(poll_df)
    filtered_null = poll_before - poll_after
    logging.info("Dropped Pollination rows with null speciesKey: removed %s rows", filtered_null)

    logging.info("Pollination final count: %s rows", len(poll_df))
    return poll_df


def merge_and_deduplicate(wcvp_df: pd.DataFrame, poll_df: pd.DataFrame) -> pd.DataFrame:
    """Merge WCVP and Pollination data, with Pollination prioritized."""
    logging.info("PHASE: MERGE AND DEDUPLICATE")
    combined = pd.concat([poll_df, wcvp_df], ignore_index=True)
    logging.info("Combined dataframe size: %s rows", len(combined))

    before_dedup = len(combined)
    combined = combined.drop_duplicates(subset=["speciesKey"], keep="first")
    after_dedup = len(combined)
    duplicates_removed = before_dedup - after_dedup
    logging.info("Removed %s duplicate rows by speciesKey (Pollination prioritized)", duplicates_removed)

    return combined


def main() -> None:
    """Main entry point."""
    if not WCVP_INPUT.exists():
        logging.error("WCVP input file not found: %s", WCVP_INPUT)
        sys.exit(1)

    if not POLL_INPUT.exists():
        logging.error("Pollination input file not found: %s", POLL_INPUT)
        sys.exit(1)

    start_time = time.monotonic()
    try:
        wcvp_df = load_wcvp_data(WCVP_INPUT)
        poll_df = load_pollination_data(POLL_INPUT)
        combined_df = merge_and_deduplicate(wcvp_df, poll_df)
        print(combined_df)

        combined_df[OUTPUT_COLUMNS].to_parquet(OUTPUT, index=False)
        logging.info("✓ Candidate species written to: %s", OUTPUT)
        logging.info("Total rows in output: %s", len(combined_df))

        elapsed_time = time.monotonic() - start_time
        logging.info("Total execution time: %.2f seconds", elapsed_time)
    except Exception as exc:
        logging.error("Unexpected error: %s", exc, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
