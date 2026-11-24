"""基于 WCVP/GIFT 清单生成候选物种表并标准化生活型.

用途：
  基于 WCVP/GIFT 物种清单生成候选物种表，并输出标准化 lifeform。
流程：
  1. 读取 sync/step1_3_0_wcvp/selected_species_from_wcvp_and_GIFT.csv。
  2. 仅读取 family、genus、taxon_name、speciesKey、gbif_status、
     WCVP_TRAIT 和 GIFT_TRAIT。
  3. 仅保留 gbif_status == ACCEPTED 且 speciesKey 非空的记录。
  4. 优先用 GIFT_TRAIT、其次用 WCVP_TRAIT 映射 lifeform。
  5. 仅输出 lifeform 为 tree、shrub、herb 的记录。
  6. 写出 sync/step1_3_combine_species/candidate_species.parquet。
参考文档：
  WCVP/GIFT 预处理输出字段；GBIF speciesKey 字段约定；
  候选物种 lifeform 分类约定。
输入目录与命名：
  sync/step1_3_0_wcvp/selected_species_from_wcvp_and_GIFT.csv。
输出目录与命名：
  sync/step1_3_combine_species/candidate_species.parquet；
  日志写入 sync/step1_3_combine_species/step1_3_combine_species.log。
需配置参数：
  WCVP_INPUT、OUTPUT、OUTPUT_COLUMNS、WCVP_INPUT_COLUMNS、
  LIFEFORM_KEYWORDS。
重要说明：
  读取 WCVP CSV 时 keep_default_na=False，避免把合法字符串代码误当缺失。
  Pollination 相关代码保留为历史兼容参考，当前主流程不再参与输出。
"""

import logging
from pathlib import Path
import sys
import time

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WCVP_INPUT = (
    PROJECT_ROOT
    / "sync"
    / "step1_3_0_wcvp"
    / "selected_species_from_wcvp_and_GIFT.csv"
)
POLL_INPUT = (
    PROJECT_ROOT
    / "sync"
    / ".deprecated"
    / "step1_2_expand_species"
    / "expand_species.parquet"
)
OUTPUT_DIR = PROJECT_ROOT / "sync" / "step1_3_combine_species"
LOG_DIR = OUTPUT_DIR
OUTPUT = OUTPUT_DIR / "candidate_species.parquet"
LOG_FILE = LOG_DIR / "step1_3_combine_species.log"
OUTPUT_COLUMNS = ["family", "genus", "species", "speciesKey", "lifeform"]
WCVP_INPUT_COLUMNS = [
    "family",
    "genus",
    "taxon_name",
    "speciesKey",
    "gbif_status",
    "WCVP_TRAIT",
    "GIFT_TRAIT",
]
WCVP_DTYPE_MAP = {
    "family": str,
    "genus": str,
    "taxon_name": str,
    "speciesKey": str,
    "gbif_status": str,
    "WCVP_TRAIT": str,
    "GIFT_TRAIT": str,
}
LIFEFORM_KEYWORDS = {
    "tree": ("tree",),
    "shrub": ("shrub", "subshrub"),
    "herb": (
        "herb",
        "herbaceous",
        "grass",
        "bamboo",
        "annual",
        "biennial",
        "perennial",
        "geophyte",
        "helophyte",
        "hydrophyte",
        "hydroannual",
        "hydroperennial",
        "hydrogeophyte",
    ),
}


def _configure_logging() -> None:
    """Configure runtime logging without side effects at import time."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger()
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    log_file_path = OUTPUT_DIR / LOG_FILE.name
    file_handler_exists = False

    for handler in root_logger.handlers:
        if (
            isinstance(handler, logging.FileHandler)
            and Path(handler.baseFilename) == log_file_path
        ):
            file_handler_exists = True
            break

    if not file_handler_exists:
        file_handler = logging.FileHandler(log_file_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    if not any(
        isinstance(handler, logging.StreamHandler)
        and not isinstance(handler, logging.FileHandler)
        for handler in root_logger.handlers
    ):
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        root_logger.addHandler(stream_handler)

    root_logger.setLevel(logging.INFO)


def normalize_lifeform_value(value: object) -> str | None:
    """Map a WCVP/GIFT lifeform value to tree, shrub, or herb."""
    if value is None or pd.isna(value):
        return None

    normalized_value = str(value).strip().lower()
    if not normalized_value:
        return None

    for lifeform, keywords in LIFEFORM_KEYWORDS.items():
        if any(keyword in normalized_value for keyword in keywords):
            return lifeform

    return None


def derive_lifeform(row: pd.Series) -> str | None:
    """Derive standardized lifeform, preferring GIFT over WCVP."""
    gift_lifeform = normalize_lifeform_value(row.get("GIFT_TRAIT"))
    if gift_lifeform is not None:
        return gift_lifeform

    return normalize_lifeform_value(row.get("WCVP_TRAIT"))


def load_wcvp_data(wcvp_path: Path) -> pd.DataFrame:
    """Load and filter WCVP data."""
    logging.info("Loading WCVP data from: %s", wcvp_path)
    wcvp_df = pd.read_csv(
        wcvp_path,
        usecols=WCVP_INPUT_COLUMNS,
        dtype=WCVP_DTYPE_MAP,
        keep_default_na=False,
    )
    wcvp_df["speciesKey"] = pd.to_numeric(
        wcvp_df["speciesKey"], errors="coerce"
    ).astype("Int64")

    wcvp_before = len(wcvp_df)
    wcvp_df = wcvp_df[wcvp_df["gbif_status"] == "ACCEPTED"]
    wcvp_after = len(wcvp_df)
    filtered_status = wcvp_before - wcvp_after
    logging.info(
        "Filtered WCVP by gbif_status == ACCEPTED: removed %s rows",
        filtered_status,
    )

    wcvp_before = len(wcvp_df)
    wcvp_df = wcvp_df.dropna(subset=["speciesKey"])
    wcvp_after = len(wcvp_df)
    filtered_null = wcvp_before - wcvp_after
    logging.info(
        "Dropped WCVP rows with null speciesKey: removed %s rows",
        filtered_null,
    )

    wcvp_df["lifeform"] = wcvp_df.apply(derive_lifeform, axis=1)
    wcvp_before = len(wcvp_df)
    wcvp_df = wcvp_df.dropna(subset=["lifeform"])
    filtered_lifeform = wcvp_before - len(wcvp_df)
    logging.info(
        "Dropped WCVP/GIFT rows with unmapped lifeform: removed %s rows",
        filtered_lifeform,
    )

    wcvp_df = wcvp_df.rename(columns={"taxon_name": "species"})
    wcvp_df = wcvp_df[OUTPUT_COLUMNS]

    logging.info("WCVP final count: %s rows", len(wcvp_df))
    return wcvp_df


'''
def load_pollination_data(poll_path: Path) -> pd.DataFrame:
    """Load and filter Pollination data."""
    logging.info("Loading Pollination data from: %s", poll_path)
    poll_df = pd.read_parquet(poll_path, columns=OUTPUT_COLUMNS)

    poll_before = len(poll_df)
    poll_df = poll_df.dropna(subset=["speciesKey"])
    poll_after = len(poll_df)
    filtered_null = poll_before - poll_after
    logging.info(
        "Dropped Pollination rows with null speciesKey: "
        "removed %s rows",
        filtered_null,
    )

    logging.info("Pollination final count: %s rows", len(poll_df))
    return poll_df


def merge_and_deduplicate(
    wcvp_df: pd.DataFrame, poll_df: pd.DataFrame
) -> pd.DataFrame:
    """Merge WCVP and Pollination data, with Pollination prioritized."""
    logging.info("PHASE: MERGE AND DEDUPLICATE")
    combined = pd.concat([poll_df, wcvp_df], ignore_index=True)
    logging.info("Combined dataframe size: %s rows", len(combined))

    before_dedup = len(combined)
    combined = combined.drop_duplicates(
        subset=["speciesKey"], keep="first"
    )
    after_dedup = len(combined)
    duplicates_removed = before_dedup - after_dedup
    logging.info(
        "Removed %s duplicate rows by speciesKey "
        "(Pollination prioritized)",
        duplicates_removed,
    )

    return combined
'''


def main() -> None:
    """Main entry point."""
    _configure_logging()

    if not WCVP_INPUT.exists():
        logging.error("WCVP/GIFT input file not found: %s", WCVP_INPUT)
        sys.exit(1)

    start_time = time.monotonic()
    try:
        wcvp_df = load_wcvp_data(WCVP_INPUT)
        # Pollination candidates are disabled; the active table uses
        # lifeforms derived from WCVP/GIFT.
        # if not POLL_INPUT.exists():
        #     logging.error("Pollination input missing: %s", POLL_INPUT)
        #     sys.exit(1)
        # poll_df = load_pollination_data(POLL_INPUT)
        # combined_df = merge_and_deduplicate(wcvp_df, poll_df)

        wcvp_df[OUTPUT_COLUMNS].to_parquet(OUTPUT, index=False)
        logging.info("✓ Candidate species written to: %s", OUTPUT)
        logging.info("Total rows in output: %s", len(wcvp_df))

        logging.info(
            "Total execution time: %.2f seconds", time.monotonic() - start_time
        )
    except Exception as exc:
        logging.error("Unexpected error: %s", exc, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
