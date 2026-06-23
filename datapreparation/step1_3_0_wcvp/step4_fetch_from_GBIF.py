# 用途：
#   通过 GBIF 物种名查询验证 WCVP/GIFT 合并清单，生成最终候选物种 CSV。
# 流程：
#   读取 sync/step1_3_0_wcvp/WCVP_combined.csv；读取已有输出以支持断点续传；
#   并发查询 GBIF accepted speciesKey；逐行追加明确应答结果。
# 参考文档：
#   datapreparation/step1_3_0_wcvp/README.md；
#   datapreparation/step1_3_0_wcvp/README_WCVP.xlsx。
# 输入目录与命名：
#   sync/step1_3_0_wcvp/WCVP_combined.csv。
# 输出目录与命名：
#   sync/step1_3_0_wcvp/selected_species_from_wcvp_and_GIFT.csv。
# 需配置参数：
#   CACHE_PATH、OUTPUT_PATH、MAX_WORKERS、_GBIF_RETRY_KWARGS。
# 重要说明：
#   gbif_status 为 None 的网络失败记录不写入，后续运行会继续重试。

from pathlib import Path
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import pandas as pd
from pygbif import species
from tenacity import before_sleep_log, retry, stop_after_attempt, wait_exponential


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "sync" / "step1_3_0_wcvp"
CACHE_PATH = DATA_DIR / "WCVP_combined.csv"
OUTPUT_PATH = DATA_DIR / "selected_species_from_wcvp_and_GIFT.csv"
CSV_LOCK = threading.Lock()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler()],
    force=True,
)

LOGGER = logging.getLogger(__name__)
MAX_WORKERS = 100


_GBIF_RETRY_KWARGS: dict[str, Any] = dict(
    stop=stop_after_attempt(6),
    wait=wait_exponential(
        multiplier=2,
        min=2,
        max=10,
    ),
    before_sleep=before_sleep_log(LOGGER, logging.WARNING),
    reraise=True,
)


@retry(**_GBIF_RETRY_KWARGS)
def _gbif_name_backbone(species_name: str) -> dict[str, Any]:
    """调用 GBIF name_backbone，失败时按 tenacity 策略重试。"""
    return species.name_backbone(species_name, kingdom="Plantae")


@retry(**_GBIF_RETRY_KWARGS)
def _gbif_name_usage(usage_key: int) -> dict[str, Any]:
    """调用 GBIF name_usage，失败时按 tenacity 策略重试。"""
    return species.name_usage(key=usage_key)


def resolve_accepted_species_in_gbif(species_name: str) -> tuple[int | None, str | None]:
    """解析单个物种名到 GBIF accepted speciesKey 与状态。"""
    normalized_name = species_name.strip()
    if not normalized_name:
        LOGGER.warning("GBIF lookup skipped: empty species name")
        return None, None

    try:
        backbone_result = _gbif_name_backbone(normalized_name)
    except Exception as exc:
        LOGGER.exception("GBIF backbone lookup failed for '%s': %s", normalized_name, exc)
        return None, None

    usage_data = (
        backbone_result.get("usage")
        if isinstance(backbone_result.get("usage"), dict)
        else backbone_result
    )
    if not isinstance(usage_data, dict):
        LOGGER.warning("GBIF backbone returned invalid payload for '%s': %s", normalized_name, type(backbone_result))
        return None, None

    rank = usage_data.get("rank")
    status = usage_data.get("taxonomicStatus") or usage_data.get("status")
    usage_key = usage_data.get("usageKey") or usage_data.get("key")
    accepted_key = usage_data.get("acceptedUsageKey") or usage_data.get("acceptedKey")

    if status == "ACCEPTED" and rank == "SPECIES" and usage_key is not None:
        LOGGER.info(
            "Success: '%s', speciesKey=%s, status=ACCEPTED, rank=SPECIES",
            normalized_name,
            usage_key,
        )
        return int(usage_key), "ACCEPTED"

    synonym_like_status = {
        "SYNONYM",
        "HETEROTYPIC_SYNONYM",
        "HOMOTYPIC_SYNONYM",
        "PROPARTE_SYNONYM",
        "MISAPPLIED",
    }
    should_follow_accepted = (
        accepted_key is not None
        or usage_data.get("synonym") is True
        or status in synonym_like_status
    )
    if not should_follow_accepted:
        return None, status

    if accepted_key is None and usage_key is not None:
        try:
            usage_lookup = _gbif_name_usage(int(usage_key))
        except Exception as exc:
            LOGGER.exception(
                "GBIF name_usage failed for synonym usage_key=%s, name='%s': %s",
                usage_key,
                normalized_name,
                exc,
            )
            usage_lookup = {}
        if isinstance(usage_lookup, dict):
            accepted_key = usage_lookup.get("acceptedKey") or usage_lookup.get("acceptedUsageKey")

    if accepted_key is None:
        return None, status

    try:
        accepted_lookup = _gbif_name_usage(int(accepted_key))
    except Exception as exc:
        LOGGER.exception(
            "GBIF accepted usage lookup failed: name='%s', accepted_key=%s, error=%s",
            normalized_name,
            accepted_key,
            exc,
        )
        return None, status

    if not isinstance(accepted_lookup, dict):
        LOGGER.warning(
            "GBIF accepted usage payload invalid: name='%s', accepted_key=%s, payload_type=%s",
            normalized_name,
            accepted_key,
            type(accepted_lookup),
        )
        return None, status

    accepted_rank = accepted_lookup.get("rank")
    accepted_status = accepted_lookup.get("taxonomicStatus") or accepted_lookup.get("status")
    accepted_species_key = (
        accepted_lookup.get("speciesKey")
        or accepted_lookup.get("key")
        or accepted_lookup.get("usageKey")
    )
    if accepted_status == "ACCEPTED" and accepted_rank == "SPECIES" and accepted_species_key is not None:
        LOGGER.info(
            "Success: '%s', speciesKey=%s, status=ACCEPTED, rank=SPECIES",
            normalized_name,
            accepted_species_key,
        )
        return int(accepted_species_key), "ACCEPTED"

    return None, accepted_status


def load_completed_hashes(output_path: Path) -> set[str]:
    """读取已有输出 CSV，返回已处理的 row_hash 集合。"""
    if not output_path.exists():
        return set()
    try:
        df = pd.read_csv(output_path, usecols=["row_hash"])
        return set(df["row_hash"].dropna().astype(str))
    except Exception as exc:
        LOGGER.warning("Failed to load completed hashes from %s: %s", output_path, exc)
        return set()


def append_result_row(row_dict: dict) -> None:
    """在线程锁保护下追加一行结果到输出 CSV。"""
    write_header = not OUTPUT_PATH.exists() or OUTPUT_PATH.stat().st_size == 0
    with CSV_LOCK:
        pd.DataFrame([row_dict]).to_csv(
            OUTPUT_PATH, mode="a", header=write_header, index=False
        )


def main() -> None:
    """并发查询 GBIF，逐行追加结果到输出 CSV（支持断点续传）。"""
    if not CACHE_PATH.exists():
        raise FileNotFoundError(f"未找到输入缓存文件: {CACHE_PATH}")

    df = pd.read_csv(CACHE_PATH, index_col="row_hash")
    
    completed = load_completed_hashes(OUTPUT_PATH)
    pending_df = df.loc[~df.index.isin(completed)]

    total = len(df)
    completed_count = len(completed)
    pending_count = len(pending_df)

    LOGGER.info(
        "GBIF verification: total=%d, already_completed=%d, pending=%d",
        total,
        completed_count,
        pending_count,
    )

    if pending_count == 0:
        LOGGER.info("All records already processed, exiting.")
        return

    processed = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(
                resolve_accepted_species_in_gbif, str(row["taxon_name"]).strip()
            ): (row_hash, row)
            for row_hash, row in pending_df.iterrows()
        }

        for future in as_completed(futures):
            row_hash, row = futures[future]
            try:
                species_key, gbif_status = future.result()
            except Exception as exc:
                LOGGER.exception(
                    "GBIF parallel lookup failed for row_hash=%s: %s", row_hash, exc
                )
                species_key, gbif_status = None, None

            if gbif_status is not None:
                result_row = row.to_dict()
                result_row["row_hash"] = row_hash
                result_row["speciesKey"] = species_key
                result_row["gbif_status"] = gbif_status
                append_result_row(result_row)
                processed += 1

    LOGGER.info(
        "GBIF verification complete: processed %d new records, total written=%d",
        processed,
        completed_count + processed,
    )


if __name__ == "__main__":
    main()
