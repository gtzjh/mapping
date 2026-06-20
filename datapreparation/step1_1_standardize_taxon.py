"""
用途：
  标准化 Pollination.xlsx 中的科/属名称，并将科级记录扩展到属级。
流程：
  1. 读取 sync/Pollination.xlsx 的 Family、Genus 工作表。
  2. 调用 GBIF species/match 标准化输入名称。
  3. 对 FAMILY 结果调用 childrenAll 扩展为 GENUS。
  4. 按 gbif_key 去重后写出标准化属级 CSV。
参考文档：
  GBIF Species API: /species/match、/species/{key}/childrenAll。
输入目录与命名：
  sync/Pollination.xlsx。
输出目录与命名：
  sync/step1_1_standardize_taxon/expand_standardized_taxon.csv；
  日志写入 sync/.logs/step1_1_standardize_taxon.log。
需配置参数：
  BASE_URL、INPUT_FILE、STANDARDIZED_OUTPUT。
重要说明：
  本步骤仅生成标准化和科到属扩展结果，供 step1_2_expand_species.py 读取。
"""

import csv
import logging
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from fake_useragent import UserAgent
from tenacity import RetryError, retry, stop_after_attempt, wait_fixed


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "sync" / "Pollination.xlsx"
LOG_DIR = PROJECT_ROOT / "sync" / ".logs"
OUTPUT_DIR = PROJECT_ROOT / "sync" / "step1_1_standardize_taxon"
STANDARDIZED_OUTPUT = OUTPUT_DIR / "expand_standardized_taxon.csv"
LOG_FILE = LOG_DIR / "step1_1_standardize_taxon.log"
BASE_URL = "https://api.gbif.org/v1"


"""Configure file and console logging for step1a."""
LOG_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler(LOG_FILE, encoding="utf-8"), logging.StreamHandler()],
)


@retry(stop=stop_after_attempt(3), wait=wait_fixed(8))
def _make_request_with_retry(
    url: str,
    params: dict[str, Any] | None,
    headers: dict[str, str],
) -> requests.Response:
    """Execute one GBIF HTTP request with retry policy."""
    response = requests.get(url, params=params, headers=headers, timeout=30)
    if response.status_code == 200:
        return response

    logging.warning("HTTP error %s: %s, retrying...", response.status_code, url)
    raise Exception(f"HTTP {response.status_code}")


def _make_request(url: str, params: dict[str, Any] | None = None) -> requests.Response | None:
    """Make a GBIF HTTP request and return response or None on failure."""
    ua = UserAgent()
    headers = {"User-Agent": ua.random}

    try:
        return _make_request_with_retry(url, params, headers)
    except (RetryError, Exception) as exc:
        logging.error("All retries failed for %s: %s", url, exc)
        return None


def standardize_name(raw_name: str) -> dict[str, Any] | None:
    """Use GBIF match API to standardize one input taxon name."""
    logging.info("  Matching: %s", raw_name)
    url = f"{BASE_URL}/species/match"
    params = {"name": raw_name, "kingdom": "Plantae"}
    response = _make_request(url, params)
    if response is None:
        logging.error("Failed to match: %s", raw_name)
        return None

    try:
        data = response.json()
    except ValueError:
        logging.error("Invalid JSON response for: %s", raw_name)
        return None

    match_type = data.get("matchType")
    if match_type == "NONE":
        logging.error("No match found for: %s", raw_name)
        return None

    result: dict[str, Any] = {
        "raw_name": raw_name,
        "gbif_key": data.get("usageKey"),
        "standardized_name": data.get("canonicalName"),
        "rank": data.get("rank"),
        "status": data.get("status"),
        "match_type": match_type,
    }
    logging.info(
        "  ✓ Matched: %s (key: %s, rank: %s, status: %s)",
        result["standardized_name"],
        result["gbif_key"],
        result["rank"],
        result["status"],
    )
    return result


def search_genus_under_family(family_key: int, family_name: str) -> list[dict[str, Any]]:
    """Find all genus taxa under a GBIF family key."""
    logging.info("Finding GENUS under FAMILY '%s' (key: %s)", family_name, family_key)
    url = f"{BASE_URL}/species/{family_key}/childrenAll"
    response = _make_request(url)
    if response is None:
        logging.error("Failed to retrieve children for FAMILY: %s", family_name)
        return []

    try:
        results = response.json()
    except ValueError:
        logging.error("Invalid JSON response for: %s", family_name)
        return []

    all_genera: list[dict[str, Any]] = []
    for taxon in results:
        if taxon.get("rank") == "GENUS":
            all_genera.append(
                {
                    "family_key": family_key,
                    "family_name": family_name,
                    "genus_key": taxon.get("key"),
                    "genus_name": taxon.get("name"),
                    "taxonomic_status": taxon.get("taxonomicStatus", ""),
                }
            )

    logging.info("  ✓ Found %s GENUS taxa under FAMILY %s", len(all_genera), family_name)
    return all_genera


def process_standardization(input_pollination_file: Path) -> list[dict[str, Any]]:
    """Standardize FAMILY/GENUS names and expand FAMILY entries to GENUS."""
    logging.info("PHASE 1: TAXON NAME STANDARDIZATION")

    family_names = pd.read_excel(input_pollination_file, sheet_name="Family")["Family"].tolist()
    genus_names = pd.read_excel(input_pollination_file, sheet_name="Genus")["Genus"].tolist()
    raw_names = family_names + genus_names

    standardized_list: list[dict[str, Any]] = []
    for idx, raw_name in enumerate(raw_names, 1):
        logging.info("[%s/%s] Processing: %s", idx, len(raw_names), raw_name)
        result = standardize_name(raw_name)
        if result is not None:
            standardized_list.append(result)

    logging.info("EXPANDING FAMILY TAXA TO GENUS")
    family_records = [
        record
        for record in standardized_list
        if record["rank"] == "FAMILY" and record["gbif_key"] is not None
    ]
    logging.info("Found %s FAMILY taxa to expand", len(family_records))

    genus_records = [record for record in standardized_list if record["rank"] != "FAMILY"]
    expanded_genera: list[dict[str, Any]] = []
    for idx, family_record in enumerate(family_records, 1):
        family_key = family_record["gbif_key"]
        family_name = family_record["standardized_name"]
        logging.info("[%s/%s] Expanding FAMILY: %s", idx, len(family_records), family_name)

        for genus in search_genus_under_family(family_key, family_name):
            expanded_genera.append(
                {
                    "raw_name": genus["genus_name"],
                    "gbif_key": genus["genus_key"],
                    "standardized_name": genus["genus_name"],
                    "rank": "GENUS",
                    "status": genus["taxonomic_status"],
                    "match_type": "EXPANDED_FROM_FAMILY",
                }
            )

    standardized_list = genus_records + expanded_genera

    before_dedup = len(standardized_list)
    seen_keys: dict[int, bool] = {}
    deduplicated_list: list[dict[str, Any]] = []
    for record in standardized_list:
        gbif_key = record.get("gbif_key")
        if gbif_key is None:
            deduplicated_list.append(record)
            continue
        if gbif_key not in seen_keys:
            seen_keys[gbif_key] = True
            deduplicated_list.append(record)

    standardized_list = deduplicated_list
    duplicates_removed = before_dedup - len(standardized_list)
    if duplicates_removed > 0:
        logging.info("Removed %s duplicate entries based on gbif_key", duplicates_removed)

    with open(STANDARDIZED_OUTPUT, "w", newline="", encoding="utf-8") as file_obj:
        fieldnames = ["raw_name", "gbif_key", "standardized_name", "rank", "status", "match_type"]
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(standardized_list)

    expanded_from_family = sum(
        1 for record in standardized_list if record["match_type"] == "EXPANDED_FROM_FAMILY"
    )
    logging.info("Total names processed: %s", len(standardized_list))
    logging.info(
        "Expanded from FAMILY: %s (from %s FAMILY taxa)",
        expanded_from_family,
        len(family_records),
    )
    logging.info("✓ Standardized output written to: %s", STANDARDIZED_OUTPUT)
    return standardized_list


if __name__ == "__main__":

    if not INPUT_FILE.exists():
        logging.error("Input file not found: %s", INPUT_FILE)
        sys.exit(1)

    start_time = time.monotonic()
    try:
        process_standardization(INPUT_FILE)
        elapsed_time = time.monotonic() - start_time
        logging.info("Total execution time: %.2f seconds", elapsed_time)
    except Exception as exc:  # pragma: no cover - defensive runtime guard
        logging.error("Unexpected error: %s", exc, exc_info=True)
        sys.exit(1)
