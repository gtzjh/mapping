"""
用途：
  读取 step1_1 标准化属级结果，并并行扩展为 GBIF 接受物种清单。
流程：
  1. 读取 sync/step1_1_standardize_taxon/expand_standardized_taxon.csv。
  2. 校验 gbif_key、standardized_name、rank 字段。
  3. 对每个有效属级 gbif_key 调用 GBIF species/search 分页查询 SPECIES。
  4. 仅保留未灭绝且 ACCEPTED 的植物物种，写出 parquet。
参考文档：
  GBIF Species API: /species/search。
输入目录与命名：
  sync/step1_1_standardize_taxon/expand_standardized_taxon.csv。
输出目录与命名：
  sync/step1_2_expand_species/expand_species.parquet；
  日志写入 sync/.logs/step1_2_expand_species.log。
需配置参数：
  SEARCH_LIMIT、MAX_OFFSET、DEFAULT_MAX_WORKERS、BASE_URL。
重要说明：
  输出供 step1_3_combine_species.py 与 WCVP/GIFT 物种清单合并。
"""

import argparse
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from fake_useragent import UserAgent
from tenacity import RetryError, retry, stop_after_attempt, wait_fixed


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = PROJECT_ROOT / "sync" / ".logs"
INPUT_DIR = PROJECT_ROOT / "sync" / "step1_1_standardize_taxon"
OUTPUT_DIR = PROJECT_ROOT / "sync" / "step1_2_expand_species"
STANDARDIZED_INPUT = INPUT_DIR / "expand_standardized_taxon.csv"
EXPANDED_OUTPUT = OUTPUT_DIR / "expand_species.parquet"
LOG_FILE = LOG_DIR / "step1_2_expand_species.log"
REQUIRED_COLUMNS = {"gbif_key", "standardized_name", "rank"}
BASE_URL = "https://api.gbif.org/v1"
SEARCH_LIMIT = 1000
MAX_OFFSET = 100000
DEFAULT_MAX_WORKERS = 100


"""Configure file and console logging for step1b."""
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


def search_species_under_genus(genus_key: int, genus_name: str) -> list[dict[str, Any]]:
    """Find accepted non-extinct plant species under one genus key."""
    all_species: list[dict[str, Any]] = []
    offset = 0

    while True:
        if offset > MAX_OFFSET:
            logging.error("  ✗ Offset exceeds %s limit. Stopping pagination.", MAX_OFFSET)
            break

        url = f"{BASE_URL}/species/search"
        params = {
            "highertaxon_key": genus_key,
            "rank": "SPECIES",
            "kingdom": "Plantae",
            "limit": SEARCH_LIMIT,
            "offset": offset,
        }
        response = _make_request(url, params)
        if response is None:
            logging.error(
                "Failed to retrieve species for GENUS: %s at offset %s",
                genus_name,
                offset,
            )
            break

        try:
            data = response.json()
        except ValueError:
            logging.error("Invalid JSON response for: %s at offset %s", genus_name, offset)
            break

        for taxon in data.get("results", []):
            if taxon.get("extinct"):
                continue
            if taxon.get("taxonomicStatus") != "ACCEPTED":
                continue
            all_species.append(
                {
                    "familyKey": taxon.get("familyKey"),
                    "family": taxon.get("family"),
                    "genusKey": taxon.get("genusKey"),
                    "genus": taxon.get("genus"),
                    "speciesKey": taxon.get("key"),
                    "species": taxon.get("species"),
                    "scientificName": taxon.get("scientificName"),
                    "taxonomicStatus": taxon.get("taxonomicStatus", ""),
                }
            )

        if data.get("endOfRecords", False):
            break
        offset += SEARCH_LIMIT

    return all_species


def read_standardized_csv(csv_path: Path) -> list[dict[str, Any]]:
    """Read and validate standardized taxon records from CSV."""
    dataframe = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    columns = set(dataframe.columns)
    missing_columns = sorted(REQUIRED_COLUMNS - columns)
    if missing_columns:
        raise ValueError(f"Missing required columns in {csv_path}: {missing_columns}")

    raw_keys = dataframe["gbif_key"].astype(str).str.strip()
    parsed_keys = pd.to_numeric(raw_keys, errors="coerce")
    invalid_key_count = int(((raw_keys != "") & parsed_keys.isna()).sum())
    if invalid_key_count > 0:
        logging.warning(
            "Detected %s rows with non-empty but invalid gbif_key values in %s",
            invalid_key_count,
            csv_path,
        )

    records_df = pd.DataFrame(
        {
            "gbif_key": parsed_keys.apply(lambda value: int(value) if pd.notna(value) else None),
            "standardized_name": dataframe["standardized_name"].astype(str).str.strip(),
            "rank": dataframe["rank"].astype(str).str.strip(),
        }
    )
    records = records_df.to_dict("records")
    logging.info("Loaded %s standardized records from %s", len(records), csv_path)
    return records


def _expand_single_parent(
    parent_index: int,
    parent_count: int,
    parent: dict[str, Any],
) -> tuple[int, list[dict[str, Any]]]:
    """Expand one parent taxon to species and keep its original index."""
    descendants = search_species_under_genus(parent["gbif_key"], parent["standardized_name"])
    logging.info(
        "[%s/%s] Found %s SPECIES for GENUS key %s (%s)",
        parent_index,
        parent_count,
        len(descendants),
        parent["gbif_key"],
        parent["standardized_name"],
    )
    return parent_index, descendants


def expand_species_from_standardized_list(
    standardized_list: list[dict[str, Any]],
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> list[dict[str, Any]]:
    """Expand valid standardized taxa to species records."""
    logging.info("PHASE 2: HIERARCHICAL EXPANSION")
    parent_taxa = [record for record in standardized_list if record["gbif_key"] is not None]
    logging.info("Found %s genus taxa to expand", len(parent_taxa))
    if not parent_taxa:
        return []

    worker_count = max(1, max_workers)
    ordered_descendants: list[list[dict[str, Any]]] = [[] for _ in parent_taxa]

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        future_to_index = {
            executor.submit(_expand_single_parent, idx, len(parent_taxa), parent): idx
            for idx, parent in enumerate(parent_taxa, 1)
        }
        for future in as_completed(future_to_index):
            submitted_idx = future_to_index[future]
            try:
                parent_idx, descendants = future.result()
                ordered_descendants[parent_idx - 1] = descendants
            except Exception as exc:  # pragma: no cover - defensive runtime guard
                failed_parent = parent_taxa[submitted_idx - 1]
                logging.error(
                    "Failed to expand parent '%s' (key: %s): %s",
                    failed_parent["standardized_name"],
                    failed_parent["gbif_key"],
                    exc,
                    exc_info=True,
                )
                ordered_descendants[submitted_idx - 1] = []

    all_species: list[dict[str, Any]] = []
    for descendants in ordered_descendants:
        all_species.extend(descendants)
    return all_species


def write_species_parquet(all_species: list[dict[str, Any]], output_path: Path) -> None:
    """Write expanded species records to target Parquet file."""
    fieldnames = [
        "familyKey",
        "family",
        "genusKey",
        "genus",
        "speciesKey",
        "species",
        "scientificName",
        "taxonomicStatus",
    ]
    dataframe = pd.DataFrame(all_species)
    if dataframe.empty:
        dataframe = pd.DataFrame(columns=fieldnames)
    else:
        dataframe = dataframe.reindex(columns=fieldnames)
    dataframe.to_parquet(output_path, index=False)


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for phase2 execution."""
    parser = argparse.ArgumentParser(description="Expand standardized taxa to species.")
    parser.add_argument(
        "--max-workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help=f"Maximum number of parallel parent expansions (default: {DEFAULT_MAX_WORKERS})",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.max_workers < 1:
        logging.error("--max-workers must be >= 1, got: %s", args.max_workers)
        sys.exit(1)

    if not STANDARDIZED_INPUT.exists():
        logging.error("Input file not found: %s", STANDARDIZED_INPUT)
        sys.exit(1)

    start_time = time.monotonic()
    try:
        standardized_records = read_standardized_csv(STANDARDIZED_INPUT)
        logging.info("Using parallel workers: %s", args.max_workers)
        all_species_records = expand_species_from_standardized_list(
            standardized_records,
            max_workers=args.max_workers,
        )
        write_species_parquet(all_species_records, EXPANDED_OUTPUT)

        logging.info("✓ Expanded species written to: %s", EXPANDED_OUTPUT)
        logging.info("Total parent taxa expanded: %s", len([r for r in standardized_records if r['gbif_key'] is not None]))
        logging.info("Total species found: %s", len(all_species_records))
        elapsed_time = time.monotonic() - start_time
        logging.info("Total execution time: %.2f seconds", elapsed_time)
    except Exception as exc:  # pragma: no cover - defensive runtime guard
        logging.error("Unexpected error: %s", exc, exc_info=True)
        sys.exit(1)
