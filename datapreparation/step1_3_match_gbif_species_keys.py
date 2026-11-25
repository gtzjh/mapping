"""Merge WCVP/GIFT lifeforms and resolve accepted GBIF species.

用途
  合并 WCVP 与 GIFT 已分类生活型数据。
  查询 GBIF speciesKey 和匹配状态, 写入 CSV 供 step1_4 筛选。
流程
  读取两份已分类 CSV 并校验列。合并后按 family/genus/taxon_name 去重。
  在内存中生成 row_hash。读取已有输出以支持断点续传。
  并发查询 GBIF accepted speciesKey。逐行追加明确应答结果。
参考文档
  sync/step1_3_0_wcvp/README.md。
  sync/step1_3_0_wcvp/README_WCVP.xlsx。
输入目录与命名
  sync/step1_3_0_wcvp/classified_lifeform_from_wcvp.csv。
  sync/step1_3_0_wcvp/classified_lifeform_from_GIFT.csv。
  已有输出 CSV 可选, 用于断点续传。
输出目录与命名
  sync/step1_3_0_wcvp/selected_species_from_wcvp_and_GIFT.csv。
需配置参数
  CLASSIFIED_INPUT_PATH、GIFT_CLASSIFIED_INPUT_PATH、OUTPUT_PATH、
  MAX_WORKERS、_GBIF_RETRY_KWARGS。
重要说明
  不写合并中间缓存。row_hash 基于业务字段生成,
  供断点续传识别已处理记录。
  gbif_status 为 None 的网络失败记录不写入, 后续运行会继续重试。
"""

from collections.abc import Callable, Mapping
from concurrent.futures import as_completed
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
import hashlib
import logging
from operator import methodcaller
from pathlib import Path
import threading

import pandas as pd
from requests.exceptions import RequestException
from tenacity import before_sleep_log
from tenacity import retry
from tenacity import stop_after_attempt
from tenacity import wait_exponential

from pygbif import species

GBIFRetryOptions = dict[str, object]
StringSeries = pd.Series
OutputRow = Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "sync" / "step1_3_0_wcvp"

# WCVP 已分类生活型输入 CSV 路径。
CLASSIFIED_INPUT_PATH = DATA_DIR / "classified_lifeform_from_wcvp.csv"

# GIFT 补充分类生活型输入 CSV 路径。
GIFT_CLASSIFIED_INPUT_PATH = DATA_DIR / "classified_lifeform_from_GIFT.csv"

# GBIF 验证后的最终输出 CSV 路径, 已有文件用于断点续传。
OUTPUT_PATH = DATA_DIR / "selected_species_from_wcvp_and_GIFT.csv"

# GBIF 并发查询线程数, 默认 100。
MAX_WORKERS = 100

CSV_LOCK = threading.Lock()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler()],
    force=True,
)

LOGGER = logging.getLogger(__name__)

# GBIF API 重试策略, 默认最多 6 次, 指数退避 2-10 秒。
_GBIF_RETRY_KWARGS: GBIFRetryOptions = {
    "stop": stop_after_attempt(6),
    "wait": wait_exponential(multiplier=2, min=2, max=10),
    "before_sleep": before_sleep_log(LOGGER, logging.WARNING),
    "reraise": True,
}


def _load_and_validate_csv(
    path: Path,
    required_columns: set[str],
    select_columns: list[str],
    rename_map: dict[str, str],
) -> pd.DataFrame:
    """读取 CSV, 校验必要列, 选取子集并重命名."""
    df = pd.read_csv(path, encoding="utf-8")
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        message = (
            f"缺少必要列: {sorted(missing_columns)}"
            f"\N{FULLWIDTH COMMA}文件: {path}"
        )
        raise KeyError(message)
    return df.loc[:, select_columns].copy().rename(columns=rename_map)


def load_wcvp_classified_part(path: Path) -> pd.DataFrame:
    """读取 step1_1 输出的 WCVP 生活型已分类记录."""
    return _load_and_validate_csv(
        path,
        required_columns={
            "family",
            "genus",
            "taxon_name",
            "lifeform_description",
        },
        select_columns=[
            "family",
            "genus",
            "taxon_name",
            "lifeform_description",
        ],
        rename_map={"lifeform_description": "WCVP_TRAIT"},
    )


def load_gift_classified_part(path: Path) -> pd.DataFrame:
    """读取 step1_2 输出的 GIFT 生活型补充分类记录."""
    return _load_and_validate_csv(
        path,
        required_columns={
            "family",
            "genus",
            "taxon_name",
            "lifeform_description",
            "lifeform_category",
        },
        select_columns=[
            "family",
            "genus",
            "taxon_name",
            "lifeform_description",
            "lifeform_category",
        ],
        rename_map={
            "lifeform_description": "WCVP_TRAIT",
            "lifeform_category": "GIFT_TRAIT",
        },
    )


def build_final_target_list(
    wcvp_df: pd.DataFrame, gift_df: pd.DataFrame
) -> pd.DataFrame:
    """合并两部分并按物种唯一键去重."""
    merged_df = pd.concat([wcvp_df, gift_df], ignore_index=True)
    merged_df = merged_df.dropna(subset=["family", "genus", "taxon_name"])

    merged_df["family"] = merged_df["family"].astype(str).str.strip()
    merged_df["genus"] = merged_df["genus"].astype(str).str.strip()
    merged_df["taxon_name"] = merged_df["taxon_name"].astype(str).str.strip()

    final_df = merged_df.drop_duplicates(
        subset=["family", "genus", "taxon_name"], keep="first"
    ).copy()
    return final_df.sort_values(by=["family", "genus", "taxon_name"])


def _generate_hash(row: StringSeries, columns: list[str]) -> str:
    """基于行内全部业务字段生成短哈希编码."""
    payload = "|".join(
        f"{col}={'' if pd.isna(row.get(col)) else str(row.get(col))}"
        for col in columns
    )
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=8).hexdigest()


def build_hash_index(df: pd.DataFrame) -> pd.DataFrame:
    """为数据生成 row_hash 列, 并将其设置为索引."""
    indexed_df = df.copy()
    source_columns = list(indexed_df.columns)
    indexed_df["row_hash"] = indexed_df.apply(
        lambda row: _generate_hash(row, source_columns), axis=1
    )
    # Preserve pandas' label restriction on the original index update.
    if not indexed_df.flags.allows_duplicate_labels:
        message = (
            "Cannot specify 'inplace=True' when "
            "'self.flags.allows_duplicate_labels' is False."
        )
        raise ValueError(message)
    return indexed_df.set_index("row_hash", drop=True)


def build_gbif_target_df(wcvp_path: Path, gift_path: Path) -> pd.DataFrame:
    """读取两份已分类输入, 并生成带 row_hash 索引的 GBIF 查询目标."""
    wcvp_classified_part = load_wcvp_classified_part(wcvp_path)
    gift_classified_part = load_gift_classified_part(gift_path)
    final_species_df = build_final_target_list(
        wcvp_classified_part, gift_classified_part
    )
    final_species_df = build_hash_index(final_species_df)

    LOGGER.info("wcvp_classified_part rows: %s", len(wcvp_classified_part))
    LOGGER.info("gift_classified_part rows: %s", len(gift_classified_part))
    LOGGER.info("final_species_df rows: %s", len(final_species_df))
    return final_species_df


@retry(**_GBIF_RETRY_KWARGS)
def _gbif_name_backbone(species_name: str) -> Mapping[str, object]:
    """查询 GBIF 植物名称骨干匹配."""
    return species.name_backbone(species_name, kingdom="Plantae")


@retry(**_GBIF_RETRY_KWARGS)
def _gbif_name_usage(usage_key: int) -> object:
    """按标识符查询 GBIF 名称用法."""
    return species.name_usage(key=usage_key)


def _gbif_request(endpoint: str, lookup: Callable[[], object]) -> object:
    """Translate lookup failures at the boundary of the GBIF client."""
    try:
        return lookup()
    except Exception as error:
        message = f"GBIF {endpoint} request failed"
        raise RequestException(message) from error


def _gbif_future_result(
    future: Future[tuple[int | None, str | None]],
) -> tuple[int | None, str | None]:
    """Translate failures from reading or unpacking a parallel match."""
    try:
        species_key, status = future.result()
    except Exception as error:
        message = "GBIF parallel lookup request failed"
        raise RequestException(message) from error
    return species_key, status


def _source_error(failure: Exception) -> BaseException:
    """Retrieve the original exception from a failed request or read."""
    return failure if failure.__cause__ is None else failure.__cause__


def _resolve_accepted_usage(
    accepted_key: int | str, normalized_name: str, status: str | None
) -> tuple[int | None, str | None]:
    """Resolve an accepted usage key with the same fallback policy."""
    try:
        accepted_lookup = _gbif_request(
            "name_usage", lambda: _gbif_name_usage(int(accepted_key))
        )
    except RequestException as failure:
        error = _source_error(failure)
        LOGGER.exception(
            "GBIF accepted usage lookup failed: name='%s', "
            "accepted_key=%s, error=%s",
            normalized_name,
            accepted_key,
            error,
            exc_info=(type(error), error, error.__traceback__),
        )
        return None, status

    if not isinstance(accepted_lookup, dict):
        LOGGER.warning(
            "GBIF accepted usage payload invalid: "
            "name='%s', accepted_key=%s, payload_type=%s",
            normalized_name,
            accepted_key,
            type(accepted_lookup),
        )
        return None, status

    accepted_rank = accepted_lookup.get("rank")
    accepted_status = accepted_lookup.get(
        "taxonomicStatus"
    ) or accepted_lookup.get("status")
    accepted_species_key = (
        accepted_lookup.get("speciesKey")
        or accepted_lookup.get("key")
        or accepted_lookup.get("usageKey")
    )
    if (
        accepted_status == "ACCEPTED"
        and accepted_rank == "SPECIES"
        and accepted_species_key is not None
    ):
        LOGGER.info(
            "Success: '%s', speciesKey=%s, status=ACCEPTED, rank=SPECIES",
            normalized_name,
            accepted_species_key,
        )
        return int(accepted_species_key), "ACCEPTED"

    return None, accepted_status


def _lookup_synonym_target(
    usage_key: int | str, name: str
) -> int | str | None:
    """Look up the accepted key for a synonym."""
    try:
        usage_lookup = _gbif_request(
            "name_usage", lambda: _gbif_name_usage(int(usage_key))
        )
    except RequestException as failure:
        error = _source_error(failure)
        LOGGER.exception(
            "GBIF name_usage failed for synonym usage_key=%s, name='%s': %s",
            usage_key,
            name,
            error,
            exc_info=(type(error), error, error.__traceback__),
        )
        return None
    if isinstance(usage_lookup, dict):
        return usage_lookup.get("acceptedKey") or usage_lookup.get(
            "acceptedUsageKey"
        )
    return None


def resolve_accepted_species_in_gbif(
    species_name: str,
) -> tuple[int | None, str | None]:
    """解析单个物种名到 GBIF accepted speciesKey 与状态."""
    normalized_name = species_name.strip()
    if not normalized_name:
        LOGGER.warning("GBIF lookup skipped: empty species name")
        return None, None

    try:
        backbone_result = _gbif_request(
            "name_backbone", lambda: _gbif_name_backbone(normalized_name)
        )
    except RequestException as failure:
        error = _source_error(failure)
        LOGGER.exception(
            "GBIF backbone lookup failed for '%s': %s",
            normalized_name,
            error,
            exc_info=(type(error), error, error.__traceback__),
        )
        return None, None

    # Retry callbacks can return a different snapshot on each read.
    read_usage = methodcaller("get", "usage")
    usage_data: object = (
        read_usage(backbone_result)
        if isinstance(read_usage(backbone_result), dict)
        else backbone_result
    )
    if not isinstance(usage_data, dict):
        LOGGER.warning(
            "GBIF backbone returned invalid payload for '%s': %s",
            normalized_name,
            type(backbone_result),
        )
        return None, None

    rank = usage_data.get("rank")
    status = usage_data.get("taxonomicStatus") or usage_data.get("status")
    usage_key = usage_data.get("usageKey") or usage_data.get("key")
    accepted_key = usage_data.get("acceptedUsageKey") or usage_data.get(
        "acceptedKey"
    )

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
    if (
        should_follow_accepted
        and accepted_key is None
        and usage_key is not None
    ):
        accepted_key = _lookup_synonym_target(usage_key, normalized_name)

    if accepted_key is None:
        return None, status

    return _resolve_accepted_usage(accepted_key, normalized_name, status)


def _read_completed_hashes(output_path: Path) -> set[str]:
    """Attach the checkpoint path to decoding errors."""
    try:
        df = pd.read_csv(output_path, usecols=["row_hash"])
        return set(df["row_hash"].dropna().astype(str))
    except Exception as error:
        message = f"Could not read checkpoint CSV {output_path}"
        raise OSError(message) from error


def load_completed_hashes(output_path: Path) -> set[str]:
    """读取已有输出 CSV, 返回已处理的 row_hash 集合."""
    if not output_path.exists():
        return set()
    try:
        return _read_completed_hashes(output_path)
    except OSError as failure:
        error = _source_error(failure)
        LOGGER.warning(
            "Failed to load completed hashes from %s: %s",
            output_path,
            error,
            exc_info=(type(error), error, error.__traceback__),
        )
        return set()


def append_result_row(row_dict: OutputRow) -> None:
    """在线程锁保护下追加一行结果到输出 CSV."""
    with CSV_LOCK:
        write_header = (
            not OUTPUT_PATH.exists() or OUTPUT_PATH.stat().st_size == 0
        )
        pd.DataFrame([row_dict]).to_csv(
            OUTPUT_PATH, mode="a", header=write_header, index=False
        )


def main() -> None:
    """并发查询 GBIF, 逐行追加结果到输出 CSV(支持断点续传)."""
    df = build_gbif_target_df(
        CLASSIFIED_INPUT_PATH, GIFT_CLASSIFIED_INPUT_PATH
    )

    completed = load_completed_hashes(OUTPUT_PATH)
    pending_df = df.loc[~df.index.isin(completed)]

    completed_count = len(completed)
    pending_count = len(pending_df)

    LOGGER.info(
        "GBIF verification: total=%d, already_completed=%d, pending=%d",
        len(df),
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
                resolve_accepted_species_in_gbif,
                str(row["taxon_name"]).strip(),
            ): (row_hash, row)
            for row_hash, row in pending_df.iterrows()
        }

        for future in as_completed(futures):
            row_hash, row = futures[future]
            try:
                species_key, gbif_status = _gbif_future_result(future)
            except RequestException as failure:
                error = _source_error(failure)
                LOGGER.exception(
                    "GBIF parallel lookup failed for row_hash=%s: %s",
                    row_hash,
                    error,
                    exc_info=(type(error), error, error.__traceback__),
                )
                continue
            if gbif_status is not None:
                result_row = row.to_dict()
                result_row["row_hash"] = row_hash
                result_row["speciesKey"] = species_key
                result_row["gbif_status"] = gbif_status
                append_result_row(result_row)
                processed += 1

    LOGGER.info(
        "GBIF verification complete: processed %d new "
        "records, total written=%d",
        processed,
        completed_count + processed,
    )


if __name__ == "__main__":
    main()
