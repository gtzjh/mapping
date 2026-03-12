"""
使用 GBIF occurrence download 异步下载 geolocations 数据。

用4个账号约8.5h爬取完成
用6个账号3h爬取完成

如果需要重新开始：
- 登录所有账号在Download页确保所有任务均已被取消
- 删除 `.cache/gbif_downloads` 目录下的所有文件
- 删除 `.logs/step4_progress_batch.csv` 文件
- 删除 `.logs/step4_progress_records.csv` 文件
- 删除 `data/geolocations.csv` 文件

"""

import csv
import hashlib
import json
import logging
import time
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterable

import pandas as pd
from pygbif import occurrences


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROGRESS_SEARCH_PATH = PROJECT_ROOT / ".logs" / "step3_progress_search.csv"
PROGRESS_FETCH_PATH = PROJECT_ROOT / ".logs" / "step4_progress_records.csv"
DOWNLOAD_JOBS_PATH = PROJECT_ROOT / ".logs" / "step4_progress_batch.csv"
DOWNLOAD_CACHE_DIR = PROJECT_ROOT / ".cache" / "gbif_downloads"
OUTPUT_FILE_PATH = PROJECT_ROOT / "data" / "geolocations.csv"

DOWNLOAD_FORMAT = "SIMPLE_CSV"
SPECIES_KEYS_PER_BATCH = 300
MAX_ACTIVE_JOBS = 3
POLL_INTERVAL_SECONDS = 60
DOWNLOAD_META_RETRY = 3
DOWNLOAD_META_RETRY_DELAYS_SECONDS = (60, 120, 180)
DOWNLOAD_ARCHIVE_RETRY = 3
ARCHIVE_CHUNK_SIZE = 50_000
YEAR_MIN = 2017
YEAR_MAX = 2025
MAX_COORDINATE_UNCERTAINTY = 30.0

PAIR_PROGRESS_HEADER = ["specie_key", "code"]
JOB_FIELDS = [
    "country_code",
    "batch_id",
    "account_name",
    "account_user",
    "account_max_active_jobs",
    "species_keys",
    "species_key_count",
    "download_key",
    "status",
    "submit_attempts",
    "retry_count",
    "failure_stage",
    "submitted_at",
    "finished_at",
    "last_polled_at",
    "last_error_at",
    "archive_path",
    "error_message",
]
OUTPUT_COLUMNS = [
    "speciesKey",
    "latitude",
    "longitude",
    "location",
    "year",
    "source",
    "coordinateUncertaintyInMeters",
    "phylum",
    "class",
    "order",
    "family",
    "genus",
    "species",
]
ACTIVE_JOB_STATUSES = {"SUBMITTED", "PREPARING", "RUNNING"}
FAILED_JOB_STATUSES = {"FAILED", "CANCELLED", "KILLED", "SUSPENDED"}

GBIF_ACCOUNTS = [
    {
        "name": "account_1",
        "user": "tydfae86",
        "pwd": "firetheholeAK47",
        "email": "tydfae86@gmail.com",
        "max_active_jobs": 3,
    },
    {
        "name": "account_2",
        "user": "zhongjh",
        "pwd": "firetheholeAK47",
        "email": "zhongjh86@outlook.com",
        "max_active_jobs": 3,
    },
    {
        "name": "account_3",
        "user": "gtzjh86",
        "pwd": "firetheholeAK47",
        "email": "gtzjh86@outlook.com",
        "max_active_jobs": 3,
    },
    {
        "name": "account_4",
        "user": "zjh3386",
        "pwd": "firetheholeAK47",
        "email": "zjh3386@126.com",
        "max_active_jobs": 3,
    },
    {
        "name": "account_5",
        "user": "zhongjh86",
        "pwd": "firetheholeAK47",
        "email": "zhongjh86@gmail.com",
        "max_active_jobs": 3,
    },
    {
        "name": "account_6",
        "user": "tydfae86qq",
        "pwd": "firetheholeAK47",
        "email": "tydfae86@qq.com",
        "max_active_jobs": 3,
    },
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    force=True,
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GbifAccount:
    """GBIF 下载账号配置。"""

    name: str
    user: str
    pwd: str
    email: str
    max_active_jobs: int


@dataclass(frozen=True)
class DownloadBatch:
    """一个可提交到 GBIF 的国家级物种批次。"""

    country_code: str
    species_keys: tuple[int, ...]

    @property
    def batch_id(self) -> str:
        """返回稳定的批次 ID。"""
        payload = f"{self.country_code}:{','.join(map(str, self.species_keys))}"
        digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]
        return f"{self.country_code}_{digest}"

    @property
    def pair_keys(self) -> tuple[tuple[int, str], ...]:
        """返回当前批次包含的 species-country 对。"""
        return tuple((species_key, self.country_code) for species_key in self.species_keys)


def utc_now_iso() -> str:
    """返回 UTC ISO8601 时间字符串。"""
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def parse_positive_int(value: object, default: int) -> int:
    """将配置值解析为正整数。"""
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def build_gbif_accounts() -> list[GbifAccount]:
    """从脚本内常量构建账号列表。"""
    if not isinstance(GBIF_ACCOUNTS, list) or not GBIF_ACCOUNTS:
        raise ValueError("GBIF 账号配置必须是非空列表")

    accounts: list[GbifAccount] = []
    for index, item in enumerate(GBIF_ACCOUNTS, start=1):
        if not isinstance(item, dict):
            raise ValueError("GBIF 账号配置列表中的每一项必须是对象")

        user = str(item.get("user", "")).strip()
        pwd = str(item.get("pwd", "")).strip()
        email = str(item.get("email", "")).strip()
        name = str(item.get("name") or user or f"account_{index}").strip()
        max_active_jobs = parse_positive_int(item.get("max_active_jobs"), MAX_ACTIVE_JOBS)

        if not user or not pwd or not email:
            raise ValueError(f"GBIF 账号配置缺少必要字段: {name}")

        accounts.append(
            GbifAccount(
                name=name,
                user=user,
                pwd=pwd,
                email=email,
                max_active_jobs=max_active_jobs,
            )
        )

    unique_names = {account.name for account in accounts}
    if len(unique_names) != len(accounts):
        raise ValueError("GBIF 账号配置中的 name 必须唯一")
    return sorted(accounts, key=lambda account: account.name)


def select_account_for_batch(batch_id: str, accounts: list[GbifAccount]) -> GbifAccount:
    """使用稳定哈希为批次选择账号。"""
    if not accounts:
        raise ValueError("没有可用的 GBIF 账号")

    def score(account: GbifAccount) -> int:
        digest = hashlib.sha1(f"{batch_id}:{account.name}".encode("utf-8")).hexdigest()
        return int(digest, 16)

    return max(accounts, key=score)


def normalize_job_record(row: dict[str, str]) -> dict[str, str]:
    """将历史 job 记录补齐到当前 schema。"""
    normalized = {field: "" for field in JOB_FIELDS}
    for field in JOB_FIELDS:
        value = row.get(field, "")
        normalized[field] = "" if value is None else str(value)
    return normalized


def assign_accounts_to_existing_jobs(
    jobs: dict[str, dict[str, str]],
    accounts: list[GbifAccount],
) -> dict[str, str]:
    """为已有 job 按当前账号列表重新分配账号信息。"""
    batch_account_map: dict[str, str] = {}
    should_save = False

    for batch_id, job in jobs.items():
        account = select_account_for_batch(batch_id, accounts)
        batch_account_map[batch_id] = account.name

        if is_job_active(job):
            continue

        if (
            job.get("account_name", "") != account.name
            or job.get("account_user", "") != account.user
            or job.get("account_max_active_jobs", "") != str(account.max_active_jobs)
        ):
            job["account_name"] = account.name
            job["account_user"] = account.user
            job["account_max_active_jobs"] = str(account.max_active_jobs)
            jobs[batch_id] = job
            should_save = True

    if should_save:
        save_jobs(jobs)
    return batch_account_map


def ensure_runtime_files() -> None:
    """创建运行所需目录和进度文件。"""
    DOWNLOAD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    PROGRESS_FETCH_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not PROGRESS_FETCH_PATH.exists():
        with open(PROGRESS_FETCH_PATH, "w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(PAIR_PROGRESS_HEADER)

    if not DOWNLOAD_JOBS_PATH.exists():
        with open(DOWNLOAD_JOBS_PATH, "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=JOB_FIELDS)
            writer.writeheader()


def read_step3_pairs() -> pd.DataFrame:
    """读取 step3 产出的有数据物种-国家组合。"""
    if not PROGRESS_SEARCH_PATH.exists():
        raise FileNotFoundError(
            f"未找到 step3 进度文件: {PROGRESS_SEARCH_PATH}. 请先执行 step3_GBIF_search_all.py"
        )

    df_step3 = pd.read_csv(PROGRESS_SEARCH_PATH, keep_default_na=False, encoding="utf-8")
    required_columns = {"specie_key", "code", "has_data"}
    missing_columns = required_columns - set(df_step3.columns)
    if missing_columns:
        missing_text = ", ".join(sorted(missing_columns))
        raise ValueError(f"step3 进度文件缺少必要字段: {missing_text}")

    df_step3["has_data"] = pd.to_numeric(df_step3["has_data"], errors="coerce")

    filtered = (
        df_step3.loc[df_step3["has_data"] == 1, ["specie_key", "code"]]
        .copy()
        .rename(columns={"specie_key": "species_key", "code": "country_code"})
    )
    filtered["species_key"] = pd.to_numeric(filtered["species_key"], errors="coerce")
    filtered["country_code"] = filtered["country_code"].astype(str).str.strip().str.upper()
    filtered = filtered.dropna(subset=["species_key"])
    filtered["species_key"] = filtered["species_key"].astype(int)
    filtered = filtered.loc[filtered["country_code"] != ""]
    filtered = filtered.drop_duplicates(subset=["species_key", "country_code"]).sort_values(
        ["country_code", "species_key"]
    )
    filtered = filtered.reset_index(drop=True)
    logger.info("step3 中有数据的物种-国家组合数: %s", len(filtered))
    return filtered


def load_processed_pairs() -> set[tuple[int, str]]:
    """读取 pair 级进度文件。"""
    if not PROGRESS_FETCH_PATH.exists():
        return set()

    progress_df = pd.read_csv(PROGRESS_FETCH_PATH, keep_default_na=False, encoding="utf-8")
    if len(progress_df) == 0:
        return set()

    required_columns = {"specie_key", "code"}
    if not required_columns.issubset(progress_df.columns):
        raise ValueError(f"{PROGRESS_FETCH_PATH} 缺少必要字段: {sorted(required_columns)}")

    progress_df["specie_key"] = pd.to_numeric(progress_df["specie_key"], errors="coerce")
    progress_df["code"] = progress_df["code"].astype(str).str.strip().str.upper()
    progress_df = progress_df.dropna(subset=["specie_key"])
    progress_df["specie_key"] = progress_df["specie_key"].astype(int)
    progress_df = progress_df.loc[progress_df["code"] != ""]

    processed_pairs = set(zip(progress_df["specie_key"], progress_df["code"]))
    logger.info("已完成 pair 数量: %s", len(processed_pairs))
    return processed_pairs


def build_batches(step3_pairs: pd.DataFrame) -> list[DownloadBatch]:
    """按国家分组并对 species_key 固定切块。"""
    batches: list[DownloadBatch] = []
    for country_code, group in step3_pairs.groupby("country_code", sort=True):
        species_keys = sorted(group["species_key"].unique().tolist())
        for index in range(0, len(species_keys), SPECIES_KEYS_PER_BATCH):
            chunk = tuple(species_keys[index : index + SPECIES_KEYS_PER_BATCH])
            if chunk:
                batches.append(DownloadBatch(country_code=country_code, species_keys=chunk))

    logger.info("构建下载批次数量: %s", len(batches))
    return batches


def load_jobs() -> dict[str, dict[str, str]]:
    """读取 job 级进度文件。"""
    if not DOWNLOAD_JOBS_PATH.exists():
        return {}

    with open(DOWNLOAD_JOBS_PATH, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        jobs: dict[str, dict[str, str]] = {}
        for row in reader:
            batch_id = row.get("batch_id", "").strip()
            if batch_id:
                jobs[batch_id] = normalize_job_record(row)
    return jobs


def save_jobs(jobs: dict[str, dict[str, str]]) -> None:
    """将 job 状态写回磁盘。"""
    ordered_rows = sorted(
        jobs.values(),
        key=lambda row: (row["country_code"], row["batch_id"]),
    )
    with open(DOWNLOAD_JOBS_PATH, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=JOB_FIELDS)
        writer.writeheader()
        writer.writerows(ordered_rows)


def build_download_queries(batch: DownloadBatch) -> list[str]:
    """构造 GBIF 下载谓词。"""
    species_keys_expr = ", ".join(f'"{species_key}"' for species_key in batch.species_keys)
    return [
        f"country = {batch.country_code}",
        f"taxonKey in [{species_keys_expr}]",
        "hasCoordinate = TRUE",
        "basisOfRecord = HUMAN_OBSERVATION",
        f"year >= {YEAR_MIN}",
        f"year <= {YEAR_MAX}",
        "hasGeospatialIssue = FALSE",
        "occurrenceStatus = PRESENT",
        f"coordinateUncertaintyInMeters < {int(MAX_COORDINATE_UNCERTAINTY)}",
    ]


def create_job_record(
    batch: DownloadBatch,
    account: GbifAccount,
    download_key: str,
    status: str,
    previous_job: dict[str, str] | None = None,
) -> dict[str, str]:
    """创建新的 job 记录。"""
    previous_submit_attempts = parse_positive_int((previous_job or {}).get("submit_attempts"), 0)
    previous_retry_count = parse_positive_int((previous_job or {}).get("retry_count"), 0)
    return {
        "country_code": batch.country_code,
        "batch_id": batch.batch_id,
        "account_name": account.name,
        "account_user": account.user,
        "account_max_active_jobs": str(account.max_active_jobs),
        "species_keys": json.dumps(list(batch.species_keys), separators=(",", ":")),
        "species_key_count": str(len(batch.species_keys)),
        "download_key": download_key,
        "status": status,
        "submit_attempts": str(previous_submit_attempts + 1),
        "retry_count": str(previous_retry_count),
        "failure_stage": "",
        "submitted_at": utc_now_iso(),
        "finished_at": "",
        "last_polled_at": "",
        "last_error_at": "",
        "archive_path": "",
        "error_message": "",
    }


def submit_download_job(batch: DownloadBatch, account: GbifAccount, jobs: dict[str, dict[str, str]]) -> None:
    """提交单个下载任务。"""
    previous_job = jobs.get(batch.batch_id)
    queries = build_download_queries(batch)
    logger.info(
        "提交下载任务: account=%s, country=%s, species_keys=%s, batch_id=%s",
        account.name,
        batch.country_code,
        len(batch.species_keys),
        batch.batch_id,
    )
    download_key, _payload = occurrences.download(
        queries=queries,
        format=DOWNLOAD_FORMAT,
        user=account.user,
        pwd=account.pwd,
        email=account.email,
        pred_type="and",
    )
    jobs[batch.batch_id] = create_job_record(
        batch=batch,
        account=account,
        download_key=download_key,
        status="SUBMITTED",
        previous_job=previous_job,
    )
    save_jobs(jobs)
    logger.info(
        "下载任务已提交: account=%s, batch_id=%s, download_key=%s",
        account.name,
        batch.batch_id,
        download_key,
    )


def get_batch_pending_pairs(
    batch: DownloadBatch,
    processed_pairs: set[tuple[int, str]],
) -> list[tuple[int, str]]:
    """返回当前批次尚未完成的 pair。"""
    return [pair for pair in batch.pair_keys if pair not in processed_pairs]


def poll_job_status(job: dict[str, str], jobs: dict[str, dict[str, str]]) -> None:
    """轮询单个 job 的 GBIF 状态。"""
    download_key = job["download_key"]
    batch_id = job["batch_id"]

    last_error: Exception | None = None
    retry_count = min(DOWNLOAD_META_RETRY, len(DOWNLOAD_META_RETRY_DELAYS_SECONDS))
    for attempt in range(1, retry_count + 1):
        try:
            meta = occurrences.download_meta(download_key)
            new_status = str(meta.get("status", job["status"])).strip().upper() or job["status"]
            job["status"] = new_status
            job["last_polled_at"] = utc_now_iso()
            if new_status == "SUCCEEDED":
                job["finished_at"] = job["finished_at"] or utc_now_iso()
                job["failure_stage"] = ""
                job["error_message"] = ""
            if new_status in FAILED_JOB_STATUSES:
                job["finished_at"] = utc_now_iso()
                job["failure_stage"] = "remote"
                job["last_error_at"] = utc_now_iso()
                job["error_message"] = str(meta.get("error", "")) or job["error_message"]
            jobs[batch_id] = job
            save_jobs(jobs)
            return
        except Exception as exc:  # pragma: no cover - 外部网络错误
            last_error = exc
            logger.warning(
                "轮询下载状态失败(batch_id=%s, attempt=%s/%s): %s",
                batch_id,
                attempt,
                retry_count,
                exc,
            )
            time.sleep(DOWNLOAD_META_RETRY_DELAYS_SECONDS[attempt - 1])

    if last_error is not None:
        job["last_error_at"] = utc_now_iso()
        job["error_message"] = str(last_error)
        jobs[batch_id] = job
        save_jobs(jobs)
        logger.warning(
            "轮询下载状态连续失败，保留原状态等待下轮继续重试(batch_id=%s, status=%s): %s",
            batch_id,
            job.get("status", ""),
            last_error,
        )


def find_archive_member(archive_path: Path) -> str:
    """找到 SIMPLE_CSV 压缩包中的主数据文件。"""
    with zipfile.ZipFile(archive_path, "r") as archive:
        candidate_names = [
            member
            for member in archive.namelist()
            if not member.endswith("/") and member.lower().endswith((".txt", ".csv"))
        ]
    if not candidate_names:
        raise FileNotFoundError(f"压缩包中未找到可解析的数据文件: {archive_path}")
    candidate_names.sort()
    return candidate_names[0]


def download_archive(job: dict[str, str], jobs: dict[str, dict[str, str]]) -> Path:
    """下载已完成的 GBIF 压缩包到本地缓存目录。"""
    archive_path = DOWNLOAD_CACHE_DIR / f"{job['download_key']}.zip"
    if archive_path.exists():
        job["archive_path"] = str(archive_path)
        job["status"] = "DOWNLOADED"
        jobs[job["batch_id"]] = job
        save_jobs(jobs)
        return archive_path

    last_error: Exception | None = None
    for attempt in range(1, DOWNLOAD_ARCHIVE_RETRY + 1):
        try:
            result = occurrences.download_get(job["download_key"], path=str(DOWNLOAD_CACHE_DIR))
            archive_path = Path(result["path"])
            job["archive_path"] = str(archive_path)
            job["status"] = "DOWNLOADED"
            jobs[job["batch_id"]] = job
            save_jobs(jobs)
            return archive_path
        except Exception as exc:  # pragma: no cover - 外部网络错误
            last_error = exc
            logger.warning(
                "下载压缩包失败(batch_id=%s, attempt=%s/%s): %s",
                job["batch_id"],
                attempt,
                DOWNLOAD_ARCHIVE_RETRY,
                exc,
            )
            time.sleep(attempt)

    if last_error is not None:
        raise last_error
    raise RuntimeError(f"下载压缩包失败: {job['batch_id']}")


def has_local_archive(job: dict[str, str]) -> bool:
    """判断 job 是否已有可复用的本地压缩包。"""
    archive_path = str(job.get("archive_path", "")).strip()
    if archive_path:
        return Path(archive_path).exists()

    download_key = str(job.get("download_key", "")).strip()
    if not download_key:
        return False
    return (DOWNLOAD_CACHE_DIR / f"{download_key}.zip").exists()


def is_job_active(job: dict[str, str]) -> bool:
    """判断 job 是否处于活跃状态。"""
    return job.get("status", "") in ACTIVE_JOB_STATUSES


def is_job_failed(job: dict[str, str]) -> bool:
    """判断 job 是否处于失败状态。"""
    return job.get("status", "") in FAILED_JOB_STATUSES


def should_submit_job(job: dict[str, str] | None) -> bool:
    """判断 job 是否需要重新提交。"""
    return job is None or (is_job_failed(job) and not has_local_archive(job))


def is_job_ready_to_parse(job: dict[str, str]) -> bool:
    """判断 job 是否已准备好进入解析阶段。"""
    return job.get("status", "") in {"SUCCEEDED", "DOWNLOADED"} or (
        is_job_failed(job) and has_local_archive(job)
    )


def iter_archive_chunks(archive_path: Path) -> Iterable[pd.DataFrame]:
    """按 chunk 迭代读取 SIMPLE_CSV 压缩包内容。"""
    member_name = find_archive_member(archive_path)
    with zipfile.ZipFile(archive_path, "r") as archive:
        with archive.open(member_name, "r") as file:
            yield from pd.read_csv(
                file,
                sep="\t",
                keep_default_na=False,
                encoding="utf-8",
                dtype=str,
                chunksize=ARCHIVE_CHUNK_SIZE,
            )


def normalize_chunk(chunk: pd.DataFrame, batch: DownloadBatch) -> pd.DataFrame:
    """将下载结果标准化为 geolocations 输出格式。"""
    if len(chunk) == 0:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    rename_map = {
        "decimalLatitude": "latitude",
        "decimalLongitude": "longitude",
        "datasetName": "source",
        "country": "location",
        "countryCode": "countryCode",
    }
    normalized = chunk.rename(columns=rename_map).copy()

    for column_name in ["speciesKey", "latitude", "longitude", "year", "coordinateUncertaintyInMeters"]:
        if column_name not in normalized.columns:
            normalized[column_name] = pd.NA

    if "location" not in normalized.columns:
        normalized["location"] = normalized.get("countryCode", batch.country_code)
    normalized["location"] = normalized["location"].replace("", pd.NA).fillna(
        normalized.get("countryCode", batch.country_code)
    )

    if "source" not in normalized.columns:
        normalized["source"] = ""
    normalized["source"] = normalized["source"].where(normalized["source"].notna(), "").astype(str)

    for taxonomy_column in ["phylum", "class", "order", "family", "genus", "species"]:
        if taxonomy_column not in normalized.columns:
            normalized[taxonomy_column] = ""
        normalized[taxonomy_column] = (
            normalized[taxonomy_column].where(normalized[taxonomy_column].notna(), "").astype(str)
        )

    normalized["speciesKey"] = pd.to_numeric(normalized["speciesKey"], errors="coerce")
    normalized["latitude"] = pd.to_numeric(normalized["latitude"], errors="coerce")
    normalized["longitude"] = pd.to_numeric(normalized["longitude"], errors="coerce")
    normalized["year"] = pd.to_numeric(normalized["year"], errors="coerce")
    normalized["coordinateUncertaintyInMeters"] = pd.to_numeric(
        normalized["coordinateUncertaintyInMeters"],
        errors="coerce",
    )

    normalized = normalized.dropna(
        subset=["speciesKey", "latitude", "longitude", "year", "coordinateUncertaintyInMeters"]
    )
    normalized["speciesKey"] = normalized["speciesKey"].astype(int)
    normalized["year"] = normalized["year"].astype(int)

    normalized = normalized.loc[normalized["speciesKey"].isin(batch.species_keys)]
    if "countryCode" in normalized.columns:
        normalized["countryCode"] = normalized["countryCode"].astype(str).str.upper()
        normalized = normalized.loc[normalized["countryCode"] == batch.country_code]
    normalized = normalized.loc[
        (normalized["year"] >= YEAR_MIN)
        & (normalized["year"] <= YEAR_MAX)
        & (normalized["coordinateUncertaintyInMeters"] >= 0)
        & (normalized["coordinateUncertaintyInMeters"] < MAX_COORDINATE_UNCERTAINTY)
    ]

    if "basisOfRecord" in normalized.columns:
        normalized["basisOfRecord"] = normalized["basisOfRecord"].astype(str).str.upper()
        normalized = normalized.loc[normalized["basisOfRecord"] == "HUMAN_OBSERVATION"]
    if "occurrenceStatus" in normalized.columns:
        normalized["occurrenceStatus"] = normalized["occurrenceStatus"].astype(str).str.upper()
        normalized = normalized.loc[normalized["occurrenceStatus"] == "PRESENT"]
    if "hasGeospatialIssues" in normalized.columns:
        normalized["hasGeospatialIssues"] = normalized["hasGeospatialIssues"].astype(str).str.upper()
        normalized = normalized.loc[normalized["hasGeospatialIssues"].isin({"FALSE", "0"})]

    normalized = normalized.drop_duplicates(subset=["speciesKey", "latitude", "longitude", "year"])
    normalized = normalized.loc[:, OUTPUT_COLUMNS].copy()
    return normalized.reset_index(drop=True)


def load_existing_output_keys() -> set[tuple[int, float, float, int]]:
    """读取现有 geolocations 文件中的去重键。"""
    if not OUTPUT_FILE_PATH.exists():
        return set()

    seen_keys: set[tuple[int, float, float, int]] = set()
    for chunk in pd.read_csv(
        OUTPUT_FILE_PATH,
        keep_default_na=False,
        encoding="utf-8",
        usecols=["speciesKey", "latitude", "longitude", "year"],
        chunksize=ARCHIVE_CHUNK_SIZE,
    ):
        chunk["speciesKey"] = pd.to_numeric(chunk["speciesKey"], errors="coerce")
        chunk["latitude"] = pd.to_numeric(chunk["latitude"], errors="coerce")
        chunk["longitude"] = pd.to_numeric(chunk["longitude"], errors="coerce")
        chunk["year"] = pd.to_numeric(chunk["year"], errors="coerce")
        chunk = chunk.dropna(subset=["speciesKey", "latitude", "longitude", "year"])
        for row in chunk.itertuples(index=False):
            seen_keys.add((int(row.speciesKey), float(row.latitude), float(row.longitude), int(row.year)))

    logger.info("现有 geolocations 去重键数量: %s", len(seen_keys))
    return seen_keys


def append_records(
    records: pd.DataFrame,
    seen_keys: set[tuple[int, float, float, int]],
) -> tuple[int, set[tuple[int, float, float, int]]]:
    """将新记录去重后追加写入 geolocations.csv。"""
    if len(records) == 0:
        return 0, seen_keys

    write_rows: list[dict[str, object]] = []
    for row in records.to_dict(orient="records"):
        dedupe_key = (
            int(row["speciesKey"]),
            float(row["latitude"]),
            float(row["longitude"]),
            int(row["year"]),
        )
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)
        write_rows.append({column: row.get(column) for column in OUTPUT_COLUMNS})

    if not write_rows:
        return 0, seen_keys

    write_df = pd.DataFrame(write_rows, columns=OUTPUT_COLUMNS)
    file_exists = OUTPUT_FILE_PATH.exists()
    write_df.to_csv(
        OUTPUT_FILE_PATH,
        mode="a",
        header=not file_exists,
        index=False,
        encoding="utf-8",
    )
    return len(write_df), seen_keys


def mark_pairs_completed(
    batch: DownloadBatch,
    processed_pairs: set[tuple[int, str]],
) -> set[tuple[int, str]]:
    """在 pair 级进度文件中标记当前批次完成。"""
    pending_pairs = get_batch_pending_pairs(batch, processed_pairs)
    if not pending_pairs:
        return processed_pairs

    with open(PROGRESS_FETCH_PATH, "a", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        for species_key, country_code in pending_pairs:
            writer.writerow([species_key, country_code])
            processed_pairs.add((species_key, country_code))

    logger.info("写入完成 pair 数量: %s (batch_id=%s)", len(pending_pairs), batch.batch_id)
    return processed_pairs


def process_downloaded_job(
    batch: DownloadBatch,
    job: dict[str, str],
    jobs: dict[str, dict[str, str]],
    processed_pairs: set[tuple[int, str]],
    seen_output_keys: set[tuple[int, float, float, int]],
) -> tuple[set[tuple[int, str]], set[tuple[int, float, float, int]]]:
    """下载、解析并写出单个 SUCCEEDED job。"""
    archive_path = download_archive(job, jobs)
    total_written = 0

    for chunk in iter_archive_chunks(archive_path):
        normalized = normalize_chunk(chunk, batch)
        written_count, seen_output_keys = append_records(normalized, seen_output_keys)
        total_written += written_count

    processed_pairs = mark_pairs_completed(batch, processed_pairs)

    job["status"] = "COMPLETED"
    job["archive_path"] = str(archive_path)
    job["finished_at"] = utc_now_iso()
    job["error_message"] = ""
    jobs[batch.batch_id] = job
    save_jobs(jobs)

    logger.info(
        "批次处理完成: batch_id=%s, country=%s, records_written=%s",
        batch.batch_id,
        batch.country_code,
        total_written,
    )
    return processed_pairs, seen_output_keys


def sync_all_accounts_from_gbif(
    accounts: list[GbifAccount],
    jobs: dict[str, dict[str, str]],
) -> dict[str, int]:
    """从 GBIF download_list 同步所有账号的真实任务状态。

    对每个账号调用 GBIF download_list API 取得最近 20 条下载记录，
    统计每个账号在 GBIF 上真实占用的活跃槽位数，同时将本地仍标记为
    活跃但 GBIF 已变更状态（SUCCEEDED / FAILED 等）的 job 更新到最新。

    Returns:
        dict[str, int]: 账号名 → GBIF 真实活跃任务数。
            如果某账号 API 调用失败，回退到本地活跃计数。
    """
    gbif_key_status: dict[str, str] = {}
    real_active_counts: dict[str, int] = {account.name: 0 for account in accounts}

    for account in accounts:
        try:
            result = occurrences.download_list(user=account.user, pwd=account.pwd, limit=20)
        except Exception as exc:
            logger.warning("获取账号 %s 的下载列表失败，回退到本地计数: %s", account.name, exc)
            real_active_counts[account.name] = sum(
                1
                for job in jobs.values()
                if is_job_active(job) and job.get("account_name", "") == account.name
            )
            continue

        for item in result.get("results", []):
            key = str(item.get("key", "")).strip()
            status = str(item.get("status", "")).strip().upper()
            if not key:
                continue
            gbif_key_status[key] = status
            if status in ACTIVE_JOB_STATUSES:
                real_active_counts[account.name] += 1

        logger.info(
            "账号 %s 的 GBIF 真实活跃任务数: %s",
            account.name,
            real_active_counts[account.name],
        )

    should_save = False
    for job in list(jobs.values()):
        dk = str(job.get("download_key", "")).strip()
        if not dk or dk not in gbif_key_status:
            continue
        gbif_status = gbif_key_status[dk]
        local_status = job.get("status", "")
        if local_status not in ACTIVE_JOB_STATUSES or gbif_status in ACTIVE_JOB_STATUSES:
            continue

        if gbif_status == "SUCCEEDED":
            job["status"] = "SUCCEEDED"
            job["finished_at"] = job["finished_at"] or utc_now_iso()
            job["failure_stage"] = ""
            job["error_message"] = ""
        elif gbif_status in FAILED_JOB_STATUSES:
            job["status"] = gbif_status
            job["finished_at"] = utc_now_iso()
            job["failure_stage"] = "remote"
            job["last_error_at"] = utc_now_iso()
        job["last_polled_at"] = utc_now_iso()
        jobs[job["batch_id"]] = job
        should_save = True
        logger.info(
            "从 GBIF 同步 job 状态: batch_id=%s, %s → %s",
            job["batch_id"],
            local_status,
            gbif_status,
        )

    if should_save:
        save_jobs(jobs)
    return real_active_counts


def can_submit_more_jobs(real_active_count: int, account: GbifAccount) -> bool:
    """判断指定账号是否还能继续提交任务。"""
    return real_active_count < account.max_active_jobs


def refresh_active_jobs(jobs: dict[str, dict[str, str]]) -> None:
    """轮询所有活跃 job。"""
    for job in list(jobs.values()):
        if is_job_active(job):
            try:
                poll_job_status(job, jobs)
            except Exception as exc:
                logger.error("轮询下载状态失败并标记 job 失败(batch_id=%s): %s", job["batch_id"], exc)
                update_failed_job(job, jobs, exc, failure_stage="poll")


def count_remaining_pairs(
    step3_pairs: pd.DataFrame,
    processed_pairs: set[tuple[int, str]],
) -> int:
    """统计尚未完成的 pair 数量。"""
    all_pairs = set(zip(step3_pairs["species_key"], step3_pairs["country_code"]))
    return len(all_pairs - processed_pairs)


def update_failed_job(
    job: dict[str, str],
    jobs: dict[str, dict[str, str]],
    error: Exception,
    failure_stage: str,
) -> None:
    """记录失败 job 的错误信息。"""
    job["status"] = "FAILED"
    job["finished_at"] = utc_now_iso()
    job["last_error_at"] = utc_now_iso()
    job["failure_stage"] = failure_stage
    job["retry_count"] = str(parse_positive_int(job.get("retry_count"), 0) + 1)
    job["error_message"] = str(error)
    jobs[job["batch_id"]] = job
    save_jobs(jobs)


def create_failed_job_record(
    batch: DownloadBatch,
    account: GbifAccount,
    error: Exception,
    previous_job: dict[str, str] | None,
    failure_stage: str,
) -> dict[str, str]:
    """创建失败 job 记录。"""
    failed_job = create_job_record(
        batch=batch,
        account=account,
        download_key="",
        status="FAILED",
        previous_job=previous_job,
    )
    failed_job["finished_at"] = utc_now_iso()
    failed_job["last_error_at"] = utc_now_iso()
    failed_job["failure_stage"] = failure_stage
    failed_job["retry_count"] = str(parse_positive_int(failed_job.get("retry_count"), 0) + 1)
    failed_job["error_message"] = str(error)
    return failed_job


def find_next_batch_for_account(
    batches: list[DownloadBatch],
    batch_account_map: dict[str, str],
    processed_pairs: set[tuple[int, str]],
    jobs: dict[str, dict[str, str]],
    account_name: str,
    skip_batch_ids: set[str] | None = None,
) -> DownloadBatch | None:
    """为指定账号查找下一个可提交批次。"""
    for batch in batches:
        if batch_account_map.get(batch.batch_id) != account_name:
            continue
        if skip_batch_ids and batch.batch_id in skip_batch_ids:
            continue
        if not get_batch_pending_pairs(batch, processed_pairs):
            continue
        if should_submit_job(jobs.get(batch.batch_id)):
            return batch
    return None


def submit_pending_batches_for_account(
    account: GbifAccount,
    batches: list[DownloadBatch],
    batch_account_map: dict[str, str],
    processed_pairs: set[tuple[int, str]],
    jobs: dict[str, dict[str, str]],
    real_active_count: int,
) -> int:
    """为指定账号持续补足待提交任务。"""
    submitted_count = 0
    current_active = real_active_count
    failed_in_round: set[str] = set()

    while can_submit_more_jobs(current_active, account):
        candidate_batch = find_next_batch_for_account(
            batches=batches,
            batch_account_map=batch_account_map,
            processed_pairs=processed_pairs,
            jobs=jobs,
            account_name=account.name,
            skip_batch_ids=failed_in_round,
        )
        if candidate_batch is None:
            break

        try:
            submit_download_job(candidate_batch, account, jobs)
            submitted_count += 1
            current_active += 1
        except Exception as exc:
            logger.error(
                "提交下载任务失败(account=%s, batch_id=%s): %s",
                account.name,
                candidate_batch.batch_id,
                exc,
            )
            jobs[candidate_batch.batch_id] = create_failed_job_record(
                batch=candidate_batch,
                account=account,
                error=exc,
                previous_job=jobs.get(candidate_batch.batch_id),
                failure_stage="submit",
            )
            save_jobs(jobs)
            failed_in_round.add(candidate_batch.batch_id)

    return submitted_count


def finalize_completed_batches_without_pending_pairs(
    batch_lookup: dict[str, DownloadBatch],
    jobs: dict[str, dict[str, str]],
    processed_pairs: set[tuple[int, str]],
) -> None:
    """将已无待处理 pair 的批次补记为完成。"""
    for batch_id, job in list(jobs.items()):
        batch = batch_lookup.get(batch_id)
        if batch is None:
            continue
        if get_batch_pending_pairs(batch, processed_pairs):
            continue
        if job["status"] != "COMPLETED":
            job["status"] = "COMPLETED"
            job["finished_at"] = job["finished_at"] or utc_now_iso()
            jobs[batch_id] = job
            save_jobs(jobs)


def process_ready_jobs(
    batch_lookup: dict[str, DownloadBatch],
    jobs: dict[str, dict[str, str]],
    processed_pairs: set[tuple[int, str]],
    seen_output_keys: set[tuple[int, float, float, int]],
) -> tuple[int, set[tuple[int, str]], set[tuple[int, float, float, int]]]:
    """处理所有可进入解析阶段的 job。"""
    processed_count = 0
    finalize_completed_batches_without_pending_pairs(batch_lookup, jobs, processed_pairs)

    for batch_id, job in list(jobs.items()):
        batch = batch_lookup.get(batch_id)
        if batch is None:
            continue
        if not get_batch_pending_pairs(batch, processed_pairs):
            continue
        if not is_job_ready_to_parse(job):
            continue

        try:
            processed_pairs, seen_output_keys = process_downloaded_job(
                batch=batch,
                job=job,
                jobs=jobs,
                processed_pairs=processed_pairs,
                seen_output_keys=seen_output_keys,
            )
            processed_count += 1
        except Exception as exc:
            logger.error("处理下载包失败(batch_id=%s): %s", batch_id, exc)
            update_failed_job(job, jobs, exc, failure_stage="parse")

    return processed_count, processed_pairs, seen_output_keys


def main() -> None:
    """执行下载版 step4 全流程。"""
    ensure_runtime_files()
    accounts = build_gbif_accounts()
    logger.info(
        "已加载 GBIF 账号: %s",
        ", ".join(f"{account.name}(max_active={account.max_active_jobs})" for account in accounts),
    )
    step3_pairs = read_step3_pairs()
    if len(step3_pairs) == 0:
        logger.warning("step3 没有任何 has_data == 1 的记录，跳过下载")
        return

    processed_pairs = load_processed_pairs()
    batches = build_batches(step3_pairs)
    batch_lookup = {batch.batch_id: batch for batch in batches}
    jobs = load_jobs()
    batch_account_map = {
        batch.batch_id: select_account_for_batch(batch.batch_id, accounts).name for batch in batches
    }
    batch_account_map.update(assign_accounts_to_existing_jobs(jobs, accounts))
    seen_output_keys = load_existing_output_keys()

    while True:
        remaining_pairs = count_remaining_pairs(step3_pairs, processed_pairs)
        if remaining_pairs == 0:
            logger.info("所有 pair 已完成")
            break

        real_active_counts = sync_all_accounts_from_gbif(accounts, jobs)
        refresh_active_jobs(jobs)

        processed_this_round, processed_pairs, seen_output_keys = process_ready_jobs(
            batch_lookup=batch_lookup,
            jobs=jobs,
            processed_pairs=processed_pairs,
            seen_output_keys=seen_output_keys,
        )

        submitted_this_round = 0
        for account in accounts:
            submitted_this_round += submit_pending_batches_for_account(
                account=account,
                batches=batches,
                batch_account_map=batch_account_map,
                processed_pairs=processed_pairs,
                jobs=jobs,
                real_active_count=real_active_counts.get(account.name, 0),
            )

        remaining_pairs = count_remaining_pairs(step3_pairs, processed_pairs)
        active_jobs = [job for job in jobs.values() if is_job_active(job)]
        logger.info(
            "当前剩余 pair=%s, active_jobs=%s, submitted_this_round=%s, processed_batches=%s",
            remaining_pairs,
            len(active_jobs),
            submitted_this_round,
            processed_this_round,
        )

        if remaining_pairs == 0:
            break

        if active_jobs:
            time.sleep(POLL_INTERVAL_SECONDS)
            continue

        unresolved_batches = [
            batch
            for batch in batches
            if get_batch_pending_pairs(batch, processed_pairs)
            and is_job_failed(jobs.get(batch.batch_id, {}))
        ]
        if unresolved_batches and submitted_this_round == 0 and processed_this_round == 0:
            failed_batch_ids = ", ".join(batch.batch_id for batch in unresolved_batches[:10])
            logger.warning("存在失败批次，当前运行停止。示例 batch_id: %s", failed_batch_ids)
            break

        if submitted_this_round == 0 and processed_this_round == 0:
            logger.warning("当前没有可继续推进的批次，运行结束")
            break


if __name__ == "__main__":
    main()
