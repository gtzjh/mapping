"""
注意，一旦设置好了 `SPECIES_KEYS_PER_BATCH`，就不能改，否则所有进度会乱掉

使用 GBIF occurrence download 异步下载 geolocations 原始数据压缩包。

- 读取 step3 产出的物种-国家组合，构建下载批次；
- 使用多个 GBIF 账号异步提交下载任务并轮询状态；
- 将所有下载结果以 zip 文件的形式保存到 `.cache/GBIF_downloads` 目录。

压缩包的解压、清洗、去重和写出 `GBIF_occurrences.parquet` 的逻辑已经迁移到
`step4-2_clean_GBIF_download.py`，需要在本脚本完成全部下载之后单独执行。

如果需要从头重新开始下载：
- 登录所有账号在 GBIF Download 页确保所有任务均已被取消；
- 删除 `.cache/GBIF_downloads` 目录下的所有文件；
- 删除 `.logs/step4_progress_batch.csv` 文件。
"""

import csv
import hashlib
import json
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml
from pygbif import occurrences


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROGRESS_SEARCH_PATH = PROJECT_ROOT / ".logs" / "step3_progress_search.csv"
DOWNLOAD_JOBS_PATH = PROJECT_ROOT / ".logs" / "step4_progress_batch.csv"
DOWNLOAD_CACHE_DIR = PROJECT_ROOT / ".cache" / "GBIF_downloads"
CONFIG_PATH = PROJECT_ROOT / "DataPreparation" / "config.yml"

DOWNLOAD_FORMAT = "SIMPLE_CSV"
# 每批提交给 GBIF 的物种 key 数量，控制单次下载任务的规模。
SPECIES_KEYS_PER_BATCH = 1
# 同时允许处于活跃状态的下载任务数量上限，避免并发过高。
MAX_ACTIVE_JOBS = 1
# 分页读取 GBIF download_list 时每页抓取的任务数。
DOWNLOAD_LIST_PAGE_SIZE = 100
# 为避免每轮同步扫描过多历史记录，限制每个账号最多扫描的页数。
DOWNLOAD_LIST_MAX_PAGES = 20
# 轮询下载任务状态的时间间隔，单位为秒。
POLL_INTERVAL_SECONDS = 120
# 查询下载任务元信息时的最大重试次数。
DOWNLOAD_META_RETRY = 3
# 失败后重试获取元信息时的等待间隔，单位为秒。
DOWNLOAD_META_RETRY_DELAYS_SECONDS = (60, 120, 180)
# 下载归档文件时的最大重试次数。
DOWNLOAD_ARCHIVE_RETRY = 6
# 只处理该年份下限及之后的数据。
YEAR_MIN = 2017
# 只处理该年份上限及之前的数据。
YEAR_MAX = 2025
MAX_COORDINATE_UNCERTAINTY = 30.0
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
ACTIVE_JOB_STATUSES = {"SUBMITTED", "PREPARING", "RUNNING"}
FAILED_JOB_STATUSES = {"FAILED", "CANCELLED", "KILLED", "SUSPENDED"}

with CONFIG_PATH.open("r", encoding="utf-8") as f:
    _config = yaml.safe_load(f) or {}

GBIF_ACCOUNTS = _config.get("gbif_accounts", {})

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


@dataclass
class DownloadJob:
    """代表一个下载任务的状态。"""

    country_code: str
    batch_id: str
    account_name: str
    account_user: str
    account_max_active_jobs: int
    species_keys: tuple[int, ...]
    download_key: str
    status: str
    submit_attempts: int = 0
    retry_count: int = 0
    failure_stage: str = ""
    submitted_at: str = ""
    finished_at: str = ""
    last_polled_at: str = ""
    last_error_at: str = ""
    archive_path: str = ""
    error_message: str = ""

    @classmethod
    def from_row(cls, row: dict[str, str]) -> "DownloadJob":
        """从 CSV 行转换为 DownloadJob。"""
        return cls(
            country_code=row.get("country_code", "").strip(),
            batch_id=row.get("batch_id", "").strip(),
            account_name=row.get("account_name", "").strip(),
            account_user=row.get("account_user", "").strip(),
            account_max_active_jobs=parse_positive_int(row.get("account_max_active_jobs"), 0),
            species_keys=tuple(json.loads(row.get("species_keys", "[]"))),
            download_key=row.get("download_key", "").strip(),
            status=row.get("status", "").strip().upper(),
            submit_attempts=parse_positive_int(row.get("submit_attempts"), 0),
            retry_count=parse_positive_int(row.get("retry_count"), 0),
            failure_stage=row.get("failure_stage", "").strip(),
            submitted_at=row.get("submitted_at", "").strip(),
            finished_at=row.get("finished_at", "").strip(),
            last_polled_at=row.get("last_polled_at", "").strip(),
            last_error_at=row.get("last_error_at", "").strip(),
            archive_path=row.get("archive_path", "").strip(),
            error_message=row.get("error_message", "").strip(),
        )

    def to_row(self) -> dict[str, str]:
        """转换为 CSV 行。"""
        return {
            "country_code": self.country_code,
            "batch_id": self.batch_id,
            "account_name": self.account_name,
            "account_user": self.account_user,
            "account_max_active_jobs": str(self.account_max_active_jobs),
            "species_keys": json.dumps(list(self.species_keys), separators=(",", ":")),
            "species_key_count": str(len(self.species_keys)),
            "download_key": self.download_key,
            "status": self.status,
            "submit_attempts": str(self.submit_attempts),
            "retry_count": str(self.retry_count),
            "failure_stage": self.failure_stage,
            "submitted_at": self.submitted_at,
            "finished_at": self.finished_at,
            "last_polled_at": self.last_polled_at,
            "last_error_at": self.last_error_at,
            "archive_path": self.archive_path,
            "error_message": self.error_message,
        }

    def mark_submitted(self, download_key: str) -> None:
        """标记为已提交。"""
        self.download_key = download_key
        self.status = "SUBMITTED"
        if not self.submitted_at:
            self.submitted_at = utc_now_iso()
        self.submit_attempts += 1

    def mark_succeeded(self) -> None:
        """标记为远端成功。"""
        self.status = "SUCCEEDED"
        if not self.finished_at:
            self.finished_at = utc_now_iso()
        self.failure_stage = ""
        self.error_message = ""

    def mark_failed(self, stage: str, exc: Exception) -> None:
        """标记为失败。"""
        self.status = "FAILED"
        self.finished_at = utc_now_iso()
        self.failure_stage = stage
        self.last_error_at = utc_now_iso()
        self.error_message = str(exc)
        self.retry_count += 1

    def mark_downloaded(self, archive_path: Path) -> None:
        """标记为已下载。"""
        self.status = "DOWNLOADED"
        self.archive_path = str(archive_path)

    def mark_polled(self, remote_status: str | None = None) -> None:
        """标记为已轮询，可选更新远端状态。"""
        self.last_polled_at = utc_now_iso()
        if not remote_status:
            return
        remote_status = remote_status.strip().upper()
        if remote_status == "SUCCEEDED":
            self.mark_succeeded()
        elif remote_status in FAILED_JOB_STATUSES:
            self.status = remote_status
            self.finished_at = utc_now_iso()
            self.failure_stage = "remote"
            self.last_error_at = utc_now_iso()

    def is_active(self) -> bool:
        """判断 job 是否处于活跃状态。"""
        return self.status in ACTIVE_JOB_STATUSES

    def is_failed(self) -> bool:
        """判断 job 是否处于失败状态。"""
        return self.status in FAILED_JOB_STATUSES

    def has_local_archive(self) -> bool:
        """判断是否有本地压缩包。"""
        if self.archive_path and Path(self.archive_path).exists():
            return True
        if self.download_key:
            return (DOWNLOAD_CACHE_DIR / f"{self.download_key}.zip").exists()
        return False

    def is_ready_to_download(self) -> bool:
        """判断是否已准备好下载。"""
        if self.status == "SUCCEEDED":
            return True
        return self.is_failed() and self.has_local_archive()

    def should_resubmit(self) -> bool:
        """判断是否需要重新提交。"""
        return self.is_failed() and not self.has_local_archive()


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
    """从配置文件构建账号列表。"""
    if not isinstance(GBIF_ACCOUNTS, dict) or not GBIF_ACCOUNTS:
        raise ValueError("GBIF 账号配置必须是非空字典")

    accounts: list[GbifAccount] = []
    for index, (key, item) in enumerate(GBIF_ACCOUNTS.items(), start=1):
        if not isinstance(item, dict):
            raise ValueError("GBIF 账号配置中的每一项必须是对象")

        user = str(item.get("user", "")).strip()
        pwd = str(item.get("pwd", "")).strip()
        email = str(item.get("email", "")).strip()
        name = str(item.get("name") or key or user or f"account_{index}").strip()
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


class JobStore:
    """集中管理下载进度的持久化和读取。"""

    def __init__(self, file_path: Path = DOWNLOAD_JOBS_PATH) -> None:
        """初始化 JobStore。"""
        self.file_path = file_path
        self._jobs: dict[str, DownloadJob] = {}
        self._dirty = False

    def load(self) -> dict[str, DownloadJob]:
        """从磁盘读取所有 job。"""
        if not self.file_path.exists():
            self._jobs = {}
            self._dirty = False
            return self._jobs

        csv.field_size_limit(10 * 1024 * 1024)
        with open(self.file_path, "r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            self._jobs = {}
            for row in reader:
                batch_id = row.get("batch_id", "").strip()
                if batch_id:
                    self._jobs[batch_id] = DownloadJob.from_row(row)
        self._dirty = False
        return self._jobs

    def save(self, jobs: dict[str, DownloadJob] | None = None) -> None:
        """将 job 保存到磁盘。"""
        if jobs is None:
            jobs = self._jobs
        else:
            self._jobs = jobs

        ordered_jobs = sorted(
            jobs.values(),
            key=lambda job: (job.country_code, job.batch_id),
        )
        with open(self.file_path, "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=JOB_FIELDS)
            writer.writeheader()
            writer.writerows([job.to_row() for job in ordered_jobs])
        self._dirty = False

    def upsert(self, job: DownloadJob) -> None:
        """更新或插入单个 job，标记为需要保存。"""
        self._jobs[job.batch_id] = job
        self._dirty = True

    def get(self, batch_id: str) -> DownloadJob | None:
        """获取单个 job。"""
        return self._jobs.get(batch_id)

    def all(self) -> dict[str, DownloadJob]:
        """获取所有 job。"""
        return self._jobs

    def flush(self) -> None:
        """如果有未保存改动，立即保存。"""
        if self._dirty:
            self.save()


def assign_accounts_to_existing_jobs(
    jobs: dict[str, DownloadJob],
    accounts: list[GbifAccount],
) -> dict[str, str]:
    """为已有 job 按当前账号列表重新分配账号信息。"""
    batch_account_map: dict[str, str] = {}

    for batch_id, job in jobs.items():
        account = select_account_for_batch(batch_id, accounts)
        batch_account_map[batch_id] = account.name

        if job.is_active():
            continue

        if (
            job.account_name != account.name
            or job.account_user != account.user
            or job.account_max_active_jobs != account.max_active_jobs
        ):
            job.account_name = account.name
            job.account_user = account.user
            job.account_max_active_jobs = account.max_active_jobs

    return batch_account_map


def ensure_runtime_files() -> None:
    """创建运行所需目录和下载进度文件。"""
    DOWNLOAD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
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


def create_download_job_from_batch(
    batch: DownloadBatch,
    account: GbifAccount,
    download_key: str = "",
    status: str = "SUBMITTED",
    previous_job: DownloadJob | None = None,
) -> DownloadJob:
    """创建或更新下载任务。"""
    previous_submit_attempts = previous_job.submit_attempts if previous_job else 0
    previous_retry_count = previous_job.retry_count if previous_job else 0
    return DownloadJob(
        country_code=batch.country_code,
        batch_id=batch.batch_id,
        account_name=account.name,
        account_user=account.user,
        account_max_active_jobs=account.max_active_jobs,
        species_keys=batch.species_keys,
        download_key=download_key,
        status=status,
        submit_attempts=previous_submit_attempts + 1,
        retry_count=previous_retry_count,
        submitted_at=utc_now_iso(),
    )


def submit_download_job(batch: DownloadBatch, account: GbifAccount, store: JobStore) -> None:
    """提交单个下载任务。"""
    previous_job = store.get(batch.batch_id)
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
    job = create_download_job_from_batch(batch, account, download_key, "SUBMITTED", previous_job)
    store.upsert(job)
    logger.info(
        "下载任务已提交: account=%s, batch_id=%s, download_key=%s",
        account.name,
        batch.batch_id,
        download_key,
    )


def poll_job_status(job: DownloadJob, store: JobStore) -> None:
    """轮询单个 job 的 GBIF 状态。"""
    download_key = job.download_key
    batch_id = job.batch_id

    last_error: Exception | None = None
    retry_count = min(DOWNLOAD_META_RETRY, len(DOWNLOAD_META_RETRY_DELAYS_SECONDS))
    for attempt in range(1, retry_count + 1):
        try:
            meta = occurrences.download_meta(download_key)
            new_status = str(meta.get("status", job.status)).strip().upper() or job.status
            job.mark_polled(new_status)
            store.upsert(job)
            return
        except Exception as exc:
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
        job.last_error_at = utc_now_iso()
        job.error_message = str(last_error)
        store.upsert(job)
        logger.warning(
            "轮询下载状态连续失败，保留原状态等待下轮继续重试(batch_id=%s, status=%s): %s",
            batch_id,
            job.status,
            last_error,
        )


def download_archive(job: DownloadJob, store: JobStore) -> Path:
    """下载已完成的 GBIF 压缩包到本地缓存目录。"""
    archive_path = DOWNLOAD_CACHE_DIR / f"{job.download_key}.zip"
    if archive_path.exists():
        job.mark_downloaded(archive_path)
        store.upsert(job)
        return archive_path

    last_error: Exception | None = None
    for attempt in range(1, DOWNLOAD_ARCHIVE_RETRY + 1):
        try:
            result = occurrences.download_get(job.download_key, path=str(DOWNLOAD_CACHE_DIR))
            archive_path = Path(result["path"])
            job.mark_downloaded(archive_path)
            store.upsert(job)
            return archive_path
        except Exception as exc:
            last_error = exc
            logger.warning(
                "下载压缩包失败(batch_id=%s, attempt=%s/%s): %s",
                job.batch_id,
                attempt,
                DOWNLOAD_ARCHIVE_RETRY,
                exc,
            )
            time.sleep(attempt)

    if last_error is not None:
        raise last_error
    raise RuntimeError(f"下载压缩包失败: {job.batch_id}")


def download_succeeded_archives(store: JobStore) -> int:
    """为所有已 SUCCEEDED 但尚未下载的 job 下载压缩包。"""
    downloaded_count = 0
    for job in list(store.all().values()):
        if not job.is_ready_to_download():
            continue
        if job.has_local_archive():
            if not job.archive_path:
                archive_path = DOWNLOAD_CACHE_DIR / f"{job.download_key}.zip"
                if archive_path.exists():
                    job.mark_downloaded(archive_path)
                    store.upsert(job)
            continue

        try:
            download_archive(job, store)
            downloaded_count += 1
        except Exception as exc:
            logger.error("下载压缩包失败并标记 job 失败(batch_id=%s): %s", job.batch_id, exc)
            job.mark_failed("download", exc)
            store.upsert(job)

    return downloaded_count


def sync_all_accounts_from_gbif(
    accounts: list[GbifAccount],
    store: JobStore,
) -> dict[str, set[str]]:
    """从 GBIF download_list 同步所有账号的真实任务状态。

    对每个账号调用 GBIF download_list API 分页读取最近的下载记录，
    统计每个账号在 GBIF 上真实占用的活跃槽位数，同时将本地仍标记为
    活跃但 GBIF 已变更状态（SUCCEEDED / FAILED 等）的 job 更新到最新。

    Returns:
        dict[str, set[str]]: 账号名 → GBIF 侧仍处于活跃状态的 download key 集合。
            如果某账号 API 调用失败，回退到本地活跃 job 的 download key 集合。
    """
    gbif_key_status: dict[str, str] = {}
    gbif_active_keys_by_account: dict[str, set[str]] = {account.name: set() for account in accounts}

    for account in accounts:
        try:
            seen_keys_for_account: set[str] = set()
            local_active_keys = {
                job.download_key
                for job in store.all().values()
                if job.is_active() and job.account_name == account.name and job.download_key
            }

            for page in range(DOWNLOAD_LIST_MAX_PAGES):
                offset = page * DOWNLOAD_LIST_PAGE_SIZE
                result = occurrences.download_list(
                    user=account.user,
                    pwd=account.pwd,
                    limit=DOWNLOAD_LIST_PAGE_SIZE,
                    offset=offset,
                )
                page_results = result.get("results", [])
                if not page_results:
                    break

                for item in page_results:
                    key = str(item.get("key", "")).strip()
                    status = str(item.get("status", "")).strip().upper()
                    if not key:
                        continue
                    seen_keys_for_account.add(key)
                    gbif_key_status[key] = status
                    if status in ACTIVE_JOB_STATUSES:
                        gbif_active_keys_by_account[account.name].add(key)

                if len(page_results) < DOWNLOAD_LIST_PAGE_SIZE:
                    break

                # 如果已经足以判定账号槽位占满，且本地活跃 job 也都已覆盖到，
                # 则无需继续向更旧的历史记录翻页。
                if (
                    len(gbif_active_keys_by_account[account.name]) >= account.max_active_jobs
                    and local_active_keys.issubset(seen_keys_for_account)
                ):
                    break
            else:
                logger.warning(
                    "账号 %s 的 download_list 已扫描到上限(%s 页, %s 条/页)，活跃任务数可能仍被低估",
                    account.name,
                    DOWNLOAD_LIST_MAX_PAGES,
                    DOWNLOAD_LIST_PAGE_SIZE,
                )
        except Exception as exc:
            logger.warning("获取账号 %s 的下载列表失败，回退到本地计数: %s", account.name, exc)
            gbif_active_keys_by_account[account.name] = {
                job.download_key
                for job in store.all().values()
                if job.is_active() and job.account_name == account.name and job.download_key
            }
            continue

        logger.info(
            "账号 %s 的 GBIF 真实活跃任务数: %s",
            account.name,
            len(gbif_active_keys_by_account[account.name]),
        )

    for job in store.all().values():
        if not job.download_key or job.download_key not in gbif_key_status:
            continue
        gbif_status = gbif_key_status[job.download_key]
        if not job.is_active() or gbif_status in ACTIVE_JOB_STATUSES:
            continue

        if gbif_status == "SUCCEEDED":
            job.mark_succeeded()
        elif gbif_status in FAILED_JOB_STATUSES:
            job.status = gbif_status
            job.finished_at = utc_now_iso()
            job.failure_stage = "remote"
            job.last_error_at = utc_now_iso()
        job.mark_polled()
        store.upsert(job)
        logger.info(
            "从 GBIF 同步 job 状态: batch_id=%s, %s → %s",
            job.batch_id,
            store.get(job.batch_id).status if store.get(job.batch_id) else job.status,
            gbif_status,
        )

    return gbif_active_keys_by_account


def build_effective_active_counts(
    accounts: list[GbifAccount],
    store: JobStore,
    gbif_active_keys_by_account: dict[str, set[str]],
) -> dict[str, int]:
    """合并 GBIF 远端状态与本地轮询结果，得到提交门控所用的活跃任务数。"""
    effective_counts: dict[str, int] = {}

    for account in accounts:
        local_active_keys = {
            job.download_key
            for job in store.all().values()
            if job.is_active() and job.account_name == account.name and job.download_key
        }
        keyless_local_active_jobs = sum(
            1
            for job in store.all().values()
            if job.is_active() and job.account_name == account.name and not job.download_key
        )
        merged_active_keys = set(gbif_active_keys_by_account.get(account.name, set()))
        merged_active_keys.update(local_active_keys)
        effective_counts[account.name] = len(merged_active_keys) + keyless_local_active_jobs
        logger.info(
            "账号 %s 的提交门控活跃任务数: GBIF=%s, local=%s, effective=%s",
            account.name,
            len(gbif_active_keys_by_account.get(account.name, set())),
            len(local_active_keys) + keyless_local_active_jobs,
            effective_counts[account.name],
        )

    return effective_counts


def refresh_active_jobs(store: JobStore) -> None:
    """轮询所有活跃 job。"""
    for job in list(store.all().values()):
        if job.is_active():
            try:
                poll_job_status(job, store)
            except Exception as exc:
                logger.error("轮询下载状态失败并标记 job 失败(batch_id=%s): %s", job.batch_id, exc)
                job.mark_failed("poll", exc)
                store.upsert(job)


def find_next_batch_for_account(
    batches: list[DownloadBatch],
    batch_account_map: dict[str, str],
    store: JobStore,
    account_name: str,
    skip_batch_ids: set[str] | None = None,
) -> DownloadBatch | None:
    """为指定账号查找下一个可提交批次。"""
    for batch in batches:
        if batch_account_map.get(batch.batch_id) != account_name:
            continue
        if skip_batch_ids and batch.batch_id in skip_batch_ids:
            continue

        job = store.get(batch.batch_id)
        if job and job.has_local_archive():
            continue

        if not job or job.should_resubmit():
            return batch
    return None


def submit_pending_batches_for_account(
    account: GbifAccount,
    batches: list[DownloadBatch],
    batch_account_map: dict[str, str],
    store: JobStore,
    real_active_count: int,
) -> int:
    """为指定账号持续补足待提交任务。"""
    submitted_count = 0
    current_active = real_active_count
    failed_in_round: set[str] = set()

    while can_submit_more_jobs(current_active, account):
        candidate_batch = find_next_batch_for_account(
            batches, batch_account_map, store, account.name, failed_in_round
        )
        if candidate_batch is None:
            break

        try:
            submit_download_job(candidate_batch, account, store)
            submitted_count += 1
            current_active += 1
        except Exception as exc:
            if is_concurrent_download_limit_error(exc):
                logger.warning(
                    "账号 %s 提交出错，停止本轮继续提交: %s",
                    account.name,
                    exc,
                )
                break
            logger.error(
                "提交下载任务失败(account=%s, batch_id=%s): %s",
                account.name,
                candidate_batch.batch_id,
                exc,
            )
            job = create_download_job_from_batch(
                candidate_batch, account, "", "FAILED", store.get(candidate_batch.batch_id)
            )
            job.mark_failed("submit", exc)
            store.upsert(job)
            failed_in_round.add(candidate_batch.batch_id)

    return submitted_count


def count_pending_batches(batches: list[DownloadBatch], store: JobStore) -> int:
    """统计仍未获得本地压缩包的批次数量。"""
    return sum(1 for batch in batches if not (job := store.get(batch.batch_id)) or not job.has_local_archive())


def can_submit_more_jobs(real_active_count: int, account: GbifAccount) -> bool:
    """判断指定账号是否还能继续提交任务。"""
    return real_active_count < account.max_active_jobs


def is_concurrent_download_limit_error(exc: Exception) -> bool:
    """判断异常是否表示 GBIF 账号已达到并发下载上限。"""
    message = str(exc).lower()
    markers = (
        "download limitation is exceeded",
        "too many simultaneous downloads",
        "error status code 420",
        "active downloads",
    )
    return any(marker in message for marker in markers)


class DownloadCoordinator:
    """下载编排协调器。"""

    def __init__(
        self,
        accounts: list[GbifAccount],
        batches: list[DownloadBatch],
        store: JobStore,
    ) -> None:
        """初始化协调器。"""
        self.accounts = accounts
        self.batches = batches
        self.store = store
        self.batch_account_map = {
            batch.batch_id: select_account_for_batch(batch.batch_id, accounts).name
            for batch in batches
        }

    def run(self) -> None:
        """执行下载编排主循环。"""
        self.store.load()
        self._assign_accounts()

        while True:
            pending_batches = count_pending_batches(self.batches, self.store)
            if pending_batches == 0:
                logger.info("所有批次的压缩包均已在本地缓存目录中")
                break

            real_active_counts = self._sync_and_refresh()
            downloaded_this_round = download_succeeded_archives(self.store)
            submitted_this_round = self._submit_all_accounts(real_active_counts)

            active_jobs = [job for job in self.store.all().values() if job.is_active()]
            logger.info(
                "当前待下载批次数量=%s, active_jobs=%s, submitted_this_round=%s, downloaded_this_round=%s",
                pending_batches,
                len(active_jobs),
                submitted_this_round,
                downloaded_this_round,
            )

            if not active_jobs and submitted_this_round == 0 and downloaded_this_round == 0:
                logger.warning("当前没有可继续推进的批次，运行结束")
                break

            if active_jobs:
                time.sleep(POLL_INTERVAL_SECONDS)

        self.store.flush()

    def _assign_accounts(self) -> None:
        """为已有 job 重新分配账号。"""
        new_map = assign_accounts_to_existing_jobs(self.store.all(), self.accounts)
        self.batch_account_map.update(new_map)
        self.store.flush()

    def _sync_and_refresh(self) -> dict[str, int]:
        """同步远端状态并刷新本地活跃任务。"""
        gbif_active_keys_by_account = sync_all_accounts_from_gbif(self.accounts, self.store)
        refresh_active_jobs(self.store)
        self.store.flush()
        return build_effective_active_counts(self.accounts, self.store, gbif_active_keys_by_account)

    def _submit_all_accounts(self, real_active_counts: dict[str, int]) -> int:
        """为所有账号补足待提交任务。"""
        submitted_total = 0
        for account in self.accounts:
            submitted_total += submit_pending_batches_for_account(
                account,
                self.batches,
                self.batch_account_map,
                self.store,
                real_active_counts.get(account.name, 0),
            )
        self.store.flush()
        return submitted_total


def main() -> None:
    """执行下载版 step4 全流程，仅负责下载 zip。"""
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
    batches = build_batches(step3_pairs)
    store = JobStore()
    coordinator = DownloadCoordinator(accounts, batches, store)
    coordinator.run()


if __name__ == "__main__":
    main()
