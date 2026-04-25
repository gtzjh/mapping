"""
用途：
    从 AWS S3 GBIF 开放快照读取 occurrence Parquet，按年份和大洲筛选维管植物出现记录并导出本地文件。

核心流程：
    1. 检测或使用指定快照日期。
    2. 加载 ISO 国家代码表并构建大洲映射。
    3. 逐个执行“年份 + 大洲” DuckDB 查询并导出 Parquet。
    4. 查询失败时按策略重试；若单次查询超时则中断后再进入重试或后续任务。

参考文档：
    - GBIF AWS Open Data: s3://gbif-open-data-ap-southeast-2/occurrence/YYYY-MM-DD/
    - DuckDB httpfs / S3 读取与 HTTP 超时配置

输入目录与命名：
    - GBIF 源数据：s3://{BUCKET}/occurrence/{SNAPSHOT_DATE}/occurrence.parquet/*
    - 国家代码表：data/ISO_3166-1_alpha-2.csv

输出目录与命名：
    - 输出目录：data/GBIF_download/
    - 输出文件：{continent}_{year}.parquet

需配置参数：
    - YEAR_MIN, YEAR_MAX, CONTINENT_LIST, MAX_COORDINATE_UNCERTAINTY
    - SNAPSHOT_DATE, THREADS, MEMORY_LIMIT, USE_PROXY, PROXY_URL
    - HTTP_TIMEOUT_SECONDS, QUERY_WALL_TIMEOUT_SECONDS, QUERY_RETRY_ATTEMPTS

注意：
    - 任务按“年份 + 大洲”顺序逐个执行，DuckDB 内部可并行扫描。
    - 代理或网络持续异常时，超时会中断当前查询并进入重试或后续任务。
"""

import logging
import os
import re
import threading
import time
from itertools import product
from pathlib import Path

import boto3
import duckdb
import pandas as pd
from botocore import UNSIGNED
from botocore.config import Config
from tenacity import RetryCallState, retry, stop_after_attempt, wait_exponential


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    force=True,
)
logger = logging.getLogger(__name__)


# 关键变量
YEAR_MIN = 2016
YEAR_MAX = 2025
MAX_COORDINATE_UNCERTAINTY = 10
CONTINENT_LIST = [
    "europe",
    "north_america",
    "africa",
    "asia",
    "oceania",
    "south_america",
]

# 文件存储路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = DATA_DIR / "GBIF_download"
ISO_COUNTRY_CSV = DATA_DIR / "ISO_3166-1_alpha-2.csv"

# S3存储桶链接
REGION = "ap-southeast-2"
BUCKET = "gbif-open-data-ap-southeast-2"
OCCURRENCE_PREFIX = "occurrence/"

# 运行设置
SNAPSHOT_DATE: str | None = None
THREADS = 16
MEMORY_LIMIT = "12GB"
USE_PROXY = True
PROXY_URL = "http://localhost:7890"
HTTP_RETRIES = 10
HTTP_RETRY_WAIT_MS = 1000
HTTP_RETRY_BACKOFF = 4
HTTP_TIMEOUT_SECONDS = 120
QUERY_WALL_TIMEOUT_SECONDS = 600
QUERY_RETRY_ATTEMPTS = 3
QUERY_RETRY_MULTIPLIER = 1
QUERY_RETRY_MIN_SECONDS = 30
QUERY_RETRY_MAX_SECONDS = 300

GEO_ISSUES = [
    "ZERO_COORDINATE",
    "COORDINATE_INVALID",
    "COORDINATE_OUT_OF_RANGE",
    "COUNTRY_COORDINATE_MISMATCH",
]
_GEO_ISSUE_LIST = ", ".join(f"'{item}'" for item in GEO_ISSUES)

DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _sql_quote(value: str) -> str:
    """Escape a Python string for DuckDB SQL literal usage."""
    return value.replace("'", "''")


def load_continent_country_codes(csv_path: Path) -> dict[str, list[str]]:
    """Load ISO 3166-1 alpha-2 CSV and return a mapping of continent slug to country codes.

    Continent slugs match CONTINENT_LIST format (lowercase, spaces replaced by underscores),
    e.g. "North America" -> "north_america".
    """
    df = pd.read_csv(csv_path, dtype=str, encoding="utf-8", keep_default_na=False)
    mapping: dict[str, list[str]] = {}
    for continent_name, group in df.groupby("Continent"):
        slug = continent_name.lower().replace(" ", "_")
        mapping[slug] = sorted(group["Code"].dropna().tolist())
    return mapping


def initialize_global_proxy(proxy_url: str | None) -> str | None:
    """Apply module-level proxy settings and return active proxy."""
    if not USE_PROXY:
        logger.info("Proxy disabled for this run.")
        return None
    if not proxy_url:
        logger.info("USE_PROXY is enabled but PROXY_URL is empty; continuing without proxy.")
        return None

    os.environ["http_proxy"] = proxy_url
    os.environ["https_proxy"] = proxy_url
    os.environ["HTTP_PROXY"] = proxy_url
    os.environ["HTTPS_PROXY"] = proxy_url
    # Keep S3 traffic proxied when local proxy is explicitly requested.
    os.environ.pop("NO_PROXY", None)
    os.environ.pop("no_proxy", None)
    logger.info("Using local proxy: %s", proxy_url)
    return proxy_url


def detect_latest_snapshot_date(region: str, bucket: str, proxy_url: str | None) -> str:
    """Detect latest YYYY-MM-DD snapshot under occurrence/ prefix."""
    client_config = Config(signature_version=UNSIGNED)
    if proxy_url:
        client_config = Config(
            signature_version=UNSIGNED,
            proxies={"http": proxy_url, "https": proxy_url},
        )
    client = boto3.client(
        "s3",
        region_name=region,
        config=client_config,
    )
    paginator = client.get_paginator("list_objects_v2")
    pages = paginator.paginate(Bucket=bucket, Prefix=OCCURRENCE_PREFIX, Delimiter="/")

    candidates: list[str] = []
    for page in pages:
        prefixes = page.get("CommonPrefixes", [])
        for item in prefixes:
            raw_prefix = item.get("Prefix", "")
            # expected: occurrence/YYYY-MM-DD/
            parts = raw_prefix.strip("/").split("/")
            if len(parts) != 2:
                continue
            _, date_part = parts
            if DATE_PATTERN.match(date_part):
                candidates.append(date_part)

    if not candidates:
        raise RuntimeError(
            f"Cannot detect snapshot under s3://{bucket}/{OCCURRENCE_PREFIX}"
        )

    snapshot_date = max(candidates)
    logger.info("Detected latest snapshot: %s", snapshot_date)
    return snapshot_date


def build_query_sql(
    s3_glob_path: str,
    year: int,
    country_codes: list[str],
    output_path: str,
) -> str:
    """Build DuckDB SQL that exports one year-continent task into one parquet file."""
    assert isinstance(year, int), "year must be int"
    assert country_codes, "country_codes must not be empty"
    codes_literal = ", ".join(f"'{_sql_quote(c)}'" for c in country_codes)
    return f"""
    COPY (
      SELECT
        TRY_CAST(src.specieskey AS BIGINT) AS specieskey,
        src.countrycode AS countryCode,
        src.decimallatitude AS decimalLatitude,
        src.decimallongitude AS decimalLongitude,
        src.coordinateuncertaintyinmeters AS coordinateUncertaintyInMeters,
        src.datasetkey AS datasetKey,
        src.phylum,
        src."class",
        src."order",
        src.family,
        src.genus,
        src.species,
        src.scientificname AS scientificName,
        src.year,
        src.month,
        src.day
      FROM read_parquet('{s3_glob_path}', hive_partitioning=false) AS src
      WHERE src.phylum = 'Tracheophyta'
        AND src.countrycode IN ({codes_literal})
        AND src.occurrencestatus = 'PRESENT'
        AND src.basisofrecord = 'HUMAN_OBSERVATION'
        AND src.year = {year}
        AND src.decimallatitude IS NOT NULL
        AND src.decimallongitude IS NOT NULL
        AND src.coordinateuncertaintyinmeters BETWEEN 0 AND {MAX_COORDINATE_UNCERTAINTY}
        AND (
          src.issue IS NULL
          OR NOT list_has_any(src.issue, [{_GEO_ISSUE_LIST}])
        )
    ) TO '{output_path}' (FORMAT PARQUET);
    """


def _log_query_retry(retry_state: RetryCallState) -> None:
    """Log query retries with attempt index and root error."""
    error = ""
    if retry_state.outcome and retry_state.outcome.failed:
        error = str(retry_state.outcome.exception())
    logger.warning(
        "Query failed at attempt %s: %s. Retrying...",
        retry_state.attempt_number,
        error,
    )


@retry(
    stop=stop_after_attempt(QUERY_RETRY_ATTEMPTS),
    wait=wait_exponential(
        multiplier=QUERY_RETRY_MULTIPLIER,
        min=QUERY_RETRY_MIN_SECONDS,
        max=QUERY_RETRY_MAX_SECONDS,
    ),
    before_sleep=_log_query_retry,
    reraise=True,
)
def execute_query(
    con: duckdb.DuckDBPyConnection,
    s3_glob_path: str,
    year: int,
    country_codes: list[str],
    output_path: Path,
    query_wall_timeout_seconds: int,
) -> None:
    """Execute one year-continent query with retry and export to parquet."""
    sql = build_query_sql(
        s3_glob_path=s3_glob_path,
        year=year,
        country_codes=country_codes,
        output_path=output_path.as_posix(),
    )
    finished = threading.Event()

    def _interrupt_query_if_needed() -> None:
        if finished.is_set():
            return
        logger.error(
            "Query exceeded wall timeout (%ss), interrupting: year=%s output=%s",
            query_wall_timeout_seconds,
            year,
            output_path.name,
        )
        try:
            con.interrupt()
        except Exception as exc:
            logger.warning(
                "Failed to interrupt timed out query: year=%s output=%s error=%s",
                year,
                output_path.name,
                exc,
            )

    timer = threading.Timer(query_wall_timeout_seconds, _interrupt_query_if_needed)
    timer.daemon = True
    timer.start()
    try:
        con.execute(sql)
    finally:
        finished.set()
        timer.cancel()


def should_skip_existing_output(path: Path) -> bool:
    """Return True when a valid existing output should be kept and skipped.
    
    Uses pandas to read parquet files and verify they contain valid data.
    Deletes files that cannot be read or are empty.
    """
    if not path.exists():
        return False

    if path.stat().st_size == 0:
        logger.warning("Found empty output file, removing and rerunning: %s", path.name)
        path.unlink()
        return False

    try:
        df = pd.read_parquet(path)
        if df.empty:
            logger.warning("Found empty parquet file (no rows), removing and rerunning: %s", path.name)
            path.unlink()
            return False
        logger.info("Verified valid parquet file: %s (rows=%d)", path.name, len(df))
        return True
    except Exception as e:
        logger.warning("Failed to read parquet file, removing and rerunning: %s - error: %s", path.name, str(e))
        path.unlink()
        return False


def _slugify_continent(continent: str) -> str:
    """Convert continent label to safe output file stem."""
    normalized = re.sub(r"[^a-z0-9]+", "_", continent.lower()).strip("_")
    return normalized or "unknown"


def main() -> None:
    """Execute AWS filtering pipeline by year and continent tasks."""
    # 校验运行参数，避免无效配置进入主流程。
    if SNAPSHOT_DATE is not None and DATE_PATTERN.match(SNAPSHOT_DATE) is None:
        raise ValueError("SNAPSHOT_DATE must match YYYY-MM-DD")
    if THREADS < 1:
        raise ValueError("THREADS must be >= 1")
    if HTTP_TIMEOUT_SECONDS < 1:
        raise ValueError("HTTP_TIMEOUT_SECONDS must be >= 1")
    if QUERY_WALL_TIMEOUT_SECONDS < 1:
        raise ValueError("QUERY_WALL_TIMEOUT_SECONDS must be >= 1")
    if QUERY_RETRY_ATTEMPTS < 1:
        raise ValueError("QUERY_RETRY_ATTEMPTS must be >= 1")

    # 初始化全局代理设置，并启动任务计时。
    active_proxy = initialize_global_proxy(PROXY_URL)

    start_monotonic = time.monotonic()

    # 准备输出目录，并确定本次要读取的 GBIF 快照路径。
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 从 ISO CSV 加载大洲 -> 国家代码映射
    continent_codes = load_continent_country_codes(ISO_COUNTRY_CSV)
    for continent in CONTINENT_LIST:
        if continent not in continent_codes:
            raise RuntimeError(
                f"Continent '{continent}' not found in {ISO_COUNTRY_CSV}. "
                f"Available: {sorted(continent_codes)}"
            )
        logger.info(
            "Continent %s: %d country codes", continent, len(continent_codes[continent])
        )

    # 构建任务队列
    tasks = [
        (year, continent)
        for year, continent in product(range(YEAR_MAX, YEAR_MIN - 1, -1), CONTINENT_LIST)
    ]

    # 确定快照日期并拼接 S3 数据源路径。
    snapshot_date = SNAPSHOT_DATE or detect_latest_snapshot_date(
        region=REGION,
        bucket=BUCKET,
        proxy_url=active_proxy,
    )
    s3_glob_path = f"s3://{BUCKET}/occurrence/{snapshot_date}/occurrence.parquet/*"

    logger.info("using snapshot path: %s", s3_glob_path)

    # 初始化 DuckDB 与 S3 访问参数，为后续筛选导出做准备。
    con = duckdb.connect()
    total_rows = 0
    total_species = 0
    completed_tasks = 0
    try:
        # 安装并加载 DuckDB httpfs 扩展以访问 S3。
        con.execute("INSTALL httpfs;")
        con.execute("LOAD httpfs;")
        # 设置 S3、并发与网络重试参数，提升远程读取稳定性。
        con.execute(f"SET s3_region='{REGION}';")
        con.execute("SET s3_use_ssl=true;")
        con.execute("SET s3_access_key_id='';")
        con.execute("SET s3_secret_access_key='';")
        con.execute(f"SET threads={THREADS};")
        con.execute(f"SET memory_limit='{MEMORY_LIMIT}';")
        con.execute("SET enable_http_metadata_cache=true;")
        con.execute("SET enable_object_cache=true;")
        con.execute(f"SET http_retries={HTTP_RETRIES};")
        con.execute(f"SET http_retry_wait_ms={HTTP_RETRY_WAIT_MS};")
        con.execute(f"SET http_retry_backoff={HTTP_RETRY_BACKOFF};")
        con.execute(f"SET http_timeout={HTTP_TIMEOUT_SECONDS};")
        if active_proxy:
            con.execute(f"SET http_proxy='{_sql_quote(active_proxy)}';")

        logger.info("Start exporting tasks: total=%s", len(tasks))
        # 逐个执行“年份 + 大洲”任务，按文件粒度输出结果。
        for task_index, (year, continent) in enumerate(tasks, start=1):
            try:
                output_path = OUTPUT_DIR / f"{_slugify_continent(continent)}_{year}.parquet"
                
                # 已有有效文件则跳过，空文件会在检查函数中被删除后重跑。
                if should_skip_existing_output(output_path):
                    logger.info(
                        "Task %s/%s skipped: output already exists (%s)",
                        task_index,
                        len(tasks),
                        output_path.name,
                    )
                    continue
                
                # 打印任务信息
                logger.info(
                    "Task %s/%s: year=%s continent=%s output=%s",
                    task_index,
                    len(tasks),
                    year,
                    continent,
                    output_path.name,
                )

                # 执行筛选查询并导出单个任务 parquet 文件。
                execute_query(
                    con=con,
                    s3_glob_path=s3_glob_path,
                    year=year,
                    country_codes=continent_codes[continent],
                    output_path=output_path,
                    query_wall_timeout_seconds=QUERY_WALL_TIMEOUT_SECONDS,
                )
                if not output_path.exists():
                    logger.warning("No output produced for year=%s continent=%s", year, continent)
                    continue

                # 统计当前任务输出行数与物种数，累加到总计指标。
                count_sql = f"""
                SELECT
                  COUNT(*) AS row_count,
                  COUNT(DISTINCT specieskey) AS species_count
                FROM read_parquet('{output_path.as_posix()}');
                """
                row_count, species_count = con.execute(count_sql).fetchone()
                total_rows += row_count
                total_species += species_count
                completed_tasks += 1
                logger.info(
                    "Completed year=%s continent=%s rows=%s species=%s",
                    year,
                    continent,
                    row_count,
                    species_count,
                )
            except Exception as e:
                logger.error(
                    "Task %s/%s failed: year=%s continent=%s error=%s",
                    task_index,
                    len(tasks),
                    year,
                    continent,
                    str(e),
                    exc_info=True,
                )
                continue

        # 基于所有输出文件重新计算全局去重物种数。
        all_parquet = sorted(OUTPUT_DIR.glob("*.parquet"))
        if all_parquet:
            files_expr = ", ".join(
                f"'{_sql_quote(parquet_path.as_posix())}'" for parquet_path in all_parquet
            )
            global_species_sql = f"""
            SELECT COUNT(DISTINCT specieskey)
            FROM read_parquet([{files_expr}]);
            """
            total_species = con.execute(global_species_sql).fetchone()[0]
        else:
            total_species = 0

        logger.info(
            "Completed task exports: completed=%s total_tasks=%s",
            completed_tasks,
            len(tasks),
        )
    finally:
        # 无论成功或失败，都确保关闭 DuckDB 连接。
        con.close()

    # 记录输出位置与汇总信息，便于后续检查运行结果。
    elapsed_seconds = round(time.monotonic() - start_monotonic, 3)

    logger.info("Output directory: %s", OUTPUT_DIR)
    logger.info(
        "Completed snapshot=%s tasks=%s completed_tasks=%s total_rows=%s total_species_global=%s elapsed=%ss",
        snapshot_date,
        len(tasks),
        completed_tasks,
        total_rows,
        total_species,
        elapsed_seconds,
    )
    logger.info(
        "Configured filters: phylum=Tracheophyta years=%s-%s max_coordinate_uncertainty=%s",
        YEAR_MIN,
        YEAR_MAX,
        MAX_COORDINATE_UNCERTAINTY,
    )


if __name__ == "__main__":
    main()
