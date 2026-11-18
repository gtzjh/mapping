"""Filter GBIF AWS snapshots and publish yearly continent parquet files.

用途：
    从 AWS S3 GBIF 开放快照读取 occurrence Parquet；
    按年份和大洲筛选维管植物出现记录，导出本地文件。

核心流程：
    1. 检测或使用指定快照日期。
    2. 加载 ISO 国家代码表并构建大洲映射。
    3. 逐个执行“年份 + 大洲” DuckDB 查询，先导出临时 Parquet。
    4. 临时文件验证和统计通过后，再原子替换为最终输出文件。
    5. 查询失败时按策略重试；单次查询超时则中断，
       再进入重试或后续任务。

参考文档：
    - GBIF AWS Open Data:
    s3://gbif-open-data-ap-southeast-2/occurrence/YYYY-MM-DD/
    - DuckDB httpfs / S3 读取与 HTTP 超时配置

输入目录与命名：
    - GBIF 源数据：
      s3://{BUCKET}/occurrence/{SNAPSHOT_DATE}/occurrence.parquet/*
    - 国家代码表：sync/ISO_3166-1_alpha-2.csv

输出目录与命名：
    - 输出目录：sync/step3_download_aws/
    - 输出文件：{continent}_{year}.parquet
    - 临时文件：.{continent}_{year}.tmp.parquet
    - 日志文件：sync/step3_download_aws/step3_download_aws.log

注意：
    - 任务按“年份 + 大洲”顺序逐个执行，DuckDB 内部可并行扫描。
    - 本模块不支持多个进程同时写同一输出目录。
    - 任务失败只清理临时文件，不删除已有最终输出文件。
    - 代理或网络持续异常时，超时会中断当前查询并进入重试或后续任务。
"""

from itertools import product
import logging
import os
from pathlib import Path
import re
import threading
import time

import boto3
from botocore import UNSIGNED
from botocore.config import Config
import duckdb
import pandas as pd
import pyarrow.parquet as pq
from tenacity import retry
from tenacity import RetryCallState
from tenacity import stop_after_attempt
from tenacity import wait_exponential

LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

logging.basicConfig(
    level=logging.INFO,
    format=LOG_FORMAT,
    datefmt=LOG_DATE_FORMAT,
    force=True,
)
logger = logging.getLogger(__name__)


# 用户可配置（常用）
YEAR_MIN = 2016  # 下载年份起点，闭区间
YEAR_MAX = 2025  # 下载年份终点，闭区间
MAX_COORDINATE_UNCERTAINTY = 10  # 允许保留的最大坐标不确定性（米）
PHYLUM_FILTER = "Tracheophyta"  # GBIF phylum 筛选值
OCCURRENCE_STATUS_FILTER = "PRESENT"  # GBIF occurrenceStatus 筛选值
BASIS_OF_RECORD_FILTER = "HUMAN_OBSERVATION"  # GBIF basisOfRecord 筛选值
SNAPSHOT_DATE: str | None = (
    None  # 固定快照日期（YYYY-MM-DD）；None 表示自动检测最新快照
)
THREADS = 16  # DuckDB 并发线程数
MEMORY_LIMIT = "12GB"  # DuckDB 内存限制
USE_PROXY = True  # 是否启用本地代理
PROXY_URL = "http://localhost:7890"  # 本地代理 URL
ALLOW_EMPTY_OUTPUT = False  # 是否接受 0 行任务输出
# 用户可配置：按顺序下载的大洲 slug，必须存在于 ISO 国家代码表的
# Continent 列映射中。
CONTINENT_LIST = [
    "europe",
    "north_america",
    "africa",
    "asia",
    "oceania",
    "south_america",
]
# 用户可配置：需要排除的 GBIF 地理问题标记。
GEO_ISSUES = [
    "ZERO_COORDINATE",
    "COORDINATE_INVALID",
    "COORDINATE_OUT_OF_RANGE",
    "COUNTRY_COORDINATE_MISMATCH",
]

# 一般情况下不需要用户配置（高级/内部参数）
PROJECT_ROOT = (
    Path(__file__).resolve().parent.parent
)  # 项目根目录，默认取本脚本上级目录的上级目录
DATA_DIR = PROJECT_ROOT / "sync"  # 项目数据目录
OUTPUT_DIR = DATA_DIR / "step3_download_aws"  # 下载结果输出目录
ISO_COUNTRY_CSV = (
    DATA_DIR / "ISO_3166-1_alpha-2.csv"
)  # ISO 3166-1 alpha-2 国家代码表路径
LOG_DIR = OUTPUT_DIR  # 日志目录
LOG_FILE = LOG_DIR / "step3_download_aws.log"  # 本模块运行日志文件路径
TEMP_OUTPUT_SUFFIX = ".tmp.parquet"  # 最终替换前的临时 parquet 后缀
REGION = "ap-southeast-2"  # GBIF 开放数据 S3 区域
BUCKET = "gbif-open-data-ap-southeast-2"  # GBIF 开放数据 S3 bucket
OCCURRENCE_PREFIX = "occurrence/"  # GBIF occurrence 快照目录前缀
HTTP_RETRIES = 30  # DuckDB HTTP 读取重试次数
HTTP_RETRY_WAIT_MS = 1000  # DuckDB HTTP 重试初始等待时间（毫秒）
HTTP_RETRY_BACKOFF = 2  # DuckDB HTTP 重试退避倍数
HTTP_TIMEOUT_SECONDS = 60 * 6  # DuckDB HTTP 请求超时时间（秒）
QUERY_WALL_TIMEOUT_SECONDS = (
    60 * 60 * 2
)  # 单个 DuckDB 查询的墙钟超时时间（秒）
QUERY_RETRY_ATTEMPTS = 10  # 单个查询失败后的 tenacity 重试次数
QUERY_RETRY_MULTIPLIER = 1  # 查询重试指数退避乘数
QUERY_RETRY_MIN_SECONDS = 60  # 查询重试最短等待时间（秒）
QUERY_RETRY_MAX_SECONDS = 300  # 查询重试最长等待时间（秒）
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")  # 日期格式校验：YYYY-MM-DD
# 一般不需要用户调整：输出 parquet 必须包含的列名。
EXPECTED_OUTPUT_COLUMNS = [
    "specieskey",
    "countryCode",
    "decimalLatitude",
    "decimalLongitude",
    "coordinateUncertaintyInMeters",
    "datasetKey",
    "phylum",
    "class",
    "order",
    "family",
    "genus",
    "species",
    "scientificName",
    "year",
    "month",
    "day",
]


def _sql_quote(value: str) -> str:
    """转义 Python 字符串，供 DuckDB SQL 字符串字面量使用."""
    return value.replace("'", "''")


def load_continent_country_codes(csv_path: Path) -> dict[str, list[str]]:
    """Map continent slugs to ISO country codes, retaining NA."""
    df = pd.read_csv(
        csv_path, dtype=str, encoding="utf-8", keep_default_na=False
    )

    # 显式过滤真正的空字符串，保留 Namibia 的合法国家代码 "NA"。
    mapping: dict[str, list[str]] = {}
    for continent_name, group in df.groupby("Continent"):
        slug = continent_name.lower().replace(" ", "_")
        country_codes = group["Code"].loc[group["Code"].str.strip() != ""]
        mapping[slug] = sorted(country_codes.tolist())
    return mapping


def initialize_global_proxy(proxy_url: str | None) -> str | None:
    """应用模块级代理设置，并返回实际启用的代理 URL."""
    # 代理关闭或 URL 为空时，不修改进程环境变量。
    if not USE_PROXY:
        logger.info("Proxy disabled for this run.")
        return None
    if not proxy_url:
        logger.info(
            "USE_PROXY is enabled but PROXY_URL is empty; "
            "continuing without proxy."
        )
        return None

    # 同时设置大小写代理变量，兼容 boto3、DuckDB 和底层 HTTP 客户端。
    os.environ["http_proxy"] = proxy_url
    os.environ["https_proxy"] = proxy_url
    os.environ["HTTP_PROXY"] = proxy_url
    os.environ["HTTPS_PROXY"] = proxy_url
    # 显式启用本地代理时，保持 S3 流量走代理。
    os.environ.pop("NO_PROXY", None)
    os.environ.pop("no_proxy", None)
    logger.info("Using local proxy: %s", proxy_url)
    return proxy_url


def configure_file_logging(log_file: Path) -> None:
    """为当前脚本添加一个追加写入的文件日志 handler."""
    # 创建日志目录，并避免重复添加同一路径的 FileHandler。
    log_file.parent.mkdir(parents=True, exist_ok=True)
    resolved_log_file = log_file.resolve()
    root_logger = logging.getLogger()
    for handler in root_logger.handlers:
        if not isinstance(handler, logging.FileHandler):
            continue
        if Path(handler.baseFilename).resolve() == resolved_log_file:
            return

    # 使用与控制台一致的日志格式写入文件。
    file_handler = logging.FileHandler(
        resolved_log_file, mode="a", encoding="utf-8"
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
    )
    root_logger.addHandler(file_handler)
    logger.info("Logging to file: %s", resolved_log_file)


def detect_latest_snapshot_date(
    region: str, bucket: str, proxy_url: str | None
) -> str:
    """检测 occurrence/ 前缀下最新的 YYYY-MM-DD 快照日期."""
    # 根据是否启用代理构造匿名 S3 客户端配置。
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
    pages = paginator.paginate(
        Bucket=bucket, Prefix=OCCURRENCE_PREFIX, Delimiter="/"
    )

    # 只接受 occurrence/YYYY-MM-DD/ 形式的快照目录。
    candidates: list[str] = []
    for page in pages:
        prefixes = page.get("CommonPrefixes", [])
        for item in prefixes:
            raw_prefix = item.get("Prefix", "")
            # 期望格式：occurrence/YYYY-MM-DD/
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
    *,
    phylum_filter: str,
    occurrence_status_filter: str,
    basis_of_record_filter: str,
    max_coordinate_uncertainty: int | float,
    excluded_geo_issues: list[str],
) -> str:
    """构建将单个“年份 + 大洲”任务导出为 parquet 的 DuckDB SQL."""
    # 校验内部调用假设，避免生成空国家列表或无效数值的 SQL。
    assert isinstance(year, int), "year must be int"
    assert country_codes, "country_codes must not be empty"
    assert max_coordinate_uncertainty >= 0, (
        "max_coordinate_uncertainty must be >= 0"
    )

    # 构造 SQL 字面量，所有外部字符串都先转义。
    codes_literal = ", ".join(f"'{_sql_quote(c)}'" for c in country_codes)
    issues_literal = ", ".join(
        f"'{_sql_quote(item)}'" for item in excluded_geo_issues
    )
    issue_filter_sql = ""
    if excluded_geo_issues:
        issue_filter_sql = f"""
        AND (
          src.issue IS NULL
          OR NOT list_has_any(src.issue, [{issues_literal}])
        )"""

    parquet_source = (
        f"read_parquet('{_sql_quote(s3_glob_path)}', hive_partitioning=false)"
    )
    uncertainty_filter = (
        "src.coordinateuncertaintyinmeters BETWEEN 0 AND "
        f"{max_coordinate_uncertainty}"
    )
    # DuckDB COPY 直接将筛选结果写入单个 parquet 文件。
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
      FROM {parquet_source} AS src
      WHERE src.phylum = '{_sql_quote(phylum_filter)}'
        AND src.countrycode IN ({codes_literal})
        AND src.occurrencestatus = '{_sql_quote(occurrence_status_filter)}'
        AND src.basisofrecord = '{_sql_quote(basis_of_record_filter)}'
        AND src.year = {year}
        AND src.decimallatitude IS NOT NULL
        AND src.decimallongitude IS NOT NULL
        AND {uncertainty_filter}
        {issue_filter_sql}
    ) TO '{_sql_quote(output_path)}' (FORMAT PARQUET);
    """


def _log_query_retry(retry_state: RetryCallState) -> None:
    """记录查询重试次数和根因错误."""
    error = ""
    if retry_state.outcome and retry_state.outcome.failed:
        error = str(retry_state.outcome.exception())
    logger.warning(
        "Query failed at attempt %s: %s. Retrying...",
        retry_state.attempt_number,
        error,
    )


def temporary_output_path(output_path: Path) -> Path:
    """返回单个最终输出文件对应的临时 parquet 路径."""
    return output_path.with_name(f".{output_path.stem}{TEMP_OUTPUT_SUFFIX}")


def is_temporary_output_path(path: Path) -> bool:
    """判断 parquet 路径是否符合本模块的临时文件命名."""
    return path.name.startswith(".") and path.name.endswith(TEMP_OUTPUT_SUFFIX)


def remove_temporary_output(path: Path) -> None:
    """删除临时输出文件；文件不存在时不报错."""
    try:
        path.unlink(missing_ok=True)
    except Exception as exc:
        logger.warning(
            "Failed to remove temporary output: %s error=%s",
            path.name,
            exc,
            exc_info=True,
        )


def cleanup_stale_temporary_outputs(output_dir: Path) -> None:
    """清理上次中断运行遗留的临时输出文件."""
    temp_paths = sorted(output_dir.glob(f".*{TEMP_OUTPUT_SUFFIX}"))
    for temp_path in temp_paths:
        remove_temporary_output(temp_path)
    if temp_paths:
        logger.info(
            "Removed stale temporary outputs: count=%s", len(temp_paths)
        )


def validate_parquet_output(path: Path, *, allow_empty: bool) -> int:
    """校验单个 parquet 输出文件并返回行数."""
    # 先检查文件存在性与基础大小，避免把明显损坏文件交给 pyarrow。
    if not path.exists():
        raise FileNotFoundError(f"Output file does not exist: {path}")
    if path.stat().st_size == 0:
        raise RuntimeError(f"Output file is empty: {path}")

    # 使用 parquet metadata 校验 schema，不把完整数据读入内存。
    try:
        parquet_file = pq.ParquetFile(path)
    except Exception as exc:
        raise RuntimeError(f"Failed to read parquet output: {path}") from exc

    columns = list(parquet_file.schema_arrow.names)
    missing_columns = [
        column for column in EXPECTED_OUTPUT_COLUMNS if column not in columns
    ]
    if missing_columns:
        raise RuntimeError(
            f"Output file is missing expected columns: {path} "
            f"missing={missing_columns}"
        )

    # 根据运行参数决定是否接受合法但 0 行的 parquet 输出。
    row_count = parquet_file.metadata.num_rows
    if row_count == 0 and not allow_empty:
        raise RuntimeError(f"Output file contains no rows: {path}")
    return row_count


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
    *,
    output_path: Path,
    query_wall_timeout_seconds: int,
) -> None:
    """执行单个“年份 + 大洲”查询，并导出到临时 parquet."""
    # 每次尝试前清理同名临时文件，并重新生成 SQL。
    remove_temporary_output(output_path)
    sql = build_query_sql(
        s3_glob_path=s3_glob_path,
        year=year,
        country_codes=country_codes,
        output_path=output_path.as_posix(),
        phylum_filter=PHYLUM_FILTER,
        occurrence_status_filter=OCCURRENCE_STATUS_FILTER,
        basis_of_record_filter=BASIS_OF_RECORD_FILTER,
        max_coordinate_uncertainty=MAX_COORDINATE_UNCERTAINTY,
        excluded_geo_issues=GEO_ISSUES,
    )
    finished = threading.Event()

    def _interrupt_query_if_needed() -> None:
        if finished.is_set():
            return
        logger.error(
            "Query exceeded wall timeout (%ss), "
            "interrupting: year=%s output=%s",
            query_wall_timeout_seconds,
            year,
            output_path.name,
        )
        try:
            con.interrupt()
        except Exception as exc:
            logger.warning(
                "Failed to interrupt timed out query: year=%s "
                "output=%s error=%s",
                year,
                output_path.name,
                exc,
                exc_info=True,
            )

    # 用独立 timer 限制单次查询墙钟时间，超时后中断 DuckDB 查询。
    timer = threading.Timer(
        query_wall_timeout_seconds, _interrupt_query_if_needed
    )
    timer.daemon = True
    timer.start()
    try:
        con.execute(sql)
    except Exception:
        remove_temporary_output(output_path)
        raise
    finally:
        finished.set()
        timer.cancel()


def should_skip_existing_output(path: Path) -> bool:
    """Validate existing parquet metadata, deleting invalid files."""
    # 不存在最终输出时，当前任务需要正常执行。
    if not path.exists():
        return False

    # 已有文件必须通过 schema 与行数校验，否则删除后重跑。
    try:
        row_count = validate_parquet_output(
            path, allow_empty=ALLOW_EMPTY_OUTPUT
        )
        logger.info(
            "Verified valid parquet file: %s (rows=%s)", path.name, row_count
        )
        return True
    except Exception as exc:
        logger.warning(
            "Invalid parquet file, removing and rerunning: %s - error: %s",
            path.name,
            exc,
            exc_info=True,
        )
        path.unlink()
        return False


def _slugify_continent(continent: str) -> str:
    """将大洲标签转换为安全的输出文件 stem."""
    normalized = re.sub(r"[^a-z0-9]+", "_", continent.lower()).strip("_")
    return normalized or "unknown"


def count_distinct_species(
    con: duckdb.DuckDBPyConnection,
    output_path: Path,
) -> int:
    """统计单个 parquet 输出中的去重 specieskey 数量."""
    count_sql = f"""
    SELECT COUNT(DISTINCT specieskey) AS species_count
    FROM read_parquet('{_sql_quote(output_path.as_posix())}');
    """
    return con.execute(count_sql).fetchone()[0]


def _configure_download_connection(
    con: duckdb.DuckDBPyConnection, active_proxy: str | None
) -> None:
    """Configure S3 access and retries on the supplied connection."""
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


def _export_task(
    con: duckdb.DuckDBPyConnection,
    year: int,
    continent: str,
    output_path: Path,
    *,
    temp_output_path: Path,
    s3_glob_path: str,
    country_codes: list[str],
    task_index: int,
    task_count: int,
    totals: dict[str, int],
) -> None:
    """Validate and publish a download before updating counters."""
    remove_temporary_output(temp_output_path)

    # 已有有效文件则跳过，空文件会在检查函数中被删除后重跑。
    if should_skip_existing_output(output_path):
        logger.info(
            "Task %s/%s skipped: output already exists (%s)",
            task_index,
            task_count,
            output_path.name,
        )
        return

    # 打印任务信息
    logger.info(
        "Task %s/%s: year=%s continent=%s output=%s",
        task_index,
        task_count,
        year,
        continent,
        output_path.name,
    )

    # 执行筛选查询并导出单个任务 parquet 文件。
    execute_query(
        con=con,
        s3_glob_path=s3_glob_path,
        year=year,
        country_codes=country_codes,
        output_path=temp_output_path,
        query_wall_timeout_seconds=QUERY_WALL_TIMEOUT_SECONDS,
    )

    # 验证临时输出并统计物种数，全部通过后才替换最终文件。
    row_count = validate_parquet_output(
        temp_output_path,
        allow_empty=ALLOW_EMPTY_OUTPUT,
    )
    species_count = count_distinct_species(con, temp_output_path)
    temp_output_path.replace(output_path)

    totals["rows"] += row_count
    totals["species"] += species_count
    totals["completed"] += 1
    logger.info(
        "Completed year=%s continent=%s rows=%s species=%s",
        year,
        continent,
        row_count,
        species_count,
    )


def _run_download_tasks(
    con: duckdb.DuckDBPyConnection,
    s3_glob_path: str,
    continent_codes: dict[str, list[str]],
    tasks: list[tuple[int, str]],
) -> dict[str, int]:
    """Run every task, cleaning failed outputs before continuing."""
    totals = {"rows": 0, "species": 0, "completed": 0}
    logger.info("Start exporting tasks: total=%s", len(tasks))
    for task_index, (year, continent) in enumerate(tasks, start=1):
        output_path = (
            OUTPUT_DIR / f"{_slugify_continent(continent)}_{year}.parquet"
        )
        temp_output_path = temporary_output_path(output_path)
        try:
            _export_task(
                con,
                year,
                continent,
                output_path,
                temp_output_path=temp_output_path,
                s3_glob_path=s3_glob_path,
                country_codes=continent_codes[continent],
                task_index=task_index,
                task_count=len(tasks),
                totals=totals,
            )
        except Exception as exc:
            remove_temporary_output(temp_output_path)
            logger.error(
                "Task %s/%s failed: year=%s continent=%s error=%s",
                task_index,
                len(tasks),
                year,
                continent,
                exc,
                exc_info=True,
            )
            continue
    return totals


def _count_output_species(con: duckdb.DuckDBPyConnection) -> int:
    """Count distinct species across all finalized output files."""
    all_parquet = [
        parquet_path
        for parquet_path in sorted(OUTPUT_DIR.glob("*.parquet"))
        if not is_temporary_output_path(parquet_path)
    ]
    if all_parquet:
        files_expr = ", ".join(
            f"'{_sql_quote(parquet_path.as_posix())}'"
            for parquet_path in all_parquet
        )
        global_species_sql = f"""
        SELECT COUNT(DISTINCT specieskey)
        FROM read_parquet([{files_expr}]);
        """
        return con.execute(global_species_sql).fetchone()[0]
    return 0


def main() -> None:
    """按年份和大洲执行 AWS GBIF 筛选下载流程."""
    configure_file_logging(LOG_FILE)

    # 校验运行参数，避免无效配置进入主流程。
    assert (
        SNAPSHOT_DATE is None or DATE_PATTERN.match(SNAPSHOT_DATE) is not None
    ), "SNAPSHOT_DATE must match YYYY-MM-DD"
    assert YEAR_MIN <= YEAR_MAX, "YEAR_MIN must be <= YEAR_MAX"
    assert MAX_COORDINATE_UNCERTAINTY >= 0, (
        "MAX_COORDINATE_UNCERTAINTY must be >= 0"
    )
    assert THREADS >= 1, "THREADS must be >= 1"
    assert HTTP_TIMEOUT_SECONDS >= 1, "HTTP_TIMEOUT_SECONDS must be >= 1"
    assert QUERY_WALL_TIMEOUT_SECONDS >= 1, (
        "QUERY_WALL_TIMEOUT_SECONDS must be >= 1"
    )
    assert QUERY_RETRY_ATTEMPTS >= 1, "QUERY_RETRY_ATTEMPTS must be >= 1"
    assert 0 <= QUERY_RETRY_MIN_SECONDS <= QUERY_RETRY_MAX_SECONDS, (
        "QUERY_RETRY_MAX_SECONDS must be >= QUERY_RETRY_MIN_SECONDS >= 0"
    )

    # 初始化全局代理设置，并启动任务计时。
    active_proxy = initialize_global_proxy(PROXY_URL)

    start_monotonic = time.monotonic()

    # 准备输出目录，并确定本次要读取的 GBIF 快照路径。
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cleanup_stale_temporary_outputs(OUTPUT_DIR)

    # 从 ISO CSV 加载大洲 -> 国家代码映射
    continent_codes = load_continent_country_codes(ISO_COUNTRY_CSV)
    for continent in CONTINENT_LIST:
        if continent not in continent_codes:
            raise RuntimeError(
                f"Continent '{continent}' not found in {ISO_COUNTRY_CSV}. "
                f"Available: {sorted(continent_codes)}"
            )
        logger.info(
            "Continent %s: %s country codes",
            continent,
            len(continent_codes[continent]),
        )

    # 构建任务队列
    tasks = [
        (year, continent)
        for year, continent in product(
            range(YEAR_MAX, YEAR_MIN - 1, -1), CONTINENT_LIST
        )
    ]

    # 确定快照日期并拼接 S3 数据源路径。
    snapshot_date = SNAPSHOT_DATE or detect_latest_snapshot_date(
        region=REGION,
        bucket=BUCKET,
        proxy_url=active_proxy,
    )
    s3_glob_path = (
        f"s3://{BUCKET}/occurrence/{snapshot_date}/occurrence.parquet/*"
    )

    logger.info("Using snapshot path: %s", s3_glob_path)

    # 初始化 DuckDB 与 S3 访问参数，为后续筛选导出做准备。
    con = duckdb.connect()
    try:
        _configure_download_connection(con, active_proxy)
        totals = _run_download_tasks(con, s3_glob_path, continent_codes, tasks)
        total_species = _count_output_species(con)
        logger.info(
            "Completed task exports: completed=%s total_tasks=%s",
            totals["completed"],
            len(tasks),
        )
    finally:
        # 无论成功或失败，都确保关闭 DuckDB 连接。
        con.close()

    # 记录输出位置与汇总信息，便于后续检查运行结果。
    elapsed_seconds = round(time.monotonic() - start_monotonic, 3)

    logger.info("Output directory: %s", OUTPUT_DIR)
    logger.info(
        "Completed snapshot=%s tasks=%s "
        "completed_tasks=%s total_rows=%s "
        "total_species_global=%s elapsed=%ss",
        snapshot_date,
        len(tasks),
        totals["completed"],
        totals["rows"],
        total_species,
        elapsed_seconds,
    )
    logger.info(
        "Configured filters: phylum=%s years=%s-%s "
        "max_coordinate_uncertainty=%s",
        PHYLUM_FILTER,
        YEAR_MIN,
        YEAR_MAX,
        MAX_COORDINATE_UNCERTAINTY,
    )


if __name__ == "__main__":
    main()
