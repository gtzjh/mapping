"""Step4-0: 基于 step3 任务源分页抓取 GBIF occurrence 并落盘。

工作流：
1. 读取 `.logs/step3_progress_search.csv`，提取 has_data=1 的 `(specie_key, code)` 任务。
2. 读取 `.logs/step4_progress_download.csv`，跳过已完成任务，仅保留待处理集合。
3. 按任务分页请求 `occurrences.search`（内置重试与分页终止判断）。
4. 将返回记录标准化为输出字段并生成稳定 UUID，追加写入 `data/GBIF_download.csv`。
5. 任务成功后追加写入 `.logs/step4_progress_download.csv`，并在循环入口基于进度实现断点续跑。
"""

from dataclasses import dataclass
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
import logging
import threading
import uuid

import pandas as pd
from pygbif import occurrences
from tenacity import retry, stop_after_attempt, wait_fixed

from utils.Proxy import get_proxies


MAX_WORKERS = 300
USE_PROXY = True
PROXY_MODE = "short"  # 代理模式

YEAR_MIN = 2017
YEAR_MAX = 2025
MAX_COORDINATE_UNCERTAINTY = "0,30" 
SEARCH_LIMIT = 300
MAX_OFFSET = 100_000
READ_CHUNK_SIZE = 500_000
FETCH_RETRY = 5
WAIT_TIME = 0.1
WAIT_TIMEOUT = 10

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = PROJECT_ROOT / ".logs"
DATA_DIR = PROJECT_ROOT / "data"
PROGRESS_SEARCH_PATH = LOG_DIR / "step3_progress_search.csv"
PROGRESS_FINISHED_PATH = LOG_DIR / "step4_progress_download.csv"
RESULT_OUTPUT_PATH = DATA_DIR / "GBIF_download.csv"

ID_FIELD = ["id"]
PROGRESS_FIELDS = ["specie_key", "code"]
RESULT_FIELDS = [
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
    "day"
]
OUTPUT_FIELDS = ID_FIELD + PROGRESS_FIELDS + RESULT_FIELDS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    force=True,
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DownloadTask:
    """一个物种-国家下载任务。"""
    specie_key: int
    code: str


def ensure_csv_header(file_path: Path, fieldnames: list[str]) -> None:
    """Create CSV file with header if file does not exist."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    if file_path.exists():
        return
    df = pd.DataFrame(columns=fieldnames)
    df.to_csv(file_path, index=False, encoding="utf-8")


def _normalize_task_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """标准化任务 DataFrame 列并筛选有效值。"""
    filtered = frame.copy()
    filtered["specie_key"] = pd.to_numeric(filtered["specie_key"], errors="coerce")
    filtered["code"] = filtered["code"].astype(str).str.strip().str.upper()
    filtered = filtered.dropna(subset=["specie_key"])
    filtered["specie_key"] = filtered["specie_key"].astype(int)
    filtered = filtered.loc[filtered["code"] != ""]
    return filtered


def read_step3_tasks() -> set[DownloadTask]:
    """读取 step3 进度并提取 has_data=1 的任务集合。"""
    if not PROGRESS_SEARCH_PATH.exists():
        raise FileNotFoundError(f"未找到 step3 进度文件: {PROGRESS_SEARCH_PATH}")

    tasks: set[DownloadTask] = set()
    try:
        chunks = pd.read_csv(
            PROGRESS_SEARCH_PATH,
            usecols=["specie_key", "code", "has_data"],
            keep_default_na=False,
            encoding="utf-8",
            chunksize=READ_CHUNK_SIZE,
        )
    except ValueError as exc:
        raise ValueError("step3 进度文件缺少必需列: specie_key/code/has_data") from exc

    for chunk in chunks:
        has_data = pd.to_numeric(chunk["has_data"], errors="coerce")
        filtered = chunk.loc[has_data == 1, ["specie_key", "code"]]
        normalized = _normalize_task_frame(filtered)
        tasks.update(
            DownloadTask(specie_key=specie_key, code=code)
            for specie_key, code in zip(normalized["specie_key"], normalized["code"])
        )

    return tasks


def load_finished_tasks() -> set[DownloadTask]:
    """读取 step4 完成进度，返回全部已完成任务集合。"""
    if not PROGRESS_FINISHED_PATH.exists():
        return set()

    finished_tasks: set[DownloadTask] = set()
    try:
        chunks = pd.read_csv(
            PROGRESS_FINISHED_PATH,
            usecols=PROGRESS_FIELDS,
            keep_default_na=False,
            encoding="utf-8",
            chunksize=READ_CHUNK_SIZE,
        )
    except ValueError as exc:
        raise ValueError("step4 进度文件缺少必需列: specie_key/code") from exc

    for chunk in chunks:
        filtered = chunk[["specie_key", "code"]]
        normalized = _normalize_task_frame(filtered)
        finished_tasks.update(
            DownloadTask(specie_key=specie_key, code=code)
            for specie_key, code in zip(normalized["specie_key"], normalized["code"])
        )

    return finished_tasks


def transform_record(record: dict[str, Any], task: DownloadTask) -> dict[str, Any]:
    """Normalize one GBIF occurrence record to output schema."""
    row: dict[str, Any] = {
        "specie_key": task.specie_key,
        "code": task.code,
        **{field: record.get(field, "") for field in RESULT_FIELDS},
    }
    gbif_id = record.get("gbifID")
    if gbif_id not in ("", None):
        uuid_source = f"{task.specie_key}|{task.code}|{gbif_id}"
    else:
        fallback_content = "|".join(str(row[field]) for field in sorted(RESULT_FIELDS))
        uuid_source = f"{task.specie_key}|{task.code}|{fallback_content}"
    row[ID_FIELD[0]] = str(uuid.uuid5(uuid.NAMESPACE_DNS, uuid_source))
    return row


@retry(stop=stop_after_attempt(FETCH_RETRY), wait=wait_fixed(WAIT_TIME))
def search_occurrence_page(task: DownloadTask, offset: int) -> dict[str, Any]:
    """Fetch one page of GBIF occurrences."""
    results = occurrences.search(
        taxonKey=task.specie_key,
        country=task.code,
        hasCoordinate=True,
        basisOfRecord="HUMAN_OBSERVATION",
        year=f"{YEAR_MIN},{YEAR_MAX}",
        hasGeospatialIssue=False,
        coordinateUncertaintyInMeters=MAX_COORDINATE_UNCERTAINTY,
        occurrenceStatus="present",
        limit=SEARCH_LIMIT,
        offset=offset,
        proxies=get_proxies(mode=PROXY_MODE) if USE_PROXY else None,
        timeout=WAIT_TIMEOUT,
    )

    if not isinstance(results, dict):
        raise RuntimeError(
            f"Invalid GBIF response type for specieKey={task.specie_key} countryCode={task.code}: "
            f"{type(results).__name__}"
        )

    return results


def process_task(task: DownloadTask, result_lock: threading.Lock, progress_lock: threading.Lock) -> bool:
    """Download and persist one specie-country task."""
    offset = 0
    valid_records: list[dict[str, Any]] = []

    while True:
        # 拉取数据
        try:
            page = search_occurrence_page(task, offset)
        except Exception as exc:
            logger.error(f"Failed: specieKey={task.specie_key} countryCode={task.code} offset={offset} error={exc}")
            return False
        results = page.get("results", [])
        logger.info(f"Successfully: specieKey={task.specie_key} countryCode={task.code} offset={offset} records={len(results)}")

        # 判断本页是否有数据
        if len(results) == 0:
            logger.info(f"Successfully: specieKey={task.specie_key} countryCode={task.code} offset={offset} records=0")
            break

        # 对数据清洗
        for record in results:
            valid_records.append(transform_record(record, task))

        # 判断是否是最后一页
        if len(results) < SEARCH_LIMIT:
            logger.debug(f"End: specieKey={task.specie_key} countryCode={task.code} offset={offset} records={len(results)}")
            break
        offset += SEARCH_LIMIT

    # 写入结果
    with result_lock:
        df = pd.DataFrame(valid_records, columns=OUTPUT_FIELDS)
        df.to_csv(RESULT_OUTPUT_PATH, mode="a", header=False, index=False, encoding="utf-8", na_rep="")

    # 写入进度
    with progress_lock:
        progress_df = pd.DataFrame([{"specie_key": task.specie_key, "code": task.code}])
        progress_df.to_csv(PROGRESS_FINISHED_PATH, mode="a", header=False, index=False, encoding="utf-8", na_rep="")
    
    return True


def main() -> None:
    """程序入口。"""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ensure_csv_header(PROGRESS_FINISHED_PATH, PROGRESS_FIELDS)
    ensure_csv_header(RESULT_OUTPUT_PATH, OUTPUT_FIELDS)

    all_tasks = read_step3_tasks()
    finished_tasks = load_finished_tasks()
    pending_tasks = sorted(all_tasks - finished_tasks, key=lambda task: (task.code, task.specie_key))
    logger.info(f"step3 有数据任务数: {len(all_tasks)}")
    logger.info(f"已完成任务数: {len(finished_tasks)}")
    logger.info(f"待处理任务数: {len(pending_tasks)}")

    if not pending_tasks:
        logger.info("没有待处理任务，程序结束。")
        return

    result_lock = threading.Lock()
    progress_lock = threading.Lock()

    success_count = 0
    failed_count = 0

    # '''
    # 并行爬取
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_map: dict[Future[bool], DownloadTask] = {
            executor.submit(process_task, task, result_lock, progress_lock): task
            for task in pending_tasks
        }
        for future in as_completed(future_map):
            task = future_map[future]
            try:
                finished = future.result()
            except Exception as exc:
                finished = False
                logger.error(
                    f"任务执行异常: specie_key={task.specie_key} code={task.code} error={exc}"
                )
            if finished:
                success_count += 1
            else:
                failed_count += 1

    logger.info(f"任务完成: success={success_count} failed={failed_count}")
    '''
    # 调试: 顺序执行任务
    for task in pending_tasks:
        try:
            finished = process_task(task, result_lock, progress_lock)
        except Exception as exc:
            finished = False
            logger.error(
                f"任务执行异常: specie_key={task.specie_key} code={task.code} error={exc}"
            )
        if finished:
            success_count += 1
        else:
            failed_count += 1
    '''

    logger.info(f"任务完成: success={success_count} failed={failed_count}")


'''
def test():
    df = pd.read_csv(RESULT_OUTPUT_PATH, encoding="utf-8")
    print(df.describe())
    # 统计一下species这一列有多少唯一值
    unique_species = df["scientificName"].nunique()
    logger.info(f"scientificName这一列有多少唯一值: {unique_species}")
'''

if __name__ == "__main__":
    while True:
        main()
    # test()