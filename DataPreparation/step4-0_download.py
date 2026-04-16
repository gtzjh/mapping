"""Step4-0: 从 step3 任务源分页抓取 occurrence 并落盘。

工作流：
1. 读取 `.logs/step3_progress_search.csv`，筛选 has_data=1 的 (specie_key, code) 任务。
2. 读取 `.logs/step4_progress_download.csv`，跳过已完成任务。
3. 并发分页请求 GBIF occurrences.search。
4. 对每条记录做本地筛选（对齐 step4-1 的谓词语义），合格数据放入结果队列。
5. 单一写线程统一处理结果与进度落盘，避免并发写 CSV 竞争。
"""

from dataclasses import dataclass
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
import csv
import logging
import threading

import pandas as pd
from pygbif import occurrences
from tenacity import retry, stop_after_attempt, wait_fixed

from utils.Proxy import get_proxies


MAX_WORKERS = 300
USE_PROXY = True
PROXY_MODE = "short"  # 代理模式

YEAR_MIN = 2017
YEAR_MAX = 2025
MAX_COORDINATE_UNCERTAINTY = 30
SEARCH_LIMIT = 300
MAX_OFFSET = 100_000
READ_CHUNK_SIZE = 500_000
FETCH_RETRY = 5

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = PROJECT_ROOT / ".logs"
DATA_DIR = PROJECT_ROOT / "data"
PROGRESS_SEARCH_PATH = LOG_DIR / "step3_progress_search.csv"
PROGRESS_FINISHED_PATH = LOG_DIR / "step4_progress_download.csv"
RESULT_OUTPUT_PATH = DATA_DIR / "GBIF_download.csv"

PROGRESS_FIELDS = ["specie_key", "code"]
RESULT_FIELDS = [
    "specie_key",
    "code",
    "occurrence_key",
    "gbif_id",
    "decimalLatitude",
    "decimalLongitude",
    "eventDate",
    "event_year",
    "country",
    "basisOfRecord",
    "occurrenceStatus",
    "hasGeospatialIssue",
    "coordinateUncertaintyInMeters",
    "datasetKey",
]


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    force=True,
)
logger = logging.getLogger(__name__)
PROXIES: dict[str, str] | None = get_proxies(mode=PROXY_MODE) if USE_PROXY else None


@dataclass(frozen=True)
class DownloadTask:
    """一个物种-国家下载任务。"""
    specie_key: int
    code: str


def ensure_csv_header(file_path: Path, fieldnames: list[str]) -> None:
    """确保 CSV 存在并带有表头。"""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    if file_path.exists():
        return
    with file_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()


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


def extract_year(record: dict[str, Any]) -> int | None:
    """从记录中提取年份。"""
    year_value = record.get("year")
    if year_value is not None:
        try:
            return int(float(year_value))
        except (TypeError, ValueError):
            pass

    event_date = record.get("eventDate")
    if not isinstance(event_date, str) or len(event_date) < 4:
        return None
    try:
        return int(event_date[:4])
    except ValueError:
        return None


def to_float(value: Any) -> float | None:
    """尝试将值转换为 float，失败返回 None。"""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def is_record_valid(record: dict[str, Any], task: DownloadTask) -> bool:
    """本地兜底筛选，确保记录满足 step4-1 的谓词语义。"""
    latitude = to_float(record.get("decimalLatitude"))
    longitude = to_float(record.get("decimalLongitude"))
    if latitude is None or longitude is None:
        return False

    if str(record.get("basisOfRecord", "")).strip().upper() != "HUMAN_OBSERVATION":
        return False
    if str(record.get("occurrenceStatus", "")).strip().lower() != "present":
        return False
    if record.get("hasGeospatialIssue") != False:
        return False

    uncertainty = to_float(record.get("coordinateUncertaintyInMeters"))
    if uncertainty is None or uncertainty >= MAX_COORDINATE_UNCERTAINTY:
        return False

    year = extract_year(record)
    if year is None or year < YEAR_MIN or year > YEAR_MAX:
        return False

    country = str(record.get("countryCode", "")).strip().upper()
    if country != task.code:
        return False
    return True


def transform_record(record: dict[str, Any], task: DownloadTask) -> dict[str, Any]:
    """将记录转为统一输出格式。"""
    return {
        "specie_key": task.specie_key,
        "code": task.code,
        "occurrence_key": record.get("key", ""),
        "gbif_id": record.get("gbifID", ""),
        "decimalLatitude": record.get("decimalLatitude", ""),
        "decimalLongitude": record.get("decimalLongitude", ""),
        "eventDate": record.get("eventDate", ""),
        "event_year": extract_year(record),
        "country": record.get("country", ""),
        "basisOfRecord": record.get("basisOfRecord", ""),
        "occurrenceStatus": record.get("occurrenceStatus", ""),
        "hasGeospatialIssue": record.get("hasGeospatialIssue", ""),
        "coordinateUncertaintyInMeters": record.get("coordinateUncertaintyInMeters", ""),
        "datasetKey": record.get("datasetKey", ""),
    }


@retry(stop=stop_after_attempt(FETCH_RETRY), wait=wait_fixed(5))
def search_occurrence_page(task: DownloadTask, offset: int) -> dict[str, Any]:
    """请求单页 GBIF occurrence 结果。"""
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
        proxies=PROXIES,
        timeout=60,
    )

    return results


def process_task(task: DownloadTask, result_lock: threading.Lock, progress_lock: threading.Lock) -> bool:
    """执行单个任务：逐页下载、筛选，并在成功后直写结果与进度。"""
    offset = 0
    seen_keys: set[Any] = set()
    valid_records: list[dict[str, Any]] = []

    logger.debug(f"Start processing task: specieKey={task.specie_key} countryCode={task.code}")

    while True:
        # 这一个判断块可能可以去掉
        if offset > MAX_OFFSET:
            logger.error(f"触发翻页上限，按照完成处理: specie_key={task.specie_key} code={task.code}")
            return True

        # 拉取数据
        try:
            page = search_occurrence_page(task, offset)
            logger.info(f"Fetched page successfully: specie_key={task.specie_key} code={task.code} offset={offset} records={len(page.get('results', []))}")
        except Exception as exc:
            logger.error(f"Failed to fetch page: specie_key={task.specie_key} code={task.code} offset={offset} error={exc}")
            return False
        results = page.get("results", [])

        # 判断本页是否还有数据
        if len(results) == 0:
            break

        # 对数据清洗
        # 这里不用再开并行，以免线程嵌套
        for record in results:
            unique_key = record.get("key")
            if unique_key in seen_keys:
                continue
            seen_keys.add(unique_key)

            if is_record_valid(record, task):
                valid_records.append(transform_record(record, task))
        
        # 判断是否是最后一页
        if len(results) < SEARCH_LIMIT:
            logger.debug(f"End of page: specieKey={task.specie_key} countryCode={task.code} offset={offset} records={len(results)}")
            break
        offset += SEARCH_LIMIT
    if valid_records:
        with result_lock:
            with RESULT_OUTPUT_PATH.open("a", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=RESULT_FIELDS)
                writer.writerows(valid_records)
    with progress_lock:
        with PROGRESS_FINISHED_PATH.open("a", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=PROGRESS_FIELDS)
            writer.writerow({"specie_key": task.specie_key, "code": task.code})
    return True


def main() -> None:
    """程序入口。"""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ensure_csv_header(PROGRESS_FINISHED_PATH, PROGRESS_FIELDS)
    ensure_csv_header(RESULT_OUTPUT_PATH, RESULT_FIELDS)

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


if __name__ == "__main__":
    main()