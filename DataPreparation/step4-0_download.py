"""Step4-0: 从 step3 任务源分页抓取 occurrence 并落盘。

工作流：
1. 读取 `.logs/step3_progress_search.csv`，筛选 has_data=1 的 (specie_key, code) 任务。
2. 读取 `.logs/step4_progress_download.csv`，跳过已完成 finished=1 的任务。
3. 并发分页请求 GBIF occurrences.search。
4. 对每条记录做本地筛选（对齐 step4-1 的谓词语义），合格数据放入结果队列。
5. 结果队列与进度队列由独立写线程串行落盘，避免并发写 CSV 竞争。
"""

from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Iterator
import csv
import logging
import queue
import threading
import time

import pandas as pd
from pygbif import occurrences
from tenacity import retry, stop_after_attempt, wait_fixed

from utils.Proxy import get_proxies


YEAR_MIN = 2017
YEAR_MAX = 2025
MAX_COORDINATE_UNCERTAINTY = 30.0
SEARCH_LIMIT = 300
MAX_OFFSET = 100_000
MAX_WORKERS = 16
BATCH_SIZE = 2_000
WRITE_BATCH_SIZE = 500
READ_CHUNK_SIZE = 500_000
FETCH_RETRY = 5
USE_PROXY = False
REQUEST_DELAY = 0.1

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = PROJECT_ROOT / ".logs"
DATA_DIR = PROJECT_ROOT / "data"
PROGRESS_SEARCH_PATH = LOG_DIR / "step3_progress_search.csv"
PROGRESS_FINISHED_PATH = LOG_DIR / "step4_progress_download.csv"
RESULT_OUTPUT_PATH = DATA_DIR / "GBIF_download" / "step4_occurrences_filtered.csv"

PROGRESS_FIELDS = ["specie_key", "code", "finished"]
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
PROXIES: dict[str, str] | None = get_proxies() if USE_PROXY else None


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
    """读取 step4 完成进度，返回 finished=1 的任务集合。"""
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
        raise ValueError("step4 进度文件缺少必需列: specie_key/code/finished") from exc

    for chunk in chunks:
        finished = pd.to_numeric(chunk["finished"], errors="coerce")
        filtered = chunk.loc[finished == 1, ["specie_key", "code"]]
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
    if record.get("hasGeospatialIssue") != False:  # noqa: E712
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


@retry(stop=stop_after_attempt(FETCH_RETRY), wait=wait_fixed(1))
def search_occurrence_page(task: DownloadTask, offset: int) -> dict[str, Any]:
    """请求单页 GBIF occurrence 结果。"""
    results = occurrences.search(
        taxonKey=task.specie_key,
        country=task.code,
        hasCoordinate=True,
        basisOfRecord="HUMAN_OBSERVATION",
        year=f"{YEAR_MIN},{YEAR_MAX}",
        hasGeospatialIssue=False,
        # coordinateUncertaintyInMeters=MAX_COORDINATE_UNCERTAINTY,
        occurrenceStatus="present",
        limit=SEARCH_LIMIT,
        offset=offset,
        proxies=PROXIES,
        timeout=30,
    )

    print(results)

    return results


@retry(stop=stop_after_attempt(FETCH_RETRY), wait=wait_fixed(1))
def fetch_dataset_key_for_occurrence(occurrence_key: Any) -> str:
    """按 occurrence key 获取 datasetKey。"""
    if occurrence_key in (None, ""):
        return ""

    detail = occurrences.get(
        key=occurrence_key,
        proxies=PROXIES,
        timeout=30,
    )
    if not isinstance(detail, dict):
        return ""
    dataset_key = detail.get("datasetKey", "")
    return str(dataset_key).strip() if dataset_key is not None else ""


def process_task(task: DownloadTask, result_queue: queue.Queue[dict[str, Any]]) -> bool:
    """执行单个任务：逐页下载并推送合格记录到结果队列。"""
    offset = 0
    seen_keys: set[Any] = set()

    while True:
        if offset > MAX_OFFSET:
            logger.error(
                "任务触发 offset 上限，按失败处理: specie_key=%s code=%s",
                task.specie_key,
                task.code,
            )
            return False

        try:
            print(task)
            page = search_occurrence_page(task, offset)
        except Exception as exc:
            logger.error(
                "分页请求失败: specie_key=%s code=%s offset=%s error=%s",
                task.specie_key,
                task.code,
                offset,
                exc,
            )
            return False

        results = page.get("results", [])
        print(results)
        if len(results) == 0:
            return True

        for record in results:
            unique_key = record.get("key")
            if unique_key in seen_keys:
                continue
            seen_keys.add(unique_key)

            if is_record_valid(record, task):
                if not str(record.get("datasetKey", "")).strip():
                    occurrence_key = record.get("key")
                    try:
                        record["datasetKey"] = fetch_dataset_key_for_occurrence(occurrence_key)
                    except Exception as exc:
                        logger.warning(
                            "datasetKey 回填失败: specie_key=%s code=%s occurrence_key=%s error=%s",
                            task.specie_key,
                            task.code,
                            occurrence_key,
                            exc,
                        )
                        record["datasetKey"] = ""
                result_queue.put(transform_record(record, task))

        if len(results) < SEARCH_LIMIT:
            return True
        offset += SEARCH_LIMIT
        if REQUEST_DELAY > 0:
            time.sleep(REQUEST_DELAY)


def _drain_queue_batch(
    data_queue: queue.Queue[Any], batch_size: int, timeout: float
) -> list[Any]:
    """从队列提取一个批次的数据。"""
    batch: list[Any] = []
    while len(batch) < batch_size:
        try:
            item = data_queue.get(timeout=timeout)
        except queue.Empty:
            break
        batch.append(item)
    return batch


def result_writer_worker(
    result_queue: queue.Queue[dict[str, Any]], stop_event: threading.Event
) -> None:
    """批量写入结果 CSV。"""
    while not stop_event.is_set() or not result_queue.empty():
        batch = _drain_queue_batch(result_queue, WRITE_BATCH_SIZE, timeout=1.0)
        if not batch:
            continue
        with RESULT_OUTPUT_PATH.open("a", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=RESULT_FIELDS)
            writer.writerows(batch)
        for _ in batch:
            result_queue.task_done()


def progress_writer_worker(
    progress_queue: queue.Queue[DownloadTask], stop_event: threading.Event
) -> None:
    """批量写入 finished 进度 CSV。"""
    while not stop_event.is_set() or not progress_queue.empty():
        batch = _drain_queue_batch(progress_queue, WRITE_BATCH_SIZE, timeout=1.0)
        if not batch:
            continue

        rows = [
            {"specie_key": task.specie_key, "code": task.code, "finished": 1}
            for task in batch
        ]
        with PROGRESS_FINISHED_PATH.open("a", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=PROGRESS_FIELDS)
            writer.writerows(rows)
        for _ in batch:
            progress_queue.task_done()


def batched_tasks(tasks: list[DownloadTask], batch_size: int) -> Iterator[list[DownloadTask]]:
    """按固定大小切分任务列表。"""
    iterator: Iterator[DownloadTask] = iter(tasks)
    while True:
        batch = list(islice(iterator, batch_size))
        if not batch:
            break
        yield batch


def main() -> None:
    """程序入口。"""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ensure_csv_header(PROGRESS_FINISHED_PATH, PROGRESS_FIELDS)
    ensure_csv_header(RESULT_OUTPUT_PATH, RESULT_FIELDS)

    all_tasks = read_step3_tasks()
    finished_tasks = load_finished_tasks()
    pending_tasks = sorted(all_tasks - finished_tasks, key=lambda task: (task.code, task.specie_key))
    logger.info("step3 有数据任务数: %s", len(all_tasks))
    logger.info("已完成任务数: %s", len(finished_tasks))
    logger.info("待处理任务数: %s", len(pending_tasks))

    if not pending_tasks:
        logger.info("没有待处理任务，程序结束。")
        return

    result_queue: queue.Queue[dict[str, Any]] = queue.Queue()
    progress_queue: queue.Queue[DownloadTask] = queue.Queue()
    result_stop_event = threading.Event()
    progress_stop_event = threading.Event()

    result_thread = threading.Thread(
        target=result_writer_worker,
        args=(result_queue, result_stop_event),
        daemon=True,
    )
    progress_thread = threading.Thread(
        target=progress_writer_worker,
        args=(progress_queue, progress_stop_event),
        daemon=True,
    )
    result_thread.start()
    progress_thread.start()

    success_count = 0
    failed_count = 0

    '''
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for batch in batched_tasks(pending_tasks, BATCH_SIZE):
            future_map: dict[Future[bool], DownloadTask] = {
                executor.submit(process_task, task, result_queue): task for task in batch
            }
            for future in as_completed(future_map):
                task = future_map[future]
                try:
                    finished = future.result()
                except Exception as exc:
                    finished = False
                    logger.error(
                        "任务执行异常: specie_key=%s code=%s error=%s",
                        task.specie_key,
                        task.code,
                        exc,
                    )

                if finished:
                    success_count += 1
                    progress_queue.put(task)
                else:
                    failed_count += 1
    '''

    for batch in batched_tasks(pending_tasks, BATCH_SIZE):
        for task in batch:
            try:
                finished = process_task(task, result_queue)
            except Exception as exc:
                finished = False
                logger.error(
                    "任务执行异常: specie_key=%s code=%s error=%s",
                    task.specie_key,
                    task.code,
                    exc,
                )
            if finished:
                success_count += 1
                progress_queue.put(task)
            else:
                failed_count += 1

    result_queue.join()
    progress_queue.join()
    result_stop_event.set()
    progress_stop_event.set()
    result_thread.join()
    progress_thread.join()

    logger.info("任务完成: success=%s failed=%s", success_count, failed_count)


if __name__ == "__main__":
    main()