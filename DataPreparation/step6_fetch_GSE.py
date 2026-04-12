import csv
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import pandas as pd

from utils.GEE import initialize_gee_client
from process_chunk import process_chunk_dataframe

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR_PATH = PROJECT_ROOT / "data" / "GBIF_after_coordinatecleaner/"
OUTPUT_DIR = PROJECT_ROOT / "data" / "GSE"
PROGRESS_LOG_PATH = PROJECT_ROOT / ".logs" / "step6_fetch_GSE_progress_v2.csv"

INDEX_COLUMN = "record_id"
YEAR_COLUMN = "year"
LATITUDE_COLUMN = "latitude"
LONGITUDE_COLUMN = "longitude"
VALID_YEAR_MIN = 2017
VALID_YEAR_MAX = 2024
CHUNK_SIZE = 5000
MAX_WORKERS = 10
TILE_SCALE = 4
LAT_BIN_DEGREES = 10.0


# =================================================================================================
# 公共函数
# =================================================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


@dataclass(frozen=True)
class ChunkTask:
    """描述单个 chunk 的元数据。"""
    chunk_id: str
    year: int
    utm_epsg: int
    data: pd.DataFrame
# =================================================================================================


# =================================================================================================
# 初始化输出目录与进度日志文件
# =================================================================================================
PROGRESS_COLUMNS = [
    "chunk_id",
    "year",
    "num_points",
    "status",
    "error_message",
    "output_file",
    "timestamp",
]
def initialize_paths() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PROGRESS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not PROGRESS_LOG_PATH.exists() or PROGRESS_LOG_PATH.stat().st_size == 0:
        pd.DataFrame(columns=PROGRESS_COLUMNS).to_csv(
            PROGRESS_LOG_PATH,
            index=False,
            encoding="utf-8",
        )
# =================================================================================================


# =================================================================================================
# 读取 progress_v2，返回已完成 chunk_id 集合
# =================================================================================================
def load_progress() -> set[str]:
    if not PROGRESS_LOG_PATH.exists() or PROGRESS_LOG_PATH.stat().st_size == 0:
        return set()

    try:
        progress_df = pd.read_csv(PROGRESS_LOG_PATH, encoding="utf-8")
    except Exception as exc:
        logging.warning("读取 progress_v2 失败，将按无进度处理: %s", exc)
        return set()

    if not {"chunk_id", "status"}.issubset(progress_df.columns):
        logging.warning("progress_v2 列结构异常，将按无进度处理")
        return set()

    completed_ids = set(
        progress_df.loc[progress_df["status"] == "completed", "chunk_id"]
        .dropna()
        .astype(str)
        .tolist()
    )
    logging.info("已记录完成 chunk 数: %s", len(completed_ids))
    return completed_ids
# =================================================================================================


# =================================================================================================
# 执行 year/经纬度校验，并支持自定义列名
# =================================================================================================
def validate(
    df: pd.DataFrame,
    *,
    id_col: str,
    year_col: str,
    latitude_col: str,
    longitude_col: str,
) -> pd.DataFrame:
    required_columns = {
        id_col,
        year_col,
        latitude_col,
        longitude_col,
    }
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"输入文件缺少必需列: {sorted(missing_columns)}")

    result = df[[id_col, year_col, latitude_col, longitude_col]].copy()

    for col in (year_col, latitude_col, longitude_col):
        result[col] = pd.to_numeric(result[col], errors="coerce")

    before_count = len(result)
    result = result.dropna().copy()

    valid_mask = (
        result[year_col].between(VALID_YEAR_MIN, VALID_YEAR_MAX)
        & result[latitude_col].between(-90, 90)
        & result[longitude_col].between(-180, 180)
    )
    result = result.loc[valid_mask]
    dropped_count = before_count - len(result)
    if dropped_count > 0:
        logging.warning("因年份/经纬度非法或缺失被剔除记录数: %s", dropped_count)
    return result
# =================================================================================================


# =================================================================================================
# 将输入数据按 year/UTM zone/局部纬度网格切分为 chunk 任务列表
# =================================================================================================
def build_chunk_tasks(
    df: pd.DataFrame,
    *,
    id_col: str,
    year_col: str,
    latitude_col: str,
    longitude_col: str,
) -> list[ChunkTask]:
    chunk_tasks: list[ChunkTask] = []
    spatial_df = df.copy()
    spatial_df["_lat_bin"] = (
        spatial_df[latitude_col] // LAT_BIN_DEGREES
    ).astype(int)
    spatial_df["_utm_epsg"] = _compute_utm_epsg(
        spatial_df[latitude_col],
        spatial_df[longitude_col],
    ).astype(int)

    for (year, utm_epsg, lat_bin), group_df in spatial_df.groupby(
        [year_col, "_utm_epsg", "_lat_bin"],
        sort=True,
    ):
        group_sorted = group_df.sort_values(id_col).reset_index(drop=True)
        lat_bin_value = int(lat_bin)
        lat_prefix = "n" if lat_bin_value >= 0 else "s"
        lat_tag = f"{lat_prefix}{abs(lat_bin_value):03d}"
        utm_tag = f"UTM{int(utm_epsg)}"
        for start in range(0, len(group_sorted), CHUNK_SIZE):
            part_index = start // CHUNK_SIZE + 1
            chunk_id = f"{int(year)}_{utm_tag}_{lat_tag}_{part_index:04d}"
            chunk_tasks.append(
                ChunkTask(
                    chunk_id=chunk_id,
                    year=int(year),
                    utm_epsg=int(utm_epsg),
                    data=group_sorted.iloc[start : start + CHUNK_SIZE]
                    .drop(columns=[year_col, "_lat_bin", "_utm_epsg"])
                    .copy(),
                )
            )
    return chunk_tasks


def _compute_utm_epsg(
    latitude: float | pd.Series,
    longitude: float | pd.Series,
) -> int | pd.Series:
    """根据经纬度计算 UTM EPSG 编码。"""
    if isinstance(latitude, pd.Series) and isinstance(longitude, pd.Series):
        zone = (((longitude + 180.0) // 6.0) + 1).astype(int).clip(lower=1, upper=60)
        northern_epsg = zone + 32600
        southern_epsg = zone + 32700
        return northern_epsg.where(latitude >= 0, southern_epsg).astype(int)

    zone = int((float(longitude) + 180.0) // 6.0) + 1
    zone = max(1, min(60, zone))
    return 32600 + zone if float(latitude) >= 0 else 32700 + zone
# =================================================================================================


# =================================================================================================
# 处理单个 chunk 并写入本地分块文件
# =================================================================================================
def process_chunk_task(chunk_task: ChunkTask) -> tuple[str, str, str]:
    result_df = process_chunk_dataframe(
        chunk_task.data,
        id_col=INDEX_COLUMN,
        longitude_col=LONGITUDE_COLUMN,
        latitude_col=LATITUDE_COLUMN,
        year=chunk_task.year,
        utm_epsg=chunk_task.utm_epsg,
        tile_scale=TILE_SCALE,
    )

    # 采集到数据，写入本地文件
    if result_df is not None:
        output_file_path = OUTPUT_DIR / f"{chunk_task.chunk_id}.parquet"
        result_df.to_parquet(output_file_path, index=False)
        return "completed", "", str(output_file_path)
    
    # 没有采集到任何数据
    else:
        return "skipped", "", "No data"
# =================================================================================================


# =================================================================================================
# 将单条 chunk 结果追加写入 progress_v2
# =================================================================================================
PROGRESS_WRITE_LOCK = Lock()  # 线程安全

def append_progress_row(
    *,
    chunk_id: str,
    year: int,
    num_points: int,
    status: str,
    error_message: str,
    output_file: str,
) -> None:
    row = [
        chunk_id, year, num_points, status,
        error_message, output_file,
        pd.Timestamp.now("UTC").isoformat(),
    ]
    with PROGRESS_WRITE_LOCK:
        with open(PROGRESS_LOG_PATH, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)
# =================================================================================================


def main() -> None:
    """主流程：按年构图并并行提取 chunk。"""
    # 准备目录
    initialize_paths()

    # 读取全部 parquet 文件并合并
    source_df = pd.read_parquet(INPUT_DIR_PATH)

    # 校验并过滤数据
    filtered_df = validate(
        source_df,
        id_col=INDEX_COLUMN,
        year_col=YEAR_COLUMN,
        latitude_col=LATITUDE_COLUMN,
        longitude_col=LONGITUDE_COLUMN,
    )

    # 切分为按 chunk 的任务列表
    chunk_tasks = build_chunk_tasks(
        filtered_df,
        id_col=INDEX_COLUMN,
        year_col=YEAR_COLUMN,
        latitude_col=LATITUDE_COLUMN,
        longitude_col=LONGITUDE_COLUMN,
    )
    if not chunk_tasks:
        logging.info("无可处理 chunk，程序结束")
        return
    
    # 读取已完成的 chunk（断点续传）
    completed_chunk_ids = load_progress()

    # 规模与待处理量概览
    logging.info(
        "总计 chunk=%s, 总计样本=%s, 待处理 chunk=%s",
        len(chunk_tasks),
        sum(len(t.data) for t in chunk_tasks),
        sum(1 for t in chunk_tasks if t.chunk_id not in completed_chunk_ids),
    )

    # 按年份分组（GEE 构图与采样按年隔离）
    by_year_tasks: dict[int, list[ChunkTask]] = {}
    for task in chunk_tasks:
        by_year_tasks.setdefault(task.year, []).append(task)

    # 完成 / 失败 / 跳过 计数
    stats = {
        "completed": 0,
        "failed": 0,
        "skipped": 0,
        "resumed": 0,
    }

    # 逐年：过滤已完成的 chunk，其余并行处理
    for year in sorted(by_year_tasks):
        yearly_tasks = by_year_tasks[year]
        pending_tasks = [task for task in yearly_tasks if task.chunk_id not in completed_chunk_ids]
        skipped_count = len(yearly_tasks) - len(pending_tasks)
        stats["resumed"] += skipped_count

        if not pending_tasks:
            logging.info("year=%s: 全部 chunk 已完成，跳过", year)
            continue

        logging.info(
            "year=%s: 待处理 chunk=%s, 已跳过=%s",
            year,
            len(pending_tasks),
            skipped_count,
        )

        # 同一年内多 chunk 并行采样
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            future_map = {
                executor.submit(process_chunk_task, task): task
                for task in pending_tasks
            }
            for future in as_completed(future_map):
                task = future_map[future]
                try:
                    status, error_message, output_file = future.result()
                    logging.info(
                        "chunk=%s 完成，样本数=%s，输出=%s",
                        task.chunk_id,
                        len(task.data),
                        output_file,
                    )
                except Exception as exc:
                    status = "failed"
                    error_message = f"{type(exc).__name__}: {exc}"
                    output_file = ""
                    logging.warning(
                        "chunk=%s 失败，样本数=%s，错误=%s",
                        task.chunk_id,
                        len(task.data),
                        error_message,
                    )

                append_progress_row(
                    chunk_id=task.chunk_id,
                    year=task.year,
                    num_points=len(task.data),
                    status=status,
                    error_message=error_message,
                    output_file=output_file,
                )
                stats[status] += 1

    # 最终统计
    logging.info(
        "处理结束: completed=%s, failed=%s, skipped=%s, resumed=%s",
        stats["completed"],
        stats["failed"],
        stats["skipped"],
        stats["resumed"],
    )


if __name__ == "__main__":
    initialize_gee_client()
    main()
