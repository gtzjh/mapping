import csv
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

import ee
import pandas as pd
from tenacity import retry, stop_after_attempt, wait_fixed
from utils.GEE import initialize_gee_client
from step6_GEE_features import (
    build_chunk_composite,
    merge_chunk_result,
    GSE_SAMPLE_SCALE   
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR_PATH = PROJECT_ROOT / "data" / "GBIF_thinned"
OUTPUT_DIR = PROJECT_ROOT / "data" / "GSE"
PROGRESS_LOG_PATH = PROJECT_ROOT / ".logs" / "step6_fetch_GSE_progress_v2.csv"

INDEX_COLUMN = "record_id"
VALID_YEAR_MIN = 2017
VALID_YEAR_MAX = 2024
CHUNK_SIZE = 5000
MAX_WORKERS = 10
TILE_SCALE = 4
LAT_BIN_DEGREES = 10.0
CHUNK_BOUNDS_BUFFER_DEGREES = 0.1
PROGRESS_WRITE_LOCK = Lock()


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
    id_col: str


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
    """初始化输出目录与进度日志文件。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PROGRESS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not PROGRESS_LOG_PATH.exists() or PROGRESS_LOG_PATH.stat().st_size == 0:
        pd.DataFrame(columns=PROGRESS_COLUMNS).to_csv(
            PROGRESS_LOG_PATH,
            index=False,
            encoding="utf-8",
        )


def load_completed_chunk_ids() -> set[str]:
    """读取 progress_v2，返回已完成 chunk_id 集合。"""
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


def validate_and_filter_rows(
    df: pd.DataFrame,
    id_col: str,
    year_col: str = "year",
    latitude_col: str = "latitude",
    longitude_col: str = "longitude",
) -> pd.DataFrame:
    """执行 year/经纬度校验，并支持自定义列名。"""
    required_columns = {id_col, year_col, latitude_col, longitude_col}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"输入文件缺少必需列: {sorted(missing_columns)}")

    result = df[[id_col, year_col, latitude_col, longitude_col]].copy()
    for col in (year_col, latitude_col, longitude_col):
        result[col] = pd.to_numeric(result[col], errors="coerce")
    result[id_col] = pd.to_numeric(result[id_col], errors="coerce")

    before_count = len(result)
    result = result.dropna().copy()
    result[year_col] = result[year_col].astype(int)
    result[id_col] = result[id_col].astype(str)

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


def build_chunk_tasks(df: pd.DataFrame, id_col: str) -> list[ChunkTask]:
    """将输入数据按 year/UTM zone/局部纬度网格切分为 chunk 任务列表。"""
    chunk_tasks: list[ChunkTask] = []
    spatial_df = df.copy()
    spatial_df["_lat_bin"] = (spatial_df["latitude"] // LAT_BIN_DEGREES).astype(int)
    spatial_df["_utm_epsg"] = _compute_utm_epsg(
        spatial_df["latitude"],
        spatial_df["longitude"],
    ).astype(int)

    for (year, utm_epsg, lat_bin), group_df in spatial_df.groupby(
        ["year", "_utm_epsg", "_lat_bin"],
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
                    .drop(columns=["_lat_bin", "_utm_epsg"])
                    .copy(),
                    id_col=id_col,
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


def process_chunk(chunk_task: ChunkTask) -> tuple[str, str, str]:
    """处理单个 chunk 并写入本地分块文件。"""
    chunk_bounds = _build_chunk_bounds(chunk_task.data)
    sampling_projection = ee.Projection(f"EPSG:{chunk_task.utm_epsg}").atScale(
        GSE_SAMPLE_SCALE,
    )
    composite_image = build_chunk_composite(
        chunk_task.year,
        chunk_bounds,
        chunk_task.utm_epsg,
    )
    feature_collection = _build_feature_collection(chunk_task.data, chunk_task.id_col)
    sampled_fc = composite_image.sampleRegions(
        collection=feature_collection,
        scale=GSE_SAMPLE_SCALE,
        projection=sampling_projection,
        tileScale=TILE_SCALE,
        geometries=False,
    )
    sampled_info = _get_info_with_retry(sampled_fc)
    result_df = merge_chunk_result(chunk_task.data, sampled_info, chunk_task.id_col)

    output_file_path = OUTPUT_DIR / f"{chunk_task.chunk_id}.parquet"
    result_df.to_parquet(output_file_path, index=False)
    return "completed", "", str(output_file_path)


def _build_chunk_bounds(chunk_df: pd.DataFrame) -> ee.Geometry:
    """基于 chunk 点位生成局部采样范围，减少跨区域拼接。"""
    min_lat = max(-90.0, float(chunk_df["latitude"].min()) - CHUNK_BOUNDS_BUFFER_DEGREES)
    max_lat = min(90.0, float(chunk_df["latitude"].max()) + CHUNK_BOUNDS_BUFFER_DEGREES)
    min_lon = max(-180.0, float(chunk_df["longitude"].min()) - CHUNK_BOUNDS_BUFFER_DEGREES)
    max_lon = min(180.0, float(chunk_df["longitude"].max()) + CHUNK_BOUNDS_BUFFER_DEGREES)
    return ee.Geometry.Rectangle([min_lon, min_lat, max_lon, max_lat], geodesic=False)


def _build_feature_collection(chunk_df: pd.DataFrame, id_col: str) -> ee.FeatureCollection:
    """将 chunk DataFrame 转为仅保留必要属性的 FeatureCollection。"""
    records = chunk_df[[id_col, "year", "latitude", "longitude"]].to_dict("records")
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [r["longitude"], r["latitude"]],
                },
                "properties": {
                    id_col: int(r[id_col]),
                    "year": int(r["year"]),
                },
            }
            for r in records
        ],
    }
    return ee.FeatureCollection(geojson)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_fixed(1.0),
    reraise=True,
)
def _get_info_with_retry(feature_collection: ee.FeatureCollection) -> dict[str, Any]:
    """对 getInfo 增加轻量重试，缓解偶发网络波动。"""
    return feature_collection.getInfo()


def append_progress_row(
    *,
    chunk_id: str,
    year: int,
    num_points: int,
    status: str,
    error_message: str,
    output_file: str,
) -> None:
    """将单条 chunk 结果追加写入 progress_v2（线程安全）。"""
    row = [
        chunk_id, year, num_points, status,
        error_message, output_file,
        pd.Timestamp.utcnow().isoformat(),
    ]
    with PROGRESS_WRITE_LOCK:
        with open(PROGRESS_LOG_PATH, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)


def main() -> None:
    """主流程：按年构图并并行提取 chunk。"""
    id_col = INDEX_COLUMN

    # 准备目录并读取已完成 chunk（断点续跑）
    initialize_paths()
    completed_chunk_ids = load_completed_chunk_ids()

    # 读取全部 parquet 文件并合并
    source_df = pd.read_parquet(INPUT_DIR_PATH)

    # 校验并过滤数据
    filtered_df = validate_and_filter_rows(source_df, id_col)

    # 切分为按 chunk 的任务列表
    chunk_tasks = build_chunk_tasks(filtered_df, id_col)
    if not chunk_tasks:
        logging.info("无可处理 chunk，程序结束")
        return

    # 规模与待处理量概览
    total_points = sum(len(t.data) for t in chunk_tasks)
    pending_count = sum(1 for t in chunk_tasks if t.chunk_id not in completed_chunk_ids)
    logging.info(
        "总计 chunk=%s, 总计样本=%s, 待处理 chunk=%s",
        len(chunk_tasks),
        total_points,
        pending_count,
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
    }

    # 逐年：过滤已完成的 chunk，其余并行处理
    for year in sorted(by_year_tasks):
        yearly_tasks = by_year_tasks[year]
        pending_tasks = [task for task in yearly_tasks if task.chunk_id not in completed_chunk_ids]
        skipped_count = len(yearly_tasks) - len(pending_tasks)
        stats["skipped"] += skipped_count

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
                executor.submit(process_chunk, task): task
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
        "处理结束: completed=%s, failed=%s, skipped=%s",
        stats["completed"],
        stats["failed"],
        stats["skipped"],
    )


if __name__ == "__main__":
    initialize_gee_client()
    main()
