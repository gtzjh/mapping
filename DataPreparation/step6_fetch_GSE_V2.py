"""
GEE 点位特征提取。

本模块从 `data/GBIF_occurrences.parquet` 读取点位数据，校验 `sample_id`、`year`、
`latitude`、`longitude` 后，按 `year + UTM 分区 + 纬度带` 切分为多个 chunk，
并在本地并行调用 Google Earth Engine 为每个点提取年度遥感特征。

提取结果包含三类特征：
1. Google Satellite Embedding 年度 64 维特征（`A00`-`A63`）；
2. Landsat 8-day 合成影像统计特征：EVI P95、BAI P95；
3. Dynamic World 年度主导地类标签（mode）。

核心策略：
1. 输入记录先做年份与经纬度合法性校验，缺失 `sample_id` 时自动补齐；
2. 以 chunk 为单位构建局部范围与采样影像，统一投影到点位所在 UTM 分区；
3. 使用 `sampleRegions` 批量提取每个 chunk，再通过 `getInfo()` 拉回本地；
4. 每个 chunk 单独写入 `data/GSE/`（默认 Parquet，也支持 CSV）；
5. 使用 `.logs/step5_fetch_GSE_progress_v2.csv` 记录 chunk 状态，支持断点续跑；
6. 对临时网络波动进行轻量重试，并用填充值（-9999）补齐空影像或掩码缺失样本。

运行入口为模块末尾的 `__main__`：
1. 初始化 GEE 认证与代理配置；
2. 加载历史进度并跳过已完成 chunk；
3. 按年份串行、按 chunk 并行执行提取任务；
4. 将每个 chunk 的成功或失败结果追加写入进度日志。
"""

from __future__ import annotations

import csv
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

import ee
import pandas as pd
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_fixed


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE_PATH = PROJECT_ROOT / "data" / "GBIF_occurrences.parquet"
OUTPUT_DIR = PROJECT_ROOT / "data" / "GSE"
PROGRESS_LOG_PATH = PROJECT_ROOT / ".logs" / "step6_fetch_GSE_progress_v2.csv"
OUTPUT_FILE_FORMAT = os.getenv("STEP5_OUTPUT_FORMAT", "parquet").strip().lower()

VALID_YEAR_MIN = 2017
VALID_YEAR_MAX = 2024
CHUNK_SIZE = 5000
MAX_WORKERS = 10
GSE_SAMPLE_SCALE = 10
TILE_SCALE = 4
LAT_BIN_DEGREES = 10.0
CHUNK_BOUNDS_BUFFER_DEGREES = 0.1
FEATURE_FILL_VALUE = -9999

GEE_PROJECT = os.getenv("EE_PROJECT", "mygee-459107")
GEE_PROXY = os.getenv("EE_PROXY", "http://localhost:7890")

EMBEDDING_FEATURE_COLUMNS = [f"A{i:02d}" for i in range(64)]
EXTRA_FEATURE_COLUMNS = ["landsat_evi_p95", "landsat_bai", "dynamic_world_label"]
FEATURE_COLUMNS = EMBEDDING_FEATURE_COLUMNS + EXTRA_FEATURE_COLUMNS
BASE_OUTPUT_COLUMNS = ["sample_id", "year", "latitude", "longitude"]
OUTPUT_COLUMNS = BASE_OUTPUT_COLUMNS + FEATURE_COLUMNS

BAND_TO_COLUMN = {
    "EVI_p95": "landsat_evi_p95",
    "BAI": "landsat_bai",
    "label_mode": "dynamic_world_label",
}

PROGRESS_COLUMNS = [
    "chunk_id",
    "year",
    "num_points",
    "status",
    "error_message",
    "output_file",
    "timestamp",
]

NON_RETRYABLE_ERROR_KEYWORDS = (
    "auth",
    "credential",
    "permission",
    "forbidden",
    "project",
    "invalidargument",
)
SUPPORTED_OUTPUT_FORMATS = {"csv", "parquet"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

_PROGRESS_WRITE_LOCK = Lock()


@dataclass(frozen=True)
class ChunkTask:
    """描述单个 chunk 的元数据。"""

    chunk_id: str
    year: int
    utm_epsg: int
    data: pd.DataFrame


def _is_retryable_exception(exc: BaseException) -> bool:
    """判断异常是否适合重试。"""
    if isinstance(exc, (TypeError, ValueError)):
        return False
    message = str(exc).lower()
    return not any(keyword in message for keyword in NON_RETRYABLE_ERROR_KEYWORDS)


@retry(
    retry=retry_if_exception(_is_retryable_exception),
    stop=stop_after_attempt(3),
    wait=wait_fixed(1.0),
    reraise=True,
)
def _get_info_with_retry(feature_collection: ee.FeatureCollection) -> dict[str, Any]:
    """对 getInfo 增加轻量重试，缓解偶发网络波动。"""
    return feature_collection.getInfo()


def _build_masked_constant_image(
    values: float | int | list[float | int],
    band_names: str | list[str],
) -> ee.Image:
    """构造全掩码占位影像，确保空集合时波段结构稳定。"""
    return ee.Image.constant(values).rename(band_names).updateMask(ee.Image.constant(0))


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


def _build_utm_projection(utm_epsg: int, *, scale: int) -> ee.Projection:
    """构建给定 UTM EPSG 的采样投影对象。"""
    return ee.Projection(f"EPSG:{utm_epsg}").atScale(scale)


def _set_sampling_projection(
    image: ee.Image,
    *,
    utm_epsg: int,
    is_categorical: bool = False,
) -> ee.Image:
    """为影像设置统一采样投影。分类波段默认最近邻语义。"""
    projection = _build_utm_projection(utm_epsg, scale=GSE_SAMPLE_SCALE)
    projected = image
    if is_categorical:
        projected = projected.toInt16()
    return projected.setDefaultProjection(projection)


def _finalize_sampling_image(
    image: ee.Image,
    *,
    utm_epsg: int,
    is_categorical: bool = False,
) -> ee.Image:
    """在采样前补齐掩码值并设置统一投影，避免 sampleRegions 因掩码丢样本。"""
    filled_image = image.unmask(FEATURE_FILL_VALUE)
    if is_categorical:
        filled_image = filled_image.toInt16()
    else:
        filled_image = filled_image.toFloat()
    return _set_sampling_projection(
        filled_image,
        utm_epsg=utm_epsg,
        is_categorical=is_categorical,
    )


def _format_bin_value(value: int, positive_prefix: str, negative_prefix: str) -> str:
    """格式化空间网格编号，用于生成稳定的 chunk_id。"""
    prefix = positive_prefix if value >= 0 else negative_prefix
    return f"{prefix}{abs(value):03d}"


def _format_utm_zone_tag(utm_epsg: int) -> str:
    """将 UTM EPSG 编码格式化为 chunk_id 片段。"""
    return f"UTM{utm_epsg}"


def _initialize_paths() -> None:
    """初始化输出目录与进度日志文件。"""
    if OUTPUT_FILE_FORMAT not in SUPPORTED_OUTPUT_FORMATS:
        raise ValueError(
            f"不支持的 STEP5_OUTPUT_FORMAT={OUTPUT_FILE_FORMAT!r}，"
            f"仅支持: {sorted(SUPPORTED_OUTPUT_FORMATS)}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PROGRESS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not PROGRESS_LOG_PATH.exists() or PROGRESS_LOG_PATH.stat().st_size == 0:
        pd.DataFrame(columns=PROGRESS_COLUMNS).to_csv(
            PROGRESS_LOG_PATH,
            index=False,
            encoding="utf-8",
        )


def _load_completed_chunk_ids() -> set[str]:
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


def _append_progress_row(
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
    with _PROGRESS_WRITE_LOCK:
        with open(PROGRESS_LOG_PATH, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)


def _validate_and_filter_rows(df: pd.DataFrame) -> pd.DataFrame:
    """执行 year/经纬度校验，返回仅含必要列的规范化 DataFrame。"""
    required_columns = {"latitude", "longitude", "year"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"输入文件缺少必需列: {sorted(missing_columns)}")

    auto_id = "sample_id" not in df.columns
    if auto_id:
        df = df.copy()
        df["sample_id"] = range(len(df))
        logging.info("自动生成 sample_id 列: 0 到 %s", len(df) - 1)

    result = df[["sample_id", "year", "latitude", "longitude"]].copy()
    for col in ("year", "latitude", "longitude"):
        result[col] = pd.to_numeric(result[col], errors="coerce")
    if not auto_id:
        result["sample_id"] = pd.to_numeric(result["sample_id"], errors="coerce")

    before_count = len(result)
    result = result.dropna().copy()
    result["year"] = result["year"].astype(int)
    result["sample_id"] = result["sample_id"].astype(int)

    valid_mask = (
        result["year"].between(VALID_YEAR_MIN, VALID_YEAR_MAX)
        & result["latitude"].between(-90, 90)
        & result["longitude"].between(-180, 180)
    )
    result = result.loc[valid_mask].reset_index(drop=True)
    dropped_count = before_count - len(result)
    if dropped_count > 0:
        logging.warning("因年份/经纬度非法或缺失被剔除记录数: %s", dropped_count)
    return result


def _build_chunk_bounds(chunk_df: pd.DataFrame) -> ee.Geometry:
    """基于 chunk 点位生成局部采样范围，减少跨区域拼接。"""
    min_lat = max(-90.0, float(chunk_df["latitude"].min()) - CHUNK_BOUNDS_BUFFER_DEGREES)
    max_lat = min(90.0, float(chunk_df["latitude"].max()) + CHUNK_BOUNDS_BUFFER_DEGREES)
    min_lon = max(-180.0, float(chunk_df["longitude"].min()) - CHUNK_BOUNDS_BUFFER_DEGREES)
    max_lon = min(180.0, float(chunk_df["longitude"].max()) + CHUNK_BOUNDS_BUFFER_DEGREES)
    return ee.Geometry.Rectangle([min_lon, min_lat, max_lon, max_lat], geodesic=False)


def _load_or_fallback(
    collection_id: str,
    date_start: str,
    date_end: str,
    chunk_bounds: ee.Geometry,
    output_bands: str | list[str],
    utm_epsg: int,
    *,
    select_bands: str | list[str] | None = None,
    reducer: ee.Reducer | None = None,
    is_categorical: bool = False,
) -> ee.Image:
    """加载影像集合并 reduce，若集合为空则返回全掩码占位影像。"""
    collection = (
        ee.ImageCollection(collection_id)
        .filterDate(date_start, date_end)
        .filterBounds(chunk_bounds)
    )
    if select_bands is not None:
        collection = collection.select(select_bands)

    fallback_values = [0] * len(output_bands) if isinstance(output_bands, list) else 0
    dtype_cast = ee.Image.toInt16 if is_categorical else ee.Image.toFloat

    if reducer is not None:
        computed = collection.reduce(reducer).rename(output_bands)
    else:
        computed = collection.mosaic().rename(output_bands)

    image = ee.Image(
        ee.Algorithms.If(
            collection.size().gt(0),
            dtype_cast(computed),
            dtype_cast(_build_masked_constant_image(fallback_values, output_bands)),
        )
    )
    return _finalize_sampling_image(image, utm_epsg=utm_epsg, is_categorical=is_categorical)


def _build_chunk_composite(year: int, chunk_bounds: ee.Geometry, utm_epsg: int) -> ee.Image:
    """按年份和 chunk 局部范围构建 67 波段合并影像。"""
    gse_image = _load_or_fallback(
        "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL",
        f"{year - 1}-12-01", f"{year}-12-01",
        chunk_bounds, EMBEDDING_FEATURE_COLUMNS, utm_epsg,
    )
    evi_image = _load_or_fallback(
        "LANDSAT/COMPOSITES/C02/T1_L2_8DAY_EVI",
        f"{year}-01-01", f"{year + 1}-01-01",
        chunk_bounds, "EVI_p95", utm_epsg,
        select_bands="EVI", reducer=ee.Reducer.percentile([95]),
    )
    bai_image = _load_or_fallback(
        "LANDSAT/COMPOSITES/C02/T1_L2_8DAY_BAI",
        f"{year}-01-01", f"{year + 1}-01-01",
        chunk_bounds, "BAI", utm_epsg,
        select_bands="BAI", reducer=ee.Reducer.percentile([95]),
    )
    dynamic_world_image = _load_or_fallback(
        "GOOGLE/DYNAMICWORLD/V1",
        f"{year}-01-01", f"{year + 1}-01-01",
        chunk_bounds, "label_mode", utm_epsg,
        select_bands="label", reducer=ee.Reducer.mode(), is_categorical=True,
    )
    return gse_image.addBands(evi_image).addBands(bai_image).addBands(dynamic_world_image)


def _build_chunk_tasks(df: pd.DataFrame) -> list[ChunkTask]:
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
        group_sorted = group_df.sort_values("sample_id").reset_index(drop=True)
        lat_tag = _format_bin_value(int(lat_bin), "n", "s")
        utm_tag = _format_utm_zone_tag(int(utm_epsg))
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
                )
            )
    return chunk_tasks


def _build_feature_collection(chunk_df: pd.DataFrame) -> ee.FeatureCollection:
    """将 chunk DataFrame 转为仅保留必要属性的 FeatureCollection。"""
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [float(row.longitude), float(row.latitude)],
                },
                "properties": {
                    "sample_id": int(row.sample_id),
                    "year": int(row.year),
                },
            }
            for row in chunk_df.itertuples(index=False)
        ],
    }
    return ee.FeatureCollection(geojson)


def _standardize_extracted_frame(extracted_df: pd.DataFrame) -> pd.DataFrame:
    """标准化提取结果列名，确保最终输出 schema 固定。"""
    standardized_df = extracted_df.copy()
    rename_map = {src: dst for src, dst in BAND_TO_COLUMN.items() if src in standardized_df.columns}
    if rename_map:
        standardized_df = standardized_df.rename(columns=rename_map)

    existing_embedding = [col for col in EMBEDDING_FEATURE_COLUMNS if col in standardized_df.columns]
    if not existing_embedding:
        logging.error(
            "提取结果中未找到任何 GSE embedding 列 (A00-A63)，实际列: %s",
            list(standardized_df.columns),
        )

    return standardized_df


def _merge_chunk_result(
    chunk_df: pd.DataFrame,
    sampled_info: dict[str, Any],
) -> pd.DataFrame:
    """将 sampleRegions 的返回结果转为固定列顺序的 DataFrame。"""
    features = sampled_info.get("features", [])
    extracted_records = [
        feature.get("properties", {})
        for feature in features
        if isinstance(feature, dict)
    ]

    extracted_df = pd.DataFrame(extracted_records)
    if not extracted_df.empty:
        extracted_df = _standardize_extracted_frame(extracted_df)

    base_df = chunk_df[BASE_OUTPUT_COLUMNS].copy()
    if extracted_df.empty:
        merged_df = base_df.copy()
    else:
        for id_col in ("sample_id", "year"):
            if id_col not in extracted_df.columns:
                extracted_df[id_col] = pd.NA
            extracted_df[id_col] = pd.to_numeric(
                extracted_df[id_col], errors="coerce",
            ).astype("Int64")
        extracted_df = extracted_df.dropna(subset=["sample_id", "year"])
        extracted_df["sample_id"] = extracted_df["sample_id"].astype(int)
        extracted_df["year"] = extracted_df["year"].astype(int)

        merged_df = base_df.merge(
            extracted_df,
            how="left",
            on=["sample_id", "year"],
            suffixes=("", "_dup"),
        )
        dup_cols = [c for c in merged_df.columns if c.endswith("_dup")]
        if dup_cols:
            merged_df = merged_df.drop(columns=dup_cols)

    for column in OUTPUT_COLUMNS:
        if column not in merged_df.columns:
            merged_df[column] = pd.NA
    merged_df.loc[:, FEATURE_COLUMNS] = merged_df[FEATURE_COLUMNS].fillna(FEATURE_FILL_VALUE)
    merged_df.loc[:, "dynamic_world_label"] = pd.to_numeric(
        merged_df["dynamic_world_label"],
        errors="coerce",
    ).fillna(FEATURE_FILL_VALUE).astype("int16")
    return merged_df[OUTPUT_COLUMNS]


def _get_chunk_output_file_path(chunk_id: str) -> Path:
    """根据输出格式生成 chunk 文件路径。"""
    file_extension = "parquet" if OUTPUT_FILE_FORMAT == "parquet" else "csv"
    return OUTPUT_DIR / f"{chunk_id}.{file_extension}"


def _write_chunk_result(result_df: pd.DataFrame, output_file_path: Path) -> None:
    """将 chunk 结果按配置格式写盘。"""
    if OUTPUT_FILE_FORMAT == "parquet":
        try:
            result_df.to_parquet(output_file_path, index=False)
        except ImportError as exc:
            raise RuntimeError(
                "当前环境缺少 Parquet 引擎，请安装 pyarrow 或 fastparquet。"
            ) from exc
        return

    result_df.to_csv(output_file_path, index=False, encoding="utf-8")


def _process_chunk(chunk_task: ChunkTask) -> tuple[str, str, str]:
    """处理单个 chunk 并写入本地分块文件。"""
    chunk_bounds = _build_chunk_bounds(chunk_task.data)
    sampling_projection = _build_utm_projection(
        chunk_task.utm_epsg,
        scale=GSE_SAMPLE_SCALE,
    )
    composite_image = _build_chunk_composite(
        chunk_task.year,
        chunk_bounds,
        chunk_task.utm_epsg,
    )
    feature_collection = _build_feature_collection(chunk_task.data)
    sampled_fc = composite_image.sampleRegions(
        collection=feature_collection,
        scale=GSE_SAMPLE_SCALE,
        projection=sampling_projection,
        tileScale=TILE_SCALE,
        geometries=False,
    )
    sampled_info = _get_info_with_retry(sampled_fc)
    result_df = _merge_chunk_result(chunk_task.data, sampled_info)

    output_file_path = _get_chunk_output_file_path(chunk_task.chunk_id)
    _write_chunk_result(result_df, output_file_path)
    return "completed", "", str(output_file_path)


def _initialize_gee() -> None:
    """初始化 GEE 客户端。"""
    os.environ["http_proxy"] = GEE_PROXY
    os.environ["https_proxy"] = GEE_PROXY
    os.environ["HTTP_PROXY"] = GEE_PROXY
    os.environ["HTTPS_PROXY"] = GEE_PROXY

    try:
        ee.Initialize(project=GEE_PROJECT)
    except Exception as exc:
        message = str(exc).lower()
        if not any(keyword in message for keyword in ("auth", "credential", "token")):
            raise
        ee.Authenticate()
        ee.Initialize(project=GEE_PROJECT)

    logging.info("GEE initialized successfully")

def _load_geolocations(input_path: Path) -> pd.DataFrame:
    """加载 geolocations 输入文件，支持 parquet/csv。"""
    suffix = input_path.suffix.lower()
    if suffix == ".parquet":
        try:
            return pd.read_parquet(input_path)
        except ImportError as exc:
            raise ImportError("当前环境缺少 Parquet 引擎，请安装 pyarrow 或 fastparquet。") from exc
    if suffix == ".csv":
        return pd.read_csv(input_path, encoding="utf-8")
    raise ValueError(f"不支持的 geolocations 输入格式: {input_path.name}")


def main() -> None:
    """主流程：按年构图并并行提取 chunk。"""
    _initialize_paths()
    completed_chunk_ids = _load_completed_chunk_ids()

    source_df = _load_geolocations(INPUT_FILE_PATH)
    filtered_df = _validate_and_filter_rows(source_df)
    if filtered_df.empty:
        logging.info("无可处理数据，程序结束")
        return

    chunk_tasks = _build_chunk_tasks(filtered_df)
    if not chunk_tasks:
        logging.info("无可处理 chunk，程序结束")
        return

    total_points = sum(len(t.data) for t in chunk_tasks)
    pending_count = sum(1 for t in chunk_tasks if t.chunk_id not in completed_chunk_ids)
    logging.info(
        "总计 chunk=%s, 总计样本=%s, 待处理 chunk=%s",
        len(chunk_tasks),
        total_points,
        pending_count,
    )

    by_year_tasks: dict[int, list[ChunkTask]] = {}
    for task in chunk_tasks:
        by_year_tasks.setdefault(task.year, []).append(task)

    stats = {
        "completed": 0,
        "failed": 0,
        "skipped": 0,
    }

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

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            future_map = {
                executor.submit(_process_chunk, task): task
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

                _append_progress_row(
                    chunk_id=task.chunk_id,
                    year=task.year,
                    num_points=len(task.data),
                    status=status,
                    error_message=error_message,
                    output_file=output_file,
                )
                stats[status] += 1

    logging.info(
        "处理结束: completed=%s, failed=%s, skipped=%s",
        stats["completed"],
        stats["failed"],
        stats["skipped"],
    )


if __name__ == "__main__":
    _initialize_gee()
    main()
