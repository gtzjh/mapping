# =================================================================================================
# 模块说明
# =================================================================================================
# 按年份与空间分块提取点位的年度 GSE 遥感特征，并支持断点续传与批量落盘。
#
# 流程概览：
#   1. 读取清洗后的点位数据，校验记录 id、年份和经纬度。
#   2. 按 year、UTM 分区和纬度网格切分为 chunk。
#   3. 调用 GEE 采样流程逐块提取 GSE 及相关遥感变量。
#   4. 将结果批量写出为 Parquet，并记录 progress 供断点续传。
#
# 默认输出：
#   结果目录：data/GSE/
#   进度日志：data/.logs/step6_fetch_GSE_progress.csv

# =================================================================================================
# 用户可直接修改的运行参数
# =================================================================================================
# 断点续传注意：
# 当前脚本仅依据 chunk_id 和 progress 中记录的输出文件是否存在，
# 判断是否跳过已完成 chunk。
#
# 因此，一旦已经开始产出 progress / parquet，下面这些“影响 chunk 身份
# 或输入集合”的参数就不要在复用同一 PROGRESS_LOG_PATH 时再修改，否则
# 可能导致断点续传静默错跳过或整批重跑：
#   INPUT_PATH
#   INDEX_COLUMN / YEAR_COLUMN / LATITUDE_COLUMN / LONGITUDE_COLUMN
#   VALID_YEAR_MIN / VALID_YEAR_MAX
#   CHUNK_SIZE
#   LAT_BIN_DEGREES
#   UTM_LATITUDE_MIN / UTM_LATITUDE_MAX
#
# 若必须修改上述参数，请同时更换 PROGRESS_LOG_PATH；
# 为避免新旧结果混用，也建议更换 OUTPUT_DIR。
#
# 下面这些参数不参与 chunk_id 生成，续跑时可按需调整：
#   BATCH_FLUSH_CHUNKS / MAX_WORKERS / TILE_SCALE
#
# 如果重试，需要删除
# - data/.logs/step6_fetch_GSE_progress.csv
# - data/GSE/ 目录


import csv
import hashlib
import logging
from queue import Empty, Queue
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock, Thread

import pandas as pd

from utils.GEE import initialize_gee_client
from step6_sub_process_chunk import process_chunk

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# 输入数据位置。可指向单个 parquet 文件，或包含 parquet 文件的数据目录。
INPUT_PATH = PROJECT_ROOT / "data" / "GBIF_format"

# GSE 结果 parquet 输出目录。
OUTPUT_DIR = PROJECT_ROOT / "data" / "GSE"

# 断点续传与处理状态日志文件路径。
PROGRESS_LOG_PATH = PROJECT_ROOT / "data" / ".logs" / "step6_fetch_GSE_progress.csv"

# 输入表的列名映射。
INDEX_COLUMN = "id"
YEAR_COLUMN = "year"
LATITUDE_COLUMN = "decimalLatitude"
LONGITUDE_COLUMN = "decimalLongitude"

# 合法年份范围；超出范围的记录会在运行前被过滤。
VALID_YEAR_MIN = 2023
VALID_YEAR_MAX = 2024

# 每个 chunk 最多包含的点位数；过大可能增加单次 GEE 采样压力。
CHUNK_SIZE = 5000

# 后台累计多少个 chunk 结果后写出一个 parquet。
BATCH_FLUSH_CHUNKS = 100

# 并行线程数
MAX_WORKERS = 10

# 传给 GEE sampleRegions 的 tileScale 参数。
TILE_SCALE = 2

# 按纬度分桶切 chunk 的步长（单位：度）。
LAT_BIN_DEGREES = 10.0

# UTM 投影适用的纬度范围；超出范围的记录会被过滤。
UTM_LATITUDE_MIN = -60.0  # 南纬60度
UTM_LATITUDE_MAX = 65.0   # 北纬65度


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


@dataclass(frozen=True)
class ChunkResult:
    """描述单个 chunk 的处理结果。"""
    chunk_id: str
    year: int
    num_points: int
    result_df: pd.DataFrame | None
    status: str
    error_message: str


@dataclass(frozen=True)
class ColumnConfig:
    """输入表使用的列名配置。"""
    index_col: str
    year_col: str
    latitude_col: str
    longitude_col: str


@dataclass(frozen=True)
class RunConfig:
    """step6 运行时配置。"""
    input_path: Path
    output_dir: Path
    progress_log_path: Path
    columns: ColumnConfig
    valid_year_min: int
    valid_year_max: int
    chunk_size: int
    batch_flush_chunks: int
    max_workers: int
    tile_scale: int
    lat_bin_degrees: float
    utm_latitude_min: float
    utm_latitude_max: float


def build_default_config() -> RunConfig:
    """基于模块顶部的全局变量构建运行配置。"""
    return RunConfig(
        input_path=INPUT_PATH,
        output_dir=OUTPUT_DIR,
        progress_log_path=PROGRESS_LOG_PATH,
        columns=ColumnConfig(
            index_col=INDEX_COLUMN,
            year_col=YEAR_COLUMN,
            latitude_col=LATITUDE_COLUMN,
            longitude_col=LONGITUDE_COLUMN,
        ),
        valid_year_min=VALID_YEAR_MIN,
        valid_year_max=VALID_YEAR_MAX,
        chunk_size=CHUNK_SIZE,
        batch_flush_chunks=BATCH_FLUSH_CHUNKS,
        max_workers=MAX_WORKERS,
        tile_scale=TILE_SCALE,
        lat_bin_degrees=LAT_BIN_DEGREES,
        utm_latitude_min=UTM_LATITUDE_MIN,
        utm_latitude_max=UTM_LATITUDE_MAX,
    )


def validate_run_config(config: RunConfig) -> None:
    """校验运行配置的基本合法性。"""
    assert config.input_path.exists(), f"输入路径不存在: {config.input_path}"
    assert not config.input_path.is_dir() or any(config.input_path.iterdir()), (
        f"输入目录为空: {config.input_path}"
    )
    assert config.valid_year_min <= config.valid_year_max, (
        "valid_year_min 不能大于 valid_year_max: "
        f"{config.valid_year_min} > {config.valid_year_max}"
    )

    for field_name in (
        "chunk_size",
        "batch_flush_chunks",
        "max_workers",
        "tile_scale",
        "lat_bin_degrees",
    ):
        value = getattr(config, field_name)
        assert value > 0, f"{field_name} 必须大于 0: {value}"

    assert config.utm_latitude_min < config.utm_latitude_max, (
        "utm_latitude_min 必须小于 utm_latitude_max: "
        f"{config.utm_latitude_min} >= {config.utm_latitude_max}"
    )
    assert -90.0 <= config.utm_latitude_min and config.utm_latitude_max <= 90.0, (
        "UTM 纬度范围必须落在 [-90, 90] 内: "
        f"[{config.utm_latitude_min}, {config.utm_latitude_max}]"
    )

    configured_columns = (
        config.columns.index_col,
        config.columns.year_col,
        config.columns.latitude_col,
        config.columns.longitude_col,
    )
    assert all(str(column).strip() for column in configured_columns), (
        "列名配置不能为空字符串"
    )
    assert len(set(configured_columns)) == len(configured_columns), (
        "index/year/latitude/longitude 列名必须互不相同: "
        f"{configured_columns}"
    )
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
def initialize_paths(*, output_dir: Path, progress_log_path: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_log_path.parent.mkdir(parents=True, exist_ok=True)
    if not progress_log_path.exists() or progress_log_path.stat().st_size == 0:
        pd.DataFrame(columns=PROGRESS_COLUMNS).to_csv(
            progress_log_path,
            index=False,
            encoding="utf-8",
        )
# =================================================================================================


# =================================================================================================
# 读取 progress，返回已完成 chunk_id 集合
# =================================================================================================
def _is_materialized_output(output_file: str) -> bool:
    """判断 completed 记录对应的输出是否真实可用。"""
    normalized_output = str(output_file).strip()
    if not normalized_output:
        return False
    if normalized_output == "No data":
        return False

    output_path = Path(normalized_output)
    if not output_path.is_absolute():
        output_path = (PROJECT_ROOT / output_path).resolve()
    return output_path.exists() and output_path.stat().st_size > 0


def load_progress(progress_log_path: Path) -> set[str]:
    if not progress_log_path.exists() or progress_log_path.stat().st_size == 0:
        return set()

    try:
        progress_df = pd.read_csv(progress_log_path, encoding="utf-8")
    except Exception as exc:
        logging.warning("读取 progress 失败，将按无进度处理: %s", exc)
        return set()

    if not {"chunk_id", "status"}.issubset(progress_df.columns):
        logging.warning("progress 列结构异常，将按无进度处理")
        return set()

    progress_df = progress_df.dropna(subset=["chunk_id"]).copy()
    progress_df["chunk_id"] = progress_df["chunk_id"].astype(str)
    latest_rows = progress_df.groupby("chunk_id", sort=False).tail(1)

    completed_ids: set[str] = set()
    missing_output_count = 0

    for _, row in latest_rows.iterrows():
        if row["status"] != "completed":
            continue

        output_file = row.get("output_file", "")
        if _is_materialized_output(output_file):
            completed_ids.add(row["chunk_id"])
        else:
            missing_output_count += 1

    if missing_output_count > 0:
        logging.warning(
            "progress 中有 %s 个 chunk 标记为 completed，但输出文件缺失，将重新处理",
            missing_output_count,
        )
    logging.info("已记录完成 chunk 数: %s", len(completed_ids))
    return completed_ids
# =================================================================================================


# =================================================================================================
# 执行 year/经纬度校验，并支持自定义列名
# =================================================================================================
def _normalize_and_validate_index_column(
    index_series: pd.Series,
    *,
    column_name: str,
) -> pd.Series:
    """将索引列规范为字符串，并校验其非空且全局唯一。"""
    normalized_index = index_series.astype("string").str.strip()
    missing_mask = normalized_index.isna() | normalized_index.eq("")
    missing_count = int(missing_mask.sum())
    assert not missing_mask.any(), (
        f"索引列 {column_name!r} 存在 {missing_count} 个缺失或空白值"
    )

    duplicate_values = normalized_index[
        normalized_index.duplicated(keep=False)
    ].drop_duplicates()
    duplicate_preview = ", ".join(repr(value) for value in duplicate_values.iloc[:5])
    assert duplicate_values.empty, (
        f"索引列 {column_name!r} 不是唯一键，存在重复值: {duplicate_preview}"
    )
    return normalized_index


def _normalize_year_series(year_series: pd.Series, *, column_name: str) -> pd.Series:
    """将年份列规范为整数年，非整数或非法值记为缺失。"""
    numeric_year = pd.to_numeric(year_series, errors="coerce")
    integer_like_mask = numeric_year.notna() & numeric_year.eq(numeric_year.round())
    normalized_year = numeric_year.where(integer_like_mask)
    return normalized_year


def validate(
    df: pd.DataFrame,
    *,
    id_col: str,
    year_col: str,
    latitude_col: str,
    longitude_col: str,
    valid_year_min: int,
    valid_year_max: int,
    utm_latitude_min: float,
    utm_latitude_max: float,
) -> pd.DataFrame:
    required_columns = {
        id_col,
        year_col,
        latitude_col,
        longitude_col,
    }
    missing_columns = required_columns - set(df.columns)
    assert not missing_columns, f"输入文件缺少必需列: {sorted(missing_columns)}"

    result = df[[id_col, year_col, latitude_col, longitude_col]].copy()
    result[id_col] = _normalize_and_validate_index_column(
        result[id_col],
        column_name=id_col,
    )
    result[year_col] = _normalize_year_series(result[year_col], column_name=year_col)

    for col in (latitude_col, longitude_col):
        result[col] = pd.to_numeric(result[col], errors="coerce")

    before_count = len(result)
    result = result.dropna().copy()

    valid_mask = (
        result[year_col].between(valid_year_min, valid_year_max)
        & result[latitude_col].between(utm_latitude_min, utm_latitude_max)
        & result[longitude_col].between(-180, 180)
    )
    result = result.loc[valid_mask]
    result[year_col] = result[year_col].astype(int)
    dropped_count = before_count - len(result)
    if dropped_count > 0:
        logging.warning(
            "因年份非法、经纬度非法、超出 UTM 适用纬度范围或缺失被剔除记录数: %s",
            dropped_count,
        )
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
    chunk_size: int,
    lat_bin_degrees: float,
    utm_latitude_min: float,
    utm_latitude_max: float,
) -> list[ChunkTask]:
    chunk_tasks: list[ChunkTask] = []
    spatial_df = df.copy()
    spatial_df["_lat_bin"] = (
        spatial_df[latitude_col] // lat_bin_degrees
    ).astype(int)
    spatial_df["_utm_epsg"] = _compute_utm_epsg(
        spatial_df[latitude_col],
        spatial_df[longitude_col],
        utm_latitude_min=utm_latitude_min,
        utm_latitude_max=utm_latitude_max,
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
        for start in range(0, len(group_sorted), chunk_size):
            part_index = start // chunk_size + 1
            chunk_id = f"{int(year)}_{utm_tag}_{lat_tag}_{part_index:04d}"
            chunk_tasks.append(
                ChunkTask(
                    chunk_id=chunk_id,
                    year=int(year),
                    utm_epsg=int(utm_epsg),
                    data=group_sorted.iloc[start : start + chunk_size]
                    .drop(columns=[year_col, "_lat_bin", "_utm_epsg"])
                    .copy(),
                )
            )
    return chunk_tasks


def _compute_utm_epsg(
    latitude: float | pd.Series,
    longitude: float | pd.Series,
    *,
    utm_latitude_min: float,
    utm_latitude_max: float,
) -> int | pd.Series:
    """根据经纬度计算 UTM EPSG 编码。"""
    if isinstance(latitude, pd.Series) and isinstance(longitude, pd.Series):
        invalid_mask = ~latitude.between(utm_latitude_min, utm_latitude_max)
        invalid_count = int(invalid_mask.sum())
        assert not invalid_mask.any(), (
            f"存在 {invalid_count} 条记录超出 UTM 适用纬度范围 "
            f"[{utm_latitude_min}, {utm_latitude_max}]"
        )
        zone = (((longitude + 180.0) // 6.0) + 1).astype(int).clip(lower=1, upper=60)
        northern_epsg = zone + 32600
        southern_epsg = zone + 32700
        return northern_epsg.where(latitude >= 0, southern_epsg).astype(int)

    latitude_value = float(latitude)
    assert utm_latitude_min <= latitude_value <= utm_latitude_max, (
        f"纬度 {latitude_value} 超出 UTM 适用范围 "
        f"[{utm_latitude_min}, {utm_latitude_max}]"
    )
    zone = int((float(longitude) + 180.0) // 6.0) + 1
    zone = max(1, min(60, zone))
    return 32600 + zone if latitude_value >= 0 else 32700 + zone
# =================================================================================================


# =================================================================================================
# 处理单个 chunk 并返回结果对象
# =================================================================================================
def process_chunk_task(
    chunk_task: ChunkTask,
    *,
    columns: ColumnConfig,
    tile_scale: int,
) -> ChunkResult:
    sampled_df = process_chunk(
        chunk_task.data,
        id_col=columns.index_col,
        year_col=columns.year_col,
        longitude_col=columns.longitude_col,
        latitude_col=columns.latitude_col,
        year=chunk_task.year,
        utm_epsg=chunk_task.utm_epsg,
        tile_scale=tile_scale,
    )
    metadata_df = chunk_task.data[
        [
            columns.index_col,
            columns.latitude_col,
            columns.longitude_col,
        ]
    ].copy()
    metadata_df[columns.year_col] = chunk_task.year
    metadata_df = metadata_df[
        [
            columns.index_col,
            columns.year_col,
            columns.latitude_col,
            columns.longitude_col,
        ]
    ]

    feature_columns = [
        column
        for column in sampled_df.columns
        if column not in {
            columns.index_col,
            columns.year_col,
            columns.latitude_col,
            columns.longitude_col,
        }
    ]
    result_df = metadata_df.merge(
        sampled_df,
        how="left",
        on=columns.index_col,
        validate="one_to_one",
        suffixes=("", "_dup"),
    )
    duplicate_columns = [
        column for column in result_df.columns if column.endswith("_dup")
    ]
    if duplicate_columns:
        result_df = result_df.drop(columns=duplicate_columns)

    if len(result_df) != len(chunk_task.data):
        raise ValueError(
            "按索引键拼接 chunk 元数据与采样结果后的行数不一致"
        )
    result_df = result_df[
        [
            columns.index_col,
            columns.year_col,
            columns.latitude_col,
            columns.longitude_col,
            *feature_columns,
        ]
    ].copy()

    return ChunkResult(
        chunk_id=chunk_task.chunk_id,
        year=chunk_task.year,
        num_points=len(chunk_task.data),
        result_df=result_df,
        status="completed",
        error_message="",
    )
# =================================================================================================


# =================================================================================================
# 将单条 chunk 结果追加写入 progress
# =================================================================================================
PROGRESS_QUEUE: Queue[list[str | int]] = Queue()
PROGRESS_STOP_EVENT = Event()
RESULT_QUEUE: Queue[ChunkResult] = Queue()
WRITER_STOP_EVENT = Event()


def progress_writer_worker(progress_log_path: Path) -> None:
    """单线程消费进度队列并串行写入 CSV。"""
    with open(progress_log_path, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        while not PROGRESS_STOP_EVENT.is_set() or not PROGRESS_QUEUE.empty():
            try:
                row = PROGRESS_QUEUE.get(timeout=1.0)
            except Empty:
                continue
            try:
                writer.writerow(row)
                file.flush()
            finally:
                PROGRESS_QUEUE.task_done()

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
    PROGRESS_QUEUE.put(row)


def compute_dataframe_sha1(df: pd.DataFrame) -> str:
    """基于 DataFrame 当前内容计算稳定的 SHA1。"""
    hasher = hashlib.sha1()
    hasher.update(f"rows={len(df)};cols={len(df.columns)}".encode("utf-8"))
    hasher.update(b"\x00")

    for column_name, dtype in zip(df.columns, df.dtypes.astype(str), strict=False):
        hasher.update(str(column_name).encode("utf-8"))
        hasher.update(b"\x1f")
        hasher.update(str(dtype).encode("utf-8"))
        hasher.update(b"\x1e")

    row_hashes = pd.util.hash_pandas_object(df, index=False, categorize=False)
    hasher.update(row_hashes.to_numpy(dtype="uint64", copy=False).tobytes())
    return hasher.hexdigest()


def build_output_file_path(output_dir: Path, df: pd.DataFrame) -> Path:
    """为即将写出的 DataFrame 构造基于内容哈希的 parquet 路径。"""
    return output_dir / f"{compute_dataframe_sha1(df)}.parquet"


def batch_writer_worker(
    stats: dict[str, int],
    stats_lock: Lock,
    *,
    output_dir: Path,
    batch_flush_chunks: int,
) -> None:
    """消费结果队列，并在累计到固定 chunk 数后批量写入 parquet。"""
    buffered_chunks: list[ChunkResult] = []
    buffered_frames: list[pd.DataFrame] = []
    buffered_rows = 0

    def flush_buffer() -> None:
        nonlocal buffered_rows, buffered_chunks, buffered_frames
        if not buffered_chunks:
            return

        output_file_path = output_dir / "uncomputed.parquet"
        try:
            batch_df = pd.concat(buffered_frames, ignore_index=True)
            output_file_path = build_output_file_path(output_dir, batch_df)
            if not output_file_path.exists() or output_file_path.stat().st_size == 0:
                batch_df.to_parquet(output_file_path, index=False)
                logging.info(
                    "flush 成功: file=%s, chunk=%s, rows=%s",
                    output_file_path.name,
                    len(buffered_chunks),
                    buffered_rows,
                )
            else:
                logging.info(
                    "flush 复用已存在文件: file=%s, chunk=%s, rows=%s",
                    output_file_path.name,
                    len(buffered_chunks),
                    buffered_rows,
                )
            output_file = str(output_file_path)
            for chunk_result in buffered_chunks:
                append_progress_row(
                    chunk_id=chunk_result.chunk_id,
                    year=chunk_result.year,
                    num_points=chunk_result.num_points,
                    status="completed",
                    error_message="",
                    output_file=output_file,
                )
            with stats_lock:
                stats["completed"] += len(buffered_chunks)
        except Exception as exc:
            error_message = f"{type(exc).__name__}: {exc}"
            logging.warning(
                "flush 失败: file=%s, chunk=%s, rows=%s, error=%s",
                output_file_path.name,
                len(buffered_chunks),
                buffered_rows,
                error_message,
            )
            for chunk_result in buffered_chunks:
                append_progress_row(
                    chunk_id=chunk_result.chunk_id,
                    year=chunk_result.year,
                    num_points=chunk_result.num_points,
                    status="failed",
                    error_message=error_message,
                    output_file="",
                )
            with stats_lock:
                stats["failed"] += len(buffered_chunks)
        finally:
            buffered_chunks = []
            buffered_frames = []
            buffered_rows = 0

    while not WRITER_STOP_EVENT.is_set() or not RESULT_QUEUE.empty():
        try:
            chunk_result = RESULT_QUEUE.get(timeout=1.0)
        except Empty:
            continue
        try:
            if chunk_result.result_df is None:
                error_message = (
                    chunk_result.error_message
                    or "Chunk result is empty; expected a complete sampled dataframe"
                )
                append_progress_row(
                    chunk_id=chunk_result.chunk_id,
                    year=chunk_result.year,
                    num_points=chunk_result.num_points,
                    status="failed",
                    error_message=error_message,
                    output_file="",
                )
                with stats_lock:
                    stats["failed"] += 1
                logging.warning(
                    "chunk=%s 返回空结果，按失败处理，错误=%s",
                    chunk_result.chunk_id,
                    error_message,
                )
                continue

            buffered_chunks.append(chunk_result)
            buffered_frames.append(chunk_result.result_df)
            buffered_rows += len(chunk_result.result_df)
            if len(buffered_chunks) >= batch_flush_chunks:
                flush_buffer()
        finally:
            RESULT_QUEUE.task_done()

    flush_buffer()
# =================================================================================================


def main(config: RunConfig | None = None) -> None:
    """主流程：按年构图并并行提取 chunk。"""
    if config is None:
        config = build_default_config()

    validate_run_config(config)
    columns = config.columns

    # 准备目录
    initialize_paths(
        output_dir=config.output_dir,
        progress_log_path=config.progress_log_path,
    )

    # 读取全部 parquet 文件并合并
    source_df = pd.read_parquet(config.input_path)

    # 校验并过滤数据
    filtered_df = validate(
        source_df,
        id_col=columns.index_col,
        year_col=columns.year_col,
        latitude_col=columns.latitude_col,
        longitude_col=columns.longitude_col,
        valid_year_min=config.valid_year_min,
        valid_year_max=config.valid_year_max,
        utm_latitude_min=config.utm_latitude_min,
        utm_latitude_max=config.utm_latitude_max,
    )

    # 切分为按 chunk 的任务列表
    chunk_tasks = build_chunk_tasks(
        filtered_df,
        id_col=columns.index_col,
        year_col=columns.year_col,
        latitude_col=columns.latitude_col,
        longitude_col=columns.longitude_col,
        chunk_size=config.chunk_size,
        lat_bin_degrees=config.lat_bin_degrees,
        utm_latitude_min=config.utm_latitude_min,
        utm_latitude_max=config.utm_latitude_max,
    )
    if not chunk_tasks:
        logging.info("无可处理 chunk，程序结束")
        return
    
    # 读取已完成的 chunk（断点续传）
    completed_chunk_ids = load_progress(config.progress_log_path)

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
        "resumed": 0,
    }
    stats_lock = Lock()

    # 启动后台写线程：一个负责进度日志，一个负责批量写 parquet。
    PROGRESS_STOP_EVENT.clear()
    WRITER_STOP_EVENT.clear()
    writer_thread = Thread(
        target=progress_writer_worker,
        args=(config.progress_log_path,),
        name="step6-progress-writer",
    )
    batch_writer_thread = Thread(
        target=batch_writer_worker,
        args=(stats, stats_lock),
        kwargs={
            "output_dir": config.output_dir,
            "batch_flush_chunks": config.batch_flush_chunks,
        },
        name="step6-batch-writer",
    )
    writer_thread.start()
    batch_writer_thread.start()

    try:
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

            # '''
            # 同一年内多 chunk 并行采样
            with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
                future_map = {
                    executor.submit(
                        process_chunk_task,
                        task,
                        columns=columns,
                        tile_scale=config.tile_scale,
                    ): task
                    for task in pending_tasks
                }
                for future in as_completed(future_map):
                    task = future_map[future]
                    try:
                        chunk_result = future.result()
                        RESULT_QUEUE.put(chunk_result)
                        output_file = (
                            "Pending batch write"
                            if chunk_result.result_df is not None
                            else "No data"
                        )
                        logging.info(
                            "chunk=%s 完成，样本数=%s，输出=%s",
                            task.chunk_id,
                            len(task.data),
                            output_file,
                        )
                    except Exception as exc:
                        error_message = f"{type(exc).__name__}: {exc}"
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
                            status="failed",
                            error_message=error_message,
                            output_file="",
                        )
                        with stats_lock:
                            stats["failed"] += 1
            # '''
            '''
            # 同一年内多 chunk 串行采样
            for task in pending_tasks:
                try:
                    chunk_result = process_chunk_task(
                        task,
                        columns=columns,
                        tile_scale=config.tile_scale,
                    )
                    RESULT_QUEUE.put(chunk_result)
                    output_file = (
                        "Pending batch write"
                        if chunk_result.result_df is not None
                        else "No data"
                    )
                    logging.info(
                        "chunk=%s 完成，样本数=%s，输出=%s",
                        task.chunk_id,
                        len(task.data),
                        output_file,
                    )
                except Exception as exc:
                    error_message = f"{type(exc).__name__}: {exc}"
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
                        status="failed",
                        error_message=error_message,
                        output_file="",
                    )
                    with stats_lock:
                        stats["failed"] += 1
            '''
    finally:
        # 等待任务队列清空后再逐步停止并回收写线程，确保所有结果与进度都已落盘。
        RESULT_QUEUE.join()
        WRITER_STOP_EVENT.set()
        batch_writer_thread.join()
        PROGRESS_QUEUE.join()
        PROGRESS_STOP_EVENT.set()
        writer_thread.join()

    # 最终统计
    logging.info(
        "处理结束: completed=%s, failed=%s, resumed=%s",
        stats["completed"],
        stats["failed"],
        stats["resumed"],
    )


if __name__ == "__main__":
    initialize_gee_client()
    main()
