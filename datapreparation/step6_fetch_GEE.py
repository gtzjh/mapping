# =================================================================================================
# 模块说明
# =================================================================================================
# 使用 Pydantic 校验运行配置，并使用 DuckDB 从 Parquet 输入中筛选 step6 所需点位。
#
# 流程概览：
#   1. 通过 Pydantic 校验输入路径、列名、年份列表、chunk 参数与 UTM 纬度范围。
#   2. 使用 DuckDB 只读取 id、year、经纬度列，并在读取阶段完成类型转换和筛选。
#   3. 在本模块内完成 year/UTM/纬度网格 chunk 构造与 GEE 采样任务调度。
#   4. 按 OUTPUT_SCHEMA 统一字段和类型后写出 Parquet，本模块记录 progress 供断点续传。
#
# 默认输入：
#   输入目录：data/GBIF_format/
#   输入文件：目录内 *.parquet，或 INPUT_PATH 指向的单个 parquet 文件
#
# 默认输出：
#   结果目录：data/GEE/
#   进度日志：data/.logs/step6_fetch_GSE_progress.csv
#
# 重要说明：
#   progress 以 chunk_id 为断点键；chunk_id 由 year、UTM 分区、纬度桶和组内切片序号组成。
# 
#   **通常不会影响已有进度的设置**：
#    - 在 YEAR_LIST 中追加新年份
#    - 调整 MAX_WORKERS、TILE_SCALE、BATCH_FLUSH_CHUNKS 
#    - 日志详细程度；
#    已有 completed chunk 会在输出 parquet 存在且 schema 匹配时跳过。
# 
#   **会导致已有进度失效或大量重跑的修改**：改变 INPUT_PATH/PARQUET_FILE_PATTERN 指向的数据内容、
#   CHUNK_SIZE、LAT_BIN_DEGREES、UTM_LATITUDE_MIN/UTM_LATITUDE_MAX、INDEX/YEAR/LATITUDE/LONGITUDE 列含义、
#   OUTPUT_SCHEMA、OUTPUT_DIR、PROGRESS_LOG_PATH，或删除/移动已写出的 parquet 文件。
# =================================================================================================

from __future__ import annotations

import csv
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock, Thread
from typing import Any

import duckdb
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from utils.GEE import (
    ColumnConfig,
    RunConfig,
    Step6BatchWriter,
    compute_utm_epsg,
    initialize_gee_client,
    parquet_schema_matches,
    prepare_dataframe_for_output_schema,
    process_chunk,
    validate_existing_parquet_schemas,
)

PROJECT_ROOT = SCRIPT_DIR.parent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


# =================================================================================================
# 用户可直接修改的运行参数
# =================================================================================================
# 输入数据位置。可指向单个 parquet 文件，或包含 parquet 文件的数据目录。
INPUT_PATH = PROJECT_ROOT / "data" / "GBIF_format"

# 当 INPUT_PATH 是目录时，DuckDB 使用该 glob 模式读取 parquet 文件。
PARQUET_FILE_PATTERN = "*.parquet"

# GSE 结果 parquet 输出目录。
OUTPUT_DIR = PROJECT_ROOT / "data" / "GEE"

# 断点续传与处理状态日志文件路径。
PROGRESS_LOG_PATH = PROJECT_ROOT / "data" / ".logs" / "step6_fetch_GSE_progress.csv"

# 输入表的列名映射。
INDEX_COLUMN = "id"
YEAR_COLUMN = "year"
LATITUDE_COLUMN = "decimalLatitude"
LONGITUDE_COLUMN = "decimalLongitude"

# 要处理的年份列表；DuckDB 会在读取阶段筛选，重复年份会在配置校验时报错。
YEAR_LIST = [2022, 2023]

# 每个 chunk 最多包含的点位数；过大可能增加单次 GEE 采样压力。
CHUNK_SIZE = 5000

# 后台累计多少个 chunk 结果后写出一个 parquet。
BATCH_FLUSH_CHUNKS = 100

# 并行线程数。
MAX_WORKERS = 3

# 传给 GEE sampleRegions 的 tileScale 参数。
TILE_SCALE = 4

# 按纬度分桶切 chunk 的步长（单位：度）。
LAT_BIN_DEGREES = 10.0

# UTM 投影适用的纬度范围；DuckDB 会在读取阶段筛选。
UTM_LATITUDE_MIN = -60.0
UTM_LATITUDE_MAX = 65.0

# GSE 输出字段与 parquet 类型；字段顺序即最终输出顺序。
OUTPUT_SCHEMA = {
    INDEX_COLUMN: "string",
    YEAR_COLUMN: "int16",
    LATITUDE_COLUMN: "float64",
    LONGITUDE_COLUMN: "float64",
    **{f"A{i:02d}": "float32" for i in range(64)},
    "EVI": "float32",
    "BAI": "float32",
    "LAND": "int16",
    "DEM": "float32",
    "SLOPE": "float32",
    "ASPECT": "float32",
}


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


def build_default_config() -> RunConfig:
    """基于模块顶部的全局变量构建运行配置。"""
    # 将模块级参数映射为统一的运行配置对象。
    return RunConfig(
        input_path=INPUT_PATH,
        parquet_file_pattern=PARQUET_FILE_PATTERN,
        output_dir=OUTPUT_DIR,
        progress_log_path=PROGRESS_LOG_PATH,
        columns=ColumnConfig(
            index_col=INDEX_COLUMN,
            year_col=YEAR_COLUMN,
            latitude_col=LATITUDE_COLUMN,
            longitude_col=LONGITUDE_COLUMN,
        ),
        output_schema=OUTPUT_SCHEMA,
        year_list=YEAR_LIST,
        chunk_size=CHUNK_SIZE,
        batch_flush_chunks=BATCH_FLUSH_CHUNKS,
        max_workers=MAX_WORKERS,
        tile_scale=TILE_SCALE,
        lat_bin_degrees=LAT_BIN_DEGREES,
        utm_latitude_min=UTM_LATITUDE_MIN,
        utm_latitude_max=UTM_LATITUDE_MAX,
    )


# =================================================================================================
# 初始化进度日志文件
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

PROGRESS_QUEUE: Queue[list[str | int]] = Queue()
PROGRESS_STOP_EVENT = Event()


def initialize_progress_log(progress_log_path: Path) -> None:
    """初始化 progress CSV 文件。"""
    # 确保日志目录存在。
    progress_log_path.parent.mkdir(parents=True, exist_ok=True)
    # 当文件不存在或为空时写入表头。
    if not progress_log_path.exists() or progress_log_path.stat().st_size == 0:
        pd.DataFrame(columns=PROGRESS_COLUMNS).to_csv(
            progress_log_path,
            index=False,
            encoding="utf-8",
        )


def _is_materialized_output(output_file: str, output_schema: dict[str, str]) -> bool:
    """判断 completed 记录对应的输出是否真实可用。"""
    # 过滤空输出与无数据标记。
    normalized_output = str(output_file).strip()
    if not normalized_output or normalized_output == "No data":
        return False

    # 统一为绝对路径后检查文件存在且非空。
    output_path = Path(normalized_output)
    if not output_path.is_absolute():
        output_path = (PROJECT_ROOT / output_path).resolve()
    return parquet_schema_matches(output_path, output_schema)


def load_progress(progress_log_path: Path, output_schema: dict[str, str]) -> set[str]:
    """从 progress CSV 读取可断点续传的已完成 chunk。"""
    # 空日志直接返回无已完成记录。
    if not progress_log_path.exists() or progress_log_path.stat().st_size == 0:
        return set()

    # 读取进度日志，异常时按无进度处理。
    try:
        progress_df = pd.read_csv(progress_log_path, encoding="utf-8")
    except Exception as exc:
        logging.warning("读取 progress 失败，将按无进度处理: %s", exc)
        return set()

    # 校验关键列是否存在。
    if not {"chunk_id", "status"}.issubset(progress_df.columns):
        logging.warning("progress 列结构异常，将按无进度处理")
        return set()

    # 仅保留每个 chunk 的最新状态记录。
    progress_df = progress_df.dropna(subset=["chunk_id"]).copy()
    progress_df["chunk_id"] = progress_df["chunk_id"].astype(str)
    latest_rows = progress_df.groupby("chunk_id", sort=False).tail(1)

    completed_ids: set[str] = set()
    missing_output_count = 0

    # 只将输出真实存在的 completed 记录纳入断点续传。
    for _, row in latest_rows.iterrows():
        if row["status"] != "completed":
            continue

        output_file = row.get("output_file", "")
        if _is_materialized_output(output_file, output_schema):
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


def progress_writer_worker(progress_log_path: Path) -> None:
    """单线程消费进度队列并串行写入 CSV。"""
    # 独占写入，避免多线程同时写 progress 文件。
    with open(progress_log_path, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        # 持续消费队列，直到收到停止信号且队列清空。
        while not PROGRESS_STOP_EVENT.is_set() or not PROGRESS_QUEUE.empty():
            try:
                row = PROGRESS_QUEUE.get(timeout=1.0)
            except Empty:
                continue
            try:
                # 每写一行立即刷盘，降低异常中断丢失风险。
                writer.writerow(row)
                file.flush()
            finally:
                PROGRESS_QUEUE.task_done()


def append_progress_row(
    chunk_id: str,
    year: int,
    num_points: int,
    status: str,
    error_message: str,
    output_file: str,
) -> None:
    """将 chunk progress 记录放入主流程 progress 写入队列。"""
    # 统一构造进度记录并追加 UTC 时间戳。
    row = [
        chunk_id,
        year,
        num_points,
        status,
        error_message,
        output_file,
        pd.Timestamp.now("UTC").isoformat(),
    ]
    PROGRESS_QUEUE.put(row)


# =================================================================================================
# DuckDB 输入读取与筛选
# =================================================================================================
def quote_sql_identifier(identifier: str) -> str:
    """为 DuckDB SQL 安全引用列名。"""
    if "\x00" in identifier:
        raise ValueError(f"SQL 标识符不能包含 NUL 字符: {identifier!r}")
    return f'"{identifier.replace(chr(34), chr(34) * 2)}"'


def build_duckdb_input_path(input_path: Path, parquet_file_pattern: str) -> str:
    """将输入路径转为 DuckDB read_parquet 可读取的文件路径或 glob。"""
    if input_path.is_dir():
        return str(input_path / parquet_file_pattern)
    return str(input_path)


def build_filtered_points_cte(config: RunConfig) -> tuple[str, list[Any]]:
    """构造 DuckDB 筛选点位的公共 CTE 和参数。"""
    # 解析列名并完成 SQL 标识符安全引用。
    columns = config.columns
    id_col = quote_sql_identifier(columns.index_col)
    year_col = quote_sql_identifier(columns.year_col)
    latitude_col = quote_sql_identifier(columns.latitude_col)
    longitude_col = quote_sql_identifier(columns.longitude_col)
    input_path = build_duckdb_input_path(config.input_path, config.parquet_file_pattern)

    # 在 DuckDB 中完成类型转换、年份筛选和纬度范围筛选。
    cte_sql = f"""
    WITH typed_points AS (
      SELECT
        NULLIF(TRIM(CAST({id_col} AS VARCHAR)), '') AS {id_col},
        TRY_CAST({year_col} AS DOUBLE) AS _year_numeric,
        TRY_CAST({latitude_col} AS DOUBLE) AS {latitude_col},
        TRY_CAST({longitude_col} AS DOUBLE) AS {longitude_col}
      FROM read_parquet(?)
    ),
    filtered_points AS (
      SELECT
        {id_col},
        CAST(_year_numeric AS INTEGER) AS {year_col},
        {latitude_col},
        {longitude_col}
      FROM typed_points
      WHERE {id_col} IS NOT NULL
        AND _year_numeric IS NOT NULL
        AND _year_numeric = ROUND(_year_numeric)
        AND CAST(_year_numeric AS INTEGER) IN (
          SELECT year_value FROM UNNEST(?::INTEGER[]) AS selected_years(year_value)
        )
        AND {latitude_col} BETWEEN ? AND ?
    )
    """
    # 参数顺序需与 SQL 占位符保持一致。
    params = [
        input_path,
        list(config.year_list),
        config.utm_latitude_min,
        config.utm_latitude_max,
    ]
    return cte_sql, params


def load_filtered_source_points(config: RunConfig) -> pd.DataFrame:
    """使用 DuckDB 读取并筛选 step6 所需点位列。"""
    # 组装 DuckDB 查询语句与参数。
    columns = config.columns
    id_col = quote_sql_identifier(columns.index_col)
    year_col = quote_sql_identifier(columns.year_col)
    latitude_col = quote_sql_identifier(columns.latitude_col)
    longitude_col = quote_sql_identifier(columns.longitude_col)
    cte_sql, params = build_filtered_points_cte(config)
    select_sql = f"""
    {cte_sql}
    SELECT {id_col}, {year_col}, {latitude_col}, {longitude_col}
    FROM filtered_points
    """

    # 执行查询并拉取为 DataFrame。
    con = duckdb.connect()
    try:
        filtered_df = con.execute(select_sql, params).fetchdf()
    finally:
        con.close()

    logging.info(
        "DuckDB 读取完成: rows=%s, columns=%s, years=%s",
        len(filtered_df),
        list(filtered_df.columns),
        list(config.year_list),
    )
    return filtered_df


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
    # 复制输入并补充纬度桶与 UTM 分区字段。
    chunk_tasks: list[ChunkTask] = []
    spatial_df = df.copy()
    spatial_df["_lat_bin"] = (spatial_df[latitude_col] // lat_bin_degrees).astype(int)
    spatial_df["_utm_epsg"] = compute_utm_epsg(
        spatial_df[latitude_col],
        spatial_df[longitude_col],
        utm_latitude_min=utm_latitude_min,
        utm_latitude_max=utm_latitude_max,
    ).astype(int)

    # 按 year/UTM/纬度桶分组并在组内稳定排序。
    for (year, utm_epsg, lat_bin), group_df in spatial_df.groupby(
        [year_col, "_utm_epsg", "_lat_bin"],
        sort=True,
    ):
        group_sorted = group_df.sort_values(id_col).reset_index(drop=True)
        lat_bin_value = int(lat_bin)
        lat_prefix = "n" if lat_bin_value >= 0 else "s"
        lat_tag = f"{lat_prefix}{abs(lat_bin_value):03d}"
        utm_tag = f"UTM{int(utm_epsg)}"
        # 按 chunk_size 切片并生成可追踪的 chunk_id。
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


def process_chunk_task(
    chunk_task: ChunkTask,
    *,
    columns: ColumnConfig,
    output_schema: dict[str, str],
    tile_scale: int,
) -> ChunkResult:
    # 调用 GEE 对当前 chunk 执行采样。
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
    # 准备与采样结果对齐的基础元数据列。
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

    # 保留采样出的特征列并排除已存在基础字段。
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
    # 按唯一索引拼接元数据和采样结果。
    result_df = metadata_df.merge(
        sampled_df,
        how="left",
        on=columns.index_col,
        validate="one_to_one",
        suffixes=("", "_dup"),
    )
    # 删除 merge 过程中产生的重复字段后缀列。
    duplicate_columns = [
        column for column in result_df.columns if column.endswith("_dup")
    ]
    if duplicate_columns:
        result_df = result_df.drop(columns=duplicate_columns)

    # 校验结果行数并整理最终列顺序。
    if len(result_df) != len(chunk_task.data):
        raise ValueError("按索引键拼接 chunk 元数据与采样结果后的行数不一致")
    result_df = result_df[
        [
            columns.index_col,
            columns.year_col,
            columns.latitude_col,
            columns.longitude_col,
            *feature_columns,
        ]
    ].copy()
    result_df = prepare_dataframe_for_output_schema(result_df, output_schema)

    return ChunkResult(
        chunk_id=chunk_task.chunk_id,
        year=chunk_task.year,
        num_points=len(chunk_task.data),
        result_df=result_df,
        status="completed",
        error_message="",
    )


# =================================================================================================
# 主流程
# =================================================================================================
def main(config: RunConfig | None = None) -> None:
    """主流程：按年构图并并行提取 chunk。"""
    # 解析配置：默认读取模块参数，或校验外部传入配置。
    if config is None:
        config = build_default_config()
    else:
        config = RunConfig.model_validate(config)

    columns = config.columns

    # 初始化输出目录、进度日志与批量写出器。
    initialize_progress_log(config.progress_log_path)
    batch_writer = Step6BatchWriter(
        output_dir=config.output_dir,
        output_schema=config.output_schema,
        batch_flush_chunks=config.batch_flush_chunks,
        progress_callback=append_progress_row,
    )
    batch_writer.initialize_output_dir()
    validate_existing_parquet_schemas(config.output_dir, config.output_schema)

    # 读取并筛选待处理点位，再构造 chunk 任务。
    filtered_df = load_filtered_source_points(config)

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

    # 加载历史进度，用于断点续传跳过已完成 chunk。
    completed_chunk_ids = load_progress(config.progress_log_path, config.output_schema)

    logging.info(
        "总计 chunk=%s, 总计样本=%s, 待处理 chunk=%s",
        len(chunk_tasks),
        sum(len(t.data) for t in chunk_tasks),
        sum(1 for t in chunk_tasks if t.chunk_id not in completed_chunk_ids),
    )

    by_year_tasks: dict[int, list[Any]] = {}
    for task in chunk_tasks:
        by_year_tasks.setdefault(task.year, []).append(task)

    # 初始化运行统计与并发写日志线程。
    stats = {
        "completed": 0,
        "failed": 0,
        "resumed": 0,
    }
    stats_lock = Lock()

    PROGRESS_STOP_EVENT.clear()
    progress_thread = Thread(
        target=progress_writer_worker,
        args=(config.progress_log_path,),
        name="step6-progress-writer",
    )
    writer_started = False
    progress_thread.start()
    try:
        # 启动批量写出后台线程。
        batch_writer.start(stats, stats_lock)
        writer_started = True
    except Exception:
        # 启动失败时先回收队列和线程，避免悬挂。
        PROGRESS_QUEUE.join()
        PROGRESS_STOP_EVENT.set()
        progress_thread.join()
        raise

    try:
        # 逐年处理，避免不同年份任务混杂。
        for year in sorted(by_year_tasks):
            yearly_tasks = by_year_tasks[year]
            pending_tasks = [
                task for task in yearly_tasks if task.chunk_id not in completed_chunk_ids
            ]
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

            # 同一年内并发处理 chunk，主线程汇总结果与异常。
            with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
                future_map = {
                    executor.submit(
                        process_chunk_task,
                        task,
                        columns=columns,
                        output_schema=config.output_schema,
                        tile_scale=config.tile_scale,
                    ): task
                    for task in pending_tasks
                }
                for future in as_completed(future_map):
                    task = future_map[future]
                    try:
                        chunk_result = future.result()
                        batch_writer.submit_result(chunk_result)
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
                            task.chunk_id,
                            task.year,
                            len(task.data),
                            "failed",
                            error_message,
                            "",
                        )
                        with stats_lock:
                            stats["failed"] += 1
    finally:
        # 无论成功失败都按顺序关闭写出器与日志线程。
        if writer_started:
            batch_writer.close()
        PROGRESS_QUEUE.join()
        PROGRESS_STOP_EVENT.set()
        progress_thread.join()

    logging.info(
        "处理结束: completed=%s, failed=%s, resumed=%s",
        stats["completed"],
        stats["failed"],
        stats["resumed"],
    )


if __name__ == "__main__":
    initialize_gee_client()
    main()
