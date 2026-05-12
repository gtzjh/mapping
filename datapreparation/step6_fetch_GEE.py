# 用途：
#   作为 Step6 的主入口脚本，集中放置用户可修改常量、配置构建和调度启动逻辑。
# 流程：
#   1. 读取本文件顶部的输入路径、年份、source、并发与 GEE 相关常量。
#   2. 通过 build_config() 组装并校验 RunConfig，同时生成 partition_version。
#   3. main() 调用单线程 scheduler，执行提交、轮询、失败重试与断点续传。
# 参考文档：
#   1. step6_new.md 中的配置参数表与模块边界设计
#   2. AGENTS.md 中 datapreparation 模块的中文说明块和常量组织规则
# 输入目录与命名：
#   1. data/GBIF_format/*.parquet
# 输出目录与命名：
#   1. data/.logs/step6.log
#   2. data/.logs/step6_progress.csv
#   3. Google Drive 中 DRIVE_FOLDER/<chunk_id>_r<retry>.csv
# 用户可配置参数：
#   1. INPUT_PATH、PARQUET_FILE_PATTERN、YEAR_LIST、SOURCE_NAMES
#   2. BATCH_SIZE、MAX_CONCURRENT_TASKS、POLL_INTERVAL_SECONDS、SUBMIT_SLEEP_SECONDS、RETRY_BUDGET
#   3. TILE_SIZE_DEGREES、UTM_LATITUDE_MIN、UTM_LATITUDE_MAX、SAMPLE_SCALE、TILE_SCALE、MAX_PIXELS_PER_REGION
#   4. DRIVE_FOLDER、EXPORT_PRIORITY、GEE_PROJECT、GEE_PROXY、STEP6_LOG_PATH、PROGRESS_LOG_PATH
# 重要说明：
#   1. 不使用命令行参数；所有可调项都在本文件顶部常量中维护。
#   2. 本文件集中配置 Step6 终端/文件日志；子模块只通过 logging.getLogger(__name__) 发日志。
#   3. 本文件不承载业务调度细节，只负责构建配置并启动 scheduler。

from __future__ import annotations

import logging
from pathlib import Path

try:
    from .utils.gee.config import ColumnConfig, RunConfig
    from .utils.gee.scheduler import run_scheduler
except ImportError:  # pragma: no cover - script execution path
    from utils.gee.config import ColumnConfig, RunConfig  # type: ignore[import-not-found,no-redef]
    from utils.gee.scheduler import run_scheduler  # type: ignore[import-not-found,no-redef]

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # 项目根目录；用于拼接 Step6 默认输入输出路径。
LOGGER = logging.getLogger("step6")
STEP6_LOGGER_PREFIXES = ("step6", "utils.gee", "datapreparation.utils.gee")
STEP6_LOG_FORMAT = "ts={asctime} level={levelname} logger={name} {message}"
STEP6_LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# =================================================================================================
# 用户需要关心的配置
# =================================================================================================
INPUT_PATH = PROJECT_ROOT / "data" / "GBIF_format"  # Step6 输入 parquet 目录，默认读取目录内所有匹配文件。
PARQUET_FILE_PATTERN = "*.parquet"  # 当 INPUT_PATH 是目录时使用的 parquet glob。
INDEX_COLUMN = "id"  # 输入唯一键列名。
YEAR_COLUMN = "year"  # 输入年份列名。
LATITUDE_COLUMN = "decimalLatitude"  # 输入纬度列名。
LONGITUDE_COLUMN = "decimalLongitude"  # 输入经度列名。
YEAR_LIST = [2022, 2023]  # 本次要处理的年份列表。
SOURCE_NAMES = ["GSE", "LandsatEVI", "LandsatBAI", "DynamicWorld", "DEM"]  # 要提交的 source 名称。
BATCH_SIZE = 5000  # 每个 chunk 最多包含的点数。
MAX_CONCURRENT_TASKS = 2  # 本地调度允许同时处于 SUBMITTED/RUNNING 的 chunk 数。
POLL_INTERVAL_SECONDS = 60  # 每轮调度之间的等待秒数。
SUBMIT_SLEEP_SECONDS = 1  # 连续提交多个任务之间的短暂停顿秒数。
RETRY_BUDGET = 3  # 单个 chunk 的客户端重试次数上限。
TILE_SIZE_DEGREES = 1.0  # tile 的经纬度边长；改变它会改变 partition_version。
UTM_LATITUDE_MIN = -80.0  # UTM 投影适用的最小纬度。
UTM_LATITUDE_MAX = 84.0  # UTM 投影适用的最大纬度。
SAMPLE_SCALE = 10  # reduceRegions 的 scale，单位米。
TILE_SCALE = 4  # reduceRegions 的 tileScale。
MAX_PIXELS_PER_REGION = None  # reduceRegions 的 maxPixelsPerRegion；默认不额外限制。
DRIVE_FOLDER = "gee_step6"  # Export.table.toDrive 输出到的 Drive 文件夹名称。
EXPORT_PRIORITY = 100  # GEE batch export 优先级。
GEE_PROJECT = "mygee-459107"  # ee.Initialize(project=...) 使用的项目名称。
GEE_PROXY = "http://localhost:7890"  # HTTP/HTTPS 代理；空字符串表示不设置。
STEP6_LOG_PATH = PROJECT_ROOT / "data" / ".logs" / "step6.log"  # Step6 终端+文件日志路径。
PROGRESS_LOG_PATH = PROJECT_ROOT / "data" / ".logs" / "step6_progress.csv"  # Step6 append-only progress 日志路径。


class _Step6LogFilter(logging.Filter):
    """只保留 Step6 入口与 gee 协作模块的日志。"""

    def filter(self, record: logging.LogRecord) -> bool:
        return any(
            record.name == prefix or record.name.startswith(f"{prefix}.")
            for prefix in STEP6_LOGGER_PREFIXES
        )


def _step6_loggers(*, include_root: bool = False) -> tuple[logging.Logger, ...]:
    loggers = [logging.getLogger(name) for name in STEP6_LOGGER_PREFIXES]
    if include_root:
        loggers.insert(0, logging.getLogger())
    return tuple(loggers)


def _remove_step6_handlers() -> None:
    removed_handlers: list[logging.Handler] = []
    for logger in _step6_loggers(include_root=True):
        for handler in list(logger.handlers):
            if getattr(handler, "_step6_handler", False):
                logger.removeHandler(handler)
                removed_handlers.append(handler)

    closed_handler_ids: set[int] = set()
    for handler in removed_handlers:
        handler_id = id(handler)
        if handler_id not in closed_handler_ids:
            handler.close()
            closed_handler_ids.add(handler_id)


def configure_logging(
    *,
    log_path: Path | None = None,
    terminal_level: int = logging.INFO,
    file_level: int = logging.INFO,
) -> logging.Logger:
    """集中配置 Step6 终端/文件日志，并避免重复挂载 handler。"""
    log_path = Path(STEP6_LOG_PATH if log_path is None else log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        STEP6_LOG_FORMAT,
        datefmt=STEP6_LOG_DATE_FORMAT,
        style="{",
    )
    log_filter = _Step6LogFilter()
    _remove_step6_handlers()

    stream_handler = logging.StreamHandler()
    stream_handler._step6_handler = True  # type: ignore[attr-defined]
    stream_handler.setLevel(terminal_level)
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(log_filter)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler._step6_handler = True  # type: ignore[attr-defined]
    file_handler.setLevel(file_level)
    file_handler.setFormatter(formatter)
    file_handler.addFilter(log_filter)

    step6_logger_level = min(terminal_level, file_level)
    for step6_logger in _step6_loggers():
        step6_logger.addHandler(stream_handler)
        step6_logger.addHandler(file_handler)
        step6_logger.setLevel(step6_logger_level)
        step6_logger.propagate = False

    LOGGER.debug(
        "phase=logging_configured log_path=%s terminal_level=%s file_level=%s",
        log_path,
        terminal_level,
        file_level,
    )
    return LOGGER


def build_config() -> RunConfig:
    """根据模块顶部常量构建并校验 Step6 运行配置。"""
    # 顶部常量是用户唯一的调参入口，这里只负责把它们装配成 RunConfig。
    LOGGER.debug(
        "phase=build_config_start input_path=%s year_count=%s source_count=%s progress_log_path=%s",
        INPUT_PATH,
        len(YEAR_LIST),
        len(SOURCE_NAMES),
        PROGRESS_LOG_PATH,
    )
    config = RunConfig(
        input_path=INPUT_PATH,
        parquet_file_pattern=PARQUET_FILE_PATTERN,
        columns=ColumnConfig(
            index=INDEX_COLUMN,
            year=YEAR_COLUMN,
            latitude=LATITUDE_COLUMN,
            longitude=LONGITUDE_COLUMN,
        ),
        year_list=tuple(YEAR_LIST),
        source_names=tuple(SOURCE_NAMES),
        batch_size=BATCH_SIZE,
        max_concurrent_tasks=MAX_CONCURRENT_TASKS,
        poll_interval_seconds=POLL_INTERVAL_SECONDS,
        submit_sleep_seconds=SUBMIT_SLEEP_SECONDS,
        retry_budget=RETRY_BUDGET,
        tile_size_degrees=TILE_SIZE_DEGREES,
        utm_latitude_min=UTM_LATITUDE_MIN,
        utm_latitude_max=UTM_LATITUDE_MAX,
        sample_scale=SAMPLE_SCALE,
        tile_scale=TILE_SCALE,
        max_pixels_per_region=MAX_PIXELS_PER_REGION,
        drive_folder=DRIVE_FOLDER,
        export_priority=EXPORT_PRIORITY,
        gee_project=GEE_PROJECT,
        gee_proxy=GEE_PROXY or None,
        progress_log_path=PROGRESS_LOG_PATH,
    )
    LOGGER.debug(
        "phase=build_config_complete partition_version=%s batch_size=%s max_concurrent_tasks=%s retry_budget=%s",
        config.partition_version,
        config.batch_size,
        config.max_concurrent_tasks,
        config.retry_budget,
    )
    return config


def main() -> None:
    """构建配置并启动 Step6 调度。"""
    configure_logging()
    LOGGER.info(
        "phase=step6_entrypoint_start log_path=%s progress_log_path=%s",
        STEP6_LOG_PATH,
        PROGRESS_LOG_PATH,
    )
    try:
        LOGGER.info("phase=build_config_start")
        config = build_config()
        LOGGER.info(
            "phase=build_config_complete partition_version=%s",
            config.partition_version,
        )
        LOGGER.info(
            "phase=scheduler_start partition_version=%s source_count=%s",
            config.partition_version,
            len(config.source_names),
        )
        run_scheduler(config)
        LOGGER.info(
            "phase=scheduler_complete partition_version=%s",
            config.partition_version,
        )
    except Exception:
        LOGGER.exception("phase=step6_entrypoint_failed")
        raise


if __name__ == "__main__":
    main()
