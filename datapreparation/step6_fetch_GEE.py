# 用途：
#   作为 Step6 的主入口脚本，集中维护用户可修改常量映射、配置构建和调度启动逻辑。
# 流程：
#   1. 读取本文件顶部 STEP6_USER_CONSTANTS 中的输入、年份、source、并发与 GEE 参数。
#   2. build_config() 由常量映射组装 ColumnConfig / RunConfig，并推导 progress 日志路径。
#   3. main() 配置 Step6 日志后启动单线程 scheduler，执行提交、轮询、失败重试与断点续传。
# 参考文档：
#   1. step6_planning.md §14.1 的入口职责定义
#   2. step6-pipeline-overhaul_81402f78.plan.md 的 B7、B8、C1、C2、C3、C4
# 输入目录与命名：
#   1. data/GBIF_format/*.parquet
# 输出目录与命名：
#   1. data/.logs/step6.log
#   2. data/.logs/step6_progress.csv
#   3. Google Drive 中 DRIVE_FOLDER/<chunk_id>_r<retry>.csv
# 用户可配置参数：
#   1. STEP6_USER_CONSTANTS 中的 input_path、年份、source、并发、GEE、日志目录等字段。
# 重要说明：
#   1. 不使用命令行参数；所有可调项都在本文件顶部 STEP6_USER_CONSTANTS 中维护。
#   2. 可通过 `python datapreparation/step6_fetch_GEE.py` 或 `conda run -n mapping datapreparation/step6_fetch_GEE.py` 启动。
#   3. 本文件不承载业务调度细节；日志过滤/格式化实现在 datapreparation.utils.gee._logging 中。

"exec" "python" "$0"

from __future__ import annotations

import logging
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # 项目根目录；用于拼接 Step6 默认输入输出路径。
if __package__ in {None, ""}:  # pragma: no cover - 只在脚本直跑时触发
    sys.path.insert(0, str(PROJECT_ROOT))

from datapreparation.utils.gee._logging import STEP6_LOGGER_NAME, Step6LoggerManager  # noqa: E402
from datapreparation.utils.gee.config import ColumnConfig, RunConfig  # noqa: E402

LOGGER = logging.getLogger(STEP6_LOGGER_NAME)
STEP6_LOGGER_MANAGER = Step6LoggerManager()

# =================================================================================================
# 用户需要关心的配置
# =================================================================================================
STEP6_USER_CONSTANTS: dict[str, Any] = {
    "input_path": PROJECT_ROOT / "data" / "GBIF_format",
    "parquet_file_pattern": "*.parquet",
    "index_column": "id",
    "year_column": "year",
    "latitude_column": "decimalLatitude",
    "longitude_column": "decimalLongitude",
    "year_list": [2023],
    "source_names": ["GSE", "LandsatEVI", "LandsatBAI", "DynamicWorld", "DEM"],
    "batch_size": 5000,
    "max_concurrent_tasks": 2,
    "poll_interval_seconds": 60,
    "submit_sleep_seconds": 1,
    "retry_budget": 3,
    "tile_size_degrees": 1.0,
    "utm_latitude_min": -80.0,
    "utm_latitude_max": 84.0,
    "sample_scale": 10,
    "tile_scale": 4,
    "max_pixels_per_region": None,
    "drive_folder": "gee_step6",
    "export_priority": 100,
    "gee_project": "mygee-459107",
    "gee_proxy": "http://localhost:7890",
    "log_directory": PROJECT_ROOT / "data" / ".logs",
    "step6_log_filename": "step6.log",
    "progress_log_filename": "step6_progress.csv",
    "poll_transient_retry_limit": 10,
    "poll_transient_backoff_seconds": 5.0,
    "operations_list_limit": 500,
    "dedup_on_id": True,
}


def _log_directory_from_constants(constants: dict[str, Any]) -> Path:
    """返回 Step6 日志目录。"""

    return Path(constants["log_directory"])


def _step6_log_path_from_constants(constants: dict[str, Any]) -> Path:
    """根据用户常量映射推导 step6.log 路径。"""

    return _log_directory_from_constants(constants) / str(constants["step6_log_filename"])


def _progress_log_path_from_constants(constants: dict[str, Any]) -> Path:
    """根据用户常量映射推导 progress.csv 路径。"""

    return _log_directory_from_constants(constants) / str(constants["progress_log_filename"])


STEP6_LOG_PATH = _step6_log_path_from_constants(STEP6_USER_CONSTANTS)  # Step6 默认终端+文件日志路径。
PROGRESS_LOG_PATH = _progress_log_path_from_constants(
    STEP6_USER_CONSTANTS
)  # Step6 默认 append-only progress 日志路径。


def _build_run_config_kwargs(constants: dict[str, Any]) -> dict[str, Any]:
    """把用户常量映射转换成 RunConfig 所需参数，并兼容新增字段。"""

    config_kwargs: dict[str, Any] = {}
    for field_name in (
        "input_path",
        "parquet_file_pattern",
        "year_list",
        "source_names",
        "batch_size",
        "max_concurrent_tasks",
        "poll_interval_seconds",
        "submit_sleep_seconds",
        "retry_budget",
        "tile_size_degrees",
        "utm_latitude_min",
        "utm_latitude_max",
        "sample_scale",
        "tile_scale",
        "max_pixels_per_region",
        "drive_folder",
        "export_priority",
        "gee_project",
        "poll_transient_retry_limit",
        "poll_transient_backoff_seconds",
        "operations_list_limit",
        "dedup_on_id",
    ):
        if field_name in RunConfig.model_fields and field_name in constants:
            config_kwargs[field_name] = constants[field_name]

    if "gee_proxy" in RunConfig.model_fields:
        config_kwargs["gee_proxy"] = constants.get("gee_proxy") or None

    if "columns" in RunConfig.model_fields:
        config_kwargs["columns"] = ColumnConfig(
            index=str(constants["index_column"]),
            year=str(constants["year_column"]),
            latitude=str(constants["latitude_column"]),
            longitude=str(constants["longitude_column"]),
        )

    if "progress_log_path" in RunConfig.model_fields:
        config_kwargs["progress_log_path"] = _progress_log_path_from_constants(constants)

    return config_kwargs


def run_scheduler(config: RunConfig) -> None:
    """按需导入真实 scheduler，避免入口模块加载时触发无关依赖。"""

    from datapreparation.utils.gee.scheduler import run_scheduler as _run_scheduler

    _run_scheduler(config)


def configure_logging(
    *,
    log_path: Path | None = None,
    terminal_level: int = logging.INFO,
    file_level: int = logging.INFO,
) -> logging.Logger:
    """集中配置 Step6 终端/文件日志，并避免重复挂载 handler。"""
    resolved_log_path = _step6_log_path_from_constants(STEP6_USER_CONSTANTS)
    if log_path is not None:
        resolved_log_path = Path(log_path)
    return STEP6_LOGGER_MANAGER.configure(
        log_path=resolved_log_path,
        terminal_level=terminal_level,
        file_level=file_level,
    )


def build_config() -> RunConfig:
    """根据模块顶部常量构建并校验 Step6 运行配置。"""
    progress_log_path = _progress_log_path_from_constants(STEP6_USER_CONSTANTS)
    LOGGER.debug(
        "phase=build_config_start input_path=%s year_count=%s source_count=%s progress_log_path=%s",
        STEP6_USER_CONSTANTS["input_path"],
        len(STEP6_USER_CONSTANTS["year_list"]),
        len(STEP6_USER_CONSTANTS["source_names"]),
        progress_log_path,
    )
    config = RunConfig.model_validate(_build_run_config_kwargs(STEP6_USER_CONSTANTS))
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
    step6_log_path = _step6_log_path_from_constants(STEP6_USER_CONSTANTS)
    progress_log_path = _progress_log_path_from_constants(STEP6_USER_CONSTANTS)
    configure_logging(log_path=step6_log_path)
    LOGGER.info(
        "phase=step6_entrypoint_start log_path=%s progress_log_path=%s",
        step6_log_path,
        progress_log_path,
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
