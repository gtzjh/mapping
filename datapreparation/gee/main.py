"""用途：
  定义通用 GEEcrawler 类和包级执行提示。
流程：
  1. GEEcrawler 构造器固定爬取契约、输入、输出和 GEE 环境。
  2. run() 接收并发和 tile_scale，合成内部 RunConfig。
  3. run() 配置日志后委托 scheduler.run_scheduler()。
  4. 包级 main() 只提示用户运行项目脚本或直接实例化 GEEcrawler。
参考文档：
  1. docs/dev/datapreparation_step6.md
输入目录与命名：
  1. 不读取本地文件；input_df 由构造器传入并立即复制命名 index 与 2 个经纬度列。
输出目录与命名：
  1. progress_log_path 和 log_path 由构造器传入。
用户可配置参数：
  1. GEEcrawler.__init__ 固定爬取契约；GEEcrawler.run() 接收运行期公开参数。
重要说明：
  1. 通用 crawler 使用 input_df 的命名 index 作为点位 ID，不公开年份参数。
  2. 年份绑定由项目级 image_builder 处理。
  3. 非公开运行默认值集中在本模块顶部；不解析命令行参数。
  4. 不导入项目级 step6_gee_sources.py。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]

from ._logging import Step6LoggerManager
from .config import ColumnConfig, ImageBuilder, RunConfig
from .input import copy_input_point_columns
from .scheduler import run_scheduler

_DEFAULT_POLL_INTERVAL_SECONDS = 60
_DEFAULT_SUBMIT_SLEEP_SECONDS = 1
_DEFAULT_RETRY_BUDGET = 3
_DEFAULT_EXPORT_PRIORITY = 100
_DEFAULT_POLL_TRANSIENT_RETRY_LIMIT = 10
_DEFAULT_POLL_TRANSIENT_BACKOFF_SECONDS = 5.0
_DEFAULT_OPERATIONS_LIST_LIMIT = 500


class GEEcrawler:
    """Reusable Earth Engine point-sampling crawler.

    Args:
        image_builder: Callable that builds the Earth Engine image for each
            tile request.
        input_df: Input points as a DataFrame. The DataFrame must contain the
            latitude and longitude columns named by ``latitude_column`` and
            ``longitude_column``. Its named index is used as the point ID.
        gee_project: Google Earth Engine project ID used for authentication and
            export operations.
        latitude_column: Name of the latitude column in ``input_df``. Defaults
            to ``"decimalLatitude"``.
        longitude_column: Name of the longitude column in ``input_df``.
            Defaults to ``"decimalLongitude"``.
        batch_size: Maximum number of points submitted per export batch.
            Defaults to ``5000``.
        tile_size_degrees: Tile edge size in decimal degrees. Defaults to
            ``1.0``.
        utm_latitude_min: Minimum latitude covered by UTM-based processing.
            Defaults to ``-80.0``.
        utm_latitude_max: Maximum latitude covered by UTM-based processing.
            Defaults to ``84.0``.
        sample_scale: Earth Engine sampling scale in meters. Defaults to
            ``10``.
        max_pixels_per_region: Optional Earth Engine
            ``maxPixelsPerRegion`` value. Defaults to ``None``.
        drive_folder: Google Drive folder for exported tables. Defaults to
            ``"gee_step6"``.
        progress_log_path: Path to the resumable progress CSV. Defaults to
            ``data/.logs/step6_progress.csv``.
        log_path: Path to the scheduler log file. Defaults to
            ``data/.logs/step6.log``.
        gee_proxy: Optional HTTP(S) proxy used before Earth Engine
            initialization. Defaults to ``None``.

    Notes:
        The crawler copies the configured point ID, latitude, and longitude
        columns during initialization so later caller-side DataFrame changes do
        not mutate the run input.
    """

    def __init__(
        self,
        *,
        image_builder: ImageBuilder,
        input_df: pd.DataFrame,
        gee_project: str,
        latitude_column: str = "decimalLatitude",
        longitude_column: str = "decimalLongitude",
        batch_size: int = 5000,
        tile_size_degrees: float = 1.0,
        utm_latitude_min: float = -80.0,
        utm_latitude_max: float = 84.0,
        sample_scale: int = 10,
        max_pixels_per_region: int | None = None,
        drive_folder: str = "gee_step6",
        progress_log_path: Path | str = Path("data/.logs/step6_progress.csv"),
        log_path: Path | str = Path("data/.logs/step6.log"),
        gee_proxy: str | None = None,
    ) -> None:
        columns = ColumnConfig(
            latitude=latitude_column,
            longitude=longitude_column,
        )
        copied_input_df = copy_input_point_columns(input_df, columns)
        self._fixed_config_data: dict[str, object] = {
            "image_builder": image_builder,
            "input_df": copied_input_df,
            "columns": columns,
            "batch_size": batch_size,
            "tile_size_degrees": tile_size_degrees,
            "utm_latitude_min": utm_latitude_min,
            "utm_latitude_max": utm_latitude_max,
            "sample_scale": sample_scale,
            "max_pixels_per_region": max_pixels_per_region,
            "drive_folder": drive_folder,
            "gee_project": gee_project,
            "gee_proxy": gee_proxy,
            "progress_log_path": progress_log_path,
            "log_path": log_path,
        }

    def run(
        self,
        *,
        max_concurrent_tasks: int,
        tile_scale: int = 4,
    ) -> None:
        """Run the configured crawler until scheduling work is complete.

        Args:
            max_concurrent_tasks: Maximum number of Earth Engine export tasks
                allowed to run at the same time.
            tile_scale: Earth Engine sampling ``tileScale`` value used for
                export requests. Defaults to ``4``.

        Returns:
            None. Results are written by Earth Engine export tasks, and progress
            is recorded through the configured progress log.

        Raises:
            pydantic.ValidationError: If the fixed constructor parameters and
                runtime parameters cannot form a valid ``RunConfig``.
            Exception: Propagates scheduler, Earth Engine, filesystem, and
                logging failures raised while submitting or polling tasks.

        Notes:
            This method configures file logging for the run before delegating to
            the scheduler. It does not accept year parameters; year-specific
            behavior belongs in the caller-provided ``image_builder``.
        """

        config = self._build_run_config(
            max_concurrent_tasks=max_concurrent_tasks,
            tile_scale=tile_scale,
        )
        Step6LoggerManager().configure(log_path=config.log_path)
        run_scheduler(config)

    def _build_run_config(
        self,
        *,
        max_concurrent_tasks: int,
        tile_scale: int,
    ) -> RunConfig:
        """Build the validated internal config for one crawler run."""

        # 公开运行参数与非公开默认值在这里合并，避免 run() 内出现散落常量。
        return RunConfig.model_validate(
            {
                **self._fixed_config_data,
                "max_concurrent_tasks": max_concurrent_tasks,
                "poll_interval_seconds": _DEFAULT_POLL_INTERVAL_SECONDS,
                "submit_sleep_seconds": _DEFAULT_SUBMIT_SLEEP_SECONDS,
                "retry_budget": _DEFAULT_RETRY_BUDGET,
                "tile_scale": tile_scale,
                "export_priority": _DEFAULT_EXPORT_PRIORITY,
                "poll_transient_retry_limit": _DEFAULT_POLL_TRANSIENT_RETRY_LIMIT,
                "poll_transient_backoff_seconds": _DEFAULT_POLL_TRANSIENT_BACKOFF_SECONDS,
                "operations_list_limit": _DEFAULT_OPERATIONS_LIST_LIMIT,
            }
        )


def main() -> None:
    """Print a short package-entry hint without adding CLI arguments."""

    print(
        "datapreparation.gee is a library package. "
        "Run datapreparation/step6_fetch_GEE.py or instantiate GEEcrawler directly."
    )


__all__ = ["GEEcrawler", "main"]
