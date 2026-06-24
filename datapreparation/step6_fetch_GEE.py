"""用途：
  作为项目 Step6 的主入口脚本，集中维护用户可修改常量并启动通用 GEEcrawler。
流程：
  1. main() 先配置 Step6 日志并记录 program_start。
  2. 读取本文件顶部模块级常量中的项目固定配置和公开运行参数。
  3. main() 通过私有 helper 从 Step4 最终清洗输出 sync/step4_clean 读取 3 个点位列。
  4. main() 把 id 列设为 DataFrame index，再绑定 IMAGE_YEAR 并实例化 GEEcrawler。
  5. main() 调用 crawler.run(MAX_CONCURRENT_TASKS, TILE_SCALE)。
参考文档：
  1. docs/dev/datapreparation_step6.md
  2. datapreparation.gee.GEEcrawler 公共契约
输入目录与命名：
  1. sync/step4_clean/*.parquet
输出目录与命名：
  1. sync/step6/step6.log
  2. sync/step6/step6_progress.csv
  3. Google Drive 中 DRIVE_FOLDER/<chunk_id>.csv
用户可配置参数：
  1. 本文件顶部模块级常量中的输入、点位 index、坐标列、GEE、日志路径和公开运行参数。
重要说明：
  1. 不使用命令行参数；本脚本公开可调项都在顶部模块级常量中维护。
  2. 兼容从项目根目录以 `python datapreparation/step6_fetch_GEE.py` 直跑。
  3. UTM 纬度边界使用 GEEcrawler 默认参数，不作为本脚本用户可改常量暴露。
  4. 通用 GEEcrawler 不接收年份；年份由本脚本绑定到项目级影像构建函数。
  5. 通用 GEEcrawler 使用传入 DataFrame 的命名 index 作为点位 ID。
  6. 断点续传依赖 progress CSV 中的 partition_version 和 chunk_id：
     - 修改 BATCH_SIZE 或 TILE_SIZE_DEGREES 会让旧 progress 不兼容，启动时应更换
       PROGRESS_PATH 或清理旧 progress。
     - 修改 INDEX_COLUMN、LATITUDE_COLUMN、LONGITUDE_COLUMN，或改变清洗后的点位 ID、
       纬度、经度集合，会生成不同 chunk_id，旧进度不能继续匹配当前 chunk。
     - 修改 IMAGE_YEAR、影像 source、band schema、SAMPLE_SCALE、TILE_SCALE 或
       MAX_PIXELS_PER_REGION 通常不会让断点续传失效，但可能误复用旧结果；这类改动也应
       更换 PROGRESS_PATH 或清理旧 progress。
  7. 本文件不承载切块、导出、轮询或 Earth Engine source 构建细节。
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
import sys

import pandas as pd


MODULE_DIR = Path(__file__).resolve().parent  # 本模块所在目录。
PROJECT_ROOT = MODULE_DIR.parent  # 项目根目录；用于拼接默认输入输出路径。
# pragma: no cover - 只在脚本直跑时触发
if __package__ in {None, ""}:
    sys.path.insert(0, str(PROJECT_ROOT))


from datapreparation.gee import GEEcrawler  # noqa: E402
from datapreparation.gee._logging import Step6LoggerManager  # noqa: E402
from datapreparation.step6_gee_sources import build_step6_image  # noqa: E402


# 用户可改配置：输入路径和字段契约。
INPUT_DIR = PROJECT_ROOT / "sync" / "step4_clean"
PARQUET_FILE_PATTERN = "*.parquet"
INDEX_COLUMN = "id"
LATITUDE_COLUMN = "decimalLatitude"
LONGITUDE_COLUMN = "decimalLongitude"

# 用户可改配置：影像年份、爬取批次和空间切块参数。
IMAGE_YEAR = 2023
BATCH_SIZE = 5000
MAX_CONCURRENT_TASKS = 3
TILE_SIZE_DEGREES = 1.0

# 用户可改配置：GEE 导出和采样参数。
SAMPLE_SCALE = 10
TILE_SCALE = 4
MAX_PIXELS_PER_REGION = None
DRIVE_FOLDER = "gee_step6"
GEE_PROJECT = "mygee-459107"
GEE_PROXY = "http://localhost:7890"

# 用户可改配置：日志和进度文件路径。
LOG_PATH = PROJECT_ROOT / "sync" / "step6" / "step6.log"
PROGRESS_PATH = PROJECT_ROOT / "sync" / "step6" / "step6_progress.csv"


def _load_parquet_points_from_directory(
    *,
    input_dir: Path,
    parquet_file_pattern: str,
    columns: tuple[str, str, str],
) -> pd.DataFrame:
    """Read sorted parquet point files from a directory, keeping only three columns."""

    # 只支持项目约定的目录 + pattern 输入形式。
    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")

    parquet_files = sorted(input_dir.glob(parquet_file_pattern))
    if not parquet_files:
        raise ValueError(
            f"No parquet files matched {parquet_file_pattern!r} in {input_dir}"
        )

    # 按文件名排序读取，且只读取 crawler 必需的 3 个点位列。
    frames: list[pd.DataFrame] = []
    selected_columns = list(columns)
    for parquet_file in parquet_files:
        try:
            frames.append(pd.read_parquet(parquet_file, columns=selected_columns))
        except (
            Exception
        ) as exc:  # pragma: no cover - backend messages vary by pandas engine
            raise ValueError(
                f"Failed to read required columns from {parquet_file}"
            ) from exc
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    """Run the project Step6 crawler with module-level user constants.

    Notes:
        This entry point does not parse command-line arguments; edit the
        module-level constants to change inputs, output paths, or run controls.
    """

    # 先写启动日志，便于定位输入读取或配置阶段的失败。
    logger = Step6LoggerManager().configure(log_path=LOG_PATH)
    logger.info("phase=program_start")

    # 只读取 crawler 所需字段，并把项目 ID 列转成命名 index。
    input_df = _load_parquet_points_from_directory(
        input_dir=INPUT_DIR,
        parquet_file_pattern=PARQUET_FILE_PATTERN,
        columns=(
            INDEX_COLUMN,
            LATITUDE_COLUMN,
            LONGITUDE_COLUMN,
        ),
    ).set_index(INDEX_COLUMN, drop=True)
    image_builder = partial(build_step6_image, year=IMAGE_YEAR)

    GEEcrawler(
        image_builder=image_builder,
        input_df=input_df,
        latitude_column=LATITUDE_COLUMN,
        longitude_column=LONGITUDE_COLUMN,
        gee_project=GEE_PROJECT,
        batch_size=BATCH_SIZE,
        tile_size_degrees=TILE_SIZE_DEGREES,
        sample_scale=SAMPLE_SCALE,
        max_pixels_per_region=MAX_PIXELS_PER_REGION,
        drive_folder=DRIVE_FOLDER,
        progress_log_path=PROGRESS_PATH,
        log_path=LOG_PATH,
        gee_proxy=GEE_PROXY or None,
    ).run(
        max_concurrent_tasks=MAX_CONCURRENT_TASKS,
        tile_scale=TILE_SCALE,
    )


if __name__ == "__main__":
    main()
