# 用途：
#   作为项目 Step6 的主入口脚本，集中维护用户可修改常量并启动通用 GEEcrawler。
# 流程：
#   1. 读取本文件顶部模块级常量中的项目固定配置和公开运行参数。
#   2. main() 通过私有 helper 从 data/GBIF_format 读取 3 个点位列。
#   3. main() 将 IMAGE_YEAR 绑定到 build_step6_image 后实例化 GEEcrawler。
#   4. main() 调用 crawler.run(MAX_CONCURRENT_TASKS, TILE_SCALE)。
# 参考文档：
#   1. step6_readme.md
#   2. datapreparation.gee.GEEcrawler 公共契约
# 输入目录与命名：
#   1. data/GBIF_format/*.parquet
# 输出目录与命名：
#   1. data/.logs/step6.log
#   2. data/.logs/step6_progress.csv
#   3. Google Drive 中 DRIVE_FOLDER/<chunk_id>_r<retry>.csv
# 用户可配置参数：
#   1. 本文件顶部模块级常量中的输入、爬取契约、GEE、日志路径和公开运行参数。
# 重要说明：
#   1. 不使用命令行参数；本脚本公开可调项都在顶部模块级常量中维护。
#   2. 兼容从项目根目录以 `python datapreparation/step6_fetch_GEE.py` 直跑。
#   3. UTM 纬度边界使用 GEEcrawler 默认参数，不作为本脚本用户可改常量暴露。
#   4. 通用 GEEcrawler 不接收年份；年份由本脚本绑定到项目级影像构建函数。
#   5. 本文件不承载切块、导出、轮询或 Earth Engine source 构建细节。

from __future__ import annotations

from functools import partial
from pathlib import Path
import sys

import pandas as pd  # type: ignore[import-untyped]


MODULE_DIR = Path(__file__).resolve().parent  # 本模块所在目录。
PROJECT_ROOT = MODULE_DIR.parent              # 项目根目录；用于拼接默认输入输出路径。
# pragma: no cover - 只在脚本直跑时触发
if __package__ in {None, ""}:
    sys.path.insert(0, str(PROJECT_ROOT))


from datapreparation.gee import GEEcrawler  # noqa: E402
from datapreparation.step6_gee_sources import build_step6_image  # noqa: E402


# 用户可改配置：输入路径和字段契约。
INPUT_DIR = PROJECT_ROOT / "data" / "GBIF_format"
PARQUET_FILE_PATTERN = "*.parquet"
INDEX_COLUMN = "id"
LATITUDE_COLUMN = "decimalLatitude"
LONGITUDE_COLUMN = "decimalLongitude"

# 用户可改配置：影像年份、爬取批次和空间切块参数。
IMAGE_YEAR = 2023
CRAWL_NAME = "step6_default_v1"
BATCH_SIZE = 5000
MAX_CONCURRENT_TASKS = 2
TILE_SIZE_DEGREES = 1.0

# 用户可改配置：GEE 导出和采样参数。
SAMPLE_SCALE = 10
TILE_SCALE = 4
MAX_PIXELS_PER_REGION = None
DRIVE_FOLDER = "gee_step6"
GEE_PROJECT = "mygee-459107"
GEE_PROXY = "http://localhost:7890"
DEDUP_ON_INDEX = True

# 用户可改配置：日志和进度文件路径。
LOG_PATH = PROJECT_ROOT / "data" / ".logs" / "step6.log"
PROGRESS_PATH = PROJECT_ROOT / "data" / ".logs" / "step6_progress.csv"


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
            raise ValueError(f"Failed to read required columns from {parquet_file}") from exc
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    """Run the project Step6 crawler with module-level user constants.

    Notes:
        This entry point does not parse command-line arguments; edit the
        module-level constants to change inputs, output paths, or run controls.
    """

    input_df = _load_parquet_points_from_directory(
        input_dir=INPUT_DIR,
        parquet_file_pattern=PARQUET_FILE_PATTERN,
        columns=(
            INDEX_COLUMN,
            LATITUDE_COLUMN,
            LONGITUDE_COLUMN,
        ),
    )
    image_builder = partial(build_step6_image, year=IMAGE_YEAR)

    GEEcrawler(
        image_builder=image_builder,
        crawl_name=CRAWL_NAME,
        input_df=input_df,
        index_column=INDEX_COLUMN,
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
        dedup_on_index=DEDUP_ON_INDEX,
    ).run(
        max_concurrent_tasks=MAX_CONCURRENT_TASKS,
        tile_scale=TILE_SCALE,
    )


if __name__ == "__main__":
    main()
