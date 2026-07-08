# 用途：
#   暴露通用 GEEcrawler 公共 API，供 Step6 脚本和其他项目直接导入。
# 流程：
#   1. 从 main.py 暴露 GEEcrawler。
#   2. 从 config.py 暴露配置模型与 image_builder 协议。
#   3. 从 models.py 暴露调度层共享数据结构。
# 参考文档：
#   1. docs/dev/datapreparation_step6.md
# 输入目录与命名：
#   1. 不直接读取文件；由调用方传入配置和值对象。
# 输出目录与命名：
#   1. 不直接写文件；仅提供导入边界。
# 用户可配置参数：
#   1. 通过 GEEcrawler / RunConfig 进入。
# 重要说明：
#   1. 本包不包含 Earth Engine source registry；source 逻辑由外部 image_builder 提供。

from .config import ColumnConfig, ImageBuilder, RunConfig, compute_partition_version
from .main import GEEcrawler
from .models import Chunk, ProgressEvent, SubmittedTask, TaskStatus, Tile

__all__ = [
    "Chunk",
    "ColumnConfig",
    "GEEcrawler",
    "ImageBuilder",
    "ProgressEvent",
    "RunConfig",
    "SubmittedTask",
    "TaskStatus",
    "Tile",
    "compute_partition_version",
]
