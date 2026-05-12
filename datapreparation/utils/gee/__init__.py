# 用途：
#   汇总 Step6 GEE 基础契约模块，供后续 input/exporter/progress/scheduler 复用。
# 流程：
#   1. 暴露配置模型。
#   2. 暴露 source schema helper。
#   3. 暴露共享 dataclass。
# 参考文档：
#   1. step6_new.md
# 输入目录与命名：
#   1. 不直接读取文件；由调用方传入配置和值对象。
# 输出目录与命名：
#   1. 不直接写文件；仅提供导入边界。
# 用户可配置参数：
#   1. 通过 RunConfig / ColumnConfig 进入。
# 重要说明：
#   1. 本包当前不包含任何 Earth Engine 网络调用。

from .config import ColumnConfig, RunConfig, compute_partition_version
from .models import Chunk, ProgressEvent, SubmittedTask, TaskStatus, Tile
from .schema import (
    ID_COLUMN,
    SOURCE_OUTPUT_COLUMNS,
    list_supported_sources,
    output_columns_for_source,
    selectors_for_source,
    validate_source_names,
)

__all__ = [
    "Chunk",
    "ColumnConfig",
    "ID_COLUMN",
    "ProgressEvent",
    "RunConfig",
    "SOURCE_OUTPUT_COLUMNS",
    "SubmittedTask",
    "TaskStatus",
    "Tile",
    "compute_partition_version",
    "list_supported_sources",
    "output_columns_for_source",
    "selectors_for_source",
    "validate_source_names",
]
