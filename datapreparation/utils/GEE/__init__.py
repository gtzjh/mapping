# 本包集中管理 step6 GEE 相关工具。
# 核心流程：初始化 Earth Engine、校验 step6 配置、构建年度合成影像、处理 chunk 点位采样、
#          计算空间分组编码，并批量写出结果数据。
# 参考文档：Google Earth Engine Python API、Pydantic 配置校验、step6_fetch_GEE.py 调用流程。
# 输入：调用方传入 GEE 项目配置、RunConfig、chunk DataFrame、FeatureCollection、年份/投影参数和输出路径。
# 输出：GEE 初始化状态、配置模型实例、采样 FeatureCollection 字典、采样特征 DataFrame 或 parquet 结果。
# 可配置参数：GEE project/proxy、RunConfig 字段、sample_composite、process_chunk 与 Step6BatchWriter 参数。
# 注意：本包不保存 step6_fetch_GEE.py 的用户默认路径常量，默认值仍由脚本顶部集中配置。

from .client import initialize_gee_client
from .composite import sample_composite
from .config import ColumnConfig, RunConfig
from .process_chunk import process_chunk
from .schema import (
    build_arrow_schema,
    parquet_schema_matches,
    prepare_dataframe_for_output_schema,
    validate_dataframe_schema_columns,
    validate_existing_parquet_schemas,
)
from .spatial import compute_utm_epsg
from .writers import Step6BatchWriter

__all__ = [
    "ColumnConfig",
    "RunConfig",
    "Step6BatchWriter",
    "build_arrow_schema",
    "compute_utm_epsg",
    "initialize_gee_client",
    "parquet_schema_matches",
    "prepare_dataframe_for_output_schema",
    "process_chunk",
    "sample_composite",
    "validate_dataframe_schema_columns",
    "validate_existing_parquet_schemas",
]
