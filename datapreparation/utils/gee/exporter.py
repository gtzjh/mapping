# 用途：
#   为 Step6 构造 composite 采样 FeatureCollection，并提交 Drive CSV 导出任务。
# 流程：
#   1. 把 chunk 点表转换为包含 id/year 属性的 ee.FeatureCollection。
#   2. 按 tile/year/source_names 构造 composite image，并执行一次 reduceRegions。
#   3. 按多源 schema selectors 一次性导出全部 band 的 CSV，列顺序固定为 id、year、bands。
#   4. 仅通过 Export.table.toDrive 提交任务，再提取 SubmittedTask。
# 参考文档：
#   1. step6_new.md
#   2. Google Earth Engine reduceRegions
#   3. Google Earth Engine Export.table.toDrive
# 输入目录与命名：
#   1. 不直接读取本地目录；调用方传入 Chunk 与 RunConfig。
# 输出目录与命名：
#   1. 无本地输出；服务端任务会写入指定 Drive folder 的 CSV。
# 用户可配置参数：
#   1. sample_scale, tile_scale, max_pixels_per_region, drive_folder, export_priority
# 重要说明：
#   1. chunk.source_name 可继续作为日志标签；实际采样和导出基于 chunk.source_names。
#   2. 本模块只提交 Export.table.toDrive，不提供其他导出后端。

from __future__ import annotations

import logging

import ee

from .config import RunConfig
from .feature_collection import build_points_feature_collection
from .models import Chunk, SubmittedTask
from .partition import build_tile_geometry
from .schema import selectors_for_sources
from .sources import build_composite_image
from .task_api import extract_submitted_task

LOGGER = logging.getLogger(__name__)


def build_sampled_feature_collection(*, chunk: Chunk, config: RunConfig) -> ee.FeatureCollection:
    """Build the sampled FeatureCollection for one Step6 chunk."""
    source_names = getattr(chunk, "source_names", (chunk.source_name,))
    LOGGER.debug(
        "phase=feature_collection_build_start chunk_id=%s source_name=%s year=%s num_points=%s",
        getattr(chunk, "chunk_id", ""),
        chunk.source_name,
        chunk.year,
        getattr(chunk, "num_points", ""),
    )

    points_feature_collection = build_points_feature_collection(
        chunk.points_df,
        id_col="id",
        latitude_col="lat",
        longitude_col="lon",
        feature_year=chunk.year,
    )
    tile_geometry = build_tile_geometry(chunk.tile)
    projection = ee.Projection(f"EPSG:{chunk.tile.utm_epsg}").atScale(config.sample_scale)
    source_image = build_composite_image(
        source_names,
        year=chunk.year,
        tile_geometry=tile_geometry,
        projection=projection,
    )
    LOGGER.debug(
        "phase=feature_collection_source_ready chunk_id=%s selectors=%s projection=%s",
        getattr(chunk, "chunk_id", ""),
        ",".join(selectors_for_sources(source_names)),
        f"EPSG:{chunk.tile.utm_epsg}",
    )

    if config.max_pixels_per_region is not None:
        return source_image.reduceRegions(
            collection=points_feature_collection,
            reducer=ee.Reducer.first(),
            scale=config.sample_scale,
            crs=f"EPSG:{chunk.tile.utm_epsg}",
            tileScale=config.tile_scale,
            maxPixelsPerRegion=config.max_pixels_per_region,
        )
    return source_image.reduceRegions(
        collection=points_feature_collection,
        reducer=ee.Reducer.first(),
        scale=config.sample_scale,
        crs=f"EPSG:{chunk.tile.utm_epsg}",
        tileScale=config.tile_scale,
    )


def submit_drive_export(*, chunk: Chunk, config: RunConfig) -> SubmittedTask:
    """Submit one Step6 Drive export task."""
    source_names = getattr(chunk, "source_names", (chunk.source_name,))
    LOGGER.debug(
        "phase=export_submit_request chunk_id=%s drive_folder=%s priority=%s",
        getattr(chunk, "chunk_id", ""),
        config.drive_folder,
        config.export_priority,
    )
    sampled_collection = build_sampled_feature_collection(chunk=chunk, config=config)
    selectors = selectors_for_sources(source_names)
    task = ee.batch.Export.table.toDrive(
        collection=sampled_collection,
        description=_chunk_task_description(chunk),
        folder=config.drive_folder,
        fileNamePrefix=_chunk_file_name_prefix(chunk),
        fileFormat="CSV",
        selectors=selectors,
        priority=config.export_priority,
    )
    task.start()

    destination_uri = f"drive://{config.drive_folder}/{_chunk_drive_filename(chunk)}"
    submitted_task = extract_submitted_task(
        task,
        destination_uri=destination_uri,
    )
    LOGGER.debug(
        "phase=export_submit_response chunk_id=%s operation_name=%s task_id=%s",
        getattr(chunk, "chunk_id", ""),
        submitted_task.operation_name,
        submitted_task.task_id,
    )
    return submitted_task


def _chunk_file_name_prefix(chunk: Chunk) -> str:
    if hasattr(chunk, "file_name_prefix"):
        return str(chunk.file_name_prefix)
    return f"{chunk.chunk_id}_r{chunk.retry_count}"


def _chunk_task_description(chunk: Chunk) -> str:
    if hasattr(chunk, "task_description"):
        return str(chunk.task_description)
    return _chunk_file_name_prefix(chunk)


def _chunk_drive_filename(chunk: Chunk) -> str:
    if hasattr(chunk, "drive_filename"):
        return str(chunk.drive_filename)
    return f"{_chunk_file_name_prefix(chunk)}.csv"
