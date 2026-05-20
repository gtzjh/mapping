# 用途：
#   为 GEEcrawler 构造采样 FeatureCollection，并提交 Google Drive CSV 导出任务。
# 流程：
#   1. 把 chunk 点表转换为只含用户指定 3 个点位属性的 ee.FeatureCollection。
#   2. 构造 tile geometry 与 UTM projection，并调用外部 image_builder 生成 ee.Image。
#   3. 对 image 执行 reduceRegions，并通过 Export.table.toDrive 提交任务。
# 参考文档：
#   1. step6_readme.md
#   2. Google Earth Engine reduceRegions
#   3. Google Earth Engine Export.table.toDrive
# 输入目录与命名：
#   1. 不直接读取本地目录；调用方传入 Chunk 与 RunConfig。
# 输出目录与命名：
#   1. 无本地输出；服务端任务会写入指定 Drive folder 的 CSV。
# 用户可配置参数：
#   1. image_builder, sample_scale, tile_scale, max_pixels_per_region, drive_folder, export_priority。
# 重要说明：
#   1. 本模块不包含任何数据源选择或 band schema 逻辑。
#   2. Drive CSV 导出不传 selectors，让 Earth Engine 导出所有返回属性。

from __future__ import annotations

import logging
from typing import Any

import ee

from .feature_collection import build_points_feature_collection
from .models import Chunk, SubmittedTask
from .partition import build_tile_geometry
from .task_api import extract_submitted_task

LOGGER = logging.getLogger(__name__)


def build_sampled_feature_collection(
    *, chunk: Chunk, config: Any
) -> ee.FeatureCollection:
    """Build the sampled FeatureCollection for one chunk."""

    LOGGER.debug(
        "phase=feature_collection_build_start chunk_id=%s crawl_name=%s num_points=%s",
        chunk.chunk_id,
        chunk.crawl_name,
        chunk.num_points,
    )
    columns = config.columns
    points_feature_collection = build_points_feature_collection(
        chunk.points_df,
        index_column=columns.index,
        latitude_column=columns.latitude,
        longitude_column=columns.longitude,
    )
    tile_geometry = build_tile_geometry(chunk.tile)
    projection = ee.Projection(f"EPSG:{chunk.tile.utm_epsg}").atScale(
        config.sample_scale
    )
    source_image = config.image_builder(region=tile_geometry, projection=projection)

    reduce_kwargs: dict[str, object] = {
        "collection": points_feature_collection,
        "reducer": ee.Reducer.first(),
        "scale": config.sample_scale,
        "crs": f"EPSG:{chunk.tile.utm_epsg}",
        "tileScale": config.tile_scale,
    }
    if config.max_pixels_per_region is not None:
        reduce_kwargs["maxPixelsPerRegion"] = config.max_pixels_per_region

    return source_image.reduceRegions(**reduce_kwargs)


def submit_drive_export(*, chunk: Chunk, config: Any) -> SubmittedTask:
    """Submit one Drive export task for a sampled chunk."""

    LOGGER.debug(
        "phase=export_submit_request chunk_id=%s crawl_name=%s drive_folder=%s priority=%s",
        chunk.chunk_id,
        chunk.crawl_name,
        config.drive_folder,
        config.export_priority,
    )
    sampled_collection = build_sampled_feature_collection(chunk=chunk, config=config)
    export_kwargs: dict[str, Any] = {
        "collection": sampled_collection,
        "description": chunk.task_description,
        "folder": config.drive_folder,
        "fileNamePrefix": chunk.file_name_prefix,
        "fileFormat": "CSV",
        "priority": config.export_priority,
    }

    task = ee.batch.Export.table.toDrive(**export_kwargs)
    task.start()

    submitted_task = extract_submitted_task(
        task,
        destination_uri=f"drive://{config.drive_folder}/{chunk.drive_filename}",
    )
    LOGGER.debug(
        "phase=export_submit_response chunk_id=%s operation_name=%s task_id=%s",
        chunk.chunk_id,
        submitted_task.operation_name,
        submitted_task.task_id,
    )
    return submitted_task


__all__ = ["build_sampled_feature_collection", "submit_drive_export"]
