# 用途：
#   提供 Step6 项目专用的 Earth Engine image_builder，供 GEEcrawler 调用。
# 流程：
#   1. build_step6_image() 按 source_names 逐个构造 ee.Image。
#   2. 每个 source 内完成 collection 过滤、reduce/select/rename 和投影设置。
#   3. 将多个 source image 合并为一个带最终 band 名的 ee.Image。
# 参考文档：
#   1. docs/dev/datapreparation_step6.md
#   2. Google Earth Engine ImageCollection / Reducer
# 输入目录与命名：
#   1. 不读取本地文件；调用方传入 year、region、projection。
# 输出目录与命名：
#   1. 无本地输出；返回给 GEEcrawler 的 ee.Image。
# 用户可配置参数：
#   1. DEFAULT_SOURCE_NAMES 与本文件顶部的 collection id、band 名、日期窗口常量。
# 重要说明：
#   1. 本文件是项目层 source 逻辑，不属于通用 datapreparation.gee 包。
#   2. 当前活跃 source：LandsatEVI、DynamicWorld。

from __future__ import annotations

from collections.abc import Sequence

import ee

# 默认 Step6 source 顺序；可在 step6_fetch_GEE.py 中通过 functools.partial 覆盖。
DEFAULT_SOURCE_NAMES = ("LandsatEVI", "DynamicWorld")

# Earth Engine 数据集 ID。
LANDSAT_EVI_COLLECTION_ID = "LANDSAT/COMPOSITES/C02/T1_L2_8DAY_EVI"
DYNAMIC_WORLD_COLLECTION_ID = "GOOGLE/DYNAMICWORLD/V1"

# 输出 band 名；必须是最终导出列名。
SOURCE_OUTPUT_COLUMNS = {
    "LandsatEVI": ("EVI",),
    "DynamicWorld": ("LAND",),
}

# 日期窗口和 reducer 参数。
YEAR_START_MONTH_DAY = "-01-01"
YEAR_END_MONTH_DAY = "-01-01"
LANDSAT_PERCENTILE = 95


def build_step6_image(
    *,
    year: int,
    region: ee.Geometry,
    projection: ee.Projection,
    source_names: Sequence[str] = DEFAULT_SOURCE_NAMES,
) -> ee.Image:
    """Build the project Step6 composite image for one chunk."""

    normalized_names = _validate_source_names(source_names)
    source_images = [
        _build_source_image(
            source_name,
            year=year,
            region=region,
            projection=projection,
        )
        for source_name in normalized_names
    ]
    return ee.Image.cat(source_images)


def _build_source_image(
    source_name: str,
    *,
    year: int,
    region: ee.Geometry,
    projection: ee.Projection,
) -> ee.Image:
    if source_name == "LandsatEVI":
        return _build_percentile_image(
            year=year,
            region=region,
            projection=projection,
            collection_id=LANDSAT_EVI_COLLECTION_ID,
            source_band="EVI",
            output_band="EVI",
        )
    if source_name == "DynamicWorld":
        return _build_dynamic_world_image(
            year=year, region=region, projection=projection
        )
    raise ValueError(f"Unsupported Step6 source: {source_name}")


def _build_percentile_image(
    *,
    year: int,
    region: ee.Geometry,
    projection: ee.Projection,
    collection_id: str,
    source_band: str,
    output_band: str,
) -> ee.Image:
    start_date, end_date = _year_window(year)
    collection = (
        ee.ImageCollection(collection_id)
        .filterDate(start_date, end_date)
        .filterBounds(region)
        .select(source_band)
    )
    image = collection.reduce(ee.Reducer.percentile([LANDSAT_PERCENTILE])).rename(
        output_band
    )
    return _finalize_image(
        image, projection=projection, region=region, cast_type="float"
    )


def _build_dynamic_world_image(
    *,
    year: int,
    region: ee.Geometry,
    projection: ee.Projection,
) -> ee.Image:
    start_date, end_date = _year_window(year)
    collection = (
        ee.ImageCollection(DYNAMIC_WORLD_COLLECTION_ID)
        .filterDate(start_date, end_date)
        .filterBounds(region)
        .select("label")
    )
    image = collection.reduce(ee.Reducer.mode()).rename("LAND")
    return _finalize_image(
        image, projection=projection, region=region, cast_type="int16"
    )


def _finalize_image(
    image: ee.Image,
    *,
    projection: ee.Projection,
    region: ee.Geometry,
    cast_type: str,
) -> ee.Image:
    image = image.clip(region)
    if cast_type == "float":
        image = image.toFloat()
    elif cast_type == "int16":
        image = image.toInt16()
    else:
        raise ValueError(f"Unsupported cast_type: {cast_type}")
    return image.setDefaultProjection(projection)


def _validate_source_names(source_names: Sequence[str]) -> tuple[str, ...]:
    if isinstance(source_names, str) or not isinstance(source_names, Sequence):
        raise ValueError("source_names must be a sequence of strings")
    if not source_names:
        raise ValueError("source_names must not be empty")

    normalized: list[str] = []
    seen: set[str] = set()
    for source_name in source_names:
        if not isinstance(source_name, str):
            raise ValueError("source_names must contain only strings")
        cleaned = source_name.strip()
        if cleaned not in SOURCE_OUTPUT_COLUMNS:
            raise ValueError(f"Unsupported Step6 source: {source_name}")
        if cleaned in seen:
            raise ValueError(f"Duplicate Step6 source: {cleaned}")
        normalized.append(cleaned)
        seen.add(cleaned)
    return tuple(normalized)


def _year_window(year: int) -> tuple[str, str]:
    normalized_year = int(year)
    return (
        f"{normalized_year}{YEAR_START_MONTH_DAY}",
        f"{normalized_year + 1}{YEAR_END_MONTH_DAY}",
    )


__all__ = [
    "DEFAULT_SOURCE_NAMES",
    "SOURCE_OUTPUT_COLUMNS",
    "build_step6_image",
]
