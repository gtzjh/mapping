# 用途：
#   提供 Step6 项目专用的 Earth Engine image_builder，供 GEEcrawler 调用。
# 流程：
#   1. build_step6_image() 按 source_names 逐个构造 ee.Image。
#   2. 每个 source 内完成 collection 过滤、reduce/select/rename 和投影设置。
#   3. 将多个 source image 合并为一个带最终 band 名的 ee.Image。
# 参考文档：
#   1. step6_readme.md
#   2. Google Earth Engine ImageCollection / Terrain / Reducer
# 输入目录与命名：
#   1. 不读取本地文件；调用方传入 year、region、projection。
# 输出目录与命名：
#   1. 无本地输出；返回给 GEEcrawler 的 ee.Image。
# 用户可配置参数：
#   1. DEFAULT_SOURCE_NAMES 与本文件顶部的 collection id、band 名、日期窗口常量。
# 重要说明：
#   1. 本文件是项目层 source 逻辑，不属于通用 datapreparation.gee 包。
#   2. 修改 source 逻辑或输出 band 时，调用方应同步更新 crawl_name 或使用新的 progress 日志。

from __future__ import annotations

from collections.abc import Sequence

import ee

# 默认 Step6 source 顺序；可在 step6_fetch_GEE.py 中通过 functools.partial 覆盖。
DEFAULT_SOURCE_NAMES = ("GSE", "LandsatEVI", "LandsatBAI", "DynamicWorld", "DEM")

# Earth Engine 数据集 ID。
GSE_COLLECTION_ID = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
LANDSAT_EVI_COLLECTION_ID = "LANDSAT/COMPOSITES/C02/T1_L2_8DAY_EVI"
LANDSAT_BAI_COLLECTION_ID = "LANDSAT/COMPOSITES/C02/T1_L2_8DAY_BAI"
DYNAMIC_WORLD_COLLECTION_ID = "GOOGLE/DYNAMICWORLD/V1"
DEM_IMAGE_ID = "USGS/SRTMGL1_003"

# 输出 band 名；必须是最终导出列名。
SOURCE_OUTPUT_COLUMNS = {
    "GSE": tuple(f"A{i:02d}" for i in range(64)),
    "LandsatEVI": ("EVI",),
    "LandsatBAI": ("BAI",),
    "DynamicWorld": ("LAND",),
    "DEM": ("DEM", "SLOPE", "ASPECT"),
}

# 日期窗口和 reducer 参数。
GSE_START_MONTH_DAY = "-12-01"
GSE_END_MONTH_DAY = "-12-01"
YEAR_START_MONTH_DAY = "-01-01"
YEAR_END_MONTH_DAY = "-01-01"
LANDSAT_PERCENTILE = 95

_GSE_NATIVE_BANDS = tuple(f"A{i:02d}" for i in range(64))
_gse_band_count_checked = False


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
    if source_name == "DEM":
        return _build_dem_image(year=year, region=region, projection=projection)
    if source_name == "GSE":
        return _build_gse_image(year=year, region=region, projection=projection)
    if source_name == "LandsatEVI":
        return _build_percentile_image(
            year=year,
            region=region,
            projection=projection,
            collection_id=LANDSAT_EVI_COLLECTION_ID,
            source_band="EVI",
            output_band="EVI",
        )
    if source_name == "LandsatBAI":
        return _build_percentile_image(
            year=year,
            region=region,
            projection=projection,
            collection_id=LANDSAT_BAI_COLLECTION_ID,
            source_band="BAI",
            output_band="BAI",
        )
    if source_name == "DynamicWorld":
        return _build_dynamic_world_image(
            year=year, region=region, projection=projection
        )
    raise ValueError(f"Unsupported Step6 source: {source_name}")


def _build_dem_image(
    *,
    year: int,
    region: ee.Geometry,
    projection: ee.Projection,
) -> ee.Image:
    del year
    elevation = ee.Image(DEM_IMAGE_ID).select("elevation").rename("DEM")
    terrain_source = ee.Image(DEM_IMAGE_ID).select("elevation").reproject(projection)
    terrain = ee.Terrain.products(terrain_source).select(
        ["slope", "aspect"], ["SLOPE", "ASPECT"]
    )
    return _finalize_image(
        elevation.addBands(terrain),
        projection=projection,
        region=region,
        cast_type="float",
    )


def _build_gse_image(
    *,
    year: int,
    region: ee.Geometry,
    projection: ee.Projection,
) -> ee.Image:
    _assert_gse_native_band_count()
    start_date, end_date = _gse_year_window(year)
    collection = (
        ee.ImageCollection(GSE_COLLECTION_ID)
        .filterDate(start_date, end_date)
        .filterBounds(region)
    )
    image = (
        collection.mosaic()
        .select(list(_GSE_NATIVE_BANDS))
        .rename(list(SOURCE_OUTPUT_COLUMNS["GSE"]))
    )
    return _finalize_image(
        image, projection=projection, region=region, cast_type="float"
    )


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


def _gse_year_window(year: int) -> tuple[str, str]:
    normalized_year = int(year)
    return (
        f"{normalized_year - 1}{GSE_START_MONTH_DAY}",
        f"{normalized_year}{GSE_END_MONTH_DAY}",
    )


def _assert_gse_native_band_count(native_band_count: int | None = None) -> None:
    global _gse_band_count_checked
    if _gse_band_count_checked:
        return

    observed_count = (
        len(_GSE_NATIVE_BANDS) if native_band_count is None else int(native_band_count)
    )
    expected_count = len(SOURCE_OUTPUT_COLUMNS["GSE"])
    if observed_count != expected_count:
        raise ValueError(
            f"GSE native band count mismatch: expected {expected_count}, got {observed_count}"
        )
    _gse_band_count_checked = True


__all__ = [
    "DEFAULT_SOURCE_NAMES",
    "SOURCE_OUTPUT_COLUMNS",
    "build_step6_image",
]
