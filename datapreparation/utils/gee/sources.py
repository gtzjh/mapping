# 用途：
#   集中构造 Step6 各个 GEE source 的 ee.Image，并按配置顺序拼接 composite image。
# 流程：
#   1. 按 source_name 选择私有构图函数，构造单个 source image。
#   2. 在每个 source 内完成 filterDate/filterBounds/reduce/select/rename。
#   3. 多源场景下按 source_names 顺序 addBands，供一次性 reduce/export 全部 band。
#   4. 只在影像集合完全为空时回退到全 mask band schema；正常 mask 不再统一填 0。
#   5. 裁剪 tile 范围、设置投影与输出类型。
# 参考文档：
#   1. step6_new.md
#   2. Google Earth Engine ImageCollection / Terrain / Reducer
# 输入目录与命名：
#   1. 不直接读取本地目录；调用方传入 year、tile_geometry、projection。
# 输出目录与命名：
#   1. 无本地输出；返回已按 schema 重命名的 ee.Image。
# 用户可配置参数：
#   1. 无；source 选择和年份由上游模块传入。
# 重要说明：
#   1. 对外保留 build_source_image() 兼容旧接口，并新增 composite builder。
#   2. band 顺序必须与 schema.py 中的单源/多源 output columns 保持一致。
#   3. GSE 先按私有 canonical native band 顺序 select，再 rename 到导出列名。

from __future__ import annotations

from collections.abc import Callable, Sequence

import ee

from .schema import output_columns_for_source, validate_source_names

GSE_COLLECTION_ID = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
LANDSAT_EVI_COLLECTION_ID = "LANDSAT/COMPOSITES/C02/T1_L2_8DAY_EVI"
LANDSAT_BAI_COLLECTION_ID = "LANDSAT/COMPOSITES/C02/T1_L2_8DAY_BAI"
DYNAMIC_WORLD_COLLECTION_ID = "GOOGLE/DYNAMICWORLD/V1"
DEM_IMAGE_ID = "USGS/SRTMGL1_003"

GSE_FILL_VALUE = 0
LANDSAT_FILL_VALUE = 0
DYNAMIC_WORLD_FILL_VALUE = 0

GSE_START_MONTH_DAY = "-12-01"
GSE_END_MONTH_DAY = "-12-01"
YEAR_START_MONTH_DAY = "-01-01"
YEAR_END_MONTH_DAY = "-01-01"
LANDSAT_PERCENTILE = 95
_GSE_NATIVE_BANDS = tuple(f"A{i:02d}" for i in range(64))
_gse_band_count_checked = False

__all__ = ["build_composite_image", "build_source_image"]


def build_source_image(
    source_name: str,
    *,
    year: int,
    tile_geometry: ee.Geometry,
    projection: ee.Projection,
) -> ee.Image:
    """Build one Step6 source image with schema-aligned band names."""

    builders: dict[str, Callable[..., ee.Image]] = {
        "DEM": _build_dem_image,
        "GSE": _build_gse_image,
        "LandsatEVI": _build_landsat_evi_image,
        "LandsatBAI": _build_landsat_bai_image,
        "DynamicWorld": _build_dynamic_world_image,
    }
    if source_name not in builders:
        raise ValueError(f"Unsupported source: {source_name}")

    output_bands = output_columns_for_source(source_name)
    return builders[source_name](
        year=year,
        tile_geometry=tile_geometry,
        projection=projection,
        output_bands=output_bands,
    )


def build_composite_image(
    source_names: Sequence[str],
    *,
    year: int,
    tile_geometry: ee.Geometry,
    projection: ee.Projection,
) -> ee.Image:
    """Build one composite image by concatenating validated source images."""

    normalized_names = validate_source_names(source_names)
    composite_image: ee.Image | None = None

    for source_name in normalized_names:
        source_image = build_source_image(
            source_name,
            year=year,
            tile_geometry=tile_geometry,
            projection=projection,
        )
        if composite_image is None:
            composite_image = source_image
        else:
            composite_image = composite_image.addBands(source_image)

    if composite_image is None:  # pragma: no cover - guarded by validate_source_names
        raise ValueError("source_names must not be empty")
    return composite_image


def _build_dem_image(
    *,
    year: int,
    tile_geometry: ee.Geometry,
    projection: ee.Projection,
    output_bands: tuple[str, ...],
) -> ee.Image:
    del year
    if len(output_bands) != 3:
        raise ValueError(f"DEM output bands must contain 3 names: {output_bands!r}")

    elevation_band, slope_band, aspect_band = output_bands
    elevation = ee.Image(DEM_IMAGE_ID).select("elevation").rename(elevation_band)
    terrain_source = ee.Image(DEM_IMAGE_ID).select("elevation").reproject(projection)
    terrain = ee.Terrain.products(terrain_source).select(
        ["slope", "aspect"],
        [slope_band, aspect_band],
    )
    image = elevation.addBands(terrain)
    return _finalize_image(
        image,
        projection=projection,
        tile_geometry=tile_geometry,
        cast_type="float",
    )


def _build_gse_image(
    *,
    year: int,
    tile_geometry: ee.Geometry,
    projection: ee.Projection,
    output_bands: tuple[str, ...],
) -> ee.Image:
    _assert_gse_native_band_count()
    start_date, end_date = _gse_year_window(year)
    collection = (
        ee.ImageCollection(GSE_COLLECTION_ID)
        .filterDate(start_date, end_date)
        .filterBounds(tile_geometry)
    )
    computed_image = collection.mosaic().select(list(_GSE_NATIVE_BANDS)).rename(list(output_bands))
    image = _collection_backed_image(
        collection=collection,
        computed_image=computed_image,
        fallback_image=_constant_image(output_bands, GSE_FILL_VALUE),
    )
    return _finalize_image(
        image,
        projection=projection,
        tile_geometry=tile_geometry,
        cast_type="float",
    )


def _build_landsat_evi_image(
    *,
    year: int,
    tile_geometry: ee.Geometry,
    projection: ee.Projection,
    output_bands: tuple[str, ...],
) -> ee.Image:
    return _build_percentile_image(
        year=year,
        tile_geometry=tile_geometry,
        projection=projection,
        output_bands=output_bands,
        collection_id=LANDSAT_EVI_COLLECTION_ID,
        source_band="EVI",
        fill_value=LANDSAT_FILL_VALUE,
    )


def _build_landsat_bai_image(
    *,
    year: int,
    tile_geometry: ee.Geometry,
    projection: ee.Projection,
    output_bands: tuple[str, ...],
) -> ee.Image:
    return _build_percentile_image(
        year=year,
        tile_geometry=tile_geometry,
        projection=projection,
        output_bands=output_bands,
        collection_id=LANDSAT_BAI_COLLECTION_ID,
        source_band="BAI",
        fill_value=LANDSAT_FILL_VALUE,
    )


def _build_dynamic_world_image(
    *,
    year: int,
    tile_geometry: ee.Geometry,
    projection: ee.Projection,
    output_bands: tuple[str, ...],
) -> ee.Image:
    if len(output_bands) != 1:
        raise ValueError(
            "DynamicWorld output bands must contain exactly one name: "
            f"{output_bands!r}"
        )

    start_date, end_date = _year_window(year)
    collection = (
        ee.ImageCollection(DYNAMIC_WORLD_COLLECTION_ID)
        .filterDate(start_date, end_date)
        .filterBounds(tile_geometry)
        .select("label")
    )
    computed_image = collection.reduce(ee.Reducer.mode()).rename(output_bands[0])
    image = _collection_backed_image(
        collection=collection,
        computed_image=computed_image,
        fallback_image=_constant_image(output_bands, DYNAMIC_WORLD_FILL_VALUE),
    )
    return _finalize_image(
        image,
        projection=projection,
        tile_geometry=tile_geometry,
        cast_type="int16",
    )


def _build_percentile_image(
    *,
    year: int,
    tile_geometry: ee.Geometry,
    projection: ee.Projection,
    output_bands: tuple[str, ...],
    collection_id: str,
    source_band: str,
    fill_value: int,
) -> ee.Image:
    if len(output_bands) != 1:
        raise ValueError(
            "Percentile sources must contain exactly one output band name: "
            f"{output_bands!r}"
        )

    start_date, end_date = _year_window(year)
    collection = (
        ee.ImageCollection(collection_id)
        .filterDate(start_date, end_date)
        .filterBounds(tile_geometry)
        .select(source_band)
    )
    computed_image = collection.reduce(
        ee.Reducer.percentile([LANDSAT_PERCENTILE])
    ).rename(output_bands[0])
    image = _collection_backed_image(
        collection=collection,
        computed_image=computed_image,
        fallback_image=_constant_image(output_bands, fill_value),
    )
    return _finalize_image(
        image,
        projection=projection,
        tile_geometry=tile_geometry,
        cast_type="float",
    )


def _collection_backed_image(
    *,
    collection: ee.ImageCollection,
    computed_image: ee.Image,
    fallback_image: ee.Image,
) -> ee.Image:
    # 集合为空时返回常量影像，避免空 reduce 让点位整块失去可采样 band。
    return ee.Image(
        ee.Algorithms.If(
            collection.size().gt(0),
            computed_image,
            fallback_image,
        )
    )


def _constant_image(output_bands: tuple[str, ...], fill_value: int) -> ee.Image:
    band_values = [fill_value] * len(output_bands)
    fallback = ee.Image.constant(band_values).rename(list(output_bands))
    return fallback.updateMask(ee.Image.constant([0] * len(output_bands)))


def _finalize_image(
    image: ee.Image,
    *,
    projection: ee.Projection,
    tile_geometry: ee.Geometry,
    cast_type: str,
) -> ee.Image:
    # 保留原始 mask，仅在集合完全为空时由 fallback image 提供 band schema。
    image = image.clip(tile_geometry)
    if cast_type == "float":
        image = image.toFloat()
    elif cast_type == "int16":
        image = image.toInt16()
    else:  # pragma: no cover - private helper guard
        raise ValueError(f"Unsupported cast_type: {cast_type}")
    return image.setDefaultProjection(projection)


def _year_window(year: int) -> tuple[str, str]:
    """Return the half-open calendar-year window [year-01-01, year+1-01-01)."""

    normalized_year = int(year)
    return (
        f"{normalized_year}{YEAR_START_MONTH_DAY}",
        f"{normalized_year + 1}{YEAR_END_MONTH_DAY}",
    )


def _gse_year_window(year: int) -> tuple[str, str]:
    """Return the GSE annual window [year-1-12-01, year-12-01)."""

    normalized_year = int(year)
    return (
        f"{normalized_year - 1}{GSE_START_MONTH_DAY}",
        f"{normalized_year}{GSE_END_MONTH_DAY}",
    )


def _assert_gse_native_band_count(native_band_count: int | None = None) -> None:
    """Assert the local GSE native-band contract once per process."""

    global _gse_band_count_checked
    if _gse_band_count_checked:
        return

    observed_count = len(_GSE_NATIVE_BANDS) if native_band_count is None else int(native_band_count)
    expected_count = len(output_columns_for_source("GSE"))
    if observed_count != expected_count:
        raise ValueError(
            f"GSE native band count mismatch: expected {expected_count}, got {observed_count}"
        )
    _gse_band_count_checked = True
