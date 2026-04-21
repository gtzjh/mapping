from collections.abc import Sequence
from typing import Any

import ee
from tenacity import Retrying, stop_after_attempt, wait_fixed


EMBEDDING_COLUMNS = [f"A{i:02d}" for i in range(64)]
FEATURE_COLUMNS = EMBEDDING_COLUMNS + [
    "EVI",
    "BAI",
    "LAND",
    "DEM",
]

SAMPLE_SCALE = 10
FILL_VALUE = -9999
FALLBACK_SCALAR_VALUE = 0

LANDSAT_PERCENTILES = (95,)


# =================================================================================================
# 采样
# =================================================================================================
def _get_info_with_retry(
    feature_collection: ee.FeatureCollection,
    retry_attempts: int = 3,
    retry_wait_seconds: float = 1.0,
) -> dict[str, Any]:
    """对 getInfo 增加轻量重试，缓解偶发网络波动。"""
    for attempt in Retrying(
        stop=stop_after_attempt(retry_attempts),
        wait=wait_fixed(retry_wait_seconds),
        reraise=True,
    ):
        with attempt:
            return feature_collection.getInfo()
    raise RuntimeError("unreachable")


def _build_projection(
    utm_epsg: int,
    scale: int = SAMPLE_SCALE,
) -> ee.Projection:
    """构建给定 EPSG 与 scale 的投影对象。"""
    return ee.Projection(f"EPSG:{utm_epsg}").atScale(scale)


def _build_masked_constant_image(
    fill_values: int | Sequence[int],
    band_names: str | list[str],
    empty_mask_value: int = FALLBACK_SCALAR_VALUE,
) -> ee.Image:
    """构建一个整体被 mask 掉的回退影像。"""
    return ee.Image.constant(fill_values).rename(band_names).updateMask(
        ee.Image.constant(empty_mask_value)
    )


def _build_date_range(
    year: int,
    start_month_day: str,
    end_month_day: str,
    start_year_offset: int,
    end_year_offset: int,
) -> tuple[str, str]:
    """根据年份与偏移构建起止日期。"""
    start_date = f"{year + start_year_offset}{start_month_day}"
    end_date = f"{year + end_year_offset}{end_month_day}"
    return start_date, end_date


def _load_percentile_image(
    year: int,
    chunk_bounds: ee.Geometry,
    utm_epsg: int,
    collection_id: str,
    source_band: str,
    output_band: str,
    start_month_day: str = "-01-01",
    end_month_day: str = "-01-01",
    start_year_offset: int = 0,
    end_year_offset: int = 1,
    collection_non_empty_threshold: int = 0,
    percentiles: Sequence[int] = LANDSAT_PERCENTILES,
) -> ee.Image:
    """加载指定波段的百分位数影像。"""
    start_date, end_date = _build_date_range(
        year,
        start_month_day,
        end_month_day,
        start_year_offset,
        end_year_offset,
    )
    collection = (
        ee.ImageCollection(collection_id)
        .filterDate(start_date, end_date)
        .filterBounds(chunk_bounds)
        .select(source_band)
    )
    computed = collection.reduce(ee.Reducer.percentile(list(percentiles))).rename(
        output_band
    )
    fallback = _build_masked_constant_image(FALLBACK_SCALAR_VALUE, output_band)
    image = ee.Image(
        ee.Algorithms.If(
            collection.size().gt(collection_non_empty_threshold),
            computed,
            fallback,
        )
    )
    projection = _build_projection(utm_epsg)
    return image.unmask(FILL_VALUE).toFloat().setDefaultProjection(projection)

def sample_composite(
    chunk_bounds: ee.Geometry,
    feature_collection: ee.FeatureCollection,
    year: int,
    utm_epsg: int,
    tile_scale: int,
    sample_scale: int = SAMPLE_SCALE,
    include_sample_geometries: bool = False,
) -> dict[str, Any]:
    """在合成影像上执行 sampleRegions 并返回 GEE getInfo 原始结果。"""
    composite_image = build_composite(year, chunk_bounds, utm_epsg)
    sampled_fc = composite_image.sampleRegions(
        collection=feature_collection,
        scale=sample_scale,
        projection=_build_projection(utm_epsg, sample_scale),
        tileScale=tile_scale,
        geometries=include_sample_geometries,
    )
    return _get_info_with_retry(sampled_fc)
# =================================================================================================


# =================================================================================================
# 合成影像
# =================================================================================================
def build_composite(year: int, chunk_bounds: ee.Geometry, utm_epsg: int) -> ee.Image:
    """按年份和 chunk 局部范围构建合并影像。"""
    embedding = _load_GSE(year, chunk_bounds, utm_epsg)
    evi = _load_Landsat_EVI(year, chunk_bounds, utm_epsg)
    bai = _load_Landsat_BAI(year, chunk_bounds, utm_epsg)
    dw = _load_Dynamic_World(year, chunk_bounds, utm_epsg)
    dem = _load_DEM(chunk_bounds, utm_epsg)
    return embedding.addBands(evi).addBands(bai).addBands(dw).addBands(dem)


def _load_GSE(
    year: int,
    chunk_bounds: ee.Geometry,
    utm_epsg: int,
    collection_id: str = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL",
    start_month_day: str = "-12-01",
    end_month_day: str = "-12-01",
    start_year_offset: int = -1,
    end_year_offset: int = 0,
    collection_non_empty_threshold: int = 0,
    fallback_fill_values: tuple[int, ...] = tuple(
        FALLBACK_SCALAR_VALUE for _ in EMBEDDING_COLUMNS
    ),
) -> ee.Image:
    """加载 GSE 卫星影像年度嵌入特征。"""
    start_date, end_date = _build_date_range(
        year,
        start_month_day,
        end_month_day,
        start_year_offset,
        end_year_offset,
    )
    collection = (
        ee.ImageCollection(collection_id)
        .filterDate(start_date, end_date)
        .filterBounds(chunk_bounds)
    )
    computed = collection.mosaic().rename(EMBEDDING_COLUMNS)
    fallback = _build_masked_constant_image(
        fallback_fill_values,
        EMBEDDING_COLUMNS,
    )
    image = ee.Image(
        ee.Algorithms.If(
            collection.size().gt(collection_non_empty_threshold),
            computed,
            fallback,
        )
    )
    projection = _build_projection(utm_epsg)
    return image.unmask(FILL_VALUE).toFloat().setDefaultProjection(projection)


def _load_Landsat_EVI(
    year: int,
    chunk_bounds: ee.Geometry,
    utm_epsg: int,
    collection_id: str = "LANDSAT/COMPOSITES/C02/T1_L2_8DAY_EVI",
    source_band: str = "EVI",
    output_band: str = "EVI",
    start_month_day: str = "-01-01",
    end_month_day: str = "-01-01",
    start_year_offset: int = 0,
    end_year_offset: int = 1,
    collection_non_empty_threshold: int = 0,
    percentiles: Sequence[int] = LANDSAT_PERCENTILES,
) -> ee.Image:
    """加载 Landsat EVI 百分位数影像。"""
    return _load_percentile_image(
        year=year,
        chunk_bounds=chunk_bounds,
        utm_epsg=utm_epsg,
        collection_id=collection_id,
        source_band=source_band,
        output_band=output_band,
        start_month_day=start_month_day,
        end_month_day=end_month_day,
        start_year_offset=start_year_offset,
        end_year_offset=end_year_offset,
        collection_non_empty_threshold=collection_non_empty_threshold,
        percentiles=percentiles,
    )


def _load_Landsat_BAI(
    year: int,
    chunk_bounds: ee.Geometry,
    utm_epsg: int,
    collection_id: str = "LANDSAT/COMPOSITES/C02/T1_L2_8DAY_BAI",
    source_band: str = "BAI",
    output_band: str = "BAI",
    start_month_day: str = "-01-01",
    end_month_day: str = "-01-01",
    start_year_offset: int = 0,
    end_year_offset: int = 1,
    collection_non_empty_threshold: int = 0,
    percentiles: Sequence[int] = LANDSAT_PERCENTILES,
) -> ee.Image:
    """加载 Landsat BAI 百分位数影像。"""
    return _load_percentile_image(
        year=year,
        chunk_bounds=chunk_bounds,
        utm_epsg=utm_epsg,
        collection_id=collection_id,
        source_band=source_band,
        output_band=output_band,
        start_month_day=start_month_day,
        end_month_day=end_month_day,
        start_year_offset=start_year_offset,
        end_year_offset=end_year_offset,
        collection_non_empty_threshold=collection_non_empty_threshold,
        percentiles=percentiles,
    )


def _load_Dynamic_World(
    year: int,
    chunk_bounds: ee.Geometry,
    utm_epsg: int,
    collection_id: str = "GOOGLE/DYNAMICWORLD/V1",
    source_band: str = "label",
    output_band: str = "LAND",
    start_month_day: str = "-01-01",
    end_month_day: str = "-01-01",
    start_year_offset: int = 0,
    end_year_offset: int = 1,
    collection_non_empty_threshold: int = 0,
) -> ee.Image:
    """加载 Dynamic World 地类众数标签影像。"""
    start_date, end_date = _build_date_range(
        year,
        start_month_day,
        end_month_day,
        start_year_offset,
        end_year_offset,
    )
    collection = (
        ee.ImageCollection(collection_id)
        .filterDate(start_date, end_date)
        .filterBounds(chunk_bounds)
        .select(source_band)
    )
    computed = collection.reduce(ee.Reducer.mode()).rename(output_band)
    fallback = _build_masked_constant_image(FALLBACK_SCALAR_VALUE, output_band)
    image = ee.Image(
        ee.Algorithms.If(
            collection.size().gt(collection_non_empty_threshold),
            computed,
            fallback,
        )
    )
    projection = _build_projection(utm_epsg)
    return image.unmask(FILL_VALUE).toInt16().setDefaultProjection(projection)


def _load_DEM(
    chunk_bounds: ee.Geometry,
    utm_epsg: int,
    dem_scale: int = 30,
    image_id: str = "USGS/SRTMGL1_003",
    source_band: str = "elevation",
    output_band: str = "DEM",
) -> ee.Image:
    """加载 SRTM DEM 高程影像。"""
    image = (
        ee.Image(image_id)
        .select(source_band)
        .rename(output_band)
        .clip(chunk_bounds)
    )
    projection = _build_projection(utm_epsg, dem_scale)
    return image.unmask(FILL_VALUE).toFloat().setDefaultProjection(projection)
# =================================================================================================