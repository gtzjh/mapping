"""
GEE 特征提取模块 - 定义要获取的数据源和特征规格。

本模块独立于数据采样流水线，定义了从 Google Earth Engine 中要提取的所有特征，
包括 GSE embedding、Landsat EVI/BAI、Dynamic World 地类标签等。

增加新的 GEE 数据源时，只需在此模块中修改特征定义，无需改动 step6_fetch_GSE_V2.py 的流水线逻辑。
"""

from __future__ import annotations

import ee


FEATURE_FILL_VALUE = -9999
GSE_SAMPLE_SCALE = 10

EMBEDDING_FEATURE_COLUMNS = [f"A{i:02d}" for i in range(64)]
EXTRA_FEATURE_COLUMNS = ["landsat_evi_p95", "landsat_bai", "dynamic_world_label"]
FEATURE_COLUMNS = EMBEDDING_FEATURE_COLUMNS + EXTRA_FEATURE_COLUMNS

BAND_TO_COLUMN = {
    "EVI_p95": "landsat_evi_p95",
    "BAI": "landsat_bai",
    "label_mode": "dynamic_world_label",
}


def _finalize_sampling_image(
    image: ee.Image,
    *,
    utm_epsg: int,
    is_categorical: bool = False,
) -> ee.Image:
    """在采样前补齐掩码值并设置统一投影，避免 sampleRegions 因掩码丢样本。

    Args:
        image: 要处理的 GEE 影像对象。
        utm_epsg: 目标 UTM 投影的 EPSG 编码。
        is_categorical: 是否为分类数据（地类标签）。

    Returns:
        设置了投影和掩码填充的 GEE 影像。
    """
    filled = image.unmask(FEATURE_FILL_VALUE)
    filled = filled.toInt16() if is_categorical else filled.toFloat()
    projection = ee.Projection(f"EPSG:{utm_epsg}").atScale(GSE_SAMPLE_SCALE)
    return filled.setDefaultProjection(projection)


def _load_or_fallback(
    collection_id: str,
    date_start: str,
    date_end: str,
    chunk_bounds: ee.Geometry,
    output_bands: str | list[str],
    utm_epsg: int,
    *,
    select_bands: str | list[str] | None = None,
    reducer: ee.Reducer | None = None,
    is_categorical: bool = False,
) -> ee.Image:
    """加载影像集合并 reduce，若集合为空则返回全掩码占位影像。

    此函数抽象了 GEE 影像集合加载的通用模式：日期过滤、边界过滤、波段选择、
    缩减操作（如百分位数、众数）。若数据缺失，返回空掩码影像以支持断点续跑。

    Args:
        collection_id: GEE 影像集合的标识符（如 "LANDSAT/COMPOSITES/C02/T1_L2_8DAY_EVI"）。
        date_start: 查询起始日期（YYYY-MM-DD 格式）。
        date_end: 查询结束日期（YYYY-MM-DD 格式）。
        chunk_bounds: 查询空间范围，GEE Geometry 对象。
        output_bands: 输出波段名称，字符串或列表。
        utm_epsg: 目标 UTM 投影的 EPSG 编码。
        select_bands: 从集合中选择的波段，默认不选择特定波段。
        reducer: 缩减器（如 ee.Reducer.percentile([95])），若为 None 则使用 mosaic。
        is_categorical: 是否为分类数据，影响最终的数据类型转换。

    Returns:
        处理后的 GEE 影像，已补齐掩码值和投影。
    """
    collection = (
        ee.ImageCollection(collection_id)
        .filterDate(date_start, date_end)
        .filterBounds(chunk_bounds)
    )
    if select_bands is not None:
        collection = collection.select(select_bands)

    fallback_values = [0] * len(output_bands) if isinstance(output_bands, list) else 0

    if reducer is not None:
        computed = collection.reduce(reducer).rename(output_bands)
    else:
        computed = collection.mosaic().rename(output_bands)

    fallback = ee.Image.constant(fallback_values).rename(output_bands).updateMask(ee.Image.constant(0))
    image = ee.Image(ee.Algorithms.If(collection.size().gt(0), computed, fallback))
    return _finalize_sampling_image(image, utm_epsg=utm_epsg, is_categorical=is_categorical)


def build_chunk_composite(year: int, chunk_bounds: ee.Geometry, utm_epsg: int) -> ee.Image:
    """按年份和 chunk 局部范围构建 67 波段合并影像。

    本函数组织了数据获取策略，一次加载 4 种数据源：
    - GSE embedding: 64 个波段（年度 GSE 卫星影像嵌入）
    - Landsat EVI: 95 百分位数（植被指数）
    - Landsat BAI: 95 百分位数（燃烧指数）
    - Dynamic World: 众数地类标签（地表分类）

    扩展特征时，在此函数中添加新的 _load_or_fallback() 调用，
    同时更新 EXTRA_FEATURE_COLUMNS 和 BAND_TO_COLUMN。

    Args:
        year: 数据获取的年份。
        chunk_bounds: 查询空间范围，GEE Geometry 对象。
        utm_epsg: 目标 UTM 投影的 EPSG 编码。

    Returns:
        包含所有波段的合并 GEE 影像，共 67 个波段。
    """
    gse_image = _load_or_fallback(
        "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL",
        f"{year - 1}-12-01", f"{year}-12-01",
        chunk_bounds, EMBEDDING_FEATURE_COLUMNS, utm_epsg,
    )
    evi_image = _load_or_fallback(
        "LANDSAT/COMPOSITES/C02/T1_L2_8DAY_EVI",
        f"{year}-01-01", f"{year + 1}-01-01",
        chunk_bounds, "EVI_p95", utm_epsg,
        select_bands="EVI", reducer=ee.Reducer.percentile([95]),
    )
    bai_image = _load_or_fallback(
        "LANDSAT/COMPOSITES/C02/T1_L2_8DAY_BAI",
        f"{year}-01-01", f"{year + 1}-01-01",
        chunk_bounds, "BAI", utm_epsg,
        select_bands="BAI", reducer=ee.Reducer.percentile([95]),
    )
    dynamic_world_image = _load_or_fallback(
        "GOOGLE/DYNAMICWORLD/V1",
        f"{year}-01-01", f"{year + 1}-01-01",
        chunk_bounds, "label_mode", utm_epsg,
        select_bands="label", reducer=ee.Reducer.mode(), is_categorical=True,
    )
    return gse_image.addBands(evi_image).addBands(bai_image).addBands(dynamic_world_image)
