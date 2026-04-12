from typing import Any

import ee
import pandas as pd
from tenacity import retry, stop_after_attempt, wait_fixed


EMBEDDING_COLUMNS = [f"A{i:02d}" for i in range(64)]
FEATURE_COLUMNS = EMBEDDING_COLUMNS + ["landsat_evi_p95", "landsat_bai", "dynamic_world_label"]

SAMPLE_SCALE = 10
FILL_VALUE = -9999


# =================================================================================================
# 采样
# =================================================================================================
@retry(
    stop=stop_after_attempt(3),
    wait=wait_fixed(1.0),
    reraise=True,
)
def _get_info_with_retry(feature_collection: ee.FeatureCollection) -> dict[str, Any]:
    """对 getInfo 增加轻量重试，缓解偶发网络波动。"""
    return feature_collection.getInfo()

def sample_composite(
    chunk_bounds: ee.Geometry,
    feature_collection: ee.FeatureCollection,
    year: int,
    utm_epsg: int,
    tile_scale: int,
) -> dict[str, Any]:
    """在合成影像上执行 sampleRegions 并返回 GEE getInfo 原始结果。

    Args:
        chunk_bounds: 用于构建年度合成影像的局部范围。
        feature_collection: 待采样的点位 FeatureCollection。
        year: 数据年份，用于选择时间窗口。
        utm_epsg: 目标 UTM 投影的 EPSG 编码。
        tile_scale: GEE sampleRegions 的 tileScale 参数。

    Returns:
        GEE getInfo() 原始返回值
    """
    # 合成影像
    composite_image = build_composite(year, chunk_bounds, utm_epsg)

    # 对影像采样
    sampled_fc = composite_image.sampleRegions(
        collection=feature_collection,
        scale=SAMPLE_SCALE,
        projection=ee.Projection(f"EPSG:{utm_epsg}").atScale(SAMPLE_SCALE),
        tileScale=tile_scale,
        geometries=False,
    )
    return _get_info_with_retry(sampled_fc)
# =================================================================================================


# =================================================================================================
# 合成影像
# =================================================================================================
def build_composite(year: int, chunk_bounds: ee.Geometry, utm_epsg: int) -> ee.Image:
    """按年份和 chunk 局部范围构建 67 波段合并影像。

    本函数组织了数据获取策略，一次加载 4 种数据源，各自独立加载：
    - GSE embedding: 64 个波段（年度 GSE 卫星影像嵌入）
    - Landsat EVI: 95 百分位数（植被指数）
    - Landsat BAI: 95 百分位数（燃烧指数）
    - Dynamic World: 众数地类标签（地表分类）

    扩展特征时，只需新增 _load_xxx 函数并在此处 .addBands()，互不干扰。

    Args:
        year: 数据获取的年份。
        chunk_bounds: 查询空间范围，GEE Geometry 对象。
        utm_epsg: 目标 UTM 投影的 EPSG 编码。

    Returns:
        包含所有波段的合并 GEE 影像，共 67 个波段。
    """
    embedding = _load_GSE(year, chunk_bounds, utm_epsg)
    evi = _load_Landsat_EVI(year, chunk_bounds, utm_epsg)
    bai = _load_Landsat_BAI(year, chunk_bounds, utm_epsg)
    dw = _load_Dynamic_World(year, chunk_bounds, utm_epsg)
    return embedding.addBands(evi).addBands(bai).addBands(dw)


def _load_GSE(year: int, chunk_bounds: ee.Geometry, utm_epsg: int) -> ee.Image:
    """加载 GSE 卫星影像年度嵌入特征（64 个波段）。

    Args:
        year: 数据年份。
        chunk_bounds: 查询空间范围。
        utm_epsg: 目标 UTM 投影编码。

    Returns:
        命名为 A00-A63 的 GEE 影像。
    """
    # 不要把这段逻辑再次抽象成公共函数；该数据源的时间窗、波段命名和回退策略需要在这里就地维护。
    collection = (
        ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
        .filterDate(f"{year - 1}-12-01", f"{year}-12-01")
        .filterBounds(chunk_bounds)
    )
    computed = collection.mosaic().rename(EMBEDDING_COLUMNS)
    fallback = ee.Image.constant([0] * len(EMBEDDING_COLUMNS)).rename(EMBEDDING_COLUMNS)
    fallback = fallback.updateMask(ee.Image.constant(0))
    image = ee.Image(ee.Algorithms.If(collection.size().gt(0), computed, fallback))
    projection = ee.Projection(f"EPSG:{utm_epsg}").atScale(SAMPLE_SCALE)
    return image.unmask(FILL_VALUE).toFloat().setDefaultProjection(projection)


def _load_Landsat_EVI(year: int, chunk_bounds: ee.Geometry, utm_epsg: int) -> ee.Image:
    """加载 Landsat EVI 95 百分位数（植被指数）。

    Args:
        year: 数据年份。
        chunk_bounds: 查询空间范围。
        utm_epsg: 目标 UTM 投影编码。

    Returns:
        命名为 landsat_evi_p95 的 GEE 影像。
    """
    # 不要把这段逻辑再次抽象成公共函数；该数据源的时间窗、波段选择、reducer 和输出命名需要在这里显式维护。
    collection = (
        ee.ImageCollection("LANDSAT/COMPOSITES/C02/T1_L2_8DAY_EVI")
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .filterBounds(chunk_bounds)
        .select("EVI")
    )
    computed = collection.reduce(ee.Reducer.percentile([95])).rename("landsat_evi_p95")
    fallback = ee.Image.constant(0).rename("landsat_evi_p95").updateMask(ee.Image.constant(0))
    image = ee.Image(ee.Algorithms.If(collection.size().gt(0), computed, fallback))
    projection = ee.Projection(f"EPSG:{utm_epsg}").atScale(SAMPLE_SCALE)
    return image.unmask(FILL_VALUE).toFloat().setDefaultProjection(projection)


def _load_Landsat_BAI(year: int, chunk_bounds: ee.Geometry, utm_epsg: int) -> ee.Image:
    """加载 Landsat BAI 95 百分位数（燃烧指数）。

    Args:
        year: 数据年份。
        chunk_bounds: 查询空间范围。
        utm_epsg: 目标 UTM 投影编码。

    Returns:
        命名为 landsat_bai 的 GEE 影像。
    """
    # 不要把这段逻辑再次抽象成公共函数；该数据源的时间窗、波段选择、reducer 和输出命名需要在这里显式维护。
    collection = (
        ee.ImageCollection("LANDSAT/COMPOSITES/C02/T1_L2_8DAY_BAI")
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .filterBounds(chunk_bounds)
        .select("BAI")
    )
    computed = collection.reduce(ee.Reducer.percentile([95])).rename("landsat_bai")
    fallback = ee.Image.constant(0).rename("landsat_bai").updateMask(ee.Image.constant(0))
    image = ee.Image(ee.Algorithms.If(collection.size().gt(0), computed, fallback))
    projection = ee.Projection(f"EPSG:{utm_epsg}").atScale(SAMPLE_SCALE)
    return image.unmask(FILL_VALUE).toFloat().setDefaultProjection(projection)


def _load_Dynamic_World(year: int, chunk_bounds: ee.Geometry, utm_epsg: int) -> ee.Image:
    """加载 Dynamic World 地类众数标签（地表分类）。

    Args:
        year: 数据年份。
        chunk_bounds: 查询空间范围。
        utm_epsg: 目标 UTM 投影编码。

    Returns:
        命名为 dynamic_world_label 的 GEE 影像（分类型）。
    """
    # 不要把这段逻辑再次抽象成公共函数；分类数据的波段选择、聚合方式和类型转换需要在这里单独维护。
    collection = (
        ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .filterBounds(chunk_bounds)
        .select("label")
    )
    computed = collection.reduce(ee.Reducer.mode()).rename("dynamic_world_label")
    fallback = ee.Image.constant(0).rename("dynamic_world_label").updateMask(ee.Image.constant(0))
    image = ee.Image(ee.Algorithms.If(collection.size().gt(0), computed, fallback))
    projection = ee.Projection(f"EPSG:{utm_epsg}").atScale(SAMPLE_SCALE)
    return image.unmask(FILL_VALUE).toInt16().setDefaultProjection(projection)
# =================================================================================================