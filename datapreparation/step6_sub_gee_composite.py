# 本模块用于在 GEE 中构建多源年度合成影像，并对 chunk 点位执行 sampleRegions。
# 核心流程：按年份加载 GSE、Landsat EVI/BAI、Dynamic World 和 SRTM 地形因子，
#          统一投影、尺度、填充值和数据类型后合并采样。
# 参考文档：Google Earth Engine ImageCollection、sampleRegions、ee.Terrain.products。
# 输入：调用方传入 chunk_bounds、FeatureCollection、年份、UTM EPSG、tileScale 等参数。
# 输出：sampleRegions.getInfo() 的 FeatureCollection 字典，properties 中包含各特征 band。
# 可配置参数：sample_scale、fill_value、fallback_scalar_value、landsat_percentiles、
#            各数据源 ID、输出 band 名、DEM 尺度等函数参数。
# 注意：DEM 的坡度和坡向先在 chunk 对应 UTM 投影下计算，再进入统一输出处理。

from collections.abc import Sequence
import math
from typing import Any

import ee
from tenacity import Retrying, stop_after_attempt, wait_fixed


# =================================================================================================
# 采样
# =================================================================================================
def sample_composite(
    chunk_bounds: ee.Geometry,
    feature_collection: ee.FeatureCollection,
    year: int,
    utm_epsg: int,
    tile_scale: int,
    sample_scale: int = 10,
    include_sample_geometries: bool = False,
    *,
    embedding_columns: Sequence[str] = tuple(f"A{i:02d}" for i in range(64)),
    fill_value: int = -9999,
    fallback_scalar_value: int = 0,
    landsat_percentiles: Sequence[int] = (95,),
) -> dict[str, Any]:
    """在合成影像上执行 sampleRegions 并返回 GEE getInfo 原始结果。"""
    # 校验年份与采样参数
    normalized_year = _normalize_year(year)
    validated_tile_scale = _validate_positive_int(tile_scale, name="tile_scale")
    validated_sample_scale = _validate_positive_int(sample_scale, name="sample_scale")
    normalized_embedding_columns = tuple(_normalize_band_names(embedding_columns))
    normalized_fill_value = int(fill_value)
    normalized_fallback_scalar_value = int(fallback_scalar_value)
    normalized_landsat_percentiles = tuple(landsat_percentiles)

    # 加载年度 GSE 嵌入
    embedding = _load_GSE(
        normalized_year,
        chunk_bounds,
        utm_epsg,
        embedding_columns=normalized_embedding_columns,
        sample_scale=validated_sample_scale,
        fill_value=normalized_fill_value,
        fallback_scalar_value=normalized_fallback_scalar_value,
    )
    # 加载 Landsat EVI
    evi = _load_Landsat_EVI(
        normalized_year,
        chunk_bounds,
        utm_epsg,
        sample_scale=validated_sample_scale,
        fill_value=normalized_fill_value,
        fallback_scalar_value=normalized_fallback_scalar_value,
        percentiles=normalized_landsat_percentiles,
    )
    # 加载 Landsat BAI
    bai = _load_Landsat_BAI(
        normalized_year,
        chunk_bounds,
        utm_epsg,
        sample_scale=validated_sample_scale,
        fill_value=normalized_fill_value,
        fallback_scalar_value=normalized_fallback_scalar_value,
        percentiles=normalized_landsat_percentiles,
    )
    # 加载 Dynamic World 地类
    dw = _load_Dynamic_World(
        normalized_year,
        chunk_bounds,
        utm_epsg,
        sample_scale=validated_sample_scale,
        fill_value=normalized_fill_value,
        fallback_scalar_value=normalized_fallback_scalar_value,
    )
    # 加载 DEM 高程、坡度和坡向
    dem = _load_DEM(
        chunk_bounds,
        utm_epsg,
        fill_value=normalized_fill_value,
    )

    # 合并多源合成影像
    composite_image = embedding.addBands(evi).addBands(bai).addBands(dw).addBands(dem)
    # 执行点位采样
    sampled_fc = composite_image.sampleRegions(
        collection=feature_collection,
        scale=validated_sample_scale,
        projection=_build_projection(utm_epsg, validated_sample_scale),
        tileScale=validated_tile_scale,
        geometries=include_sample_geometries,
    )
    return _get_info_with_retry(sampled_fc)


def _normalize_year(year: int) -> int:
    """将年份规范为整数。"""
    try:
        numeric_year = float(year)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"year 非法: {year}") from exc
    if not math.isfinite(numeric_year) or not numeric_year.is_integer():
        raise ValueError(f"year 必须是整数年: {year}")
    return int(numeric_year)


def _validate_positive_int(value: int, *, name: str) -> int:
    """校验正整数参数。"""
    try:
        normalized_value = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 非法: {value}") from exc
    if normalized_value <= 0:
        raise ValueError(f"{name} 必须大于 0: {normalized_value}")
    return normalized_value


def _normalize_band_names(band_names: str | Sequence[str]) -> list[str]:
    """将 band 名统一规范为非空字符串列表。"""
    if isinstance(band_names, str):
        normalized_names = [band_names]
    else:
        normalized_names = [str(name) for name in band_names]

    if not normalized_names or any(not name for name in normalized_names):
        raise ValueError(f"band_names 非法: {band_names}")
    return normalized_names


def _get_info_with_retry(
    feature_collection: ee.FeatureCollection,
    retry_attempts: int = 3,
    retry_wait_seconds: float = 1.0,
) -> dict[str, Any]:
    """对 getInfo 增加轻量重试，缓解偶发网络波动。"""
    validated_retry_attempts = _validate_positive_int(
        retry_attempts,
        name="retry_attempts",
    )
    if retry_wait_seconds < 0:
        raise ValueError(f"retry_wait_seconds 不能小于 0: {retry_wait_seconds}")

    for attempt in Retrying(
        stop=stop_after_attempt(validated_retry_attempts),
        wait=wait_fixed(retry_wait_seconds),
        reraise=True,
    ):
        with attempt:
            return _normalize_feature_collection_info(feature_collection.getInfo())
    raise RuntimeError("unreachable")


def _load_GSE(
    year: int,
    chunk_bounds: ee.Geometry,
    utm_epsg: int,
    *,
    embedding_columns: Sequence[str],
    sample_scale: int,
    fill_value: int,
    fallback_scalar_value: int,
    collection_id: str = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL",
    start_month_day: str = "-12-01",
    end_month_day: str = "-12-01",
    start_year_offset: int = -1,
    end_year_offset: int = 0,
    collection_non_empty_threshold: int = 0,
) -> ee.Image:
    """加载 GSE 卫星影像年度嵌入特征。"""
    normalized_year = _normalize_year(year)
    normalized_embedding_columns = tuple(_normalize_band_names(embedding_columns))
    start_date, end_date = _build_date_range(
        normalized_year,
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
    computed = collection.mosaic().rename(list(normalized_embedding_columns))
    fallback = _build_masked_constant_image(
        [fallback_scalar_value] * len(normalized_embedding_columns),
        normalized_embedding_columns,
        empty_mask_value=fallback_scalar_value,
    )
    image = _build_collection_backed_image(
        collection=collection,
        computed_image=computed,
        fallback_image=fallback,
        collection_non_empty_threshold=collection_non_empty_threshold,
    )
    return _build_output_image(
        image,
        utm_epsg=utm_epsg,
        scale=sample_scale,
        fill_value=fill_value,
        cast_dtype="float",
        clip_geometry=chunk_bounds,
    )


def _load_Landsat_EVI(
    year: int,
    chunk_bounds: ee.Geometry,
    utm_epsg: int,
    *,
    sample_scale: int,
    fill_value: int,
    fallback_scalar_value: int,
    percentiles: Sequence[int],
    collection_id: str = "LANDSAT/COMPOSITES/C02/T1_L2_8DAY_EVI",
    source_band: str = "EVI",
    output_band: str = "EVI",
    start_month_day: str = "-01-01",
    end_month_day: str = "-01-01",
    start_year_offset: int = 0,
    end_year_offset: int = 1,
    collection_non_empty_threshold: int = 0,
) -> ee.Image:
    """加载 Landsat EVI 百分位数影像。"""
    return _load_percentile_image(
        year=year,
        chunk_bounds=chunk_bounds,
        utm_epsg=utm_epsg,
        sample_scale=sample_scale,
        fill_value=fill_value,
        fallback_scalar_value=fallback_scalar_value,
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
    *,
    sample_scale: int,
    fill_value: int,
    fallback_scalar_value: int,
    percentiles: Sequence[int],
    collection_id: str = "LANDSAT/COMPOSITES/C02/T1_L2_8DAY_BAI",
    source_band: str = "BAI",
    output_band: str = "BAI",
    start_month_day: str = "-01-01",
    end_month_day: str = "-01-01",
    start_year_offset: int = 0,
    end_year_offset: int = 1,
    collection_non_empty_threshold: int = 0,
) -> ee.Image:
    """加载 Landsat BAI 百分位数影像。"""
    return _load_percentile_image(
        year=year,
        chunk_bounds=chunk_bounds,
        utm_epsg=utm_epsg,
        sample_scale=sample_scale,
        fill_value=fill_value,
        fallback_scalar_value=fallback_scalar_value,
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
    *,
    sample_scale: int,
    fill_value: int,
    fallback_scalar_value: int,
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
    normalized_year = _normalize_year(year)
    start_date, end_date = _build_date_range(
        normalized_year,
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
    fallback = _build_masked_constant_image(
        fallback_scalar_value,
        output_band,
        empty_mask_value=fallback_scalar_value,
    )
    image = _build_collection_backed_image(
        collection=collection,
        computed_image=computed,
        fallback_image=fallback,
        collection_non_empty_threshold=collection_non_empty_threshold,
    )
    return _build_output_image(
        image,
        utm_epsg=utm_epsg,
        scale=sample_scale,
        fill_value=fill_value,
        cast_dtype="int16",
        clip_geometry=chunk_bounds,
    )


def _load_DEM(
    chunk_bounds: ee.Geometry,
    utm_epsg: int,
    *,
    fill_value: int,
    dem_scale: int = 30,
    image_id: str = "USGS/SRTMGL1_003",
    source_band: str = "elevation",
    output_band: str = "DEM",
    slope_band: str = "SLOPE",
    aspect_band: str = "ASPECT",
) -> ee.Image:
    """加载 SRTM DEM 高程、坡度和坡向影像。"""
    validated_dem_scale = _validate_positive_int(dem_scale, name="dem_scale")
    projection = _build_projection(utm_epsg, validated_dem_scale)
    elevation = ee.Image(image_id).select(source_band).rename(output_band)
    terrain_source = ee.Image(image_id).select(source_band).reproject(projection)
    terrain = ee.Terrain.products(terrain_source)
    terrain_bands = terrain.select(
        ["slope", "aspect"],
        [slope_band, aspect_band],
    )
    return _build_output_image(
        elevation.addBands(terrain_bands),
        utm_epsg=utm_epsg,
        scale=validated_dem_scale,
        fill_value=fill_value,
        cast_dtype="float",
        clip_geometry=chunk_bounds,
    )


def _normalize_feature_collection_info(result: Any) -> dict[str, Any]:
    """将 getInfo 结果规范为带 features 列表的字典。"""
    if result is None:
        return {"type": "FeatureCollection", "features": []}
    if not isinstance(result, dict):
        raise TypeError(f"sampleRegions.getInfo() 返回了非法类型: {type(result).__name__}")

    features = result.get("features")
    if features is None:
        normalized_result = dict(result)
        normalized_result["features"] = []
        return normalized_result
    if not isinstance(features, list):
        raise TypeError("sampleRegions.getInfo() 返回结果中的 features 不是列表")
    return result


def _load_percentile_image(
    year: int,
    chunk_bounds: ee.Geometry,
    utm_epsg: int,
    *,
    sample_scale: int,
    fill_value: int,
    fallback_scalar_value: int,
    collection_id: str,
    source_band: str,
    output_band: str,
    start_month_day: str = "-01-01",
    end_month_day: str = "-01-01",
    start_year_offset: int = 0,
    end_year_offset: int = 1,
    collection_non_empty_threshold: int = 0,
    percentiles: Sequence[int],
) -> ee.Image:
    """加载指定波段的百分位数影像。"""
    normalized_year = _normalize_year(year)
    normalized_percentiles = tuple(percentiles)
    if len(normalized_percentiles) != 1:
        raise ValueError(
            "当前实现只支持单个 percentile 输出 band: "
            f"{normalized_percentiles}"
        )

    start_date, end_date = _build_date_range(
        normalized_year,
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
    computed = collection.reduce(ee.Reducer.percentile(list(normalized_percentiles))).rename(
        output_band
    )
    fallback = _build_masked_constant_image(
        fallback_scalar_value,
        output_band,
        empty_mask_value=fallback_scalar_value,
    )
    image = _build_collection_backed_image(
        collection=collection,
        computed_image=computed,
        fallback_image=fallback,
        collection_non_empty_threshold=collection_non_empty_threshold,
    )
    return _build_output_image(
        image,
        utm_epsg=utm_epsg,
        scale=sample_scale,
        fill_value=fill_value,
        cast_dtype="float",
        clip_geometry=chunk_bounds,
    )


def _build_output_image(
    image: ee.Image,
    *,
    utm_epsg: int,
    scale: int,
    fill_value: int,
    cast_dtype: str = "float",
    clip_geometry: ee.Geometry | None = None,
) -> ee.Image:
    """统一对输出影像执行填充值、类型、范围和投影设置。"""
    projection = _build_projection(utm_epsg, scale)
    # 扩展 footprint 后再裁剪到 chunk 范围，避免 sampleRegions 因 band 被 mask 而漏点。
    image = image.unmask(fill_value, False)
    if clip_geometry is not None:
        image = image.clip(clip_geometry)
    if cast_dtype == "float":
        image = image.toFloat()
    elif cast_dtype == "int16":
        image = image.toInt16()
    else:
        raise ValueError(f"不支持的 cast_dtype: {cast_dtype}")
    return image.setDefaultProjection(projection)


def _build_collection_backed_image(
    *,
    collection: ee.ImageCollection,
    computed_image: ee.Image,
    fallback_image: ee.Image,
    collection_non_empty_threshold: int,
) -> ee.Image:
    """当集合为空时返回回退影像，否则返回计算影像。"""
    return ee.Image(
        ee.Algorithms.If(
            collection.size().gt(collection_non_empty_threshold),
            computed_image,
            fallback_image,
        )
    )


def _build_projection(utm_epsg: int, scale: int) -> ee.Projection:
    """构建给定 EPSG 与 scale 的投影对象。"""
    validated_utm_epsg = _validate_positive_int(utm_epsg, name="utm_epsg")
    validated_scale = _validate_positive_int(scale, name="scale")
    return ee.Projection(f"EPSG:{validated_utm_epsg}").atScale(validated_scale)


def _build_masked_constant_image(
    fill_values: int | Sequence[int],
    band_names: str | Sequence[str],
    *,
    empty_mask_value: int,
) -> ee.Image:
    """构建一个整体被 mask 掉的回退影像。"""
    normalized_band_names = _normalize_band_names(band_names)
    normalized_fill_values = _normalize_fill_values(
        fill_values,
        band_count=len(normalized_band_names),
    )
    return ee.Image.constant(normalized_fill_values).rename(normalized_band_names).updateMask(
        ee.Image.constant(empty_mask_value)
    )


def _normalize_fill_values(
    fill_values: int | Sequence[int],
    *,
    band_count: int,
) -> int | list[int]:
    """将填充值规范为与 band 数匹配的标量或列表。"""
    if band_count <= 0:
        raise ValueError(f"band_count 必须大于 0: {band_count}")

    if isinstance(fill_values, Sequence) and not isinstance(fill_values, (str, bytes)):
        normalized_values = list(fill_values)
        if not normalized_values:
            raise ValueError("fill_values 不能为空序列")
        if len(normalized_values) == 1 and band_count > 1:
            normalized_values = normalized_values * band_count
        elif len(normalized_values) != band_count:
            raise ValueError(
                "fill_values 数量与 band 数不一致: "
                f"{len(normalized_values)} != {band_count}"
            )
        return normalized_values[0] if band_count == 1 else normalized_values

    return int(fill_values) if band_count == 1 else [int(fill_values)] * band_count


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
