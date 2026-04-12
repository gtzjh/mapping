import functools
import logging
from dataclasses import dataclass
from typing import Any

import ee
import pandas as pd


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


@dataclass(frozen=True)
class _LayerSpec:
    """Configuration for a single data source layer in the composite image."""

    collection_id: str
    start_year_offset: int
    start_month: int
    end_year_offset: int
    end_month: int
    output_bands: str | list[str]
    select_bands: str | list[str] | None = None
    reducer_name: str | None = None
    is_categorical: bool = False


def _reducer_from_spec(spec: _LayerSpec) -> ee.Reducer | None:
    """Convert reducer_name string to ee.Reducer object."""
    if spec.reducer_name is None:
        return None
    if spec.reducer_name == "percentile_95":
        return ee.Reducer.percentile([95])
    if spec.reducer_name == "mode":
        return ee.Reducer.mode()
    raise ValueError(f"Unknown reducer_name: {spec.reducer_name}")


_LAYER_SPECS = [
    _LayerSpec(
        collection_id="GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL",
        start_year_offset=-1,
        start_month=12,
        end_year_offset=0,
        end_month=12,
        output_bands=EMBEDDING_FEATURE_COLUMNS,
    ),
    _LayerSpec(
        collection_id="LANDSAT/COMPOSITES/C02/T1_L2_8DAY_EVI",
        start_year_offset=0,
        start_month=1,
        end_year_offset=1,
        end_month=1,
        output_bands="EVI_p95",
        select_bands="EVI",
        reducer_name="percentile_95",
    ),
    _LayerSpec(
        collection_id="LANDSAT/COMPOSITES/C02/T1_L2_8DAY_BAI",
        start_year_offset=0,
        start_month=1,
        end_year_offset=1,
        end_month=1,
        output_bands="BAI",
        select_bands="BAI",
        reducer_name="percentile_95",
    ),
    _LayerSpec(
        collection_id="GOOGLE/DYNAMICWORLD/V1",
        start_year_offset=0,
        start_month=1,
        end_year_offset=1,
        end_month=1,
        output_bands="label_mode",
        select_bands="label",
        reducer_name="mode",
        is_categorical=True,
    ),
]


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
    images = []
    for spec in _LAYER_SPECS:
        start_date = f"{year + spec.start_year_offset}-{spec.start_month:02d}-01"
        end_date = f"{year + spec.end_year_offset}-{spec.end_month:02d}-01"
        reducer = _reducer_from_spec(spec)
        image = _load_or_fallback(
            spec.collection_id,
            start_date,
            end_date,
            chunk_bounds,
            spec.output_bands,
            utm_epsg,
            select_bands=spec.select_bands,
            reducer=reducer,
            is_categorical=spec.is_categorical,
        )
        images.append(image)
    
    return functools.reduce(lambda a, b: a.addBands(b), images)


def merge_chunk_result(
    chunk_df: pd.DataFrame,
    sampled_info: dict[str, Any],
    id_col: str,
) -> pd.DataFrame:
    """将 sampleRegions 的返回结果转为固定列顺序的 DataFrame。"""
    base_output_columns = [id_col, "year", "latitude", "longitude"]
    output_columns = base_output_columns + FEATURE_COLUMNS

    extracted_df = _parse_sampled_features(sampled_info)
    if not extracted_df.empty:
        extracted_df = _standardize_extracted_frame(extracted_df)

    base_df = chunk_df[base_output_columns].copy()
    if extracted_df.empty:
        merged_df = base_df.copy()
    else:
        for join_col in (id_col, "year"):
            if join_col not in extracted_df.columns:
                extracted_df[join_col] = pd.NA
            extracted_df[join_col] = pd.to_numeric(
                extracted_df[join_col], errors="coerce",
            ).astype("Int64")
        extracted_df = extracted_df.dropna(subset=[id_col, "year"])
        extracted_df[id_col] = extracted_df[id_col].astype(str)
        extracted_df["year"] = extracted_df["year"].astype(int)

        merged_df = base_df.merge(
            extracted_df,
            how="left",
            on=[id_col, "year"],
            suffixes=("", "_dup"),
        )
        dup_cols = [c for c in merged_df.columns if c.endswith("_dup")]
        if dup_cols:
            merged_df = merged_df.drop(columns=dup_cols)

    for column in output_columns:
        if column not in merged_df.columns:
            merged_df[column] = pd.NA
    merged_df.loc[:, FEATURE_COLUMNS] = merged_df[FEATURE_COLUMNS].fillna(FEATURE_FILL_VALUE)
    merged_df.loc[:, "dynamic_world_label"] = pd.to_numeric(
        merged_df["dynamic_world_label"],
        errors="coerce",
    ).fillna(FEATURE_FILL_VALUE).astype("int16")
    return merged_df[output_columns]


def _parse_sampled_features(sampled_info: dict[str, Any]) -> pd.DataFrame:
    """Parse GEE sampleRegions return value into a DataFrame of feature properties."""
    features = sampled_info.get("features", [])
    records = [
        feature.get("properties", {})
        for feature in features
        if isinstance(feature, dict)
    ]
    return pd.DataFrame(records)


def _standardize_extracted_frame(extracted_df: pd.DataFrame) -> pd.DataFrame:
    """标准化提取结果列名，确保最终输出 schema 固定。"""
    standardized_df = extracted_df.copy()
    rename_map = {src: dst for src, dst in BAND_TO_COLUMN.items() if src in standardized_df.columns}
    if rename_map:
        standardized_df = standardized_df.rename(columns=rename_map)

    existing_embedding = [col for col in EMBEDDING_FEATURE_COLUMNS if col in standardized_df.columns]
    if not existing_embedding:
        logging.error(
            "提取结果中未找到任何 GSE embedding 列 (A00-A63)，实际列: %s",
            list(standardized_df.columns),
        )
        # Missing embeddings are handled downstream by FEATURE_FILL_VALUE; do not raise here.
    return standardized_df
