# 本模块用于处理 step6 的单个点位 chunk，并调用 GEE 合成影像采样。
# 核心流程：校验并标准化 chunk 输入列，构造 chunk 边界和 FeatureCollection，调用 sample_composite，并校验采样结果完整性。
# 参考文档：Google Earth Engine FeatureCollection、sampleRegions、pandas merge 与索引校验。
# 输入：包含唯一 ID、经纬度和年份上下文的 chunk DataFrame，以及 UTM EPSG、tileScale 等采样参数。
# 输出：仅包含索引列和 GEE 特征列的 DataFrame，由调用方再合并 year/latitude/longitude 元数据。
# 可配置参数：process_chunk 的列名、year、utm_epsg、tile_scale，以及 CHUNK_BOUNDS_BUFFER_DEGREES。
# 注意：非空 chunk 必须完整返回采样结果；漏点、未知索引或缺失特征都会抛出 ValueError。

import math
from typing import Any

import ee
import pandas as pd

from .composite import sample_composite


CHUNK_BOUNDS_BUFFER_DEGREES = 0.1


def _normalize_and_validate_index_column(
    index_series: pd.Series,
    *,
    column_name: str,
) -> pd.Series:
    """将索引列规范为字符串，并校验其非空且唯一。"""
    normalized_index = index_series.astype("string").str.strip()
    missing_mask = normalized_index.isna() | normalized_index.eq("")
    if missing_mask.any():
        missing_count = int(missing_mask.sum())
        raise ValueError(f"索引列 {column_name!r} 存在 {missing_count} 个缺失或空白值")

    duplicate_values = normalized_index[
        normalized_index.duplicated(keep=False)
    ].drop_duplicates()
    if not duplicate_values.empty:
        duplicate_preview = ", ".join(repr(value) for value in duplicate_values.iloc[:5])
        raise ValueError(
            f"索引列 {column_name!r} 不是唯一键，存在重复值: {duplicate_preview}"
        )
    return normalized_index


def _format_index_preview(index_values: pd.Index | pd.Series, limit: int = 5) -> str:
    """格式化索引预览，便于错误提示。"""
    preview_values = list(index_values[:limit])
    return ", ".join(repr(value) for value in preview_values)


def process_chunk(
    chunk_df: pd.DataFrame,
    *,
    id_col: str,
    year_col: str,
    longitude_col: str,
    latitude_col: str,
    year: int,
    utm_epsg: int,
    tile_scale: int,
) -> pd.DataFrame:
    """处理单个 chunk 的 DataFrame，并返回采样得到的特征。

    参数:
        chunk_df: 输入 chunk 数据，包含某一年的点位置。
        id_col: ``chunk_df`` 中唯一记录标识符的列名。
        year_col: 内部标准化流程使用的年份列名。
        longitude_col: ``chunk_df`` 中经度列名。
        latitude_col: ``chunk_df`` 中纬度列名。
        year: 该 chunk 所代表的年份。
        utm_epsg: 用于采样的目标 UTM 投影 EPSG 代码。
        tile_scale: 传给 GEE ``sampleRegions`` 的 ``tileScale`` 参数。

    返回:
        仅包含索引列与采样特征列的 DataFrame。
        最终输出不保留 latitude、longitude、year 等基础空间字段。

    引发:
        ValueError: 缺少必需列、索引键不唯一、数值无法转换、
            chunk 年份非法，或采样结果为空/漏点/缺失特征时。
    """
    processor = ChunkProcessor(
        chunk_df,
        id_col=id_col,
        year_col=year_col,
        longitude_col=longitude_col,
        latitude_col=latitude_col,
        year=year,
        utm_epsg=utm_epsg,
        tile_scale=tile_scale,
    )
    return processor.run()


class ChunkProcessor:
    """在公开函数背后编排 chunk 级别的采样流程。"""

    def __init__(
        self,
        chunk_df: pd.DataFrame,
        *,
        id_col: str,
        year_col: str,
        longitude_col: str,
        latitude_col: str,
        year: int,
        utm_epsg: int,
        tile_scale: int,
    ) -> None:
        self.chunk_df = chunk_df
        self.id_col = id_col
        self.year_col = year_col
        self.longitude_col = longitude_col
        self.latitude_col = latitude_col
        self.year = year
        self.utm_epsg = utm_epsg
        self.tile_scale = tile_scale

    def run(self) -> pd.DataFrame:
        """对单个 chunk 执行规范化、采样与结果回并。"""
        chunk_year = self.normalize_year()
        standardized_df = self.standardize_chunk_dataframe(chunk_year)
        
        # 由点集外扩缓冲得到 GEE 采样用的矩形范围
        chunk_bounds = self.build_chunk_bounds(standardized_df)
        
        # 将点表转为 GEE FeatureCollection（点几何 + 属性）
        feature_collection = self.build_feature_collection(standardized_df)
        
        # 在合成影像上采样
        sampled_info = sample_composite(
            chunk_bounds, feature_collection, chunk_year, self.utm_epsg, self.tile_scale
        )

        # 将采样结果合并回与 chunk 对齐的表；非空 chunk 必须完整返回。
        return self.merge_sampled_result(standardized_df, sampled_info)

    def normalize_year(self) -> int:
        """将 chunk 年份规范为整型。"""
        try:
            numeric_year = float(self.year)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"chunk 年份非法: {self.year}") from exc
        if not math.isfinite(numeric_year) or not numeric_year.is_integer():
            raise ValueError(f"chunk 年份不是整数年: {self.year}")
        return int(numeric_year)

    def standardize_chunk_dataframe(self, normalized_year: int) -> pd.DataFrame:
        """选取所需列、规范化，并附加 chunk 年份。"""
        required_columns = {self.id_col, self.latitude_col, self.longitude_col}
        missing_columns = required_columns - set(self.chunk_df.columns)
        if missing_columns:
            raise ValueError(f"输入 chunk 缺少必需列: {sorted(missing_columns)}")
        if self.chunk_df.empty:
            raise ValueError("输入 chunk 不能为空")

        standardized_df = self.chunk_df[
            [self.id_col, self.latitude_col, self.longitude_col]
        ].copy()
        standardized_df[self.id_col] = _normalize_and_validate_index_column(
            standardized_df[self.id_col],
            column_name=self.id_col,
        )
        standardized_df[self.latitude_col] = pd.to_numeric(
            standardized_df[self.latitude_col], errors="raise"
        ).astype(float)
        standardized_df[self.longitude_col] = pd.to_numeric(
            standardized_df[self.longitude_col], errors="raise"
        ).astype(float)
        standardized_df[self.year_col] = normalized_year
        return standardized_df

    def build_chunk_bounds(self, chunk_df: pd.DataFrame) -> ee.Geometry:
        """由 chunk 内点位构建局部采样范围。"""
        min_lat = max(
            -90.0,
            float(chunk_df[self.latitude_col].min()) - CHUNK_BOUNDS_BUFFER_DEGREES,
        )
        max_lat = min(
            90.0,
            float(chunk_df[self.latitude_col].max()) + CHUNK_BOUNDS_BUFFER_DEGREES,
        )
        min_lon = max(
            -180.0,
            float(chunk_df[self.longitude_col].min()) - CHUNK_BOUNDS_BUFFER_DEGREES,
        )
        max_lon = min(
            180.0,
            float(chunk_df[self.longitude_col].max()) + CHUNK_BOUNDS_BUFFER_DEGREES,
        )
        return ee.Geometry.Rectangle([min_lon, min_lat, max_lon, max_lat], geodesic=False)

    def build_feature_collection(self, chunk_df: pd.DataFrame) -> ee.FeatureCollection:
        """将 chunk 的 DataFrame 转为最精简的 GEE FeatureCollection。"""
        records = chunk_df[
            [
                self.id_col,
                self.latitude_col,
                self.longitude_col,
            ]
        ].to_dict("records")
        geojson = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "Point",
                        "coordinates": [
                            record[self.longitude_col],
                            record[self.latitude_col],
                        ],
                    },
                    "properties": {
                        self.id_col: record[self.id_col],
                    },
                }
                for record in records
            ],
        }
        return ee.FeatureCollection(geojson)

    def merge_sampled_result(
        self,
        chunk_df: pd.DataFrame,
        sampled_info: dict[str, Any],
    ) -> pd.DataFrame:
        """将 sampleRegions 返回结果转为最终输出 DataFrame。"""
        # 从 GeoJSON features 中取出每条要素的 properties
        features = sampled_info.get("features", [])
        invalid_feature_indexes = [
            index
            for index, feature in enumerate(features)
            if not isinstance(feature, dict)
            or not isinstance(feature.get("properties"), dict)
        ]
        if invalid_feature_indexes:
            raise ValueError(
                "采样结果包含非法 feature，数量=%s，首个位置=%s"
                % (len(invalid_feature_indexes), invalid_feature_indexes[0])
            )

        records = [feature["properties"] for feature in features]
        # 将采样结果展平为 DataFrame
        extracted_df = pd.DataFrame(records)

        if extracted_df.empty:
            raise ValueError("非空 chunk 的采样结果为空，GEE 未返回任何 feature")

        if self.id_col not in extracted_df.columns:
            raise ValueError(f"采样结果缺少索引列: {self.id_col}")

        extracted_df[self.id_col] = _normalize_and_validate_index_column(
            extracted_df[self.id_col],
            column_name=self.id_col,
        )

        input_ids = pd.Index(chunk_df[self.id_col].astype("string"))
        sampled_ids = pd.Index(extracted_df[self.id_col].astype("string"))
        missing_ids = input_ids.difference(sampled_ids)
        if not missing_ids.empty:
            raise ValueError(
                "采样结果缺少输入点，缺失数量=%s，示例索引=%s"
                % (len(missing_ids), _format_index_preview(missing_ids))
            )

        extra_ids = sampled_ids.difference(input_ids)
        if not extra_ids.empty:
            raise ValueError(
                "采样结果出现未知索引，数量=%s，示例索引=%s"
                % (len(extra_ids), _format_index_preview(extra_ids))
            )

        feature_columns = [
            column for column in extracted_df.columns if column != self.id_col
        ]
        if not feature_columns:
            raise ValueError("采样结果未包含任何特征列")

        # 左连接：保留 chunk 中所有点，按索引键挂上采样到的特征；重名列用 _dup 标记后删除
        merged_df = chunk_df.merge(
            extracted_df,
            how="left",
            on=[self.id_col],
            validate="one_to_one",
            suffixes=("", "_dup"),
        )
        dup_cols = [column for column in merged_df.columns if column.endswith("_dup")]
        if dup_cols:
            merged_df = merged_df.drop(columns=dup_cols)

        if len(merged_df) != len(chunk_df):
            raise ValueError(
                "按索引键拼接后的结果行数与输入 chunk 不一致"
            )

        missing_feature_rows = merged_df[feature_columns].isna().any(axis=1)
        if missing_feature_rows.any():
            affected_ids = merged_df.loc[missing_feature_rows, self.id_col].astype("string")
            raise ValueError(
                "采样结果存在缺失特征值，受影响记录数=%s，示例索引=%s"
                % (
                    int(missing_feature_rows.sum()),
                    _format_index_preview(affected_ids),
                )
            )

        output_columns = [self.id_col, *feature_columns]
        return merged_df.loc[:, output_columns].copy()
