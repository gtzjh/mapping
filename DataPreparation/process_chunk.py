from typing import Any

import ee
import pandas as pd

from gee_composite import sample_composite


CANONICAL_ID_COLUMN = "record_id"
CANONICAL_YEAR_COLUMN = "year"
CANONICAL_LATITUDE_COLUMN = "latitude"
CANONICAL_LONGITUDE_COLUMN = "longitude"
CHUNK_BOUNDS_BUFFER_DEGREES = 0.1


def process_chunk_dataframe(
    chunk_df: pd.DataFrame,
    *,
    id_col: str,
    longitude_col: str,
    latitude_col: str,
    year: int,
    utm_epsg: int,
    tile_scale: int,
) -> pd.DataFrame | None:
    """处理单个 chunk 的 DataFrame，并返回采样得到的特征。

    参数:
        chunk_df: 输入 chunk 数据，包含某一年的点位置。
        id_col: ``chunk_df`` 中唯一记录标识符的列名。
        longitude_col: ``chunk_df`` 中经度列名。
        latitude_col: ``chunk_df`` 中纬度列名。
        year: 该 chunk 所代表的年份。
        utm_epsg: 用于采样的目标 UTM 投影 EPSG 代码。
        tile_scale: 传给 GEE ``sampleRegions`` 的 ``tileScale`` 参数。

    返回:
        包含基础列与采样特征的 DataFrame。
        返回表中的空间列名与调用方提供的列名一致。

    引发:
        ValueError: 缺少必需列、数值无法转换，或 chunk 年份非法时。
    """
    processor = ChunkProcessor(
        chunk_df,
        id_col=id_col,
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
        longitude_col: str,
        latitude_col: str,
        year: int,
        utm_epsg: int,
        tile_scale: int,
    ) -> None:
        self.chunk_df = chunk_df
        self.id_col = id_col
        self.longitude_col = longitude_col
        self.latitude_col = latitude_col
        self.year = year
        self.utm_epsg = utm_epsg
        self.tile_scale = tile_scale

    def run(self) -> pd.DataFrame | None:
        """对单个 chunk 执行规范化、采样与输出列名重映射。"""
        # 将输入列规范为内部统一列名并附加年份
        standardized_df = self.standardize_chunk_dataframe()

        # 从标准化表读取该 chunk 的年份（整型）
        chunk_year = int(standardized_df[CANONICAL_YEAR_COLUMN].iat[0])
        
        # 由点集外扩缓冲得到 GEE 采样用的矩形范围
        chunk_bounds = self.build_chunk_bounds(standardized_df)
        
        # 将点表转为 GEE FeatureCollection（点几何 + 属性）
        feature_collection = self.build_feature_collection(standardized_df)
        
        # 在合成影像上采样
        sampled_info = sample_composite(
            chunk_bounds, feature_collection, chunk_year, self.utm_epsg, self.tile_scale
        )
        
        # 将采样结果合并回与 chunk 对齐的表
        result_df = self.merge_sampled_result(
            standardized_df,
            sampled_info,
            CANONICAL_ID_COLUMN,
        )

        # 抓取到数据
        if result_df is not None:
            # 把内部列名还原为调用方传入的 id / 经纬度列名
            return result_df.rename(
                columns={
                    CANONICAL_ID_COLUMN: self.id_col,
                    CANONICAL_LATITUDE_COLUMN: self.latitude_col,
                    CANONICAL_LONGITUDE_COLUMN: self.longitude_col,
                }
            )
        
        # 没有数据
        else:
            return None

    def standardize_chunk_dataframe(self) -> pd.DataFrame:
        """选取所需列、规范化，并附加 chunk 年份。"""
        required_columns = {self.id_col, self.latitude_col, self.longitude_col}
        missing_columns = required_columns - set(self.chunk_df.columns)
        if missing_columns:
            raise ValueError(f"输入 chunk 缺少必需列: {sorted(missing_columns)}")
        if self.chunk_df.empty:
            raise ValueError("输入 chunk 不能为空")

        try:
            normalized_year = int(self.year)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"chunk 年份非法: {self.year}") from exc

        standardized_df = self.chunk_df[
            [self.id_col, self.latitude_col, self.longitude_col]
        ].copy().rename(
            columns={
                self.id_col: CANONICAL_ID_COLUMN,
                self.latitude_col: CANONICAL_LATITUDE_COLUMN,
                self.longitude_col: CANONICAL_LONGITUDE_COLUMN,
            }
        )
        standardized_df[CANONICAL_ID_COLUMN] = (
            pd.to_numeric(standardized_df[CANONICAL_ID_COLUMN], errors="raise")
            .astype("int64")
            .astype(str)
        )
        standardized_df[CANONICAL_LATITUDE_COLUMN] = pd.to_numeric(
            standardized_df[CANONICAL_LATITUDE_COLUMN], errors="raise"
        ).astype(float)
        standardized_df[CANONICAL_LONGITUDE_COLUMN] = pd.to_numeric(
            standardized_df[CANONICAL_LONGITUDE_COLUMN], errors="raise"
        ).astype(float)
        standardized_df[CANONICAL_YEAR_COLUMN] = normalized_year
        return standardized_df

    def build_chunk_bounds(self, chunk_df: pd.DataFrame) -> ee.Geometry:
        """由 chunk 内点位构建局部采样范围。"""
        min_lat = max(
            -90.0,
            float(chunk_df[CANONICAL_LATITUDE_COLUMN].min()) - CHUNK_BOUNDS_BUFFER_DEGREES,
        )
        max_lat = min(
            90.0,
            float(chunk_df[CANONICAL_LATITUDE_COLUMN].max()) + CHUNK_BOUNDS_BUFFER_DEGREES,
        )
        min_lon = max(
            -180.0,
            float(chunk_df[CANONICAL_LONGITUDE_COLUMN].min()) - CHUNK_BOUNDS_BUFFER_DEGREES,
        )
        max_lon = min(
            180.0,
            float(chunk_df[CANONICAL_LONGITUDE_COLUMN].max()) + CHUNK_BOUNDS_BUFFER_DEGREES,
        )
        return ee.Geometry.Rectangle([min_lon, min_lat, max_lon, max_lat], geodesic=False)

    def build_feature_collection(self, chunk_df: pd.DataFrame) -> ee.FeatureCollection:
        """将 chunk 的 DataFrame 转为最精简的 GEE FeatureCollection。"""
        records = chunk_df[
            [
                CANONICAL_ID_COLUMN,
                CANONICAL_YEAR_COLUMN,
                CANONICAL_LATITUDE_COLUMN,
                CANONICAL_LONGITUDE_COLUMN,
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
                            record[CANONICAL_LONGITUDE_COLUMN],
                            record[CANONICAL_LATITUDE_COLUMN],
                        ],
                    },
                    "properties": {
                        CANONICAL_ID_COLUMN: int(record[CANONICAL_ID_COLUMN]),
                        CANONICAL_YEAR_COLUMN: int(record[CANONICAL_YEAR_COLUMN]),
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
        id_col: str,
    ) -> pd.DataFrame | None:
        """将 sampleRegions 返回结果转为固定列顺序的 DataFrame。"""
        # 从 GeoJSON features 中取出每条要素的 properties
        features = sampled_info.get("features", [])
        records = [
            feature.get("properties", {})
            for feature in features
            if isinstance(feature, dict)
        ]
        # 将采样结果展平为 DataFrame
        extracted_df = pd.DataFrame(records)

        if extracted_df.empty:
            # 没有获取到数据就不返回
            return None

        else:
            # 统一 join 键：缺失列补 NA，year 转为可比较的整数
            for join_col in (id_col, "year"):
                if join_col not in extracted_df.columns:
                    extracted_df[join_col] = pd.NA
            extracted_df["year"] = pd.to_numeric(
                extracted_df["year"], errors="coerce"
            ).astype("Int64")

            # 丢弃无法对齐到 (id, year) 的行，并将键转为与 merge 一致的类型
            extracted_df = extracted_df.dropna(subset=[id_col, "year"])
            extracted_df[id_col] = extracted_df[id_col].astype(str)
            extracted_df["year"] = extracted_df["year"].astype(int)

            # 左连接：保留 chunk 中所有点，挂上采样到的特征；重名列用 _dup 标记后删除
            merged_df = chunk_df.merge(
                extracted_df,
                how="left",
                on=[id_col, "year"],
                suffixes=("", "_dup"),
            )
            dup_cols = [column for column in merged_df.columns if column.endswith("_dup")]
            if dup_cols:
                merged_df = merged_df.drop(columns=dup_cols)

            return merged_df