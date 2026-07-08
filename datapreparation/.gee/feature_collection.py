# 用途：
#   把 Step6 点位表转换成包含 3 个用户原始点位属性和点几何的 Earth Engine FeatureCollection。
# 流程：
#   1. 校验 index/latitude/longitude 三列存在。
#   2. 逐行生成 GeoJSON Feature，properties 只保留这三列并保持原始列名。
#   3. 用 ee.FeatureCollection 包装为后续 reduceRegions 可直接使用的对象。
# 参考文档：
#   1. docs/dev/datapreparation_step6.md
#   2. Google Earth Engine FeatureCollection / Feature / Geometry.Point
# 输入目录与命名：
#   1. 调度层或 exporter 传入的清洗后内存 DataFrame。
# 输出目录与命名：
#   1. 无本地输出；返回 ee.FeatureCollection。
# 用户可配置参数：
#   1. index_column, latitude_column, longitude_column
# 重要说明：
#   1. 输出属性只保留用户指定 3 个点位字段，不携带 tile 或其他本地字段。
#   2. 本模块不触发任何 EE 服务端请求，只做本地对象构造。

from __future__ import annotations

import ee
import pandas as pd  # type: ignore[import-untyped]


def build_points_feature_collection(
    points_df: pd.DataFrame,
    *,
    index_column: str,
    latitude_column: str,
    longitude_column: str,
) -> ee.FeatureCollection:
    """把点表转换为包含 3 个点位属性与 Point geometry 的 ee.FeatureCollection。"""

    # 校验并只读取用户指定的 3 个点位字段。
    point_columns = (
        index_column,
        latitude_column,
        longitude_column,
    )
    missing_columns = [
        column
        for column in point_columns
        if column not in points_df.columns
    ]
    if missing_columns:
        missing_text = ", ".join(missing_columns)
        raise ValueError(f"构造 FeatureCollection 缺少必需列: {missing_text}")

    records = points_df.loc[:, list(point_columns)].to_dict("records")
    # GeoJSON properties 保留原始列名，geometry 只从经纬度列构造。
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [
                        float(record[longitude_column]),
                        float(record[latitude_column]),
                    ],
                },
                "properties": {
                    index_column: record[index_column],
                    latitude_column: float(record[latitude_column]),
                    longitude_column: float(record[longitude_column]),
                },
            }
            for record in records
        ],
    }
    return ee.FeatureCollection(geojson)
