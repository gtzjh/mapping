# 用途：
#   把 Step6 点位表转换成只包含 id 属性和点几何的 Earth Engine FeatureCollection。
# 流程：
#   1. 校验 id/纬度/经度列存在。
#   2. 逐行生成 GeoJSON Feature，只保留 id 属性。
#   3. 用 ee.FeatureCollection 包装为后续 reduceRegions 可直接使用的对象。
# 参考文档：
#   1. step6_new.md
#   2. Google Earth Engine FeatureCollection / Feature / Geometry.Point
# 输入目录与命名：
#   1. 调度层或 exporter 传入的内存 DataFrame，默认列为 id/lat/lon。
# 输出目录与命名：
#   1. 无本地输出；返回 ee.FeatureCollection。
# 用户可配置参数：
#   1. id_col, latitude_col, longitude_col
# 重要说明：
#   1. 输出属性只保留 id，不携带 year、tile 或其他本地字段。
#   2. 本模块不触发任何 EE 服务端请求，只做本地对象构造。

from __future__ import annotations

import ee
import pandas as pd  # type: ignore[import-untyped]


def build_points_feature_collection(
    points_df: pd.DataFrame,
    *,
    id_col: str = "id",
    latitude_col: str = "lat",
    longitude_col: str = "lon",
) -> ee.FeatureCollection:
    """把点表转换为只含 id + Point geometry 的 ee.FeatureCollection。"""
    missing_columns = [
        column
        for column in (id_col, latitude_col, longitude_col)
        if column not in points_df.columns
    ]
    if missing_columns:
        missing_text = ", ".join(missing_columns)
        raise ValueError(f"构造 FeatureCollection 缺少必需列: {missing_text}")

    records = points_df.loc[:, [id_col, latitude_col, longitude_col]].to_dict("records")
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [
                        float(record[longitude_col]),
                        float(record[latitude_col]),
                    ],
                },
                "properties": {
                    id_col: record[id_col],
                },
            }
            for record in records
        ],
    }
    return ee.FeatureCollection(geojson)
