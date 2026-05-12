# 本模块用于集中 step6 GEE 流程中的空间分组工具。
# 核心流程：根据点位经纬度计算 UTM zone，并返回对应北半球或南半球 EPSG 编码。
# 参考文档：UTM zone 与 EPSG 326xx/327xx 编码规则。
# 输入：标量或 pandas Series 形式的纬度、经度，以及 UTM 适用纬度范围。
# 输出：单个 EPSG 整数，或与输入 Series 对齐的 EPSG Series。
# 可配置参数：compute_utm_epsg 的 utm_latitude_min 与 utm_latitude_max。
# 注意：调用方应先完成经纬度数值化和明显异常值筛选。

from __future__ import annotations

import pandas as pd


def compute_utm_epsg(
    latitude: float | pd.Series,
    longitude: float | pd.Series,
    *,
    utm_latitude_min: float,
    utm_latitude_max: float,
) -> int | pd.Series:
    """根据经纬度计算 UTM EPSG 编码。"""

    if isinstance(latitude, pd.Series) and isinstance(longitude, pd.Series):
        invalid_mask = ~latitude.between(utm_latitude_min, utm_latitude_max)
        invalid_count = int(invalid_mask.sum())
        assert not invalid_mask.any(), (
            f"存在 {invalid_count} 条记录超出 UTM 适用纬度范围 "
            f"[{utm_latitude_min}, {utm_latitude_max}]"
        )
        zone = (((longitude + 180.0) // 6.0) + 1).astype(int).clip(lower=1, upper=60)
        northern_epsg = zone + 32600
        southern_epsg = zone + 32700
        return northern_epsg.where(latitude >= 0, southern_epsg).astype(int)

    latitude_value = float(latitude)
    assert utm_latitude_min <= latitude_value <= utm_latitude_max, (
        f"纬度 {latitude_value} 超出 UTM 适用范围 "
        f"[{utm_latitude_min}, {utm_latitude_max}]"
    )
    zone = int((float(longitude) + 180.0) // 6.0) + 1
    zone = max(1, min(60, zone))
    return 32600 + zone if latitude_value >= 0 else 32700 + zone
