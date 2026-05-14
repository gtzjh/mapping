# 用途：
#   为 Step6 点位生成 UTM tile、chunk_id 与 Drive 导出命名，并构造对应的 tile 几何。
# 流程：
#   1. 根据经纬度推导 UTM EPSG，并按 tile_size_degrees 计算 tile 下界。
#   2. 生成/解析 tile_id，保持与 step6_new.md 约定的 UTM32632_n031_e107 格式一致。
#   3. 在 build_chunks 中用 numpy 向量化分配 tile，再按 tile-year 内 id 稳定排序、按 batch_size 切片。
#   4. 为每批生成一个 composite chunk，并保持 chunk_id / Drive 命名稳定。
# 参考文档：
#   1. step6_new.md
#   2. UTM EPSG 326xx / 327xx 编码规则
#   3. Google Earth Engine Geometry.Rectangle
# 输入目录与命名：
#   1. 调度层传入的标准化点表，列固定为 id/year/lat/lon。
# 输出目录与命名：
#   1. 无本地落盘；返回 Tile / Chunk 结构与 ee.Geometry。
# 用户可配置参数：
#   1. tile_size_degrees, utm_latitude_min, utm_latitude_max
#   2. batch_size, source_names
# 重要说明：
#   1. chunk_id、task description 和 Drive fileNamePrefix 使用 Composite 标签表示多源一次导出。
#   2. 当前 tile_id 规则按整数度下界编码，适用于文档约定的整数度 tile 分区。

from __future__ import annotations

import logging
import math
import re
from typing import Any, Sequence

import ee
import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from ._helpers import get_attr
from .models import Chunk, Tile
from .schema import validate_source_names

LOGGER = logging.getLogger(__name__)
DEFAULT_RETRY_COUNT = 0
COMPOSITE_SOURCE_NAME = "Composite"
TILE_ID_PATTERN = re.compile(
    r"^UTM(?P<utm_epsg>\d{5})_(?P<lat_sign>[ns])(?P<lat_value>\d{3})_(?P<lon_sign>[ew])(?P<lon_value>\d{3})$"
)


def _build_chunk(
    *,
    chunk_id: str,
    tile: Any,
    year: int,
    source_name: str,
    source_names: tuple[str, ...],
    batch_idx: int,
    points_df: pd.DataFrame,
    retry_count: int = DEFAULT_RETRY_COUNT,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        tile=tile,
        year=year,
        source_name=source_name,
        source_names=source_names,
        batch_idx=batch_idx,
        retry_count=retry_count,
        num_points=int(len(points_df)),
        points_df=points_df,
    )


def _whole_degree_floor(value: float, tile_size_degrees: float) -> int:
    floor_value = math.floor(value / tile_size_degrees) * tile_size_degrees
    if math.isclose(floor_value, 0.0, abs_tol=1e-9):
        floor_value = 0.0
    rounded_value = round(floor_value)
    if not math.isclose(floor_value, rounded_value, abs_tol=1e-9):
        raise ValueError(
            "当前 tile_id 规则只支持整数度 tile 下界；请使用与 step6_new.md 兼容的 tile_size_degrees"
        )
    return int(rounded_value)


def utm_epsg_for_lonlat(
    lon: float,
    lat: float,
    *,
    utm_latitude_min: float = -80.0,
    utm_latitude_max: float = 84.0,
) -> int:
    """根据经纬度推导 UTM EPSG。"""
    latitude = float(lat)
    longitude = float(lon)
    if not utm_latitude_min <= latitude <= utm_latitude_max:
        raise ValueError(
            f"纬度 {latitude} 超出 UTM 适用范围 [{utm_latitude_min}, {utm_latitude_max}]"
        )

    zone = int(math.floor((longitude + 180.0) / 6.0)) + 1
    zone = max(1, min(60, zone))
    return 32600 + zone if latitude >= 0 else 32700 + zone


def format_tile_id(utm_epsg: int, lat_floor: int, lon_floor: int) -> str:
    """格式化 Step6 tile_id。"""
    lat_sign = "n" if lat_floor >= 0 else "s"
    lon_sign = "e" if lon_floor >= 0 else "w"
    return f"UTM{int(utm_epsg):05d}_{lat_sign}{abs(int(lat_floor)):03d}_{lon_sign}{abs(int(lon_floor)):03d}"


def parse_tile_id(tile_id: str, *, tile_size_degrees: float) -> Tile:
    """解析 Step6 tile_id。"""
    match = TILE_ID_PATTERN.fullmatch(tile_id)
    if match is None:
        raise ValueError(f"非法 tile_id: {tile_id}")

    lat_floor = int(match.group("lat_value"))
    if match.group("lat_sign") == "s":
        lat_floor = -lat_floor
    lon_floor = int(match.group("lon_value"))
    if match.group("lon_sign") == "w":
        lon_floor = -lon_floor
    utm_epsg = int(match.group("utm_epsg"))
    return Tile(
        tile_id=tile_id,
        utm_epsg=utm_epsg,
        lat_floor=lat_floor,
        lon_floor=lon_floor,
        tile_size_degrees=float(tile_size_degrees),
    )


def tile_for_lonlat(
    lon: float,
    lat: float,
    tile_size_degrees: float,
    *,
    utm_latitude_min: float = -80.0,
    utm_latitude_max: float = 84.0,
) -> Tile:
    """根据点坐标计算所属 tile。"""
    tile_size = float(tile_size_degrees)
    if tile_size <= 0:
        raise ValueError(f"tile_size_degrees 必须大于 0: {tile_size_degrees}")

    utm_epsg = utm_epsg_for_lonlat(
        lon=lon,
        lat=lat,
        utm_latitude_min=utm_latitude_min,
        utm_latitude_max=utm_latitude_max,
    )
    lat_floor = _whole_degree_floor(float(lat), tile_size)
    lon_floor = _whole_degree_floor(float(lon), tile_size)
    tile_id = format_tile_id(utm_epsg=utm_epsg, lat_floor=lat_floor, lon_floor=lon_floor)
    return Tile(
        tile_id=tile_id,
        utm_epsg=utm_epsg,
        lat_floor=lat_floor,
        lon_floor=lon_floor,
        tile_size_degrees=tile_size,
    )


def build_tile_geometry(tile: Any) -> ee.Geometry:
    """把 tile 元数据转换为 Earth Engine Rectangle。"""
    lon_floor = float(get_attr(tile, "lon_floor"))
    lat_floor = float(get_attr(tile, "lat_floor"))
    tile_size_degrees = float(get_attr(tile, "tile_size_degrees"))
    return ee.Geometry.Rectangle(
        [lon_floor, lat_floor, lon_floor + tile_size_degrees, lat_floor + tile_size_degrees],
        geodesic=False,
    )


def build_chunks(*, points_df: pd.DataFrame, source_names: Sequence[str], config: object) -> list[Chunk]:
    """按 tile-year-batch 构造一次采样所有 source 的 Step6 composite chunk。"""
    if points_df.empty or not source_names:
        LOGGER.debug(
            "phase=chunk_build_complete point_rows=%s chunks=0 source_count=%s",
            len(points_df),
            len(source_names),
        )
        return []

    normalized_source_names = validate_source_names(source_names)
    required_columns = ("id", "year", "lat", "lon")
    missing_columns = [column for column in required_columns if column not in points_df.columns]
    if missing_columns:
        missing_text = ", ".join(missing_columns)
        raise ValueError(f"构造 chunk 缺少必需列: {missing_text}")

    batch_size = int(get_attr(config, "batch_size"))
    tile_size_degrees = float(get_attr(config, "tile_size_degrees"))
    utm_latitude_min = float(get_attr(config, "utm_latitude_min"))
    utm_latitude_max = float(get_attr(config, "utm_latitude_max"))
    if batch_size <= 0:
        raise ValueError(f"batch_size 必须大于 0: {batch_size}")
    if tile_size_degrees <= 0:
        raise ValueError(f"tile_size_degrees 必须大于 0: {tile_size_degrees}")

    points_view = points_df.loc[:, list(required_columns)].copy()
    lon_values = points_view["lon"].to_numpy(dtype="float64", copy=False)
    lat_values = points_view["lat"].to_numpy(dtype="float64", copy=False)
    invalid_lat_mask = (lat_values < utm_latitude_min) | (lat_values > utm_latitude_max)
    if invalid_lat_mask.any():
        first_invalid_lat = float(lat_values[np.flatnonzero(invalid_lat_mask)[0]])
        raise ValueError(
            f"纬度 {first_invalid_lat} 超出 UTM 适用范围 [{utm_latitude_min}, {utm_latitude_max}]"
        )

    utm_epsgs = _utm_epsg_for_lonlat_arrays(lon_values=lon_values, lat_values=lat_values)
    lat_floors = _whole_degree_floor_array(lat_values, tile_size_degrees)
    lon_floors = _whole_degree_floor_array(lon_values, tile_size_degrees)
    tile_ids = [
        format_tile_id(
            utm_epsg=int(utm_epsg),
            lat_floor=int(lat_floor),
            lon_floor=int(lon_floor),
        )
        for utm_epsg, lat_floor, lon_floor in zip(
            utm_epsgs,
            lat_floors,
            lon_floors,
            strict=True,
        )
    ]
    annotated_df = points_view.assign(_tile_id=tile_ids)
    tile_by_id: dict[str, Tile] = {}
    for tile_id, utm_epsg, lat_floor, lon_floor in zip(
        tile_ids,
        utm_epsgs,
        lat_floors,
        lon_floors,
        strict=True,
    ):
        if tile_id not in tile_by_id:
            tile_by_id[tile_id] = Tile(
                tile_id=tile_id,
                utm_epsg=int(utm_epsg),
                lat_floor=int(lat_floor),
                lon_floor=int(lon_floor),
                tile_size_degrees=tile_size_degrees,
            )

    chunks: list[Chunk] = []
    for (tile_id, year_value), group_df in annotated_df.groupby(["_tile_id", "year"], sort=True):
        group_sorted = group_df.sort_values("id", kind="stable").reset_index(drop=True)
        tile = tile_by_id[str(tile_id)]
        batch_count = math.ceil(len(group_sorted) / batch_size)
        LOGGER.debug(
            "phase=chunk_group tile_id=%s year=%s rows=%s batch_count=%s",
            tile_id,
            int(year_value),
            len(group_sorted),
            batch_count,
        )
        for batch_idx, start in enumerate(range(0, len(group_sorted), batch_size)):
            batch_df = (
                group_sorted.iloc[start : start + batch_size]
                .loc[:, list(required_columns)]
                .reset_index(drop=True)
            )
            chunk_id = f"{tile_id}_{int(year_value)}_{COMPOSITE_SOURCE_NAME}_b{batch_idx:03d}"
            chunks.append(
                _build_chunk(
                    chunk_id=chunk_id,
                    tile=tile,
                    year=int(year_value),
                    source_name=COMPOSITE_SOURCE_NAME,
                    source_names=normalized_source_names,
                    batch_idx=batch_idx,
                    points_df=batch_df,
                )
            )
    LOGGER.debug(
        "phase=chunk_build_complete point_rows=%s tile_count=%s chunks=%s source_count=%s batch_size=%s",
        len(points_df),
        annotated_df["_tile_id"].nunique(),
        len(chunks),
        len(normalized_source_names),
        batch_size,
    )
    return chunks


def _utm_epsg_for_lonlat_arrays(
    *,
    lon_values: np.ndarray,
    lat_values: np.ndarray,
) -> np.ndarray:
    zones = np.floor((lon_values + 180.0) / 6.0).astype("int64") + 1
    zones = np.clip(zones, 1, 60)
    return np.where(lat_values >= 0.0, 32600 + zones, 32700 + zones)


def _whole_degree_floor_array(values: np.ndarray, tile_size_degrees: float) -> np.ndarray:
    floor_values = np.floor(values / tile_size_degrees) * tile_size_degrees
    floor_values[np.isclose(floor_values, 0.0, atol=1e-9)] = 0.0
    rounded_values = np.rint(floor_values)
    if not np.all(np.isclose(floor_values, rounded_values, atol=1e-9)):
        raise ValueError(
            "当前 tile_id 规则只支持整数度 tile 下界；请使用与 step6_new.md 兼容的 tile_size_degrees"
        )
    return rounded_values.astype("int64")
