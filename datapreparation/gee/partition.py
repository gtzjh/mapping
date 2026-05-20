# 用途：
#   为 GEEcrawler 点位生成 UTM tile、chunk_id 与 Drive 导出命名，并构造对应 tile 几何。
# 流程：
#   1. 根据经纬度推导 UTM EPSG，并按 tile_size_degrees 计算 tile 下界。
#   2. 生成/解析 tile_id，保持 UTM32632_n031_e107 一类稳定格式。
#   3. build_chunks() 按 tile 分组、按用户 index 列稳定排序、按 batch_size 切片。
# 参考文档：
#   1. step6_readme.md
#   2. UTM EPSG 326xx / 327xx 编码规则
#   3. Google Earth Engine Geometry.Rectangle
# 输入目录与命名：
#   1. 调度层传入清洗后的点表，列名保留用户原始 DataFrame 的 4 个点位列名。
# 输出目录与命名：
#   1. 无本地落盘；返回 Tile / Chunk 结构与 ee.Geometry。
# 用户可配置参数：
#   1. tile_size_degrees, utm_latitude_min, utm_latitude_max, batch_size, crawl_name。
# 重要说明：
#   1. chunk_id 格式为 {tile_id}_{crawl_name}_b{batch_idx:03d}。
#   2. 当前 tile_id 规则按整数度下界编码，非整数度下界会直接报错。

from __future__ import annotations

import logging
import math
import re
from typing import Any

import ee
import numpy as np
import pandas as pd

from ._helpers import get_attr
from .models import Chunk, Tile

LOGGER = logging.getLogger(__name__)
DEFAULT_RETRY_COUNT = 0
TILE_ID_PATTERN = re.compile(
    r"^UTM(?P<utm_epsg>\d{5})_(?P<lat_sign>[ns])(?P<lat_value>\d{3})_(?P<lon_sign>[ew])(?P<lon_value>\d{3})$"
)


def _whole_degree_floor(value: float, tile_size_degrees: float) -> int:
    floor_value = math.floor(value / tile_size_degrees) * tile_size_degrees
    if math.isclose(floor_value, 0.0, abs_tol=1e-9):
        floor_value = 0.0
    rounded_value = round(floor_value)
    if not math.isclose(floor_value, rounded_value, abs_tol=1e-9):
        raise ValueError(
            "当前 tile_id 规则只支持整数度 tile 下界；请使用整数度下界兼容的 tile_size_degrees"
        )
    return int(rounded_value)


def utm_epsg_for_lonlat(
    lon: float,
    lat: float,
    *,
    utm_latitude_min: float = -80.0,
    utm_latitude_max: float = 84.0,
) -> int:
    """Return UTM EPSG from longitude/latitude."""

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
    """Format a stable tile id."""

    lat_sign = "n" if lat_floor >= 0 else "s"
    lon_sign = "e" if lon_floor >= 0 else "w"
    return f"UTM{int(utm_epsg):05d}_{lat_sign}{abs(int(lat_floor)):03d}_{lon_sign}{abs(int(lon_floor)):03d}"


def parse_tile_id(tile_id: str, *, tile_size_degrees: float) -> Tile:
    """Parse a stable tile id into Tile metadata."""

    match = TILE_ID_PATTERN.fullmatch(tile_id)
    if match is None:
        raise ValueError(f"非法 tile_id: {tile_id}")

    lat_floor = int(match.group("lat_value"))
    if match.group("lat_sign") == "s":
        lat_floor = -lat_floor
    lon_floor = int(match.group("lon_value"))
    if match.group("lon_sign") == "w":
        lon_floor = -lon_floor
    return Tile(
        tile_id=tile_id,
        utm_epsg=int(match.group("utm_epsg")),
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
    """Return the tile containing one point."""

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
    tile_id = format_tile_id(
        utm_epsg=utm_epsg, lat_floor=lat_floor, lon_floor=lon_floor
    )
    return Tile(
        tile_id=tile_id,
        utm_epsg=utm_epsg,
        lat_floor=lat_floor,
        lon_floor=lon_floor,
        tile_size_degrees=tile_size,
    )


def build_tile_geometry(tile: Any) -> ee.Geometry:
    """Convert tile metadata to an Earth Engine rectangle."""

    lon_floor = float(get_attr(tile, "lon_floor"))
    lat_floor = float(get_attr(tile, "lat_floor"))
    tile_size_degrees = float(get_attr(tile, "tile_size_degrees"))
    return ee.Geometry.Rectangle(
        [
            lon_floor,
            lat_floor,
            lon_floor + tile_size_degrees,
            lat_floor + tile_size_degrees,
        ],
        geodesic=False,
    )


def build_chunks(*, points_df: pd.DataFrame, config: object) -> list[Chunk]:
    """Build one chunk per tile-batch for the configured crawl name."""

    if points_df.empty:
        LOGGER.debug("phase=chunk_build_complete point_rows=0 chunks=0")
        return []

    # 从配置读取用户原始列名，避免把点位表重命名成内部固定 schema。
    columns = get_attr(config, "columns")
    index_column = str(get_attr(columns, "index", "index_col")).strip()
    latitude_column = str(get_attr(columns, "latitude", "latitude_col")).strip()
    longitude_column = str(get_attr(columns, "longitude", "longitude_col")).strip()
    required_columns = (
        index_column,
        latitude_column,
        longitude_column,
    )
    missing_columns = [
        column for column in required_columns if column not in points_df.columns
    ]
    if missing_columns:
        missing_text = ", ".join(missing_columns)
        raise ValueError(f"构造 chunk 缺少必需列: {missing_text}")

    batch_size = int(get_attr(config, "batch_size"))
    crawl_name = str(get_attr(config, "crawl_name")).strip()
    tile_size_degrees = float(get_attr(config, "tile_size_degrees"))
    utm_latitude_min = float(get_attr(config, "utm_latitude_min"))
    utm_latitude_max = float(get_attr(config, "utm_latitude_max"))
    if batch_size <= 0:
        raise ValueError(f"batch_size 必须大于 0: {batch_size}")
    if not crawl_name:
        raise ValueError("crawl_name 不能为空")
    if tile_size_degrees <= 0:
        raise ValueError(f"tile_size_degrees 必须大于 0: {tile_size_degrees}")

    # 用经纬度计算 tile 标识，点位表本身仍只保留用户指定的 4 个字段。
    points_view = points_df.loc[:, list(required_columns)].copy()
    lon_values = points_view[longitude_column].to_numpy(dtype="float64", copy=False)
    lat_values = points_view[latitude_column].to_numpy(dtype="float64", copy=False)
    invalid_lat_mask = (lat_values < utm_latitude_min) | (lat_values > utm_latitude_max)
    if invalid_lat_mask.any():
        first_invalid_lat = float(lat_values[np.flatnonzero(invalid_lat_mask)[0]])
        raise ValueError(
            f"纬度 {first_invalid_lat} 超出 UTM 适用范围 [{utm_latitude_min}, {utm_latitude_max}]"
        )

    utm_epsgs = _utm_epsg_for_lonlat_arrays(
        lon_values=lon_values, lat_values=lat_values
    )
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

    # 每个 tile 内按清洗后的 index 列稳定排序后切 batch。
    chunks: list[Chunk] = []
    for tile_id_raw, group_df in annotated_df.groupby("_tile_id", sort=True):
        tile_id = str(tile_id_raw)
        group_sorted = group_df.sort_values(index_column, kind="stable").reset_index(
            drop=True
        )
        tile = tile_by_id[tile_id]
        for batch_idx, start in enumerate(range(0, len(group_sorted), batch_size)):
            batch_df = (
                group_sorted.iloc[start : start + batch_size]
                .loc[:, list(required_columns)]
                .reset_index(drop=True)
            )
            chunk_id = f"{tile_id}_{crawl_name}_b{batch_idx:03d}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    tile=tile,
                    crawl_name=crawl_name,
                    batch_idx=batch_idx,
                    retry_count=DEFAULT_RETRY_COUNT,
                    num_points=int(len(batch_df)),
                    points_df=batch_df,
                )
            )
    LOGGER.debug(
        "phase=chunk_build_complete point_rows=%s tile_count=%s chunks=%s batch_size=%s",
        len(points_df),
        annotated_df["_tile_id"].nunique(),
        len(chunks),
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


def _whole_degree_floor_array(
    values: np.ndarray, tile_size_degrees: float
) -> np.ndarray:
    floor_values = np.floor(values / tile_size_degrees) * tile_size_degrees
    floor_values[np.isclose(floor_values, 0.0, atol=1e-9)] = 0.0
    rounded_values = np.rint(floor_values)
    if not np.all(np.isclose(floor_values, rounded_values, atol=1e-9)):
        raise ValueError(
            "当前 tile_id 规则只支持整数度 tile 下界；请使用整数度下界兼容的 tile_size_degrees"
        )
    return rounded_values.astype("int64")


__all__ = [
    "build_chunks",
    "build_tile_geometry",
    "format_tile_id",
    "parse_tile_id",
    "tile_for_lonlat",
    "utm_epsg_for_lonlat",
]
