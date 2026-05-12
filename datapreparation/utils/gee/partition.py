# 用途：
#   为 Step6 点位生成 UTM tile、chunk_id 与 Drive 导出命名，并构造对应的 tile 几何。
# 流程：
#   1. 根据经纬度推导 UTM EPSG，并按 tile_size_degrees 计算 tile 下界。
#   2. 生成/解析 tile_id，保持与 step6_new.md 约定的 UTM32632_n031_e107 格式一致。
#   3. 在每个 tile-year 内按 id 稳定排序、按 batch_size 切片，并为每批生成一个 composite chunk。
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
#   2. 当前 tile_id 规则按整数度下界编码，适用于文档约定的 1x1 度分区。

from __future__ import annotations

import logging
import math
import re
from typing import Any, Sequence

import ee
import pandas as pd  # type: ignore[import-untyped]

from .models import Chunk, Tile
from .schema import validate_source_names

LOGGER = logging.getLogger(__name__)
DEFAULT_RETRY_COUNT = 0
DEFAULT_TILE_SIZE_DEGREES = 1.0
COMPOSITE_SOURCE_NAME = "Composite"
TILE_ID_PATTERN = re.compile(
    r"^UTM(?P<utm_epsg>\d{5})_(?P<lat_sign>[ns])(?P<lat_value>\d{3})_(?P<lon_sign>[ew])(?P<lon_value>\d{3})$"
)

def _get_attr(obj: object, *names: str) -> Any:
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    joined_names = ", ".join(names)
    raise AttributeError(f"对象缺少必需属性: {joined_names}")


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


def parse_tile_id(tile_id: str) -> Tile:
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
        tile_size_degrees=DEFAULT_TILE_SIZE_DEGREES,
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
    lon_floor = float(_get_attr(tile, "lon_floor"))
    lat_floor = float(_get_attr(tile, "lat_floor"))
    tile_size_degrees = float(_get_attr(tile, "tile_size_degrees"))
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

    batch_size = int(_get_attr(config, "batch_size"))
    tile_size_degrees = float(_get_attr(config, "tile_size_degrees"))
    utm_latitude_min = float(_get_attr(config, "utm_latitude_min"))
    utm_latitude_max = float(_get_attr(config, "utm_latitude_max"))
    if batch_size <= 0:
        raise ValueError(f"batch_size 必须大于 0: {batch_size}")

    annotated_rows: list[dict[str, Any]] = []
    for row in points_df.loc[:, list(required_columns)].to_dict("records"):
        tile = tile_for_lonlat(
            lon=float(row["lon"]),
            lat=float(row["lat"]),
            tile_size_degrees=tile_size_degrees,
            utm_latitude_min=utm_latitude_min,
            utm_latitude_max=utm_latitude_max,
        )
        annotated_rows.append(
            {
                **row,
                "_tile": tile,
                "_tile_id": _get_attr(tile, "tile_id"),
            }
        )

    annotated_df = pd.DataFrame.from_records(annotated_rows)
    chunks: list[Chunk] = []
    for (tile_id, year_value), group_df in annotated_df.groupby(["_tile_id", "year"], sort=True):
        group_sorted = group_df.sort_values("id", kind="stable").reset_index(drop=True)
        tile = group_sorted.iloc[0]["_tile"]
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
