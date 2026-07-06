"""
用途：
  根据 AEF 年度索引和目标经纬度范围，筛选需要下载的 AEF 瓦片并估算下载大小。
核心流程：
  1. 确保本地存在 AEF index parquet，必要时用 s5cmd 从公开 S3 下载。
  2. 按 YEAR 和目标 bbox 筛选索引瓦片，并用 Natural Earth 陆地边界剔除大部分海域瓦片。
  3. 为筛选后的 TIFF 和 VRT 文件生成 s5cmd run 命令文件。
  4. 批量执行 s5cmd ls，汇总对象数量和估算下载大小。
参考文档：
  AEF public S3: s3://us-west-2.opendata.source.coop/tge-labs/aef/
输入目录与命名：
  sync/step10_AEF_download/AEF_index.parquet；缺失时从 INDEX_S3 下载。
输出目录与命名：
  datapreparation/step10_AEF_download.s5cmd；
  下载目标根目录由 OUT_DIR 指定，默认 /mnt/d/AEF。
可配置参数：
  YEAR、目标 bbox、MIN_LAND_FRACTION、PATH_COLUMN、S3/本地索引路径、OUT_DIR、DOWNLOAD_CMDS。
重要说明：
  需要本机可执行 s5cmd；面积计算使用 EPSG:6933；命令文件只生成下载命令，不直接下载影像。
  直接运行脚本时日志默认输出到 stderr。

TODO:
使用指定的shp范围来筛选数据
"""

import logging
import subprocess
import tempfile
from pathlib import Path

import geopandas as gpd
from shapely.geometry import box


YEAR = 2024

# 目标范围
MIN_LON = -10.000
MAX_LON = 40.000
MIN_LAT = 35.0000
MAX_LAT = 70.000

# 如果瓦片在 bbox 内的部分超过 80% 都是海，则剔除
MIN_LAND_FRACTION = 0.20

S3_ROOT = "s3://us-west-2.opendata.source.coop/tge-labs/aef/"
INDEX_S3 = S3_ROOT + "v1/annual/aef_index.parquet"
INDEX_LOCAL = Path("sync/step10_AEF_download/AEF_index.parquet")

# AEF index 中存放完整 S3 TIFF URI 的字段名
PATH_COLUMN = "path"

LAND_URL = "https://naturalearth.s3.amazonaws.com/110m_physical/ne_110m_land.zip"

OUT_DIR = Path("/mnt/d/AEF")
DOWNLOAD_CMDS = Path("datapreparation/step10_AEF_download.s5cmd")


LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
LOGGER = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format=LOG_FORMAT,
    datefmt=LOG_DATE_FORMAT,
)


def human_size(num_bytes):
    num = float(num_bytes)
    for unit in ["B", "KiB", "MiB", "GiB", "TiB", "PiB"]:
        if num < 1024 or unit == "PiB":
            return f"{num:.2f} {unit}"
        num /= 1024


def ensure_index():
    if INDEX_LOCAL.exists():
        LOGGER.info("Using existing %s", INDEX_LOCAL)
        return

    LOGGER.info("Downloading AEF index...")
    cmd = [
        "s5cmd",
        "--no-sign-request",
        "cp",
        INDEX_S3,
        str(INDEX_LOCAL),
    ]
    LOGGER.info("+ %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def build_download_uris(tiff_uris):
    download_uris = []
    for uri in sorted(set(map(str, tiff_uris))):
        if not uri.startswith("s3://"):
            raise ValueError(f"AEF 路径必须是完整 S3 URI: {uri}")

        if uri.endswith(".tiff"):
            vrt_uri = uri[:-5] + ".vrt"
        elif uri.endswith(".tif"):
            vrt_uri = uri[:-4] + ".vrt"
        else:
            vrt_uri = uri + ".vrt"

        download_uris.append(uri)
        download_uris.append(vrt_uri)
    return download_uris


def write_download_commands(file_uris):
    with DOWNLOAD_CMDS.open("w") as f:
        for uri in file_uris:
            rel = uri.split("tge-labs/aef/", 1)[1]
            dst = OUT_DIR / rel
            f.write(f'cp "{uri}" "{dst}"\n')


def estimate_size_with_s5cmd(file_uris):
    """
    用 s5cmd ls 估算总大小。
    这里生成一个临时 s5cmd run 文件，一次性批量 ls，速度比逐个 subprocess 快。
    """
    with tempfile.NamedTemporaryFile("w", suffix=".s5cmd", delete=False) as f:
        cmd_file = Path(f.name)
        for uri in file_uris:
            f.write(f'ls "{uri}"\n')

    LOGGER.info("Estimating download size with s5cmd...")

    try:
        result = subprocess.run(
            ["s5cmd", "--no-sign-request", "run", str(cmd_file)],
            check=True,
            text=True,
            capture_output=True,
        )
    finally:
        cmd_file.unlink(missing_ok=True)

    total_bytes = 0
    total_objects = 0

    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue

        # s5cmd ls 输出大致为：
        # 2025/11/05 03:36:21 65465634 filename.tiff
        try:
            size = int(parts[2])
        except ValueError:
            continue

        total_bytes += size
        total_objects += 1

    return total_objects, total_bytes


def main():
    LOGGER.info("[Step 01] Ensure AEF index is available")
    ensure_index()

    LOGGER.info("[Step 02] Create target bounding box")
    bbox = box(MIN_LON, MIN_LAT, MAX_LON, MAX_LAT)

    bbox_gdf = gpd.GeoDataFrame(
        {"name": ["target_bbox"]},
        geometry=[bbox],
        crs="EPSG:4326",
    )

    LOGGER.info("[Step 03] Read AEF index")
    idx = gpd.read_parquet(INDEX_LOCAL)

    LOGGER.info("[Step 04] Normalize index CRS to EPSG:4326")
    if idx.crs is None:
        idx = idx.set_crs("EPSG:4326")
    else:
        idx = idx.to_crs("EPSG:4326")

    LOGGER.info("[Step 05] Filter index to year %s", YEAR)
    idx = idx[idx["year"] == YEAR].copy()
    idx = idx.reset_index(drop=True)
    idx["tile_row"] = idx.index

    LOGGER.info("[Step 06] Validate tile path column")
    if PATH_COLUMN not in idx.columns:
        raise ValueError(
            f"找不到路径字段 {PATH_COLUMN!r}。索引字段为: {list(idx.columns)}"
        )
    LOGGER.info("Path column: %s", PATH_COLUMN)

    LOGGER.info("[Step 07] Filter tiles by bbox")
    idx_bbox = idx[idx.geometry.intersects(bbox)].copy()
    LOGGER.info("Tiles intersecting bbox: %s", len(idx_bbox))

    LOGGER.info("[Step 08] Read coarse land polygons")
    LOGGER.info("Land dataset: %s", LAND_URL)
    land = gpd.read_file(LAND_URL).to_crs("EPSG:4326")

    LOGGER.info("[Step 09] Clip land polygons to bbox")
    land_in_bbox = gpd.overlay(
        land[["geometry"]],
        bbox_gdf[["geometry"]],
        how="intersection",
    )

    if land_in_bbox.empty:
        raise RuntimeError("bbox 内没有陆地，请检查经纬度范围。")

    LOGGER.info("[Step 10] Project geometries to equal-area CRS")
    # 用全球等面积投影计算面积
    idx_ea = idx_bbox[["tile_row", PATH_COLUMN, idx_bbox.geometry.name]].to_crs(
        "EPSG:6933"
    )
    bbox_ea = bbox_gdf.to_crs("EPSG:6933")
    land_ea = land_in_bbox.to_crs("EPSG:6933")

    LOGGER.info("[Step 11] Compute each tile area inside bbox")
    # 先计算每个瓦片在 bbox 内的面积
    tile_bbox_intersection = gpd.overlay(
        idx_ea,
        bbox_ea[["geometry"]],
        how="intersection",
    )

    tile_bbox_intersection["tile_bbox_km2"] = tile_bbox_intersection.geometry.area / 1e6

    tile_bbox_area = tile_bbox_intersection.groupby("tile_row")["tile_bbox_km2"].sum()

    LOGGER.info("[Step 12] Compute each tile land intersection area")
    # 再计算每个瓦片在 bbox 内和陆地的相交面积
    tile_land_intersection = gpd.overlay(
        idx_ea,
        land_ea[["geometry"]],
        how="intersection",
    )

    tile_land_intersection["land_km2"] = tile_land_intersection.geometry.area / 1e6

    tile_land_area = tile_land_intersection.groupby("tile_row")["land_km2"].sum()

    LOGGER.info("[Step 13] Build land and sea fraction table")
    stats = tile_bbox_area.to_frame("tile_bbox_km2")
    stats["land_km2"] = tile_land_area
    stats["land_km2"] = stats["land_km2"].fillna(0.0)
    stats["land_fraction"] = stats["land_km2"] / stats["tile_bbox_km2"]
    stats["sea_fraction"] = 1.0 - stats["land_fraction"]

    LOGGER.info("[Step 14] Select tiles using land thresholds")
    selected_rows = stats[(stats["land_fraction"] >= MIN_LAND_FRACTION)].index

    hits = idx.loc[selected_rows].copy()
    # selected_rows 的索引名也是 tile_row，避免 pandas join 时和列名歧义。
    hits.index.name = None
    hits = hits.join(stats, on="tile_row")

    if "utm_zone" in hits.columns:
        zones = sorted(map(str, hits["utm_zone"].unique()))
        LOGGER.info("Selected UTM zones:\n  %s", " ".join(zones))

    LOGGER.info("[Step 15] Build download URI list")
    tiff_uris = hits[PATH_COLUMN]
    download_uris = build_download_uris(tiff_uris)

    LOGGER.info("[Step 16] Write s5cmd download script")
    write_download_commands(download_uris)

    LOGGER.info("Download objects: %s", len(download_uris))
    LOGGER.info("Wrote %s", DOWNLOAD_CMDS)

    LOGGER.info("[Step 17] Estimate selected download size")
    objects, total_bytes = estimate_size_with_s5cmd(download_uris)

    LOGGER.info(
        "Estimated download size:\n  objects: %s\n  bytes:   %s\n  size:    %s",
        objects,
        total_bytes,
        human_size(total_bytes),
    )

    LOGGER.info("[Step 18] Log download command")
    LOGGER.info("To download:\n  s5cmd --no-sign-request run %s", DOWNLOAD_CMDS)


if __name__ == "__main__":
    main()
