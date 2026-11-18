"""Generate AEF/LULC download manifests and estimate their sizes.

用途：
  根据年份和经纬度范围，生成 AEF/LULC 下载清单并估算大小。
核心流程：
  1. 确保本地存在 AEF index parquet，必要时用 s5cmd 从公开 S3 下载。
  2. 读取 Natural Earth 陆地边界，裁剪到目标 bbox；
     用等面积投影计算陆地占比。
  3. 按 YEARS、bbox 与 AEF_MIN_LAND_FRACTION 筛选 AEF 瓦片；
     生成 TIFF/VRT 下载命令。
  4. 逐年通过 Impact Observatory STAC 查询 LULC supercell，按
     LULC_MIN_LAND_FRACTION 筛选并生成 TIFF 下载命令。
  5. 分别批量执行 s5cmd ls，汇总 AEF 与 LULC 的对象数量和估算下载大小。
参考文档：
  AEF public S3: s3://us-west-2.opendata.source.coop/tge-labs/aef/
  LULC STAC:
  https://api.impactobservatory.com/stac-aws/collections/io-10m-annual-lulc
  LULC public bucket: s3://io-10m-annual-lulc/
输入目录与命名：
  sync/step10_estimate_AEF_LULC/AEF_index.parquet；缺失时自动创建目录并
  从 INDEX_S3 下载。
  LULC 输入来自 Impact Observatory STAC items。
输出目录与命名：
  sync/step10_estimate_AEF_LULC/download_AEF.s5cmd；
  sync/step10_estimate_AEF_LULC/download_LULC.s5cmd；
  AEF 下载目标根目录为 LargeImages/AEF，LULC 下载目标根目录为
  LargeImages/LULC。
可配置参数：
  YEARS、目标 bbox、AEF/LULC 陆地占比阈值、PATH_COLUMN；
  S3/本地索引路径、输出目录与命令文件。
  s5cmd 并发 worker 数；
  LULC STAC URL、asset key、分页 limit、请求超时和 datetime 模板。
重要说明：
  需要本机可执行 s5cmd；面积计算使用 EPSG:6933；命令文件只生成下载命令，
  不直接下载影像。
  直接运行脚本时日志默认输出到 stderr。
"""

from collections.abc import Callable, Iterable, Sequence
from datetime import datetime
from datetime import timezone
import logging
from pathlib import Path
import subprocess
import tempfile
from typing import Any
from urllib.parse import unquote
from urllib.parse import urlparse

import geopandas as gpd
import requests
from shapely.geometry import box
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

# 需要处理的年份；可配置为 tuple 或 list，默认处理 2017-2024 年。
YEARS = (2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024)


# 欧洲范围
MIN_LON = -10.000
MAX_LON = 40.000
MIN_LAT = 35.0000
MAX_LAT = 70.000

# 生成的下载目标根目录
LARGE_IMAGES_DIR = Path("LargeImages")
OUT_DIR = LARGE_IMAGES_DIR / "AEF"
LULC_OUT_DIR = LARGE_IMAGES_DIR / "LULC"

# 如果瓦片在 bbox 内的部分超过 95% 都是海，则剔除
AEF_MIN_LAND_FRACTION = 0.05
LULC_MIN_LAND_FRACTION = 0.05

S3_ROOT = "s3://us-west-2.opendata.source.coop/tge-labs/aef/"
INDEX_S3 = S3_ROOT + "v1/annual/aef_index.parquet"
INDEX_LOCAL = Path("sync/step10_estimate_AEF_LULC/AEF_index.parquet")

# AEF index 中存放完整 S3 TIFF URI 的字段名
PATH_COLUMN = "path"

# s5cmd 批量命令的并发 worker 数；默认使用 100。
S5CMD_NUM_WORKERS = 100

LAND_URL = (
    "https://naturalearth.s3.amazonaws.com/110m_physical/ne_110m_land.zip"
)

DOWNLOAD_CMDS = Path("sync/step10_estimate_AEF_LULC/download_AEF.s5cmd")
LULC_DOWNLOAD_CMDS = Path("sync/step10_estimate_AEF_LULC/download_LULC.s5cmd")

LULC_STAC_COLLECTION_URL = (
    "https://api.impactobservatory.com/stac-aws/collections/io-10m-annual-lulc"
)
LULC_STAC_ITEMS_URL = LULC_STAC_COLLECTION_URL + "/items"
LULC_S3_ROOT = "s3://io-10m-annual-lulc/"
LULC_STAC_ASSET_KEY = "supercell"
LULC_STAC_ITEMS_LIMIT = 200
LULC_STAC_REQUEST_TIMEOUT_SECONDS = 30
LULC_STAC_DATETIME_TEMPLATE = "{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z"


logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def human_size(num_bytes: int | float) -> str:
    """Format a byte count in binary units."""
    num = float(num_bytes)
    for unit in ["B", "KiB", "MiB", "GiB", "TiB", "PiB"]:
        if num < 1024 or unit == "PiB":
            return f"{num:.2f} {unit}"
        num /= 1024


def ensure_index() -> None:
    """Download the AEF index only when it is missing locally."""
    if INDEX_LOCAL.exists():
        logger.info("Using existing %s", INDEX_LOCAL)
        return

    INDEX_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading AEF index...")
    cmd = [
        "s5cmd",
        "--numworkers",
        str(S5CMD_NUM_WORKERS),
        "--no-sign-request",
        "cp",
        INDEX_S3,
        str(INDEX_LOCAL),
    ]
    logger.info("+ %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def build_download_uris(tiff_uris: Iterable[object]) -> list[str]:
    """Build sorted, unique AEF TIFF and companion VRT download URIs."""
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


def aef_destination_path(uri: str, destination_root: Path) -> Path:
    """Preserve the relative AEF object path locally."""
    expected_prefix = "tge-labs/aef/"
    if expected_prefix not in uri:
        raise ValueError(f"AEF URI does not contain expected prefix: {uri}")

    rel = uri.split(expected_prefix, 1)[1]
    if not rel:
        raise ValueError(
            f"AEF URI does not contain a relative object path: {uri}"
        )
    return destination_root / rel


def lulc_destination_path(uri: str, destination_root: Path) -> Path:
    """Build a flat local path for a LULC TIFF object."""
    if not uri.startswith(LULC_S3_ROOT):
        raise ValueError(f"LULC URI must start with {LULC_S3_ROOT}: {uri}")

    filename = uri.rsplit("/", 1)[-1]
    if not filename or not filename.endswith(".tif"):
        raise ValueError(f"LULC download must be a .tif object: {uri}")
    return destination_root / filename


def write_download_commands(
    file_uris: Iterable[str],
    destination_root: Path,
    commands_path: Path,
    destination_path_for_uri: Callable[[str, Path], Path],
) -> None:
    """Write s5cmd commands with portable forward-slash target paths."""
    commands_path.parent.mkdir(parents=True, exist_ok=True)
    with commands_path.open("w", encoding="utf-8") as f:
        for uri in file_uris:
            dst = destination_path_for_uri(uri, destination_root)
            f.write(f'cp "{uri}" "{dst.as_posix()}"\n')


def format_bbox_for_stac(bbox_bounds: Sequence[float]) -> str:
    """Format bounding-box coordinates for a STAC query."""
    return ",".join(str(value) for value in bbox_bounds)


def fetch_lulc_collection_metadata() -> dict[str, Any] | None:
    """Read collection metadata or return None on failure."""
    try:
        response = requests.get(
            LULC_STAC_COLLECTION_URL,
            timeout=LULC_STAC_REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError) as exc:
        logger.warning("Unable to read LULC STAC collection metadata: %s", exc)
        return None


def find_next_href(payload: dict[str, Any]) -> str | None:
    """Return the next STAC pagination link, when present."""
    for link in payload.get("links", []):
        if link.get("rel") == "next" and link.get("href"):
            return link["href"]
    return None


def fetch_lulc_stac_items(
    year: int, bbox_bounds: Sequence[float]
) -> list[dict[str, Any]]:
    """Fetch all LULC STAC pages for a year and bounding box."""
    bbox_text = format_bbox_for_stac(bbox_bounds)
    params = {
        "bbox": bbox_text,
        "datetime": LULC_STAC_DATETIME_TEMPLATE.format(year=year),
        "limit": LULC_STAC_ITEMS_LIMIT,
    }
    endpoint = LULC_STAC_ITEMS_URL
    features = []

    while endpoint is not None:
        try:
            response = requests.get(
                endpoint,
                params=params,
                timeout=LULC_STAC_REQUEST_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise RuntimeError(
                "Failed to fetch LULC STAC items "
                f"for year={year}, bbox={bbox_text}, endpoint={endpoint}"
            ) from exc

        if not isinstance(payload, dict):
            raise RuntimeError(
                "Invalid LULC STAC item response "
                f"for year={year}, bbox={bbox_text}, endpoint={endpoint}: "
                "response JSON is not an object"
            )

        page_features = payload.get("features")
        if not isinstance(page_features, list):
            raise RuntimeError(
                "Invalid LULC STAC item response "
                f"for year={year}, bbox={bbox_text}, endpoint={endpoint}: "
                "features is not a list"
            )

        features.extend(page_features)
        endpoint = find_next_href(payload)
        params = None

    if not features:
        raise RuntimeError(
            "No LULC STAC items returned "
            f"for year={year}, bbox={bbox_text}, "
            f"endpoint={LULC_STAC_ITEMS_URL}"
        )

    return features


def lulc_asset_href_to_s3_uri(href: str) -> tuple[str, str]:
    """Convert a LULC asset URL into its S3 URI and filename."""
    parsed = urlparse(href)
    filename = unquote(Path(parsed.path).name)
    if not filename or not filename.endswith(".tif"):
        raise ValueError(
            f"LULC asset href does not point to a .tif object: {href}"
        )
    return LULC_S3_ROOT + filename, filename


def lulc_supercell_id_from_filename(filename: str, year: int) -> str:
    """Extract the LULC supercell identifier from a TIFF filename."""
    stem = Path(filename).stem
    year_suffix = f"_{year}"
    if stem.endswith(year_suffix):
        return stem[: -len(year_suffix)]
    if "_" in stem:
        return stem.rsplit("_", 1)[0]
    return stem


def parse_lulc_stac_features(
    features: Iterable[dict[str, Any]], year: int, bbox_bounds: Sequence[float]
) -> gpd.GeoDataFrame:
    """Validate STAC items and build unique LULC tile geometries."""
    bbox_text = format_bbox_for_stac(bbox_bounds)
    records = []
    seen_s3_uris = set()

    for feature in features:
        if not isinstance(feature, dict):
            raise ValueError(
                "LULC STAC feature is not an object "
                f"for year={year}, bbox={bbox_text}"
            )

        item_id = feature.get("id")
        if not item_id:
            raise ValueError(
                "LULC STAC feature is missing id "
                f"for year={year}, bbox={bbox_text}"
            )

        feature_geometry = feature.get("geometry")
        if feature_geometry is None:
            raise ValueError(
                "LULC STAC feature "
                f"{item_id} is missing geometry "
                f"for year={year}, bbox={bbox_text}"
            )

        assets = feature.get("assets")
        if not isinstance(assets, dict):
            raise ValueError(
                "LULC STAC feature "
                f"{item_id} is missing assets "
                f"for year={year}, bbox={bbox_text}"
            )

        asset = assets.get(LULC_STAC_ASSET_KEY)
        if not isinstance(asset, dict) or not asset.get("href"):
            raise ValueError(
                "LULC STAC feature "
                f"{item_id} is missing assets.{LULC_STAC_ASSET_KEY}.href "
                f"for year={year}, bbox={bbox_text}"
            )

        try:
            s3_uri, filename = lulc_asset_href_to_s3_uri(asset["href"])
        except ValueError as exc:
            raise ValueError(
                "LULC STAC feature "
                f"{item_id} has invalid assets.{LULC_STAC_ASSET_KEY}.href "
                f"for year={year}, bbox={bbox_text}"
            ) from exc

        if s3_uri in seen_s3_uris:
            continue
        seen_s3_uris.add(s3_uri)

        try:
            parsed_geometry = shape(feature_geometry)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(
                "LULC STAC feature "
                f"{item_id} has invalid geometry "
                f"for year={year}, bbox={bbox_text}"
            ) from exc

        records.append(
            {
                "item_id": item_id,
                "supercell_id": lulc_supercell_id_from_filename(
                    filename, year
                ),
                "year": year,
                "s3_uri": s3_uri,
                "filename": filename,
                "geometry": parsed_geometry,
            }
        )

    return gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:4326")


def estimate_size_with_s5cmd(file_uris: Iterable[str]) -> tuple[int, int]:
    """Estimate object count and total bytes using s5cmd ls."""
    with tempfile.NamedTemporaryFile(
        "w", suffix=".s5cmd", delete=False, encoding="utf-8"
    ) as f:
        cmd_file = Path(f.name)
        for uri in file_uris:
            f.write(f'ls "{uri}"\n')

    logger.info("Estimating download size with s5cmd...")

    try:
        result = subprocess.run(
            [
                "s5cmd",
                "--numworkers",
                str(S5CMD_NUM_WORKERS),
                "--no-sign-request",
                "run",
                str(cmd_file),
            ],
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


def normalize_to_epsg4326(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Assign missing WGS84 CRS or reproject to WGS84."""
    if gdf.crs is None:
        return gdf.set_crs("EPSG:4326")
    return gdf.to_crs("EPSG:4326")


def build_target_bbox() -> tuple[BaseGeometry, gpd.GeoDataFrame]:
    """Build the configured bounding box and its WGS84 frame."""
    bbox = box(MIN_LON, MIN_LAT, MAX_LON, MAX_LAT)
    bbox_gdf = gpd.GeoDataFrame(
        {"name": ["target_bbox"]},
        geometry=[bbox],
        crs="EPSG:4326",
    )
    return bbox, bbox_gdf


def read_land_in_bbox(bbox_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Intersect land geometries with the target bounding box."""
    logger.info("Land dataset: %s", LAND_URL)
    land = gpd.read_file(LAND_URL).to_crs("EPSG:4326")
    land_in_bbox = gpd.overlay(
        land[["geometry"]],
        bbox_gdf[["geometry"]],
        how="intersection",
    )

    if land_in_bbox.empty:
        raise RuntimeError("bbox 内没有陆地，请检查经纬度范围。")

    return land_in_bbox


def add_land_fraction_columns(
    candidates: gpd.GeoDataFrame,
    row_id_column: str,
    bbox_gdf: gpd.GeoDataFrame,
    land_in_bbox: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Compute land and sea fractions inside the target bbox."""
    result = normalize_to_epsg4326(candidates).copy()
    for column in (
        "tile_bbox_km2",
        "land_km2",
        "land_fraction",
        "sea_fraction",
    ):
        if column in result.columns:
            result = result.drop(columns=[column])

    if result.empty:
        result["tile_bbox_km2"] = []
        result["land_km2"] = []
        result["land_fraction"] = []
        result["sea_fraction"] = []
        return result

    if row_id_column not in result.columns:
        raise ValueError(f"候选数据缺少行 ID 字段: {row_id_column}")

    candidates_ea = result.loc[
        result.geometry.geom_type.isin(["Polygon", "MultiPolygon"]),
        [row_id_column, result.geometry.name],
    ].to_crs("EPSG:6933")
    bbox_ea = bbox_gdf.to_crs("EPSG:6933")
    land_ea = land_in_bbox.to_crs("EPSG:6933")

    stats = result[[row_id_column]].copy()
    stats["tile_bbox_km2"] = 0.0
    stats["land_km2"] = 0.0

    tile_bbox_intersection = gpd.overlay(
        candidates_ea,
        bbox_ea[["geometry"]],
        how="intersection",
    )
    if not tile_bbox_intersection.empty:
        tile_bbox_intersection["tile_bbox_km2"] = (
            tile_bbox_intersection.geometry.area / 1e6
        )
        tile_bbox_area = tile_bbox_intersection.groupby(row_id_column)[
            "tile_bbox_km2"
        ].sum()
        stats = stats.merge(
            tile_bbox_area.rename("computed_tile_bbox_km2"),
            on=row_id_column,
            how="left",
        )
        stats["tile_bbox_km2"] = stats["computed_tile_bbox_km2"].fillna(0.0)
        stats = stats.drop(columns=["computed_tile_bbox_km2"])

    tile_land_intersection = gpd.overlay(
        candidates_ea,
        land_ea[["geometry"]],
        how="intersection",
    )
    if not tile_land_intersection.empty:
        tile_land_intersection["land_km2"] = (
            tile_land_intersection.geometry.area / 1e6
        )
        tile_land_area = tile_land_intersection.groupby(row_id_column)[
            "land_km2"
        ].sum()
        stats = stats.merge(
            tile_land_area.rename("computed_land_km2"),
            on=row_id_column,
            how="left",
        )
        stats["land_km2"] = stats["computed_land_km2"].fillna(0.0)
        stats = stats.drop(columns=["computed_land_km2"])

    stats["land_fraction"] = 0.0
    has_area = stats["tile_bbox_km2"] > 0
    stats.loc[has_area, "land_fraction"] = (
        stats.loc[has_area, "land_km2"] / stats.loc[has_area, "tile_bbox_km2"]
    )
    stats["sea_fraction"] = 1.0 - stats["land_fraction"]

    return result.merge(stats, on=row_id_column, how="left")


def log_download_summary(
    dataset_name: str,
    download_uris: Sequence[str],
    objects: int,
    total_bytes: int,
    *,
    commands_path: Path,
) -> None:
    """Log the estimated download size and runnable manifest command."""
    logger.info("%s download objects: %s", dataset_name, len(download_uris))
    logger.info("%s wrote %s", dataset_name, commands_path)
    logger.info(
        "%s estimated download size:\n  objects: %s\n  "
        "bytes:   %s\n  size:    %s",
        dataset_name,
        objects,
        total_bytes,
        human_size(total_bytes),
    )
    logger.info(
        "To download %s:\n  %s run %s",
        dataset_name,
        f"s5cmd --numworkers {S5CMD_NUM_WORKERS} --no-sign-request",
        commands_path,
    )


def run_aef_pipeline(
    bbox: BaseGeometry,
    bbox_gdf: gpd.GeoDataFrame,
    land_in_bbox: gpd.GeoDataFrame,
) -> dict[str, Any]:
    """Write an AEF manifest and estimate its download size."""
    logger.info("Read AEF index")
    idx = gpd.read_parquet(INDEX_LOCAL)
    idx = normalize_to_epsg4326(idx)

    logger.info("Filter AEF index to years %s", YEARS)
    idx = idx[idx["year"].isin(YEARS)].copy()
    idx = idx.reset_index(drop=True)
    idx["tile_row"] = idx.index

    logger.info("Validate AEF tile path column")
    if PATH_COLUMN not in idx.columns:
        raise ValueError(
            f"找不到路径字段 {PATH_COLUMN!r}。索引字段为: {list(idx.columns)}"
        )
    logger.info("Path column: %s", PATH_COLUMN)

    logger.info("Filter AEF tiles by bbox")
    idx_bbox = idx[idx.geometry.intersects(bbox)].copy()
    logger.info("AEF tiles intersecting bbox: %s", len(idx_bbox))

    logger.info("Compute AEF land fractions")
    idx_with_stats = add_land_fraction_columns(
        idx_bbox,
        "tile_row",
        bbox_gdf,
        land_in_bbox,
    )
    hits = idx_with_stats[
        idx_with_stats["land_fraction"] >= AEF_MIN_LAND_FRACTION
    ].copy()

    if "utm_zone" in hits.columns:
        zones = sorted(map(str, hits["utm_zone"].unique()))
        logger.info("Selected AEF UTM zones:\n  %s", " ".join(zones))

    logger.info("Build AEF download URI list")
    tiff_uris = hits[PATH_COLUMN]
    download_uris = build_download_uris(tiff_uris)

    logger.info("Write AEF s5cmd download script")
    write_download_commands(
        download_uris, OUT_DIR, DOWNLOAD_CMDS, aef_destination_path
    )
    objects, total_bytes = estimate_size_with_s5cmd(download_uris)
    log_download_summary(
        "AEF", download_uris, objects, total_bytes, commands_path=DOWNLOAD_CMDS
    )

    return {
        "dataset": "AEF",
        "download_uris": download_uris,
        "objects": objects,
        "total_bytes": total_bytes,
        "commands_path": DOWNLOAD_CMDS,
    }


def log_lulc_collection_metadata(metadata: object) -> None:
    """Log LULC collection metadata and malformed responses."""
    if metadata is None:
        return

    if not isinstance(metadata, dict):
        logger.warning(
            "Malformed or unexpected LULC STAC collection metadata: %s",
            type(metadata).__name__,
        )
        return

    extent = metadata.get("extent")
    temporal = extent.get("temporal") if isinstance(extent, dict) else None
    interval = (
        temporal.get("interval") if isinstance(temporal, dict) else "unknown"
    )
    if not isinstance(interval, list):
        interval = "unknown"

    logger.info(
        "LULC STAC collection metadata: "
        "stac_version=%s title=%s temporal_extent=%s",
        metadata.get("stac_version", "unknown"),
        metadata.get("title", "unknown"),
        interval,
    )


def run_lulc_pipeline(
    bbox: BaseGeometry,
    bbox_gdf: gpd.GeoDataFrame,
    land_in_bbox: gpd.GeoDataFrame,
) -> dict[str, Any]:
    """Write a LULC manifest and estimate its download size."""
    metadata = fetch_lulc_collection_metadata()
    log_lulc_collection_metadata(metadata)

    bbox_bounds = bbox.bounds
    download_uris = []

    for year in YEARS:
        features = fetch_lulc_stac_items(year, bbox_bounds)
        lulc_tiles = parse_lulc_stac_features(features, year, bbox_bounds)
        lulc_tiles = lulc_tiles[lulc_tiles.geometry.intersects(bbox)].copy()
        lulc_tiles = lulc_tiles.reset_index(drop=True)
        lulc_tiles["tile_row"] = lulc_tiles.index

        logger.info(
            "LULC STAC items intersecting bbox for year %s: %s",
            year,
            len(lulc_tiles),
        )
        lulc_with_stats = add_land_fraction_columns(
            lulc_tiles,
            "tile_row",
            bbox_gdf,
            land_in_bbox,
        )
        hits = lulc_with_stats[
            lulc_with_stats["land_fraction"] > LULC_MIN_LAND_FRACTION
        ].copy()

        if hits.empty:
            raise RuntimeError(
                "No LULC STAC items remain after land filtering "
                f"for year={year}, bbox={format_bbox_for_stac(bbox_bounds)}"
            )

        download_uris.extend(hits["s3_uri"].tolist())

    download_uris = list(dict.fromkeys(download_uris))
    write_download_commands(
        download_uris,
        LULC_OUT_DIR,
        LULC_DOWNLOAD_CMDS,
        lulc_destination_path,
    )
    objects, total_bytes = estimate_size_with_s5cmd(download_uris)
    log_download_summary(
        "LULC",
        download_uris,
        objects,
        total_bytes,
        commands_path=LULC_DOWNLOAD_CMDS,
    )

    return {
        "dataset": "LULC",
        "download_uris": download_uris,
        "objects": objects,
        "total_bytes": total_bytes,
        "commands_path": LULC_DOWNLOAD_CMDS,
    }


def main() -> None:
    """Generate configured AEF and LULC download estimates."""
    bbox_text = format_bbox_for_stac((MIN_LON, MIN_LAT, MAX_LON, MAX_LAT))
    logger.info(
        "Step10 run timestamp UTC: %s", datetime.now(timezone.utc).isoformat()
    )
    logger.info("Configured YEARS=%s bbox=%s", YEARS, bbox_text)
    logger.info("AEF index: %s", INDEX_LOCAL)
    logger.info("LULC STAC collection URL: %s", LULC_STAC_COLLECTION_URL)
    logger.info("LULC STAC items URL: %s", LULC_STAC_ITEMS_URL)

    logger.info("[Step 01] Ensure AEF index is available")
    ensure_index()

    logger.info("[Step 02] Create target bounding box")
    bbox, bbox_gdf = build_target_bbox()

    logger.info("[Step 03] Read and clip land polygons")
    land_in_bbox = read_land_in_bbox(bbox_gdf)

    logger.info("[Step 04] Run AEF pipeline")
    run_aef_pipeline(bbox, bbox_gdf, land_in_bbox)

    logger.info("[Step 05] Run LULC pipeline")
    run_lulc_pipeline(bbox, bbox_gdf, land_in_bbox)


if __name__ == "__main__":
    main()
