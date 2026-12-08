"""按年导出预测瓦片的树属面积 CSV 和带有相同属性的 Shapefile.

INPUT_DIR 指向含年份、UTM 子目录的批次. YEARS 和 UTM_ZONES 可限定范围.
OUTPUT_DIR 中各年得到 tile_label_counts_<年份>.csv 和同名面 Shapefile.
每次从 TIFF 重算, 同一 UTM 收齐后写出分区 Arrow 并追加到年度临时文件.
NUM_CPU 控制区内并发. 各工作进程独立读取单张 TIFF, 整批复用一个进程池.
工作进程意外退出会中止批次, 已发布年度及本年已写成的分区文件保留.
正式年度 CSV 和图层发布并能打开后清理本轮的 Arrow, 失败时保留已写分区.
ALNUS、BETULA、FAGUS、POPULUS 来自 predicted_class 的类别 1 至 4,
每个有效类别像元固定计 0.0001 平方千米. UNCERT 取五带均有效像元的
1 减最高概率的平均值, 含背景. 无有效概率时均值留空.
UN_GT05 是分类有效像元中不确定性 >= 0.5 的数量比例, 含背景, 取值 0 到 1.
分类全为 NoData 时比例留空. 分类有效位置缺概率时比例留空并记 ERR=1.
外框取完整像元外缘, 每边八段, 坐标为 WGS84 经度、纬度.
任一项失败时 ERR 为 1, 其余成功项仍写出. 无法定位时保留空几何记录.
"""

from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
import csv
from decimal import Decimal
from functools import partial
from itertools import groupby
from itertools import pairwise
import json
import logging
from multiprocessing import get_context
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TypeAlias
import warnings

from affine import Affine
import joblib
import numpy as np
import pyarrow as pa
import pyogrio
import rasterio
from rasterio.errors import NotGeoreferencedWarning
from rasterio.errors import RasterioError
from rasterio.io import DatasetReader
from rasterio.transform import xy
from rasterio.warp import transform
from rasterio.windows import Window
from shapely.geometry import Polygon

# 输入目录结构为 <批次>/<年份>/<UTM>/<瓦片名>.tif.
INPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "LargeImages"
    / "predictions"
    / "20261119-002243-882943"
)
# 年度 CSV 和 Shapefile 的保存目录, 默认在脚本旁.
OUTPUT_DIR = Path("LargeImages/analysis/")

# 填写目录名元组, 如 ("2017", "2024") 和 ("32N",). None 遍历全部.
YEARS: tuple[str, ...] | None = None

UTM_ZONES: tuple[str, ...] | None = None

# 区内进程上限, 默认 4. 1 在主进程依次计算, -1 取可用逻辑核心数.
NUM_CPU = 120

CLASS_CODES = (1, 2, 3, 4)
PROBABILITY_CLASSES = ("background", "Alnus", "Betula", "Fagus", "Populus")
PROBABILITY_DENOMINATOR = 10000
MAX_PROBABILITY_AT_HALF = PROBABILITY_DENOMINATOR // 2
EDGE_SEGMENTS = 8
PIXEL_AREA_KM2 = Decimal("0.0001")
AREA_FIELDS = tuple(PROBABILITY_CLASSES[i].upper() for i in CLASS_CODES)
LAYER_SCHEMA = pa.schema(
    [
        ("TILE", pa.string()),
        ("YEAR", pa.string()),
        ("UTM", pa.string()),
        *((field, pa.decimal128(18, 4)) for field in AREA_FIELDS),
        ("ERR", pa.int32()),
        ("UNCERT", pa.float64()),
        ("UN_GT05", pa.float64()),
        ("geometry", pa.binary()),
    ]
)
CSV_FIELDS = tuple(LAYER_SCHEMA.names[:-1])
OUTPUT_SUFFIXES = (".csv", ".dbf", ".cpg", ".prj", ".shx", ".shp")
SPATIAL_INDEX_SUFFIXES = (".qix", ".sbn", ".sbx")
UTM_PATTERN = r"(?:0?[1-9]|[1-5][0-9]|60)[NS]"
READ_ERRORS = (OSError, RasterioError, ValueError)
TileRow: TypeAlias = dict[str, str | int | float | Decimal | None]
TileResult: TypeAlias = tuple[TileRow, list[tuple[float, float]] | None]
TileMapper: TypeAlias = Callable[[Sequence[Path]], Iterable[TileResult]]
logger = logging.getLogger(__name__)


def calculate_footprint(dataset: DatasetReader) -> list[tuple[float, float]]:
    """从 TIFF 地理参考返回逆时针的 WGS84 经度、纬度外环."""
    if dataset.crs is None:
        message = "瓦片缺少坐标系"
        raise ValueError(message)
    with warnings.catch_warnings():
        warnings.simplefilter("error", NotGeoreferencedWarning)
        try:
            affine = Affine.from_gdal(*dataset.read_transform())
        except NotGeoreferencedWarning as exc:
            message = "瓦片缺少仿射地理变换"
            raise ValueError(message) from exc
    if affine.determinant == 0:
        message = "瓦片仿射地理变换退化"
        raise ValueError(message)

    width, height = dataset.width, dataset.height
    corners = [(0, 0), (0, height), (width, height), (width, 0), (0, 0)]
    border = np.concatenate(
        [
            np.linspace(start, end, EDGE_SEGMENTS, endpoint=False)
            for start, end in pairwise(corners)
        ]
    )
    east, north = xy(affine, border[:, 1], border[:, 0], offset="ul")
    lon, lat = transform(dataset.crs, "OGC:CRS84", east, north)
    vertices = np.column_stack((lon, lat))
    if not np.isfinite(vertices).all():
        message = "外框包含无效的经纬度"
        raise ValueError(message)
    # 平移到首角后计算有向面积, 保留小瓦片的浮点精度.
    x, y = (vertices - vertices[0]).T
    twice_area = np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])
    if twice_area == 0:
        message = "外框投影后的面积为零"
        raise ValueError(message)
    ring = list(zip(lon, lat, strict=True))
    ring.append(ring[0])
    return ring if twice_area > 0 else ring[::-1]


def calculate_label(label_band: rasterio.Band) -> dict[str, int]:
    """按原生块统计单波段中属于四个目标类别的有效像元."""
    dataset = label_band.ds
    index = label_band.bidx
    nodata = dataset.nodatavals[index - 1]
    valid_codes = [code for code in CLASS_CODES if code != nodata]
    counts = {str(code): 0 for code in CLASS_CODES}
    for _, window in dataset.block_windows(index):
        values = dataset.read(index, window=window, masked=True).compressed()
        for code in valid_codes:
            counts[str(code)] += int(np.count_nonzero(values == code))
    return counts


def _probability_indexes(bands: Sequence[rasterio.Band]) -> tuple[int, ...]:
    """核对同源单波段引用及导出概率的整数编码."""
    band_error = "需要同一数据集的五个不同概率波段"
    if len(bands) != len(PROBABILITY_CLASSES):
        raise ValueError(band_error)
    dataset = bands[0].ds
    if any(
        band.ds is not dataset or not isinstance(band.bidx, (int, np.integer))
        for band in bands
    ):
        raise ValueError(band_error)
    indexes = tuple(int(band.bidx) for band in bands)
    if len(set(indexes)) != len(indexes) or not set(indexes).issubset(
        dataset.indexes
    ):
        raise ValueError(band_error)
    for index in indexes:
        pos = index - 1
        if (
            dataset.dtypes[pos] != "int16"
            or dataset.scales[pos] != 1 / PROBABILITY_DENOMINATOR
            or dataset.offsets[pos] != 0
        ):
            message = f"概率波段 {index} 的类型、缩放或偏移与导出编码不符"
            raise ValueError(message)
    return indexes


def _block_probabilities(
    block: np.ma.MaskedArray, nodata: Sequence[float | None]
) -> tuple[np.ndarray, np.ndarray, bool]:
    """返回逐像元最大概率、五带均有效的掩膜及是否存在越界观测值."""
    raw = block.data
    valid = ~np.ma.getmaskarray(block)
    for band, missing in enumerate(nodata):
        if missing is not None:
            valid[band] &= raw[band] != missing
    outside = valid & ((raw < 0) | (raw > PROBABILITY_DENOMINATOR))
    out_of_range = bool(np.any(outside))
    if out_of_range:
        valid &= ~outside
    return raw.max(axis=0), valid.all(axis=0), out_of_range


def _probability_windows(
    probability_bands: Sequence[rasterio.Band],
) -> Iterator[tuple[Window, np.ndarray, np.ndarray, bool]]:
    """按原生窗口读取五个概率波段, 供均值和阈值计数共同使用."""
    indexes = _probability_indexes(probability_bands)
    dataset = probability_bands[0].ds
    nodata = tuple(dataset.nodatavals[index - 1] for index in indexes)
    for _, window in dataset.block_windows(indexes[0]):
        block = dataset.read(indexes, window=window, masked=True)
        maximum, complete, out_of_range = _block_probabilities(block, nodata)
        yield window, maximum, complete, out_of_range


def _classified_threshold_counts(
    label_band: rasterio.Band,
    window: Window,
    maximum: np.ndarray,
    complete: np.ndarray,
) -> tuple[int, int]:
    """返回达标数和分类有效数. 任何分类有效像元缺少有效概率时抛错."""
    dataset, index = label_band.ds, label_band.bidx
    labels = dataset.read(index, window=window, masked=True)
    classified = ~np.ma.getmaskarray(labels)
    nodata = dataset.nodatavals[index - 1]
    if nodata is not None:
        classified &= (
            ~np.isnan(labels.data)
            if np.isnan(nodata)
            else labels.data != nodata
        )
    if np.any(classified & ~complete):
        message = "分类有效像元缺少完整有效的五类概率"
        raise ValueError(message)
    high = np.count_nonzero(classified & (maximum <= MAX_PROBABILITY_AT_HALF))
    return int(high), int(np.count_nonzero(classified))


def _uncertainty_statistics(
    probability_bands: Sequence[rasterio.Band],
    label_band: rasterio.Band | None,
) -> tuple[float | None, float | None, str | None]:
    """在各自的有效范围内返回平均不确定性、达标比例及单项错误说明."""
    sum_maximum = probability_count = 0
    high_count = classified_count = 0
    invalid_probability = False
    issue = None
    for window, maximum, complete, out_of_range in _probability_windows(
        probability_bands
    ):
        probability_count += int(np.count_nonzero(complete))
        sum_maximum += int(maximum.sum(dtype=np.int64, where=complete))
        invalid_probability |= out_of_range
        if label_band is None:
            continue
        try:
            high, classified = _classified_threshold_counts(
                label_band, window, maximum, complete
            )
        except READ_ERRORS as exc:
            issue = str(exc)
            label_band = None
        else:
            high_count += high
            classified_count += classified

    scaled_count = PROBABILITY_DENOMINATOR * probability_count
    mean = (
        (scaled_count - sum_maximum) / scaled_count if scaled_count else None
    )
    if invalid_probability:
        mean = None
        issue = f"有效概率原始值超出 [0, {PROBABILITY_DENOMINATOR}]"
    fraction = (
        high_count / classified_count
        if label_band is not None and classified_count
        else None
    )
    return mean, fraction, issue


def calculate_uncertainty(
    probability_bands: Sequence[rasterio.Band],
) -> float | None:
    """返回五类概率均有效像元的平均不确定性. 没有有效像元时返回 None."""
    mean, _, issue = _uncertainty_statistics(probability_bands, None)
    if issue is not None:
        raise ValueError(issue)
    return mean


def _label_band(dataset: DatasetReader) -> rasterio.Band:
    """从已打开的 TIFF 选取唯一的类别波段."""
    names = dataset.descriptions
    if names.count("predicted_class") != 1:
        message = "TIFF 需要一个且仅一个 predicted_class 波段"
        raise ValueError(message)
    return rasterio.band(dataset, names.index("predicted_class") + 1)


def _check_class_mapping(encoded: str, indexes: tuple[int, ...]) -> None:
    """核对映射中的类别名、类别码和实际概率波段号."""
    entries = json.loads(encoded)
    message = "class_mapping 与 TIFF 的概率波段不一致"
    if not isinstance(entries, list) or len(entries) != len(indexes):
        raise ValueError(message)
    actual = [
        (row.get("label"), row.get("code"), row.get("probability_band"))
        for row in entries
        if isinstance(row, dict)
        and type(row.get("code")) is int
        and type(row.get("probability_band")) is int
    ]
    for code, label in enumerate(PROBABILITY_CLASSES):
        if (label, code, indexes[code]) not in actual:
            raise ValueError(message)


def _probability_bands(dataset: DatasetReader) -> tuple[rasterio.Band, ...]:
    """按描述选择包括背景的五带, 并核对文件中已有的类别映射."""
    descriptions = dataset.descriptions
    names = [f"probability_{label}" for label in PROBABILITY_CLASSES]
    found = [
        name
        for name in descriptions
        if name and name.startswith("probability_")
    ]
    if sorted(found) != sorted(names):
        message = "TIFF 中需要五个唯一且与导出类别相符的概率波段"
        raise ValueError(message)
    indexes = tuple(descriptions.index(name) + 1 for name in names)
    encoded = dataset.tags().get("class_mapping")
    if encoded is not None:
        _check_class_mapping(encoded, indexes)
    return tuple(rasterio.band(dataset, index) for index in indexes)


def _tile_result(tile: Path) -> TileResult:
    """汇总同一 TIFF 的面积、不确定性和外框, 保留可计算的各项."""
    row: TileRow = dict.fromkeys(CSV_FIELDS)
    row.update(
        TILE=tile.name,
        YEAR=tile.parent.parent.name,
        UTM=tile.parent.name,
        ERR=0,
    )
    try:
        dataset = rasterio.open(tile)
    except READ_ERRORS as exc:
        logger.warning("无法打开瓦片 %s: %s", tile, exc)
        row["ERR"] = 1
        return row, None
    with dataset:
        try:
            label = _label_band(dataset)
            counts = calculate_label(label)
            row.update(
                {
                    field: counts[str(code)] * PIXEL_AREA_KM2
                    for code, field in zip(
                        CLASS_CODES, AREA_FIELDS, strict=True
                    )
                }
            )
        except READ_ERRORS as exc:
            label = None
            logger.warning("无法统计类别 %s: %s", tile, exc)
            row["ERR"] = 1
        try:
            row["UNCERT"], row["UN_GT05"], issue = _uncertainty_statistics(
                _probability_bands(dataset), label
            )
        except READ_ERRORS as exc:
            issue = str(exc)
        if issue is not None:
            logger.warning(
                "无法统计瓦片 %s 的全部不确定性指标: %s", tile, issue
            )
            row["ERR"] = 1
        try:
            ring = calculate_footprint(dataset)
        except READ_ERRORS as exc:
            logger.warning("无法定位瓦片 %s: %s", tile, exc)
            row["ERR"] = 1
            ring = None
    return row, ring


def _subdirectories(parent: Path, pattern: str) -> list[Path]:
    """按名称排序并返回符合年份或 UTM 命名的子目录."""
    return sorted(
        path
        for path in parent.iterdir()
        if re.fullmatch(pattern, path.name) and path.is_dir()
    )


def _year_tiles(year: Path, utm_zones: Sequence[str] | None) -> Iterator[Path]:
    """在所选分区中按文件名迭代最终 TIFF."""
    for zone in _subdirectories(year, UTM_PATTERN):
        if utm_zones is None or zone.name in utm_zones:
            yield from sorted(
                tile
                for tile in zone.iterdir()
                if tile.suffix.lower() == ".tif"
                and not tile.name.lower().endswith(".tmp.tif")
                and tile.is_file()
            )


def _write_annual_batch(table: pa.Table, stem: Path, *, append: bool) -> None:
    """将同一批属性和几何写入暂存的年度 CSV 和面图层."""
    with stem.with_suffix(".csv").open(
        "a" if append else "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        if not append:
            writer.writeheader()
        writer.writerows(table.select(CSV_FIELDS).to_pylist())
    pyogrio.write_arrow(
        table,
        stem.with_suffix(".shp"),
        driver="ESRI Shapefile",
        geometry_name="geometry",
        geometry_type="Polygon",
        crs="EPSG:4326",
        encoding="UTF-8",
        append=append,
    )


def _write_zone(
    zone: Path,
    paths: Sequence[Path],
    stem: Path,
    output_dir: Path,
    map_tiles: TileMapper,
    workers: int,
    *,
    append: bool,
) -> Path:
    """收齐当前 UTM 后写分区 Arrow 及两种年度格式."""
    started = perf_counter()
    year = zone.parent.name
    logger.info(
        "开始 UTM %s/%s, 瓦片 %d, 并发上限 %d",
        year,
        zone.name,
        len(paths),
        min(workers, len(paths)),
    )
    # Shapefile 的外环为顺时针, 空几何沿用同一 schema.
    table = pa.Table.from_pylist(
        [
            {
                **row,
                "geometry": Polygon(ring[::-1]).wkb
                if ring is not None
                else None,
            }
            for row, ring in map_tiles(paths)
        ],
        schema=LAYER_SCHEMA,
    )
    staged = stem.with_name(f"{stem.name}_{zone.name}.arrow")
    with (
        staged.open("wb") as file,
        pa.ipc.new_file(file, LAYER_SCHEMA) as writer,
    ):
        writer.write_table(table)
    target = staged.replace(output_dir / staged.name)
    _write_annual_batch(table, stem, append=append)
    logger.info(
        "完成 UTM %s/%s, 瓦片 %d, ERR %d, 耗时 %.3f 秒",
        year,
        zone.name,
        table.num_rows,
        np.count_nonzero(table["ERR"]),
        perf_counter() - started,
    )
    return target


def _write_year(
    tiles: Iterable[Path],
    stem: Path,
    output_dir: Path,
    map_tiles: TileMapper,
    workers: int,
) -> list[Path]:
    """逐区调度并写出年度记录, 返回本年写成的分区文件."""
    written: list[Path] = []
    for zone, group in groupby(tiles, key=lambda tile: tile.parent):
        target = _write_zone(
            zone,
            list(group),
            stem,
            output_dir,
            map_tiles,
            workers,
            append=bool(written),
        )
        written.append(target)
    if not written:
        empty = pa.Table.from_pylist([], schema=LAYER_SCHEMA)
        _write_annual_batch(empty, stem, append=False)
    return written


def _remove_zone_files(paths: Sequence[Path]) -> None:
    """年度验证成功后逐个删除本次写成的分区文件."""
    for path in paths:
        try:
            path.unlink()
        except OSError as exc:  # ruff: ignore[try-except-in-loop] -- 后续文件仍须清理
            logger.warning("无法删除分区文件 %s: %s", path, exc)


def _replace_year_files(
    stem: Path, output_dir: Path, backup: Path, replaced: list[Path]
) -> None:
    """逐件保存旧文件并替换, 更新已发布文件的清单."""
    for suffix in OUTPUT_SUFFIXES:
        staged = stem.with_suffix(suffix)
        target = output_dir / staged.name
        if target.exists():
            copyfile(target, backup / target.name)
        staged.replace(target)
        replaced.append(target)
    # 已有的空间索引基于上次几何, 重新发布后交由 GIS 按需重建.
    for suffix in SPATIAL_INDEX_SUFFIXES:
        target = output_dir / stem.with_suffix(suffix).name
        if target.is_file():
            target.replace(backup / target.name)
            replaced.append(target)


def _restore_year_files(replaced: list[Path], backup: Path) -> None:
    """逐件恢复已经成功替换或移走的文件."""
    for target in reversed(replaced):
        previous = backup / target.name
        if previous.exists():
            previous.replace(target)
        else:
            target.unlink()


def _open_published_year(stem: Path) -> None:
    """读正式 CSV 的表头, 并通过 GDAL 打开正式图层."""
    with stem.with_suffix(".csv").open(encoding="utf-8", newline="") as file:
        next(csv.reader(file))
    pyogrio.read_info(stem.with_suffix(".shp"))


def _publish_year(stem: Path, output_dir: Path) -> None:
    """成套发布并打开同年的 CSV 和图层, 失败时恢复已替换的文件."""
    backup = stem.parent / "previous"
    backup.mkdir()
    lock = output_dir / f".{stem.name}.publish"
    lock.mkdir()
    replaced: list[Path] = []
    try:
        _replace_year_files(stem, output_dir, backup, replaced)
        _open_published_year(output_dir / stem.name)
    except BaseException:
        _restore_year_files(replaced, backup)
        raise
    finally:
        lock.rmdir()


def _summarize_years(
    input_dir: Path,
    output_dir: Path,
    years: Sequence[str] | None,
    utm_zones: Sequence[str] | None,
    workers: int,
    map_tiles: TileMapper,
) -> None:
    """使用整批共用的计算方式逐年写出、发布并清理."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for year in _subdirectories(input_dir, r"[0-9]{4}"):
        if years is not None and year.name not in years:
            continue
        with TemporaryDirectory(dir=output_dir, prefix=".tile-") as workspace:
            stem = Path(workspace) / f"tile_label_counts_{year.name}"
            zone_files = _write_year(
                _year_tiles(year, utm_zones),
                stem,
                output_dir,
                map_tiles,
                workers,
            )
            _publish_year(stem, output_dir)
            _remove_zone_files(zone_files)


def summarize_batch(
    input_dir: Path,
    output_dir: Path,
    *,
    years: Sequence[str] | None = None,
    utm_zones: Sequence[str] | None = None,
    num_cpu: int | None = None,
) -> None:
    """按年汇总所选分区, 缺省并发数使用脚本顶部的 NUM_CPU."""
    workers = NUM_CPU if num_cpu is None else num_cpu
    if workers == -1:
        workers = joblib.cpu_count()
    run_years = partial(
        _summarize_years, input_dir, output_dir, years, utm_zones, workers
    )
    if workers == 1:
        run_years(partial(map, _tile_result))
        return
    pool = ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    )
    try:
        run_years(partial(pool.map, _tile_result, chunksize=1))
    finally:
        pool.shutdown(cancel_futures=True)


def main() -> None:
    """根据脚本顶部的目录、年份和分区配置执行汇总."""
    logging.basicConfig(level=logging.INFO)
    summarize_batch(INPUT_DIR, OUTPUT_DIR, years=YEARS, utm_zones=UTM_ZONES)


if __name__ == "__main__":
    main()
