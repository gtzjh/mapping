"""读取合法年度和栅格窗口并管理流水线输入队列."""

from collections.abc import Iterable, Iterator, Sequence
import json
import logging
from pathlib import Path
import time
from typing import TypeAlias, TypeVar

import numpy as np
from numpy.typing import NDArray
from rasterio.io import DatasetReaderBase
from rasterio.windows import Window

from predictor import put
from predictor import take
from predictor import window_timing
from predictor import worker_lifecycle

Win: TypeAlias = Window | Sequence[slice | Sequence[int | float | None]]
Buf = TypeVar("Buf", bound=NDArray[np.generic])
AEF_BAND_COUNT, SOURCE_NODATA = 64, -128
AEF_BAND_NAMES = tuple(f"A{i:02d}" for i in range(AEF_BAND_COUNT))
MODEL_GROUP_TARGET_LULC = {"tree": 2, "shrub_herb": 11}
SUPPORTED_YEARS_FILENAME = "supported_years.json"
logger = logging.getLogger(__name__)


def load_supported_years(model_dir: Path) -> tuple[int, ...]:
    """读取并排序模型元数据中的合法年份."""
    path = model_dir / SUPPORTED_YEARS_FILENAME
    try:
        years = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        message = f"Invalid supported years JSON: {path}"
        raise ValueError(message) from exc
    valid = isinstance(years, list) and years
    if not valid or any(type(y) is not int or y <= 0 for y in years):
        reason = "Supported years must be a nonempty list of positive integers"
        message = f"{reason}: {path}"
        raise ValueError(message)
    return tuple(sorted(set(years)))


def discover_input_tiles(
    input_root: Path, supported_years: Iterable[int], utm_zones: Iterable[str]
) -> list[Path]:
    """按年度和路径顺序查找受支持的非临时 TIFF 文件."""
    roots = {}
    for p in sorted(input_root.iterdir()):
        num = (name := p.name).isascii() and name.isdecimal()
        if (directory := p.is_dir()) and num and not name.startswith("0"):
            roots[int(name)] = p
        elif directory:
            kind = "non-canonical year" if num else "non-year"
            logger.info("Skip %s directory: %s", kind, p)
        elif p.suffix.lower() == ".tif":
            logger.info("Skip root TIFF without a year directory: %s", p)
    logger.info("Found input years: %s", sorted(roots))
    for year in sorted(roots.keys() - set(supported_years)):
        logger.info("Skip unsupported year directory: %s", roots.pop(year))
    return [
        p
        for _, root in sorted(roots.items())
        for p in sorted(root.rglob("*.tif"))
        if p.is_file()
        and not p.name.endswith(".tmp.tif")
        and (not utm_zones or p.relative_to(root).parts[0] in utm_zones)
    ]


def validate_source(dataset: DatasetReaderBase) -> None:
    """检查输入波段、缺失值、空间参考和块布局."""
    d, n = dataset, AEF_BAND_COUNT + 1
    if d.count != n or any(t != "int8" for t in d.dtypes):
        message = "source must contain 65 int8 bands"
        raise ValueError(message)
    if any(v != SOURCE_NODATA for v in d.nodatavals):
        message = "source nodata must be -128 for every band"
        raise ValueError(message)
    if d.descriptions != (*AEF_BAND_NAMES, "LULC"):
        message = "source band descriptions must be A00-A63/LULC"
        raise ValueError(message)
    t, b = d.transform, d.bounds
    bad = d.crs is None or min(d.width, d.height) <= 0
    bad = bad or not np.isfinite(t).all() or t.a * t.e - t.b * t.d == 0
    if bad or b.left >= b.right or b.bottom >= b.top:
        message = "invalid source CRS, dimensions, transform or bounds"
        raise ValueError(message)
    if len(set(d.block_shapes)) != 1:
        message = "source bands must share block layout"
        raise ValueError(message)


def read_windows(
    width: int, height: int, window_size: int
) -> Iterator[Window]:
    """按行生成指定大小的窗口并裁剪边缘."""
    for y in range(0, height, window_size):
        for x in range(0, width, window_size):
            yield Window(x, y, window_size, window_size).crop(height, width)


def validate_lulc(lulc: np.ndarray) -> None:
    """检查土地覆盖值是否属于允许类别或缺失值."""
    valid = np.isin(lulc, (SOURCE_NODATA, *MODEL_GROUP_TARGET_LULC.values()))
    if not valid.all():
        message = f"invalid LULC values: {np.unique(lulc[~valid]).tolist()}"
        raise ValueError(message)


def prepare_inputs(
    model_path: Path,
    input_root: Path,
    utm_zones: Iterable[str],
    model_group: str,
) -> dict:
    """准备输入文件与本次源数据合同."""
    years = load_supported_years(model_path)
    return {
        "tiles": discover_input_tiles(input_root, years, utm_zones),
        "supported_years": years,
        "target_lulc": MODEL_GROUP_TARGET_LULC[model_group],
        "source_contract": {
            "feature_names": AEF_BAND_NAMES,
            "dtype": "int8",
            "nodata": SOURCE_NODATA,
            "valid_lulc": tuple(MODEL_GROUP_TARGET_LULC.values()),
        },
    }


def read_window(
    dataset: DatasetReaderBase, window: Win
) -> NDArray[np.generic]:
    """读取指定窗口并返回保留源类型的连续数组."""
    return np.ascontiguousarray(dataset.read(window=window))


def read_window_into(dataset: DatasetReaderBase, window: Win, out: Buf) -> Buf:
    """将窗口写入调用方持有的缓冲区."""
    dataset.read(window=window, out=out)
    return out


def feed_windows(source: DatasetReaderBase, context: dict) -> None:
    """在线程中按窗口读取输入."""
    c = context
    stop, pool = c["stop"], c.get("input_pool")
    c.update(read_seconds=0.0, read_windows=0)
    if c.get("record_windows"):
        c["read_timeline"] = []
    with worker_lifecycle(
        c, "input_pool", "reader_error", "read_done"
    ) as owned:
        for i, w in enumerate(
            read_windows(source.width, source.height, c["window_size"]), 1
        ):
            slot = owned["slot"] = (
                take(pool, stop) if pool is not None else None
            )
            if stop.is_set() or (pool is not None and slot is None):
                break
            t0 = time.monotonic()
            logger.info(
                "Stage begin: image_read source_relative=%s "
                "window_index=%s geometry=%s",
                c.get("source_relative"),
                i,
                tuple(w.flatten()),
            )
            if slot is None:
                values = read_window(source, w)
            else:
                shape = (AEF_BAND_COUNT + 1, int(w.height), int(w.width))
                values = slot["array"][: np.prod(shape)].reshape(shape)
                read_window_into(source, w, values)
            validate_lulc(values[AEF_BAND_COUNT])
            c["read_seconds"] += (t1 := time.monotonic()) - t0
            c["read_windows"] = i
            logger.info(
                "Stage end: image_read source_relative=%s "
                "window_index=%s wall_s=%.6f bytes=%s",
                c.get("source_relative"),
                i,
                t1 - t0,
                values.nbytes,
            )
            if c.get("record_windows"):
                c["read_timeline"].append(
                    window_timing("read", i, w, t0, finished=t1)
                )
            item = {
                "index": i,
                "window": w,
                "array": values,
                "slot": slot,
                "read_started_monotonic": t0,
                "read_seconds": t1 - t0,
            }
            if not put(c["read_queue"], item, stop):
                break
            owned["slot"] = None
