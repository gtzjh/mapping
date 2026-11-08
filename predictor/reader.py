"""读取合法年度和栅格窗口，并管理流水线输入队列."""

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextlib import suppress
import json
import logging
from pathlib import Path
from queue import Empty
from queue import Full
import time
from typing import Any

import numpy as np
from rasterio.windows import Window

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
        raise ValueError(f"Invalid supported years JSON: {path}") from exc
    valid = isinstance(years, list) and years
    if not valid or any(type(y) is not int or y <= 0 for y in years):
        reason = "Supported years must be a nonempty list of positive integers"
        raise ValueError(f"{reason}: {path}")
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


def validate_source(dataset: Any) -> None:
    """检查输入波段、缺失值、空间参考和块布局."""
    d, n = dataset, AEF_BAND_COUNT + 1
    if d.count != n or any(t != "int8" for t in d.dtypes):
        raise ValueError("source must contain 65 int8 bands")
    if any(v != SOURCE_NODATA for v in d.nodatavals):
        raise ValueError("source nodata must be -128 for every band")
    if d.descriptions != (*AEF_BAND_NAMES, "LULC"):
        raise ValueError("source band descriptions must be A00-A63/LULC")
    t, b = d.transform, d.bounds
    bad = d.crs is None or min(d.width, d.height) <= 0
    bad = bad or not np.isfinite(t).all() or t.a * t.e - t.b * t.d == 0
    if bad or b.left >= b.right or b.bottom >= b.top:
        raise ValueError("invalid source CRS, dimensions, transform or bounds")
    if len(set(d.block_shapes)) != 1:
        raise ValueError("source bands must share block layout")


def read_windows(width: int, height: int, window_size: int) -> Iterator:
    """按行生成指定大小的窗口，并裁剪边缘."""
    for y in range(0, height, window_size):
        for x in range(0, width, window_size):
            yield Window(x, y, window_size, window_size).crop(height, width)


def validate_lulc(lulc: np.ndarray) -> None:
    """检查土地覆盖值是否属于允许类别或缺失值."""
    valid = np.isin(lulc, (SOURCE_NODATA, *MODEL_GROUP_TARGET_LULC.values()))
    if not valid.all():
        raise ValueError(
            f"invalid LULC values: {np.unique(lulc[~valid]).tolist()}"
        )


def finish_worker(
    context: dict, pool: Any, slot: Any, error_key: str, *, done_key: str
) -> None:
    """归还缓冲区并发送完成信号."""
    if slot is not None:
        try:
            pool.put_nowait(slot)
        except (AttributeError, Full) as error:
            context.setdefault(error_key, error)
            context["stop"].set()
    context[done_key].set()


@contextmanager
def worker_lifecycle(
    context: dict, pool_key: str, error_key: str, done_key: str
) -> Iterator[dict]:
    """记录工作线程错误，并仅归还仍由该线程持有的缓冲区."""
    owned = {"slot": None}
    try:
        yield owned
    except Exception as error:
        context[error_key] = error
        context["stop"].set()
        with suppress(Exception):
            logger.exception("Window worker failed: %s", error_key)
    finally:
        finish_worker(
            context,
            context.get(pool_key),
            owned["slot"],
            error_key,
            done_key=done_key,
        )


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


def read_window(dataset: Any, window: Any, *, out: Any = None) -> np.ndarray:
    """读取指定窗口，可写入调用方提供的缓冲区."""
    if out is None:
        return np.ascontiguousarray(dataset.read(window=window))
    dataset.read(window=window, out=out)
    return out


def _take(queue: Any, stop: Any) -> Any:
    """等待队列条目或停止信号."""
    while not stop.is_set():
        with suppress(Empty):
            return queue.get(timeout=0.1)
    return None


def _put(queue: Any, item: Any, stop: Any) -> bool:
    """等待队列空位或停止信号."""
    while not stop.is_set():
        with suppress(Full):
            queue.put(item, timeout=0.1)
            return True
    return False


def feed_windows(source: Any, context: dict) -> None:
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
                _take(pool, stop) if pool is not None else None
            )
            if stop.is_set() or pool is not None and slot is None:
                break
            t0 = time.monotonic()
            if slot is None:
                values = np.ascontiguousarray(read_window(source, w), np.int8)
            else:
                shape = (AEF_BAND_COUNT + 1, int(w.height), int(w.width))
                values = slot["array"][: np.prod(shape)].reshape(shape)
                read_window(source, w, out=values)
            validate_lulc(values[AEF_BAND_COUNT])
            c["read_seconds"] += (t1 := time.monotonic()) - t0
            c["read_windows"] = i
            if c.get("record_windows"):
                c["read_timeline"].append(
                    {
                        "index": i,
                        "window": list(w.flatten()),
                        "read_started_monotonic": t0,
                        "read_finished_monotonic": t1,
                        "read_seconds": t1 - t0,
                    }
                )
            item = dict(
                index=i,
                window=w,
                array=values,
                slot=slot,
                read_started_monotonic=t0,
                read_seconds=t1 - t0,
            )
            if not _put(c["read_queue"], item, stop):
                break
            owned["slot"] = None
