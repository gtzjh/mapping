# Step11 LULC-AEF Alignment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `datapreparation/step11_extract.py`, an independent Step11 module that writes a 65-band GeoTIFF per AEF tile with bands 1-64 copied from AEF and band 65 containing LULC aligned to the AEF VRT grid.

**Architecture:** The module is a single independent preprocessing script following the existing `datapreparation/` style. It discovers yearly AEF VRTs and LULC rasters, rewrites AEF VRT source paths to local TIFFs, filters LULC candidates by WGS84 bbox intersection, aligns LULC through `rasterio.vrt.WarpedVRT`, and writes output in fixed 512 x 512 windows using same-directory temporary files.

**Tech Stack:** Python 3.12, `rasterio`, `numpy`, `xml.etree.ElementTree`, `logging`, `pytest`, `ruff`, run via `conda run -n mapping2`.

---

## Reference Documents

- Spec: `docs/superpowers/specs/2026-07-08-step11-lulc-aef-alignment-design.md`
- Existing style reference: `datapreparation/step11_extract_from_AEF_LULC.py`
- Required environment: `conda run -n mapping2`

## File Structure

- Create `datapreparation/step11_extract.py`
  - Responsibility: independent raster preprocessing script for adding an aligned LULC band to AEF tiles.
  - Contains Chinese top comment block, module constants, logging setup, path helpers, VRT rewrite helpers, raster metadata checks, candidate selection, windowed LULC alignment, tile processing, yearly orchestration, and `main()`.
  - It intentionally reimplements small helpers from the old Step11 module rather than importing them.
- Create `tests/test_step11_extract.py`
  - Responsibility: unit tests with tiny synthetic rasters covering contracts, path helpers, VRT rewriting, bbox filtering, LULC mosaic semantics, nodata/dtype rules, tile output, stale output removal, yearly orchestration, and metadata round-trip.
- Do not modify `datapreparation/step11_extract_from_AEF_LULC.py`.
- Do not modify Step10 modules.

## Task 1: Constants, Chinese Header, Logging, And Path Helpers

**Files:**
- Create: `datapreparation/step11_extract.py`
- Create: `tests/test_step11_extract.py`

- [ ] **Step 1: Write failing tests for constants and path helpers**

Create `tests/test_step11_extract.py` with this initial content:

```python
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import logging
from pathlib import Path
import sys

import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.transform import from_origin


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datapreparation import step11_extract as step11  # noqa: E402


@contextmanager
def capture_step11_logs(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    old_handlers = list(step11.logger.handlers)
    old_propagate = step11.logger.propagate
    for handler in old_handlers:
        step11.logger.removeHandler(handler)
    step11.logger.addHandler(caplog.handler)
    step11.logger.propagate = False
    try:
        yield
    finally:
        step11.logger.removeHandler(caplog.handler)
        for handler in old_handlers:
            step11.logger.addHandler(handler)
        step11.logger.propagate = old_propagate


def write_test_raster(
    path: Path,
    data: np.ndarray,
    *,
    transform: Affine | None = None,
    crs: str = "EPSG:4326",
    nodata: int | float | None = None,
    dtype: str | None = None,
    descriptions: tuple[str | None, ...] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raster_dtype = dtype if dtype is not None else str(data.dtype)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=data.shape[0],
        dtype=raster_dtype,
        crs=crs,
        transform=transform if transform is not None else from_origin(0.0, 2.0, 1.0, 1.0),
        nodata=nodata,
    ) as dataset:
        dataset.write(data.astype(raster_dtype, copy=False))
        if descriptions is not None:
            dataset.descriptions = descriptions


def aef_descriptions(count: int = 64) -> tuple[str, ...]:
    return tuple(f"A{i:02d}" for i in range(count))


def test_constants_and_year_paths_follow_spec(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(step11, "OUTPUT_DIR", tmp_path / "sync" / "step11_extract")

    paths = step11.year_paths(2024)

    assert step11.YEARS == (2024,)
    assert step11.AEF_DIR == Path("LargeImages/AEF/v1/annual")
    assert step11.LULC_DIR == Path("LargeImages/LULC")
    assert step11.TMP_DIR_TEMPLATE == "_tmp_{year}"
    assert step11.OUTPUT_BLOCK_SIZE == 512
    assert step11.AEF_NODATA == -128
    assert step11.LULC_SOURCE_NODATA == 0
    assert step11.OUTPUT_NODATA == -128
    assert step11.OUTPUT_DTYPE == "int8"
    assert paths == {
        "output_year_dir": tmp_path / "sync" / "step11_extract" / "2024",
        "tmp_dir": tmp_path / "sync" / "step11_extract" / "_tmp_2024",
        "tmp_vrt_dir": tmp_path / "sync" / "step11_extract" / "_tmp_2024" / "vrt",
    }


def test_find_year_aef_vrts_and_lulc_rasters_return_sorted_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    lulc_dir = tmp_path / "LULC"
    for path in (
        aef_dir / "2024" / "30N" / "b.vrt",
        aef_dir / "2024" / "30N" / "a.vrt",
        aef_dir / "2024" / "30N" / "a.tiff",
        aef_dir / "2023" / "30N" / "old.vrt",
        lulc_dir / "31T_2024.tif",
        lulc_dir / "30T_2024.tif",
        lulc_dir / "30T_2023.tif",
        lulc_dir / "notes.txt",
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "LULC_DIR", lulc_dir)

    assert step11.find_year_aef_vrts(2024) == [
        aef_dir / "2024" / "30N" / "a.vrt",
        aef_dir / "2024" / "30N" / "b.vrt",
    ]
    assert step11.find_year_lulc_rasters(2024) == [
        lulc_dir / "30T_2024.tif",
        lulc_dir / "31T_2024.tif",
    ]


def test_output_path_for_aef_vrt_preserves_year_relative_structure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    aef_dir = tmp_path / "LargeImages" / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "sync" / "step11_extract"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path = aef_dir / "2024" / "30N" / "tile-name.vrt"

    assert step11.output_path_for_aef_vrt(vrt_path, 2024) == (
        output_dir / "2024" / "30N" / "tile-name.tif"
    )


def test_configure_file_logging_adds_single_root_file_handler(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "step11_extract.log"
    root_logger = logging.getLogger()
    old_handlers = list(root_logger.handlers)
    try:
        for handler in old_handlers:
            root_logger.removeHandler(handler)

        step11.configure_file_logging(log_file)
        step11.configure_file_logging(log_file)

        file_handlers = [
            handler
            for handler in root_logger.handlers
            if isinstance(handler, logging.FileHandler)
            and Path(handler.baseFilename).resolve() == log_file.resolve()
        ]
        assert log_file.parent.is_dir()
        assert len(file_handlers) == 1
        assert file_handlers[0].level == logging.INFO
    finally:
        for handler in list(root_logger.handlers):
            handler.close()
            root_logger.removeHandler(handler)
        for handler in old_handlers:
            root_logger.addHandler(handler)
```

- [ ] **Step 2: Run tests to verify they fail because the module does not exist**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract.py -q
```

Expected: FAIL during import with `ImportError` or `ModuleNotFoundError` for `datapreparation.step11_extract`.

- [ ] **Step 3: Create the initial module with constants, logging, and path helpers**

Create `datapreparation/step11_extract.py` with:

```python
"""
用途：
  将年度 LULC 分类栅格对齐到 AEF 年度 VRT 栅格，并输出包含 64 个 AEF 波段与 1 个 LULC 波段的 GeoTIFF。
核心流程：
  1. 按 YEARS 逐年处理；每年按路径排序查找 AEF VRT 与 LULC GeoTIFF。
  2. 每个 AEF VRT 改写为指向同目录本地 TIFF 的临时 VRT，并以该 VRT 的 CRS、transform、宽高作为输出网格。
  3. 用 AEF WGS84 bbox 筛选候选 LULC，再通过 nearest-neighbor 对齐到 AEF 网格。
  4. 按固定窗口写出 AEF 原始波段和 LULC 波段；LULC nodata 与无效 AEF 像元统一写为 -128。
参考文档：
  AEF README：https://source.coop/tge-labs/aef/README.md；
  LULC STAC：https://api.impactobservatory.com/stac-aws/collections/io-10m-annual-lulc；
  设计文档：docs/superpowers/specs/2026-07-08-step11-lulc-aef-alignment-design.md。
输入目录与命名：
  LargeImages/AEF/v1/annual/<year>/**/*.vrt；
  LargeImages/LULC/*_<year>.tif。
输出目录与命名：
  sync/step11_extract/<year>/<zone>/<aef_stem>.tif；
  sync/step11_extract/_tmp_<year>/vrt 为临时改写 VRT 目录。
可配置参数：
  YEARS、AEF_DIR、LULC_DIR、OUTPUT_DIR、LOG_FILE、TMP_DIR_TEMPLATE、OUTPUT_BLOCK_SIZE、AEF_NODATA、LULC_SOURCE_NODATA、OUTPUT_NODATA、OUTPUT_DTYPE。
重要说明：
  1. 默认相对路径要求从项目根目录运行。
  2. 本模块独立于旧的 step11_extract_from_AEF_LULC.py；相似工具函数在本文件内复刻。
  3. 输出为实体 65 波段 GeoTIFF；不存在有效 LULC 覆盖的 AEF tile 不输出。
"""

from __future__ import annotations

import logging
from pathlib import Path


# 项目根目录；用于拼接默认输出路径。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 需要处理的年份；默认处理 2024 年。
YEARS = (2024,)
# AEF 年度 VRT 根目录，格式为 <year>/**/*.vrt。
AEF_DIR = Path("LargeImages/AEF/v1/annual")
# LULC GeoTIFF 根目录，格式为 *_<year>.tif。
LULC_DIR = Path("LargeImages/LULC")
# 65 波段 GeoTIFF 输出目录。
OUTPUT_DIR = PROJECT_ROOT / "sync" / "step11_extract"
# 直接运行脚本时追加写入的日志文件。
LOG_FILE = OUTPUT_DIR / "step11_extract.log"
# 年度临时目录命名模板。
TMP_DIR_TEMPLATE = "_tmp_{year}"
# 输出与处理窗口边长，单位为像元。
OUTPUT_BLOCK_SIZE = 512
# AEF 栅格 nodata 值。
AEF_NODATA = -128
# LULC 源栅格 nodata 值。
LULC_SOURCE_NODATA = 0
# 输出所有波段统一 nodata 值。
OUTPUT_NODATA = -128
# 输出 GeoTIFF 数据类型。
OUTPUT_DTYPE = "int8"
# 输出 LULC 波段名称。
LULC_BAND_NAME = "LULC"

LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
logger = logging.getLogger(__name__)


def configure_file_logging(log_file: Path) -> None:
    """为当前脚本添加一个追加写入的文件日志 handler。"""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    resolved_log_file = log_file.resolve()
    root_logger = logging.getLogger()
    for handler in root_logger.handlers:
        if isinstance(handler, logging.FileHandler) and (
            Path(handler.baseFilename).resolve() == resolved_log_file
        ):
            return

    file_handler = logging.FileHandler(resolved_log_file, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root_logger.addHandler(file_handler)


def year_paths(year: int) -> dict[str, Path]:
    """返回指定年份的输出和临时路径。"""
    tmp_dir = OUTPUT_DIR / TMP_DIR_TEMPLATE.format(year=year)
    return {
        "output_year_dir": OUTPUT_DIR / str(year),
        "tmp_dir": tmp_dir,
        "tmp_vrt_dir": tmp_dir / "vrt",
    }


def find_year_aef_vrts(year: int) -> list[Path]:
    """返回指定年份 AEF VRT，按路径排序。"""
    year_dir = AEF_DIR / str(year)
    if not year_dir.is_dir():
        return []
    return sorted(year_dir.rglob("*.vrt"))


def find_year_lulc_rasters(year: int) -> list[Path]:
    """返回指定年份 LULC GeoTIFF，按路径排序。"""
    if not LULC_DIR.is_dir():
        return []
    return sorted(LULC_DIR.glob(f"*_{year}.tif"))


def output_path_for_aef_vrt(vrt_path: Path, year: int) -> Path:
    """返回单个 AEF VRT 对应的 Step11 输出 GeoTIFF 路径。"""
    year_dir = AEF_DIR / str(year)
    try:
        relative_path = vrt_path.relative_to(year_dir)
    except ValueError:
        relative_path = Path(vrt_path.name)
    return OUTPUT_DIR / str(year) / relative_path.with_suffix(".tif")
```

- [ ] **Step 4: Run tests to verify Task 1 passes**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract.py -q
```

Expected: PASS for the four tests in Task 1.

- [ ] **Step 5: Run Ruff on new files**

Run:

```bash
conda run -n mapping2 ruff check datapreparation/step11_extract.py tests/test_step11_extract.py
```

Expected: PASS.

- [ ] **Step 6: Commit Task 1**

```bash
git add datapreparation/step11_extract.py tests/test_step11_extract.py
git commit -m "Add Step11 extract scaffolding"
```

## Task 2: AEF VRT Rewrite And Raster Metadata Validation

**Files:**
- Modify: `datapreparation/step11_extract.py`
- Modify: `tests/test_step11_extract.py`

- [ ] **Step 1: Add failing tests for VRT rewrite and AEF metadata checks**

Append these tests to `tests/test_step11_extract.py`:

```python
def test_write_local_source_vrt_rewrites_source_dataset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    source_dir = aef_dir / "2024" / "30N"
    source_dir.mkdir(parents=True)
    vrt_path = source_dir / "tile.vrt"
    local_tiff = source_dir / "tile.tiff"
    local_tiff.touch()
    vrt_path.write_text(
        """<VRTDataset rasterXSize="2" rasterYSize="2" subClass="VRTWarpedDataset">
  <GDALWarpOptions>
    <SourceDataset relativeToVRT="0">/vsis3/bucket/tile.tiff</SourceDataset>
  </GDALWarpOptions>
</VRTDataset>
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)

    rewritten_path = step11.write_local_source_vrt(vrt_path, tmp_path / "tmp_vrt")

    assert rewritten_path == tmp_path / "tmp_vrt" / "2024" / "30N" / "tile.vrt"
    text = rewritten_path.read_text(encoding="utf-8")
    assert str(local_tiff) in text
    assert "/vsis3/" not in text


def test_checked_aef_dataset_rejects_bad_band_count(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    raster_path = tmp_path / "bad.tif"
    data = np.zeros((1, 2, 2), dtype=np.int8)
    write_test_raster(
        raster_path,
        data,
        crs="EPSG:4326",
        nodata=step11.AEF_NODATA,
        descriptions=("A00",),
    )

    with rasterio.open(raster_path) as dataset:
        with capture_step11_logs(caplog), caplog.at_level(logging.WARNING, logger=step11.logger.name):
            result = step11.checked_aef_dataset(dataset)

    assert result is False
    assert "expected 64 bands" in caplog.text


def test_checked_aef_dataset_accepts_valid_aef(tmp_path: Path) -> None:
    raster_path = tmp_path / "valid.tif"
    data = np.zeros((64, 2, 2), dtype=np.int8)
    write_test_raster(
        raster_path,
        data,
        crs="EPSG:4326",
        nodata=step11.AEF_NODATA,
        descriptions=aef_descriptions(),
    )

    with rasterio.open(raster_path) as dataset:
        assert step11.checked_aef_dataset(dataset) is True


def test_raster_wgs84_bounds_returns_dataset_bounds_in_lonlat(tmp_path: Path) -> None:
    raster_path = tmp_path / "bounds.tif"
    data = np.zeros((64, 2, 2), dtype=np.int8)
    write_test_raster(
        raster_path,
        data,
        crs="EPSG:4326",
        nodata=step11.AEF_NODATA,
        descriptions=aef_descriptions(),
    )

    with rasterio.open(raster_path) as dataset:
        bounds = step11.raster_wgs84_bounds(dataset)

    assert bounds == pytest.approx((0.0, 0.0, 2.0, 2.0))
```

- [ ] **Step 2: Run the new tests to verify they fail**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_write_local_source_vrt_rewrites_source_dataset \
  tests/test_step11_extract.py::test_checked_aef_dataset_rejects_bad_band_count \
  tests/test_step11_extract.py::test_checked_aef_dataset_accepts_valid_aef \
  tests/test_step11_extract.py::test_raster_wgs84_bounds_returns_dataset_bounds_in_lonlat \
  -q
```

Expected: FAIL with missing attributes such as `write_local_source_vrt` and `checked_aef_dataset`.

- [ ] **Step 3: Add VRT rewrite and raster validation functions**

Modify imports in `datapreparation/step11_extract.py`:

```python
import logging
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import rasterio
from rasterio.warp import transform_bounds
```

Append these functions after `output_path_for_aef_vrt()`:

```python
def write_local_source_vrt(vrt_path: Path, tmp_vrt_dir: Path) -> Path:
    """将 AEF VRT 的 SourceDataset 改写为同目录本地 TIFF。"""
    local_tiff = vrt_path.with_suffix(".tiff")
    tree = ET.parse(vrt_path)
    root = tree.getroot()
    source_nodes = root.findall(".//SourceDataset")
    if not source_nodes:
        raise ValueError(f"VRT has no SourceDataset nodes: {vrt_path}")

    for source_node in source_nodes:
        source_node.text = str(local_tiff)
        source_node.set("relativeToVRT", "0")

    try:
        relative_vrt_path = vrt_path.relative_to(AEF_DIR)
    except ValueError:
        relative_vrt_path = Path(vrt_path.name)
    rewritten_path = tmp_vrt_dir / relative_vrt_path
    rewritten_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(rewritten_path, encoding="utf-8", xml_declaration=False)
    return rewritten_path


def raster_geometry_is_valid(dataset: rasterio.io.DatasetReader) -> bool:
    """检查栅格 bounds 和 transform 是否足以进行对齐。"""
    bounds = dataset.bounds
    bounds_values = (bounds.left, bounds.right, bounds.bottom, bounds.top)
    if not all(np.isfinite(value) for value in bounds_values):
        logger.warning("Skipping %s: raster bounds contain non-finite values", dataset.name)
        return False

    x_min, x_max = sorted((bounds.left, bounds.right))
    y_min, y_max = sorted((bounds.bottom, bounds.top))
    if x_min >= x_max or y_min >= y_max:
        logger.warning("Skipping %s: raster bounds are invalid: %s", dataset.name, bounds)
        return False

    transform = dataset.transform
    determinant = (transform.a * transform.e) - (transform.b * transform.d)
    if not np.isfinite(determinant) or determinant == 0:
        logger.warning("Skipping %s: raster transform is invalid: %s", dataset.name, transform)
        return False

    return True


def checked_aef_dataset(dataset: rasterio.io.DatasetReader) -> bool:
    """检查 AEF 栅格是否满足 64 波段、CRS 和几何元数据要求。"""
    if dataset.count != 64:
        logger.warning("Skipping %s: expected 64 bands, found %s", dataset.name, dataset.count)
        return False
    if dataset.crs is None:
        logger.warning("Skipping %s: raster CRS is missing", dataset.name)
        return False
    return raster_geometry_is_valid(dataset)


def raster_wgs84_bounds(dataset: rasterio.io.DatasetReader) -> tuple[float, float, float, float]:
    """返回栅格 WGS84 bbox，顺序为 lon_min、lat_min、lon_max、lat_max。"""
    bounds = dataset.bounds
    x_min, x_max = sorted((bounds.left, bounds.right))
    y_min, y_max = sorted((bounds.bottom, bounds.top))
    return transform_bounds(
        dataset.crs,
        "EPSG:4326",
        x_min,
        y_min,
        x_max,
        y_max,
        densify_pts=21,
    )
```

- [ ] **Step 4: Run Task 2 tests**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_write_local_source_vrt_rewrites_source_dataset \
  tests/test_step11_extract.py::test_checked_aef_dataset_rejects_bad_band_count \
  tests/test_step11_extract.py::test_checked_aef_dataset_accepts_valid_aef \
  tests/test_step11_extract.py::test_raster_wgs84_bounds_returns_dataset_bounds_in_lonlat \
  -q
```

Expected: PASS.

- [ ] **Step 5: Run full current Step11 extract tests and Ruff**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract.py -q
conda run -n mapping2 ruff check datapreparation/step11_extract.py tests/test_step11_extract.py
```

Expected: PASS.

- [ ] **Step 6: Commit Task 2**

```bash
git add datapreparation/step11_extract.py tests/test_step11_extract.py
git commit -m "Add Step11 AEF raster validation"
```

## Task 3: LULC Candidate Discovery By WGS84 Bounds

**Files:**
- Modify: `datapreparation/step11_extract.py`
- Modify: `tests/test_step11_extract.py`

- [ ] **Step 1: Add failing tests for bbox intersection and candidate filtering**

Append these tests:

```python
def test_bboxes_intersect_handles_touching_and_disjoint_boxes() -> None:
    assert step11.bboxes_intersect((0.0, 0.0, 2.0, 2.0), (1.0, 1.0, 3.0, 3.0))
    assert step11.bboxes_intersect((0.0, 0.0, 2.0, 2.0), (2.0, 1.0, 3.0, 3.0))
    assert not step11.bboxes_intersect((0.0, 0.0, 2.0, 2.0), (2.1, 1.0, 3.0, 3.0))


def test_find_lulc_candidates_uses_wgs84_bounds_sorted(tmp_path: Path) -> None:
    aef_path = tmp_path / "aef.tif"
    inside_lulc = tmp_path / "b_inside_2024.tif"
    outside_lulc = tmp_path / "a_outside_2024.tif"
    data_aef = np.zeros((64, 2, 2), dtype=np.int8)
    data_lulc = np.ones((1, 2, 2), dtype=np.uint8)
    write_test_raster(
        aef_path,
        data_aef,
        crs="EPSG:4326",
        nodata=step11.AEF_NODATA,
        descriptions=aef_descriptions(),
    )
    write_test_raster(
        inside_lulc,
        data_lulc,
        transform=from_origin(1.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=step11.LULC_SOURCE_NODATA,
    )
    write_test_raster(
        outside_lulc,
        data_lulc,
        transform=from_origin(10.0, 12.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=step11.LULC_SOURCE_NODATA,
    )

    with rasterio.open(aef_path) as aef_dataset:
        candidates = step11.find_lulc_candidates(aef_dataset, [outside_lulc, inside_lulc])

    assert candidates == [inside_lulc]
```

- [ ] **Step 2: Run new tests to verify they fail**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_bboxes_intersect_handles_touching_and_disjoint_boxes \
  tests/test_step11_extract.py::test_find_lulc_candidates_uses_wgs84_bounds_sorted \
  -q
```

Expected: FAIL with missing `bboxes_intersect` and `find_lulc_candidates`.

- [ ] **Step 3: Implement LULC bounds and candidate helpers**

Add this import:

```python
from rasterio.errors import RasterioIOError
```

Append these functions:

```python
def bboxes_intersect(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> bool:
    """判断两个 WGS84 bbox 是否相交或接触。"""
    left_min_lon, left_min_lat, left_max_lon, left_max_lat = left
    right_min_lon, right_min_lat, right_max_lon, right_max_lat = right
    return not (
        left_max_lon < right_min_lon
        or right_max_lon < left_min_lon
        or left_max_lat < right_min_lat
        or right_max_lat < left_min_lat
    )


def raster_path_wgs84_bounds(path: Path) -> tuple[float, float, float, float]:
    """打开栅格并返回 WGS84 bbox。"""
    with rasterio.open(path) as dataset:
        if dataset.crs is None:
            raise ValueError(f"Raster CRS is missing: {path}")
        if not raster_geometry_is_valid(dataset):
            raise ValueError(f"Raster geometry is invalid: {path}")
        return raster_wgs84_bounds(dataset)


def find_lulc_candidates(
    aef_dataset: rasterio.io.DatasetReader,
    lulc_paths: list[Path],
) -> list[Path]:
    """按 WGS84 bbox 相交关系筛选单个 AEF tile 的 LULC 候选。"""
    aef_bounds = raster_wgs84_bounds(aef_dataset)
    candidates = []
    for lulc_path in sorted(lulc_paths):
        try:
            lulc_bounds = raster_path_wgs84_bounds(lulc_path)
        except (RasterioIOError, ValueError, RuntimeError) as exc:
            logger.warning("Skipping LULC candidate %s: %s", lulc_path, exc)
            continue
        if bboxes_intersect(aef_bounds, lulc_bounds):
            candidates.append(lulc_path)
    return candidates
```

- [ ] **Step 4: Run Task 3 tests and full file**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_bboxes_intersect_handles_touching_and_disjoint_boxes \
  tests/test_step11_extract.py::test_find_lulc_candidates_uses_wgs84_bounds_sorted \
  -q
conda run -n mapping2 pytest tests/test_step11_extract.py -q
conda run -n mapping2 ruff check datapreparation/step11_extract.py tests/test_step11_extract.py
```

Expected: PASS.

- [ ] **Step 5: Commit Task 3**

```bash
git add datapreparation/step11_extract.py tests/test_step11_extract.py
git commit -m "Add Step11 LULC candidate filtering"
```

## Task 4: Output Windows, Profile, And Metadata Round Trip

**Files:**
- Modify: `datapreparation/step11_extract.py`
- Modify: `tests/test_step11_extract.py`

- [ ] **Step 1: Add failing tests for fixed output windows and profile metadata**

Append these tests:

```python
def test_destination_windows_use_fixed_block_size_and_clip_edges() -> None:
    windows = list(step11.destination_windows(width=5, height=4, block_size=3))

    assert [(window.col_off, window.row_off, window.width, window.height) for window in windows] == [
        (0, 0, 3, 3),
        (3, 0, 2, 3),
        (0, 3, 3, 1),
        (3, 3, 2, 1),
    ]


def test_build_output_profile_and_band_descriptions_round_trip(tmp_path: Path) -> None:
    aef_path = tmp_path / "aef.tif"
    output_path = tmp_path / "out.tif"
    data = np.zeros((64, 4, 4), dtype=np.int8)
    write_test_raster(
        aef_path,
        data,
        crs="EPSG:4326",
        nodata=step11.AEF_NODATA,
        descriptions=aef_descriptions(),
    )

    with rasterio.open(aef_path) as aef_dataset:
        profile = step11.build_output_profile(aef_dataset)
        with rasterio.open(output_path, "w", **profile) as output:
            step11.set_output_band_descriptions(output, aef_dataset)
            output.write(np.zeros((65, 4, 4), dtype=np.int8))

    with rasterio.open(output_path) as result:
        assert result.count == 65
        assert result.crs.to_string() == "EPSG:4326"
        assert result.nodata == step11.OUTPUT_NODATA
        assert result.descriptions[:3] == ("A00", "A01", "A02")
        assert result.descriptions[63] == "A63"
        assert result.descriptions[64] == step11.LULC_BAND_NAME
        assert result.dtypes[0] in {"int8", "uint8"}
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_destination_windows_use_fixed_block_size_and_clip_edges \
  tests/test_step11_extract.py::test_build_output_profile_and_band_descriptions_round_trip \
  -q
```

Expected: FAIL with missing `destination_windows` and `build_output_profile`.

- [ ] **Step 3: Implement output window and metadata helpers**

Add imports:

```python
from collections.abc import Iterator

import rasterio.windows
```

Append:

```python
def destination_windows(
    *,
    width: int,
    height: int,
    block_size: int = OUTPUT_BLOCK_SIZE,
) -> Iterator[rasterio.windows.Window]:
    """按固定输出块大小生成覆盖完整目标栅格的窗口。"""
    for row_off in range(0, height, block_size):
        window_height = min(block_size, height - row_off)
        for col_off in range(0, width, block_size):
            window_width = min(block_size, width - col_off)
            yield rasterio.windows.Window(
                col_off=col_off,
                row_off=row_off,
                width=window_width,
                height=window_height,
            )


def build_output_profile(aef_dataset: rasterio.io.DatasetReader) -> dict[str, object]:
    """基于 AEF VRT 元数据构造 65 波段输出 GeoTIFF profile。"""
    profile = aef_dataset.profile.copy()
    profile.update(
        driver="GTiff",
        count=65,
        dtype=OUTPUT_DTYPE,
        nodata=OUTPUT_NODATA,
        width=aef_dataset.width,
        height=aef_dataset.height,
        crs=aef_dataset.crs,
        transform=aef_dataset.transform,
        tiled=True,
        blockxsize=OUTPUT_BLOCK_SIZE,
        blockysize=OUTPUT_BLOCK_SIZE,
        compress="deflate",
        predictor=2,
        BIGTIFF="IF_SAFER",
    )
    return profile


def set_output_band_descriptions(
    output: rasterio.io.DatasetWriter,
    aef_dataset: rasterio.io.DatasetReader,
) -> None:
    """设置输出前 64 个 AEF 波段名称和第 65 个 LULC 波段名称。"""
    aef_descriptions_tuple = tuple(
        description if description else f"A{band_index:02d}"
        for band_index, description in enumerate(aef_dataset.descriptions[:64])
    )
    output.descriptions = aef_descriptions_tuple + (LULC_BAND_NAME,)
```

- [ ] **Step 4: Run Task 4 tests and checks**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_destination_windows_use_fixed_block_size_and_clip_edges \
  tests/test_step11_extract.py::test_build_output_profile_and_band_descriptions_round_trip \
  -q
conda run -n mapping2 pytest tests/test_step11_extract.py -q
conda run -n mapping2 ruff check datapreparation/step11_extract.py tests/test_step11_extract.py
```

Expected: PASS.

- [ ] **Step 5: Commit Task 4**

```bash
git add datapreparation/step11_extract.py tests/test_step11_extract.py
git commit -m "Add Step11 output raster helpers"
```

## Task 5: Windowed LULC Alignment And Mosaic Semantics

**Files:**
- Modify: `datapreparation/step11_extract.py`
- Modify: `tests/test_step11_extract.py`

- [ ] **Step 1: Add failing tests for nearest alignment, valid overwrite, nodata preservation, and invalid values**

Append:

```python
def test_read_lulc_mosaic_same_grid_nearest_and_nodata_conversion(tmp_path: Path) -> None:
    aef_path = tmp_path / "aef.tif"
    lulc_path = tmp_path / "lulc_2024.tif"
    aef_data = np.zeros((64, 2, 2), dtype=np.int8)
    lulc_data = np.array([[[1, 0], [2, 3]]], dtype=np.uint8)
    transform = from_origin(0.0, 2.0, 1.0, 1.0)
    write_test_raster(aef_path, aef_data, transform=transform, crs="EPSG:4326", nodata=-128, descriptions=aef_descriptions())
    write_test_raster(lulc_path, lulc_data, transform=transform, crs="EPSG:4326", nodata=0)

    with rasterio.open(aef_path) as aef_dataset:
        with step11.open_lulc_vrts([lulc_path], aef_dataset) as lulc_vrts:
            result = step11.read_lulc_mosaic(lulc_vrts, rasterio.windows.Window(0, 0, 2, 2))

    assert result.tolist() == [[1, -128], [2, 3]]


def test_read_lulc_mosaic_later_valid_overrides_but_later_nodata_does_not(tmp_path: Path) -> None:
    aef_path = tmp_path / "aef.tif"
    first_path = tmp_path / "a_first_2024.tif"
    second_path = tmp_path / "b_second_2024.tif"
    transform = from_origin(0.0, 2.0, 1.0, 1.0)
    write_test_raster(aef_path, np.zeros((64, 2, 2), dtype=np.int8), transform=transform, crs="EPSG:4326", nodata=-128, descriptions=aef_descriptions())
    write_test_raster(first_path, np.array([[[1, 2], [3, 4]]], dtype=np.uint8), transform=transform, crs="EPSG:4326", nodata=0)
    write_test_raster(second_path, np.array([[[9, 0], [0, 8]]], dtype=np.uint8), transform=transform, crs="EPSG:4326", nodata=0)

    with rasterio.open(aef_path) as aef_dataset:
        with step11.open_lulc_vrts([second_path, first_path], aef_dataset) as lulc_vrts:
            result = step11.read_lulc_mosaic(lulc_vrts, rasterio.windows.Window(0, 0, 2, 2))

    assert result.tolist() == [[9, 2], [3, 8]]


def test_read_lulc_mosaic_reprojects_offset_grid_with_nearest(tmp_path: Path) -> None:
    aef_path = tmp_path / "aef.tif"
    lulc_path = tmp_path / "offset_2024.tif"
    aef_transform = from_origin(0.0, 2.0, 1.0, 1.0)
    lulc_transform = from_origin(-0.5, 2.5, 1.0, 1.0)
    write_test_raster(aef_path, np.zeros((64, 2, 2), dtype=np.int8), transform=aef_transform, crs="EPSG:4326", nodata=-128, descriptions=aef_descriptions())
    write_test_raster(lulc_path, np.array([[[5, 6], [7, 8]]], dtype=np.uint8), transform=lulc_transform, crs="EPSG:4326", nodata=0)

    with rasterio.open(aef_path) as aef_dataset:
        with step11.open_lulc_vrts([lulc_path], aef_dataset) as lulc_vrts:
            result = step11.read_lulc_mosaic(lulc_vrts, rasterio.windows.Window(0, 0, 2, 2))

    assert result.shape == (2, 2)
    assert set(np.unique(result)).issubset({5, 6, 7, 8, -128})
    assert (result != step11.OUTPUT_NODATA).any()


def test_read_lulc_mosaic_rejects_values_outside_int8_class_range(tmp_path: Path) -> None:
    aef_path = tmp_path / "aef.tif"
    lulc_path = tmp_path / "bad_2024.tif"
    transform = from_origin(0.0, 2.0, 1.0, 1.0)
    write_test_raster(aef_path, np.zeros((64, 2, 2), dtype=np.int8), transform=transform, crs="EPSG:4326", nodata=-128, descriptions=aef_descriptions())
    write_test_raster(lulc_path, np.array([[[1, 128], [2, 3]]], dtype=np.uint8), transform=transform, crs="EPSG:4326", nodata=0)

    with rasterio.open(aef_path) as aef_dataset:
        with step11.open_lulc_vrts([lulc_path], aef_dataset) as lulc_vrts:
            with pytest.raises(ValueError, match="outside valid int8 LULC class range"):
                step11.read_lulc_mosaic(lulc_vrts, rasterio.windows.Window(0, 0, 2, 2))
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_read_lulc_mosaic_same_grid_nearest_and_nodata_conversion \
  tests/test_step11_extract.py::test_read_lulc_mosaic_later_valid_overrides_but_later_nodata_does_not \
  tests/test_step11_extract.py::test_read_lulc_mosaic_reprojects_offset_grid_with_nearest \
  tests/test_step11_extract.py::test_read_lulc_mosaic_rejects_values_outside_int8_class_range \
  -q
```

Expected: FAIL with missing `open_lulc_vrts` and `read_lulc_mosaic`.

- [ ] **Step 3: Implement WarpedVRT LULC context manager and mosaic reader**

Add imports:

```python
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager

from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
```

If `Iterator` is already imported from Task 4, keep one combined import.

Append:

```python
@contextmanager
def open_lulc_vrts(
    lulc_paths: list[Path],
    aef_dataset: rasterio.io.DatasetReader,
) -> Iterator[list[WarpedVRT]]:
    """将 LULC 栅格作为对齐到 AEF 网格的 WarpedVRT 打开。"""
    with ExitStack() as stack:
        vrts = []
        for lulc_path in sorted(lulc_paths):
            source = stack.enter_context(rasterio.open(lulc_path))
            vrt = stack.enter_context(
                WarpedVRT(
                    source,
                    crs=aef_dataset.crs,
                    transform=aef_dataset.transform,
                    width=aef_dataset.width,
                    height=aef_dataset.height,
                    resampling=Resampling.nearest,
                    src_nodata=LULC_SOURCE_NODATA,
                    nodata=OUTPUT_NODATA,
                    dtype="int16",
                )
            )
            vrts.append(vrt)
        yield vrts


def read_lulc_mosaic(
    lulc_vrts: list[WarpedVRT],
    window: rasterio.windows.Window,
) -> np.ndarray:
    """读取一个目标窗口的 LULC mosaic；后者有效像元覆盖前者。"""
    shape = (int(window.height), int(window.width))
    mosaic = np.full(shape, OUTPUT_NODATA, dtype=np.int16)
    for vrt in lulc_vrts:
        candidate = vrt.read(
            1,
            window=window,
            out_dtype="int16",
            boundless=True,
            fill_value=OUTPUT_NODATA,
        )
        valid = candidate != OUTPUT_NODATA
        invalid_values = valid & ((candidate < 1) | (candidate > 127))
        if invalid_values.any():
            invalid_unique = sorted(map(int, np.unique(candidate[invalid_values])))
            raise ValueError(
                "LULC values outside valid int8 LULC class range [1, 127]: "
                f"{invalid_unique}"
            )
        mosaic = np.where(valid, candidate, mosaic)
    return mosaic
```

- [ ] **Step 4: Run Task 5 tests and checks**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_read_lulc_mosaic_same_grid_nearest_and_nodata_conversion \
  tests/test_step11_extract.py::test_read_lulc_mosaic_later_valid_overrides_but_later_nodata_does_not \
  tests/test_step11_extract.py::test_read_lulc_mosaic_reprojects_offset_grid_with_nearest \
  tests/test_step11_extract.py::test_read_lulc_mosaic_rejects_values_outside_int8_class_range \
  -q
conda run -n mapping2 pytest tests/test_step11_extract.py -q
conda run -n mapping2 ruff check datapreparation/step11_extract.py tests/test_step11_extract.py
```

Expected: PASS.

- [ ] **Step 5: Commit Task 5**

```bash
git add datapreparation/step11_extract.py tests/test_step11_extract.py
git commit -m "Add Step11 LULC window alignment"
```

## Task 6: Single AEF Tile Processing And Output Writing

**Files:**
- Modify: `datapreparation/step11_extract.py`
- Modify: `tests/test_step11_extract.py`

- [ ] **Step 1: Add failing tests for tile output, AEF value preservation, masks, and skip behavior**

Append:

```python
def make_aef_tile(tmp_path: Path, name: str = "tile") -> tuple[Path, Path]:
    aef_dir = tmp_path / "AEF" / "v1" / "annual" / "2024" / "30N"
    tiff_path = aef_dir / f"{name}.tiff"
    vrt_path = aef_dir / f"{name}.vrt"
    data = np.zeros((64, 2, 2), dtype=np.int8)
    for band_index in range(64):
        data[band_index, :, :] = band_index
    data[0, 0, 0] = step11.AEF_NODATA
    write_test_raster(
        tiff_path,
        data,
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=step11.AEF_NODATA,
        descriptions=aef_descriptions(),
    )
    vrt_path.write_text(
        f"""<VRTDataset rasterXSize="2" rasterYSize="2">
  <SRS>EPSG:4326</SRS>
  <GeoTransform>0, 1, 0, 2, 0, -1</GeoTransform>
  <VRTRasterBand dataType="Int8" band="1">
    <SimpleSource>
      <SourceFilename relativeToVRT="0">{tiff_path}</SourceFilename>
      <SourceBand>1</SourceBand>
    </SimpleSource>
  </VRTRasterBand>
  <GDALWarpOptions>
    <SourceDataset relativeToVRT="0">/vsis3/bucket/{name}.tiff</SourceDataset>
  </GDALWarpOptions>
</VRTDataset>
""",
        encoding="utf-8",
    )
    return vrt_path, tiff_path


def test_process_aef_tile_writes_65_band_output_and_preserves_aef(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "sync" / "step11_extract"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path, tiff_path = make_aef_tile(tmp_path)
    monkeypatch.setattr(step11, "write_local_source_vrt", lambda path, tmp_vrt_dir: tiff_path)
    lulc_path = tmp_path / "LULC" / "30T_2024.tif"
    write_test_raster(
        lulc_path,
        np.array([[[1, 2], [0, 4]]], dtype=np.uint8),
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=0,
    )
    assert tiff_path.is_file()

    result = step11.process_aef_tile(
        aef_vrt_path=vrt_path,
        year=2024,
        lulc_paths=[lulc_path],
        tmp_vrt_dir=tmp_path / "tmp_vrt",
    )

    assert result.written is True
    assert result.output_path == output_dir / "2024" / "30N" / "tile.tif"
    with rasterio.open(result.output_path) as output:
        assert output.count == 65
        assert output.descriptions[0] == "A00"
        assert output.descriptions[63] == "A63"
        assert output.descriptions[64] == "LULC"
        assert output.read(1).tolist() == [[-128, 0], [0, 0]]
        assert output.read(6).tolist() == [[5, 5], [5, 5]]
        assert output.read(65).tolist() == [[-128, 2], [-128, 4]]


def test_process_aef_tile_skips_without_lulc_candidates_and_removes_stale_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "sync" / "step11_extract"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path, _ = make_aef_tile(tmp_path)
    monkeypatch.setattr(step11, "write_local_source_vrt", lambda path, tmp_vrt_dir: vrt_path.with_suffix(".tiff"))
    stale_output = output_dir / "2024" / "30N" / "tile.tif"
    stale_output.parent.mkdir(parents=True)
    stale_output.write_bytes(b"stale")

    with capture_step11_logs(caplog), caplog.at_level(logging.WARNING, logger=step11.logger.name):
        result = step11.process_aef_tile(vrt_path, 2024, [], tmp_path / "tmp_vrt")

    assert result.written is False
    assert not stale_output.exists()
    assert "No LULC candidates" in caplog.text


def test_process_aef_tile_skips_when_no_valid_lulc_after_masks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "sync" / "step11_extract"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path, _ = make_aef_tile(tmp_path)
    monkeypatch.setattr(step11, "write_local_source_vrt", lambda path, tmp_vrt_dir: vrt_path.with_suffix(".tiff"))
    lulc_path = tmp_path / "LULC" / "30T_2024.tif"
    write_test_raster(
        lulc_path,
        np.zeros((1, 2, 2), dtype=np.uint8),
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=0,
    )

    with capture_step11_logs(caplog), caplog.at_level(logging.WARNING, logger=step11.logger.name):
        result = step11.process_aef_tile(vrt_path, 2024, [lulc_path], tmp_path / "tmp_vrt")

    assert result.written is False
    assert not result.output_path.exists()
    assert "No valid LULC values" in caplog.text


def test_process_aef_tile_skips_invalid_lulc_value_ge_128(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    output_dir = tmp_path / "sync" / "step11_extract"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    vrt_path, _ = make_aef_tile(tmp_path)
    monkeypatch.setattr(step11, "write_local_source_vrt", lambda path, tmp_vrt_dir: vrt_path.with_suffix(".tiff"))
    lulc_path = tmp_path / "LULC" / "30T_2024.tif"
    write_test_raster(
        lulc_path,
        np.array([[[1, 128], [2, 3]]], dtype=np.uint8),
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        crs="EPSG:4326",
        nodata=0,
    )

    with capture_step11_logs(caplog), caplog.at_level(logging.WARNING, logger=step11.logger.name):
        result = step11.process_aef_tile(vrt_path, 2024, [lulc_path], tmp_path / "tmp_vrt")

    assert result.written is False
    assert not result.output_path.exists()
    assert "outside valid int8 LULC class range" in caplog.text
```

- [ ] **Step 2: Run new tests to verify they fail**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_process_aef_tile_writes_65_band_output_and_preserves_aef \
  tests/test_step11_extract.py::test_process_aef_tile_skips_without_lulc_candidates_and_removes_stale_output \
  tests/test_step11_extract.py::test_process_aef_tile_skips_when_no_valid_lulc_after_masks \
  tests/test_step11_extract.py::test_process_aef_tile_skips_invalid_lulc_value_ge_128 \
  -q
```

Expected: FAIL with missing `process_aef_tile`.

- [ ] **Step 3: Implement tile result dataclass and tile processing**

Add imports:

```python
from dataclasses import dataclass
import os
```

Append after constants or before helper functions:

```python
@dataclass(frozen=True)
class TileProcessResult:
    """单个 AEF tile 的处理结果。"""

    aef_vrt_path: Path
    output_path: Path
    written: bool
    reason: str
```

Append these helpers and main tile function:

```python
def remove_existing_output(output_path: Path) -> None:
    """删除旧 final 和同目录临时输出，避免重跑残留。"""
    output_path.unlink(missing_ok=True)
    output_path.with_suffix(output_path.suffix + ".tmp").unlink(missing_ok=True)


def temporary_output_path(output_path: Path) -> Path:
    """返回与 final 同目录的临时 GeoTIFF 路径。"""
    return output_path.with_suffix(output_path.suffix + ".tmp")


def mask_lulc_with_aef_nodata(aef_window: np.ndarray, lulc_window: np.ndarray) -> np.ndarray:
    """AEF 任一波段为 nodata 的像元强制 LULC 为 nodata。"""
    aef_invalid = (aef_window == AEF_NODATA).any(axis=0)
    result = lulc_window.copy()
    result[aef_invalid] = OUTPUT_NODATA
    return result


def process_aef_tile(
    aef_vrt_path: Path,
    year: int,
    lulc_paths: list[Path],
    tmp_vrt_dir: Path,
) -> TileProcessResult:
    """处理单个 AEF VRT，并在有有效 LULC 时输出 65 波段 GeoTIFF。"""
    output_path = output_path_for_aef_vrt(aef_vrt_path, year)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    remove_existing_output(output_path)
    tmp_output_path = temporary_output_path(output_path)

    try:
        rewritten_vrt_path = write_local_source_vrt(aef_vrt_path, tmp_vrt_dir)
        with rasterio.open(rewritten_vrt_path) as aef_dataset:
            if not checked_aef_dataset(aef_dataset):
                return TileProcessResult(aef_vrt_path, output_path, False, "invalid AEF metadata")

            candidates = find_lulc_candidates(aef_dataset, lulc_paths)
            if not candidates:
                logger.warning("No LULC candidates for AEF tile: %s", aef_vrt_path)
                return TileProcessResult(aef_vrt_path, output_path, False, "no LULC candidates")

            profile = build_output_profile(aef_dataset)
            has_valid_lulc = False
            with (
                open_lulc_vrts(candidates, aef_dataset) as lulc_vrts,
                rasterio.open(tmp_output_path, "w", **profile) as output,
            ):
                set_output_band_descriptions(output, aef_dataset)
                for window in destination_windows(width=aef_dataset.width, height=aef_dataset.height):
                    aef_window = aef_dataset.read(window=window)
                    lulc_window = read_lulc_mosaic(lulc_vrts, window)
                    lulc_window = mask_lulc_with_aef_nodata(aef_window, lulc_window)
                    if (lulc_window != OUTPUT_NODATA).any():
                        has_valid_lulc = True
                    output.write(aef_window.astype(OUTPUT_DTYPE, copy=False), indexes=list(range(1, 65)), window=window)
                    output.write(lulc_window.astype(OUTPUT_DTYPE, copy=False), indexes=65, window=window)

            if not has_valid_lulc:
                tmp_output_path.unlink(missing_ok=True)
                logger.warning("No valid LULC values after alignment for AEF tile: %s", aef_vrt_path)
                return TileProcessResult(aef_vrt_path, output_path, False, "no valid LULC values")

            os.replace(tmp_output_path, output_path)
            logger.info("Wrote Step11 LULC-AEF tile: %s", output_path)
            return TileProcessResult(aef_vrt_path, output_path, True, "written")
    except (RasterioIOError, ValueError, RuntimeError, OSError) as exc:
        tmp_output_path.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)
        logger.warning("Skipping AEF tile %s: %s", aef_vrt_path, exc)
        return TileProcessResult(aef_vrt_path, output_path, False, str(exc))
```

- [ ] **Step 4: Run Task 6 tests**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_process_aef_tile_writes_65_band_output_and_preserves_aef \
  tests/test_step11_extract.py::test_process_aef_tile_skips_without_lulc_candidates_and_removes_stale_output \
  tests/test_step11_extract.py::test_process_aef_tile_skips_when_no_valid_lulc_after_masks \
  tests/test_step11_extract.py::test_process_aef_tile_skips_invalid_lulc_value_ge_128 \
  -q
```

Expected: PASS.

- [ ] **Step 5: Run full tests and Ruff**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract.py -q
conda run -n mapping2 ruff check datapreparation/step11_extract.py tests/test_step11_extract.py
```

Expected: PASS.

- [ ] **Step 6: Commit Task 6**

```bash
git add datapreparation/step11_extract.py tests/test_step11_extract.py
git commit -m "Add Step11 AEF tile writer"
```

## Task 7: Yearly Orchestration, Main Entrypoint, And Global Validation

**Files:**
- Modify: `datapreparation/step11_extract.py`
- Modify: `tests/test_step11_extract.py`

- [ ] **Step 1: Add failing tests for yearly orchestration**

Append:

```python
def test_validate_global_inputs_requires_aef_and_lulc_dirs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(step11, "AEF_DIR", tmp_path / "missing_aef")
    monkeypatch.setattr(step11, "LULC_DIR", tmp_path / "missing_lulc")

    with pytest.raises(FileNotFoundError, match="AEF_DIR"):
        step11.validate_global_inputs()


def test_process_year_cleans_tmp_and_summarizes_results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    aef_dir = tmp_path / "AEF" / "v1" / "annual"
    lulc_dir = tmp_path / "LULC"
    output_dir = tmp_path / "sync" / "step11_extract"
    monkeypatch.setattr(step11, "AEF_DIR", aef_dir)
    monkeypatch.setattr(step11, "LULC_DIR", lulc_dir)
    monkeypatch.setattr(step11, "OUTPUT_DIR", output_dir)
    aef_vrt = aef_dir / "2024" / "30N" / "tile.vrt"
    lulc = lulc_dir / "30T_2024.tif"
    aef_vrt.parent.mkdir(parents=True)
    lulc.parent.mkdir(parents=True)
    aef_vrt.touch()
    lulc.touch()
    stale_tmp = output_dir / "_tmp_2024" / "stale.txt"
    stale_tmp.parent.mkdir(parents=True)
    stale_tmp.write_text("old", encoding="utf-8")
    calls: list[tuple[Path, int, list[Path], Path]] = []

    def fake_process_aef_tile(
        aef_vrt_path: Path,
        year: int,
        lulc_paths: list[Path],
        tmp_vrt_dir: Path,
    ) -> step11.TileProcessResult:
        calls.append((aef_vrt_path, year, lulc_paths, tmp_vrt_dir))
        return step11.TileProcessResult(
            aef_vrt_path=aef_vrt_path,
            output_path=output_dir / "2024" / "30N" / "tile.tif",
            written=True,
            reason="written",
        )

    monkeypatch.setattr(step11, "process_aef_tile", fake_process_aef_tile)

    result = step11.process_year(2024)

    assert result == {"aef_tiles": 1, "lulc_rasters": 1, "written": 1, "skipped": 0}
    assert not stale_tmp.exists()
    assert calls == [(aef_vrt, 2024, [lulc], output_dir / "_tmp_2024" / "vrt")]


def test_process_year_warns_when_no_aef_tiles(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(step11, "AEF_DIR", tmp_path / "AEF" / "v1" / "annual")
    monkeypatch.setattr(step11, "LULC_DIR", tmp_path / "LULC")
    monkeypatch.setattr(step11, "OUTPUT_DIR", tmp_path / "sync" / "step11_extract")
    (step11.AEF_DIR / "2024").mkdir(parents=True)
    step11.LULC_DIR.mkdir(parents=True)

    with capture_step11_logs(caplog), caplog.at_level(logging.WARNING, logger=step11.logger.name):
        result = step11.process_year(2024)

    assert result["aef_tiles"] == 0
    assert result["written"] == 0
    assert "No AEF VRT files found" in caplog.text
```

- [ ] **Step 2: Run new tests to verify they fail**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_validate_global_inputs_requires_aef_and_lulc_dirs \
  tests/test_step11_extract.py::test_process_year_cleans_tmp_and_summarizes_results \
  tests/test_step11_extract.py::test_process_year_warns_when_no_aef_tiles \
  -q
```

Expected: FAIL with missing `validate_global_inputs` and `process_year`.

- [ ] **Step 3: Implement validation, yearly orchestration, and main**

Add import:

```python
import shutil
```

Append:

```python
def validate_global_inputs() -> None:
    """检查全局输入目录是否存在。"""
    if not AEF_DIR.is_dir():
        raise FileNotFoundError(f"AEF_DIR does not exist: {AEF_DIR}")
    if not LULC_DIR.is_dir():
        raise FileNotFoundError(f"LULC_DIR does not exist: {LULC_DIR}")


def process_year(year: int) -> dict[str, int]:
    """处理单个年份所有 AEF tile。"""
    paths = year_paths(year)
    tmp_dir = paths["tmp_dir"]
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    paths["tmp_vrt_dir"].mkdir(parents=True, exist_ok=True)

    aef_vrts = find_year_aef_vrts(year)
    lulc_rasters = find_year_lulc_rasters(year)
    logger.info(
        "Starting Step11 extract year=%s aef_tiles=%s lulc_rasters=%s",
        year,
        len(aef_vrts),
        len(lulc_rasters),
    )

    if not aef_vrts:
        logger.warning("No AEF VRT files found for year=%s in %s", year, AEF_DIR / str(year))
    if not lulc_rasters:
        logger.warning("No LULC raster files found for year=%s in %s", year, LULC_DIR)

    written = 0
    skipped = 0
    for aef_vrt in aef_vrts:
        result = process_aef_tile(aef_vrt, year, lulc_rasters, paths["tmp_vrt_dir"])
        if result.written:
            written += 1
        else:
            skipped += 1

    shutil.rmtree(tmp_dir, ignore_errors=True)
    logger.info(
        "Finished Step11 extract year=%s aef_tiles=%s written=%s skipped=%s",
        year,
        len(aef_vrts),
        written,
        skipped,
    )
    return {
        "aef_tiles": len(aef_vrts),
        "lulc_rasters": len(lulc_rasters),
        "written": written,
        "skipped": skipped,
    }


def main() -> None:
    """运行 Step11 LULC-AEF 影像对齐入口。"""
    configure_file_logging(LOG_FILE)
    validate_global_inputs()
    logger.info("Starting Step11 LULC-AEF extraction for years=%s", YEARS)
    for year in YEARS:
        process_year(year)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run Task 7 tests and full verification**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_step11_extract.py::test_validate_global_inputs_requires_aef_and_lulc_dirs \
  tests/test_step11_extract.py::test_process_year_cleans_tmp_and_summarizes_results \
  tests/test_step11_extract.py::test_process_year_warns_when_no_aef_tiles \
  -q
conda run -n mapping2 pytest tests/test_step11_extract.py -q
conda run -n mapping2 ruff check datapreparation/step11_extract.py tests/test_step11_extract.py
```

Expected: PASS.

- [ ] **Step 5: Commit Task 7**

```bash
git add datapreparation/step11_extract.py tests/test_step11_extract.py
git commit -m "Add Step11 yearly orchestration"
```

## Task 8: Final Python Review And Required Verification

**Files:**
- Review: `datapreparation/step11_extract.py`
- Review: `tests/test_step11_extract.py`

- [ ] **Step 1: Review changed Python files against repo and Python policy**

Check these points manually:

- `datapreparation/step11_extract.py` starts with the required Chinese comment block and keeps it consistent with actual behavior.
- All configurable constants are uppercase, grouped near the top, and have Chinese comments.
- The module does not import from `step11_extract_from_AEF_LULC.py`.
- No CLI args or hidden adjustable constants were added.
- Output deletion semantics are clear: old final is removed before tile processing; skipped/failed tiles leave no final file.
- LULC mosaic uses valid later pixels only; later nodata does not overwrite earlier valid values.
- LULC class validation rejects values outside `[1, 127]` after nodata conversion.
- AEF bands are not dequantized or normalized.

- [ ] **Step 2: Run required focused verification**

Run:

```bash
conda run -n mapping2 pytest tests/test_step11_extract.py
conda run -n mapping2 ruff check datapreparation/step11_extract.py tests/test_step11_extract.py
```

Expected: both commands PASS.

- [ ] **Step 3: Run an import smoke check**

Run:

```bash
conda run -n mapping2 python -c "from datapreparation import step11_extract; print(step11_extract.YEARS)"
```

Expected output:

```text
(2024,)
```

- [ ] **Step 4: Inspect git diff**

Run:

```bash
git diff --stat HEAD
git diff -- datapreparation/step11_extract.py tests/test_step11_extract.py
```

Expected: only the new module and its tests have uncommitted changes after the last task, or no output if each task was committed.

- [ ] **Step 5: Commit any final cleanup**

If Step 1 caused code or test edits, commit them:

```bash
git add datapreparation/step11_extract.py tests/test_step11_extract.py
git commit -m "Finalize Step11 LULC AEF extraction"
```

If there are no final edits, do not create an empty commit.

## Self-Review Checklist

- Spec coverage: This plan covers the physical 65-band output, independent module boundary, Chinese header and constants, AEF VRT rewrite, WGS84 candidate filtering, `WarpedVRT` LULC alignment, later-valid-only mosaic, `[1, 127]` LULC validation, AEF nodata masking, stale output removal, fixed windows, no parallel processing, logging, tests, and required `pytest`/`ruff` verification.
- Placeholder scan: The plan contains no unresolved marker text, deferred implementation notes, or undefined future placeholders.
- Type consistency: The plan consistently uses `TileProcessResult`, `year_paths()`, `find_year_aef_vrts()`, `find_year_lulc_rasters()`, `output_path_for_aef_vrt()`, `write_local_source_vrt()`, `checked_aef_dataset()`, `find_lulc_candidates()`, `destination_windows()`, `open_lulc_vrts()`, `read_lulc_mosaic()`, `process_aef_tile()`, `process_year()`, and `main()`.
