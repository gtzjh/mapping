# Step6 Remove GSE / LandsatBAI / DEM Sources Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Hard-delete all GSE, LandsatBAI, and DEM source code from `datapreparation/step6_gee_sources.py` and update affected tests, leaving only LandsatEVI and DynamicWorld.

**Architecture:** Single-file removal in `step6_gee_sources.py` — delete constants, module-level state, private functions, and dispatch branches for the three removed sources. One test fix in `test_step6_export_operations.py` where a test passes `"DEM"` as a source name.

**Tech Stack:** Python 3, `ee` (Google Earth Engine), `pytest`, `ruff`, all run via `conda run -n mapping2`.

## Global Constraints

- All checks and tests must use `conda run -n mapping2 <command>` — never the system Python.
- Do not modify any public API in `build_step6_image` or `GEEcrawler`.
- Do not add, expose, or rely on command-line arguments.
- Do not add comments that merely restate the code.
- Preserve all currently passing tests unrelated to the removed sources.

---

## File Map

| File | Change |
|---|---|
| `datapreparation/step6_gee_sources.py` | Delete constants, functions, and dispatch branches for GSE/BAI/DEM; update top Chinese comment block |
| `tests/test_step6_export_operations.py` | Update `test_project_source_builder_is_outside_generic_package` — replace `"DEM"` source name with `"LandsatEVI"` |

---

### Task 1: Delete GSE / LandsatBAI / DEM from step6_gee_sources.py

**Files:**
- Modify: `datapreparation/step6_gee_sources.py`

**Interfaces:**
- Produces: `DEFAULT_SOURCE_NAMES == ("LandsatEVI", "DynamicWorld")`, `SOURCE_OUTPUT_COLUMNS` with exactly two keys

- [ ] **Step 1: Open the file and understand its current structure**

Read `datapreparation/step6_gee_sources.py`. Key sections to locate:
- Lines 1–18: top Chinese comment block
- Lines 27: `DEFAULT_SOURCE_NAMES`
- Lines 30–43: `SOURCE_OUTPUT_COLUMNS`
- Lines 30–34: collection/image ID constants
- Lines 46–50: date window constants
- Lines 52–53: `_GSE_NATIVE_BANDS`, `_gse_band_count_checked`
- Lines 78–111: `_build_source_image` (has 5 `if` branches)
- Lines 114–131: `_build_dem_image`
- Lines 134–154: `_build_gse_image`
- Lines 246–251: `_gse_year_window`
- Lines 254–267: `_assert_gse_native_band_count`

- [ ] **Step 2: Replace the entire file with the cleaned version**

Write the new `datapreparation/step6_gee_sources.py`:

```python
# 用途：
#   提供 Step6 项目专用的 Earth Engine image_builder，供 GEEcrawler 调用。
# 流程：
#   1. build_step6_image() 按 source_names 逐个构造 ee.Image。
#   2. 每个 source 内完成 collection 过滤、reduce/select/rename 和投影设置。
#   3. 将多个 source image 合并为一个带最终 band 名的 ee.Image。
# 参考文档：
#   1. docs/dev/datapreparation_step6.md
#   2. Google Earth Engine ImageCollection / Reducer
# 输入目录与命名：
#   1. 不读取本地文件；调用方传入 year、region、projection。
# 输出目录与命名：
#   1. 无本地输出；返回给 GEEcrawler 的 ee.Image。
# 用户可配置参数：
#   1. DEFAULT_SOURCE_NAMES 与本文件顶部的 collection id、band 名、日期窗口常量。
# 重要说明：
#   1. 本文件是项目层 source 逻辑，不属于通用 datapreparation.gee 包。
#   2. 当前活跃 source：LandsatEVI、DynamicWorld。

from __future__ import annotations

from collections.abc import Sequence

import ee

# 默认 Step6 source 顺序；可在 step6_fetch_GEE.py 中通过 functools.partial 覆盖。
DEFAULT_SOURCE_NAMES = ("LandsatEVI", "DynamicWorld")

# Earth Engine 数据集 ID。
LANDSAT_EVI_COLLECTION_ID = "LANDSAT/COMPOSITES/C02/T1_L2_8DAY_EVI"
DYNAMIC_WORLD_COLLECTION_ID = "GOOGLE/DYNAMICWORLD/V1"

# 输出 band 名；必须是最终导出列名。
SOURCE_OUTPUT_COLUMNS = {
    "LandsatEVI": ("EVI",),
    "DynamicWorld": ("LAND",),
}

# 日期窗口和 reducer 参数。
YEAR_START_MONTH_DAY = "-01-01"
YEAR_END_MONTH_DAY = "-01-01"
LANDSAT_PERCENTILE = 95


def build_step6_image(
    *,
    year: int,
    region: ee.Geometry,
    projection: ee.Projection,
    source_names: Sequence[str] = DEFAULT_SOURCE_NAMES,
) -> ee.Image:
    """Build the project Step6 composite image for one chunk."""

    normalized_names = _validate_source_names(source_names)
    source_images = [
        _build_source_image(
            source_name,
            year=year,
            region=region,
            projection=projection,
        )
        for source_name in normalized_names
    ]
    return ee.Image.cat(source_images)


def _build_source_image(
    source_name: str,
    *,
    year: int,
    region: ee.Geometry,
    projection: ee.Projection,
) -> ee.Image:
    if source_name == "LandsatEVI":
        return _build_percentile_image(
            year=year,
            region=region,
            projection=projection,
            collection_id=LANDSAT_EVI_COLLECTION_ID,
            source_band="EVI",
            output_band="EVI",
        )
    if source_name == "DynamicWorld":
        return _build_dynamic_world_image(
            year=year, region=region, projection=projection
        )
    raise ValueError(f"Unsupported Step6 source: {source_name}")


def _build_percentile_image(
    *,
    year: int,
    region: ee.Geometry,
    projection: ee.Projection,
    collection_id: str,
    source_band: str,
    output_band: str,
) -> ee.Image:
    start_date, end_date = _year_window(year)
    collection = (
        ee.ImageCollection(collection_id)
        .filterDate(start_date, end_date)
        .filterBounds(region)
        .select(source_band)
    )
    image = collection.reduce(ee.Reducer.percentile([LANDSAT_PERCENTILE])).rename(
        output_band
    )
    return _finalize_image(
        image, projection=projection, region=region, cast_type="float"
    )


def _build_dynamic_world_image(
    *,
    year: int,
    region: ee.Geometry,
    projection: ee.Projection,
) -> ee.Image:
    start_date, end_date = _year_window(year)
    collection = (
        ee.ImageCollection(DYNAMIC_WORLD_COLLECTION_ID)
        .filterDate(start_date, end_date)
        .filterBounds(region)
        .select("label")
    )
    image = collection.reduce(ee.Reducer.mode()).rename("LAND")
    return _finalize_image(
        image, projection=projection, region=region, cast_type="int16"
    )


def _finalize_image(
    image: ee.Image,
    *,
    projection: ee.Projection,
    region: ee.Geometry,
    cast_type: str,
) -> ee.Image:
    image = image.clip(region)
    if cast_type == "float":
        image = image.toFloat()
    elif cast_type == "int16":
        image = image.toInt16()
    else:
        raise ValueError(f"Unsupported cast_type: {cast_type}")
    return image.setDefaultProjection(projection)


def _validate_source_names(source_names: Sequence[str]) -> tuple[str, ...]:
    if isinstance(source_names, str) or not isinstance(source_names, Sequence):
        raise ValueError("source_names must be a sequence of strings")
    if not source_names:
        raise ValueError("source_names must not be empty")

    normalized: list[str] = []
    seen: set[str] = set()
    for source_name in source_names:
        if not isinstance(source_name, str):
            raise ValueError("source_names must contain only strings")
        cleaned = source_name.strip()
        if cleaned not in SOURCE_OUTPUT_COLUMNS:
            raise ValueError(f"Unsupported Step6 source: {source_name}")
        if cleaned in seen:
            raise ValueError(f"Duplicate Step6 source: {cleaned}")
        normalized.append(cleaned)
        seen.add(cleaned)
    return tuple(normalized)


def _year_window(year: int) -> tuple[str, str]:
    normalized_year = int(year)
    return (
        f"{normalized_year}{YEAR_START_MONTH_DAY}",
        f"{normalized_year + 1}{YEAR_END_MONTH_DAY}",
    )


__all__ = [
    "DEFAULT_SOURCE_NAMES",
    "SOURCE_OUTPUT_COLUMNS",
    "build_step6_image",
]
```

- [ ] **Step 3: Run ruff to check the edited file**

```bash
conda run -n mapping2 python -m ruff check datapreparation/step6_gee_sources.py
```

Expected: no output (clean).

- [ ] **Step 4: Run py_compile to check syntax**

```bash
conda run -n mapping2 python -m py_compile datapreparation/step6_gee_sources.py && echo "OK"
```

Expected: `OK`

- [ ] **Step 5: Commit**

```bash
git add datapreparation/step6_gee_sources.py
git commit -m "feat(step6): remove GSE, LandsatBAI, DEM sources"
```

---

### Task 2: Fix affected test in test_step6_export_operations.py

**Files:**
- Modify: `tests/test_step6_export_operations.py:279-328`

**Interfaces:**
- Consumes: `step6_gee_sources.build_step6_image` with valid `source_names` from Task 1 (`"LandsatEVI"`, `"DynamicWorld"`)

- [ ] **Step 1: Locate the test that uses `"DEM"` as a source name**

In `tests/test_step6_export_operations.py`, find `test_project_source_builder_is_outside_generic_package` (around line 279). It calls `build_step6_image` with `source_names=("DEM", "DynamicWorld")`. Since `"DEM"` is no longer a valid source, this must be updated.

- [ ] **Step 2: Run the existing test to confirm it now fails**

```bash
conda run -n mapping2 pytest tests/test_step6_export_operations.py::test_project_source_builder_is_outside_generic_package -v
```

Expected: FAIL — `ValueError: Unsupported Step6 source: DEM`

- [ ] **Step 3: Update the test to use only valid source names**

Replace the `image = step6_sources.build_step6_image(...)` call and its assertion in `test_project_source_builder_is_outside_generic_package`:

```python
def test_project_source_builder_is_outside_generic_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import datapreparation.step6_gee_sources as step6_sources

    calls: list[dict[str, object]] = []

    def fake_build_source_image(
        source_name: str, *, year: int, region: object, projection: object
    ) -> str:
        calls.append(
            {
                "source_name": source_name,
                "year": year,
                "region": region,
                "projection": projection,
            }
        )
        return f"image-{source_name}"

    class FakeEeImage:
        @staticmethod
        def cat(images: list[str]) -> tuple[str, tuple[str, ...]]:
            return "cat", tuple(images)

    monkeypatch.setattr(step6_sources, "_build_source_image", fake_build_source_image)
    monkeypatch.setattr(step6_sources, "ee", SimpleNamespace(Image=FakeEeImage))

    image = step6_sources.build_step6_image(
        year=2022,
        region=cast(Any, "tile-region"),
        projection=cast(Any, "utm-projection"),
        source_names=("LandsatEVI", "DynamicWorld"),
    )

    assert image == ("cat", ("image-LandsatEVI", "image-DynamicWorld"))
    assert calls == [
        {
            "source_name": "LandsatEVI",
            "year": 2022,
            "region": "tile-region",
            "projection": "utm-projection",
        },
        {
            "source_name": "DynamicWorld",
            "year": 2022,
            "region": "tile-region",
            "projection": "utm-projection",
        },
    ]
```

- [ ] **Step 4: Run the updated test to confirm it passes**

```bash
conda run -n mapping2 pytest tests/test_step6_export_operations.py::test_project_source_builder_is_outside_generic_package -v
```

Expected: PASS

- [ ] **Step 5: Run the full step6 test suite**

```bash
conda run -n mapping2 pytest tests/test_step6_config_schema.py tests/test_step6_input_partition.py tests/test_step6_export_operations.py tests/test_step6_progress_scheduler.py tests/test_step6_logging.py tests/test_step6_fetch_GEE.py -v
```

Expected: all tests PASS.

- [ ] **Step 6: Run ruff on all changed files**

```bash
conda run -n mapping2 python -m ruff check datapreparation/step6_gee_sources.py tests/test_step6_export_operations.py
```

Expected: no output (clean).

- [ ] **Step 7: Commit**

```bash
git add tests/test_step6_export_operations.py
git commit -m "test(step6): update source builder test for removed GSE/BAI/DEM sources"
```
