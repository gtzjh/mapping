# Step9 Ecoregion3 No-DuckDB Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace DuckDB usage in `datapreparation/step9_tag_ecoregion3.py` with a GeoPandas/Shapely/PyArrow implementation that preserves the Step9 Ecoregion3 output contract.

**Architecture:** The module remains an independent preprocessing script. GeoPandas reads and groups ecoregion geometries by `ECO_NAME`; for each grouped geometry, PyArrow reads only bbox-matching candidate points from the yearly parquet; Shapely/GeoPandas applies the final strict `within` predicate; PyArrow writes one four-column parquet per matching ecoregion.

**Tech Stack:** Python 3.12, GeoPandas, Shapely, PyArrow, pandas as a local conversion helper, pytest, ruff, `conda run -n mapping`.

---

## File Structure

- Modify: `environment.yml`
  - Add runtime dependencies needed by the no-DuckDB implementation: `geopandas`, `shapely`, and `pyogrio`.
- Modify: `datapreparation/step9_tag_ecoregion3.py`
  - Remove DuckDB imports, constants, SQL helpers, DuckDB connection setup, temp table helpers, and SQL query helpers.
  - Keep this module independent; do not import from other Step9 variants.
  - Keep the Chinese top comment block accurate and under 50 lines.
  - Add PyArrow/GeoPandas/Shapely helpers for column validation, grouped geometry loading, bbox candidate reads, strict geometry filtering, parquet writes, year processing, and `main()`.
- Modify: `tests/test_step9_tag_ecoregion3.py`
  - Remove all DuckDB-based fixture creation and assertions.
  - Use PyArrow to create tiny point parquet files.
  - Use tiny GeoJSON fixtures readable by GeoPandas for ecoregion polygons.
  - Cover the output contract and no-DuckDB behavior from the spec.

## Shared Requirements

- Work with the current dirty repository state. Do not revert unrelated changes in `datapreparation/step9_tag_ecoregion.py`, `datapreparation/step9_tag_ecoregion2.py`, or unrelated plan/test files.
- Changes to `datapreparation/step9_tag_ecoregion3.py` and `tests/test_step9_tag_ecoregion3.py` are expected to replace the existing DuckDB implementation and tests.
- Do not use DuckDB anywhere in the production path or test fixtures for this module.
- Do not load the entire yearly parquet into memory. Candidate point reads must use PyArrow `columns=` and `filters=` with ecoregion bbox values.
- Preserve output columns exactly: `id`, `decimalLongitude`, `decimalLatitude`, `ECO_NAME`.
- Preserve strict Shapely `within` semantics; boundary points are not tagged.
- All Python verification must run with `conda run -n mapping`.

---

## Task 1: Install And Record Geospatial Dependencies

**Files:**
- Modify: `environment.yml`

- [ ] **Step 1: Install dependencies into the mapping conda environment**

Run:

```bash
conda install -n mapping -c conda-forge geopandas shapely pyogrio
```

Expected: the command completes successfully and installs GeoPandas/Shapely plus any GDAL/pyproj/fiona transitive dependencies conda chooses.

- [ ] **Step 2: Verify imports in the mapping environment**

Run:

```bash
conda run -n mapping python -c "import geopandas, shapely, pyarrow; print(geopandas.__version__, shapely.__version__, pyarrow.__version__)"
```

Expected: prints package versions without ImportError.

- [ ] **Step 3: Update `environment.yml`**

Add these dependencies near the existing Python data stack entries:

```yaml
  - pyarrow=24.0
  - geopandas
  - shapely
  - pyogrio
```

If the current file has a different `pyarrow` pin after conda solves, keep the existing project convention unless conda explicitly changed the file through an environment export. Do not reorder unrelated dependencies.

- [ ] **Step 4: Verify `environment.yml` mentions the new direct dependencies**

Run:

```bash
rg -n "geopandas|shapely|pyogrio" environment.yml
```

Expected: all three direct dependencies are present.

---

## Task 2: Replace Tests With No-DuckDB Behavior Tests

**Files:**
- Modify: `tests/test_step9_tag_ecoregion3.py`

- [ ] **Step 1: Replace DuckDB-based imports and fixtures**

Use this import surface and helpers at the top of `tests/test_step9_tag_ecoregion3.py`:

```python
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import datapreparation.step9_tag_ecoregion3 as step9


def _write_points_parquet(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = {
        "id": [row.get("id") for row in rows],
        "decimalLongitude": [row.get("decimalLongitude") for row in rows],
        "decimalLatitude": [row.get("decimalLatitude") for row in rows],
    }
    if any("extra" in row for row in rows):
        columns["extra"] = [row.get("extra") for row in rows]
    pq.write_table(pa.table(columns), path)


def _write_ecoregions_geojson(
    path: Path,
    features: list[tuple[str, list[list[float]]]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"ECO_NAME": eco_name},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[coordinates]],
                },
            }
            for eco_name, coordinates in features
        ],
    }
    path.write_text(json.dumps(geojson), encoding="utf-8")
```

- [ ] **Step 2: Keep filename and path-builder tests**

Retain or recreate these tests:

```python
def test_safe_ecoregion_filename_sanitizes_common_punctuation() -> None:
    assert (
        step9.safe_ecoregion_filename("A/B (test), zone")
        == "A_B_test_zone.parquet"
    )
    assert (
        step9.safe_ecoregion_filename("Eastern Arc Forests")
        == "Eastern_Arc_Forests.parquet"
    )


def test_safe_ecoregion_filename_rejects_empty_stem() -> None:
    with pytest.raises(ValueError, match="ECO_NAME"):
        step9.safe_ecoregion_filename("///")


def test_validate_ecoregion_filenames_rejects_collisions() -> None:
    with pytest.raises(ValueError, match="filename"):
        step9.validate_ecoregion_filenames(("A/B", "A B"))


def test_build_input_files_uses_configured_years_and_global_filenames(
    tmp_path: Path,
) -> None:
    assert step9.build_input_files(
        input_dir=tmp_path,
        target_years=(2020, 2024),
        input_file_template="global_{year}.parquet",
    ) == {
        2020: tmp_path / "global_2020.parquet",
        2024: tmp_path / "global_2024.parquet",
    }


def test_build_input_files_requires_year_placeholder(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="year"):
        step9.build_input_files(tmp_path, (2020,), "global.parquet")


def test_build_year_output_dir_rejects_path_like_year(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="year"):
        step9.build_year_output_dir(tmp_path, "../2024")
```

- [ ] **Step 3: Add RED tests for parquet validation and candidate filtering**

Add:

```python
def test_validate_parquet_columns_reports_missing_required_column(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "missing.parquet"
    pq.write_table(
        pa.table(
            {
                "id": ["p1"],
                "decimalLongitude": [0.5],
            }
        ),
        input_file,
    )

    with pytest.raises(ValueError, match="decimalLatitude"):
        step9.validate_parquet_columns(input_file)


def test_read_candidate_points_projects_three_columns_and_applies_bbox(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "points.parquet"
    _write_points_parquet(
        input_file,
        [
            {
                "id": "inside",
                "decimalLongitude": 0.5,
                "decimalLatitude": 0.5,
                "extra": "unused",
            },
            {
                "id": "outside",
                "decimalLongitude": 2.0,
                "decimalLatitude": 2.0,
                "extra": "unused",
            },
            {
                "id": "boundary-candidate",
                "decimalLongitude": 1.0,
                "decimalLatitude": 0.5,
                "extra": "unused",
            },
        ],
    )

    candidates = step9.read_candidate_points(input_file, bounds=(0.0, 0.0, 1.0, 1.0))

    assert tuple(candidates.columns) == step9.POINT_INPUT_COLUMNS
    assert candidates["id"].to_list() == ["inside", "boundary-candidate"]
```

Expected RED before implementation: `validate_parquet_columns()` still has the old DuckDB signature and `read_candidate_points()` is missing.

- [ ] **Step 4: Add RED tests for grouped ecoregions and strict within filtering**

Add:

```python
def test_load_grouped_ecoregions_groups_same_eco_name_geometries(
    tmp_path: Path,
) -> None:
    ecoregion_file = tmp_path / "ecoregions.geojson"
    _write_ecoregions_geojson(
        ecoregion_file,
        [
            ("eco-a", [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]),
            ("eco-a", [[2, 0], [3, 0], [3, 1], [2, 1], [2, 0]]),
            ("eco-b", [[10, 10], [11, 10], [11, 11], [10, 11], [10, 10]]),
        ],
    )

    grouped = step9.load_grouped_ecoregions(ecoregion_file)

    assert grouped[step9.ECO_NAME_COLUMN].to_list() == ["eco-a", "eco-b"]
    eco_a = grouped.loc[
        grouped[step9.ECO_NAME_COLUMN] == "eco-a",
        "geometry",
    ].iloc[0]
    assert eco_a.contains(step9.Point(2.5, 0.5))


def test_filter_points_within_ecoregion_excludes_boundary_and_bad_coordinates(
    tmp_path: Path,
) -> None:
    ecoregion_file = tmp_path / "ecoregions.geojson"
    _write_ecoregions_geojson(
        ecoregion_file,
        [("eco-a", [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]])],
    )
    geometry = step9.load_grouped_ecoregions(ecoregion_file)["geometry"].iloc[0]
    candidates = step9.pd.DataFrame(
        {
            "id": ["inside", "boundary", "null-lon", "bad-lon", "bad-lat"],
            "decimalLongitude": [0.5, 0.0, None, 181.0, 0.5],
            "decimalLatitude": [0.5, 0.5, 0.5, 0.5, -91.0],
        }
    )

    tagged = step9.filter_points_within_ecoregion(candidates, "eco-a", geometry)

    assert tuple(tagged.columns) == step9.OUTPUT_COLUMNS
    assert tagged[["id", "ECO_NAME"]].to_records(index=False).tolist() == [
        ("inside", "eco-a")
    ]
```

Expected RED before implementation: `load_grouped_ecoregions()`, `Point`, `pd`, and `filter_points_within_ecoregion()` are missing or still DuckDB-oriented.

- [ ] **Step 5: Add RED tests for writing, process_year_file, and main**

Add:

```python
def test_process_ecoregion_writes_four_columns_and_removes_zero_match_output(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "points.parquet"
    output_dir = tmp_path / "out"
    stale_output = output_dir / "eco_b.parquet"
    output_dir.mkdir()
    stale_output.write_text("stale", encoding="utf-8")
    _write_points_parquet(
        input_file,
        [
            {"id": "inside", "decimalLongitude": 0.5, "decimalLatitude": 0.5},
            {"id": "boundary", "decimalLongitude": 0.0, "decimalLatitude": 0.5},
            {"id": "outside", "decimalLongitude": 2.0, "decimalLatitude": 2.0},
        ],
    )
    ecoregion_file = tmp_path / "ecoregions.geojson"
    _write_ecoregions_geojson(
        ecoregion_file,
        [
            ("eco-a", [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]),
            ("eco-b", [[10, 10], [11, 10], [11, 11], [10, 11], [10, 10]]),
        ],
    )
    grouped = step9.load_grouped_ecoregions(ecoregion_file)

    eco_a_output = step9.process_ecoregion(
        input_file,
        "eco-a",
        grouped.loc[grouped[step9.ECO_NAME_COLUMN] == "eco-a", "geometry"].iloc[0],
        output_dir,
    )
    eco_b_output = step9.process_ecoregion(
        input_file,
        "eco-b",
        grouped.loc[grouped[step9.ECO_NAME_COLUMN] == "eco-b", "geometry"].iloc[0],
        output_dir,
    )

    assert eco_a_output == output_dir / "eco_a.parquet"
    assert eco_b_output is None
    assert not stale_output.exists()
    output_table = pq.read_table(eco_a_output)
    assert output_table.column_names == list(step9.OUTPUT_COLUMNS)
    assert output_table.to_pydict()["id"] == ["inside"]


def test_process_year_file_resets_output_dir_and_writes_ecoregion_files(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "global_2024.parquet"
    output_dir = tmp_path / "output"
    stale_dir = output_dir / "2024"
    stale_dir.mkdir(parents=True)
    (stale_dir / "rows_000001_000010.parquet").write_text(
        "stale",
        encoding="utf-8",
    )
    _write_points_parquet(
        input_file,
        [
            {"id": "inside-a", "decimalLongitude": 0.5, "decimalLatitude": 0.5},
            {"id": "inside-b", "decimalLongitude": 2.5, "decimalLatitude": 0.5},
            {"id": "outside", "decimalLongitude": 10.0, "decimalLatitude": 10.0},
        ],
    )
    ecoregion_file = tmp_path / "ecoregions.geojson"
    _write_ecoregions_geojson(
        ecoregion_file,
        [
            ("eco-a", [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]),
            ("eco-b", [[2, 0], [3, 0], [3, 1], [2, 1], [2, 0]]),
        ],
    )

    output_files = step9.process_year_file(
        input_file=input_file,
        year=2024,
        output_dir=output_dir,
        ecoregion_shapefile=ecoregion_file,
    )

    assert tuple(path.name for path in output_files) == (
        "eco_a.parquet",
        "eco_b.parquet",
    )
    assert not (stale_dir / "rows_000001_000010.parquet").exists()
    assert pq.read_table(stale_dir / "eco_a.parquet").to_pydict()["id"] == [
        "inside-a"
    ]


def test_main_processes_configured_year_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    _write_points_parquet(
        input_dir / "global_2024.parquet",
        [{"id": "inside", "decimalLongitude": 0.5, "decimalLatitude": 0.5}],
    )
    ecoregion_file = tmp_path / "ecoregions.geojson"
    _write_ecoregions_geojson(
        ecoregion_file,
        [("eco-a", [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]])],
    )

    monkeypatch.setattr(step9, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step9, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(step9, "ECOREGION_SHAPEFILE", ecoregion_file)
    monkeypatch.setattr(step9, "TARGET_YEARS", (2024,))

    output_files = step9.main()

    assert output_files == [output_dir / "2024" / "eco_a.parquet"]
```

Expected RED before implementation: process functions have old DuckDB signatures or behavior.

- [ ] **Step 6: Add a no-DuckDB source guard**

Add:

```python
def test_module_source_does_not_import_or_reference_duckdb() -> None:
    source = Path(step9.__file__).read_text(encoding="utf-8")

    assert "duckdb" not in source.lower()
```

Expected RED before implementation: fails because the module still imports and uses DuckDB.

- [ ] **Step 7: Run the full Step9 Ecoregion3 test file and confirm RED**

Run:

```bash
conda run -n mapping python -m pytest tests/test_step9_tag_ecoregion3.py -q
```

Expected: fails for missing no-DuckDB helper functions, old DuckDB signatures, or the no-DuckDB source guard. If it fails only because GeoPandas/Shapely are not importable, complete Task 1 first and rerun.

---

## Task 3: Implement The No-DuckDB Module

**Files:**
- Modify: `datapreparation/step9_tag_ecoregion3.py`

- [ ] **Step 1: Replace imports and top-level constants**

Use these imports:

```python
from __future__ import annotations

import logging
import re
import shutil
from collections.abc import Iterable, Sequence
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry
```

Keep these constants:

```python
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT_ROOT / "sync" / "GBIF_format"
OUTPUT_DIR = PROJECT_ROOT / "sync" / "step9_tagged_ecoregion"
ECOREGION_SHAPEFILE = PROJECT_ROOT / "sync" / "GISData" / "Ecoregions2017.shp"
TARGET_YEARS = (2024,)
INPUT_FILE_TEMPLATE = "global_{year}.parquet"

ID_COLUMN = "id"
LONGITUDE_COLUMN = "decimalLongitude"
LATITUDE_COLUMN = "decimalLatitude"
ECO_NAME_COLUMN = "ECO_NAME"
POINT_INPUT_COLUMNS = (ID_COLUMN, LONGITUDE_COLUMN, LATITUDE_COLUMN)
OUTPUT_COLUMNS = (
    ID_COLUMN,
    LONGITUDE_COLUMN,
    LATITUDE_COLUMN,
    ECO_NAME_COLUMN,
)

MIN_LONGITUDE = -180.0
MAX_LONGITUDE = 180.0
MIN_LATITUDE = -90.0
MAX_LATITUDE = 90.0

LOGGER = logging.getLogger(__name__)
```

Remove all DuckDB-specific constants and helpers.

- [ ] **Step 2: Update the Chinese module comment**

Make the top comment accurately state:

```python
"""
用途：
  按 Ecoregions2017 的 ECO_NAME 分组，为 GBIF_format 年度点位数据标注生态区名称。
流程：
  1. 每个年份重建输出目录，并只读取 id、decimalLongitude、decimalLatitude 三列。
  2. 使用 GeoPandas 读取生态区数据，并按 ECO_NAME 合并原始几何。
  3. 逐个 ECO_NAME 用生态区 bbox 作为 PyArrow Parquet 过滤条件读取候选点。
  4. 过滤缺失或越界坐标，再用 Shapely within 判断点是否位于生态区内。
  5. 有命中的生态区写出 <safe_ECO_NAME>.parquet，空结果不保留文件。
参考文档：
  docs/superpowers/specs/2026-06-18-step9-ecoregion3-no-duckdb-design.md。
输入目录与命名：
  sync/GBIF_format/global_<year>.parquet，年份由 TARGET_YEARS 指定。
输出目录与命名：
  sync/step9_tagged_ecoregion/<year>/<safe_ECO_NAME>.parquet。
可配置参数：
  输入/输出路径、生态区文件路径、TARGET_YEARS、年度文件名模板。
重要说明：
  不使用 DuckDB；不全量读取年度 Parquet；边界点按 within 语义不标注；
  不同生态区重叠时，同一个 id 可以出现在多个生态区文件中。
"""
```

- [ ] **Step 3: Keep logging, filename, path, and reset helpers**

Preserve these existing helper behaviors without DuckDB references:

```python
def configure_logging(
    log_format: str = "{asctime} {levelname} {message}",
) -> logging.Logger:
    ...


def safe_ecoregion_filename(eco_name: str) -> str:
    ...


def validate_ecoregion_filenames(eco_names: Iterable[str]) -> None:
    ...


def build_year_output_dir(output_dir: Path, year: int) -> Path:
    ...


def build_input_files(
    input_dir: Path = INPUT_DIR,
    target_years: Sequence[int] = TARGET_YEARS,
    input_file_template: str = INPUT_FILE_TEMPLATE,
) -> dict[int, Path]:
    ...


def reset_year_output_dir(year_output_dir: Path) -> None:
    ...
```

Keep the current validation for non-int years and missing `{year}` placeholders.

- [ ] **Step 4: Implement parquet column validation**

Add:

```python
def get_parquet_columns(input_file: Path) -> tuple[str, ...]:
    if not input_file.is_file():
        raise FileNotFoundError(f"Input parquet file not found: {input_file}")
    return tuple(pq.read_schema(input_file).names)


def validate_parquet_columns(
    input_file: Path,
    required_columns: Sequence[str] = POINT_INPUT_COLUMNS,
) -> None:
    columns = set(get_parquet_columns(input_file))
    missing_columns = tuple(
        column for column in required_columns if column not in columns
    )
    if missing_columns:
        raise ValueError(
            f"Parquet file {input_file} is missing required columns: "
            f"{', '.join(missing_columns)}"
        )
```

- [ ] **Step 5: Implement grouped ecoregion loading**

Add:

```python
def load_grouped_ecoregions(
    ecoregion_file: Path = ECOREGION_SHAPEFILE,
) -> gpd.GeoDataFrame:
    if not Path(ecoregion_file).is_file():
        raise FileNotFoundError(f"Ecoregion file not found: {ecoregion_file}")

    ecoregions = gpd.read_file(ecoregion_file)
    if ECO_NAME_COLUMN not in ecoregions.columns:
        raise ValueError(
            f"Ecoregion file {ecoregion_file} is missing required columns: "
            f"{ECO_NAME_COLUMN}"
        )
    if ecoregions.geometry.name not in ecoregions.columns:
        raise ValueError(f"Ecoregion file {ecoregion_file} is missing geometry")

    selected = ecoregions[[ECO_NAME_COLUMN, ecoregions.geometry.name]].copy()
    selected = selected.rename_geometry("geometry")
    selected = selected[
        selected[ECO_NAME_COLUMN].notna() & selected.geometry.notna()
    ]
    grouped = selected.dissolve(by=ECO_NAME_COLUMN, as_index=False)
    grouped = grouped[[ECO_NAME_COLUMN, "geometry"]]
    grouped = grouped.sort_values(ECO_NAME_COLUMN, kind="mergesort")
    return grouped.reset_index(drop=True)
```

- [ ] **Step 6: Implement bbox candidate reads without full parquet loading**

Add:

```python
def _bbox_filters(bounds: tuple[float, float, float, float]) -> list[tuple[str, str, float]]:
    min_lon, min_lat, max_lon, max_lat = bounds
    return [
        (LONGITUDE_COLUMN, ">=", float(min_lon)),
        (LONGITUDE_COLUMN, "<=", float(max_lon)),
        (LATITUDE_COLUMN, ">=", float(min_lat)),
        (LATITUDE_COLUMN, "<=", float(max_lat)),
    ]


def read_candidate_points(
    input_file: Path,
    bounds: tuple[float, float, float, float],
) -> pd.DataFrame:
    validate_parquet_columns(input_file)
    table = pq.read_table(
        input_file,
        columns=list(POINT_INPUT_COLUMNS),
        filters=_bbox_filters(bounds),
    )
    return table.to_pandas()[list(POINT_INPUT_COLUMNS)]
```

- [ ] **Step 7: Implement coordinate cleanup and strict within filtering**

Add:

```python
def _filter_valid_coordinates(points: pd.DataFrame) -> pd.DataFrame:
    longitude = pd.to_numeric(points[LONGITUDE_COLUMN], errors="coerce")
    latitude = pd.to_numeric(points[LATITUDE_COLUMN], errors="coerce")
    valid_mask = (
        longitude.notna()
        & latitude.notna()
        & longitude.between(MIN_LONGITUDE, MAX_LONGITUDE)
        & latitude.between(MIN_LATITUDE, MAX_LATITUDE)
    )
    valid_points = points.loc[valid_mask, list(POINT_INPUT_COLUMNS)].copy()
    valid_points[LONGITUDE_COLUMN] = longitude.loc[valid_mask].astype(float)
    valid_points[LATITUDE_COLUMN] = latitude.loc[valid_mask].astype(float)
    return valid_points


def filter_points_within_ecoregion(
    candidate_points: pd.DataFrame,
    eco_name: str,
    geometry: BaseGeometry,
) -> pd.DataFrame:
    valid_points = _filter_valid_coordinates(candidate_points)
    if valid_points.empty or geometry.is_empty:
        return pd.DataFrame(columns=list(OUTPUT_COLUMNS))

    point_geometries = gpd.GeoSeries(
        gpd.points_from_xy(
            valid_points[LONGITUDE_COLUMN],
            valid_points[LATITUDE_COLUMN],
        )
    )
    within_mask = point_geometries.within(geometry).to_numpy()
    tagged = valid_points.loc[within_mask, list(POINT_INPUT_COLUMNS)].copy()
    tagged[ECO_NAME_COLUMN] = eco_name
    return tagged.loc[:, list(OUTPUT_COLUMNS)]
```

- [ ] **Step 8: Implement output writing and per-ecoregion processing**

Add:

```python
def build_ecoregion_output_file(year_output_dir: Path, eco_name: str) -> Path:
    return Path(year_output_dir) / safe_ecoregion_filename(eco_name)


def write_ecoregion_result(
    tagged_points: pd.DataFrame,
    output_file: Path,
) -> Path | None:
    tagged_points = tagged_points.loc[:, list(OUTPUT_COLUMNS)]
    if tagged_points.empty:
        output_file.unlink(missing_ok=True)
        return None

    output_file.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(tagged_points, preserve_index=False)
    pq.write_table(table, output_file)
    return output_file


def process_ecoregion(
    input_file: Path,
    eco_name: str,
    geometry: BaseGeometry,
    year_output_dir: Path,
) -> Path | None:
    output_file = build_ecoregion_output_file(year_output_dir, eco_name)
    candidates = read_candidate_points(input_file, geometry.bounds)
    LOGGER.info(
        "Read Step9 Ecoregion3 bbox candidates: %s (%s rows)",
        eco_name,
        len(candidates),
    )
    tagged_points = filter_points_within_ecoregion(candidates, eco_name, geometry)
    result = write_ecoregion_result(tagged_points, output_file)
    if result is None:
        LOGGER.info("Skipped Step9 Ecoregion3 ecoregion with zero matches: %s", eco_name)
        return None

    LOGGER.info(
        "Wrote Step9 Ecoregion3 ecoregion tags: %s (%s rows)",
        result,
        len(tagged_points),
    )
    return result
```

- [ ] **Step 9: Implement year processing and main**

Add:

```python
def process_year_file(
    input_file: Path,
    year: int,
    output_dir: Path = OUTPUT_DIR,
    ecoregion_shapefile: Path = ECOREGION_SHAPEFILE,
) -> tuple[Path, ...]:
    year_output_dir = build_year_output_dir(output_dir, year)
    validate_parquet_columns(input_file)
    grouped_ecoregions = load_grouped_ecoregions(ecoregion_shapefile)
    eco_names = tuple(grouped_ecoregions[ECO_NAME_COLUMN])
    validate_ecoregion_filenames(eco_names)

    reset_year_output_dir(year_output_dir)
    LOGGER.info(
        "Processing Step9 Ecoregion3 year %s: %s grouped ecoregions",
        year,
        len(grouped_ecoregions),
    )

    output_files: list[Path] = []
    for _, ecoregion in grouped_ecoregions.iterrows():
        output_file = process_ecoregion(
            input_file=input_file,
            eco_name=ecoregion[ECO_NAME_COLUMN],
            geometry=ecoregion.geometry,
            year_output_dir=year_output_dir,
        )
        if output_file is not None:
            output_files.append(output_file)

    LOGGER.info(
        "Finished Step9 Ecoregion3 year %s: %s output files",
        year,
        len(output_files),
    )
    return tuple(output_files)


def main() -> list[Path]:
    configure_logging()
    if not INPUT_DIR.is_dir():
        raise FileNotFoundError(f"Input directory not found: {INPUT_DIR}")
    if not ECOREGION_SHAPEFILE.is_file():
        raise FileNotFoundError(f"Ecoregion file not found: {ECOREGION_SHAPEFILE}")

    input_files = build_input_files(
        input_dir=INPUT_DIR,
        target_years=TARGET_YEARS,
        input_file_template=INPUT_FILE_TEMPLATE,
    )
    missing_files = tuple(path for path in input_files.values() if not path.is_file())
    if missing_files:
        raise FileNotFoundError(
            f"Configured input parquet files not found: {missing_files!r}"
        )

    output_files: list[Path] = []
    for year, input_file in input_files.items():
        output_files.extend(
            process_year_file(
                input_file=input_file,
                year=year,
                output_dir=OUTPUT_DIR,
                ecoregion_shapefile=ECOREGION_SHAPEFILE,
            )
        )
    return output_files


if __name__ == "__main__":
    main()
```

- [ ] **Step 10: Remove obsolete DuckDB helpers**

Delete these old symbols from `datapreparation/step9_tag_ecoregion3.py`:

```text
DUCKDB_TEMP_DIR
DUCKDB_THREADS
DUCKDB_MEMORY_LIMIT
DUCKDB_PRESERVE_INSERTION_ORDER
GEOMETRY_COLUMN
POINT_TABLE
ECOREGION_TABLE
_quote_duckdb_identifier
_qualified_duckdb_identifier
_quote_duckdb_string_literal
create_duckdb_connection
_get_query_columns
validate_query_columns
create_year_points_table
create_year_ecoregion_table
iter_ecoregion_names
build_tagged_ecoregion_query
get_query_columns
count_query_rows
validate_output_columns
copy_ecoregion_result
```

- [ ] **Step 11: Run focused tests and iterate to GREEN**

Run:

```bash
conda run -n mapping python -m pytest tests/test_step9_tag_ecoregion3.py -q
```

Expected: all tests in `tests/test_step9_tag_ecoregion3.py` pass.

If `test_module_source_does_not_import_or_reference_duckdb` fails, remove every remaining `duckdb` reference from the module source and rerun.

---

## Task 4: Final Verification And Python Review

**Files:**
- Verify: `environment.yml`
- Verify: `datapreparation/step9_tag_ecoregion3.py`
- Verify: `tests/test_step9_tag_ecoregion3.py`

- [ ] **Step 1: Run focused pytest**

Run:

```bash
conda run -n mapping python -m pytest tests/test_step9_tag_ecoregion3.py
```

Expected: all Step9 Ecoregion3 tests pass.

- [ ] **Step 2: Run ruff**

Run:

```bash
conda run -n mapping python -m ruff check datapreparation/step9_tag_ecoregion3.py tests/test_step9_tag_ecoregion3.py
```

Expected: ruff reports no issues.

- [ ] **Step 3: Run py_compile**

Run:

```bash
conda run -n mapping python -m py_compile datapreparation/step9_tag_ecoregion3.py
```

Expected: command exits successfully.

- [ ] **Step 4: Confirm DuckDB is gone from this module and test**

Run:

```bash
rg -n "duckdb" datapreparation/step9_tag_ecoregion3.py tests/test_step9_tag_ecoregion3.py
```

Expected: no matches.

- [ ] **Step 5: Review changed Python files**

Manually inspect:

```bash
git diff -- datapreparation/step9_tag_ecoregion3.py tests/test_step9_tag_ecoregion3.py
```

Check:

- top Chinese comment matches the actual module behavior;
- no whole-year parquet read is introduced;
- `read_candidate_points()` uses `columns=list(POINT_INPUT_COLUMNS)` and `filters=_bbox_filters(bounds)`;
- output column order is exactly `OUTPUT_COLUMNS`;
- boundary semantics use `within`, not `covers` or `intersects`;
- no unrelated Step9 variant changes were introduced.

- [ ] **Step 6: Commit only relevant files if the working tree allows it**

If committing is safe and there are no unrelated staged files:

```bash
git add environment.yml datapreparation/step9_tag_ecoregion3.py tests/test_step9_tag_ecoregion3.py
git commit -m "refactor: remove duckdb from step9 ecoregion3"
```

If unrelated dirty files are present, do not stage them.
