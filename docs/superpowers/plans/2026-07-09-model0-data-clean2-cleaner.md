# Model0 Data Clean2 Cleaner Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build independent `model0/data_clean2.py` with a `Cleaner` class that reads Step4/Step9/Step12 parquet data, returns a cleaned full DataFrame, and can downsample the cached cleaned pool through `sparse()`.

**Architecture:** Keep `data_clean2.py` standalone and do not wire it into `main.py`, `data_loader.py`, or legacy `data_clean.py`. `clean()` owns parquet discovery, lazy row filtering, three-source `id` joins, cleaning rules, output shaping, and cache copy semantics. `sparse()` requires a cached clean result, samples from a lightweight taxonomy-only view, then returns full rows from the cached cleaned DataFrame.

**Tech Stack:** Python 3.12, pandas, pyarrow.dataset/compute, pytest, Ruff, existing `utils.Sampler`.

---

## File Structure

- Create `model0/data_clean2.py`
  - Responsibility: independent OOP cleaner with module constants, public `Cleaner`, parquet read helpers, validation helpers, cleaning helpers, sparse sampling helpers, logging, and output schema.
  - Does not export a top-level `data_clean()` function.
- Create `tests/test_data_clean2.py`
  - Responsibility: focused unit tests with tiny temporary parquet fixtures for the new module only.
  - Tests monkeypatch `STEP4_DIR`, `STEP9_DIR`, and `STEP12_DIR` rather than passing paths into public APIs.
- Do not modify `model0/data_clean.py`, `model0/main.py`, or `model0/data_loader.py`.

## Task 1: Public API, Constants, Output Schema, And Validation

**Files:**
- Create: `model0/data_clean2.py`
- Create: `tests/test_data_clean2.py`

- [ ] **Step 1: Write failing scaffold and validation tests**

Create `tests/test_data_clean2.py` with this initial content:

```python
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL0_DIR = PROJECT_ROOT / "model0"
if str(MODEL0_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL0_DIR))

import data_clean2  # noqa: E402


def test_cleaner_exposes_only_oop_entrypoint() -> None:
    assert hasattr(data_clean2, "Cleaner")
    assert not hasattr(data_clean2, "data_clean")
    assert data_clean2.STEP4_DIR == Path("sync/step4_clean")
    assert data_clean2.STEP9_DIR == Path("sync/step9_tag_ecoregion")
    assert data_clean2.STEP12_DIR == Path("sync/step12_extract")


@pytest.mark.parametrize("target_level", ["species", "genus", "family"])
def test_cleaner_accepts_supported_target_levels(target_level: data_clean2.TargetLevel) -> None:
    cleaner = data_clean2.Cleaner(target_level=target_level)

    assert cleaner.target_level == target_level


def test_cleaner_rejects_invalid_target_level() -> None:
    with pytest.raises(ValueError, match="target_level"):
        data_clean2.Cleaner(target_level="order")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"minimum_records": 0}, "minimum_records"),
        ({"max_coordinate_uncertainty_in_meters": -1}, "max_coordinate_uncertainty"),
        ({"bounding_box": {"lat_min": -91.0}}, "lat_min"),
        ({"bounding_box": {"lat_max": 91.0}}, "lat_max"),
        ({"bounding_box": {"lon_min": -181.0}}, "lon_min"),
        ({"bounding_box": {"lon_max": 181.0}}, "lon_max"),
        ({"bounding_box": {"lat_min": 20.0, "lat_max": 10.0}}, "lat_min"),
        ({"bounding_box": {"lon_min": 20.0, "lon_max": 10.0}}, "lon_min"),
    ],
)
def test_clean_validates_public_parameters(
    kwargs: dict[str, object],
    message: str,
) -> None:
    cleaner = data_clean2.Cleaner(target_level="species")

    with pytest.raises(ValueError, match=message):
        cleaner.clean(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"target_taxon": ""}, "target_taxon"),
        ({"target_taxon": []}, "target_taxon"),
        ({"target_taxon": [""]}, "target_taxon"),
        ({"target_taxon": "Target species", "negative_sample_ratio": -1}, "negative_sample_ratio"),
        ({"target_taxon": "Target species", "negative_stratified_col": "lifeform"}, "negative_stratified_col"),
    ],
)
def test_sparse_validates_public_parameters(
    kwargs: dict[str, object],
    message: str,
) -> None:
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaner._cleaned_dataset = data_clean2.empty_output_frame()
    cleaner._clean_config = data_clean2.CleanConfig(
        year=None,
        bounding_box=None,
        lifeform=None,
        max_coordinate_uncertainty_in_meters=10.0,
        minimum_records=10,
    )

    with pytest.raises(ValueError, match=message):
        cleaner.sparse(**kwargs)


def test_empty_output_frame_has_expected_schema() -> None:
    output = data_clean2.empty_output_frame()

    assert output.index.name == data_clean2.INDEX_COLUMN
    assert output.columns.tolist() == list(data_clean2.OUTPUT_COLUMNS)
    assert data_clean2.LULC_COLUMN not in output.columns
    assert data_clean2.COORDINATE_UNCERTAINTY_COLUMN not in output.columns
    assert data_clean2.URBAN_COLUMN not in output.columns
```

- [ ] **Step 2: Run the scaffold tests and verify they fail**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_clean2.py -q
```

Expected: FAIL during import with `ModuleNotFoundError: No module named 'data_clean2'`.

- [ ] **Step 3: Add the minimal module scaffold**

Create `model0/data_clean2.py` with:

```python
"""Independent model0 Cleaner for Step4/Step9/Step12 parquet inputs."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Literal

import pandas as pd
import pyarrow.dataset as ds
import pyarrow.compute as pc

from utils import Sampler


logger = logging.getLogger(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler()],
    )

TargetLevel = Literal["species", "genus", "family"]
StratifiedColumn = Literal["family", "genus", "species"]

STEP4_DIR = Path("sync/step4_clean")
STEP9_DIR = Path("sync/step9_tag_ecoregion")
STEP12_DIR = Path("sync/step12_extract")

INDEX_COLUMN = "id"
YEAR_COLUMN = "year"
LATITUDE_COLUMN = "decimalLatitude"
LONGITUDE_COLUMN = "decimalLongitude"
FAMILY_COLUMN = "family"
GENUS_COLUMN = "genus"
SPECIES_COLUMN = "species"
LIFEFORM_COLUMN = "lifeform"
LABEL_COLUMN = "label"
BACKGROUND_LABEL = "background"
COORDINATE_UNCERTAINTY_COLUMN = "coordinateUncertaintyInMeters"
URBAN_COLUMN = "URBAN"
LULC_COLUMN = "LULC"
ECO_NAME_COLUMN = "ECO_NAME"
BIOME_NAME_COLUMN = "BIOME_NAME"
REALM_COLUMN = "REALM"
FEATURE_COLUMNS = tuple(f"A{i:02d}" for i in range(64))
OUTPUT_COLUMNS = (
    YEAR_COLUMN,
    LATITUDE_COLUMN,
    LONGITUDE_COLUMN,
    FAMILY_COLUMN,
    GENUS_COLUMN,
    SPECIES_COLUMN,
    LIFEFORM_COLUMN,
    *FEATURE_COLUMNS,
    ECO_NAME_COLUMN,
    BIOME_NAME_COLUMN,
    REALM_COLUMN,
)
TARGET_LEVEL_COLUMNS: dict[str, str] = {
    SPECIES_COLUMN: SPECIES_COLUMN,
    GENUS_COLUMN: GENUS_COLUMN,
    FAMILY_COLUMN: FAMILY_COLUMN,
}
ALLOWED_STRATIFIED_COLUMNS = frozenset((FAMILY_COLUMN, GENUS_COLUMN, SPECIES_COLUMN))
PARQUET_FILE_PATTERN = "global_*.parquet"


@dataclass(frozen=True)
class CleanConfig:
    year: tuple[int, ...] | None
    bounding_box: tuple[tuple[str, float], ...] | None
    lifeform: str | None
    max_coordinate_uncertainty_in_meters: float
    minimum_records: int


def empty_output_frame() -> pd.DataFrame:
    frame = pd.DataFrame(columns=OUTPUT_COLUMNS)
    frame.index = pd.Index([], name=INDEX_COLUMN, dtype="object")
    return frame


def _normalize_year(year: list[int] | tuple[int, ...] | None) -> tuple[int, ...] | None:
    if year is None:
        return None
    return tuple(int(value) for value in year)


def _normalize_bounding_box(
    bounding_box: dict[str, float | None] | None,
) -> tuple[tuple[str, float], ...] | None:
    if bounding_box is None:
        return None
    normalized: dict[str, float] = {}
    for key, value in bounding_box.items():
        if value is None:
            continue
        if key not in {"lat_min", "lat_max", "lon_min", "lon_max"}:
            raise ValueError(f"Unsupported bounding_box key: {key}")
        try:
            normalized[key] = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"bounding_box {key} must be numeric: {value!r}") from exc

    lat_min = normalized.get("lat_min")
    lat_max = normalized.get("lat_max")
    lon_min = normalized.get("lon_min")
    lon_max = normalized.get("lon_max")
    if lat_min is not None and not -90.0 <= lat_min <= 90.0:
        raise ValueError(f"lat_min outside valid range [-90, 90]: {lat_min}")
    if lat_max is not None and not -90.0 <= lat_max <= 90.0:
        raise ValueError(f"lat_max outside valid range [-90, 90]: {lat_max}")
    if lon_min is not None and not -180.0 <= lon_min <= 180.0:
        raise ValueError(f"lon_min outside valid range [-180, 180]: {lon_min}")
    if lon_max is not None and not -180.0 <= lon_max <= 180.0:
        raise ValueError(f"lon_max outside valid range [-180, 180]: {lon_max}")
    if lat_min is not None and lat_max is not None and lat_min > lat_max:
        raise ValueError("lat_min must be less than or equal to lat_max")
    if lon_min is not None and lon_max is not None and lon_min > lon_max:
        raise ValueError("lon_min must be less than or equal to lon_max")
    return tuple(sorted(normalized.items()))


def _validate_target_taxon(target_taxon: str | list[str] | tuple[str, ...]) -> tuple[str, ...]:
    target_taxa = (target_taxon,) if isinstance(target_taxon, str) else tuple(target_taxon)
    if not target_taxa or any(not isinstance(value, str) or not value.strip() for value in target_taxa):
        raise ValueError("target_taxon must contain at least one non-empty string")
    return target_taxa


class Cleaner:
    """Clean Step4/Step9/Step12 data and sample cached cleaned records."""

    def __init__(self, *, target_level: TargetLevel) -> None:
        if target_level not in TARGET_LEVEL_COLUMNS:
            raise ValueError(f"target_level must be one of species, genus, family: {target_level!r}")
        self.target_level = target_level
        self._cleaned_dataset: pd.DataFrame | None = None
        self._clean_config: CleanConfig | None = None

    def clean(
        self,
        *,
        year: list[int] | tuple[int, ...] | None = None,
        bounding_box: dict[str, float | None] | None = None,
        lifeform: str | None = None,
        max_coordinate_uncertainty_in_meters: float = 10,
        minimum_records: int = 10,
    ) -> pd.DataFrame:
        if minimum_records < 1:
            raise ValueError("minimum_records must be greater than or equal to 1")
        if max_coordinate_uncertainty_in_meters < 0:
            raise ValueError("max_coordinate_uncertainty_in_meters must be greater than or equal to 0")
        config = CleanConfig(
            year=_normalize_year(year),
            bounding_box=_normalize_bounding_box(bounding_box),
            lifeform=lifeform,
            max_coordinate_uncertainty_in_meters=float(max_coordinate_uncertainty_in_meters),
            minimum_records=int(minimum_records),
        )
        if self._cleaned_dataset is not None:
            if config != self._clean_config:
                raise RuntimeError("clean() was already called with different parameters; create a new Cleaner")
            return self._cleaned_dataset.copy()
        self._clean_config = config
        self._cleaned_dataset = empty_output_frame()
        return self._cleaned_dataset.copy()

    def sparse(
        self,
        *,
        target_taxon: str | list[str] | tuple[str, ...],
        negative_sample_ratio: int | None = None,
        negative_stratified_col: StratifiedColumn = SPECIES_COLUMN,
        exclude_target_genus: bool = False,
        random_state: int = 0,
    ) -> pd.DataFrame:
        _validate_target_taxon(target_taxon)
        if negative_sample_ratio is not None and negative_sample_ratio < 0:
            raise ValueError("negative_sample_ratio must be None or greater than or equal to 0")
        if negative_stratified_col not in ALLOWED_STRATIFIED_COLUMNS:
            raise ValueError("negative_stratified_col must be one of family, genus, species")
        if self._cleaned_dataset is None:
            raise RuntimeError("clean() must be called before sparse()")
        return empty_output_frame()
```

- [ ] **Step 4: Run tests and verify the scaffold passes**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_clean2.py -q
```

Expected: PASS for the scaffold tests.

- [ ] **Step 5: Commit Task 1**

Run:

```bash
git add model0/data_clean2.py tests/test_data_clean2.py
git commit -m "feat: scaffold data_clean2 cleaner"
```

Expected: commit succeeds.

## Task 2: Parquet Discovery, Lazy Filters, Three-Source Join, And Output Columns

**Files:**
- Modify: `model0/data_clean2.py`
- Modify: `tests/test_data_clean2.py`

- [ ] **Step 1: Add parquet fixture helpers and clean read/join tests**

Append these helpers and tests to `tests/test_data_clean2.py`:

```python
def write_parquet(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def patch_input_dirs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Path]:
    paths = {
        "step4": tmp_path / "sync" / "step4_clean",
        "step9": tmp_path / "sync" / "step9_tag_ecoregion",
        "step12": tmp_path / "sync" / "step12_extract",
    }
    monkeypatch.setattr(data_clean2, "STEP4_DIR", paths["step4"])
    monkeypatch.setattr(data_clean2, "STEP9_DIR", paths["step9"])
    monkeypatch.setattr(data_clean2, "STEP12_DIR", paths["step12"])
    return paths


def step4_row(
    row_id: str,
    *,
    year: int = 2024,
    lat: float = 45.0,
    lon: float = 10.0,
    uncertainty: object = 5.0,
    family: str = "Family",
    genus: str = "Genus",
    species: str = "Species",
    lifeform: str = "tree",
) -> dict[str, object]:
    return {
        data_clean2.INDEX_COLUMN: row_id,
        data_clean2.YEAR_COLUMN: year,
        data_clean2.LATITUDE_COLUMN: lat,
        data_clean2.LONGITUDE_COLUMN: lon,
        data_clean2.COORDINATE_UNCERTAINTY_COLUMN: uncertainty,
        data_clean2.FAMILY_COLUMN: family,
        data_clean2.GENUS_COLUMN: genus,
        data_clean2.SPECIES_COLUMN: species,
        data_clean2.LIFEFORM_COLUMN: lifeform,
        "countryCode": "FR",
        "datasetKey": "dataset",
        "scientificName": species,
    }


def step9_row(
    row_id: str,
    *,
    lat: float = 0.0,
    lon: float = 0.0,
    eco: str = "eco",
    biome: str = "biome",
    realm: str = "realm",
) -> dict[str, object]:
    return {
        data_clean2.INDEX_COLUMN: row_id,
        data_clean2.LONGITUDE_COLUMN: lon,
        data_clean2.LATITUDE_COLUMN: lat,
        data_clean2.ECO_NAME_COLUMN: eco,
        data_clean2.BIOME_NAME_COLUMN: biome,
        data_clean2.REALM_COLUMN: realm,
    }


def step12_row(
    row_id: str,
    *,
    year: int = 2024,
    lat: float = 0.0,
    lon: float = 0.0,
    lulc: int = 2,
    feature_value: float = 1.0,
) -> dict[str, object]:
    return {
        data_clean2.INDEX_COLUMN: row_id,
        data_clean2.YEAR_COLUMN: year,
        data_clean2.LATITUDE_COLUMN: lat,
        data_clean2.LONGITUDE_COLUMN: lon,
        **{column: feature_value for column in data_clean2.FEATURE_COLUMNS},
        data_clean2.LULC_COLUMN: lulc,
    }


def write_complete_sources(
    paths: dict[str, Path],
    *,
    step4_rows: list[dict[str, object]],
    step9_rows: list[dict[str, object]],
    step12_rows: list[dict[str, object]],
    year: int = 2024,
) -> None:
    write_parquet(paths["step4"] / f"global_{year}.parquet", step4_rows)
    write_parquet(paths["step9"] / f"global_{year}.parquet", step9_rows)
    write_parquet(paths["step12"] / f"global_{year}.parquet", step12_rows)


def test_clean_reads_three_sources_and_uses_step4_coordinates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row("shared-a", lat=45.0, lon=10.0, species="Target species"),
            step4_row("shared-b", lat=46.0, lon=11.0, species="Target species"),
            step4_row("step4-only", lat=47.0, lon=12.0, species="Target species"),
        ],
        step9_rows=[
            step9_row("shared-a", lat=44.0, lon=9.0, eco="eco-a"),
            step9_row("shared-b", lat=44.5, lon=9.5, eco="eco-b"),
            step9_row("step9-only", eco="eco-c"),
        ],
        step12_rows=[
            step12_row("shared-a", lat=43.0, lon=8.0, feature_value=0.1),
            step12_row("shared-b", lat=43.5, lon=8.5, feature_value=0.2),
            step12_row("step12-only", feature_value=0.3),
        ],
    )

    cleaned = data_clean2.Cleaner(target_level="species").clean(
        year=(2024,),
        bounding_box={
            "lat_min": 40.0,
            "lat_max": 50.0,
            "lon_min": 0.0,
            "lon_max": 20.0,
        },
        minimum_records=1,
    )

    assert cleaned.index.name == data_clean2.INDEX_COLUMN
    assert cleaned.index.tolist() == ["shared-a", "shared-b"]
    assert cleaned.columns.tolist() == list(data_clean2.OUTPUT_COLUMNS)
    assert cleaned[data_clean2.LATITUDE_COLUMN].tolist() == [45.0, 46.0]
    assert cleaned[data_clean2.LONGITUDE_COLUMN].tolist() == [10.0, 11.0]
    assert cleaned[data_clean2.ECO_NAME_COLUMN].tolist() == ["eco-a", "eco-b"]
    assert cleaned[data_clean2.FEATURE_COLUMNS[0]].tolist() == [0.1, 0.2]
    assert data_clean2.LULC_COLUMN not in cleaned.columns
    assert data_clean2.COORDINATE_UNCERTAINTY_COLUMN not in cleaned.columns
```

- [ ] **Step 2: Run the new read/join test and verify it fails**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_clean2.py::test_clean_reads_three_sources_and_uses_step4_coordinates -q
```

Expected: FAIL because `clean()` still returns an empty scaffold frame.

- [ ] **Step 3: Implement file selection, filters, source readers, and basic join**

In `model0/data_clean2.py`, add these helpers after `_validate_target_taxon`:

```python
def _year_suffixes(year: tuple[int, ...] | None) -> tuple[str, ...] | None:
    if year is None:
        return None
    return tuple(f"_{value}" for value in year)


def _select_year_files(directory: Path, year: tuple[int, ...] | None) -> list[Path]:
    path = Path(directory)
    if not path.is_dir():
        return []
    files = sorted(path.glob(PARQUET_FILE_PATTERN))
    suffixes = _year_suffixes(year)
    if suffixes is None:
        return files
    return [file for file in files if file.stem.endswith(suffixes)]


def _dataset_filter(
    *,
    year: tuple[int, ...] | None,
    bounding_box: tuple[tuple[str, float], ...] | None,
    include_year: bool,
    lifeform: str | None = None,
) -> pc.Expression | None:
    filters: list[pc.Expression] = []
    if include_year and year is not None:
        filters.append(pc.field(YEAR_COLUMN).isin(list(year)))
    if bounding_box is not None:
        bbox = dict(bounding_box)
        if "lat_min" in bbox:
            filters.append(pc.field(LATITUDE_COLUMN) >= bbox["lat_min"])
        if "lat_max" in bbox:
            filters.append(pc.field(LATITUDE_COLUMN) <= bbox["lat_max"])
        if "lon_min" in bbox:
            filters.append(pc.field(LONGITUDE_COLUMN) >= bbox["lon_min"])
        if "lon_max" in bbox:
            filters.append(pc.field(LONGITUDE_COLUMN) <= bbox["lon_max"])
    if lifeform is not None:
        filters.append(pc.field(LIFEFORM_COLUMN) == lifeform)
    if not filters:
        return None
    output = filters[0]
    for expression in filters[1:]:
        output = output & expression
    return output


def _read_dataset(files: list[Path], *, columns: tuple[str, ...], filter_expression: pc.Expression | None) -> pd.DataFrame:
    if not files:
        return pd.DataFrame(columns=list(columns))
    table = ds.dataset(files, format="parquet").to_table(
        columns=list(columns),
        filter=filter_expression,
    )
    return table.to_pandas()


def _set_id_index(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        output = frame.copy()
        output.index = pd.Index([], name=INDEX_COLUMN, dtype="object")
        return output.drop(columns=[INDEX_COLUMN], errors="ignore")
    output = frame.copy()
    output[INDEX_COLUMN] = output[INDEX_COLUMN].astype(str)
    return output.set_index(INDEX_COLUMN, drop=True)


def _drop_duplicate_join_columns(frame: pd.DataFrame) -> pd.DataFrame:
    drop_columns = [
        column
        for column in frame.columns
        if column.endswith("_step9") or column.endswith("_step12")
    ]
    return frame.drop(columns=drop_columns)
```

Still in `model0/data_clean2.py`, add these column constants after `OUTPUT_COLUMNS`:

```python
STEP4_COLUMNS = (
    INDEX_COLUMN,
    YEAR_COLUMN,
    LATITUDE_COLUMN,
    LONGITUDE_COLUMN,
    COORDINATE_UNCERTAINTY_COLUMN,
    FAMILY_COLUMN,
    GENUS_COLUMN,
    SPECIES_COLUMN,
    LIFEFORM_COLUMN,
)
STEP9_COLUMNS = (
    INDEX_COLUMN,
    LONGITUDE_COLUMN,
    LATITUDE_COLUMN,
    ECO_NAME_COLUMN,
    BIOME_NAME_COLUMN,
    REALM_COLUMN,
)
STEP12_COLUMNS = (
    INDEX_COLUMN,
    YEAR_COLUMN,
    LATITUDE_COLUMN,
    LONGITUDE_COLUMN,
    *FEATURE_COLUMNS,
    LULC_COLUMN,
)
```

Replace the body of `Cleaner.clean()` after cache checks with:

```python
        step4_files = _select_year_files(STEP4_DIR, config.year)
        step9_files = _select_year_files(STEP9_DIR, config.year)
        step12_files = _select_year_files(STEP12_DIR, config.year)
        if not step4_files or not step9_files or not step12_files:
            logger.warning(
                "Missing requested yearly parquet files: step4=%s step9=%s step12=%s",
                len(step4_files),
                len(step9_files),
                len(step12_files),
            )
            self._cleaned_dataset = empty_output_frame()
            return self._cleaned_dataset.copy()

        step4 = _read_dataset(
            step4_files,
            columns=STEP4_COLUMNS,
            filter_expression=_dataset_filter(
                year=config.year,
                bounding_box=config.bounding_box,
                include_year=True,
                lifeform=config.lifeform,
            ),
        )
        logger.info("Step4 candidate records after lazy filters: %s", len(step4))
        uncertainty_values = pd.to_numeric(
            step4[COORDINATE_UNCERTAINTY_COLUMN],
            errors="coerce",
        )
        uncertainty_mask = uncertainty_values <= config.max_coordinate_uncertainty_in_meters
        dropped_uncertainty = int((~uncertainty_mask).sum())
        _log_drop(
            "coordinate uncertainty",
            dropped_uncertainty,
            len(step4),
        )
        step4 = step4.loc[uncertainty_mask].copy()
        step4 = _set_id_index(step4)

        step9 = _read_dataset(
            step9_files,
            columns=STEP9_COLUMNS,
            filter_expression=_dataset_filter(
                year=None,
                bounding_box=config.bounding_box,
                include_year=False,
            ),
        )
        logger.info("Step9 candidate records after lazy filters: %s", len(step9))
        step9 = _set_id_index(step9)

        step12 = _read_dataset(
            step12_files,
            columns=STEP12_COLUMNS,
            filter_expression=_dataset_filter(
                year=config.year,
                bounding_box=config.bounding_box,
                include_year=True,
            ),
        )
        logger.info("Step12 candidate records after lazy filters: %s", len(step12))
        step12 = _set_id_index(step12)

        joined = step4.merge(
            step9,
            how="inner",
            left_index=True,
            right_index=True,
            suffixes=("", "_step9"),
        )
        joined = joined.merge(
            step12,
            how="inner",
            left_index=True,
            right_index=True,
            suffixes=("", "_step12"),
        )
        joined = _drop_duplicate_join_columns(joined)
        _log_drop(
            "three-source inner join",
            len(step4) - len(joined),
            len(step4),
        )
        if joined.empty:
            logger.warning("No records remain after joining Step4, Step9, and Step12.")
            self._cleaned_dataset = empty_output_frame()
            return self._cleaned_dataset.copy()

        output = joined.loc[:, OUTPUT_COLUMNS].copy().sort_index()
        self._cleaned_dataset = output
        return self._cleaned_dataset.copy()
```

Add `_log_drop` before `Cleaner`:

```python
def _log_drop(stage: str, dropped_records: int, total_records: int) -> None:
    ratio = dropped_records / total_records * 100 if total_records else 0.0
    logger.info(
        "%s dropped %s records (%.2f%% of %s records).",
        stage,
        dropped_records,
        ratio,
        total_records,
    )
```

- [ ] **Step 4: Run the read/join test and verify it passes**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_clean2.py::test_clean_reads_three_sources_and_uses_step4_coordinates -q
```

Expected: PASS.

- [ ] **Step 5: Run all current data_clean2 tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_clean2.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit Task 2**

Run:

```bash
git add model0/data_clean2.py tests/test_data_clean2.py
git commit -m "feat: read and join data_clean2 sources"
```

Expected: commit succeeds.

## Task 3: Clean Rules, Missing File Behavior, And Minimum Records

**Files:**
- Modify: `model0/data_clean2.py`
- Modify: `tests/test_data_clean2.py`

- [ ] **Step 1: Add missing-file, LULC, uncertainty, and minimum-record tests**

Append to `tests/test_data_clean2.py`:

```python
def test_clean_missing_requested_source_file_returns_empty_and_warns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_parquet(paths["step4"] / "global_2023.parquet", [step4_row("a", year=2023)])
    write_parquet(paths["step9"] / "global_2023.parquet", [step9_row("a")])

    cleaner = data_clean2.Cleaner(target_level="species")
    with caplog.at_level("WARNING", logger=data_clean2.__name__):
        cleaned = cleaner.clean(year=(2023,), minimum_records=1)

    assert cleaned.empty
    assert cleaned.columns.tolist() == list(data_clean2.OUTPUT_COLUMNS)
    assert "Missing requested yearly parquet files" in caplog.text


def test_clean_applies_uncertainty_lulc_lifeform_and_minimum_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    step4_rows = [
        step4_row("tree-ok-1", species="Tree species", lifeform="tree", uncertainty="5"),
        step4_row("tree-ok-2", species="Tree species", lifeform="tree", uncertainty="5"),
        step4_row("tree-wrong-lulc", species="Tree species", lifeform="tree", uncertainty="5"),
        step4_row("herb-ok-1", species="Herb species", lifeform="herb", uncertainty="5"),
        step4_row("herb-ok-2", species="Herb species", lifeform="herb", uncertainty="5"),
        step4_row("shrub-ok-1", species="Shrub species", lifeform="shrub", uncertainty="5"),
        step4_row("missing-uncertainty", species="Tree species", lifeform="tree", uncertainty=None),
        step4_row("bad-uncertainty", species="Tree species", lifeform="tree", uncertainty="unknown"),
        step4_row("sparse-one", species="Sparse species", lifeform="tree", uncertainty="5"),
    ]
    step9_rows = [step9_row(row[data_clean2.INDEX_COLUMN]) for row in step4_rows]
    step12_rows = [
        step12_row("tree-ok-1", lulc=2, feature_value=1.0),
        step12_row("tree-ok-2", lulc=2, feature_value=2.0),
        step12_row("tree-wrong-lulc", lulc=11, feature_value=3.0),
        step12_row("herb-ok-1", lulc=11, feature_value=4.0),
        step12_row("herb-ok-2", lulc=11, feature_value=5.0),
        step12_row("shrub-ok-1", lulc=11, feature_value=6.0),
        step12_row("missing-uncertainty", lulc=2, feature_value=7.0),
        step12_row("bad-uncertainty", lulc=2, feature_value=8.0),
        step12_row("sparse-one", lulc=2, feature_value=9.0),
    ]
    write_complete_sources(
        paths,
        step4_rows=step4_rows,
        step9_rows=step9_rows,
        step12_rows=step12_rows,
    )

    cleaned = data_clean2.Cleaner(target_level="species").clean(
        year=(2024,),
        max_coordinate_uncertainty_in_meters=10,
        minimum_records=2,
    )

    assert cleaned.index.tolist() == ["herb-ok-1", "herb-ok-2", "tree-ok-1", "tree-ok-2"]
    assert cleaned[data_clean2.SPECIES_COLUMN].tolist() == [
        "Herb species",
        "Herb species",
        "Tree species",
        "Tree species",
    ]
    assert cleaned[data_clean2.FEATURE_COLUMNS[0]].tolist() == [4.0, 5.0, 1.0, 2.0]


def test_clean_lifeform_parameter_prefilters_step4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row("tree-a", species="Tree species", lifeform="tree"),
            step4_row("herb-a", species="Herb species", lifeform="herb"),
        ],
        step9_rows=[step9_row("tree-a"), step9_row("herb-a")],
        step12_rows=[step12_row("tree-a", lulc=2), step12_row("herb-a", lulc=11)],
    )

    cleaned = data_clean2.Cleaner(target_level="species").clean(
        year=(2024,),
        lifeform="herb",
        minimum_records=1,
    )

    assert cleaned.index.tolist() == ["herb-a"]
    assert cleaned[data_clean2.LIFEFORM_COLUMN].tolist() == ["herb"]
```

- [ ] **Step 2: Run the new cleaning rule tests and verify they fail**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_data_clean2.py::test_clean_missing_requested_source_file_returns_empty_and_warns \
  tests/test_data_clean2.py::test_clean_applies_uncertainty_lulc_lifeform_and_minimum_records \
  tests/test_data_clean2.py::test_clean_lifeform_parameter_prefilters_step4 \
  -q
```

Expected: at least the LULC/minimum-record test FAILS because those rules are not implemented yet.

- [ ] **Step 3: Implement LULC/lifeform and minimum-record helpers**

Add these helpers before `Cleaner` in `model0/data_clean2.py`:

```python
def _filter_lifeform_lulc(dataset: pd.DataFrame) -> pd.DataFrame:
    tree_mask = (dataset[LIFEFORM_COLUMN] == "tree") & (dataset[LULC_COLUMN] == 2)
    shrub_herb_mask = dataset[LIFEFORM_COLUMN].isin(("shrub", "herb")) & (
        dataset[LULC_COLUMN] == 11
    )
    filtered = dataset.loc[tree_mask | shrub_herb_mask].copy()
    _log_drop(
        "lifeform/LULC",
        len(dataset) - len(filtered),
        len(dataset),
    )
    return filtered


def _filter_minimum_records(
    dataset: pd.DataFrame,
    *,
    target_level: TargetLevel,
    minimum_records: int,
) -> pd.DataFrame:
    level_column = TARGET_LEVEL_COLUMNS[target_level]
    if dataset.empty:
        logger.warning(
            "minimum_records dropped 0 %s taxa and 0 records from an empty dataset.",
            target_level,
        )
        return dataset.copy()
    counts = dataset[level_column].value_counts(dropna=False)
    kept_taxa = counts.loc[counts >= minimum_records].index
    filtered = dataset.loc[dataset[level_column].isin(kept_taxa)].copy().sort_index()
    dropped_taxa = len(counts) - len(kept_taxa)
    dropped_records = len(dataset) - len(filtered)
    dropped_taxa_ratio = dropped_taxa / len(counts) * 100 if len(counts) else 0.0
    dropped_record_ratio = dropped_records / len(dataset) * 100 if len(dataset) else 0.0
    logger.info(
        "minimum_records dropped %s %s taxa (%.2f%% of %s taxa) and %s records "
        "(%.2f%% of %s records).",
        dropped_taxa,
        target_level,
        dropped_taxa_ratio,
        len(counts),
        dropped_records,
        dropped_record_ratio,
        len(dataset),
    )
    return filtered
```

In `Cleaner.clean()`, replace:

```python
        output = joined.loc[:, OUTPUT_COLUMNS].copy().sort_index()
        self._cleaned_dataset = output
        return self._cleaned_dataset.copy()
```

with:

```python
        joined = _filter_lifeform_lulc(joined)
        joined = _filter_minimum_records(
            joined,
            target_level=self.target_level,
            minimum_records=config.minimum_records,
        )
        if joined.empty:
            logger.warning("No records remain after data_clean2 cleaning rules.")
            self._cleaned_dataset = empty_output_frame()
            return self._cleaned_dataset.copy()

        output = joined.loc[:, OUTPUT_COLUMNS].copy().sort_index()
        self._cleaned_dataset = output
        return self._cleaned_dataset.copy()
```

- [ ] **Step 4: Run the cleaning rule tests and verify they pass**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_data_clean2.py::test_clean_missing_requested_source_file_returns_empty_and_warns \
  tests/test_data_clean2.py::test_clean_applies_uncertainty_lulc_lifeform_and_minimum_records \
  tests/test_data_clean2.py::test_clean_lifeform_parameter_prefilters_step4 \
  -q
```

Expected: PASS.

- [ ] **Step 5: Run all current data_clean2 tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_clean2.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit Task 3**

Run:

```bash
git add model0/data_clean2.py tests/test_data_clean2.py
git commit -m "feat: add data_clean2 clean rules"
```

Expected: commit succeeds.

## Task 4: Cache Reuse, Changed-Parameter Rejection, And Copy Semantics

**Files:**
- Modify: `model0/data_clean2.py`
- Modify: `tests/test_data_clean2.py`

- [ ] **Step 1: Add cache behavior tests**

Append to `tests/test_data_clean2.py`:

```python
def test_clean_reuses_cache_for_same_parameters_and_returns_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[step4_row("shared-a", species="Target species")],
        step9_rows=[step9_row("shared-a")],
        step12_rows=[step12_row("shared-a", lulc=2, feature_value=1.0)],
    )
    cleaner = data_clean2.Cleaner(target_level="species")

    first = cleaner.clean(year=(2024,), minimum_records=1)
    first.loc["shared-a", data_clean2.SPECIES_COLUMN] = "Mutated species"
    second = cleaner.clean(year=(2024,), minimum_records=1)

    assert second.loc["shared-a", data_clean2.SPECIES_COLUMN] == "Target species"


def test_clean_rejects_changed_parameters_after_cache_exists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[step4_row("shared-a", species="Target species")],
        step9_rows=[step9_row("shared-a")],
        step12_rows=[step12_row("shared-a", lulc=2)],
    )
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaner.clean(year=(2024,), minimum_records=1)

    with pytest.raises(RuntimeError, match="different parameters"):
        cleaner.clean(year=(2023,), minimum_records=1)
```

- [ ] **Step 2: Run cache tests**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_data_clean2.py::test_clean_reuses_cache_for_same_parameters_and_returns_copy \
  tests/test_data_clean2.py::test_clean_rejects_changed_parameters_after_cache_exists \
  -q
```

Expected: PASS if Task 1 cache logic already matches; if a test fails, fix `Cleaner.clean()` so it stores only internal frames and always returns `.copy()`.

- [ ] **Step 3: Commit Task 4 if code or tests changed**

Run:

```bash
git add model0/data_clean2.py tests/test_data_clean2.py
git commit -m "test: cover data_clean2 cache semantics"
```

Expected: commit succeeds when files changed. If no code changed and tests were already present from prior edits, run `git status --short` and do not create an empty commit.

## Task 5: Sparse Preconditions, No Positive Targets, And Full-Pool Return

**Files:**
- Modify: `model0/data_clean2.py`
- Modify: `tests/test_data_clean2.py`

- [ ] **Step 1: Add sparse precondition and full-pool tests**

Append to `tests/test_data_clean2.py`:

```python
def test_sparse_before_clean_raises_runtime_error() -> None:
    cleaner = data_clean2.Cleaner(target_level="species")

    with pytest.raises(RuntimeError, match="clean"):
        cleaner.sparse(target_taxon="Target species")


def test_sparse_no_positive_target_returns_empty_and_warns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[step4_row("background-a", species="Background species")],
        step9_rows=[step9_row("background-a")],
        step12_rows=[step12_row("background-a", lulc=2)],
    )
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaner.clean(year=(2024,), minimum_records=1)

    with caplog.at_level("WARNING", logger=data_clean2.__name__):
        sampled = cleaner.sparse(target_taxon="Missing species")

    assert sampled.empty
    assert sampled.columns.tolist() == list(data_clean2.OUTPUT_COLUMNS)
    assert "No positive target records" in caplog.text


def test_sparse_without_negative_sampling_returns_full_cleaned_pool_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row("target-a", species="Target species"),
            step4_row("background-a", species="Background species"),
        ],
        step9_rows=[step9_row("target-a"), step9_row("background-a")],
        step12_rows=[step12_row("target-a", lulc=2), step12_row("background-a", lulc=2)],
    )
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaned = cleaner.clean(year=(2024,), minimum_records=1)

    sampled = cleaner.sparse(target_taxon="Target species")
    sampled.loc["target-a", data_clean2.SPECIES_COLUMN] = "Mutated species"
    sampled_again = cleaner.sparse(target_taxon="Target species")

    assert sampled.index.tolist() == cleaned.index.tolist()
    assert sampled.columns.tolist() == list(data_clean2.OUTPUT_COLUMNS)
    assert data_clean2.LABEL_COLUMN not in sampled.columns
    assert sampled_again.loc["target-a", data_clean2.SPECIES_COLUMN] == "Target species"
```

- [ ] **Step 2: Run sparse precondition tests and verify they fail**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_data_clean2.py::test_sparse_before_clean_raises_runtime_error \
  tests/test_data_clean2.py::test_sparse_no_positive_target_returns_empty_and_warns \
  tests/test_data_clean2.py::test_sparse_without_negative_sampling_returns_full_cleaned_pool_copy \
  -q
```

Expected: the first test PASS, later tests FAIL because `sparse()` returns an empty scaffold frame.

- [ ] **Step 3: Implement label creation and full-pool sparse behavior**

Add these helpers before `Cleaner` in `model0/data_clean2.py`:

```python
def _create_label_view(
    dataset: pd.DataFrame,
    *,
    target_level: TargetLevel,
    target_taxa: tuple[str, ...],
) -> pd.DataFrame:
    level_column = TARGET_LEVEL_COLUMNS[target_level]
    output = dataset.copy()
    output.loc[:, LABEL_COLUMN] = BACKGROUND_LABEL
    target_mask = output[level_column].isin(target_taxa)
    output.loc[target_mask, LABEL_COLUMN] = output.loc[target_mask, level_column]
    return output


def _empty_like_output() -> pd.DataFrame:
    return empty_output_frame()
```

Replace `Cleaner.sparse()` with:

```python
    def sparse(
        self,
        *,
        target_taxon: str | list[str] | tuple[str, ...],
        negative_sample_ratio: int | None = None,
        negative_stratified_col: StratifiedColumn = SPECIES_COLUMN,
        exclude_target_genus: bool = False,
        random_state: int = 0,
    ) -> pd.DataFrame:
        target_taxa = _validate_target_taxon(target_taxon)
        if negative_sample_ratio is not None and negative_sample_ratio < 0:
            raise ValueError("negative_sample_ratio must be None or greater than or equal to 0")
        if negative_stratified_col not in ALLOWED_STRATIFIED_COLUMNS:
            raise ValueError("negative_stratified_col must be one of family, genus, species")
        if self._cleaned_dataset is None:
            raise RuntimeError("clean() must be called before sparse()")
        if self._cleaned_dataset.empty:
            logger.warning("sparse() received an empty cleaned dataset.")
            return empty_output_frame()

        working_columns = list(dict.fromkeys((
            FAMILY_COLUMN,
            GENUS_COLUMN,
            SPECIES_COLUMN,
            negative_stratified_col,
        )))
        working = self._cleaned_dataset.loc[:, working_columns].copy()
        labeled = _create_label_view(
            working,
            target_level=self.target_level,
            target_taxa=target_taxa,
        )
        target_mask = labeled[LABEL_COLUMN].isin(target_taxa)
        if not target_mask.any():
            logger.warning("No positive target records for target_taxon=%s.", target_taxa)
            return empty_output_frame()
        if negative_sample_ratio is None:
            return self._cleaned_dataset.copy()

        sampled_view = _sparse_by_stratified_target(
            labeled,
            label_col=LABEL_COLUMN,
            target_taxa=target_taxa,
            stratified_col=negative_stratified_col,
            negative_sample_ratio=negative_sample_ratio,
            exclude_target_genus=exclude_target_genus,
            random_state=random_state,
        )
        sampled = self._cleaned_dataset.loc[sampled_view.index, OUTPUT_COLUMNS].copy()
        _log_drop(
            "sparse downsampling",
            len(self._cleaned_dataset) - len(sampled),
            len(self._cleaned_dataset),
        )
        return sampled
```

Add a temporary `_sparse_by_stratified_target` below `_create_label_view`:

```python
def _sparse_by_stratified_target(
    dataset: pd.DataFrame,
    *,
    label_col: str,
    target_taxa: tuple[str, ...],
    stratified_col: str,
    negative_sample_ratio: int,
    exclude_target_genus: bool,
    random_state: int,
) -> pd.DataFrame:
    target_mask = dataset[label_col].isin(target_taxa)
    return dataset.loc[target_mask].copy()
```

- [ ] **Step 4: Run sparse precondition tests and verify they pass**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_data_clean2.py::test_sparse_before_clean_raises_runtime_error \
  tests/test_data_clean2.py::test_sparse_no_positive_target_returns_empty_and_warns \
  tests/test_data_clean2.py::test_sparse_without_negative_sampling_returns_full_cleaned_pool_copy \
  -q
```

Expected: PASS.

- [ ] **Step 5: Run all current data_clean2 tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_clean2.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit Task 5**

Run:

```bash
git add model0/data_clean2.py tests/test_data_clean2.py
git commit -m "feat: add data_clean2 sparse preconditions"
```

Expected: commit succeeds.

## Task 6: Sparse Downsampling, Same-Genus Preservation, And Lightweight View

**Files:**
- Modify: `model0/data_clean2.py`
- Modify: `tests/test_data_clean2.py`

- [ ] **Step 1: Add downsampling tests with a spy sampler**

Append to `tests/test_data_clean2.py`:

```python
def test_sparse_downsamples_with_lightweight_view_and_returns_full_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row("target-a", family="Fam", genus="Target genus", species="Target species"),
            step4_row("target-b", family="Fam", genus="Target genus", species="Target species"),
            step4_row("negative-a", family="Fam", genus="Other genus", species="Negative species A"),
            step4_row("negative-b", family="Fam", genus="Other genus", species="Negative species B"),
        ],
        step9_rows=[
            step9_row("target-a"),
            step9_row("target-b"),
            step9_row("negative-a"),
            step9_row("negative-b"),
        ],
        step12_rows=[
            step12_row("target-a", lulc=2, feature_value=1.0),
            step12_row("target-b", lulc=2, feature_value=2.0),
            step12_row("negative-a", lulc=2, feature_value=3.0),
            step12_row("negative-b", lulc=2, feature_value=4.0),
        ],
    )
    sampler_calls: list[dict[str, object]] = []

    class SpySampler:
        def __init__(self, dataset: pd.DataFrame, random_state: int = 0) -> None:
            self.dataset = dataset
            self.random_state = random_state

        def stratified_subsample(self, target_num: int, stratified_col: str) -> pd.DataFrame:
            sampler_calls.append(
                {
                    "columns": self.dataset.columns.tolist(),
                    "index": self.dataset.index.tolist(),
                    "random_state": self.random_state,
                    "target_num": target_num,
                    "stratified_col": stratified_col,
                }
            )
            return self.dataset.iloc[[0]].copy()

    monkeypatch.setattr(data_clean2, "Sampler", SpySampler)
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaner.clean(year=(2024,), minimum_records=1)

    sampled = cleaner.sparse(
        target_taxon="Target species",
        negative_sample_ratio=2,
        negative_stratified_col="species",
        random_state=99,
    )

    assert sampler_calls == [
        {
            "columns": [
                data_clean2.FAMILY_COLUMN,
                data_clean2.GENUS_COLUMN,
                data_clean2.SPECIES_COLUMN,
                data_clean2.LABEL_COLUMN,
            ],
            "index": ["negative-a", "negative-b"],
            "random_state": 99,
            "target_num": 4,
            "stratified_col": data_clean2.SPECIES_COLUMN,
        }
    ]
    assert sampled.index.tolist() == ["negative-a", "target-a", "target-b"]
    assert sampled.columns.tolist() == list(data_clean2.OUTPUT_COLUMNS)
    assert sampled[data_clean2.FEATURE_COLUMNS[0]].tolist() == [3.0, 1.0, 2.0]
    assert data_clean2.LABEL_COLUMN not in sampled.columns


def test_sparse_preserves_same_genus_background_when_requested(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = patch_input_dirs(monkeypatch, tmp_path)
    write_complete_sources(
        paths,
        step4_rows=[
            step4_row("target-a", genus="Target genus", species="Target species"),
            step4_row("same-genus-a", genus="Target genus", species="Related species"),
            step4_row("other-genus-a", genus="Other genus", species="Other species"),
        ],
        step9_rows=[step9_row("target-a"), step9_row("same-genus-a"), step9_row("other-genus-a")],
        step12_rows=[
            step12_row("target-a", lulc=2),
            step12_row("same-genus-a", lulc=2),
            step12_row("other-genus-a", lulc=2),
        ],
    )
    sampler_candidate_indexes: list[list[str]] = []

    class SpySampler:
        def __init__(self, dataset: pd.DataFrame, random_state: int = 0) -> None:
            self.dataset = dataset

        def stratified_subsample(self, target_num: int, stratified_col: str) -> pd.DataFrame:
            sampler_candidate_indexes.append(self.dataset.index.tolist())
            return self.dataset.iloc[0:0].copy()

    monkeypatch.setattr(data_clean2, "Sampler", SpySampler)
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaner.clean(year=(2024,), minimum_records=1)

    sampled = cleaner.sparse(
        target_taxon="Target species",
        negative_sample_ratio=1,
        exclude_target_genus=True,
    )

    assert sampler_candidate_indexes == [["other-genus-a"]]
    assert sampled.index.tolist() == ["same-genus-a", "target-a"]
```

- [ ] **Step 2: Run downsampling tests and verify they fail**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_data_clean2.py::test_sparse_downsamples_with_lightweight_view_and_returns_full_rows \
  tests/test_data_clean2.py::test_sparse_preserves_same_genus_background_when_requested \
  -q
```

Expected: FAIL because `_sparse_by_stratified_target()` only returns target rows.

- [ ] **Step 3: Implement real stratified sparse sampling**

Replace `_sparse_by_stratified_target()` in `model0/data_clean2.py` with:

```python
def _sparse_by_stratified_target(
    dataset: pd.DataFrame,
    *,
    label_col: str,
    target_taxa: tuple[str, ...],
    stratified_col: str,
    negative_sample_ratio: int,
    exclude_target_genus: bool,
    random_state: int,
) -> pd.DataFrame:
    target_mask = dataset[label_col].isin(target_taxa)
    target_records = dataset.loc[target_mask]
    negative_records = dataset.loc[~target_mask]
    sample_target = len(target_records) * negative_sample_ratio

    preserved_negatives = negative_records.iloc[0:0].copy()
    sampling_candidates = negative_records
    if exclude_target_genus:
        target_genera = pd.Index(target_records[GENUS_COLUMN].dropna().unique())
        same_genus_mask = negative_records[GENUS_COLUMN].isin(target_genera)
        preserved_negatives = negative_records.loc[same_genus_mask]
        sampling_candidates = negative_records.loc[~same_genus_mask]

    sampled_negatives = Sampler(
        dataset=sampling_candidates,
        random_state=random_state,
    ).stratified_subsample(
        target_num=sample_target,
        stratified_col=stratified_col,
    )
    return (
        pd.concat([target_records, preserved_negatives, sampled_negatives])
        .sort_index()
        .copy()
    )
```

- [ ] **Step 4: Run downsampling tests and verify they pass**

Run:

```bash
conda run -n mapping2 pytest \
  tests/test_data_clean2.py::test_sparse_downsamples_with_lightweight_view_and_returns_full_rows \
  tests/test_data_clean2.py::test_sparse_preserves_same_genus_background_when_requested \
  -q
```

Expected: PASS.

- [ ] **Step 5: Run all data_clean2 tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_clean2.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit Task 6**

Run:

```bash
git add model0/data_clean2.py tests/test_data_clean2.py
git commit -m "feat: add data_clean2 sparse sampling"
```

Expected: commit succeeds.

## Task 7: Final Verification, Ruff, And Python Review

**Files:**
- Review: `model0/data_clean2.py`
- Review: `tests/test_data_clean2.py`

- [ ] **Step 1: Run focused tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_clean2.py -q
```

Expected: PASS.

- [ ] **Step 2: Run existing data_clean tests to guard legacy module behavior**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_clean.py -q
```

Expected: PASS. If this fails, inspect whether the new module accidentally changed shared state or imports; the expected implementation should not touch legacy files.

- [ ] **Step 3: Run Ruff**

Run:

```bash
conda run -n mapping2 ruff check model0/data_clean2.py tests/test_data_clean2.py
```

Expected: PASS.

- [ ] **Step 4: Run Python compile check**

Run:

```bash
conda run -n mapping2 python -m py_compile model0/data_clean2.py tests/test_data_clean2.py
```

Expected: PASS with no output.

- [ ] **Step 5: Perform Python completion review**

Review `model0/data_clean2.py` and `tests/test_data_clean2.py` against the Python skill checklist:

- public API is `Cleaner`, not `data_clean()`;
- no edits to `model0/data_clean.py`, `model0/main.py`, or `model0/data_loader.py`;
- `clean()` returns copies and protects the cache;
- `sparse()` uses only taxonomy columns plus `label` in the working view;
- output columns match `OUTPUT_COLUMNS`;
- all tests and checks use `conda run -n mapping2`.

- [ ] **Step 6: Commit final verification cleanup if files changed**

Run when review edits were made:

```bash
git add model0/data_clean2.py tests/test_data_clean2.py
git commit -m "chore: finalize data_clean2 cleaner"
```

Expected: commit succeeds. If no files changed during review, do not create an empty commit.

## Self-Review

Spec coverage:

- Independent module and no legacy pipeline compatibility: Task 1 and Task 7.
- Module-level Step4/Step9/Step12 constants: Task 1.
- Filename/year/bbox filtering and missing source warning: Task 2 and Task 3.
- Step4 authoritative coordinates and output column sources: Task 2.
- Coordinate uncertainty, LULC/lifeform, and minimum-record cleaning: Task 3.
- Cache copy semantics and changed-parameter rejection: Task 4.
- `sparse()` preconditions, no positive target handling, and `None` ratio behavior: Task 5.
- `negative_stratified_col` restriction and lightweight sparse view: Task 1 and Task 6.
- Downsampling and `exclude_target_genus`: Task 6.
- Required verification commands: Task 7.

Open-item scan:

- The plan contains no open-ended sections and no deferred implementation notes.

Type consistency:

- Public signatures match the spec: `Cleaner(target_level="species")`, `clean(year=(2024,), minimum_records=1)`, and `sparse(target_taxon="Target species")`.
- Column constants use the same names across test and implementation snippets.
- `CleanConfig` stores normalized immutable values so repeated `clean()` calls can compare parameters directly.
