"""model0 second-generation data cleaning API scaffold.

This module defines the public ``Cleaner`` interface, shared constants, output
schema, and argument validation for the future data-cleaning implementation.
The current implementation intentionally returns empty frames after validation
so downstream API work can be developed against a stable contract.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from numbers import Real
from pathlib import Path
from typing import Literal

import pandas as pd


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

TARGET_LEVEL_COLUMNS: dict[TargetLevel, str] = {
    "species": SPECIES_COLUMN,
    "genus": GENUS_COLUMN,
    "family": FAMILY_COLUMN,
}
ALLOWED_STRATIFIED_COLUMNS: tuple[StratifiedColumn, ...] = (
    FAMILY_COLUMN,
    GENUS_COLUMN,
    SPECIES_COLUMN,
)
PARQUET_FILE_PATTERN = "global_*.parquet"


BoundingBox = dict[str, float | None]
NormalizedBoundingBox = tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class CleanConfig:
    """Immutable normalized configuration for one ``Cleaner.clean`` run."""

    year: tuple[int, ...] | None
    bounding_box: NormalizedBoundingBox | None
    lifeform: str | None
    max_coordinate_uncertainty_in_meters: float
    minimum_records: int


def empty_output_frame() -> pd.DataFrame:
    """Return an empty cleaned dataset with the public output schema."""

    return pd.DataFrame(
        columns=list(OUTPUT_COLUMNS),
        index=pd.Index([], name=INDEX_COLUMN, dtype="object"),
    )


def _normalize_target_level(target_level: str) -> TargetLevel:
    if target_level not in TARGET_LEVEL_COLUMNS:
        allowed = ", ".join(TARGET_LEVEL_COLUMNS)
        msg = f"target_level must be one of: {allowed}"
        raise ValueError(msg)
    return target_level  # type: ignore[return-value]


def _validate_minimum_records(minimum_records: int) -> int:
    if isinstance(minimum_records, bool) or not isinstance(minimum_records, int):
        msg = "minimum_records must be an integer >= 1"
        raise ValueError(msg)
    if minimum_records < 1:
        msg = "minimum_records must be >= 1"
        raise ValueError(msg)
    return minimum_records


def _normalize_year(year: list[int] | tuple[int, ...] | None) -> tuple[int, ...] | None:
    if year is None:
        return None
    if not isinstance(year, (list, tuple)):
        msg = "year must be None or a list/tuple of integers"
        raise ValueError(msg)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in year):
        msg = "year values must be integers"
        raise ValueError(msg)
    return tuple(year)


def _validate_coordinate_uncertainty(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        msg = "max_coordinate_uncertainty_in_meters must be finite numeric >= 0"
        raise ValueError(msg)
    numeric_value = float(value)
    if not math.isfinite(numeric_value) or numeric_value < 0:
        msg = "max_coordinate_uncertainty_in_meters must be finite numeric >= 0"
        raise ValueError(msg)
    return numeric_value


def _normalize_bounding_box(
    bounding_box: BoundingBox | None,
) -> NormalizedBoundingBox | None:
    if bounding_box is None:
        return None

    allowed_keys = {"lat_min", "lat_max", "lon_min", "lon_max"}
    unsupported_keys = set(bounding_box) - allowed_keys
    if unsupported_keys:
        keys = ", ".join(sorted(unsupported_keys))
        msg = f"bounding_box contains unsupported keys: {keys}"
        raise ValueError(msg)

    normalized: dict[str, float] = {}
    for key, value in bounding_box.items():
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, Real):
            msg = "bounding_box values must be numeric"
            raise ValueError(msg)

        numeric_value = float(value)
        if key.startswith("lat") and not -90 <= numeric_value <= 90:
            msg = "bounding_box latitude values must be between -90 and 90"
            raise ValueError(msg)
        if key.startswith("lon") and not -180 <= numeric_value <= 180:
            msg = "bounding_box longitude values must be between -180 and 180"
            raise ValueError(msg)

        normalized[key] = numeric_value

    if (
        "lat_min" in normalized
        and "lat_max" in normalized
        and normalized["lat_min"] > normalized["lat_max"]
    ):
        msg = "bounding_box latitude min must be <= max"
        raise ValueError(msg)
    if (
        "lon_min" in normalized
        and "lon_max" in normalized
        and normalized["lon_min"] > normalized["lon_max"]
    ):
        msg = "bounding_box longitude min must be <= max"
        raise ValueError(msg)

    return tuple(sorted(normalized.items()))


def _build_clean_config(
    *,
    year: list[int] | tuple[int, ...] | None,
    bounding_box: BoundingBox | None,
    lifeform: str | None,
    minimum_records: int,
    max_coordinate_uncertainty_in_meters: float,
) -> CleanConfig:
    return CleanConfig(
        year=_normalize_year(year),
        bounding_box=_normalize_bounding_box(bounding_box),
        lifeform=lifeform,
        minimum_records=_validate_minimum_records(minimum_records),
        max_coordinate_uncertainty_in_meters=_validate_coordinate_uncertainty(
            max_coordinate_uncertainty_in_meters
        ),
    )


def _validate_target_taxon(
    target_taxon: str | list[str] | tuple[str, ...],
) -> tuple[str, ...]:
    if isinstance(target_taxon, str):
        normalized_taxon = target_taxon.strip()
        if not normalized_taxon:
            msg = "target_taxon must be non-empty"
            raise ValueError(msg)
        return (normalized_taxon,)

    if not target_taxon:
        msg = "target_taxon must be non-empty"
        raise ValueError(msg)

    normalized_taxa: list[str] = []
    for taxon in target_taxon:
        if not isinstance(taxon, str):
            msg = "target_taxon entries must be non-empty strings"
            raise ValueError(msg)
        normalized_taxon = taxon.strip()
        if not normalized_taxon:
            msg = "target_taxon entries must be non-empty strings"
            raise ValueError(msg)
        normalized_taxa.append(normalized_taxon)

    return tuple(normalized_taxa)


def _validate_negative_sample_ratio(value: int | None) -> int | None:
    if isinstance(value, bool) or (value is not None and not isinstance(value, int)):
        msg = "negative_sample_ratio must be None or an integer >= 0"
        raise ValueError(msg)
    if value is not None and value < 0:
        msg = "negative_sample_ratio must be None or >= 0"
        raise ValueError(msg)
    return value


def _validate_stratified_column(value: str) -> StratifiedColumn:
    if value not in ALLOWED_STRATIFIED_COLUMNS:
        allowed = ", ".join(ALLOWED_STRATIFIED_COLUMNS)
        msg = f"negative_stratified_col must be one of: {allowed}"
        raise ValueError(msg)
    return value  # type: ignore[return-value]


class Cleaner:
    """Validate and cache a clean dataset for a configured target level."""

    def __init__(self, *, target_level: TargetLevel) -> None:
        self.target_level = _normalize_target_level(target_level)
        self._clean_config: CleanConfig | None = None
        self._cleaned_dataset: pd.DataFrame | None = None

    def clean(
        self,
        *,
        year: list[int] | tuple[int, ...] | None = None,
        bounding_box: BoundingBox | None = None,
        lifeform: str | None = None,
        max_coordinate_uncertainty_in_meters: float = 10,
        minimum_records: int = 10,
    ) -> pd.DataFrame:
        """Validate global cleaning parameters and return the cleaned dataset."""

        config = _build_clean_config(
            year=year,
            bounding_box=bounding_box,
            lifeform=lifeform,
            minimum_records=minimum_records,
            max_coordinate_uncertainty_in_meters=max_coordinate_uncertainty_in_meters,
        )

        if self._clean_config == config and self._cleaned_dataset is not None:
            return self._cleaned_dataset.copy()
        if self._clean_config is not None:
            msg = "clean() has already been called with a different config"
            raise RuntimeError(msg)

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
        """Validate sparse sampling parameters and return a sampled dataset."""

        _validate_target_taxon(target_taxon)
        _validate_negative_sample_ratio(negative_sample_ratio)
        _validate_stratified_column(negative_stratified_col)
        _ = exclude_target_genus, random_state

        if self._cleaned_dataset is None:
            msg = "clean() must be called before sparse()"
            raise RuntimeError(msg)

        return empty_output_frame()
