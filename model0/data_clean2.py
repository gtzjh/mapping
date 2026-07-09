"""model0 second-generation data cleaning API scaffold.

This module defines the public ``Cleaner`` interface, shared constants, output
schema, and argument validation for the future data-cleaning implementation.
The current implementation intentionally returns empty frames after validation
so downstream API work can be developed against a stable contract.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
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
    ECO_NAME_COLUMN,
    BIOME_NAME_COLUMN,
    REALM_COLUMN,
    *FEATURE_COLUMNS,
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
PARQUET_FILE_PATTERN = "*.parquet"


BoundingBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class CleanConfig:
    """Immutable normalized configuration for one ``Cleaner.clean`` run."""

    target_level: TargetLevel
    minimum_records: int
    max_coordinate_uncertainty_in_meters: float | None
    bbox: BoundingBox | None


def empty_output_frame() -> pd.DataFrame:
    """Return an empty cleaned dataset with the public output schema."""

    return pd.DataFrame(columns=list(OUTPUT_COLUMNS)).set_index(
        pd.Index([], name=INDEX_COLUMN)
    )


def _normalize_target_level(target_level: str) -> TargetLevel:
    if target_level not in TARGET_LEVEL_COLUMNS:
        allowed = ", ".join(TARGET_LEVEL_COLUMNS)
        msg = f"target_level must be one of: {allowed}"
        raise ValueError(msg)
    return target_level  # type: ignore[return-value]


def _validate_minimum_records(minimum_records: int) -> int:
    if minimum_records < 1:
        msg = "minimum_records must be >= 1"
        raise ValueError(msg)
    return minimum_records


def _validate_coordinate_uncertainty(value: float | None) -> float | None:
    if value is not None and value < 0:
        msg = "max_coordinate_uncertainty_in_meters must be >= 0"
        raise ValueError(msg)
    return value


def _normalize_bbox(bbox: BoundingBox | None) -> BoundingBox | None:
    if bbox is None:
        return None

    lat_min, lon_min, lat_max, lon_max = bbox
    if not -90 <= lat_min <= 90 or not -90 <= lat_max <= 90:
        msg = "bbox latitude values must be between -90 and 90"
        raise ValueError(msg)
    if not -180 <= lon_min <= 180 or not -180 <= lon_max <= 180:
        msg = "bbox longitude values must be between -180 and 180"
        raise ValueError(msg)
    if lat_min > lat_max:
        msg = "bbox latitude min must be <= max"
        raise ValueError(msg)
    if lon_min > lon_max:
        msg = "bbox longitude min must be <= max"
        raise ValueError(msg)

    return (float(lat_min), float(lon_min), float(lat_max), float(lon_max))


def _build_clean_config(
    *,
    target_level: TargetLevel,
    minimum_records: int,
    max_coordinate_uncertainty_in_meters: float | None,
    bbox: BoundingBox | None,
) -> CleanConfig:
    return CleanConfig(
        target_level=target_level,
        minimum_records=_validate_minimum_records(minimum_records),
        max_coordinate_uncertainty_in_meters=_validate_coordinate_uncertainty(
            max_coordinate_uncertainty_in_meters
        ),
        bbox=_normalize_bbox(bbox),
    )


def _validate_target_taxon(target_taxon: str) -> str:
    if not target_taxon:
        msg = "target_taxon must be non-empty"
        raise ValueError(msg)
    return target_taxon


def _validate_negative_sample_ratio(value: float | None) -> float | None:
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
        minimum_records: int = 1,
        max_coordinate_uncertainty_in_meters: float | None = None,
        bbox: BoundingBox | None = None,
    ) -> pd.DataFrame:
        """Validate global cleaning parameters and return the cleaned dataset."""

        config = _build_clean_config(
            target_level=self.target_level,
            minimum_records=minimum_records,
            max_coordinate_uncertainty_in_meters=max_coordinate_uncertainty_in_meters,
            bbox=bbox,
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
        target_taxon: str = "",
        negative_sample_ratio: float | None = None,
        negative_stratified_col: StratifiedColumn = SPECIES_COLUMN,
    ) -> pd.DataFrame:
        """Validate sparse sampling parameters and return a sampled dataset."""

        _validate_target_taxon(target_taxon)
        _validate_negative_sample_ratio(negative_sample_ratio)
        _validate_stratified_column(negative_stratified_col)

        if self._cleaned_dataset is None:
            msg = "clean() must be called before sparse()"
            raise RuntimeError(msg)

        return empty_output_frame()
