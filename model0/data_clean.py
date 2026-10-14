"""model0 second-generation data cleaning API.

This module defines the public ``Cleaner`` interface, shared constants, output
schema, argument validation, parquet discovery, source filtering, and the
Step4/Step9/Step12 id join used by the current cleaning implementation.
"""

from __future__ import annotations

import logging
import math
from numbers import Real
from pathlib import Path
from typing import Literal

import pandas as pd
import pyarrow.dataset as ds

from utils.sampler import Sampler


logger = logging.getLogger(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler()],
    )


TargetLevel = Literal["species", "genus", "family"]
StratifiedColumn = Literal["family", "genus", "species"]
Lifeform = Literal["tree", "shrub", "herb"]
LifeformFilter = str | list[Lifeform] | tuple[Lifeform, ...] | None
ExcludedTaxa = list[str] | tuple[str, ...] | None
NegativeSampleRatio = int

# STEP4_DIR = Path("sync/step4_clean")
STEP4_DIR = Path("sync/step8_spThin")  # 使用稀疏化之后的数据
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
COORDINATE_UNCERTAINTY_COLUMN = "coordinateUncertaintyInMeters"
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
    ECO_NAME_COLUMN,
    BIOME_NAME_COLUMN,
    REALM_COLUMN,
)
STEP12_COLUMNS = (
    INDEX_COLUMN,
    *FEATURE_COLUMNS,
    LULC_COLUMN,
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
SAMPLE_LIFEFORMS: tuple[Lifeform, ...] = ("tree", "shrub", "herb")
PARQUET_FILE_PATTERN = "global_*.parquet"


BoundingBox = dict[str, float | None]
NormalizedBoundingBox = tuple[tuple[str, float], ...]


NormalizedCleanConfig = tuple[
    tuple[int, ...] | None,
    NormalizedBoundingBox | None,
    str | tuple[Lifeform, ...] | None,
    tuple[str, ...] | None,
    float,
    int,
    bool,
]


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


def _normalize_lifeform(lifeform: LifeformFilter) -> str | tuple[Lifeform, ...] | None:
    """Validate and deduplicate the requested lifeform filter."""

    if lifeform is None:
        return None
    if isinstance(lifeform, str):
        if lifeform not in SAMPLE_LIFEFORMS:
            msg = "lifeform must be one of: tree, shrub, herb"
            raise ValueError(msg)
        return lifeform
    if not isinstance(lifeform, (list, tuple)):
        msg = "lifeform must be a string or a list/tuple of lifeforms"
        raise ValueError(msg)

    normalized: list[Lifeform] = []
    for value in lifeform:
        if value not in SAMPLE_LIFEFORMS or not isinstance(value, str):
            msg = "lifeform entries must be one of: tree, shrub, herb"
            raise ValueError(msg)
        if value not in normalized:
            normalized.append(value)
    return tuple(normalized) or None


def _normalize_exclude_taxa(exclude_taxa: ExcludedTaxa) -> tuple[str, ...] | None:
    """Validate and deduplicate taxa excluded at the configured target level."""

    if exclude_taxa is None:
        return None
    if not isinstance(exclude_taxa, (list, tuple)):
        msg = "exclude_taxa must be a list or tuple of non-empty strings"
        raise ValueError(msg)

    normalized_taxa: list[str] = []
    for taxon in exclude_taxa:
        if not isinstance(taxon, str) or not (normalized_taxon := taxon.strip()):
            msg = "exclude_taxa entries must be non-empty strings"
            raise ValueError(msg)
        if normalized_taxon not in normalized_taxa:
            normalized_taxa.append(normalized_taxon)
    return tuple(normalized_taxa) or None


def _normalize_clean_config(
    *,
    year: list[int] | tuple[int, ...] | None,
    bounding_box: BoundingBox | None,
    lifeform: LifeformFilter,
    exclude_taxa: ExcludedTaxa,
    minimum_records: int,
    max_coordinate_uncertainty_in_meters: float,
    strict_lifeform_filter: bool,
) -> NormalizedCleanConfig:
    """Validate and normalize parameters used to identify a clean run."""

    if year is not None and not isinstance(year, (list, tuple)):
        msg = "year must be None or a list/tuple of integers"
        raise ValueError(msg)
    if year is not None and any(
        isinstance(value, bool) or not isinstance(value, int) for value in year
    ):
        msg = "year values must be integers"
        raise ValueError(msg)
    normalized_year = None if year is None else tuple(year)
    normalized_lifeform = _normalize_lifeform(lifeform)
    normalized_exclude_taxa = _normalize_exclude_taxa(exclude_taxa)

    bounds = {} if bounding_box is None else bounding_box
    allowed_keys = {"lat_min", "lat_max", "lon_min", "lon_max"}
    unsupported_keys = set(bounds) - allowed_keys
    if unsupported_keys:
        keys = ", ".join(sorted(unsupported_keys))
        msg = f"bounding_box contains unsupported keys: {keys}"
        raise ValueError(msg)

    normalized_bounds: dict[str, float] = {}
    for key, value in bounds.items():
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
        normalized_bounds[key] = numeric_value

    for prefix, label in (("lat", "latitude"), ("lon", "longitude")):
        lower_key = f"{prefix}_min"
        upper_key = f"{prefix}_max"
        if normalized_bounds.get(lower_key, -math.inf) > normalized_bounds.get(
            upper_key, math.inf
        ):
            msg = f"bounding_box {label} min must be <= max"
            raise ValueError(msg)

    normalized_bounding_box = (
        None if bounding_box is None else tuple(sorted(normalized_bounds.items()))
    )

    if isinstance(max_coordinate_uncertainty_in_meters, bool) or not isinstance(
        max_coordinate_uncertainty_in_meters, Real
    ):
        msg = "max_coordinate_uncertainty_in_meters must be finite numeric >= 0"
        raise ValueError(msg)
    normalized_uncertainty = float(max_coordinate_uncertainty_in_meters)
    if not math.isfinite(normalized_uncertainty) or normalized_uncertainty < 0:
        msg = "max_coordinate_uncertainty_in_meters must be finite numeric >= 0"
        raise ValueError(msg)

    if isinstance(minimum_records, bool) or not isinstance(minimum_records, int):
        msg = "minimum_records must be an integer >= 1"
        raise ValueError(msg)
    if minimum_records < 1:
        msg = "minimum_records must be >= 1"
        raise ValueError(msg)
    if not isinstance(strict_lifeform_filter, bool):
        msg = "strict_lifeform_filter must be a boolean"
        raise ValueError(msg)

    return (
        normalized_year,
        normalized_bounding_box,
        normalized_lifeform,
        normalized_exclude_taxa,
        normalized_uncertainty,
        minimum_records,
        strict_lifeform_filter,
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


def _validate_negative_sample_ratio(
    value: int | None,
) -> NegativeSampleRatio | None:
    if value is None:
        return None

    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        msg = "negative_sample_ratio must be a positive integer or None"
        raise ValueError(msg)

    return value


def _validate_stratified_column(value: str) -> StratifiedColumn:
    if value not in ALLOWED_STRATIFIED_COLUMNS:
        allowed = ", ".join(ALLOWED_STRATIFIED_COLUMNS)
        msg = f"negative_stratified_col must be one of: {allowed}"
        raise ValueError(msg)
    return value  # type: ignore[return-value]


def _select_year_files(directory: Path, year: tuple[int, ...] | None) -> list[Path]:
    path = Path(directory)
    if not path.is_dir():
        return []

    files = sorted(path.glob(PARQUET_FILE_PATTERN))
    if year is None:
        return files

    year_suffixes = tuple(f"_{value}" for value in year)
    return [file for file in files if file.stem.endswith(year_suffixes)]


def _missing_requested_years(
    files: list[Path],
    year: tuple[int, ...] | None,
) -> tuple[int, ...]:
    if year is None:
        return ()

    selected_years = {
        int(file.stem.rsplit("_", maxsplit=1)[-1])
        for file in files
        if file.stem.rsplit("_", maxsplit=1)[-1].isdigit()
    }
    return tuple(value for value in year if value not in selected_years)


def _combine_expressions(expressions: list[ds.Expression]) -> ds.Expression | None:
    if not expressions:
        return None

    combined = expressions[0]
    for expression in expressions[1:]:
        combined &= expression
    return combined


def _dataset_filter(
    *,
    year: tuple[int, ...] | None,
    bounding_box: NormalizedBoundingBox | None,
    include_year: bool,
    lifeform: str | tuple[Lifeform, ...] | None = None,
) -> ds.Expression | None:
    filters: list[ds.Expression] = []
    if include_year and year is not None:
        filters.append(ds.field(YEAR_COLUMN).isin(list(year)))

    if bounding_box is not None:
        bbox = dict(bounding_box)
        if "lat_min" in bbox:
            filters.append(ds.field(LATITUDE_COLUMN) >= bbox["lat_min"])
        if "lat_max" in bbox:
            filters.append(ds.field(LATITUDE_COLUMN) <= bbox["lat_max"])
        if "lon_min" in bbox:
            filters.append(ds.field(LONGITUDE_COLUMN) >= bbox["lon_min"])
        if "lon_max" in bbox:
            filters.append(ds.field(LONGITUDE_COLUMN) <= bbox["lon_max"])

    if lifeform is not None:
        if isinstance(lifeform, tuple):
            filters.append(ds.field(LIFEFORM_COLUMN).isin(list(lifeform)))
        else:
            filters.append(ds.field(LIFEFORM_COLUMN) == lifeform)

    return _combine_expressions(filters)


def _read_dataset(
    files: list[Path],
    columns: tuple[str, ...],
    filter_expression: ds.Expression | None,
) -> pd.DataFrame:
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


def _log_drop(stage: str, dropped_records: int, total_records: int) -> None:
    percentage = dropped_records / total_records * 100 if total_records else 0.0
    logger.info(
        "%s dropped %s records (%.2f%% of %s records).",
        stage,
        dropped_records,
        percentage,
        total_records,
    )


def _filter_excluded_taxa(
    dataset: pd.DataFrame,
    *,
    target_level: TargetLevel,
    exclude_taxa: tuple[str, ...] | None,
) -> pd.DataFrame:
    """Remove excluded target-level taxa and log individual and total losses."""

    if exclude_taxa is None:
        return dataset

    target_column = TARGET_LEVEL_COLUMNS[target_level]
    total_records = len(dataset)
    for taxon in exclude_taxa:
        dropped_records = int(dataset[target_column].eq(taxon).sum())
        percentage = dropped_records / total_records * 100 if total_records else 0.0
        logger.info(
            "exclude_taxa %s=%r dropped %s records (%.2f%% of %s total records).",
            target_column,
            taxon,
            dropped_records,
            percentage,
            total_records,
        )

    keep_mask = ~dataset[target_column].isin(exclude_taxa)
    total_dropped_records = int((~keep_mask).sum())
    total_percentage = (
        total_dropped_records / total_records * 100 if total_records else 0.0
    )
    logger.info(
        "exclude_taxa total dropped %s records (%.2f%% of %s total records).",
        total_dropped_records,
        total_percentage,
        total_records,
    )
    return dataset.loc[keep_mask].copy()


def _filter_lulc_classes(
    dataset: pd.DataFrame,
    *,
    strict_lifeform_filter: bool,
) -> pd.DataFrame:
    """Keep S2TSLULC Tree and Rangeland records, optionally by lifeform.

    S2TSLULC defines LULC class 2 as Tree and class 11 as Rangeland:
    https://gee-community-catalog.org/projects/S2TSLULC/
    """

    if dataset.empty:
        logger.info("LULC class filter received an empty dataset.")
        return dataset.copy()

    # Retain S2TSLULC class 2 (Tree) and class 11 (Rangeland).
    keep_mask = dataset[LULC_COLUMN].isin({2, 11})
    _log_drop("LULC classes", int((~keep_mask).sum()), len(dataset))
    filtered_dataset = dataset.loc[keep_mask].copy()

    if not strict_lifeform_filter:
        return filtered_dataset

    strict_keep_mask = (
        (filtered_dataset[LIFEFORM_COLUMN] == "tree")
        & (filtered_dataset[LULC_COLUMN] == 2)
    ) | (
        filtered_dataset[LIFEFORM_COLUMN].isin({"shrub", "herb"})
        & (filtered_dataset[LULC_COLUMN] == 11)
    )
    _log_drop(
        "strict lifeform/LULC",
        int((~strict_keep_mask).sum()),
        len(filtered_dataset),
    )
    return filtered_dataset.loc[strict_keep_mask].copy()


def _filter_minimum_records(
    dataset: pd.DataFrame,
    *,
    target_level: TargetLevel,
    minimum_records: int,
) -> pd.DataFrame:
    """Keep taxa at the target level with at least ``minimum_records`` rows."""

    if dataset.empty:
        logger.info("minimum records filter received an empty dataset.")
        return dataset.copy()

    target_column = TARGET_LEVEL_COLUMNS[target_level]
    taxon_counts = dataset[target_column].value_counts(dropna=False).sort_index()
    kept_taxa = taxon_counts[taxon_counts >= minimum_records].index
    keep_mask = dataset[target_column].isin(kept_taxa)
    dropped_records = int((~keep_mask).sum())
    dropped_taxa = int((taxon_counts < minimum_records).sum())
    record_percentage = dropped_records / len(dataset) * 100 if len(dataset) else 0.0
    taxon_percentage = (
        dropped_taxa / len(taxon_counts) * 100 if len(taxon_counts) else 0.0
    )
    logger.info(
        "minimum records for %s dropped %s taxa and %s records "
        "(%.2f%% of %s taxa, %.2f%% of %s records).",
        target_level,
        dropped_taxa,
        dropped_records,
        taxon_percentage,
        len(taxon_counts),
        record_percentage,
        len(dataset),
    )
    return dataset.loc[keep_mask].copy()


def _sparse_by_stratified_target(
    dataset: pd.DataFrame,
    *,
    target_level: TargetLevel,
    target_taxa: tuple[str, ...],
    negative_sample_ratio: NegativeSampleRatio,
    negative_stratified_col: StratifiedColumn,
    exclude_target_genus: bool,
    random_state: int,
) -> pd.DataFrame:
    """Return target records plus stratified background samples."""

    target_column = TARGET_LEVEL_COLUMNS[target_level]
    target_mask = dataset[target_column].isin(target_taxa)
    target_records = dataset.loc[target_mask]
    negative_records = dataset.loc[~target_mask]

    preserved_negatives = negative_records.iloc[0:0]
    sampling_candidates = negative_records
    if exclude_target_genus:
        target_genera = target_records[GENUS_COLUMN].dropna().unique()
        same_genus_mask = negative_records[GENUS_COLUMN].isin(target_genera)
        preserved_negatives = negative_records.loc[same_genus_mask]
        sampling_candidates = negative_records.loc[~same_genus_mask]

    sampled_parts: list[pd.DataFrame] = []
    for lifeform in SAMPLE_LIFEFORMS:
        positive_count = int((target_records[LIFEFORM_COLUMN] == lifeform).sum())
        lifeform_candidates = sampling_candidates.loc[
            sampling_candidates[LIFEFORM_COLUMN] == lifeform
        ]
        if positive_count == 0:
            if not lifeform_candidates.empty:
                logger.warning(
                    "Skipping %s background sampling because no positive target records exist for that lifeform.",
                    lifeform,
                )
            continue

        sampled_parts.append(
            Sampler(
                dataset=lifeform_candidates,
                random_state=random_state,
            ).stratified_subsample(
                target_num=positive_count * negative_sample_ratio,
                stratified_col=negative_stratified_col,
            )
        )

    return (
        pd.concat(
            [target_records, preserved_negatives, *sampled_parts],
            axis=0,
        )
        .sort_index()
        .copy()
    )


class Cleaner:
    """Validate and cache a clean dataset for a configured target level."""

    def __init__(self, *, target_level: TargetLevel) -> None:
        self.target_level = _normalize_target_level(target_level)
        self._clean_config: NormalizedCleanConfig | None = None
        self._cleaned_dataset: pd.DataFrame | None = None

    def clean(
        self,
        *,
        year: list[int] | tuple[int, ...] | None = None,
        bounding_box: BoundingBox | None = None,
        lifeform: LifeformFilter = None,
        exclude_taxa: ExcludedTaxa = None,
        max_coordinate_uncertainty_in_meters: float = 10,
        minimum_records: int = 3,
        strict_lifeform_filter: bool = False,
    ) -> pd.DataFrame:
        """Validate global cleaning parameters and return the cleaned dataset.

        ``lifeform=("shrub", "herb")`` selects both shrub and herb records.
        ``exclude_taxa`` removes matching names from the column selected by
        ``target_level`` after source datasets are joined.
        """

        config = _normalize_clean_config(
            year=year,
            bounding_box=bounding_box,
            lifeform=lifeform,
            exclude_taxa=exclude_taxa,
            minimum_records=minimum_records,
            max_coordinate_uncertainty_in_meters=max_coordinate_uncertainty_in_meters,
            strict_lifeform_filter=strict_lifeform_filter,
        )
        (
            year,
            bounding_box,
            lifeform,
            exclude_taxa,
            max_coordinate_uncertainty_in_meters,
            minimum_records,
            strict_lifeform_filter,
        ) = config

        if self._clean_config == config and self._cleaned_dataset is not None:
            return self._cleaned_dataset.copy()
        if self._clean_config is not None and self._cleaned_dataset is not None:
            msg = "clean() has already been called with a different config"
            raise RuntimeError(msg)

        self._clean_config = config
        step4_files = _select_year_files(STEP4_DIR, year)
        step9_files = _select_year_files(STEP9_DIR, year)
        step12_files = _select_year_files(STEP12_DIR, year)
        step4_missing_years = _missing_requested_years(step4_files, year)
        step9_missing_years = _missing_requested_years(step9_files, year)
        step12_missing_years = _missing_requested_years(step12_files, year)
        if (
            not step4_files
            or not step9_files
            or not step12_files
            or step4_missing_years
            or step9_missing_years
            or step12_missing_years
        ):
            logger.warning(
                "Missing requested yearly parquet files: "
                "step4=%s missing=%s step9=%s missing=%s step12=%s missing=%s",
                len(step4_files),
                step4_missing_years,
                len(step9_files),
                step9_missing_years,
                len(step12_files),
                step12_missing_years,
            )
            self._cleaned_dataset = empty_output_frame()
            return self._cleaned_dataset.copy()

        step4 = _read_dataset(
            step4_files,
            STEP4_COLUMNS,
            _dataset_filter(
                year=year,
                bounding_box=bounding_box,
                include_year=True,
                lifeform=lifeform,
            ),
        )
        logger.info("Step4 candidate records after lazy filters: %s", len(step4))
        uncertainty_values = pd.to_numeric(
            step4[COORDINATE_UNCERTAINTY_COLUMN],
            errors="coerce",
        )
        uncertainty_mask = uncertainty_values <= max_coordinate_uncertainty_in_meters
        _log_drop(
            "coordinate uncertainty",
            int((~uncertainty_mask).sum()),
            len(step4),
        )
        step4 = _set_id_index(step4.loc[uncertainty_mask].copy())

        step9 = _read_dataset(
            step9_files,
            STEP9_COLUMNS,
            _dataset_filter(
                year=None,
                bounding_box=bounding_box,
                include_year=False,
            ),
        )
        logger.info("Step9 candidate records after lazy filters: %s", len(step9))
        step9 = _set_id_index(step9)

        step12 = _read_dataset(
            step12_files,
            STEP12_COLUMNS,
            _dataset_filter(
                year=year,
                bounding_box=bounding_box,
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
        _log_drop("three-source inner join", len(step4) - len(joined), len(step4))
        joined = _filter_excluded_taxa(
            joined,
            target_level=self.target_level,
            exclude_taxa=exclude_taxa,
        )
        if joined.empty:
            logger.warning(
                "No records remain after joining source datasets and exclusions."
            )
            self._cleaned_dataset = empty_output_frame()
            return self._cleaned_dataset.copy()

        joined = _filter_lulc_classes(
            joined,
            strict_lifeform_filter=strict_lifeform_filter,
        )
        joined = _filter_minimum_records(
            joined,
            target_level=self.target_level,
            minimum_records=minimum_records,
        )
        if joined.empty:
            logger.warning("No records remain after applying clean rules.")
            self._cleaned_dataset = empty_output_frame()
            return self._cleaned_dataset.copy()

        self._cleaned_dataset = joined.loc[:, OUTPUT_COLUMNS].copy().sort_index()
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

        target_taxa = _validate_target_taxon(target_taxon)
        negative_sample_ratio = _validate_negative_sample_ratio(negative_sample_ratio)
        negative_stratified_col = _validate_stratified_column(negative_stratified_col)

        if self._cleaned_dataset is None:
            msg = "clean() must be called before sparse()"
            raise RuntimeError(msg)

        if self._cleaned_dataset.empty:
            logger.warning("Sparse sampling received an empty cleaned dataset.")
            return empty_output_frame()

        working_columns = list(
            dict.fromkeys(
                (
                    FAMILY_COLUMN,
                    GENUS_COLUMN,
                    SPECIES_COLUMN,
                    LIFEFORM_COLUMN,
                    negative_stratified_col,
                )
            )
        )
        working_view = self._cleaned_dataset.loc[:, working_columns].copy()
        target_column = TARGET_LEVEL_COLUMNS[self.target_level]
        if not working_view[target_column].isin(target_taxa).any():
            logger.warning(
                "No positive target records found for target_taxon=%s at target_level=%s.",
                target_taxa,
                self.target_level,
            )
            return empty_output_frame()

        if negative_sample_ratio is None:
            return self._cleaned_dataset.copy()

        sampled = _sparse_by_stratified_target(
            working_view,
            target_level=self.target_level,
            target_taxa=target_taxa,
            negative_sample_ratio=negative_sample_ratio,
            negative_stratified_col=negative_stratified_col,
            exclude_target_genus=exclude_target_genus,
            random_state=random_state,
        )
        sparse_dataset = self._cleaned_dataset.loc[sampled.index, OUTPUT_COLUMNS].copy()
        _log_drop(
            "sparse downsampling",
            len(self._cleaned_dataset) - len(sparse_dataset),
            len(self._cleaned_dataset),
        )
        return sparse_dataset
