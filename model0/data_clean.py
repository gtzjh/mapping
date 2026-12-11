"""Read, filter, and join model0 data without retaining call state."""

from __future__ import annotations

from collections.abc import Mapping
import logging
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

logger = logging.getLogger(__name__)

TargetLevel = Literal["species", "genus", "family"]
Lifeform = Literal["tree", "shrub", "herb"]
LifeformFilter = str | list[Lifeform] | tuple[Lifeform, ...] | None
ExcludedTaxa = list[str] | tuple[str, ...] | None
BoundingBox = Mapping[str, float | str | None]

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
LULC_TREE_CLASS = 2
LULC_RANGELAND_CLASS = 11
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
STEP12_COLUMNS = (INDEX_COLUMN, *FEATURE_COLUMNS, LULC_COLUMN)
PARQUET_FILE_PATTERN = "global_*.parquet"
EXCLUSION_RANDOM_SEED = 42


def empty_output_frame() -> pd.DataFrame:
    """Return an empty cleaned dataset with the public output schema."""
    return pd.DataFrame(
        columns=list(OUTPUT_COLUMNS),
        index=pd.Index([], name=INDEX_COLUMN, dtype="object"),
    )


def _source_files(
    directory: Path, year: tuple[int, ...] | None
) -> tuple[list[Path], tuple[int, ...]]:
    """Select source files and find missing requested years."""
    files = sorted(Path(directory).glob(PARQUET_FILE_PATTERN))
    if year is None:
        return files, ()
    suffixes = tuple(f"_{value}" for value in year)
    files = [file for file in files if file.stem.endswith(suffixes)]
    selected_years = {
        int(suffix)
        for file in files
        if (suffix := file.stem.rsplit("_", maxsplit=1)[-1]).isdigit()
    }
    return files, tuple(value for value in year if value not in selected_years)


def _dataset_filter(
    *,
    year: tuple[int, ...] | None,
    bounding_box: BoundingBox | None,
    lifeform: str | tuple[Lifeform, ...] | None = None,
) -> ds.Expression:
    expression = ds.scalar(True)
    if year is not None:
        expression &= ds.field(YEAR_COLUMN).isin(year)
    for key, value in (bounding_box or {}).items():
        if value is None:
            continue
        field = ds.field(
            LATITUDE_COLUMN if key.startswith("lat") else LONGITUDE_COLUMN
        )
        bound = float(value)
        expression &= field >= bound if key.endswith("min") else field <= bound
    if lifeform is not None:
        field = ds.field(LIFEFORM_COLUMN)
        # Scalar equality also supports an Arrow null-typed source
        # column.
        expression &= (
            field == lifeform
            if isinstance(lifeform, str)
            else field.isin(lifeform)
        )
    return expression


def _log_drop(
    stage: str,
    dropped_records: int,
    total_records: int,
    *,
    total_label: str = "records",
) -> None:
    percentage = (
        dropped_records / total_records * 100 if total_records else 0.0
    )
    logger.info(
        "%s dropped %s records (%.2f%% of %s %s).",
        stage,
        dropped_records,
        percentage,
        total_records,
        total_label,
    )


def _validate_keep_ratio(keep_ratio: float) -> None:
    """Reject shares outside the finite interval [0, 1]."""
    if not 0.0 <= keep_ratio <= 1.0:
        message = "keep_ratio must be finite and between 0.0 and 1.0."
        raise ValueError(message)


def _filter_excluded_taxa(
    dataset: pd.DataFrame,
    *,
    target_level: TargetLevel,
    exclude_taxa: tuple[str, ...] | None,
    keep_ratio: float = 0.0,
) -> pd.DataFrame:
    """Retain a deterministic share of each excluded taxon's records.

    ``keep_ratio`` must be finite in [0, 1] and defaults to 0.0.
    Retain floor(n * keep_ratio) row positions per listed taxon, using
    seed 42 independently without replacement or year/spatial strata.
    Other taxa and the retained row order remain unchanged.

    Returns:
        Retained rows with their original index and associated columns.
    """
    _validate_keep_ratio(keep_ratio)
    if exclude_taxa is None:
        return dataset

    total_records = len(dataset)
    keep_mask = ~dataset[target_level].isin(exclude_taxa).to_numpy(dtype=bool)
    for taxon in exclude_taxa:
        taxon_mask = (
            dataset[target_level]
            .eq(taxon)
            .to_numpy(dtype=bool, na_value=False)
        )
        taxon_positions = np.flatnonzero(taxon_mask)
        retained_records = int(len(taxon_positions) * keep_ratio)
        rng = np.random.default_rng(EXCLUSION_RANDOM_SEED)
        sampled_positions = rng.choice(
            taxon_positions, size=retained_records, replace=False
        )
        keep_mask[sampled_positions] = True
        stage = f"exclude_taxa {target_level}={taxon!r}"
        _log_drop(
            stage,
            len(taxon_positions) - retained_records,
            total_records,
            total_label="total records",
        )
        logger.info("%s retained %s records.", stage, retained_records)
    _log_drop(
        "exclude_taxa total",
        int((~keep_mask).sum()),
        total_records,
        total_label="total records",
    )
    logger.info(
        "exclude_taxa total retained %s records.", int(keep_mask.sum())
    )
    return dataset.iloc[keep_mask]


def _filter_lulc_classes(
    dataset: pd.DataFrame,
    *,
    strict_lifeform_filter: bool,
) -> pd.DataFrame:
    """Keep S2TSLULC Tree and Rangeland records, optionally by lifeform.

    S2TSLULC defines LULC class 2 as Tree and class 11 as Rangeland:
    https://gee-community-catalog.org/projects/S2TSLULC/

    Returns:
        Records retained by LULC and optional lifeform filtering.
    """
    keep_mask = dataset[LULC_COLUMN].isin(
        {LULC_TREE_CLASS, LULC_RANGELAND_CLASS}
    )
    _log_drop("LULC classes", int((~keep_mask).sum()), len(dataset))
    filtered_dataset = dataset.loc[keep_mask]

    if not strict_lifeform_filter:
        return filtered_dataset

    strict_keep_mask = (
        (filtered_dataset[LIFEFORM_COLUMN] == "tree")
        & (filtered_dataset[LULC_COLUMN] == LULC_TREE_CLASS)
    ) | (
        filtered_dataset[LIFEFORM_COLUMN].isin({"shrub", "herb"})
        & (filtered_dataset[LULC_COLUMN] == LULC_RANGELAND_CLASS)
    )
    _log_drop(
        "strict lifeform/LULC",
        int((~strict_keep_mask).sum()),
        len(filtered_dataset),
    )
    return filtered_dataset.loc[strict_keep_mask]


def _filter_minimum_records(
    dataset: pd.DataFrame,
    *,
    target_level: TargetLevel,
    minimum_records: float,
) -> pd.DataFrame:
    """Keep taxa with at least ``minimum_records`` rows."""
    if dataset.empty:
        logger.info("minimum records filter received an empty dataset.")
        return dataset

    taxon_counts = dataset[target_level].value_counts(dropna=False, sort=False)
    kept_taxa = taxon_counts[taxon_counts >= minimum_records].index
    keep_mask = dataset[target_level].isin(kept_taxa)
    dropped_records = int((~keep_mask).sum())
    dropped_taxa = int((taxon_counts < minimum_records).sum())
    logger.info(
        "minimum records for %s dropped %s taxa and %s records "
        "(%.2f%% of %s taxa, %.2f%% of %s records).",
        target_level,
        dropped_taxa,
        dropped_records,
        dropped_taxa / len(taxon_counts) * 100,
        len(taxon_counts),
        dropped_records / len(dataset) * 100,
        len(dataset),
    )
    return dataset.loc[keep_mask]


def _read_source_frame(
    name: str,
    files: list[Path],
    columns: tuple[str, ...],
    filters: tuple,
    *,
    maximum_uncertainty: float,
) -> pd.DataFrame:
    """Read a source and retain rows within uncertainty limits."""
    year, bounds, lifeform = filters
    frame = (
        ds.dataset(files, format="parquet")
        .to_table(
            columns=list(columns),
            filter=_dataset_filter(
                year=year, bounding_box=bounds, lifeform=lifeform
            ),
        )
        .to_pandas()
    )
    logger.info(
        "%s candidate records after lazy filters: %s", name, len(frame)
    )
    if name == "Step4":
        uncertainty_values = pd.to_numeric(
            frame[COORDINATE_UNCERTAINTY_COLUMN], errors="coerce"
        )
        keep_mask = uncertainty_values <= maximum_uncertainty
        _log_drop(
            "coordinate uncertainty", int((~keep_mask).sum()), len(frame)
        )
        frame = frame.loc[keep_mask]
    return frame.set_index(frame[INDEX_COLUMN].astype(str)).drop(
        columns=INDEX_COLUMN
    )


def _load_clean_sources(
    year: tuple[int, ...] | None,
    bounds: BoundingBox | None,
    lifeform: str | tuple[Lifeform, ...] | None,
    maximum_uncertainty: float,
) -> list[pd.DataFrame] | None:
    """Return source frames, or None for missing yearly files."""
    sources = (
        ("Step4", STEP4_DIR, STEP4_COLUMNS, year, lifeform),
        ("Step9", STEP9_DIR, STEP9_COLUMNS, None, None),
        ("Step12", STEP12_DIR, STEP12_COLUMNS, year, None),
    )
    file_sets = [
        _source_files(directory, year) for _, directory, *_ in sources
    ]
    if any(not files or missing for files, missing in file_sets):
        logger.warning(
            "Missing requested yearly parquet files: %s",
            " ".join(
                f"{name.lower()}={len(files)} missing={missing}"
                for (name, *_), (files, missing) in zip(
                    sources, file_sets, strict=True
                )
            ),
        )
        return None
    return [
        _read_source_frame(
            name,
            files,
            columns,
            (row_year, bounds, row_lifeform),
            maximum_uncertainty=maximum_uncertainty,
        )
        for (name, _, columns, row_year, row_lifeform), (files, _) in zip(
            sources, file_sets, strict=True
        )
    ]


def clean_data(
    *,
    target_level: TargetLevel,
    year: list[int] | tuple[int, ...] | None = None,
    bounding_box: BoundingBox | None = None,
    lifeform: LifeformFilter = None,
    exclude_taxa: ExcludedTaxa = None,
    keep_ratio: float = 0.0,
    rules: dict[str, float | int | bool] | None = None,
) -> pd.DataFrame:
    """Read sources afresh and apply cleaning rules.

    ``lifeform=("shrub", "herb")`` selects shrub and herb records.
    ``exclude_taxa`` matches ``target_level`` names after joining.
    ``keep_ratio`` must be finite in [0, 1]. Default 0.0 removes all
    matches; 1.0 keeps all. Each listed taxon retains
    floor(n * keep_ratio) joined rows, sampled independently with
    seed 42, without year or spatial strata. LULC, strict lifeform,
    and minimum record filters run afterwards and may remove
    sampled rows or taxa.
    ``rules`` accepts ``max_coordinate_uncertainty_in_meters`` (10),
    ``minimum_records`` (3), and ``strict_lifeform_filter`` (False).
    Omitted rules use those defaults; input selections remain unchanged.

    Returns:
        Cleaned data with the original schema and sorted id index.
    """
    _validate_keep_ratio(keep_ratio)
    year = None if year is None else tuple(year)
    if not isinstance(lifeform, str):
        lifeform = tuple(dict.fromkeys(lifeform or ())) or None
    exclude_taxa = (
        tuple(dict.fromkeys(taxon.strip() for taxon in exclude_taxa or ()))
        or None
    )
    rules = rules or {}
    frames = _load_clean_sources(
        year,
        bounding_box,
        lifeform,
        float(rules.get("max_coordinate_uncertainty_in_meters", 10)),
    )
    if frames is None:
        return empty_output_frame()

    joined = (
        frames[0].join(frames[1], how="inner").join(frames[2], how="inner")
    )
    _log_drop(
        "three-source inner join", len(frames[0]) - len(joined), len(frames[0])
    )
    joined = _filter_excluded_taxa(
        joined,
        target_level=target_level,
        exclude_taxa=exclude_taxa,
        keep_ratio=keep_ratio,
    )
    if joined.empty:
        logger.warning(
            "No records remain after joining source datasets and exclusions."
        )
        return empty_output_frame()

    joined = _filter_lulc_classes(
        joined,
        strict_lifeform_filter=bool(
            rules.get("strict_lifeform_filter", False)
        ),
    )
    joined = _filter_minimum_records(
        joined,
        target_level=target_level,
        minimum_records=rules.get("minimum_records", 3),
    )
    if joined.empty:
        logger.warning("No records remain after applying clean rules.")
        return empty_output_frame()
    return joined.loc[:, OUTPUT_COLUMNS].sort_index()
