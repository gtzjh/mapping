"""Read, filter, join, cache, and sample model0 source data.

``Cleaner`` accepts valid user parameters and normalizes them for cache reuse.
The output has a string id index and the columns in ``OUTPUT_COLUMNS``.
"""

from __future__ import annotations

import logging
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
BoundingBox = dict[str, float | None]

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
STEP9_COLUMNS = (INDEX_COLUMN, ECO_NAME_COLUMN, BIOME_NAME_COLUMN, REALM_COLUMN)
STEP12_COLUMNS = (INDEX_COLUMN, *FEATURE_COLUMNS, LULC_COLUMN)
SAMPLE_LIFEFORMS: tuple[Lifeform, ...] = ("tree", "shrub", "herb")
PARQUET_FILE_PATTERN = "global_*.parquet"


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
    bounding_box: tuple[tuple[str, float], ...] | None,
    lifeform: str | tuple[Lifeform, ...] | None = None,
) -> ds.Expression:
    expression = ds.scalar(True)
    if year is not None:
        expression &= ds.field(YEAR_COLUMN).isin(year)
    for key, value in bounding_box or ():
        field = ds.field(LATITUDE_COLUMN if key.startswith("lat") else LONGITUDE_COLUMN)
        expression &= field >= value if key.endswith("min") else field <= value
    if lifeform is not None:
        field = ds.field(LIFEFORM_COLUMN)
        # Scalar equality also supports an Arrow null-typed source column.
        expression &= (
            field == lifeform if isinstance(lifeform, str) else field.isin(lifeform)
        )
    return expression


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

    total_records = len(dataset)
    keep_mask = ~dataset[target_level].isin(exclude_taxa)
    losses = [
        (f"{target_level}={taxon!r}", int(dataset[target_level].eq(taxon).sum()))
        for taxon in exclude_taxa
    ]
    losses.append(("total", int((~keep_mask).sum())))
    for label, dropped_records in losses:
        percentage = dropped_records / total_records * 100 if total_records else 0.0
        logger.info(
            "exclude_taxa %s dropped %s records (%.2f%% of %s total records).",
            label,
            dropped_records,
            percentage,
            total_records,
        )
    return dataset.loc[keep_mask]


def _filter_lulc_classes(
    dataset: pd.DataFrame,
    *,
    strict_lifeform_filter: bool,
) -> pd.DataFrame:
    """Keep S2TSLULC Tree and Rangeland records, optionally by lifeform.

    S2TSLULC defines LULC class 2 as Tree and class 11 as Rangeland:
    https://gee-community-catalog.org/projects/S2TSLULC/
    """

    keep_mask = dataset[LULC_COLUMN].isin({2, 11})
    _log_drop("LULC classes", int((~keep_mask).sum()), len(dataset))
    filtered_dataset = dataset.loc[keep_mask]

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
    return filtered_dataset.loc[strict_keep_mask]


def _filter_minimum_records(
    dataset: pd.DataFrame,
    *,
    target_level: TargetLevel,
    minimum_records: int,
) -> pd.DataFrame:
    """Keep taxa at the target level with at least ``minimum_records`` rows."""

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


class Cleaner:
    """Cache a clean dataset for a configured target level."""

    def __init__(self, *, target_level: TargetLevel) -> None:
        self.target_level = target_level
        self._clean_config: tuple | None = None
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
        """Apply global cleaning parameters and return the cleaned dataset.

        ``lifeform=("shrub", "herb")`` selects both shrub and herb records.
        ``exclude_taxa`` removes matching names from the column selected by
        ``target_level`` after source datasets are joined.
        """

        year = None if year is None else tuple(year)
        bounds = (
            None
            if bounding_box is None
            else tuple(
                sorted(
                    (key, float(value))
                    for key, value in bounding_box.items()
                    if value is not None
                )
            )
        )
        if not isinstance(lifeform, str):
            lifeform = tuple(dict.fromkeys(lifeform or ())) or None
        exclude_taxa = (
            tuple(dict.fromkeys(taxon.strip() for taxon in exclude_taxa or ())) or None
        )
        max_coordinate_uncertainty_in_meters = float(
            max_coordinate_uncertainty_in_meters
        )
        config = (
            year,
            bounds,
            lifeform,
            exclude_taxa,
            max_coordinate_uncertainty_in_meters,
            minimum_records,
            strict_lifeform_filter,
        )

        if self._cleaned_dataset is not None:
            if self._clean_config != config:
                msg = "clean() has already been called with a different config"
                raise RuntimeError(msg)
            return self._cleaned_dataset.copy()

        self._clean_config = config
        sources = (
            ("Step4", STEP4_DIR, STEP4_COLUMNS, year, lifeform),
            ("Step9", STEP9_DIR, STEP9_COLUMNS, None, None),
            ("Step12", STEP12_DIR, STEP12_COLUMNS, year, None),
        )
        file_sets = [_source_files(directory, year) for _, directory, *_ in sources]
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
            self._cleaned_dataset = empty_output_frame()
            return self._cleaned_dataset.copy()

        frames = []
        for (name, _, columns, row_year, row_lifeform), (files, _) in zip(
            sources, file_sets, strict=True
        ):
            frame = (
                ds.dataset(files, format="parquet")
                .to_table(
                    columns=list(columns),
                    filter=_dataset_filter(
                        year=row_year, bounding_box=bounds, lifeform=row_lifeform
                    ),
                )
                .to_pandas()
            )
            logger.info("%s candidate records after lazy filters: %s", name, len(frame))
            if name == "Step4":
                uncertainty_values = pd.to_numeric(
                    frame[COORDINATE_UNCERTAINTY_COLUMN], errors="coerce"
                )
                keep_mask = uncertainty_values <= max_coordinate_uncertainty_in_meters
                _log_drop("coordinate uncertainty", int((~keep_mask).sum()), len(frame))
                frame = frame.loc[keep_mask]
            frame = frame.set_index(frame[INDEX_COLUMN].astype(str)).drop(
                columns=INDEX_COLUMN
            )
            frames.append(frame)

        step4, step9, step12 = frames
        joined = step4.join(step9, how="inner").join(step12, how="inner")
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
        else:
            joined = _filter_lulc_classes(
                joined, strict_lifeform_filter=strict_lifeform_filter
            )
            joined = _filter_minimum_records(
                joined, target_level=self.target_level, minimum_records=minimum_records
            )
            if joined.empty:
                logger.warning("No records remain after applying clean rules.")

        self._cleaned_dataset = (
            empty_output_frame()
            if joined.empty
            else joined.loc[:, OUTPUT_COLUMNS].sort_index()
        )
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
        """Return targets and background samples without changing the cache."""

        dataset = self._cleaned_dataset
        if dataset is None:
            msg = "clean() must be called before sparse()"
            raise RuntimeError(msg)

        if dataset.empty:
            logger.warning("Sparse sampling received an empty cleaned dataset.")
            return empty_output_frame()

        target_taxa = tuple(
            taxon.strip()
            for taxon in (
                (target_taxon,) if isinstance(target_taxon, str) else target_taxon
            )
        )
        target_mask = dataset[self.target_level].isin(target_taxa)
        if not target_mask.any():
            logger.warning(
                "No positive target records found for target_taxon=%s at target_level=%s.",
                target_taxa,
                self.target_level,
            )
            return empty_output_frame()

        if negative_sample_ratio is None:
            return dataset.copy()

        working_view = dataset.loc[
            :, [FAMILY_COLUMN, GENUS_COLUMN, SPECIES_COLUMN, LIFEFORM_COLUMN]
        ].copy()
        target_records = working_view.loc[target_mask]
        sampling_candidates = working_view.loc[~target_mask]
        sampled_parts = [target_records]
        if exclude_target_genus:
            target_genera = target_records[GENUS_COLUMN].dropna().unique()
            same_genus_mask = sampling_candidates[GENUS_COLUMN].isin(target_genera)
            sampled_parts.append(sampling_candidates.loc[same_genus_mask])
            sampling_candidates = sampling_candidates.loc[~same_genus_mask]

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
                    dataset=lifeform_candidates, random_state=random_state
                ).stratified_subsample(
                    target_num=positive_count * negative_sample_ratio,
                    stratified_col=negative_stratified_col,
                )
            )

        sampled_index = pd.concat(sampled_parts).sort_index().index
        sparse_dataset = dataset.loc[sampled_index, OUTPUT_COLUMNS].copy()
        _log_drop(
            "sparse downsampling",
            len(dataset) - len(sparse_dataset),
            len(dataset),
        )
        return sparse_dataset
