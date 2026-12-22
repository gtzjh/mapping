"""按混合科、属、种名单清洗数据并发布空间切分结果.

按年份、经纬度范围、定位误差(米)和生活型筛选 Step 8、9、12
的年度 Parquet, 按字符串 id 内连接。匹配目标与排除名单, 逐名
抽样后按土地覆被、生活型和类别样本数过滤。返回保留原分类和
嵌入特征的表, 非目标统一标为 background。当前连接数据中的
名单学名不可相互包含。抽样比例仅适用于排除名单。

命令行参数均由 train.sh 显式传入, 包括实验目录、筛选条件、
随机种子、坐标系、网格和缓冲距离(米)、测试比例与折数。
无排除项时只传 --exclude-taxon。按生态区留出测试网格,
训练集最大折留作验证。校验通过后同时发布
data/train.parquet 和 data/test.parquet, 只在训练表保存折号。
清洗与切分日志同步输出到终端和实验目录中的 clean.log。
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from datapreparation.utils.spatialsplit import spatialsplit

# python -m 执行时也让清洗和空间切分共用包级日志。
logger = logging.getLogger("datapreparation.data_clean")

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
    "target",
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
EXCLUSION_RANDOM_SEED = 42  # 每个排除学名独立抽样
REGION_PATH = "sync/GISData/Ecoregions2017_3035.parquet"  # 生态区边界
FOLD_COLUMN = "spatial_fold"
MIN_CLASS_FOLDS = 2  # 保留类别至少覆盖的教师折数
MIN_CLASSES = 2  # 多分类训练至少需要两个类别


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
    matches: pd.Series,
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
    if not exclude_taxa:
        return dataset

    total_records = len(dataset)
    keep_mask = ~matches.isin(exclude_taxa).to_numpy(dtype=bool)
    for taxon in exclude_taxa:
        taxon_mask = matches.eq(taxon).to_numpy(dtype=bool, na_value=False)
        taxon_positions = np.flatnonzero(taxon_mask)
        retained_records = int(len(taxon_positions) * keep_ratio)
        rng = np.random.default_rng(EXCLUSION_RANDOM_SEED)
        sampled_positions = rng.choice(
            taxon_positions, size=retained_records, replace=False
        )
        keep_mask[sampled_positions] = True
        stage = f"exclude_taxa name={taxon!r}"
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
    minimum_records: float,
) -> pd.DataFrame:
    """Keep taxa with at least ``minimum_records`` rows."""
    if dataset.empty:
        logger.info("minimum records filter received an empty dataset.")
        return dataset

    taxon_counts = dataset["target"].value_counts(dropna=False, sort=False)
    kept_taxa = taxon_counts[taxon_counts >= minimum_records].index
    keep_mask = dataset["target"].isin(kept_taxa)
    dropped_records = int((~keep_mask).sum())
    dropped_taxa = int((taxon_counts < minimum_records).sum())
    logger.info(
        "minimum records for target dropped %s taxa and %s records "
        "(%.2f%% of %s taxa, %.2f%% of %s records).",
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
    if name == "Step8":
        uncertainty_values = pd.to_numeric(
            frame[COORDINATE_UNCERTAINTY_COLUMN], errors="coerce"
        )
        keep_mask = uncertainty_values <= maximum_uncertainty
        _log_drop(
            "coordinate uncertainty", int((~keep_mask).sum()), len(frame)
        )
        frame = frame.loc[keep_mask]
    ids = frame.pop(INDEX_COLUMN)
    if ids.isna().any() or ids.astype(str).str.strip().eq("").any():
        message = f"{name} has a missing or blank id."
        raise ValueError(message)
    return frame.set_index(ids.astype(str))


def _load_clean_sources(
    year: tuple[int, ...] | None,
    bounds: BoundingBox | None,
    lifeform: str | tuple[Lifeform, ...] | None,
    maximum_uncertainty: float,
) -> list[pd.DataFrame] | None:
    """Return source frames, or None for missing yearly files."""
    sources = (
        ("Step8", STEP4_DIR, STEP4_COLUMNS, year, lifeform),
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


def _taxon_names(values: ExcludedTaxa, option: str) -> tuple[str, ...]:
    """Keep name order, case and internal spaces."""
    names = tuple(dict.fromkeys(name.strip() for name in values or ()))
    if "" in names or (option == "target_taxa" and not names):
        message = f"{option} requires nonempty taxon names."
        raise ValueError(message)
    if "background" in names:
        message = f"background is reserved and cannot be in {option}."
        raise ValueError(message)
    return names


def _match_taxa(frame: pd.DataFrame, names: tuple[str, ...]) -> pd.Series:
    """Find exact names at any of the three ranks."""
    matches = pd.Series(index=frame.index, dtype=object)
    for rank in (FAMILY_COLUMN, GENUS_COLUMN, SPECIES_COLUMN):
        column = frame[rank]
        hits = column.isin(names)
        conflict = hits & matches.notna() & matches.ne(column)
        if conflict.any():
            overlapping = set(matches[conflict]) | set(column[conflict])
            message = f"Conflicting taxa: {sorted(overlapping)}"
            raise ValueError(message)
        matches = matches.mask(hits, column)
    return matches


def clean_data(
    *,
    target_taxa: list[str] | tuple[str, ...],
    year: list[int] | tuple[int, ...] | None = None,
    bounding_box: BoundingBox | None = None,
    lifeform: LifeformFilter = None,
    exclude_taxa: ExcludedTaxa = None,
    keep_ratio: float = 0.0,
    rules: dict[str, float | int | bool] | None = None,
) -> pd.DataFrame:
    """Read sources afresh and apply cleaning rules.

    ``lifeform=("shrub", "herb")`` selects shrub and herb records.
    Match targets and exclusions across family, genus and species.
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
        Original fields and target with a sorted string id index.
    """
    _validate_keep_ratio(keep_ratio)
    year = None if year is None else tuple(year)
    if not isinstance(lifeform, str):
        lifeform = tuple(dict.fromkeys(lifeform or ())) or None
    targets = _taxon_names(target_taxa, "target_taxa")
    excluded = _taxon_names(exclude_taxa, "exclude_taxa")
    overlap = set(targets).intersection(excluded)
    if overlap:
        message = f"Shared targets and exclusions: {sorted(overlap)}"
        raise ValueError(message)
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
    matches = _match_taxa(joined, targets + excluded)
    joined["target"] = matches.where(matches.isin(targets), "background")
    joined = _filter_excluded_taxa(
        joined,
        matches=matches,
        exclude_taxa=excluded,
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
        minimum_records=rules.get("minimum_records", 3),
    )
    if joined.empty:
        logger.warning("No records remain after applying clean rules.")
        return empty_output_frame()
    return joined.loc[:, OUTPUT_COLUMNS].sort_index()


def _check_split(
    train: pd.DataFrame,
    test: pd.DataFrame,
    targets: tuple[str, ...],
    fold_count: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep only supported background and validate all targets."""
    if not train.index.append(test.index).is_unique:
        message = "Duplicate or overlapping split id."
        raise ValueError(message)
    folds = train[FOLD_COLUMN]
    if folds.isna().any() or not pd.api.types.is_integer_dtype(folds):
        message = "Expected integer spatial fold numbers."
        raise ValueError(message)
    background_folds = folds[train["target"] == "background"].nunique()
    if background_folds < MIN_CLASS_FOLDS:
        train = train.loc[train["target"] != "background"]
        test = test.loc[test["target"] != "background"]
    else:
        targets = (*targets, "background")

    _check_coverage(train, test, targets, fold_count)
    return train, test


def _check_coverage(
    train: pd.DataFrame,
    test: pd.DataFrame,
    targets: tuple[str, ...],
    fold_count: int,
) -> None:
    """Reserve the largest fold, then check every requested class."""
    teacher = train.loc[train[FOLD_COLUMN] != fold_count - 1]
    counts = teacher.groupby("target")[FOLD_COLUMN].nunique()
    coverage = counts.reindex(targets, fill_value=0)
    sparse = coverage[coverage < MIN_CLASS_FOLDS]
    if not sparse.empty:
        message = f"Insufficient teacher fold coverage: {sparse.to_dict()}"
        raise ValueError(message)
    if set(train[FOLD_COLUMN]) != set(range(fold_count)):
        message = (
            f"Expected nonempty spatial folds 0 through {fold_count - 1}."
        )
        raise ValueError(message)
    if len(counts) < MIN_CLASSES:
        message = "Training requires at least two classes."
        raise ValueError(message)
    if test.empty:
        message = "The test set is empty."
        raise ValueError(message)
    unknown = set(test["target"]).difference(counts.index)
    if unknown:
        message = f"Unknown test classes: {sorted(unknown)}"
        raise ValueError(message)


def _publish_pair(
    run_dir: Path, train: pd.DataFrame, test: pd.DataFrame
) -> None:
    """Check both staged files before making the directory visible."""
    destination = run_dir / "data"
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=run_dir, prefix=".data-") as staging:
        for name, frame in (("train", train), ("test", test)):
            path = Path(staging) / f"{name}.parquet"
            frame.reset_index().to_parquet(path, index=False)
            with pq.ParquetFile(path) as parquet:
                if parquet.metadata.num_rows != len(frame) or (
                    parquet.schema.names != [INDEX_COLUMN, *frame.columns]
                ):
                    message = f"Invalid row count or columns in {path}"
                    raise OSError(message)
        Path(staging).rename(destination)


def prepare(options: argparse.Namespace) -> None:
    """Clean one group, split once and publish a new pair of files."""
    targets = _taxon_names(options.target_taxon, "target_taxa")
    cleaned = clean_data(
        target_taxa=targets,
        year=options.year,
        bounding_box=options.bounding_box,
        lifeform=options.lifeform,
        exclude_taxa=options.exclude_taxon,
        keep_ratio=options.keep_ratio,
        rules={
            "max_coordinate_uncertainty_in_meters": (
                options.max_coordinate_uncertainty_in_meters
            ),
            "minimum_records": options.minimum_class_records,
            "strict_lifeform_filter": options.strict_lifeform_filter,
        },
    )
    if not cleaned.index.is_unique:
        message = "Duplicate id after joining and filtering."
        raise ValueError(message)
    missing = set(targets).difference(cleaned["target"].unique())
    if missing:
        message = f"Missing targets after cleaning: {sorted(missing)}"
        raise ValueError(message)
    train, test = spatialsplit(
        cleaned[[LONGITUDE_COLUMN, LATITUDE_COLUMN, "target"]],
        lon_col=LONGITUDE_COLUMN,
        lat_col=LATITUDE_COLUMN,
        grid_size=options.spatial_grid_size,
        crs=options.spatial_crs,
        region_path=REGION_PATH,
        region_col=ECO_NAME_COLUMN,
        test_size=options.test_size,
        label_col="target",
        random_state=options.random_state,
        buffer_distance=options.spatial_buffer_distance,
        n_splits=options.train_fold_count,
        fold_col=FOLD_COLUMN,
    )
    train, test = _check_split(train, test, targets, options.train_fold_count)
    complete_train = cleaned.loc[train.index].copy()
    complete_train[FOLD_COLUMN] = train[FOLD_COLUMN].astype("int64")
    _publish_pair(options.run_dir, complete_train, cleaned.loc[test.index])
    logger.info("Published rows: train=%s test=%s", len(train), len(test))


def _year(value: str) -> int:
    """Accept only decimal digits, as required by the launcher."""
    if not (value.isascii() and value.isdecimal()):
        message = "expected an integer year written in digits"
        raise argparse.ArgumentTypeError(message)
    return int(value)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse the preparation arguments supplied by train.sh."""
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--year", type=_year, nargs="+", required=True)
    parser.add_argument(
        "--lifeform",
        nargs="+",
        required=True,
        choices=("tree", "shrub", "herb"),
    )
    parser.add_argument("--target-taxon", nargs="+", required=True)
    parser.add_argument("--exclude-taxon", nargs="*", required=True)
    parser.add_argument("--keep-ratio", type=float, required=True)
    parser.add_argument("--bounding-box", type=json.loads, required=True)
    parser.add_argument(
        "--max-coordinate-uncertainty-in-meters", type=float, required=True
    )
    parser.add_argument("--minimum-class-records", type=int, required=True)
    parser.add_argument(
        "--strict-lifeform-filter", type=json.loads, required=True
    )
    parser.add_argument("--spatial-grid-size", type=float, required=True)
    parser.add_argument("--spatial-crs", type=int, required=True)
    parser.add_argument("--spatial-buffer-distance", type=float, required=True)
    parser.add_argument("--test-size", type=float, required=True)
    parser.add_argument("--train-fold-count", type=int, required=True)
    parser.add_argument("--random-state", type=int, required=True)
    options = parser.parse_args(argv)
    if not isinstance(options.strict_lifeform_filter, bool):
        parser.error("--strict-lifeform-filter must be true or false")
    if options.train_fold_count < MIN_CLASS_FOLDS + 1:
        parser.error(
            "--train-fold-count must reserve a validation fold "
            "and at least two teacher folds"
        )
    if options.spatial_buffer_distance < 0:
        parser.error("--spatial-buffer-distance must be nonnegative")
    bounds = options.bounding_box
    if bounds is not None and (
        not isinstance(bounds, dict)
        or set(bounds) - {"lon_min", "lon_max", "lat_min", "lat_max"}
    ):
        parser.error("--bounding-box expects a JSON object of lon/lat bounds")
    if bounds and any(isinstance(value, bool) for value in bounds.values()):
        parser.error("--bounding-box cannot contain boolean coordinates")
    return options


def _configure_logging(
    package: logging.Logger, handlers: list[logging.Handler]
) -> None:
    """Use only the experiment handlers for this command."""
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in handlers:
        handler.setFormatter(formatter)
    package.handlers = handlers
    package.setLevel(logging.INFO)
    package.propagate = False


def main(argv: list[str] | None = None) -> None:
    """Mirror preparation logs to stderr and this experiment only."""
    options = _parse_args(argv)
    package = logging.getLogger("datapreparation")
    level, propagate = package.level, package.propagate
    previous_handlers = package.handlers
    handlers: list[logging.Handler] = [
        logging.StreamHandler(),
        logging.FileHandler(options.run_dir / "clean.log", encoding="utf-8"),
    ]
    try:
        _configure_logging(package, handlers)
        try:
            prepare(options)
        except Exception as error:
            logger.exception("Preparation failed in %s", options.run_dir)
            # 命令行已输出堆栈, 避免再次打印。调用方仍可捕获原异常。
            if __name__ == "__main__":
                raise SystemExit(1) from error
            raise
    finally:
        package.handlers = previous_handlers
        package.setLevel(level)
        package.propagate = propagate
        for handler in handlers:
            handler.close()


if __name__ == "__main__":
    main()
