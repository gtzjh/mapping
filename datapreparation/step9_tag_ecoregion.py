"""按 Ecoregions2017 为 Step4 年度点位数据标注生态区.

用途:
  按 ECO_NAME 分组,为 Step4 最终清洗年度点位数据标注生态区名称。
流程:
  1. 每年重建 .tmp/<year> 临时目录,仅读取 id、decimalLongitude、
     decimalLatitude 三列。
  2. 使用 GeoPandas 读取生态区数据,并按 ECO_NAME 合并原始几何。
  3. 逐个 ECO_NAME,用生态区 bbox 过滤 Parquet,读取候选点。
  4. 过滤缺失或越界坐标,再用 Shapely within 判断点是否位于生态区内。
  5. 有命中的生态区写入临时 <safe_ECO_NAME>.parquet,空结果不保留文件。
  6. 临时文件全部完成后,用 pandas 汇总去重并关联 BIOME_NAME、REALM。
输入目录与命名:
  sync/step4_clean/global_<year>.parquet,年份由 TARGET_YEARS 指定。
输出目录与命名:
  临时文件位于 sync/step9_tag_ecoregion/.tmp/<year>/,
  文件名为 <safe_ECO_NAME>.parquet;
  最终文件 sync/step9_tag_ecoregion/global_<year>.parquet。
可配置参数:
  输入/输出路径、生态区文件路径、TARGET_YEARS;
  年度输入和最终输出文件名模板。
重要说明:
  年度汇总使用 pandas 读取临时 parquet,按 id+ECO_NAME 去重并关联属性;
  空间标注不全量读取年度 Parquet;边界点按 within 语义不标注;
  最终列为 id、decimalLongitude、decimalLatitude、ECO_NAME、
  BIOME_NAME、REALM。
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import json
import logging
from pathlib import Path
import re
import shutil

import geopandas as gpd
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

# Project root used to resolve default sync/ input and output paths.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Yearly GBIF parquet directory; names use INPUT_FILE_TEMPLATE.
INPUT_DIR = PROJECT_ROOT / "sync" / "step4_clean"
# Directory where per-year ecoregion parquet folders are recreated.
OUTPUT_DIR = PROJECT_ROOT / "sync" / "step9_tag_ecoregion"
# Root of yearly directories holding temporary ecoregion parquet files.
TEMP_OUTPUT_DIR = OUTPUT_DIR / ".tmp"
# Source Ecoregions2017 file; must contain ECO_NAME geometries.
ECOREGION_SHAPEFILE = PROJECT_ROOT / "sync" / "GISData" / "Ecoregions2017.shp"
# Years to process; defaults to the 2024 global GBIF file.
TARGET_YEARS = (2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025)
# Yearly input filename pattern; must include the {year} placeholder.
INPUT_FILE_TEMPLATE = "global_{year}.parquet"
# Final yearly parquet name; must include the {year} placeholder.
FINAL_OUTPUT_FILE_TEMPLATE = "global_{year}.parquet"
ID_COLUMN = "id"
LONGITUDE_COLUMN = "decimalLongitude"
LATITUDE_COLUMN = "decimalLatitude"
ECO_NAME_COLUMN = "ECO_NAME"
BIOME_NAME_COLUMN = "BIOME_NAME"
REALM_COLUMN = "REALM"
POINT_INPUT_COLUMNS = (ID_COLUMN, LONGITUDE_COLUMN, LATITUDE_COLUMN)
OUTPUT_COLUMNS = (
    ID_COLUMN,
    LONGITUDE_COLUMN,
    LATITUDE_COLUMN,
    ECO_NAME_COLUMN,
)
FINAL_OUTPUT_COLUMNS = (
    ID_COLUMN,
    LONGITUDE_COLUMN,
    LATITUDE_COLUMN,
    ECO_NAME_COLUMN,
    BIOME_NAME_COLUMN,
    REALM_COLUMN,
)
ECOREGION_ATTRIBUTE_COLUMNS = (
    ECO_NAME_COLUMN,
    BIOME_NAME_COLUMN,
    REALM_COLUMN,
)

MIN_LONGITUDE = -180.0
MAX_LONGITUDE = 180.0
MIN_LATITUDE = -90.0
MAX_LATITUDE = 90.0

LOGGER = logging.getLogger(__name__)


def configure_logging(
    log_format: str = "{asctime} {levelname} {message}",
) -> logging.Logger:
    """Configure and return the Step9 console logger."""
    logger = logging.getLogger(__name__)
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter(
        log_format,
        datefmt="%Y-%m-%d %H:%M:%S",
        style="{",
    )
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def safe_ecoregion_filename(eco_name: str) -> str:
    """Build a safe parquet filename from an ecoregion name."""
    if not isinstance(eco_name, str):
        raise TypeError(f"ECO_NAME must be str: {eco_name!r}")
    stem = re.sub(r"[^0-9A-Za-z]+", "_", eco_name).strip("_")
    if not stem:
        raise ValueError(
            f"ECO_NAME does not produce a safe filename: {eco_name!r}"
        )
    return f"{stem}.parquet"


def validate_ecoregion_filenames(eco_names: Iterable[str]) -> None:
    """Reject ecoregion names that map to the same filename."""
    seen: dict[str, str] = {}
    for eco_name in eco_names:
        filename = safe_ecoregion_filename(eco_name)
        existing = seen.get(filename)
        if existing is not None and existing != eco_name:
            raise ValueError(
                "ECO_NAME values produce the same output filename: "
                f"{existing!r}, {eco_name!r} -> {filename!r}"
            )
        seen[filename] = eco_name


def build_year_output_dir(output_dir: Path, year: int) -> Path:
    """Build the output directory for one year."""
    if not isinstance(year, int):
        raise ValueError(f"year must be an int: {year!r}")
    return Path(output_dir) / str(year)


def build_year_temp_output_dir(output_dir: Path, year: int) -> Path:
    """Build the temporary output directory for one year."""
    if not isinstance(year, int):
        raise ValueError(f"year must be an int: {year!r}")
    return Path(output_dir) / ".tmp" / str(year)


def build_year_final_output_file(
    output_dir: Path,
    year: int,
    final_output_file_template: str = FINAL_OUTPUT_FILE_TEMPLATE,
) -> Path:
    """Build the final parquet path for one year."""
    if not isinstance(year, int):
        raise ValueError(f"year must be an int: {year!r}")
    if "{year}" not in final_output_file_template:
        raise ValueError("final_output_file_template must include {year}")
    return Path(output_dir) / final_output_file_template.format(year=year)


def build_input_files(
    input_dir: Path = INPUT_DIR,
    target_years: Sequence[int] = TARGET_YEARS,
    input_file_template: str = INPUT_FILE_TEMPLATE,
) -> dict[int, Path]:
    """Map target years to their input parquet paths."""
    if "{year}" not in input_file_template:
        raise ValueError("input_file_template must include {year}")

    files: dict[int, Path] = {}
    for year in target_years:
        if not isinstance(year, int):
            raise ValueError(f"target year must be an int: {year!r}")
        files[year] = Path(input_dir) / input_file_template.format(year=year)
    return files


def reset_year_output_dir(year_output_dir: Path) -> None:
    """Recreate the temporary output directory for one year."""
    if year_output_dir.exists():
        if not year_output_dir.is_dir():
            raise NotADirectoryError(
                "Step9 Ecoregion3 year output path is not a directory: "
                f"{year_output_dir}"
            )
        shutil.rmtree(year_output_dir)
    year_output_dir.mkdir(parents=True, exist_ok=True)


def get_parquet_columns(input_file: Path) -> tuple[str, ...]:
    """Read column names from an existing parquet file."""
    if not input_file.is_file():
        raise FileNotFoundError(f"Input parquet file not found: {input_file}")
    return tuple(pq.read_schema(input_file).names)


def validate_parquet_columns(
    input_file: Path,
    required_columns: Sequence[str] = POINT_INPUT_COLUMNS,
) -> None:
    """Check that a parquet file contains all required columns."""
    columns = set(get_parquet_columns(input_file))
    missing_columns = tuple(
        column for column in required_columns if column not in columns
    )
    if missing_columns:
        raise ValueError(
            f"Parquet file {input_file} is missing required columns: "
            f"{', '.join(missing_columns)}"
        )


def _read_geojson_ecoregions(ecoregion_file: Path) -> gpd.GeoDataFrame:
    data = json.loads(Path(ecoregion_file).read_text(encoding="utf-8"))
    rows = []
    geometries = []
    for feature in data.get("features", []):
        properties = feature.get("properties", {})
        geometry = feature.get("geometry")
        rows.append(dict(properties))
        geometries.append(shape(geometry))
    return gpd.GeoDataFrame(rows, geometry=geometries)


def read_ecoregion_attributes(
    ecoregion_file: Path,
) -> pd.DataFrame:
    """Read unique ecoregion attributes and reject conflicts."""
    if not Path(ecoregion_file).is_file():
        raise FileNotFoundError(f"Ecoregion file not found: {ecoregion_file}")

    try:
        attributes = gpd.read_file(ecoregion_file, ignore_geometry=True)
    except ImportError:
        if Path(ecoregion_file).suffix.lower() not in {".geojson", ".json"}:
            raise
        attributes = _read_geojson_ecoregions(ecoregion_file).drop(
            columns="geometry",
            errors="ignore",
        )

    missing_columns = tuple(
        column
        for column in ECOREGION_ATTRIBUTE_COLUMNS
        if column not in attributes.columns
    )
    if missing_columns:
        raise ValueError(
            f"Ecoregion file {ecoregion_file} is missing required columns: "
            f"{', '.join(missing_columns)}"
        )
    deduplicated_attributes = (
        attributes.loc[:, list(ECOREGION_ATTRIBUTE_COLUMNS)]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    attribute_counts = deduplicated_attributes.groupby(ECO_NAME_COLUMN).size()
    conflicting_names = tuple(attribute_counts[attribute_counts > 1].index)
    if conflicting_names:
        raise ValueError(
            "Ecoregion attributes have conflicting BIOME_NAME or REALM values "
            f"for ECO_NAME values: {', '.join(map(str, conflicting_names))}"
        )
    return deduplicated_attributes


def validate_ecoregion_attribute_columns(
    ecoregion_file: Path,
    required_columns: Sequence[str] = ECOREGION_ATTRIBUTE_COLUMNS,
) -> None:
    """Check that ecoregion attributes contain the required columns."""
    columns = set(read_ecoregion_attributes(ecoregion_file).columns)
    missing_columns = tuple(
        column for column in required_columns if column not in columns
    )
    if missing_columns:
        raise ValueError(
            f"Ecoregion file {ecoregion_file} is missing required columns: "
            f"{', '.join(missing_columns)}"
        )


def load_grouped_ecoregions(
    ecoregion_file: Path = ECOREGION_SHAPEFILE,
) -> gpd.GeoDataFrame:
    """Load and dissolve valid geometries by ecoregion name."""
    if not Path(ecoregion_file).is_file():
        raise FileNotFoundError(f"Ecoregion file not found: {ecoregion_file}")

    try:
        ecoregions = gpd.read_file(ecoregion_file)
    except ImportError:
        if Path(ecoregion_file).suffix.lower() not in {".geojson", ".json"}:
            raise
        ecoregions = _read_geojson_ecoregions(ecoregion_file)
    if ECO_NAME_COLUMN not in ecoregions.columns:
        raise ValueError(
            f"Ecoregion file {ecoregion_file} is missing required columns: "
            f"{ECO_NAME_COLUMN}"
        )
    if ecoregions.geometry.name not in ecoregions.columns:
        raise ValueError(
            f"Ecoregion file {ecoregion_file} is missing geometry"
        )

    selected = ecoregions[[ECO_NAME_COLUMN, ecoregions.geometry.name]].copy()
    if selected.geometry.name != "geometry":
        selected = selected.rename_geometry("geometry")
    selected = selected[
        selected[ECO_NAME_COLUMN].notna() & selected.geometry.notna()
    ]
    if selected.empty:
        raise ValueError(
            f"Ecoregion file {ecoregion_file} has no valid ecoregions after "
            f"filtering missing {ECO_NAME_COLUMN} or geometry values"
        )
    grouped = selected.dissolve(by=ECO_NAME_COLUMN, as_index=False)
    grouped = grouped[[ECO_NAME_COLUMN, "geometry"]]
    grouped = grouped.sort_values(ECO_NAME_COLUMN, kind="mergesort")
    return grouped.reset_index(drop=True)


def _bbox_filters(
    bounds: tuple[float, float, float, float],
) -> list[tuple[str, str, float]]:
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
    """Read point columns within the supplied bounding box."""
    table = pq.read_table(
        input_file,
        columns=list(POINT_INPUT_COLUMNS),
        filters=_bbox_filters(bounds),
    )
    return table.to_pandas()[list(POINT_INPUT_COLUMNS)]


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
    """Tag valid points strictly inside an ecoregion geometry."""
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


def build_ecoregion_output_file(year_output_dir: Path, eco_name: str) -> Path:
    """Build the temporary parquet path for an ecoregion."""
    return Path(year_output_dir) / safe_ecoregion_filename(eco_name)


def write_ecoregion_result(
    tagged_points: pd.DataFrame,
    output_file: Path,
) -> Path | None:
    """Write matching points or remove an empty result file."""
    tagged_points = tagged_points.loc[:, list(OUTPUT_COLUMNS)]
    if tagged_points.empty:
        output_file.unlink(missing_ok=True)
        return None

    output_file.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(tagged_points, preserve_index=False)
    pq.write_table(table, output_file)
    return output_file


def write_empty_year_global_table(output_file: Path) -> Path:
    """Write an empty yearly parquet with the final schema."""
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [
            pa.field(ID_COLUMN, pa.string()),
            pa.field(LONGITUDE_COLUMN, pa.float64()),
            pa.field(LATITUDE_COLUMN, pa.float64()),
            pa.field(ECO_NAME_COLUMN, pa.string()),
            pa.field(BIOME_NAME_COLUMN, pa.string()),
            pa.field(REALM_COLUMN, pa.string()),
        ]
    )
    empty_arrays = [pa.array([], type=field.type) for field in schema]
    pq.write_table(
        pa.Table.from_arrays(empty_arrays, schema=schema), output_file
    )
    return output_file


def read_year_temp_file(
    temp_file: Path, source_file_order: int
) -> pd.DataFrame:
    """Read a temporary parquet and record its stable source order."""
    frame = pd.read_parquet(temp_file, columns=list(OUTPUT_COLUMNS))
    frame = frame.loc[:, list(OUTPUT_COLUMNS)].copy()
    frame["_source_file_order"] = source_file_order
    frame["_source_row_number"] = range(len(frame))
    return frame


def write_year_global_table(
    temp_year_dir: Path,
    output_file: Path,
    ecoregion_shapefile: Path,
) -> Path:
    """Merge yearly points and attributes into a final parquet."""
    temp_year_dir = Path(temp_year_dir)
    output_file = Path(output_file)
    temp_files = tuple(sorted(temp_year_dir.glob("*.parquet")))
    attributes = read_ecoregion_attributes(ecoregion_shapefile)
    if not temp_files:
        LOGGER.info(
            "Writing empty Step9 Ecoregion3 yearly summary: %s",
            output_file,
        )
        return write_empty_year_global_table(output_file)

    LOGGER.info(
        "Starting Step9 Ecoregion3 yearly pandas summary: %s temp files",
        len(temp_files),
    )
    frames = [
        read_year_temp_file(temp_file, source_file_order=index)
        for index, temp_file in enumerate(temp_files)
    ]
    point_rows = pd.concat(frames, ignore_index=True)
    deduplicated_points = (
        point_rows.sort_values(
            ["_source_file_order", "_source_row_number"],
            kind="mergesort",
        )
        .drop_duplicates([ID_COLUMN, ECO_NAME_COLUMN], keep="first")
        .loc[:, list(OUTPUT_COLUMNS)]
    )
    final_points = (
        deduplicated_points.merge(
            attributes,
            on=ECO_NAME_COLUMN,
            how="left",
        )
        .sort_values([ID_COLUMN, ECO_NAME_COLUMN], kind="mergesort")
        .loc[:, list(FINAL_OUTPUT_COLUMNS)]
        .reset_index(drop=True)
    )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(final_points, preserve_index=False)
    pq.write_table(table, output_file)
    LOGGER.info("Wrote Step9 Ecoregion3 yearly summary: %s", output_file)
    return output_file


def process_ecoregion(
    input_file: Path,
    eco_name: str,
    geometry: BaseGeometry,
    year_output_dir: Path,
) -> Path | None:
    """Read, tag and write points for one ecoregion."""
    output_file = build_ecoregion_output_file(year_output_dir, eco_name)
    candidates = read_candidate_points(input_file, geometry.bounds)
    LOGGER.info(
        "Read Step9 Ecoregion3 bbox candidates: %s (%s rows)",
        eco_name,
        len(candidates),
    )
    tagged_points = filter_points_within_ecoregion(
        candidates, eco_name, geometry
    )
    result = write_ecoregion_result(tagged_points, output_file)
    if result is None:
        LOGGER.info(
            "Skipped Step9 Ecoregion3 ecoregion with zero matches: %s",
            eco_name,
        )
        return None

    LOGGER.info(
        "Wrote Step9 Ecoregion3 ecoregion tags: %s (%s rows)",
        result,
        len(tagged_points),
    )
    return result


def process_year_file(
    input_file: Path,
    year: int,
    output_dir: Path = OUTPUT_DIR,
    ecoregion_shapefile: Path = ECOREGION_SHAPEFILE,
) -> tuple[Path, ...]:
    """Tag one yearly point file and write its final summary."""
    temp_year_dir = build_year_temp_output_dir(output_dir, year)
    final_output_file = build_year_final_output_file(output_dir, year)
    validate_parquet_columns(input_file)
    grouped_ecoregions = load_grouped_ecoregions(ecoregion_shapefile)
    validate_ecoregion_attribute_columns(ecoregion_shapefile)
    eco_names = tuple(grouped_ecoregions[ECO_NAME_COLUMN])
    validate_ecoregion_filenames(eco_names)

    reset_year_output_dir(temp_year_dir)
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
            year_output_dir=temp_year_dir,
        )
        if output_file is not None:
            output_files.append(output_file)

    LOGGER.info(
        "Finished Step9 Ecoregion3 temporary files for "
        "year %s: %s output files",
        year,
        len(output_files),
    )
    final_file = write_year_global_table(
        temp_year_dir=temp_year_dir,
        output_file=final_output_file,
        ecoregion_shapefile=ecoregion_shapefile,
    )
    return (final_file,)


def main() -> list[Path]:
    """Tag all configured yearly files and return their output paths."""
    configure_logging()
    if not INPUT_DIR.is_dir():
        raise FileNotFoundError(f"Input directory not found: {INPUT_DIR}")
    if not ECOREGION_SHAPEFILE.is_file():
        raise FileNotFoundError(
            f"Ecoregion file not found: {ECOREGION_SHAPEFILE}"
        )

    input_files = build_input_files(
        input_dir=INPUT_DIR,
        target_years=TARGET_YEARS,
        input_file_template=INPUT_FILE_TEMPLATE,
    )
    missing_files = tuple(
        path for path in input_files.values() if not path.is_file()
    )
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
