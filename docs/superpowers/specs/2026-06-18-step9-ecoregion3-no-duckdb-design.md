# Step9 Ecoregion3 No-DuckDB Design

## Goal

Update only `datapreparation/step9_tag_ecoregion3.py` so it preserves the
current Step9 Ecoregion3 output contract without using DuckDB.

The script continues to process yearly GBIF parquet files and write one parquet
file per `ECO_NAME`. It must not modify `datapreparation/step9_tag_ecoregion.py`
or `datapreparation/step9_tag_ecoregion2.py`.

The production path will use GeoPandas/Shapely for ecoregion geometry handling
and PyArrow for parquet reads and writes.

## Inputs And Outputs

Inputs:

- `sync/GBIF_format/global_<year>.parquet`
- `sync/GISData/Ecoregions2017.shp`

Default configured years:

- `TARGET_YEARS = (2024,)`

Each year run deletes and recreates:

- `sync/step9_tagged_ecoregion/<year>/`

Output files:

- `sync/step9_tagged_ecoregion/<year>/<safe_ECO_NAME>.parquet`

Each output parquet contains exactly these columns, in this order:

- `id`
- `decimalLongitude`
- `decimalLatitude`
- `ECO_NAME`

The output does not include `BIOME_NAME`, `REALM`, tile metadata, row-batch
metadata, geometry, or bounding-box columns.

## Ecoregion Semantics

The script reads `Ecoregions2017.shp` with GeoPandas and keeps the `ECO_NAME`
and geometry columns needed for tagging.

Rows sharing the same `ECO_NAME` are grouped into one ecoregion geometry. The
grouped geometry is built from the original geometries without simplification.

Processing iterates over grouped `ECO_NAME` values in stable sorted order. For
each ecoregion, the final label decision is a Shapely strict `within` predicate:
the point must be inside the grouped ecoregion geometry. Boundary points are not
tagged. No fallback to covers, intersects, buffering, or nearest-neighbor logic
is part of this design.

Different `ECO_NAME` geometries may overlap. If they do, the same point `id` may
appear in multiple output files. The script does not enforce one global
ecoregion per point.

## Parquet Candidate Filtering

The script must not load the entire yearly point parquet into memory.

For each ecoregion, the script computes the grouped geometry bounds:

- minimum longitude
- minimum latitude
- maximum longitude
- maximum latitude

It then reads candidate points from the yearly parquet with PyArrow, projecting
only:

- `id`
- `decimalLongitude`
- `decimalLatitude`

The PyArrow read uses a bounding-box filter equivalent to:

```python
[
    ("decimalLongitude", ">=", min_lon),
    ("decimalLongitude", "<=", max_lon),
    ("decimalLatitude", ">=", min_lat),
    ("decimalLatitude", "<=", max_lat),
]
```

PyArrow can use partition metadata or parquet row-group statistics when
available. The design only relies on the semantic guarantee that rows outside
the bounding box are excluded from the returned table; it does not assume every
irrelevant row group can be skipped on disk.

After the bbox-filtered candidate table is read, the script filters out null and
out-of-range coordinates, constructs Shapely points, applies the strict
`within` predicate against the single grouped ecoregion geometry, and writes
only matching rows.

## Year Processing Flow

For each configured year:

1. Validate that the yearly parquet exists and contains `id`,
   `decimalLongitude`, and `decimalLatitude`.
2. Validate that the ecoregion file exists and contains `ECO_NAME` and geometry.
3. Delete and recreate `sync/step9_tagged_ecoregion/<year>/`.
4. Read and group ecoregion geometries by `ECO_NAME`.
5. Validate output filenames derived from all grouped `ECO_NAME` values.
6. Iterate over grouped `ECO_NAME` values in sorted order.
7. For each ecoregion, use its bbox to read candidate points from the yearly
   parquet with PyArrow.
8. Apply the final Shapely `within` geometry predicate to candidate points.
9. Write matching rows to `<safe_ECO_NAME>.parquet`.
10. If one ecoregion has zero matching points, leave no parquet file for it.
11. If the year produces no output files, complete the year and log that no
    ecoregion outputs were written.

## Filename Rules

The output filename is derived from raw `ECO_NAME`:

- replace every run of non-alphanumeric characters with `_`;
- trim leading and trailing `_`;
- append `.parquet`.

Examples:

- `Eastern Arc Forests` -> `Eastern_Arc_Forests.parquet`
- `A/B (test), zone` -> `A_B_test_zone.parquet`

If the sanitized filename stem is empty, the script fails before writing output.

If two different `ECO_NAME` values sanitize to the same filename stem, the
script fails before writing output. It must not silently overwrite one
ecoregion output with another.

## Module Shape

The script follows repository preprocessing-script conventions:

- short Chinese top comment block;
- module-level configuration constants after imports;
- no command-line arguments;
- no hidden user-adjustable constants inside function bodies;
- independent module with no imports from other Step9 variants.

Expected user-configurable constants:

- `PROJECT_ROOT`
- `INPUT_DIR`
- `OUTPUT_DIR`
- `ECOREGION_SHAPEFILE`
- `TARGET_YEARS`
- `INPUT_FILE_TEMPLATE`

The previous DuckDB-specific constants and helpers are removed or replaced with
GeoPandas/Shapely/PyArrow equivalents.

Key helpers:

- `build_input_files()`
- `build_year_output_dir()`
- `reset_year_output_dir()`
- `safe_ecoregion_filename()`
- `validate_ecoregion_filenames()`
- `validate_parquet_columns()`
- `load_grouped_ecoregions()`
- `read_candidate_points()`
- `filter_points_within_ecoregion()`
- `write_ecoregion_result()`
- `process_ecoregion()`
- `process_year_file()`
- `main()`

## Dependencies

The mapping conda environment may be updated during implementation with:

```bash
conda install -n mapping -c conda-forge geopandas shapely pyogrio
```

Conda may also install or update transitive geospatial dependencies such as
`pyproj`, `fiona`, or GDAL packages.

The module should continue using existing `pyarrow` and may use pandas only as a
local table-conversion helper after PyArrow has already bbox-filtered candidate
points. The production path must not import or use DuckDB.

## Validation And Errors

The script fails early for:

- missing input directory;
- missing configured yearly parquet file;
- missing ecoregion file;
- missing required parquet columns;
- missing required ecoregion columns;
- empty sanitized `ECO_NAME` filename;
- sanitized filename collisions.

Coordinate nulls and out-of-range coordinates are filtered out before the final
Shapely predicate. They are not fatal input errors.

An ecoregion with zero matching points is not an error and does not leave an
output parquet file.

## Logging

Logs should report:

- configured year being processed;
- grouped ecoregion count;
- each ecoregion candidate row count after bbox filtering;
- each ecoregion output path and row count when a file is written;
- each ecoregion skipped because it has zero matches;
- final yearly output file count.

Raw yearly point counts are optional because counting a parquet file can require
extra metadata or scans and is not needed for correctness.

## Tests

Update `tests/test_step9_tag_ecoregion3.py` so it no longer depends on DuckDB.

Focused tests should cover:

- `safe_ecoregion_filename()` sanitizes spaces, punctuation, path separators,
  and parentheses;
- sanitized empty names fail;
- sanitized filename collisions fail;
- input parquet validation requires `id`, `decimalLongitude`, and
  `decimalLatitude`;
- candidate point reads project only the three required point columns;
- candidate point reads apply the ecoregion bbox filter;
- null and out-of-range coordinates are excluded before geometry matching;
- multiple rows with the same `ECO_NAME` are grouped into one geometry;
- one ecoregion output has exactly the four-column output contract;
- strict `within` excludes a polygon boundary point and includes an interior
  point;
- zero-match ecoregions leave no parquet file;
- year output directory reset removes stale Step9 files;
- `main()` runs against tiny synthetic inputs for one configured year.

Verification commands:

```bash
conda run -n mapping python -m pytest tests/test_step9_tag_ecoregion3.py
conda run -n mapping python -m ruff check datapreparation/step9_tag_ecoregion3.py tests/test_step9_tag_ecoregion3.py
conda run -n mapping python -m py_compile datapreparation/step9_tag_ecoregion3.py
```
