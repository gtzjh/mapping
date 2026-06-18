# Step9 Ecoregion3 Per-Ecoregion Design

## Goal

Create `datapreparation/step9_tag_ecoregion3.py` as an independent third Step9
preprocessing script. It tags yearly GBIF point parquet files with terrestrial
ecoregion names by iterating directly over `Ecoregions2017.shp` `ECO_NAME`
groups.

This version must not modify `datapreparation/step9_tag_ecoregion.py` or
`datapreparation/step9_tag_ecoregion2.py`. It writes to the same Step9 output
root and may replace results from earlier Step9 variants for the processed year.

The production data path uses DuckDB spatial. It must not use GeoPandas or
pandas in the main processing path.

## Inputs And Outputs

Inputs:

- `sync/GBIF_format/global_<year>.parquet`
- `sync/GISData/Ecoregions2017.shp`

Default configured years:

- `TARGET_YEARS = (2024,)`

The point-side parquet scan must project only these columns:

- `id`
- `decimalLongitude`
- `decimalLatitude`

Each year run deletes and recreates:

- `sync/step9_tagged_ecoregion/<year>/`

Output files:

- `sync/step9_tagged_ecoregion/<year>/<safe_ECO_NAME>.parquet`

Output parquet files contain exactly these columns, in this order:

- `id`
- `decimalLongitude`
- `decimalLatitude`
- `ECO_NAME`

The output does not include `BIOME_NAME`, `REALM`, tile metadata, row-batch
metadata, geometry, or bounding-box columns.

## Ecoregion Semantics

The script reads `Ecoregions2017.shp` and creates a yearly temporary ecoregion
table grouped by `ECO_NAME`.

If multiple shapefile rows share one `ECO_NAME`, their original geometries are
merged into one geometry for that `ECO_NAME`. The geometry must not be simplified
by default.

Processing iterates over the grouped `ECO_NAME` values in stable sorted order.
For each ecoregion, the script tests every valid yearly point against the full
grouped ecoregion geometry.

The final point-in-polygon predicate must be:

```sql
ST_Within(ST_Point(decimalLongitude, decimalLatitude), ecoregion_geom)
```

The design intentionally does not use per-ecoregion bounding boxes to prefilter
points. The full grouped ecoregion geometry is the spatial predicate used for
the label decision.

Boundary points are treated as not tagged. No fallback to `ST_Covers`,
`ST_Intersects`, or boundary buffering is part of this design.

If different `ECO_NAME` geometries overlap, the same point `id` may appear in
multiple output files. The script does not enforce one global ecoregion per
point.

## Year Processing Flow

For each configured year:

1. Validate that the yearly parquet exists and contains `id`,
   `decimalLongitude`, and `decimalLatitude`.
2. Delete and recreate `sync/step9_tagged_ecoregion/<year>/`.
3. Create a temporary yearly point table by reading only the three required
   point columns.
4. Filter the temporary point table to valid coordinates:
   - longitude is not null and is between `-180` and `180`;
   - latitude is not null and is between `-90` and `90`.
5. Create the yearly temporary grouped ecoregion table from
   `Ecoregions2017.shp`.
6. Validate output filenames derived from all `ECO_NAME` values.
7. Iterate over grouped `ECO_NAME` values.
8. For each ecoregion, write matching point rows to
   `<safe_ECO_NAME>.parquet`.
9. If one ecoregion has zero matching points, leave no parquet file for it.
10. If the year produces no output files, complete the year and log that no
    ecoregion outputs were written.

The yearly ecoregion table is rebuilt for each year. No persistent DuckDB cache
is part of this design.

## Filename Rules

The output filename is derived from the raw `ECO_NAME`:

- replace every run of non-alphanumeric characters with `_`;
- trim leading and trailing `_`;
- append `.parquet`.

Examples:

- `Eastern Arc Forests` -> `Eastern_Arc_Forests.parquet`
- `A/B (test), zone` -> `A_B_test_zone.parquet`

If the sanitized filename stem is empty, the script fails before writing output.

If two different `ECO_NAME` values sanitize to the same filename stem, the script
fails before writing output. It must not silently overwrite one ecoregion output
with another.

No stable numeric prefix such as `eco_0001_` is used.

## Module Shape

The script follows the repository preprocessing-script conventions:

- short Chinese top comment block;
- module-level configuration constants after imports;
- no command-line arguments;
- no hidden user-adjustable constants inside function bodies;
- DuckDB connection configured with `threads`, `memory_limit`,
  `temp_directory`, and `preserve_insertion_order = false`;
- spatial extension loaded through DuckDB.

Expected user-configurable constants:

- `PROJECT_ROOT`
- `INPUT_DIR`
- `OUTPUT_DIR`
- `ECOREGION_SHAPEFILE`
- `TARGET_YEARS`
- `INPUT_FILE_TEMPLATE`
- `DUCKDB_TEMP_DIR`
- `DUCKDB_THREADS`
- `DUCKDB_MEMORY_LIMIT`
- `DUCKDB_PRESERVE_INSERTION_ORDER`

Key helpers:

- `create_duckdb_connection()`
- `build_input_files()`
- `build_year_output_dir()`
- `reset_year_output_dir()`
- `create_year_points_table()`
- `create_year_ecoregion_table()`
- `iter_ecoregion_names()`
- `safe_ecoregion_filename()`
- `validate_ecoregion_filenames()`
- `build_tagged_ecoregion_query()`
- `copy_ecoregion_result()`
- `process_ecoregion()`
- `process_year_file()`
- `main()`

## Validation And Errors

The script fails early for:

- missing input directory;
- missing configured yearly parquet file;
- missing ecoregion shapefile;
- missing required parquet columns;
- missing required ecoregion columns;
- empty sanitized `ECO_NAME` filename;
- sanitized filename collisions.

Coordinate nulls and out-of-range coordinates are filtered out when building the
yearly point table. They are not treated as fatal input errors.

An ecoregion with zero matching points is not an error and does not leave an
output parquet file.

## Logging

Logs should report:

- configured year being processed;
- raw input point row count;
- valid coordinate point row count;
- grouped ecoregion count;
- each ecoregion output path and row count when a file is written;
- each ecoregion skipped because it has zero matches;
- final yearly output file count.

## Tests

Add focused tests in `tests/test_step9_tag_ecoregion3.py` for:

- `safe_ecoregion_filename()` sanitizes spaces, punctuation, path separators,
  and parentheses;
- sanitized empty names fail;
- sanitized filename collisions fail;
- yearly point table projects only `id`, `decimalLongitude`, and
  `decimalLatitude`;
- yearly point table filters null and out-of-range coordinates;
- ecoregion table groups multiple geometries with the same `ECO_NAME`;
- one ecoregion output has exactly the four-column output contract;
- `ST_Within` excludes a polygon boundary point and includes an interior point;
- zero-match ecoregions leave no parquet file;
- year output directory reset removes stale `rows_*.parquet` and
  `tile_*.parquet` files;
- `main()` runs against tiny synthetic inputs for one configured year.

Verification commands:

```bash
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m pytest tests/test_step9_tag_ecoregion3.py'
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m ruff check datapreparation/step9_tag_ecoregion3.py tests/test_step9_tag_ecoregion3.py'
conda run -n mapping bash -lc 'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"; python -m py_compile datapreparation/step9_tag_ecoregion3.py'
```
