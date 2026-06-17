# Step9 Ecoregion Batching Design

## Goal

Update `datapreparation/step9_tag_ecoregion.py` so each yearly GBIF parquet file is processed in fixed input-row batches instead of one full-file write.

The script must keep the current large-file safeguards:

- read only `id`, `decimalLongitude`, and `decimalLatitude` from GBIF parquet inputs;
- avoid pandas for the main data path;
- keep DuckDB spatial joins and the existing ecoregion lookup tables;
- keep the six-column output contract.

## Batch Semantics

Batch ranges are 1-based closed intervals over the current parquet scan order.

With `BATCH_SIZE = 10000`, a file with 25,003 rows produces:

- `1-10000`
- `10001-20000`
- `20001-25003`

The final batch uses the actual final row number. The script does not sort by `id` or any other column before batching. Batch boundaries are therefore valid for the current input file version and are not guaranteed to remain stable if the source parquet is rewritten.

Batching is based on input rows, not output rows. A batch output can contain fewer than `BATCH_SIZE` rows because points that do not intersect an ecoregion are still dropped by the existing inner join.

If a batch has zero matched rows after the spatial join, the script still writes an empty parquet file with the standard six-column schema. This makes output files correspond directly to processed input ranges.

## Inputs And Outputs

Inputs stay unchanged:

- `sync/GBIF_format/global_<year>.parquet`
- `sync/GISData/Ecoregions2017.shp`

Outputs move from one parquet per year to one directory per year:

- `sync/step9_tagged_ecoregion/<year>/rows_<start>_<end>.parquet`

The row numbers in filenames are zero-padded to 10 digits, for example:

- `sync/step9_tagged_ecoregion/2025/rows_0000000001_0000010000.parquet`
- `sync/step9_tagged_ecoregion/2025/rows_0000010001_0000020000.parquet`

The output columns remain exactly:

- `id`
- `decimalLongitude`
- `decimalLatitude`
- `ECO_NAME`
- `BIOME_NAME`
- `REALM`

## Year Directory Handling

Before processing a year, the script deletes the entire target year directory:

- `sync/step9_tagged_ecoregion/<year>/`

It then recreates the directory and writes all current batch outputs into it. This prevents stale batch files from previous runs or different `BATCH_SIZE` values from remaining in the output.

The deletion is limited to the configured year directory under `OUTPUT_DIR`. Other year directories are not touched.

Each individual batch write still uses the existing temporary-file-and-replace pattern. If a batch write fails, the partial temporary parquet is removed and no half-written final parquet is published. If a year fails halfway through, already completed batch files remain in that year's directory for inspection; the next run starts by deleting and rebuilding the year directory.

## DuckDB Query Design

For each configured year, the script materializes one narrow DuckDB temporary table from the yearly input parquet before processing batches. This one-time query assigns `row_number() OVER ()` once from the current parquet scan order while still selecting only the required point columns:

```sql
CREATE TEMP TABLE "step9_numbered_points_<stable_input_hash>" AS
SELECT
    "id",
    "decimalLongitude",
    "decimalLatitude",
    row_number() OVER () AS "step9_row_number"
FROM read_parquet(...)
```

The script then counts rows in the yearly input parquet with DuckDB, computes batch ranges from `BATCH_SIZE`, and runs each batch query against the already materialized numbered-points temp table. Batch queries must not re-run `row_number()` against the parquet:

```sql
WITH points AS (
    SELECT
        "id",
        "decimalLongitude",
        "decimalLatitude"
    FROM "step9_numbered_points_<stable_input_hash>"
    WHERE "step9_row_number" BETWEEN <start_row> AND <end_row>
)
SELECT
    p."id",
    p."decimalLongitude",
    p."decimalLatitude",
    g."ECO_NAME",
    l."BIOME_NAME",
    l."REALM"
FROM points AS p
INNER JOIN "ecoregion_geom" AS g
    ON ST_Intersects(g."geom", ST_Point(p."decimalLongitude", p."decimalLatitude"))
INNER JOIN "ecoregion_lookup" AS l
    ON g."ECO_NAME" = l."ECO_NAME"
```

After each year finishes or fails, the yearly numbered-points temp table is dropped before moving to the next configured year. This prevents multi-year runs on one DuckDB connection from accumulating large temp tables.

The existing `SPATIAL_JOIN` and parquet projection plan checks remain required, but they apply at different stages. Projection validation applies to the one-time numbered-points creation query and should still allow only the three GBIF point columns from the parquet scan; the generated row-number column is not a parquet input column. Spatial join validation applies to the batch join query that reads from the numbered temp table.

## Module Shape

Add a module-level user configuration constant:

- `BATCH_SIZE = 10000`

Do not add CLI arguments.

Keep the no-argument `main()` flow:

1. Configure terminal logging.
2. Build input files from `TARGET_YEARS` and `INPUT_FILE_TEMPLATE`.
3. Create the DuckDB connection and ecoregion temp tables once.
4. For each configured year, process the yearly input file into its year output directory.

The implementation can return generated batch paths from helper functions or `main()` for testability, but return values are not the user-facing contract. Terminal logs are sufficient for normal use; no log file should be added.

Expected helper responsibilities:

- `count_parquet_rows(con, input_file)`: count yearly input rows.
- `build_row_batches(total_rows, batch_size)`: return `(start_row, end_row)` 1-based closed ranges.
- `build_batch_output_file(year_output_dir, start_row, end_row)`: return the zero-padded batch parquet path.
- `build_year_output_dir(output_dir, year)`: validate a plain integer year and return the safe year output directory under `OUTPUT_DIR`.
- `reset_year_output_dir(year_output_dir)`: delete and recreate the target year directory.
- `build_numbered_points_query(input_file)`: build the one-time narrow parquet scan that assigns stable yearly row numbers.
- `create_numbered_points_table(con, input_file)`: materialize the yearly numbered-points temp table and validate parquet projection.
- `drop_numbered_points_table(con, input_file)`: drop the yearly numbered-points temp table after success or failure.
- `build_tagged_ecoregion_query(input_file, start_row, end_row)`: build the batch query.
- `process_year_file(...)`: validate the year output directory, reset it, validate the input, create the numbered temp table, count rows, process all batches, drop the numbered temp table in `finally`, and log progress.

## Validation And Errors

The existing failure conditions remain:

- missing input directory;
- missing configured yearly parquet file;
- missing ecoregion shapefile;
- missing required shapefile columns;
- non-unique `ECO_NAME`;
- missing required point columns;
- query output contract mismatch;
- missing `SPATIAL_JOIN` in the plan;
- unexpected parquet projection columns.

New validation:

- `BATCH_SIZE` must be a positive integer.
- Batch ranges must be valid 1-based closed intervals.

An empty yearly input file produces no batch files after the year directory is reset. This is distinct from a non-empty batch with zero spatial matches, which still writes an empty parquet.

## Tests And Verification

Update `tests/test_step9_tag_ecoregion.py` with focused tests for:

- `build_row_batches()` returns expected ranges for 25,003 rows and a 10,000-row batch size;
- `build_row_batches()` returns no ranges for zero rows;
- invalid batch size raises a clear error;
- `build_batch_output_file()` creates `rows_0000000001_0000010000.parquet`;
- the batch SQL keeps the three-column parquet projection and includes row-number filtering;
- processing a single batch only emits points from that input row range;
- a zero-match non-empty batch writes an empty parquet with the six-column schema;
- yearly processing deletes an existing year directory before writing new batch files;
- `main()` still processes only configured `TARGET_YEARS` and now writes under `OUTPUT_DIR/<year>/`.

Verification commands:

```bash
conda run -n mapping python -m pytest tests/test_step9_tag_ecoregion.py
conda run -n mapping python -m ruff check datapreparation/step9_tag_ecoregion.py tests/test_step9_tag_ecoregion.py
conda run -n mapping python -m py_compile datapreparation/step9_tag_ecoregion.py
```

Do not run the real full Step9 job unless explicitly requested.
