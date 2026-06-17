# Step9 Ecoregion Tagging Design

## Goal

Implement `datapreparation/step9_tag_ecoregion.py` as an independent preprocessing script that tags GBIF point records with terrestrial ecoregion attributes from `sync/GISData/Ecoregions2017.shp`.

The script must be designed for large parquet inputs. Each yearly parquet file may contain more than ten million rows, so the point side must stay narrow and stream through DuckDB rather than being loaded into pandas or materialized as a wide temporary table.

## Inputs And Outputs

Inputs:

- `sync/GBIF_format/*.parquet`
- `sync/GISData/Ecoregions2017.shp`

The GBIF parquet scan must read only these columns:

- `id`
- `decimalLongitude`
- `decimalLatitude`

The ecoregion shapefile fields used by the script are:

- `ECO_NAME`
- `BIOME_NAME`
- `REALM`
- `geom`

Outputs:

- `sync/step9_tagged_ecoregion/[input_file_name].parquet`

Each output parquet must contain exactly these columns, in this order:

- `id`
- `decimalLongitude`
- `decimalLatitude`
- `ECO_NAME`
- `BIOME_NAME`
- `REALM`

Output files with the same name are overwritten. Output row order does not need to match input row order.

## Spatial Semantics

The spatial predicate is `ST_Intersects`, so points on polygon boundaries are considered matched.

The spatial join only assigns `ECO_NAME`. After that, `BIOME_NAME` and `REALM` are attached through a small `ECO_NAME` lookup table. This follows the hierarchy in `Ecoregions2017.shp`: `ECO_NAME` is the finest level, and each `ECO_NAME` maps to one `BIOME_NAME` and one `REALM`.

Points that do not intersect an ecoregion polygon are dropped through the inner join. The design does not add special handling for a point intersecting multiple ecoregion polygons.

## DuckDB Execution Design

The script uses one DuckDB connection for the run. On startup it loads the `spatial` extension and creates two small temporary tables:

- `ecoregion_geom`: `ECO_NAME`, `geom`
- `ecoregion_lookup`: `ECO_NAME`, `BIOME_NAME`, `REALM`

For each input parquet file, the script builds a query shaped like:

```sql
WITH points AS (
    SELECT
        "id",
        "decimalLongitude",
        "decimalLatitude"
    FROM read_parquet(?)
)
SELECT
    p."id",
    p."decimalLongitude",
    p."decimalLatitude",
    g."ECO_NAME",
    l."BIOME_NAME",
    l."REALM"
FROM points AS p
INNER JOIN ecoregion_geom AS g
    ON ST_Intersects(g."geom", ST_Point(p."decimalLongitude", p."decimalLatitude"))
INNER JOIN ecoregion_lookup AS l
    ON g."ECO_NAME" = l."ECO_NAME"
```

The query is written directly through `COPY (...) TO ... (FORMAT PARQUET)`.

The script must not use `SELECT *` on GBIF parquet inputs. The explicit three-column projection is required so DuckDB can apply parquet projection pushdown and avoid reading unused GBIF columns.

## Low-Memory Safeguards

The DuckDB connection should be configured for large inputs:

- `temp_directory = sync/.duckdb_tmp`
- configurable `DUCKDB_THREADS`
- configurable `DUCKDB_MEMORY_LIMIT`
- `preserve_insertion_order = false`

Before running the full file-processing loop, the script should run `EXPLAIN` on the core query for a real or representative input file. If the plan does not contain `SPATIAL_JOIN`, the script must stop before processing large files. This prevents accidental execution through an inefficient cross join and filter plan.

The plan check should also verify that `READ_PARQUET` projects only:

- `id`
- `decimalLongitude`
- `decimalLatitude`

This check is a guardrail against future edits that accidentally read all parquet columns.

## Validation And Errors

The script should fail early when:

- the input directory does not exist;
- no parquet files match the configured pattern;
- the ecoregion shapefile does not exist;
- the shapefile is missing `ECO_NAME`, `BIOME_NAME`, `REALM`, or `geom`;
- `ECO_NAME` is not unique in the shapefile;
- an input parquet file is missing `id`, `decimalLongitude`, or `decimalLatitude`;
- the query plan check does not show `SPATIAL_JOIN`;
- the parquet projection check shows unexpected columns.

The script does not need extra branches for all points missing ecoregion matches, because this is not an expected data condition for the current workflow.

## Module Shape

`datapreparation/step9_tag_ecoregion.py` should follow nearby preprocessing script conventions:

- short Chinese top comment block;
- module-level configuration constants near the top;
- DuckDB helper functions for quoting, connection setup, schema validation, plan validation, SQL construction, and single-file processing;
- `main()` with no CLI arguments;
- no pandas dependency for the main data path.

The module should return or log output paths after processing. It should not introduce CLI argument parsing.

## Tests And Verification

Add focused tests for helper behavior where practical:

- output query columns are exactly the six-column contract;
- unmatched points are excluded in a small spatial fixture;
- `BIOME_NAME` and `REALM` are joined through `ECO_NAME`;
- plan validation accepts a plan containing `SPATIAL_JOIN`;
- plan validation rejects plans without `SPATIAL_JOIN`;
- projection validation rejects plans that include unexpected parquet columns.

Verification commands should use the repository Conda environment:

```bash
conda run -n mapping python -m pytest tests/test_step9_tag_ecoregion.py
conda run -n mapping python -m ruff check datapreparation/step9_tag_ecoregion.py tests/test_step9_tag_ecoregion.py
conda run -n mapping python -m py_compile datapreparation/step9_tag_ecoregion.py
```

Do not run the full real Step9 job unless explicitly requested.
