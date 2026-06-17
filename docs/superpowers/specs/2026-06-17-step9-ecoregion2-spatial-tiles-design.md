# Step9 Ecoregion2 Spatial Tile Design

## Goal

Create `datapreparation/step9_tag_ecoregion2.py` as an independent preprocessing script that tags yearly GBIF point parquet files with terrestrial ecoregion attributes by processing fixed spatial tiles instead of input-row batches.

The script is a speed-oriented alternative to `step9_tag_ecoregion.py`. It writes to the same output root and may overwrite the row-batch results created by the original Step9 script.

The production data path must stay in DuckDB and must not load the full GBIF input into pandas.

## Inputs And Outputs

Inputs:

- `sync/GBIF_format/global_<year>.parquet`
- `sync/GISData/Ecoregions2017.shp`

The point-side parquet scan must project only:

- `id`
- `decimalLongitude`
- `decimalLatitude`

Outputs:

- `sync/step9_tagged_ecoregion/<year>/tile_lon_<west>_<east>_lat_<south>_<north>.parquet`

Each year run deletes and recreates `sync/step9_tagged_ecoregion/<year>/` before writing tile outputs. This intentionally removes stale `rows_*.parquet` files from the original Step9 script and stale tile files from earlier Step9 Ecoregion2 runs.

Output parquet files must contain exactly these columns, in this order:

- `id`
- `decimalLongitude`
- `decimalLatitude`
- `ECO_NAME`
- `BIOME_NAME`
- `REALM`

Tile metadata stays in file names only. The output schema does not add tile boundary or tile index columns.

## Spatial Tile Semantics

The default tile size is `5.0` degrees in both longitude and latitude:

- `TILE_SIZE_DEGREES = 5.0`

The script only processes tiles that contain at least one input point. It does not write files for globally empty tiles.

Tile membership uses left-closed, right-open intervals:

- longitude: `[west, east)`
- latitude: `[south, north)`

The global maximum boundaries are special cases:

- `lon = 180` belongs to the final longitude tile.
- `lat = 90` belongs to the final latitude tile.

Each input point belongs to exactly one tile. Tile assignment should be implemented through deterministic integer tile indices derived from longitude and latitude, with clamping for `180` and `90`.

The valid global tile bounds are:

- longitude range: `[-180, 180]`
- latitude range: `[-90, 90]`

## Tile File Names

Tile output names encode spatial bounds using `m` and `p` prefixes:

- `m025` means `-25`
- `p030` means `30`

For example:

- `tile_lon_m025_m020_lat_p030_p035.parquet`

This represents:

- longitude `[-25, -20)`
- latitude `[30, 35)`

The formatter must produce stable, zero-padded integer degree values for the default integer tile bounds. For a configurable tile size that does not produce integer bounds, the implementation may reject the value unless support for decimal-safe names is explicitly added.

## Ecoregion Geometry Preparation

The script is independent and should not import helper functions from `datapreparation/step9_tag_ecoregion.py`. It may duplicate the small DuckDB setup, quoting, validation, logging, and output-writing helpers needed for this script.

On startup, the script loads DuckDB spatial and reads `Ecoregions2017.shp` into narrow temporary tables:

- `ecoregion_geom`: `ECO_NAME`, `geom`
- `ecoregion_lookup`: `ECO_NAME`, `BIOME_NAME`, `REALM`

`ECO_NAME` must be unique in the ecoregion source so that each ecoregion name maps to one lookup row.

The geometry table uses simplified polygon geometry by default:

- `SIMPLIFY_TOLERANCE_DEGREES = 0.005`
- `ST_SimplifyPreserveTopology(geom, SIMPLIFY_TOLERANCE_DEGREES)`

This is a speed-oriented behavior. Because the final point-in-polygon join uses simplified geometry, points near ecoregion boundaries may receive labels that differ from results produced with the original unsimplified shapefile geometry.

Logs must clearly report that simplified geometry is enabled and include the tolerance value.

## Per-Tile Processing

For each configured year:

1. Validate that the yearly parquet input exists and contains the required point columns.
2. Delete and recreate the year output directory.
3. Build the set of non-empty tile indices from the yearly parquet using only longitude and latitude.
4. For each non-empty tile:
   - derive the tile bounds from the tile index;
   - build the tile output path;
   - select only points in the tile;
   - prefilter ecoregion polygons to the tile bounding box;
   - run exact `ST_Intersects` between tile points and candidate simplified polygons;
   - attach `BIOME_NAME` and `REALM` through `ECO_NAME`;
   - write the six-column parquet only when the result contains at least one row.

If a tile has input points but zero ecoregion matches, the script does not write an output parquet for that tile.

The per-tile query should be shaped like:

```sql
WITH points AS (
    SELECT
        "id",
        "decimalLongitude",
        "decimalLatitude"
    FROM read_parquet(...)
    WHERE tile-boundary predicate
),
candidate_ecoregions AS (
    SELECT
        "ECO_NAME",
        "geom"
    FROM "ecoregion_geom"
    WHERE ST_Intersects("geom", ST_MakeEnvelope(<west>, <south>, <east>, <north>))
),
tagged AS (
    SELECT
        p."id",
        p."decimalLongitude",
        p."decimalLatitude",
        g."ECO_NAME",
        l."BIOME_NAME",
        l."REALM"
    FROM points AS p
    INNER JOIN candidate_ecoregions AS g
        ON ST_Intersects(g."geom", ST_Point(p."decimalLongitude", p."decimalLatitude"))
    INNER JOIN "ecoregion_lookup" AS l
        ON g."ECO_NAME" = l."ECO_NAME"
)
SELECT *
FROM tagged
```

The tile candidate filtering must use a tile envelope built with `ST_MakeEnvelope(west, south, east, north)` and `ST_Intersects` against the simplified ecoregion geometry. It remains a coarse prefilter only; the final tag assignment still comes from point-to-polygon `ST_Intersects` against the same simplified geometry.

## Module Shape

`datapreparation/step9_tag_ecoregion2.py` should follow the repository's preprocessing-script conventions:

- short Chinese top comment block;
- module-level configuration constants after imports;
- no command-line arguments;
- `TARGET_YEARS = (2025,)` by default;
- no pandas dependency in the main data path;
- DuckDB connection configured with `threads`, `memory_limit`, `temp_directory`, and `preserve_insertion_order = false`;
- atomic per-file writes through a temporary parquet followed by replace.

Expected user-configurable constants:

- `PROJECT_ROOT`
- `INPUT_DIR`
- `OUTPUT_DIR`
- `ECOREGION_SHAPEFILE`
- `TARGET_YEARS`
- `INPUT_FILE_TEMPLATE`
- `TILE_SIZE_DEGREES`
- `SIMPLIFY_TOLERANCE_DEGREES`
- `DUCKDB_TEMP_DIR`
- `DUCKDB_THREADS`
- `DUCKDB_MEMORY_LIMIT`
- `DUCKDB_PRESERVE_INSERTION_ORDER`

## Validation And Errors

The script should fail early for:

- missing input directory;
- missing configured yearly parquet file;
- missing ecoregion shapefile;
- missing required parquet columns;
- missing required ecoregion source columns;
- non-unique `ECO_NAME`;
- invalid tile size;
- invalid simplify tolerance;
- unexpected output query columns;
- the first non-empty tile query plan for each year does not contain DuckDB `SPATIAL_JOIN` for the final point-polygon predicate.

An input tile with zero matched output rows is not an error and simply produces no file.

## Tests

Add focused tests in `tests/test_step9_tag_ecoregion2.py` for:

- tile index calculation and clamping of `lon = 180`, `lat = 90`;
- left-closed, right-open tile membership at internal boundaries;
- tile bound formatting and `m`/`p` file-name encoding;
- non-empty tile discovery from a small parquet fixture;
- no output file for a tile with input points but zero ecoregion matches;
- output parquet columns remain the six-column contract;
- point-side SQL projects only `id`, `decimalLongitude`, and `decimalLatitude`;
- ecoregion geometry creation SQL uses `ST_SimplifyPreserveTopology` with the configured tolerance;
- year output directory reset removes stale files before writing tile outputs.

Verification commands:

```bash
conda run -n mapping python -m pytest tests/test_step9_tag_ecoregion2.py
conda run -n mapping python -m ruff check datapreparation/step9_tag_ecoregion2.py tests/test_step9_tag_ecoregion2.py
conda run -n mapping python -m py_compile datapreparation/step9_tag_ecoregion2.py
```

Do not run the real full Step9 Ecoregion2 job unless explicitly requested.
