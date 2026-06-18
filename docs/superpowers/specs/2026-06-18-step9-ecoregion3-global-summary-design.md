# Step9 Ecoregion3 Global Summary Design

## Goal

Extend `datapreparation/step9_tag_ecoregion3.py` so each year first writes
per-ecoregion tag files to a temporary year directory, then produces one final
yearly point table enriched with selected Ecoregions2017 attributes.

The spatial tagging path stays as currently designed: GeoPandas/Shapely handles
ecoregion geometry grouping and strict point-in-polygon checks, and PyArrow
uses ecoregion bounding boxes to avoid reading the entire yearly GBIF parquet.
DuckDB is allowed only in the new yearly summary step after all temporary
per-ecoregion parquet files have been written.

Only `datapreparation/step9_tag_ecoregion3.py` and its focused tests are in
scope for implementation. Other Step9 variants remain unchanged.

## Inputs And Outputs

Inputs:

- `sync/GBIF_format/global_<year>.parquet`
- `sync/GISData/Ecoregions2017.shp`

Temporary per-ecoregion outputs:

- Directory: `sync/step9_tagged_ecoregion/.tmp/<year>/`
- Files: `<safe_ECO_NAME>.parquet`
- Columns: `id`, `decimalLongitude`, `decimalLatitude`, `ECO_NAME`

Final yearly output:

- File: `sync/step9_tagged_ecoregion/global_<year>.parquet`
- Columns, in order:
  - `id`
  - `decimalLongitude`
  - `decimalLatitude`
  - `ECO_NAME`
  - `BIOME_NAME`
  - `REALM`

The final yearly file is overwritten when the same year is rerun.

## Temporary Directory Behavior

The module uses one configured temporary root:

- `sync/step9_tagged_ecoregion/.tmp/`

For each year, processing deletes and recreates only:

- `sync/step9_tagged_ecoregion/.tmp/<year>/`

The `.tmp` root and the completed `.tmp/<year>/` directory are left on disk
after the year finishes. This preserves temporary per-ecoregion parquet files
for inspection while preventing stale files from contaminating reruns of the
same year.

## Year Processing Flow

For each configured year:

1. Validate the yearly GBIF parquet and Ecoregions2017 source.
2. Read and group ecoregion geometries by `ECO_NAME`.
3. Validate safe output filenames for grouped `ECO_NAME` values.
4. Reset `sync/step9_tagged_ecoregion/.tmp/<year>/`.
5. Iterate over grouped ecoregions.
6. For each ecoregion, bbox-filter candidate points from the yearly GBIF
   parquet with PyArrow.
7. Apply strict Shapely/GeoPandas `within` semantics.
8. Write non-empty results to the temporary year directory as
   `<safe_ECO_NAME>.parquet`.
9. After all ecoregions finish, call a separate yearly summary function.
10. The summary function writes
    `sync/step9_tagged_ecoregion/global_<year>.parquet`.

Boundary points remain excluded because the spatial predicate stays `within`.
Overlapping ecoregions remain allowed; a point can appear with multiple
different `ECO_NAME` values.

## Yearly Summary Function

The yearly summary behavior should be implemented as a standalone function,
called after all temporary files for a year have been written. The intended
shape is:

```python
def write_year_global_table(
    temp_year_dir: Path,
    output_file: Path,
    ecoregion_shapefile: Path,
) -> Path:
    ...
```

The function is responsible for:

1. Reading all parquet files in `temp_year_dir` with DuckDB in one operation,
   using a directory glob or equivalent `read_parquet` input. It must not
   iterate over the files in Python to build the point table.
2. Building a point table with `id`, `decimalLongitude`, `decimalLatitude`, and
   `ECO_NAME`.
3. Deduplicating the point table by `id` and `ECO_NAME`, keeping the first row
   for each pair.
4. Reading only the Ecoregions2017 attributes `ECO_NAME`, `BIOME_NAME`, and
   `REALM`; geometry is discarded before the join.
5. Joining points to attributes on `ECO_NAME`.
6. Writing the final six-column parquet to `output_file`, replacing any
   existing file.
7. Returning `output_file`.

If `temp_year_dir` contains no parquet files, the function writes an empty
final parquet with the six expected columns instead of omitting the final file.

## Attribute Assumptions

`Ecoregions2017` is expected to provide one consistent attribute record per
`ECO_NAME` for the fields needed by this step:

- `ECO_NAME`
- `BIOME_NAME`
- `REALM`

The design assumes conflicting `BIOME_NAME` or `REALM` values for the same
`ECO_NAME` do not exist in the source. The implementation may still use
`DISTINCT` on the three selected fields to avoid duplicate shapefile rows with
identical attributes.

The final join should preserve all deduplicated point rows. If an `ECO_NAME`
does not match an attribute row, the point row remains and `BIOME_NAME` or
`REALM` is null.

## Module Shape

The module remains an independent preprocessing script and should keep:

- short Chinese top comment block;
- module-level configurable constants;
- no command-line arguments;
- no imports from other Step9 variants.

Expected new or changed constants:

- `TEMP_OUTPUT_DIR = OUTPUT_DIR / ".tmp"`
- `FINAL_OUTPUT_FILE_TEMPLATE = "global_{year}.parquet"`

The current per-ecoregion helpers remain focused on temporary four-column
outputs. The new summary helper owns DuckDB connection setup and summary SQL so
that `process_ecoregion()` and spatial filtering helpers do not gain annual
summary responsibilities.

`process_year_file()` should call the summary helper after all ecoregion files
are produced. `main()` can continue to loop over years and receive the final
yearly parquet path for each processed year.

## Dependencies

DuckDB is already present in the project environment. No new dependency is
needed for this feature.

The implementation may import DuckDB in `step9_tag_ecoregion3.py`, but tests
should distinguish between:

- spatial tagging, which must not use DuckDB; and
- yearly summary and attribute join, which intentionally uses DuckDB.

## Validation And Errors

The script fails early for:

- missing yearly GBIF parquet;
- missing required point columns;
- missing Ecoregions2017 source;
- missing `ECO_NAME`, `BIOME_NAME`, or `REALM` in the Ecoregions2017 attributes;
- unsafe or colliding per-ecoregion filenames.

Coordinate nulls and out-of-range coordinates continue to be filtered before
the final spatial predicate and are not fatal.

## Logging

Logs should report:

- the temporary year directory being reset;
- each temporary ecoregion file written or skipped;
- the start of the yearly DuckDB summary step;
- the number of temporary ecoregion files or rows summarized when practical;
- the final yearly parquet path written.

## Testing

Focused tests should cover:

- temporary year directory path construction and reset behavior;
- per-ecoregion files are written under `.tmp/<year>/`;
- final yearly parquet path is `sync/step9_tagged_ecoregion/global_<year>.parquet`;
- `write_year_global_table()` reads a directory of parquet files through DuckDB;
- point rows are deduplicated by `id` and `ECO_NAME`;
- attributes `BIOME_NAME` and `REALM` are joined by `ECO_NAME`;
- final parquet has exactly the six expected columns in order;
- rerunning a year overwrites the final file and resets only `.tmp/<year>/`;
- empty temporary year directories produce an empty six-column final parquet.
