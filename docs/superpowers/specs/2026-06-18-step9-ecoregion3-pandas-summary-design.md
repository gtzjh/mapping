# Step9 Ecoregion3 Pandas Summary Design

## Goal

Replace only the yearly summary layer in
`datapreparation/step9_tag_ecoregion3.py` so `write_year_global_table()` no
longer uses DuckDB.

The existing spatial tagging flow stays unchanged: grouped ecoregion geometries
are read with GeoPandas, yearly GBIF points are bbox-filtered with PyArrow, and
strict Shapely/GeoPandas `within` semantics decide whether a point belongs to
an ecoregion. The temporary per-ecoregion parquet files remain the input to the
yearly summary step.

The expected temporary input size is at most about 300 MB per year, so an
in-memory pandas summary is acceptable and simpler than maintaining DuckDB
setup, SQL construction, and subprocess fallback code.

## Scope

In scope:

- `write_year_global_table()` and helper functions used only by that yearly
  summary path.
- Tests that assert DuckDB SQL behavior for the yearly summary.
- The top Chinese module comment and configuration constants in
  `datapreparation/step9_tag_ecoregion3.py`, if they mention DuckDB summary
  behavior.

Out of scope:

- Rewriting ecoregion geometry loading.
- Rewriting bbox candidate reads.
- Changing Shapely `within` semantics.
- Changing temporary per-ecoregion parquet output structure.
- Changing other Step9 variants.

## Inputs And Outputs

Inputs to the yearly summary:

- Temporary directory: `sync/step9_tagged_ecoregion/.tmp/<year>/`
- Temporary files: `<safe_ECO_NAME>.parquet`
- Temporary columns:
  - `id`
  - `decimalLongitude`
  - `decimalLatitude`
  - `ECO_NAME`
- Ecoregion source: `sync/GISData/Ecoregions2017.shp`

Final yearly output:

- File: `sync/step9_tagged_ecoregion/global_<year>.parquet`
- Columns, in order:
  - `id`
  - `decimalLongitude`
  - `decimalLatitude`
  - `ECO_NAME`
  - `BIOME_NAME`
  - `REALM`

The final yearly file is overwritten when the same year is rerun. If the
temporary directory contains no parquet files, the function writes an empty
six-column parquet with the same schema as today.

## Pandas Summary Behavior

`write_year_global_table()` should:

1. Validate ecoregion attribute columns through the existing attribute-reading
   path.
2. Find `*.parquet` files in `temp_year_dir` and sort them by path/name to
   preserve the current DuckDB ordering contract.
3. If there are no temporary files, call `write_empty_year_global_table()`.
4. Read each temporary file with pandas or PyArrow-to-pandas, keeping only the
   four temporary output columns.
5. Add internal ordering columns:
   - `_source_file_order`, based on the sorted file list;
   - `_source_row_number`, based on row order inside each file.
6. Concatenate all temporary frames.
7. Sort by `_source_file_order` and `_source_row_number`, then deduplicate by
   `id` and `ECO_NAME`, keeping the first row.
8. Read ecoregion attributes with the existing `read_ecoregion_attributes()`
   helper.
9. Left-join `BIOME_NAME` and `REALM` by `ECO_NAME`.
10. Sort final rows by `id` and `ECO_NAME`, matching the current output order.
11. Write the exact six final columns to `output_file` as parquet.
12. Return `output_file`.

The temporary ordering columns are internal only and must not appear in the
final parquet.

## Attribute Semantics

Keep the current `read_ecoregion_attributes()` behavior:

- required attributes are `ECO_NAME`, `BIOME_NAME`, and `REALM`;
- exact duplicate attribute rows are ignored;
- conflicting `BIOME_NAME` or `REALM` values for the same `ECO_NAME` raise
  `ValueError`;
- unmatched point rows remain in the final output with null attribute values.

## Code Shape

Remove summary-only DuckDB code from `step9_tag_ecoregion3.py`:

- DuckDB identifier and string literal quoting helpers;
- DuckDB connection setup;
- DuckDB subprocess fallback helpers;
- DuckDB summary SQL builder;
- summary-specific DuckDB constants such as temp directory, threads, memory
  limit, and insertion-order preservation.

Keep non-DuckDB helpers that are still useful:

- `read_ecoregion_attributes()`
- `validate_ecoregion_attribute_columns()`
- `write_empty_year_global_table()`
- path builders and temporary directory reset helpers.

The module can continue importing pandas because the existing spatial path
already converts bbox-filtered PyArrow tables to pandas for geometry filtering,
and the new summary path will use pandas explicitly.

## Logging

Update logging so it no longer says "DuckDB summary". The yearly summary logs
should report:

- number of temporary parquet files found;
- that the pandas yearly summary is starting;
- final yearly parquet path written.

Optional row-count logging is acceptable if it does not require extra scans.

## Tests

Update focused tests in `tests/test_step9_tag_ecoregion3.py`:

- keep tests for deduplication, attribute join, empty final output, and
  first-row preservation by sorted file order and file row order;
- replace tests that assert `ST_Read`, `read_parquet`, `file_row_number`, SQL
  text, or subprocess DuckDB fallback;
- add or update a source guard verifying this module no longer contains DuckDB
  production code;
- ensure final parquet columns remain exactly
  `id`, `decimalLongitude`, `decimalLatitude`, `ECO_NAME`, `BIOME_NAME`,
  `REALM`;
- keep process-year integration tests verifying
  `process_year_file()` calls `write_year_global_table()`.

Expected verification commands:

```bash
conda run -n mapping python -m pytest tests/test_step9_tag_ecoregion3.py
conda run -n mapping python -m ruff check datapreparation/step9_tag_ecoregion3.py tests/test_step9_tag_ecoregion3.py
conda run -n mapping python -m py_compile datapreparation/step9_tag_ecoregion3.py
```

## Risks

The main trade-off is memory. pandas is appropriate for the current expected
temporary yearly size of about 300 MB, but DuckDB would remain better if the
summary input later grows into many GB. If that happens, the summary can be
reworked into a chunked PyArrow/pandas accumulator or another out-of-core
strategy.

The implementation should preserve deterministic ordering explicitly because
pandas does not provide DuckDB's `filename` and `file_row_number` metadata
automatically.
