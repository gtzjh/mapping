# Step8 spThin Design

## Context

Create `datapreparation/step8_spThin.R` as a post-GEE spatial thinning module. The module reads parquet files from `data/GBIF_after_GEE/`, writes one output parquet per input file to `data/GBIF_spThin/`, and preserves input filenames.

The script follows the repository's `datapreparation/` rules: a concise Chinese module header, module-level uppercase configurable parameters, `message()` progress output, and no command-line arguments.

## Confirmed Requirements

- Process input parquet files one by one.
- Within each file, summarize record counts by species and thin only the species whose record counts are in the top 1% for that file.
- Process selected species serially; no parallel execution.
- Use the CRAN `spThin` API with default module parameters `thin.par = 10` km and `reps = 10`.
- For each processed species, report deleted record count and deletion ratio.
- For each completed file, report total deleted record count and deletion ratio.
- Send progress to the console with `message()` and write the same messages to `data/.logs/step8_spThin.log`.
- Write output parquet files to `data/GBIF_spThin/` with the same basenames as the inputs.

## spThin Index Strategy

`spThin::thin()` does not preserve a unique input row index in its returned thinned locations. To avoid ambiguous joins when repeated coordinates exist, selected species will be pre-collapsed by exact coordinate pairs.

For each selected species:

1. Split records into unique coordinate representatives and duplicate coordinate records.
2. Keep the first input-order record for each exact `decimalLongitude + decimalLatitude` pair as the representative.
3. Treat all additional records at the same coordinate as deleted.
4. Run `spThin::thin()` only on the representative rows.
5. Keep representative rows whose coordinates are returned by `spThin`; delete other representative rows.

This intentionally means repeated records at the same coordinate are reduced to one representative before thinning. Species not selected for top-1% processing are kept unchanged.

## Data Flow

1. Discover input files matching `*.parquet` under `data/GBIF_after_GEE/`.
2. For each file, read the full parquet into memory with `arrow::read_parquet()`.
3. Validate required columns: `species`, `decimalLatitude`, and `decimalLongitude`.
4. Count records by `species`, sort descending by record count, and select `max(1, ceiling(number_of_species * 0.01))` species for thinning.
5. Iterate selected species serially and combine thinned selected-species rows with unchanged non-selected rows.
6. Preserve original row order where practical by carrying an internal row number during processing, then remove the internal helper column before writing.
7. Write the output parquet to a same-directory temporary file under `data/GBIF_spThin/`, then atomically replace the final file after write success.

## Logging

Use a small module-local logging helper that formats one message string, calls `message()`, and appends the same line to `data/.logs/step8_spThin.log`.

The log should include:

- Run start and configuration summary.
- Input file discovery count.
- Per-file input row count, species count, and selected top-1% species count.
- Per-selected-species input rows, duplicate-coordinate deletions, spThin deletions, total deletions, and deletion ratio.
- Per-file output rows, total deletions, deletion ratio, and output path.
- Run completion summary.

## Error Handling

- Fail early if the input directory has no matching parquet files.
- Fail early if an input file is missing required columns.
- Skip `spThin::thin()` for selected species with fewer than two unique coordinate representatives and keep the single representative after duplicate-coordinate collapse.
- Use `tryCatch()` around each selected species. A species-level `spThin` failure should stop the file and run rather than silently emitting partial results.
- Ensure `spThin` does not write its own files by setting `write.files = FALSE` and `write.log.file = FALSE`.

## Testing And Verification

Implementation should be verified with:

- Static parse check: `Rscript -e "parse('datapreparation/step8_spThin.R')"`
- A small synthetic in-memory test for duplicate-coordinate collapse and thinning bookkeeping if the script exposes testable helper functions.
- If local R packages are available, run the script or a small helper-level smoke test against a tiny parquet fixture.

Full production execution may be expensive because `spThin` distance matrices scale poorly with species record counts.
