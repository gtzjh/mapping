# Step4/Step5 Merge Design

## Summary

Merge the current R Step4 cleaning workflow and Python Step5 formatting workflow
into one R-driven Step4 pipeline. `datapreparation/step4_clean.R` remains the
only public entry point, while the actual processing stages move into focused R
modules under `datapreparation/step4/`.

The accepted direction is:

- Rewrite Step5 behavior in R, using DuckDB spatial through R/DBI to preserve
  the current boundary-filtering semantics and performance profile.
- Run the former Step5 formatting as the final stage of Step4.
- Write final yearly files directly to `sync/step4_clean/global_<year>.parquet`.
- Use the former Step5 output schema as the final Step4 schema.
- Update downstream Step6, Step7, and Step9 inputs from `sync/step5_format` to
  `sync/step4_clean`.
- Delete `datapreparation/step5_format.py`.

## Goals

- Keep Step4 as the single command the user runs after Step3.
- Remove the separate Step5 output directory from the main pipeline contract.
- Split the large Step4 script into smaller modules with clear responsibilities.
- Preserve Step4 cleaning behavior unless explicitly changed by the Step5 merge.
- Preserve Step5 formatting behavior: fixed schema, type casts, country/region
  boundary filtering, and stable text `id` generation.
- Keep production defaults simple while allowing tests to override paths and
  years through environment variables.
- Add verification at small-sample, correctness, and large-sample levels.

## Non-Goals

- Do not change Step3 download behavior or its output naming.
- Do not change CoordinateCleaner thresholds or active checks beyond the merge.
- Do not add command-line arguments.
- Do not keep writing a compatibility copy to `sync/step5_format`.
- Do not change `datapreparation.gee.GEEcrawler` public APIs.
- Do not run long GEE execution as part of this Step4/Step5 merge.

## Target Layout

```text
datapreparation/
  step4_clean.R
  step4/
    config.R
    logging.R
    inputs.R
    preprocess.R
    coordinate_checks.R
    dataset_checks.R
    format.R
    pipeline.R
```

`step4_clean.R` remains the script users run. It should contain only the short
Chinese top comment block, user-editable production defaults, module sourcing,
configuration construction, and the final `main()` call.

All processing logic belongs in `datapreparation/step4/*.R`. Every new module in
`datapreparation/` must start with a short Chinese comment block following the
repository policy.

## Component Design

### `config.R`

Builds and validates the Step4 configuration from the user-editable defaults in
`step4_clean.R` plus environment-variable overrides. It owns derived settings
and shared schema definitions:

- Input directory: `sync/step3_download_aws`
- Output directory: `sync/step4_clean`
- Candidate species file:
  `sync/step1_3_combine_species/candidate_species.parquet`
- Region shapefile: `sync/GISData/regions/ISO3166A2_4326.shp`
- Year bounds, expected continents, column names, CoordinateCleaner parameters,
  dataset-check thresholds, DuckDB spatial settings, output schema, and log path.

Production defaults in `step4_clean.R` are the same as the current scripts
unless this spec says otherwise. Tests may override key values with environment
variables, including:

- `STEP4_INPUT_DIR`
- `STEP4_OUTPUT_DIR`
- `STEP4_CANDIDATE_SPECIES_FILE`
- `STEP4_MIN_YEAR`
- `STEP4_MAX_YEAR`
- `STEP4_REGION_SHAPEFILE`
- `STEP4_LOG_FILE`

These are environment overrides, not CLI arguments.

### `logging.R`

Configures the logger, checks existing outputs, logs row-count deltas, and keeps
the current warning-threshold behavior. Existing valid output files are skipped
if they can be read, even if they were produced by the old intermediate Step4
schema.

### `inputs.R`

Loads candidate species keys, parses `[continent]_[year].parquet`, validates
that each selected year has all expected continents, and reads a full year's
global input from Step3.

### `preprocess.R`

Filters candidate `speciesKey` values, removes rows with invalid basic fields,
applies the coordinate uncertainty limit, and runs `CoordinateCleaner::cc_val`.

### `coordinate_checks.R`

Contains the independent CoordinateCleaner checks currently in Step4:

- `cc_aohi`
- `cc_dupl`
- `cc_equ`
- `cc_gbif`
- `cc_inst`
- `cc_zero`
- `cc_cen`

The execution order stays the same.

### `dataset_checks.R`

Contains the current dataset-level `cd_ddmm` and `cd_round` logic, including the
existing handling for undetermined `cd_round` groups and CoordinateCleaner
3.0.1 edge cases.

### `format.R`

Rewrites `step5_format.py` in R. It should use DuckDB spatial through R/DBI to:

1. Cast the cleaned yearly data to the final output schema.
2. Spatially join points to `ISO3166A2_4326.shp`.
3. Keep only rows where `countryCode` matches `ISO_A2_EH` and the point
   intersects the matching region geometry.
4. Generate the stable text `id` from the same ordered row-content expression
   currently used by Step5.
5. Write the final parquet with the fixed output columns.

The valid country code `"NA"` must remain a literal Namibia code, not missing.

### `pipeline.R`

Orchestrates the yearly workflow:

```text
Step3 yearly continent parquet files
  -> candidate speciesKey filter
  -> preprocessing and cc_val
  -> independent coordinate checks
  -> dataset-level checks
  -> DuckDB spatial formatting
  -> sync/step4_clean/global_<year>.parquet
```

## Final Output Schema

The final `sync/step4_clean/global_<year>.parquet` files use the former Step5
schema and order:

```text
specieskey
countryCode
decimalLatitude
decimalLongitude
coordinateUncertaintyInMeters
datasetKey
phylum
class
order
family
genus
species
scientificName
year
id
```

Columns outside this schema are dropped. `month` and `day` do not appear in the
final Step4 output.

## Downstream Migration

Update downstream project entry points and documentation to read
`sync/step4_clean`:

- `datapreparation/step6_fetch_GEE.py`
- `datapreparation/step7_after_GEE.py`
- `datapreparation/step9_tag_ecoregion.py`
- Relevant tests and docs, including `docs/dev/datapreparation_step6.md`

`datapreparation.gee` remains unchanged because parquet directory reading is
owned by the project-level `step6_fetch_GEE.py` helper.

## Worktree And Data Isolation

Implementation should happen in an isolated git worktree such as
`.worktrees/<branch>`. The repository already ignores `.worktrees/` and `sync/`.

Because `sync/` is ignored and not automatically present in a worktree, tests
should use environment-variable overrides to read large source data from the
main workspace's existing `sync/` tree while writing outputs to an isolated
worktree-local data root. This avoids overwriting production
`sync/step4_clean` files.

## Testing And Verification

### Small-Sample Execution Test

Build a small yearly Step3 input set from existing data and run the new Step4
main workflow with environment-variable path overrides. Verify:

- Output parquet exists.
- Output is readable and non-empty.
- Final columns and types match the schema.
- `id` exists and has no missing values.

### Small-Sample Correctness Test

Use controlled small data to verify key semantics:

- `"NA"` country code is preserved as Namibia.
- Points outside all matching regions are removed.
- Points whose `countryCode` does not match the actual region are removed.
- Columns outside the final schema are dropped.
- Stable `id` generation is reproducible.
- The R DuckDB spatial query is equivalent to the old Step5 SQL semantics.

### Large-Sample Correctness Test

Use the largest available complete Step3 year. The current file-size scan
identifies 2025 as the largest year. Run the full new Step4 workflow to an
isolated output directory and compare against existing
`sync/step5_format/global_2025.parquet`.

At minimum compare:

- Schema and column order.
- Row count.
- `id` set.
- Hash or sampled equality of key output columns.

The large-sample test may be expensive and should be run as an explicit
verification command, not hidden inside fast unit tests.

### Routine Checks

Use repository-required environments:

```bash
Rscript tests/test_step4_dataset_check.R

conda run -n mapping2 pytest tests/test_step6_fetch_GEE.py -q

conda run -n mapping2 python -m ruff check \
  datapreparation/step6_fetch_GEE.py \
  datapreparation/step7_after_GEE.py \
  datapreparation/step9_tag_ecoregion.py
```

Additional focused R test scripts should be added for the new formatting module
and the end-to-end Step4 small-sample workflow.

## Compatibility Notes

- Existing files in `sync/step4_clean` are skipped if readable. To regenerate a
  year after this merge, delete that `global_<year>.parquet` first.
- Existing `sync/step5_format` files may remain on disk as historical data, but
  current pipeline code should not read them after this change.
- The Step6 progress/chunk identity depends on the `id`, latitude, and longitude
  input set. If Step4 output changes those values, old Step6 progress may no
  longer match and should be cleaned or moved aside before a real Step6 run.
