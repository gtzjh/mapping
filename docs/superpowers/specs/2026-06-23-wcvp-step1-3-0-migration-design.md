# WCVP Step1_3_0 Migration Design

## Summary

Move the existing WCVP/GIFT preprocessing workflow from the ad hoc
`sync/wcvp/` and `sync/GIFT/` layout into the formal `datapreparation`
pipeline structure.

The approved direction is a minimal-behavior migration:

- Code moves to `datapreparation/step1_3_0_wcvp/`.
- Raw materials, helper caches, intermediate files, and final outputs move to
  `sync/step1_3_0_wcvp/`.
- The four existing sub-step scripts remain separate.
- `sync/wcvp/` and `sync/GIFT/` are deprecated as official paths.
- `datapreparation/step1_3_combine_species.py` reads WCVP output from the new
  sync directory.

## Goals

- Make WCVP/GIFT preprocessing an explicit step before
  `step1_3_combine_species.py`.
- Keep the existing four-step WCVP workflow understandable and independently
  rerunnable.
- Keep all WCVP/GIFT inputs and outputs in one sync directory.
- Preserve current output schemas and downstream behavior.
- Avoid adding a unified runner or larger orchestration layer in this change.

## Non-Goals

- Do not change WCVP lifeform classification rules.
- Do not change GIFT or GBIF matching semantics.
- Do not add CLI arguments or a new command-line interface.
- Do not make GIFT or GBIF network calls during normal verification unless
  explicitly requested.
- Do not refactor unrelated datapreparation steps.

## Target Layout

```text
datapreparation/step1_3_0_wcvp/
  step1_clean_wcvp.py
  step2_fetch_trait_from_GIFT.R
  step3_combine.py
  step4_fetch_from_GBIF.py
  README.md
  README_WCVP.xlsx

sync/step1_3_0_wcvp/
  wcvp_names.csv
  trait_meta.csv
  species_traits.csv
  classified_lifeform_from_wcvp.csv
  unclassified_lifeform_from_wcvp.csv
  classified_lifeform_from_GIFT.csv
  WCVP_combined.csv
  selected_species_from_wcvp_and_GIFT.csv
```

`README.md` and `README_WCVP.xlsx` move with the code because they document the
WCVP source and fields used by the scripts. The large CSV inputs and generated
outputs move into the new sync directory.

## Component Design

### `step1_clean_wcvp.py`

Reads:

- `sync/step1_3_0_wcvp/wcvp_names.csv`

Writes:

- `sync/step1_3_0_wcvp/classified_lifeform_from_wcvp.csv`
- `sync/step1_3_0_wcvp/unclassified_lifeform_from_wcvp.csv`

Behavior stays the same: keep accepted taxa, retain the existing selected
columns, split rows by the existing target lifeform keywords, and write the two
CSV outputs.

### `step2_fetch_trait_from_GIFT.R`

Reads:

- `sync/step1_3_0_wcvp/unclassified_lifeform_from_wcvp.csv`
- `sync/step1_3_0_wcvp/trait_meta.csv`
- `sync/step1_3_0_wcvp/species_traits.csv`

Writes:

- `sync/step1_3_0_wcvp/classified_lifeform_from_GIFT.csv`

The script should no longer reference `data/wcvp/` or `data/GIFT/`. It should
prefer local files in `sync/step1_3_0_wcvp/`:

- If `trait_meta.csv` exists, read it locally; otherwise, fetch it with
  `GIFT_traits_meta()` and write it to the same sync directory.
- If `species_traits.csv` exists and contains the needed columns
  `species_name` and `Growth_form_1`, use it as the local trait source.
- If `species_traits.csv` is missing or unusable, fall back to the current
  online `GIFT_traits(trait_IDs = "1.2.1")` flow.

The final output remains filtered to `tree`, `shrub`, and `herb`.

### `step3_combine.py`

Reads:

- `sync/step1_3_0_wcvp/classified_lifeform_from_wcvp.csv`
- `sync/step1_3_0_wcvp/classified_lifeform_from_GIFT.csv`

Writes:

- `sync/step1_3_0_wcvp/WCVP_combined.csv`

Behavior stays the same: validate columns, rename WCVP and GIFT trait columns,
deduplicate by `family`, `genus`, and `taxon_name`, generate `row_hash`, and
write the cache.

### `step4_fetch_from_GBIF.py`

Reads:

- `sync/step1_3_0_wcvp/WCVP_combined.csv`

Writes:

- `sync/step1_3_0_wcvp/selected_species_from_wcvp_and_GIFT.csv`

Behavior stays the same: resume from existing `row_hash` values in the output,
query GBIF, and append rows with `speciesKey` and `gbif_status`.

### `step1_3_combine_species.py`

This existing downstream step should read:

- `sync/step1_3_0_wcvp/selected_species_from_wcvp_and_GIFT.csv`

instead of:

- `sync/wcvp/selected_species_from_wcvp_and_GIFT.csv`

Its output remains:

- `sync/step1_3_combine_species/candidate_species.parquet`

No downstream schema change is planned.

## Data Flow

```text
sync/step1_3_0_wcvp/wcvp_names.csv
  -> classified_lifeform_from_wcvp.csv
  -> unclassified_lifeform_from_wcvp.csv
  -> classified_lifeform_from_GIFT.csv
  -> WCVP_combined.csv
  -> selected_species_from_wcvp_and_GIFT.csv
  -> datapreparation/step1_3_combine_species.py
  -> sync/step1_3_combine_species/candidate_species.parquet
```

## Error Handling

- Missing required input files should fail early with clear file paths.
- Missing required columns should continue to raise explicit errors.
- GBIF resume behavior remains based on `row_hash`.
- GIFT local cache validation should be explicit: if `species_traits.csv` lacks
  required columns, log or message the fallback to online `GIFT_traits()`.

## Testing And Verification

Use the repository-required Conda environment for Python checks:

```bash
conda run -n mapping2 python -m py_compile \
  datapreparation/step1_3_0_wcvp/step1_clean_wcvp.py \
  datapreparation/step1_3_0_wcvp/step3_combine.py \
  datapreparation/step1_3_0_wcvp/step4_fetch_from_GBIF.py \
  datapreparation/step1_3_combine_species.py

conda run -n mapping2 python -m ruff check \
  datapreparation/step1_3_0_wcvp/step1_clean_wcvp.py \
  datapreparation/step1_3_0_wcvp/step3_combine.py \
  datapreparation/step1_3_0_wcvp/step4_fetch_from_GBIF.py \
  datapreparation/step1_3_combine_species.py
```

For R, run syntax/load-oriented checks without triggering the full GIFT network
workflow unless the user asks for a real execution test. R commands do not need
`conda run` in this repository.

Optional smoke checks can load only headers or tiny local fixtures if needed,
but this migration does not require re-running the full WCVP/GIFT/GBIF pipeline
by default.

## Migration Notes

- Move files rather than copy them, because the old directories are deprecated.
- Update comments and path documentation in moved scripts so they no longer
  mention `data/wcvp/`, `data/GIFT/`, `sync/wcvp/`, or `sync/GIFT/` as official
  paths.
- Preserve the valid `"NA"` country or region code policy where CSV reading
  could affect such fields. WCVP name-processing paths should continue to avoid
  unnecessary broad missing-value transformations.
- Do not touch unrelated existing changes such as `sync.ffs_gui`.
