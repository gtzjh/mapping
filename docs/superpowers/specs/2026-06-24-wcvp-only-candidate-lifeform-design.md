# WCVP-Only Candidate Species Lifeform Design

## Goal

Update `datapreparation/step1_3_combine_species.py` so
`sync/step1_3_combine_species/candidate_species.parquet` is generated only from
`sync/step1_3_0_wcvp/selected_species_from_wcvp_and_GIFT.csv`, with one new
standardized `lifeform` column.

The output lifeform values must be limited to:

- `tree`
- `shrub`
- `herb`

## Scope

In scope:

- Stop using `sync/step1_2_expand_species/expand_species.parquet` in the active
  execution path.
- Keep the Pollination-related code in `step1_3_combine_species.py`, but comment
  it out or clearly mark it as disabled rather than deleting it.
- Add `lifeform` to the output parquet schema.
- Preserve existing downstream compatibility for consumers that read only
  `species`, `speciesKey`, or `family/genus/speciesKey/species`.

Out of scope:

- Re-running the Pollination expansion workflow.
- Adding a new external lifeform source.
- Changing downstream allergen or occurrence-cleaning modules to consume
  `lifeform`.

## Data Flow

The active flow becomes:

```text
sync/step1_3_0_wcvp/selected_species_from_wcvp_and_GIFT.csv
  -> datapreparation/step1_3_combine_species.py
  -> sync/step1_3_combine_species/candidate_species.parquet
```

The Pollination branch remains present in the file for future restoration, but
is not read or merged in the active `main()` path.

## Output Schema

`candidate_species.parquet` should contain:

- `family`
- `genus`
- `species`
- `speciesKey`
- `lifeform`

Existing downstream code reads explicit column subsets, so the new trailing
column should not break current callers:

- `step2_1_allergen_query.py` reads `species`.
- `step2_2_fetch_allergenic_speciesKey.py` reads `family`, `genus`,
  `speciesKey`, and `species`.
- `step4_clean.R` reads `speciesKey`.

## Lifeform Mapping

`step1_3_combine_species.py` should read `WCVP_TRAIT` and `GIFT_TRAIT` from the
WCVP/GIFT CSV.

Mapping priority:

1. Use `GIFT_TRAIT` when it is present and maps to `tree`, `shrub`, or `herb`.
2. Otherwise map `WCVP_TRAIT`.

Mapping rules:

- `tree` -> `tree`
- `shrub` or `subshrub` -> `shrub`
- `herb`, `herbaceous`, `grass`, `bamboo`, `annual`, `biennial`, `perennial`,
  `geophyte`, `helophyte`, `hydrophyte`, `hydroannual`, `hydroperennial`, or
  `hydrogeophyte` -> `herb`

Matching should be case-insensitive and should work on descriptive text, not
only exact values.

Rows that pass GBIF filtering but cannot be mapped to one of the three allowed
lifeform values should be excluded and counted in the log. The output should
not contain missing or non-standard `lifeform` values.

## Filtering

Keep the existing WCVP/GIFT filters:

- `gbif_status == "ACCEPTED"`
- non-missing `speciesKey`

Then apply lifeform mapping and drop rows with unmapped `lifeform`.

## Documentation

Update the top Chinese comment block in
`datapreparation/step1_3_combine_species.py` so it accurately says the active
workflow now uses WCVP/GIFT only and writes a `lifeform` column.

## Verification

Use the repository's required Conda environment:

```bash
conda run -n mapping2 python -m py_compile datapreparation/step1_3_combine_species.py
conda run -n mapping2 python -m ruff check datapreparation/step1_3_combine_species.py
```

If practical, also run the script against existing local input data:

```bash
conda run -n mapping2 python datapreparation/step1_3_combine_species.py
```

After running the script, inspect the parquet schema and confirm:

- `lifeform` exists.
- `lifeform` has only `tree`, `shrub`, and `herb`.
- Required downstream columns remain present.
