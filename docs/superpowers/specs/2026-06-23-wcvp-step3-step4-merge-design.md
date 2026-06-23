# WCVP Step3/Step4 Merge Design

## Summary

Merge the WCVP/GIFT combine step into the GBIF verification step so the workflow
no longer writes `sync/step1_3_0_wcvp/WCVP_combined.csv`.

The accepted direction is a small pipeline simplification:

- `step4_fetch_from_GBIF.py` reads the two classified inputs directly.
- The former `step3_combine.py` merge, deduplication, and `row_hash` generation
  happen in memory inside `step4_fetch_from_GBIF.py`.
- `selected_species_from_wcvp_and_GIFT.csv` remains the only output from this
  part of the WCVP/GIFT workflow.
- Existing GBIF resume behavior remains based on `row_hash`.
- The `row_hash` algorithm and business columns remain stable so existing
  partial output files can still be resumed.

## Goals

- Remove the private intermediate CSV `WCVP_combined.csv`.
- Reduce the WCVP/GIFT pipeline from two Python execution steps to one Python
  execution step after GIFT classification.
- Preserve the final output schema consumed by
  `datapreparation/step1_3_combine_species.py`.
- Preserve deterministic deduplication and `row_hash` generation.
- Keep verification local and network-free by testing GBIF behavior with mocked
  lookup functions.

## Non-Goals

- Do not change WCVP lifeform classification rules.
- Do not change GIFT trait lookup behavior.
- Do not change GBIF accepted-name resolution semantics.
- Do not add CLI arguments or a new orchestration layer.
- Do not rename the final output
  `selected_species_from_wcvp_and_GIFT.csv`.
- Do not re-run the full GBIF network workflow as part of normal verification.

## Target Layout

```text
datapreparation/step1_3_0_wcvp/
  step1_clean_wcvp.py
  step2_fetch_trait_from_GIFT.R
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
  selected_species_from_wcvp_and_GIFT.csv
```

`step3_combine.py` is removed because its only runtime responsibility becomes
part of `step4_fetch_from_GBIF.py`. The remaining filename keeps the current
GBIF-focused script name to minimize churn; any later renumbering can be handled
as a separate documentation-only cleanup.

## Component Design

### `step4_fetch_from_GBIF.py`

Reads:

- `sync/step1_3_0_wcvp/classified_lifeform_from_wcvp.csv`
- `sync/step1_3_0_wcvp/classified_lifeform_from_GIFT.csv`
- Existing `sync/step1_3_0_wcvp/selected_species_from_wcvp_and_GIFT.csv`, when
  present, to resume completed `row_hash` values.

Writes:

- `sync/step1_3_0_wcvp/selected_species_from_wcvp_and_GIFT.csv`

The script owns three local stages:

1. Load and validate the WCVP and GIFT classified CSV files.
2. Build the GBIF target DataFrame by concatenating, stripping key fields,
   dropping rows missing `family`, `genus`, or `taxon_name`, deduplicating by
   those three keys, sorting by those keys, and generating `row_hash`.
3. Query GBIF for rows whose `row_hash` is absent from the existing output and
   append only rows with a non-null `gbif_status`.

The in-memory target DataFrame keeps the same shape that `WCVP_combined.csv`
used to have after reading with `index_col="row_hash"`:

- index name: `row_hash`
- columns: `family`, `genus`, `taxon_name`, `WCVP_TRAIT`, `GIFT_TRAIT`

### Removed `step3_combine.py`

The script is deleted after its behavior is covered by tests against
`step4_fetch_from_GBIF.py`. No runtime module should import it.

Historical migration design and plan files under `docs/superpowers/` may still
mention the old step because they document prior work. They are not current
pipeline contracts.

## Data Flow

```text
sync/step1_3_0_wcvp/wcvp_names.csv
  -> classified_lifeform_from_wcvp.csv
  -> unclassified_lifeform_from_wcvp.csv
  -> classified_lifeform_from_GIFT.csv
  -> step4_fetch_from_GBIF.py
  -> selected_species_from_wcvp_and_GIFT.csv
  -> datapreparation/step1_3_combine_species.py
  -> sync/step1_3_combine_species/candidate_species.parquet
```

## Error Handling

- Missing classified input files fail before GBIF work starts, with explicit
  file paths.
- Missing required input columns raise `KeyError` with the missing columns and
  source file path.
- Existing output files that cannot provide `row_hash` values produce a warning
  and are treated as having no completed rows, matching current behavior.
- GBIF network failures still return `(None, None)` for that row, and such rows
  are not appended so a later run can retry them.

## Testing And Verification

Add local pytest coverage for:

- Building the GBIF target DataFrame from the two classified CSV inputs.
- Preserving the previous `row_hash` algorithm and participating column order.
- Deduplicating by `family`, `genus`, and `taxon_name` with WCVP rows preferred
  when they appear first.
- Running `main()` with a mocked GBIF resolver, an existing completed
  `row_hash`, and no `WCVP_combined.csv` output.
- Raising `KeyError` when either classified input is missing required columns.

Use the repository-required Conda environment for Python checks:

```bash
conda run -n mapping2 pytest tests/test_wcvp_gbif_merge.py -q

conda run -n mapping2 python -m py_compile \
  datapreparation/step1_3_0_wcvp/step4_fetch_from_GBIF.py

conda run -n mapping2 python -m ruff check \
  datapreparation/step1_3_0_wcvp/step4_fetch_from_GBIF.py \
  tests/test_wcvp_gbif_merge.py
```

Normal verification should not call real GBIF. A real execution run can be done
separately only when the user explicitly asks for it.

## Compatibility Notes

- Existing partial `selected_species_from_wcvp_and_GIFT.csv` files remain
  resumable as long as they contain `row_hash`.
- Downstream `step1_3_combine_species.py` does not need a code change because
  it already reads the final selected species CSV and ignores `row_hash`.
- The valid `"NA"` country or region code policy is not directly exercised by
  these two WCVP/GIFT classified inputs, but the change should avoid introducing
  broad missing-value filtering beyond the existing `family`, `genus`, and
  `taxon_name` key checks.
