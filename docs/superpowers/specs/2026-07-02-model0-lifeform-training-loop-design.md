# Model0 Lifeform Training Loop Design

## Context

`model0/target_taxon.yaml` now defines `target_species` as a mapping grouped by
lifeform:

- `tree`
- `shrub`
- `herb`

Each group contains species names. `model0/main.py` currently expects a flat
species tuple from `load_target_taxon("species")`, cleans one global target
pool, then iterates over `BIOME_NAME` values before iterating over each species.

The intended behavior is different: the pipeline should iterate over lifeform
groups from YAML instead of biome groups. For each lifeform, all rows in that
lifeform form the available pool before the existing negative-sampling step.
Within that pool, the pipeline still trains one binary classifier per target
species. For example, the `tree` pass uses tree records as the available pool;
when training `Juniperus oxycedrus`, `Olea europaea` and other non-target tree
rows are negative-sampling candidates.

## Goals

1. Match the new YAML shape for `target_species`.
2. Remove `BIOME_NAME` iteration from `model0/main.py`.
3. Iterate over `tree`, `shrub`, and `herb` groups from YAML.
4. Keep the task as single-species binary classification inside each lifeform
   group.
5. Ensure negative sampling happens within the current lifeform group, not
   before lifeform filtering.

## Proposed Approach

Add a small lifeform-aware path while preserving existing genus and family
configuration behavior.

`taxon_config.py` should continue returning a flat tuple for `family` and
`genus`. For species, add a dedicated helper that reads `target_species` as a
mapping from lifeform name to tuple of species names. The helper should validate
that the YAML root is a mapping, `target_species` is a mapping, each lifeform
value is a list, and every listed item is a string. Empty lifeform lists are
allowed and should be skipped by `main.py`.

`data_clean.data_clean()` should gain an optional `lifeform` filter. To keep
the negative pool correct, lifeform metadata must be joined before label
creation and downsampling when this filter is used. The cleaned data for a
lifeform pass should include only rows whose candidate species `lifeform`
matches the current group. After that, `create_y_label()` and
`sparse_by_stratified_target()` operate on the current lifeform pool and the
current group's species list.

`main.pipeline()` should:

1. Load species groups from YAML.
2. Iterate over the lifeform groups in YAML insertion order, normally `tree`,
   `shrub`, `herb`, without hardcoding biome values.
3. Skip empty groups with a log message.
4. Call `data_clean(..., target_taxon=group_species, lifeform=lifeform)`.
5. Iterate over species in the group and call `load_dataset(...,
   target_taxon=species)` for each species.
6. Use result directories that include the lifeform, such as
   `results/tree/Juniperus_oxycedrus/seed_42`.

## Alternatives Considered

### Filter after `data_clean()`

This is the smallest change to `main.py`, but it is not correct for the
requested sampling semantics. `data_clean()` currently creates labels and
downsamples before returning. Filtering by lifeform after that would make the
final negative pool depend on a global pre-filtered sample, not on the current
lifeform group.

### Flatten YAML and clean once

This avoids repeated cleaning calls, but it also mixes lifeforms during global
negative sampling and makes the training loop harder to reason about. The saved
I/O is not worth weakening the sample-pool semantics.

## Error Handling

- If `target_species` is not a mapping, raise a `ValueError` explaining the
  expected grouped YAML shape.
- If a lifeform group is not a list of strings, raise a `ValueError`.
- If a lifeform group is empty, skip it and log the skip.
- Existing candidate species parquet validation remains in place. Missing
  candidate parquet or missing `species` / `lifeform` columns should still fail
  clearly.

## Testing

Add focused tests for:

- Loading grouped species from `target_taxon.yaml`.
- Rejecting invalid grouped species YAML.
- Filtering `data_clean()` by lifeform before downsampling.
- `main.pipeline()` iterating lifeform groups and species, without using
  `BIOME_NAME` iteration.

Verification should use the repo-required environment:

```bash
conda run -n mapping2 pytest <focused tests>
conda run -n mapping2 python -m ruff check model0/main.py model0/taxon_config.py model0/data_clean.py <changed tests>
```

## Out Of Scope

- Changing model training semantics away from binary classification.
- Adding CLI arguments.
- Reworking evaluator, AutoGluon training, or spatial split logic.
- Changing `family` or `genus` YAML format.
