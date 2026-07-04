# Model0 Target Taxon Loader Design

## Context

`model0/target_taxon.yaml` now expresses both `target_species` and `target_genus` as lifeform-grouped mappings. The current code has two loader concepts: `load_target_taxon()` for flat lists and `load_target_species_by_lifeform()` for grouped species. This creates an unnecessary split now that genus should use the same grouped YAML shape as species.

## Decision

Use a single public loader, `load_target_taxon()`, for model0 target taxon configuration. It supports only `species` and `genus` in this workflow and returns `dict[str, tuple[str, ...]]` for both levels.

The loader reads `target_species` or `target_genus` from YAML, requires the selected value to be a mapping of lifeform names to lists of strings, and normalizes `None` values to empty tuples. Empty lifeform groups are preserved so the pipeline can log and skip them.

`family` is out of scope for the target configuration loader. The existing `target_family` block in `target_taxon.yaml` should be commented out rather than deleted. No compatibility path is required for `load_target_taxon("family")`; it may fail naturally through the internal key lookup.

## Pipeline Flow

`model0/main.py` should treat species and genus the same way:

- `TARGET_LEVEL` is limited to `species` or `genus`.
- `iter_target_groups()` calls `load_target_taxon(TARGET_LEVEL)` and returns the mapping items.
- For each `(lifeform, target_taxa)` group, the pipeline cleans once and reuses the cleaned dataframe across taxa and seeds.
- Output directories remain grouped by lifeform: `results/<lifeform>/<taxon>/seed_<seed>`.

Lower-level family handling in `data_clean.py` and `data_loader.py` is not part of this change.

## Error Handling

`load_target_taxon()` should raise `ValueError` when:

- the YAML root is not a mapping;
- the selected `target_species` or `target_genus` value is missing or not a mapping;
- any lifeform key is not a string;
- any lifeform value is neither `None` nor a list of strings.

Flat species or genus lists are intentionally invalid.

## Tests

Update `tests/test_taxon_config.py` to verify:

- grouped species loads through `load_target_taxon("species")`;
- grouped genus loads through `load_target_taxon("genus")`;
- default YAML preserves ordering and normalizes empty groups;
- flat species/genus lists fail;
- invalid lifeform keys and invalid taxon values fail.

Update `tests/test_model0_main.py` to mock only `load_target_taxon()` and verify that both species and genus use lifeform-grouped execution.

Verification should run in the repository Conda environment:

- `conda run -n mapping2 pytest tests/test_taxon_config.py tests/test_model0_main.py`
- `conda run -n mapping2 ruff check model0/taxon_config.py model0/main.py tests/test_taxon_config.py tests/test_model0_main.py`
