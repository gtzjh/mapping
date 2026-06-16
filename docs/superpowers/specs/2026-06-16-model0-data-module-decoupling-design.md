# Model0 Data Module Decoupling Design

## Purpose

Keep `model0/data_clean.py` and `model0/data_loader.py` fully decoupled from
each other. Each module should own the small set of column-name constants and
target-level typing it needs, while sharing no production imports except the
general-purpose `utils` layer.

## Accepted Decisions

- Do not create a shared `schema.py`, `columns.py`, or similar registry module.
- Do not move constants into `utils/__init__.py`.
- `data_clean.py` and `data_loader.py` may import standard-library modules,
  third-party packages, and `utils`.
- `data_clean.py` and `data_loader.py` must not import each other.
- `data_clean.py` and `data_loader.py` must not import other model0 business
  modules such as `main`, `models`, `evaluator`, or `taxon_config`.
- Both modules may expose same-named constants as their own local data contract.

## Architecture

`data_clean.py` remains the global preprocessing stage. It reads and filters
input data, creates temporary labels for global target-pool sampling, performs
negative downsampling, and returns a dataframe without `label`.

`data_loader.py` remains the per-taxon splitting stage. It receives the cleaned
dataframe, creates labels for the current target taxon, performs train,
validation, and test spatial splits, optionally creates train fold groups, and
returns model-ready split dataframes.

The two stages communicate only through the dataframe columns they agree to use.
That agreement is intentionally represented as duplicated, local constants in
each module rather than as a production import relationship.

## Data Contract

Both modules should keep equivalent values for:

- `TargetLevel`
- `SPECIES_COLUMN`
- `GENUS_COLUMN`
- `FAMILY_COLUMN`
- `LABEL_COLUMN`
- `LATITUDE_COLUMN`
- `LONGITUDE_COLUMN`
- `FEATURE_COLUMNS`
- `BACKGROUND_LABEL`

`data_clean.py` additionally owns raw-data filtering constants such as
`INDEX_COLUMN`, `YEAR_COLUMN`, `CONTINENT_COLUMN`, and `URBAN_COLUMN`.

`data_loader.py` additionally owns split and output constants such as
`GRID_ID_COLUMN`, `REGION_PATH`, `REGION_COLUMN`, and spatial split defaults.

## Tests

Add tests that protect two properties:

- Static import boundary: `data_clean.py` and `data_loader.py` only import
  `utils` from project-local modules.
- Contract consistency: the duplicated shared contract constants have equal
  values in both modules.

These checks are test-only coupling. Production code remains decoupled.

## Verification

Run all Python verification through the repository `mapping` Conda environment:

```bash
conda run -n mapping pytest tests/test_data_clean.py tests/test_data_loader.py tests/test_data_loader_api.py -q
conda run -n mapping ruff check model0/data_clean.py model0/data_loader.py tests/test_data_clean.py tests/test_data_loader.py tests/test_data_loader_api.py
```
