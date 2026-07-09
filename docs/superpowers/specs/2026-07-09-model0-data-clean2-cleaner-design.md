# Model0 Data Clean2 Cleaner Design

## Goal

Create an independent `model0/data_clean2.py` module with an OOP cleaning API for the new Step4/Step9/Step12 data flow. The module must not change `model0/data_clean.py`, `model0/main.py`, or `model0/data_loader.py`.

`data_clean2.py` is an independent module and currently does not promise compatibility with `model0/main.py`, `model0/data_loader.py`, or the legacy training pipeline.

The public entry point is `Cleaner`. The module does not expose a top-level `data_clean()` function.

## Inputs

The module uses module-level input path constants:

```python
STEP4_DIR = Path("sync/step4_clean")
STEP9_DIR = Path("sync/step9_tag_ecoregion")
STEP12_DIR = Path("sync/step12_extract")
```

These paths are not constructor or method parameters. Tests may monkeypatch the constants.

Year filtering first narrows files by the `global_<year>.parquet` filename pattern. When `year=None`, the module reads all matching top-level parquet files and does not recurse into temporary directories. Step4 and Step12 also apply a parquet filter on the `year` column. Step9 has no year column and is filtered by filename only. If a requested yearly file is missing from any source, `clean()` returns a correctly shaped empty DataFrame and logs a warning.

All three sources contain WGS84 coordinates and must apply `bounding_box` filters through parquet/dataset filters where possible.

## Public API

`Cleaner.__init__()` stores only parameters shared by both stages:

```python
Cleaner(target_level: TargetLevel)
```

`target_level` supports `"species"`, `"genus"`, and `"family"`.

`clean()` accepts cleaning-stage parameters:

```python
clean(
    *,
    year: list[int] | tuple[int, ...] | None = None,
    bounding_box: dict[str, float | None] | None = None,
    lifeform: str | None = None,
    max_coordinate_uncertainty_in_meters: float = 10,
    minimum_records: int = 10,
) -> pd.DataFrame
```

The first `clean()` call reads, joins, cleans, caches, and returns a copy of the full cleaned DataFrame. Later calls with the same parameters return a copy of the cached DataFrame. Calls with different parameters raise `RuntimeError`; callers should create a new `Cleaner` for a different cleaning configuration.

`clean()` returns a copy of the cached DataFrame. This prevents caller-side mutation from changing the internal cache.

`sparse()` accepts sampling-stage parameters:

```python
sparse(
    *,
    target_taxon: str | list[str] | tuple[str, ...],
    negative_sample_ratio: int | None = None,
    negative_stratified_col: Literal["family", "genus", "species"] = "species",
    exclude_target_genus: bool = False,
    random_state: int = 0,
) -> pd.DataFrame
```

Calling `sparse()` before `clean()` raises `RuntimeError`.

`sparse()` returns a copy of the sampled cached rows for the same cache-safety reason.

## Parameter Validation

Validate public parameters before reading or sampling:

- `minimum_records >= 1`;
- `max_coordinate_uncertainty_in_meters >= 0`;
- `negative_sample_ratio is None` or `negative_sample_ratio >= 0`;
- `bounding_box` longitude and latitude keys, when present, are numeric and in valid WGS84 ranges;
- `bounding_box` min values must be less than or equal to max values when both sides are present;
- `target_taxon` must not be an empty string or an empty sequence.

## Clean Flow

`clean()` performs these steps:

1. Read Step4 with `year`, `bounding_box`, optional `lifeform`, and `coordinateUncertaintyInMeters <= max_coordinate_uncertainty_in_meters` filters. Missing or non-numeric coordinate uncertainty values fail this filter, are removed, and are counted in the uncertainty drop log. It sets `id` as the index.
2. Read Step9 with the same `bounding_box` filter. It sets `id` as the index.
3. Read Step12 with the same `year` and `bounding_box` filters. It sets `id` as the index.
4. Use Step4 as the primary table and inner join Step9 and Step12 by `id`; only records present in all three sources remain. If Step9 or Step12 also has coordinate columns, those duplicate columns are discarded and Step4 coordinates are authoritative.
5. On the joined table, apply the lifeform/LULC rule:
   - keep `lifeform == "tree"` and `LULC == 2`;
   - keep `lifeform in {"shrub", "herb"}` and `LULC == 11`.
6. Apply minimum-record filtering on the configured `target_level`; keep taxa with `count >= minimum_records`.
7. Drop internal-only columns and cache the full cleaned DataFrame.

If no records remain, `clean()` returns a correctly shaped empty DataFrame and logs a warning.

## Output Contract

Both `clean()` and `sparse()` return DataFrames with `id` as the index and the same visible columns in this order:

```text
year
decimalLatitude
decimalLongitude
family
genus
species
lifeform
A00-A63
ECO_NAME
BIOME_NAME
REALM
```

The output does not include `URBAN`, `LULC`, `coordinateUncertaintyInMeters`, `continent`, `countryCode`, `datasetKey`, `scientificName`, or temporary `label`.

Column sources are fixed:

- `year`, `decimalLatitude`, `decimalLongitude`, `family`, `genus`, `species`, and `lifeform` come from Step4.
- `A00-A63` and `LULC` come from Step12; `LULC` is used internally and dropped from the returned output.
- `ECO_NAME`, `BIOME_NAME`, and `REALM` come from Step9.
- If Step9 or Step12 contains same-named coordinate fields after join, those fields are dropped and the output uses Step4 coordinates.

## Sparse Flow

`sparse()` works only from the cached full cleaned DataFrame and never rereads parquet files.

Internally it builds a lightweight working view containing only:

```text
id/index
family
genus
species
negative_stratified_col
```

`negative_stratified_col` is restricted to `family`, `genus`, or `species`, so sampling never pulls in `lifeform`, coordinates, year, ecoregion columns, or A00-A63.

The method creates a temporary `label` according to the cleaner's `target_level` and the provided `target_taxon`. If no positive target records exist, it returns a correctly shaped empty DataFrame and logs a warning.

When `negative_sample_ratio=None`, `sparse()` returns the full cached cleaned pool after confirming at least one positive target record exists. When a ratio is provided, it keeps all positive records and samples background records by the requested ratio. If `exclude_target_genus=True`, same-genus background records are preserved and only other background records are sampled. After sampling, `sparse()` uses sampled ids to return full rows from the cached cleaned DataFrame.

## Logging

Logs must distinguish read-stage and clean-stage reductions:

- Step4, Step9, and Step12 candidate row counts after lazy filters;
- missing requested yearly files in any source;
- records dropped by coordinate uncertainty;
- records dropped by three-source inner join;
- records dropped by the lifeform/LULC rule;
- taxa and records dropped by `minimum_records`;
- records dropped by sparse downsampling.

Each cleaning or sampling log should include dropped count and percentage of the relevant input count.

## Tests

Add `tests/test_data_clean2.py` with focused temporary parquet fixtures. Cover:

- Step4/Step9/Step12 filename, year, and bounding-box filtering;
- missing requested yearly files returning an empty output and warning;
- `id` set as the index and three-source inner join retaining only shared ids;
- coordinate uncertainty filtering;
- missing or non-numeric coordinate uncertainty values being removed;
- lifeform/LULC filtering after the three-source join;
- `minimum_records` semantics as `count >= minimum_records`;
- output fields and absence of internal columns;
- public parameter validation;
- `clean()` caching, same-parameter reuse, changed-parameter `RuntimeError`, and returned copies not mutating cache;
- `sparse()` before `clean()` `RuntimeError`;
- `negative_stratified_col` restricted to `family`, `genus`, and `species`;
- no-positive-target handling returning an empty output;
- negative sampling uses a lightweight view but returns full output fields.

Verification commands:

```bash
conda run -n mapping2 pytest tests/test_data_clean2.py -q
conda run -n mapping2 ruff check model0/data_clean2.py tests/test_data_clean2.py
```
