# Model0 Lifeform Join Design

## Goal

Add `lifeform` to the DataFrame returned by `model0/data_clean.py`.
The value comes from `sync/step1_3_combine_species/candidate_species.parquet`,
matched by the `species` column. Any cleaned output row whose `species` has no
matching candidate lifeform is filtered out.

## Context

`data_clean()` currently reads the model0 input parquet data, applies global
filters, creates a temporary `label`, performs global negative downsampling,
joins Step9 ecoregion metadata by `id`, then drops the temporary `label` before
returning the sampled dataset.

The candidate species parquet currently contains:

- `family`
- `genus`
- `species`
- `speciesKey`
- `lifeform`

The existing `lifeform` values are standardized as `tree`, `shrub`, and `herb`.

## Approach

Use a small helper in `model0/data_clean.py`, similar in responsibility to
`join_ecoregion_columns()`.

Add module constants:

- `CANDIDATE_SPECIES_PATH = Path("sync/step1_3_combine_species/candidate_species.parquet")`
- `LIFEFORM_COLUMN = "lifeform"`
- `CANDIDATE_SPECIES_COLUMNS = (SPECIES_COLUMN, LIFEFORM_COLUMN)`

Add:

```python
def join_lifeform_columns(
    sampled_dataset: pd.DataFrame,
    *,
    candidate_species_path: Path | str | None = None,
) -> pd.DataFrame:
    ...
```

The helper reads only `species` and `lifeform`, drops duplicate `species` values
with `keep="first"`, and inner-joins the lifeform lookup onto the sampled
dataset by `species`.

## Data Flow

The default `data_clean()` sequence becomes:

1. Read model0 parquet input.
2. Filter by continent and bounding box, with year filtering handled during read
   when provided.
3. Create the temporary global target/background `label`.
4. Downsample negative records.
5. Join Step9 ecoregion columns by `id`.
6. Join candidate-species `lifeform` by `species`.
7. Drop the temporary `label` and return.

The `lifeform` join is an inner join. Rows with species not present in
`candidate_species.parquet` are removed from the returned dataset.

## Error Handling

- If the candidate species parquet file does not exist, raise
  `FileNotFoundError` with the missing path.
- If the file lacks `species` or `lifeform`, raise `ValueError` listing the
  missing required columns.
- If the sampled dataset is empty, return an empty DataFrame with a `lifeform`
  column.
- If the candidate table contains duplicate `species`, keep the first row from
  the file read order.

## Public API

`data_clean()` should default to adding `lifeform` without adding a new public
parameter. Tests or specialized callers can exercise `join_lifeform_columns()`
directly with a custom `candidate_species_path`.

## Tests

Update `tests/test_data_clean.py` with focused coverage:

- `join_lifeform_columns()` adds `lifeform` and filters species missing from the
  candidate table.
- Duplicate candidate `species` rows keep the first `lifeform`.
- Missing candidate file raises `FileNotFoundError`.
- Missing required candidate columns raises a clear error.
- `data_clean()` calls the lifeform join by default and returns `lifeform` in the
  final output while dropping unmatched species.

Run verification with the repository-required Conda environment:

```bash
conda run -n mapping2 pytest tests/test_data_clean.py -q
conda run -n mapping2 python -m ruff check model0/data_clean.py tests/test_data_clean.py
```
