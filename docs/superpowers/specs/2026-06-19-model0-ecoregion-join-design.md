# Model0 Data Clean Ecoregion Join Design

## Goal

Add ecoregion metadata to the dataframe returned by `model0/data_clean.py`.
After the existing filtering, temporary label creation, and negative
downsampling steps, `data_clean()` should enrich the sampled dataframe with
`ECO_NAME`, `BIOME_NAME`, and `REALM` from Step9 ecoregion summary parquet
files before returning.

The helper must use PyArrow for Step9 parquet reads. It must not load Step9
summary files through full-table pandas reads.

## Inputs

`data_clean()` keeps its current public arguments. The ecoregion join is always
enabled and uses a module-level default directory:

- `sync/step9_tagged_ecoregion`

The helper scans only top-level files matching:

- `global_*.parquet`

This naturally excludes `.tmp/` and its nested parquet files.

## Helper

Add a helper in `model0/data_clean.py`, tentatively named
`join_ecoregion_columns()`.

The helper accepts:

- `sampled_dataset`: a dataframe indexed by `id`
- `ecoregion_dir`: the Step9 summary directory, defaulting to the module-level
  constant

The helper reads only these Step9 columns:

- `id`
- `ECO_NAME`
- `BIOME_NAME`
- `REALM`

It uses `sampled_dataset.index` as the target id set and applies the id filter
through PyArrow while scanning each `global_*.parquet` file. The implementation
may still need to scan parquet row groups when the files are not partitioned or
sorted by `id`, but it should avoid converting full Step9 summary files to
pandas dataframes.

## Data Flow

1. `data_clean()` reads the source GBIF/GEE parquet data and sets `id` as the
   dataframe index, as it does today.
2. Existing year, continent, and bounding-box filters run unchanged.
3. Existing temporary `label` creation runs unchanged.
4. Existing negative downsampling runs unchanged.
5. `join_ecoregion_columns()` scans top-level `global_*.parquet` files from the
   Step9 output directory with PyArrow.
6. Matched ecoregion rows are deduplicated by `id`. Files are processed in
   sorted filename order, and the first match wins.
7. The helper inner-joins the ecoregion metadata back to `sampled_dataset` by
   `id`.
8. `data_clean()` drops the temporary `label` column and returns the enriched
   dataframe.

Because the final join is an inner join, sampled records without a Step9
ecoregion match are removed from the returned dataframe.

## Error Handling

If no top-level `global_*.parquet` files exist in the Step9 directory, the helper
raises a clear `FileNotFoundError`.

If a Step9 file is missing one of the required columns, PyArrow should raise a
normal column-selection error. The helper does not hide this, because a malformed
Step9 summary should fail the model0 cleaning run.

If duplicate ids appear across multiple Step9 summary files, the helper keeps
the row from the first sorted file and ignores later matches for the same id.
Conflicting later ecoregion values do not raise.

## Tests

Add focused tests in `tests/test_data_clean.py`:

- `join_ecoregion_columns()` scans top-level `global_*.parquet` files and ignores
  `.tmp/` parquet files.
- The helper keeps only sampled rows with matching ecoregion ids.
- Duplicate ids across sorted Step9 files keep the first file's ecoregion row.
- `data_clean()` returns the enriched ecoregion columns and still removes the
  temporary `label` column.

Verification should use the repository Conda environment:

```bash
conda run -n mapping pytest tests/test_data_clean.py -q
conda run -n mapping ruff check model0/data_clean.py tests/test_data_clean.py
```
