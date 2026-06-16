# Data Clean Module Design

## Purpose

Split model0 data preparation into two explicit stages:

1. `data_clean` performs global data loading, filtering, and downsampling.
2. `data_loader` receives the downsampled dataframe and builds per-taxon train, validation, and test datasets.

This keeps expensive dataset preparation outside the per-taxon and per-seed `data_loader` call while preserving the current spatial split and model-training behavior.

## Accepted Decisions

- Add a new module: `model0/data_clean.py`.
- Add the public entrypoint: `data_clean()`.
- `main.pipeline()` reads `target_taxon.yaml` once with `load_target_taxon(TARGET_LEVEL)`.
- `main.pipeline()` passes the full target taxon tuple into `data_clean()`.
- `data_clean()` treats all target taxa for the configured level as the positive pool for global downsampling.
- `data_clean()` returns a dataframe without the training `label` column.
- `data_clean()` exposes `random_state=0`, but `main.pipeline()` does not pass it, so global downsampling uses the default fixed seed.
- The existing same-family negative preservation rule remains in place:
  - all positive-pool records are kept;
  - non-target records in families represented by the positive pool are kept;
  - other non-target records are stratified-downsampled.

## Architecture

`model0/data_clean.py` owns:

- parquet loading from `DATASET_PATH`;
- year filtering;
- continent filtering;
- bounding-box filtering;
- temporary positive-pool labeling for downsampling;
- stratified negative downsampling with the existing same-family preservation rule;
- returning an unlabeled dataframe for downstream per-taxon labeling.

`model0/data_loader.py` owns:

- current training taxon label creation;
- spatial train/test split;
- spatial train/validation split;
- optional train fold grouping;
- output-column selection;
- split label-count logging.

`model0/main.py` owns orchestration:

1. load target taxa from YAML;
2. call `data_clean()` once before the taxon and seed loops;
3. pass the same cleaned dataframe into `load_dataset()` for each current taxon and random seed.

## Public Interfaces

`data_clean.data_clean()` should accept the current data-selection and sampling controls:

- `dataset_path: Path | str`
- `year`
- `continent`
- `bounding_box`
- `target_level`
- `target_taxon`
- `negative_sample_ratio`
- `negative_stratified_col`
- `random_state=0`

It returns a `pd.DataFrame` containing the input feature and taxonomy columns needed by `data_loader`, but no `label` column.

`data_loader.load_dataset()` should change to accept:

- `dataset: pd.DataFrame`
- `target_level`
- `target_taxon`
- spatial split parameters
- train fold parameters
- `random_state`

It should no longer accept dataset path, year, continent, bounding box, or negative-sampling parameters.

## Data Flow

The intended flow is:

```text
target_taxa = load_target_taxon(TARGET_LEVEL)

cleaned_dataset = data_clean(
    dataset_path=DATASET_PATH,
    year=YEAR,
    continent=CONTINENT,
    bounding_box=BOUNDING_BOX,
    target_level=TARGET_LEVEL,
    target_taxon=target_taxa,
    negative_sample_ratio=NAGATIVE_SAMPLE_RATIO,
)

for taxon in target_taxa:
    for seed in RANDOM_STATES:
        train_data, val_data, test_data = load_dataset(
            dataset=cleaned_dataset,
            target_level=TARGET_LEVEL,
            target_taxon=taxon,
            random_state=seed,
            ...
        )
```

## Error Handling

`data_clean()` should use the current direct-error style. Missing columns, invalid target levels, unreadable parquet files, and sampling errors should raise normally. Since it runs once before the loops, a data-cleaning failure should fail the whole pipeline rather than being repeated for every taxon and seed.

`load_dataset()` should keep the current per-seed behavior: exceptions inside the taxon/seed loop are caught by `main.pipeline()`, logged, and the next seed continues.

## Tests

Add or adjust focused tests for:

- `data_clean()` applies read, year, continent, and bounding-box filters.
- `data_clean()` uses all YAML-provided target taxa as the downsampling positive pool.
- `data_clean()` preserves same-family negative records and stratified-samples other negatives.
- `data_clean()` returns no `label` column.
- `load_dataset()` receives a dataframe and no longer performs reading, filtering, or negative sampling.
- `main.pipeline()` calls `data_clean()` once outside the taxon and seed loops.
- `main.pipeline()` passes the same cleaned dataframe to every `load_dataset()` call.
- `main.pipeline()` does not pass `random_state` to `data_clean()`.

All Python verification must run through the `mapping` conda environment.
