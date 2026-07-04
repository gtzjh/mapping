# data_clean Optional Negative Sampling Design

## Goal

Allow callers of `model0/data_clean.py::data_clean()` to choose not to downsample negative records by leaving `negative_sample_ratio` as `None`.

This change only affects the default and `None` behavior of `data_clean()`. It does not change `model0/main.py`, which currently passes `NEGATIVE_SAMPLE_RATIO = 5` explicitly and should keep the existing training pipeline behavior.

## Current Behavior

`data_clean()` defaults `negative_sample_ratio` to `NEGATIVE_SAMPLE_RATIO`, currently `5`, and always calls `sparse_by_stratified_target()`. This means direct callers get downsampled negative records unless they pass a different integer ratio.

`sparse_by_stratified_target()` is the lower-level sampling function. It should keep requiring an integer ratio and should continue to mean "perform stratified negative downsampling."

## Proposed Behavior

Change the `data_clean()` signature to:

```python
negative_sample_ratio: int | None = None
```

When `negative_sample_ratio is None`, `data_clean()` should:

1. Read and filter the input data as it does today.
2. Apply optional lifeform filtering as it does today.
3. Drop sparse taxa as it does today.
4. Create the temporary `label` column as it does today.
5. Skip `sparse_by_stratified_target()`.
6. Continue with ecoregion and lifeform joins.
7. Drop the temporary `label` column before returning.

When `negative_sample_ratio` is an integer, `data_clean()` should keep the existing sampling path unchanged.

## Non-Goals

- Do not change `model0/main.py` defaults or pipeline behavior.
- Do not change `sparse_by_stratified_target()` to accept `None`.
- Do not introduce a second boolean switch for sampling.
- Do not alter sampler behavior, stratification behavior, or same-genus preservation behavior when an integer ratio is passed.

## Documentation

Update `model0/data_clean.py` module documentation and the `data_clean()` docstring so they state that `negative_sample_ratio=None` disables negative downsampling.

Keep references to integer ratios for the explicit sampling mode.

## Tests

Add focused coverage in `tests/test_data_clean.py` for the new default behavior:

- Calling `data_clean()` without `negative_sample_ratio` should not instantiate or call `Sampler`.
- The returned data should retain all records that survive the existing filters, sparse-taxon removal, metadata joins, and final `label` drop.

Existing tests that pass an integer ratio should continue to verify the current downsampling behavior.

## Verification

Run checks through the repository-required environment:

```bash
conda run -n mapping2 pytest tests/test_data_clean.py
conda run -n mapping2 python -m ruff check model0/data_clean.py tests/test_data_clean.py
```
