# Model0 Data Clean2 Lifeform Ratio Sampling Design

## Goal

Extend the independent `model0/data_clean2.py` cleaner so `Cleaner.sparse()` can downsample background records with different ratios for `tree`, `shrub`, and `herb`.

Only the independent `data_clean2` surface is in scope. Do not change `model0/main.py`, `model0/data_loader.py`, legacy `model0/data_clean.py`, or the shared `Sampler` API.

## Public API

Keep the existing `Cleaner.sparse()` parameter name, but narrow its sampling-ratio semantics:

```python
negative_sample_ratio: dict[str, int] | None = None
```

`None` keeps the current no-downsampling behavior: after confirming at least one positive target record exists, `sparse()` returns a copy of the full cleaned pool.

A dict enables lifeform-specific downsampling. It must contain exactly these keys:

```python
{"tree": int, "shrub": int, "herb": int}
```

Each value must be a positive integer. `0`, negative values, floats, booleans, missing keys, extra keys, lists, and scalar integers are invalid and should raise `ValueError`.

This is an intentional compatibility break for old calls such as `negative_sample_ratio=2`. Callers that want the same ratio for all lifeforms should pass:

```python
negative_sample_ratio={"tree": 2, "shrub": 2, "herb": 2}
```

## Sampling Flow

`clean()` remains unchanged.

`sparse()` continues to work from the cached cleaned dataset and never rereads parquet files. Its lightweight sampling view should add `lifeform` while still excluding heavy output fields such as coordinates, AEF bands, and ecoregion columns.

The downsampling flow is:

1. Label positive records by `target_level` and `target_taxon`.
2. Preserve all positive records.
3. When `exclude_target_genus=True`, preserve all same-genus background records across all lifeforms, matching current behavior.
4. Split the remaining background candidates by `lifeform` into `tree`, `shrub`, and `herb`.
5. For each lifeform:
   - if positive record count is zero, skip ordinary background sampling for that lifeform and log a warning;
   - otherwise set `target_num = positive_count_for_lifeform * negative_sample_ratio[lifeform]`;
   - call the existing `Sampler.stratified_subsample()` inside that lifeform group, using the existing `negative_stratified_col`.
6. Return positive records, preserved same-genus background records, and sampled background records, then use their indexes to return full rows from the cached cleaned dataset.

If a lifeform has fewer background candidates than its target count, keep the existing `Sampler` behavior: return all candidates for that lifeform without error.

For multi-taxon `target_taxon` inputs, compute positive counts from the combined positive set. This preserves the current multi-target semantics.

## Error Handling And Logging

Parameter validation should happen before sampling.

Invalid `negative_sample_ratio` values raise `ValueError` with a message that names `negative_sample_ratio`.

If one or more lifeforms have zero positive records during dict-based downsampling, log a warning for each skipped lifeform. The warning should make clear that ordinary background sampling for that lifeform was skipped because no positive target records existed for that lifeform.

Existing no-positive-target behavior remains unchanged: if no positive records exist at all for `target_taxon`, return an empty output frame and log the existing warning.

## Tests

Update only `tests/test_data_clean2.py` for this feature.

Cover:

- `Cleaner.sparse()` accepts `negative_sample_ratio=None` and a complete `tree`/`shrub`/`herb` positive-integer dict.
- Scalar integers, zero values, negative values, floats, booleans, missing keys, and extra keys raise `ValueError`.
- Lifeform-specific downsampling computes each `target_num` as same-lifeform positive count multiplied by that lifeform's ratio.
- `negative_stratified_col` is passed through to `Sampler.stratified_subsample()` inside each lifeform group.
- A lifeform with zero positive records is skipped for ordinary background sampling and logs a warning.
- `exclude_target_genus=True` still preserves same-genus background records across all lifeforms before ordinary background sampling.

Verification commands:

```bash
conda run -n mapping2 pytest tests/test_data_clean2.py -q
conda run -n mapping2 ruff check model0/data_clean2.py tests/test_data_clean2.py
```
