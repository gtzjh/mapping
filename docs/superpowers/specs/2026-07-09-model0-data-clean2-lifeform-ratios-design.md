# Model0 Data Clean2 Lifeform Ratio Sampling Design

## Goal

Extend the independent `model0/data_clean2.py` cleaner so `Cleaner.sparse()` can downsample background records with different ratios for `tree`, `shrub`, and `herb`.

Only the independent `data_clean2` surface is in scope. Do not change `model0/main.py`, `model0/data_loader.py`, legacy `model0/data_clean.py`, or the shared `Sampler` API.

This design supersedes the previous `data_clean2` cleaner design for `Cleaner.sparse()` ratio semantics, the lightweight sampling view, and sparse sampling flow. All other cleaner design decisions remain unchanged.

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

Each value must be a positive integer. `0`, negative values, floats, booleans, missing keys, extra keys, lists, and scalar integers are invalid and should raise `ValueError`. Zero is intentionally unsupported because a configured lifeform with positive target records should contribute ordinary background records; callers should use `None` for no downsampling rather than silently disabling one configured lifeform's background sampling.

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
5. Iterate lifeforms in fixed order: `tree`, `shrub`, then `herb`.
6. For each lifeform:
   - if positive record count is zero and ordinary background candidates exist for that lifeform, skip ordinary background sampling and log a warning;
   - if positive record count is zero and no ordinary background candidates exist for that lifeform, skip silently;
   - otherwise set `target_num = positive_count_for_lifeform * negative_sample_ratio[lifeform]`;
   - call `Sampler(dataset=lifeform_candidates, random_state=random_state).stratified_subsample()` inside that lifeform group, using the existing `negative_stratified_col`.
7. Return positive records, preserved same-genus background records, and sampled background records, then use their indexes to return full rows from the cached cleaned dataset.

If a lifeform has fewer background candidates than its target count, keep the existing `Sampler` behavior: return all candidates for that lifeform without error.

Preserved same-genus background records are additional records. They do not reduce or otherwise count against the ordinary background `target_num` for any lifeform.

For multi-taxon `target_taxon` inputs, compute positive counts from the combined positive set. This preserves the current multi-target semantics.

Positive detection must be based on membership in the configured target column, not on `label != BACKGROUND_LABEL`. This preserves the existing edge case where the literal taxon value can be `"background"`.

## Error Handling And Logging

Parameter validation should happen before sampling and should keep the current public-validation ordering. Invalid public parameters, including invalid `negative_sample_ratio`, should raise `ValueError` before checking whether `clean()` has been called.

Invalid `negative_sample_ratio` values raise `ValueError` with a message that names `negative_sample_ratio`.

If one or more lifeforms have ordinary background candidates but zero positive records during dict-based downsampling, log a warning for each skipped lifeform. The warning should make clear that ordinary background sampling for that lifeform was skipped because no positive target records existed for that lifeform. Do not warn for a zero-positive lifeform that also has no ordinary background candidates, which avoids noisy warnings after `clean(lifeform=...)`.

Existing no-positive-target behavior remains unchanged: if no positive records exist at all for `target_taxon`, return an empty output frame and log the existing warning.

## Tests

Update only `tests/test_data_clean2.py` for this feature.

Cover:

- `Cleaner.sparse()` accepts `negative_sample_ratio=None` and a complete `tree`/`shrub`/`herb` positive-integer dict.
- Scalar integers, zero values, negative values, floats, booleans, missing keys, and extra keys raise `ValueError`.
- Existing scalar-ratio tests must be rewritten. Calls that previously used `negative_sample_ratio=0`, `1`, or `2` should either use `None` for no downsampling or a complete lifeform ratio dict for downsampling.
- Lifeform-specific downsampling computes each `target_num` as same-lifeform positive count multiplied by that lifeform's ratio.
- `negative_stratified_col` is passed through to `Sampler.stratified_subsample()` inside each lifeform group.
- Per-lifeform sampling uses fixed `tree`, `shrub`, `herb` order and passes the caller's `random_state` to every `Sampler`.
- A lifeform with zero positive records and ordinary background candidates is skipped for ordinary background sampling and logs a warning.
- A lifeform with zero positive records and no ordinary background candidates is skipped without warning.
- `exclude_target_genus=True` still preserves same-genus background records across all lifeforms before ordinary background sampling.
- Preserved same-genus background records are not counted against ordinary background sampling targets.
- The literal taxon value `"background"` can still be selected as a positive target taxon.

Verification commands:

```bash
conda run -n mapping2 pytest tests/test_data_clean2.py -q
conda run -n mapping2 ruff check model0/data_clean2.py tests/test_data_clean2.py
```
