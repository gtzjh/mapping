# Sampler Sparse By Group Design

## Purpose

Add a `sparse_by_group` sampling strategy to `model0.utils.sampler.Sampler`, and move column-specific sampling arguments out of the `Sampler` constructor.

The goal is to make `Sampler` a dataset-bound utility with method-level column selection:

```python
sampler = Sampler(dataset=records, random_state=42)
sampled = sampler.stratified_subsample(target_num=1000, stratified_col="species")
filtered = sampler.drop_sparse_subsample(min_records=10, stratified_col="species")
group_sampled = sampler.sparse_by_group(keep_records=5, group_id_col="grid_id")
```

## Scope

This change is limited to:

- `model0/utils/sampler.py`
- `tests/test_sampler.py`

Existing repository call sites, including `model0/data_loader.py`, are intentionally out of scope for this change even though they may still use the old constructor shape.

## API Changes

`Sampler.__init__` will no longer accept `stratified_col`.

New constructor:

```python
Sampler(dataset: pd.DataFrame, random_state: int = 42)
```

Updated existing methods:

```python
stratified_subsample(target_num: int, stratified_col: str) -> pd.DataFrame
drop_sparse_subsample(min_records: int, stratified_col: str) -> pd.DataFrame
```

New method:

```python
sparse_by_group(keep_records: int, group_id_col: str) -> pd.DataFrame
```

The column argument is intentionally placed after the primary sampling parameter.

## Behavior

`stratified_subsample` and `drop_sparse_subsample` keep their existing behavior. The only intended behavior change is that `stratified_col` is supplied per method call instead of at construction time.

`sparse_by_group` will:

- validate `keep_records` as a strict positive integer;
- validate `group_id_col` as a non-empty string after trimming surrounding whitespace;
- validate that `group_id_col` exists in `dataset.columns`;
- validate that `dataset.index.is_unique` is true and raise `pydantic.ValidationError` otherwise;
- treat missing values in `group_id_col` as one valid group;
- keep all records for groups with `len(group) <= keep_records`;
- sample `keep_records` records without replacement from groups with `len(group) > keep_records`;
- use the same `self._random_state` for each group sample;
- return a full DataFrame copy sorted by original index.

The chosen implementation samples directly on the full DataFrame grouped by `group_id_col`. It does not build a reduced index/group table and does not join sampled rows back to the original data.

## Internal Structure

Column validation should be shared across methods so `stratified_col` and `group_id_col` follow consistent rules.

`_factorize_strata` should accept the column name as an argument, preserving the existing `pd.factorize(..., use_na_sentinel=False)` behavior so missing values remain valid strata.

Any warning or error message that previously referenced `self._stratified_col` should reference the method-level column name instead.

## Error Handling

Use Pydantic validation models consistently with the existing module style. Invalid method arguments should raise `pydantic.ValidationError`.

Validation cases include:

- invalid `target_num`;
- invalid `min_records`;
- invalid `keep_records`;
- missing or blank `stratified_col`;
- missing or blank `group_id_col`;
- method column not present in `dataset.columns`;
- non-unique dataset index for `sparse_by_group`.

## Tests

Update existing sampler tests to the new constructor and method signatures.

Add `sparse_by_group` tests covering:

- each group is limited to at most `keep_records`;
- groups with records fewer than or equal to `keep_records` are fully retained;
- missing group IDs are sampled as one valid group;
- result indexes are sorted and the returned DataFrame is a copy;
- invalid `keep_records` values raise `ValidationError`;
- invalid `group_id_col` values raise `ValidationError`;
- duplicate dataset indexes raise `ValidationError`.

No tests for `model0/data_loader.py` are part of this change because that call site is explicitly out of scope.
