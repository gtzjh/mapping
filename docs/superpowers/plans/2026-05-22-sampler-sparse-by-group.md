# Sampler Sparse By Group Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `Sampler.sparse_by_group()` and move column-specific sampling arguments from the `Sampler` constructor to the relevant methods.

**Architecture:** Keep `Sampler` as the single utility class in `model0/utils/sampler.py`, bound only to `dataset` and `random_state`. Use Pydantic method config models for validation. Implement `sparse_by_group()` by grouping the full DataFrame directly on `group_id_col`, sampling oversized groups, and returning a sorted copy.

**Tech Stack:** Python 3.12 style, pandas, Pydantic v2, pytest, mypy, Ruff, Conda environment `mapping`.

---

## File Structure

- Modify `model0/utils/sampler.py`: update `Sampler` constructor and docstrings, move `stratified_col` into method configs, add `sparse_by_group`.
- Modify `tests/test_sampler.py`: migrate existing tests to the new API and add new sparse-by-group behavior and validation tests.

Do not modify `model0/data_loader.py`; it is intentionally out of scope for this change.

## Task 1: Move Stratified Column Selection To Methods

**Files:**
- Modify: `tests/test_sampler.py`
- Modify: `model0/utils/sampler.py`

- [ ] **Step 1: Write the failing API migration tests**

Edit `tests/test_sampler.py` so existing `Sampler(...)` construction no longer passes `stratified_col`, and existing stratified methods receive `stratified_col` directly.

Use this replacement pattern throughout the file:

```python
sampled = Sampler(
    dataset=imbalanced_dataset,
    random_state=42,
).stratified_subsample(target_num=8, stratified_col="species")
```

Use this pattern for `drop_sparse_subsample` calls:

```python
filtered = Sampler(
    dataset=imbalanced_dataset,
    random_state=42,
).drop_sparse_subsample(min_records=4, stratified_col="species")
```

Replace `test_sampler_rejects_invalid_stratified_col` with method-level validation tests:

```python
@pytest.mark.parametrize("stratified_col", ["", "   ", "missing_species"])
def test_stratified_subsample_rejects_invalid_stratified_col(
    stratified_col: str,
) -> None:
    dataset = pd.DataFrame({"species": ["oak"], "record_id": ["oak-0"]})
    sampler = Sampler(
        dataset=dataset,
        random_state=42,
    )

    with pytest.raises(ValidationError, match="stratified_col"):
        sampler.stratified_subsample(target_num=1, stratified_col=stratified_col)


@pytest.mark.parametrize("stratified_col", ["", "   ", "missing_species"])
def test_drop_sparse_subsample_rejects_invalid_stratified_col(
    stratified_col: str,
) -> None:
    dataset = pd.DataFrame({"species": ["oak"], "record_id": ["oak-0"]})
    sampler = Sampler(
        dataset=dataset,
        random_state=42,
    )

    with pytest.raises(ValidationError, match="stratified_col"):
        sampler.drop_sparse_subsample(min_records=1, stratified_col=stratified_col)
```

Keep `test_stratified_subsample_accepts_coercible_random_state` and update it to:

```python
def test_stratified_subsample_accepts_coercible_random_state(
    imbalanced_dataset: pd.DataFrame,
) -> None:
    sampled_from_string = Sampler(
        dataset=imbalanced_dataset,
        random_state="7",
    ).stratified_subsample(target_num=8, stratified_col="species")
    sampled_from_int = Sampler(
        dataset=imbalanced_dataset,
        random_state=7,
    ).stratified_subsample(target_num=8, stratified_col="species")

    pdt.assert_frame_equal(sampled_from_string, sampled_from_int)
```

- [ ] **Step 2: Run tests to verify the new tests fail for the expected API reason**

Run:

```bash
conda run -n mapping python -m pytest tests/test_sampler.py -q
```

Expected: FAIL because `Sampler.__init__()` still requires `stratified_col` or because `stratified_subsample()` / `drop_sparse_subsample()` do not yet accept method-level `stratified_col`.

- [ ] **Step 3: Implement the method-level stratified column API**

In `model0/utils/sampler.py`, replace `_SamplerConfig`, `_SampleRecordsConfig`, and `_SparseStrataConfig` with these validation models:

```python
class _SamplerConfig(BaseModel):
    """采样器的构造参数校验模型。"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    dataset: pd.DataFrame
    random_state: int = 42


class _SampleRecordsConfig(BaseModel):
    """固定数量分层下采样的方法参数校验模型。"""

    model_config = ConfigDict(strict=True, arbitrary_types_allowed=True)

    dataset: pd.DataFrame
    target_num: Annotated[int, Field(strict=True, ge=0)]
    stratified_col: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
    ]

    @model_validator(mode="after")
    def _validate_stratified_column_exists(self) -> Self:
        if self.stratified_col not in self.dataset.columns:
            raise ValueError(f"stratified_col not found in dataset: {self.stratified_col}")
        return self


class _SparseStrataConfig(BaseModel):
    """稀疏类别过滤的方法参数校验模型。"""

    model_config = ConfigDict(strict=True, arbitrary_types_allowed=True)

    dataset: pd.DataFrame
    min_records: Annotated[int, Field(strict=True, ge=1)]
    stratified_col: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
    ]

    @model_validator(mode="after")
    def _validate_stratified_column_exists(self) -> Self:
        if self.stratified_col not in self.dataset.columns:
            raise ValueError(f"stratified_col not found in dataset: {self.stratified_col}")
        return self
```

Update `Sampler.__init__` to:

```python
def __init__(
    self,
    dataset: pd.DataFrame,
    random_state: int = 42,
) -> None:
    config = _SamplerConfig(
        dataset=dataset,
        random_state=random_state,
    )
    self._dataset = config.dataset
    self._random_state = config.random_state
```

Update method signatures to:

```python
def stratified_subsample(self, target_num: int, stratified_col: str) -> pd.DataFrame:
```

```python
def drop_sparse_subsample(self, min_records: int, stratified_col: str) -> pd.DataFrame:
```

Update method config creation:

```python
config = _SampleRecordsConfig(
    dataset=self._dataset,
    target_num=target_num,
    stratified_col=stratified_col,
)
```

```python
config = _SparseStrataConfig(
    dataset=self._dataset,
    min_records=min_records,
    stratified_col=stratified_col,
)
```

Update `_factorize_strata` to accept the method-level column:

```python
def _factorize_strata(self, stratified_col: str) -> tuple[pd.Series, pd.Index]:
    """返回稳定的类别编码，并将缺失值保留为有效类别。"""
    stratum_codes, stratum_values = pd.factorize(
        self._dataset[stratified_col],
        sort=False,
        use_na_sentinel=False,
    )
    return pd.Series(stratum_codes, index=self._dataset.index), stratum_values
```

Update callers:

```python
strata, stratum_values = self._factorize_strata(config.stratified_col)
```

```python
strata, _ = self._factorize_strata(config.stratified_col)
```

Update the warning message to use `config.stratified_col`:

```python
logger.warning(
    "Undersampling removed all records for "
    f"{deleted_strata_count} strata in {config.stratified_col!r}. "
    f"Original strata: {len(stratum_values)}, "
    f"kept strata: {len(sampling_strategy)}."
)
```

Update the `Sampler` class docstring and examples so they show `Sampler(records, random_state=0)` and method-level `stratified_col`.

- [ ] **Step 4: Run migrated sampler tests**

Run:

```bash
conda run -n mapping python -m pytest tests/test_sampler.py -q
```

Expected: PASS for existing sampler behavior after API migration.

- [ ] **Step 5: Commit Task 1**

Run:

```bash
git add model0/utils/sampler.py tests/test_sampler.py
git commit -m "refactor: move sampler columns to methods"
```

## Task 2: Add Sparse By Group

**Files:**
- Modify: `tests/test_sampler.py`
- Modify: `model0/utils/sampler.py`

- [ ] **Step 1: Write failing sparse-by-group tests**

Append these tests to `tests/test_sampler.py`:

```python
def test_sparse_by_group_limits_each_group_and_keeps_small_groups() -> None:
    dataset = pd.DataFrame(
        {
            "grid_id": ["a", "a", "a", "b", "b", "c"],
            "record_id": ["a-0", "a-1", "a-2", "b-0", "b-1", "c-0"],
        },
        index=[5, 1, 4, 3, 0, 2],
    )

    sampled = Sampler(dataset=dataset, random_state=42).sparse_by_group(
        keep_records=2,
        group_id_col="grid_id",
    )

    assert sampled.index.tolist() == sorted(sampled.index.tolist())
    assert sampled["grid_id"].value_counts().to_dict() == {
        "a": 2,
        "b": 2,
        "c": 1,
    }
    assert set(sampled.loc[sampled["grid_id"] == "b", "record_id"]) == {"b-0", "b-1"}
    assert set(sampled.loc[sampled["grid_id"] == "c", "record_id"]) == {"c-0"}
```

```python
def test_sparse_by_group_keeps_missing_values_as_one_group() -> None:
    dataset = pd.DataFrame(
        {
            "grid_id": ["a", None, None, None, "b"],
            "record_id": ["a-0", "na-0", "na-1", "na-2", "b-0"],
        },
        index=[4, 3, 1, 2, 0],
    )

    sampled = Sampler(dataset=dataset, random_state=42).sparse_by_group(
        keep_records=2,
        group_id_col="grid_id",
    )

    assert sampled.index.tolist() == sorted(sampled.index.tolist())
    assert sampled["grid_id"].isna().sum() == 2
    assert sampled["grid_id"].eq("a").sum() == 1
    assert sampled["grid_id"].eq("b").sum() == 1
```

```python
def test_sparse_by_group_returns_sorted_copy() -> None:
    dataset = pd.DataFrame(
        {
            "grid_id": ["a", "a", "b"],
            "record_id": ["a-1", "a-0", "b-0"],
        },
        index=[2, 0, 1],
    )

    sampled = Sampler(dataset=dataset, random_state=42).sparse_by_group(
        keep_records=2,
        group_id_col="grid_id",
    )

    expected = dataset.loc[[0, 1, 2]].copy()
    pdt.assert_frame_equal(sampled, expected)

    sampled.loc[0, "record_id"] = "changed"
    assert dataset.loc[0, "record_id"] == "a-0"
```

```python
def test_sparse_by_group_returns_empty_dataframe_with_same_columns() -> None:
    dataset = pd.DataFrame(
        {
            "grid_id": pd.Series(dtype="object"),
            "record_id": pd.Series(dtype="object"),
        }
    )

    sampled = Sampler(dataset=dataset, random_state=42).sparse_by_group(
        keep_records=2,
        group_id_col="grid_id",
    )

    assert sampled.empty
    assert sampled.index.tolist() == []
    assert sampled.columns.tolist() == dataset.columns.tolist()
```

```python
@pytest.mark.parametrize("keep_records", [0, -1, 1.5, True])
def test_sparse_by_group_rejects_invalid_keep_records(keep_records: object) -> None:
    dataset = pd.DataFrame({"grid_id": ["a"], "record_id": ["a-0"]})
    sampler = Sampler(dataset=dataset, random_state=42)

    with pytest.raises(ValidationError, match="keep_records"):
        sampler.sparse_by_group(keep_records=keep_records, group_id_col="grid_id")
```

```python
@pytest.mark.parametrize("group_id_col", ["", "   ", "missing_grid"])
def test_sparse_by_group_rejects_invalid_group_id_col(group_id_col: str) -> None:
    dataset = pd.DataFrame({"grid_id": ["a"], "record_id": ["a-0"]})
    sampler = Sampler(dataset=dataset, random_state=42)

    with pytest.raises(ValidationError, match="group_id_col"):
        sampler.sparse_by_group(keep_records=1, group_id_col=group_id_col)
```

```python
def test_sparse_by_group_rejects_duplicate_index() -> None:
    dataset = pd.DataFrame(
        {
            "grid_id": ["a", "a"],
            "record_id": ["a-0", "a-1"],
        },
        index=[0, 0],
    )
    sampler = Sampler(dataset=dataset, random_state=42)

    with pytest.raises(ValidationError, match="index"):
        sampler.sparse_by_group(keep_records=1, group_id_col="grid_id")
```

- [ ] **Step 2: Run tests to verify the new sparse-by-group tests fail**

Run:

```bash
conda run -n mapping python -m pytest tests/test_sampler.py -q
```

Expected: FAIL because `Sampler` does not yet define `sparse_by_group`.

- [ ] **Step 3: Implement `sparse_by_group`**

In `model0/utils/sampler.py`, add this validation model after `_SparseStrataConfig`:

```python
class _SparseByGroupConfig(BaseModel):
    """固定分组内记录数重采样的方法参数校验模型。"""

    model_config = ConfigDict(strict=True, arbitrary_types_allowed=True)

    dataset: pd.DataFrame
    keep_records: Annotated[int, Field(strict=True, ge=1)]
    group_id_col: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
    ]

    @model_validator(mode="after")
    def _validate_group_column_and_index(self) -> Self:
        if self.group_id_col not in self.dataset.columns:
            raise ValueError(f"group_id_col not found in dataset: {self.group_id_col}")
        if not self.dataset.index.is_unique:
            raise ValueError("dataset index must be unique for sparse_by_group")
        return self
```

Add this public method to `Sampler` after `drop_sparse_subsample`:

```python
def sparse_by_group(self, keep_records: int, group_id_col: str) -> pd.DataFrame:
    """按固定分组限制每组最多保留 ``keep_records`` 条记录。

    该方法直接在完整数据框上按 ``group_id_col`` 分组。记录数小于或
    等于 ``keep_records`` 的组会完整保留；记录数更大的组会无放回
    随机抽取 ``keep_records`` 条记录。缺失分组值会作为一个有效组。

    参数:
        keep_records: 每个组最多保留的记录数。必须是严格正整数。
        group_id_col: 用来定义固定分组的列名。

    返回:
        重采样后的数据框副本，按原始索引排序。

    异常:
        pydantic.ValidationError: 当参数不合法、分组列不存在，或输入
            数据索引不唯一时抛出。
    """
    config = _SparseByGroupConfig(
        dataset=self._dataset,
        keep_records=keep_records,
        group_id_col=group_id_col,
    )

    # 空数据框没有可抽样分组，直接保留列结构返回副本。
    if self._dataset.empty:
        return self._dataset.copy()

    # 只对超过阈值的组抽样，小组完整保留。
    sampled_parts = [
        group.sample(n=config.keep_records, random_state=self._random_state)
        if len(group) > config.keep_records
        else group
        for _, group in self._dataset.groupby(
            config.group_id_col,
            dropna=False,
            sort=False,
        )
    ]
    return pd.concat(sampled_parts).sort_index().copy()
```

Add a short example for `sparse_by_group` to the `Sampler` class docstring only if it stays concise.

- [ ] **Step 4: Run sampler tests**

Run:

```bash
conda run -n mapping python -m pytest tests/test_sampler.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit Task 2**

Run:

```bash
git add model0/utils/sampler.py tests/test_sampler.py
git commit -m "feat: add sparse by group sampler"
```

## Task 3: Final Verification And Cleanup

**Files:**
- Review: `model0/utils/sampler.py`
- Review: `tests/test_sampler.py`

- [ ] **Step 1: Review Python formatting and comments**

Read `~/.codex/skills/python-format/SKILL.md` and apply it only to the changed Python files:

```text
model0/utils/sampler.py
tests/test_sampler.py
```

If it identifies safe fixes, apply them and rerun the checks in the next steps.

- [ ] **Step 2: Run mypy before Ruff**

Run:

```bash
conda run -n mapping python -m mypy model0/utils/sampler.py tests/test_sampler.py
```

Expected: exit code 0.

- [ ] **Step 3: Run Ruff**

Run:

```bash
conda run -n mapping python -m ruff check model0/utils/sampler.py tests/test_sampler.py
```

Expected: exit code 0.

- [ ] **Step 4: Run py_compile**

Run:

```bash
conda run -n mapping python -m py_compile model0/utils/sampler.py tests/test_sampler.py
```

Expected: exit code 0.

- [ ] **Step 5: Run focused pytest**

Run:

```bash
conda run -n mapping python -m pytest tests/test_sampler.py -q
```

Expected: exit code 0.

- [ ] **Step 6: Run repository-impact pytest for current known caller risk**

Run:

```bash
conda run -n mapping python -m pytest tests/test_sampler.py tests/test_autogluon_models.py -q
```

Expected: `tests/test_sampler.py` passes. `tests/test_autogluon_models.py` may fail if it exercises the intentionally out-of-scope old `data_loader.py` call site; if so, record the failure exactly and do not modify `model0/data_loader.py` unless the user expands scope.

- [ ] **Step 7: Commit any verification cleanup**

If Step 1 through Step 6 required additional file changes, run:

```bash
git add model0/utils/sampler.py tests/test_sampler.py
git commit -m "test: verify sampler sparse by group"
```

If there are no additional file changes, do not create an empty commit.

## Final Review Checklist

- `Sampler.__init__` accepts only `dataset` and `random_state`.
- `stratified_subsample` accepts `target_num` then `stratified_col`.
- `drop_sparse_subsample` accepts `min_records` then `stratified_col`.
- `sparse_by_group` accepts `keep_records` then `group_id_col`.
- Missing group IDs are treated as one valid group.
- Groups with `len(group) <= keep_records` are fully retained.
- Groups with `len(group) > keep_records` are sampled without replacement.
- `sparse_by_group` validates that the dataset index is unique.
- Returned DataFrames are copies sorted by original index.
- `model0/data_loader.py` remains unchanged.
