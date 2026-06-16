# Data Clean Module Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `model0/data_clean.py` so global reading, filtering, and YAML target-pool downsampling happen once before per-taxon `data_loader` splitting.

**Architecture:** `data_clean()` will own parquet loading, year/continent/bounding-box filtering, temporary target-pool labels, and stratified negative downsampling. `data_loader.load_dataset()` will accept an already-cleaned dataframe and only perform current-taxon labeling, spatial splits, fold grouping, and output column selection. `main.pipeline()` will load target taxa once, call `data_clean()` once, then reuse the cleaned dataframe for all taxon and seed runs.

**Tech Stack:** Python, pandas, pytest, Ruff, existing `utils.Sampler`, existing `utils.spatialSplit.SpatialSplitter`, `conda run -n mapping` for checks.

---

### Task 1: Add `data_clean` Tests

**Files:**
- Create: `tests/test_data_clean.py`

- [ ] **Step 1: Write failing tests for filtering and unlabeled output**

Create `tests/test_data_clean.py` with:

```python
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL0_DIR = PROJECT_ROOT / "model0"
if str(MODEL0_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL0_DIR))

import data_clean  # noqa: E402
from data_clean import (  # noqa: E402
    CONTINENT_COLUMN,
    FAMILY_COLUMN,
    FEATURE_COLUMNS,
    LABEL_COLUMN,
    LATITUDE_COLUMN,
    LONGITUDE_COLUMN,
    SPECIES_COLUMN,
    YEAR_COLUMN,
)


def _source_dataframe() -> pd.DataFrame:
    rows = {
        "id": [0, 1, 2, 3, 4, 5],
        YEAR_COLUMN: [2024, 2024, 2024, 2023, 2024, 2024],
        CONTINENT_COLUMN: ["Europe", "Europe", "Europe", "Europe", "Asia", "Europe"],
        LATITUDE_COLUMN: [45.0, 46.0, 47.0, 48.0, 49.0, 80.0],
        LONGITUDE_COLUMN: [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
        FAMILY_COLUMN: [
            "Target family",
            "Target family",
            "Other family",
            "Other family",
            "Other family",
            "Other family",
        ],
        "genus": [
            "Target genus",
            "Related genus",
            "Other genus",
            "Other genus",
            "Other genus",
            "Other genus",
        ],
        SPECIES_COLUMN: [
            "Target species",
            "Related species",
            "Other species",
            "Old species",
            "Asian species",
            "North species",
        ],
        "URBAN": [False, False, False, False, False, False],
    }
    for feature_column in FEATURE_COLUMNS:
        rows[feature_column] = [0.0] * 6
    return pd.DataFrame(rows).set_index("id")


def test_data_clean_filters_downsamples_and_returns_unlabeled_dataframe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_df = _source_dataframe()
    sampler_calls: list[dict[str, object]] = []

    class SpySampler:
        def __init__(self, dataset: pd.DataFrame, random_state: int = 42) -> None:
            self.dataset = dataset
            self.random_state = random_state

        def stratified_subsample(
            self,
            target_num: int,
            stratified_col: str,
        ) -> pd.DataFrame:
            sampler_calls.append(
                {
                    "index": self.dataset.index.tolist(),
                    "random_state": self.random_state,
                    "target_num": target_num,
                    "stratified_col": stratified_col,
                }
            )
            return self.dataset.copy()

    monkeypatch.setattr(data_clean, "read_parquet_files", lambda _path: source_df)
    monkeypatch.setattr(data_clean, "Sampler", SpySampler)

    cleaned = data_clean.data_clean(
        dataset_path="unused.parquet",
        year=(2024,),
        continent=("Europe",),
        bounding_box={
            "lon_min": 9.0,
            "lon_max": 12.5,
            "lat_min": 44.0,
            "lat_max": 47.5,
        },
        target_level="species",
        target_taxon=("Target species",),
        negative_sample_ratio=2,
    )

    assert cleaned.index.tolist() == [0, 1, 2]
    assert LABEL_COLUMN not in cleaned.columns
    assert sampler_calls == [
        {
            "index": [2],
            "random_state": 0,
            "target_num": 2,
            "stratified_col": SPECIES_COLUMN,
        }
    ]


def test_data_clean_uses_all_target_taxa_as_positive_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_df = _source_dataframe().loc[[0, 1, 2]].copy()
    source_df.loc[1, SPECIES_COLUMN] = "Second target species"
    source_df.loc[1, FAMILY_COLUMN] = "Second target family"
    sampler_calls: list[dict[str, object]] = []

    class SpySampler:
        def __init__(self, dataset: pd.DataFrame, random_state: int = 42) -> None:
            self.dataset = dataset
            self.random_state = random_state

        def stratified_subsample(
            self,
            target_num: int,
            stratified_col: str,
        ) -> pd.DataFrame:
            sampler_calls.append(
                {
                    "index": self.dataset.index.tolist(),
                    "random_state": self.random_state,
                    "target_num": target_num,
                    "stratified_col": stratified_col,
                }
            )
            return self.dataset.iloc[0:0].copy()

    monkeypatch.setattr(data_clean, "read_parquet_files", lambda _path: source_df)
    monkeypatch.setattr(data_clean, "Sampler", SpySampler)

    cleaned = data_clean.data_clean(
        dataset_path="unused.parquet",
        target_level="species",
        target_taxon=("Target species", "Second target species"),
        negative_sample_ratio=3,
        random_state=99,
    )

    assert cleaned.index.tolist() == [0, 1]
    assert LABEL_COLUMN not in cleaned.columns
    assert sampler_calls == [
        {
            "index": [2],
            "random_state": 99,
            "target_num": 6,
            "stratified_col": SPECIES_COLUMN,
        }
    ]
```

- [ ] **Step 2: Run tests and verify they fail because `data_clean` is missing**

Run:

```bash
conda run -n mapping pytest tests/test_data_clean.py -q
```

Expected: FAIL during import with `ModuleNotFoundError: No module named 'data_clean'`.

### Task 2: Implement `model0/data_clean.py`

**Files:**
- Create: `model0/data_clean.py`
- Modify: `tests/test_data_clean.py`

- [ ] **Step 1: Create `model0/data_clean.py` by moving clean-stage helpers from `data_loader`**

Create `model0/data_clean.py` with:

```python
"""全局清洗 model0 训练候选数据：

1. 读取 GBIF_after_GEE parquet 数据
2. 按年份、大洲和经纬度范围筛选记录
3. 按 target_taxon.yaml 指定的目标分类集合构建临时采样标签
4. 保留全部目标集合记录和同科负样本，并对其他负样本分层下采样
5. 返回未包含训练 label 的 dataframe，供 data_loader 按当前 taxon 再打标签
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import pandas as pd

from utils import Sampler


TargetLevel = Literal["species", "genus", "family"]

logger = logging.getLogger(__name__)

# 输入列
INDEX_COLUMN = "id"
YEAR_COLUMN = "year"
CONTINENT_COLUMN = "continent"
SPECIES_COLUMN = "species"
GENUS_COLUMN = "genus"
FAMILY_COLUMN = "family"
LABEL_COLUMN = "label"
LATITUDE_COLUMN = "decimalLatitude"
LONGITUDE_COLUMN = "decimalLongitude"
URBAN_COLUMN = "URBAN"
FEATURE_COLUMNS = tuple(f"A{i:02d}" for i in range(64))

# 目标分类级别
TARGET_LEVEL_SPECIES = SPECIES_COLUMN
TARGET_LEVEL_GENUS = GENUS_COLUMN
TARGET_LEVEL_FAMILY = FAMILY_COLUMN

# 负样本统一标签
BACKGROUND_LABEL = "background"


def read_parquet_files(dataset_path: Path | str) -> pd.DataFrame:
    """从目录或文件读取 parquet 数据，仅保留 model0 需要的字段。"""
    required_input_columns = (
        INDEX_COLUMN,
        YEAR_COLUMN,
        CONTINENT_COLUMN,
        URBAN_COLUMN,
        LATITUDE_COLUMN,
        LONGITUDE_COLUMN,
        FAMILY_COLUMN,
        GENUS_COLUMN,
        SPECIES_COLUMN,
        *FEATURE_COLUMNS,
    )

    df = pd.read_parquet(dataset_path, columns=list(required_input_columns))
    df.set_index(INDEX_COLUMN, inplace=True)
    return df


def filters(
    dataset: pd.DataFrame,
    *,
    year: list[int] | tuple[int, ...] | None,
    continent: str | list[str] | tuple[str, ...] | set[str] | None,
    bounding_box: dict[str, float | None] | None = None,
) -> pd.DataFrame:
    """应用年份、大洲和经纬度范围过滤条件。"""
    filtered = dataset

    if year is not None:
        year_values = pd.to_numeric(filtered[YEAR_COLUMN], errors="coerce")
        filtered = filtered.loc[year_values.isin(year)]

    if continent is not None:
        continent_values = (continent,) if isinstance(continent, str) else continent
        filtered = filtered.loc[filtered[CONTINENT_COLUMN].isin(continent_values)]

    if bounding_box:
        if (lat_min := bounding_box.get("lat_min")) is not None:
            filtered = filtered.loc[filtered[LATITUDE_COLUMN] >= lat_min]
        if (lat_max := bounding_box.get("lat_max")) is not None:
            filtered = filtered.loc[filtered[LATITUDE_COLUMN] <= lat_max]
        if (lon_min := bounding_box.get("lon_min")) is not None:
            filtered = filtered.loc[filtered[LONGITUDE_COLUMN] >= lon_min]
        if (lon_max := bounding_box.get("lon_max")) is not None:
            filtered = filtered.loc[filtered[LONGITUDE_COLUMN] <= lon_max]

    return filtered


def create_y_label(
    dataset: pd.DataFrame,
    target_level: TargetLevel,
    target_taxon: str | list[str] | tuple[str, ...],
    *,
    family_col: str = FAMILY_COLUMN,
    genus_col: str = GENUS_COLUMN,
    species_col: str = SPECIES_COLUMN,
    label_col: str = LABEL_COLUMN,
    background_label: str = BACKGROUND_LABEL,
) -> pd.DataFrame:
    """按目标分类集合生成临时采样标签。"""
    target_taxa = (target_taxon,) if isinstance(target_taxon, str) else target_taxon
    level_col = {
        TARGET_LEVEL_SPECIES: species_col,
        TARGET_LEVEL_GENUS: genus_col,
        TARGET_LEVEL_FAMILY: family_col,
    }[target_level]

    output = dataset.copy()
    output.loc[:, label_col] = background_label
    target_mask = output[level_col].isin(target_taxa)
    output.loc[target_mask, label_col] = output.loc[target_mask, level_col]
    return output


def sparse_by_stratified_target(
    dataset: pd.DataFrame,
    *,
    label_col: str,
    target_taxon: str | list[str] | tuple[str, ...],
    family_col: str,
    stratified_col: str,
    negative_sample_ratio: int = 10,
    exclude_target_family: bool = True,
    random_state: int = 42,
) -> pd.DataFrame:
    """按目标样本倍数对负样本进行分层下采样。"""
    target_taxa = (target_taxon,) if isinstance(target_taxon, str) else target_taxon

    target_mask = dataset[label_col].isin(target_taxa)
    target_records = dataset.loc[target_mask]
    negative_records = dataset.loc[~target_mask]
    sample_target = len(target_records) * negative_sample_ratio

    preserved_negatives = negative_records.iloc[0:0].copy()
    sampling_candidates = negative_records

    if exclude_target_family:
        target_families = pd.Index(target_records[family_col].dropna().unique())
        same_family_mask = negative_records[family_col].isin(target_families)
        preserved_negatives = negative_records.loc[same_family_mask]
        sampling_candidates = negative_records.loc[~same_family_mask]

    sampled_negatives = Sampler(
        dataset=sampling_candidates,
        random_state=random_state,
    ).stratified_subsample(
        target_num=sample_target,
        stratified_col=stratified_col,
    )

    return (
        pd.concat([target_records, preserved_negatives, sampled_negatives])
        .sort_index()
        .copy()
    )


def data_clean(
    dataset_path: Path | str,
    year: list[int] | tuple[int, ...] | None = None,
    continent: str | list[str] | tuple[str, ...] | set[str] | None = None,
    bounding_box: dict[str, float | None] | None = None,
    *,
    target_level: TargetLevel,
    target_taxon: str | list[str] | tuple[str, ...],
    negative_sample_ratio: int = 10,
    negative_stratified_col: str = SPECIES_COLUMN,
    random_state: int = 0,
) -> pd.DataFrame:
    """读取、筛选并按 YAML 目标分类集合下采样，返回未打训练标签的数据。"""
    dataset = read_parquet_files(dataset_path)
    dataset = filters(
        dataset,
        year=year,
        continent=continent,
        bounding_box=bounding_box,
    )
    labeled_dataset = create_y_label(
        dataset,
        target_level,
        target_taxon,
    )
    sampled_dataset = sparse_by_stratified_target(
        labeled_dataset,
        label_col=LABEL_COLUMN,
        target_taxon=target_taxon,
        family_col=FAMILY_COLUMN,
        stratified_col=negative_stratified_col,
        negative_sample_ratio=negative_sample_ratio,
        random_state=random_state,
    )
    return sampled_dataset.drop(columns=[LABEL_COLUMN])
```

- [ ] **Step 2: Run `data_clean` tests and fix import issues only**

Run:

```bash
conda run -n mapping pytest tests/test_data_clean.py -q
```

Expected: PASS.

- [ ] **Step 3: Run Ruff on the new module and test**

Run:

```bash
conda run -n mapping python -m ruff check model0/data_clean.py tests/test_data_clean.py
```

Expected: PASS. If Ruff reports formatting or line-length issues, edit only the reported lines.

### Task 3: Narrow `data_loader` Tests and Implementation

**Files:**
- Modify: `model0/data_loader.py`
- Modify: `tests/test_data_loader.py`
- Modify: `tests/test_data_loader_api.py`

- [ ] **Step 1: Update `tests/test_data_loader.py` imports**

Change imports so sampling helpers come from `data_clean`, and `data_loader` tests focus on `load_dataset`:

```python
import data_clean  # noqa: E402
import data_loader  # noqa: E402
from data_clean import (  # noqa: E402
    BACKGROUND_LABEL,
    FAMILY_COLUMN,
    FEATURE_COLUMNS,
    LABEL_COLUMN,
    SPECIES_COLUMN,
    URBAN_COLUMN,
    sparse_by_stratified_target,
)
```

Also remove:

```python
import pandas.testing as pdt
```

- [ ] **Step 2: Update monkeypatch targets in sampling tests**

In `test_sparse_by_stratified_target_preserves_same_family_and_samples_other_negatives()` and `test_sparse_by_stratified_target_can_sample_all_non_targets()`, change:

```python
monkeypatch.setattr(data_loader, "Sampler", SpySampler)
```

to:

```python
monkeypatch.setattr(data_clean, "Sampler", SpySampler)
```

- [ ] **Step 3: Update `test_load_dataset_returns_train_validation_and_merged_test_splits` to pass a dataframe**

In this test, remove `sparse_by_stratified_target_calls`, `fake_sparse_by_stratified_target`, and monkeypatches for `read_parquet_files`, `filters`, and `sparse_by_stratified_target`. Build `source_df` without a label, keep `labeled_source_df` only as an expected split fixture, and call:

```python
(
    train_data,
    val_data,
    test_data,
) = data_loader.load_dataset(
    dataset=sampled_df.drop(columns=[LABEL_COLUMN]),
    target_level="species",
    target_taxon=("Target species",),
    random_state=123,
)
```

Delete these assertions:

```python
assert len(sparse_by_stratified_target_calls) == 1
assert sparse_by_stratified_target_calls[0]["index"] == list(range(8))
pdt.assert_frame_equal(captured_dataset, labeled_source_df)
assert sparse_kwargs["random_state"] == 123
assert sparse_kwargs["negative_sample_ratio"] == 10
assert sparse_kwargs["stratified_col"] == SPECIES_COLUMN
```

Keep the spatial split and output column assertions.

- [ ] **Step 4: Update `test_load_dataset_materializes_requested_train_group_series` to pass a dataframe**

Remove monkeypatches for `read_parquet_files`, `filters`, and `sparse_by_stratified_target`. Call:

```python
train_data, val_data, test_data = data_loader.load_dataset(
    dataset=source_df,
    target_level="species",
    target_taxon=("Target species",),
    train_group_col=TRAIN_GROUP_COL,
    train_fold_count=2,
    random_state=123,
)
```

- [ ] **Step 5: Update `tests/test_data_loader_api.py` for the new public signature**

Replace the existing assertion test with:

```python
def test_load_dataset_public_api_starts_from_cleaned_dataframe() -> None:
    signature = inspect.signature(data_loader.load_dataset)
    docstring = inspect.getdoc(data_loader.load_dataset) or ""

    assert "dataset" in signature.parameters
    assert "dataset_path" not in signature.parameters
    assert "year" not in signature.parameters
    assert "continent" not in signature.parameters
    assert "bounding_box" not in signature.parameters
    assert "negative_sample_ratio" not in signature.parameters
    assert "negative_stratified_col" not in signature.parameters
    assert "negative_keep_records_per_grid" not in signature.parameters
    assert "negative_keep_records_per_grid" not in docstring
```

- [ ] **Step 6: Run focused tests and verify they fail against current implementation**

Run:

```bash
conda run -n mapping pytest tests/test_data_loader.py tests/test_data_loader_api.py -q
```

Expected: FAIL because `data_loader.load_dataset()` still expects `dataset_path` and because sampling helpers still live in `data_loader`.

- [ ] **Step 7: Edit `model0/data_loader.py` imports and top docstring**

Remove unused imports and helper ownership from `data_loader.py`:

```python
from pathlib import Path
from taxon_config import load_target_taxon
from utils import Sampler
```

should be removed if no longer used.

Update the top docstring to:

```python
"""组装 model0 的多分类训练集、验证集和测试集：

1. 接收 data_clean 返回的下采样 dataframe
2. 根据当前目标分类生成标签列：
   - species：当前目标物种→种名，其余→background
   - genus：当前目标属→属名，其余→background
   - family：当前目标科→科名，其余→background
3. 使用 10 km 投影网格和 1 km 缓冲区先划分初始训练/测试集
4. 初始训练集继续按相同空间规则划分训练/验证集
5. 可选生成最终训练集空间分组列，供 AutoGluon 分组 bagging 使用
6. 输出训练集按配置保留特征、标签和可选分组列；验证/测试集仅保留特征和标签
"""
```

- [ ] **Step 8: Remove moved helpers from `model0/data_loader.py`**

Delete these functions from `data_loader.py`:

```python
read_parquet_files
filters
sparse_by_stratified_target
```

Keep `create_y_label()` in `data_loader.py` because it is still used for current-taxon training labels.

Keep shared column constants in `data_loader.py` if used by spatial split and tests.

- [ ] **Step 9: Change `load_dataset()` signature and body**

Change the function signature to:

```python
def load_dataset(
    dataset: pd.DataFrame,
    *,
    target_level: TargetLevel,
    target_taxon: str | list[str] | tuple[str, ...],
    spatial_grid_size: float = DEFAULT_SPATIAL_GRID_SIZE,
    spatial_crs: int = DEFAULT_SPATIAL_CRS,
    spatial_buffer_distance: float = DEFAULT_SPATIAL_BUFFER_DISTANCE,
    test_size: float = DEFAULT_TEST_SIZE,
    validation_size: float = DEFAULT_VALIDATION_SIZE,
    train_fold_count: int = DEFAULT_TRAIN_FOLD_COUNT,
    train_group_col: str | None = None,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
```

Update the docstring arguments by removing `dataset_path`, `year`, `continent`, `bounding_box`, `negative_sample_ratio`, and `negative_stratified_col`, and adding:

```python
dataset: 已由 data_clean 读取、筛选并下采样的 dataframe，不应包含训练 label 列。
```

At the start of the body, remove reading, filtering, and downsampling blocks. Keep only:

```python
dataset = create_y_label(
    dataset,
    target_level,
    target_taxon,
)
```

- [ ] **Step 10: Remove or update the `__main__` block**

Delete the `if __name__ == "__main__":` demo block from `data_loader.py`. It depends on the old file-loading signature and is not used by the pipeline or tests.

- [ ] **Step 11: Run focused tests**

Run:

```bash
conda run -n mapping pytest tests/test_data_clean.py tests/test_data_loader.py tests/test_data_loader_api.py -q
```

Expected: PASS.

- [ ] **Step 12: Run Ruff on changed Python files**

Run:

```bash
conda run -n mapping python -m ruff check model0/data_clean.py model0/data_loader.py tests/test_data_clean.py tests/test_data_loader.py tests/test_data_loader_api.py
```

Expected: PASS.

### Task 4: Update `main.pipeline()` Orchestration

**Files:**
- Modify: `model0/main.py`
- Modify: `tests/test_model0_main.py`

- [ ] **Step 1: Update fake module setup in `tests/test_model0_main.py`**

In `_load_main_module()`, create a fake `data_clean` module:

```python
    data_clean_module = types.ModuleType("data_clean")
```

Add:

```python
    clean_calls: list[dict[str, Any]] = []
    cleaned_dataset = pd.DataFrame({"cleaned": [1]})
```

Define:

```python
    def fake_data_clean(**kwargs: object) -> pd.DataFrame:
        clean_calls.append(dict(kwargs))
        return cleaned_dataset
```

Set:

```python
    setattr(data_clean_module, "data_clean", fake_data_clean)
    monkeypatch.setitem(sys.modules, "data_clean", data_clean_module)
```

Expose test state:

```python
    setattr(main_module, "_test_clean_calls", clean_calls)
    setattr(main_module, "_test_cleaned_dataset", cleaned_dataset)
```

- [ ] **Step 2: Update fake target taxa to include two taxa**

In `_load_main_module()`, change:

```python
setattr(
    taxon_config_module, "load_target_taxon", lambda _level: ("Target species",)
)
```

to:

```python
setattr(
    taxon_config_module,
    "load_target_taxon",
    lambda _level: ("Target species", "Second species"),
)
```

For tests that expect one taxon, set `main_module.load_target_taxon = lambda _level: ("Target species",)` inside that test before calling `pipeline()`.

- [ ] **Step 3: Update first pipeline test assertions**

In `test_pipeline_trains_calibrates_threshold_evaluates_three_splits_and_cleans_up()`, after `main_module = _load_main_module(monkeypatch)`, add:

```python
setattr(main_module, "load_target_taxon", lambda _level: ("Target species",))
```

After `main_module.pipeline()`, assert:

```python
clean_calls = cast(list[dict[str, Any]], main_module._test_clean_calls)
cleaned_dataset = cast(pd.DataFrame, main_module._test_cleaned_dataset)
assert clean_calls == [
    {
        "dataset_path": main_module.DATASET_PATH,
        "year": main_module.YEAR,
        "continent": main_module.CONTINENT,
        "bounding_box": main_module.BOUNDING_BOX,
        "target_level": main_module.TARGET_LEVEL,
        "target_taxon": ("Target species",),
        "negative_sample_ratio": main_module.NAGATIVE_SAMPLE_RATIO,
    }
]
```

Also assert:

```python
assert load_kwargs["dataset"] is cleaned_dataset
assert "dataset_path" not in load_kwargs
assert "year" not in load_kwargs
assert "continent" not in load_kwargs
assert "bounding_box" not in load_kwargs
assert "negative_sample_ratio" not in load_kwargs
```

- [ ] **Step 4: Add a test for one clean call reused across taxa and seeds**

Add this test before failure-path tests:

```python
def test_pipeline_cleans_once_and_reuses_dataframe_for_all_taxa_and_seeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main_module(monkeypatch)
    main_module.RANDOM_STATES = (1, 2)

    main_module.pipeline()

    clean_calls = cast(list[dict[str, Any]], main_module._test_clean_calls)
    cleaned_dataset = cast(pd.DataFrame, main_module._test_cleaned_dataset)
    load_calls = cast(list[dict[str, Any]], main_module._test_load_calls)

    assert len(clean_calls) == 1
    assert "random_state" not in clean_calls[0]
    assert clean_calls[0]["target_taxon"] == ("Target species", "Second species")
    assert [call["target_taxon"] for call in load_calls] == [
        "Target species",
        "Target species",
        "Second species",
        "Second species",
    ]
    assert [call["random_state"] for call in load_calls] == [1, 2, 1, 2]
    assert all(call["dataset"] is cleaned_dataset for call in load_calls)
```

- [ ] **Step 5: Run main tests and verify failure against current implementation**

Run:

```bash
conda run -n mapping pytest tests/test_model0_main.py -q
```

Expected: FAIL because `main.py` does not import or call `data_clean()` yet.

- [ ] **Step 6: Update `model0/main.py` imports**

Change:

```python
from data_loader import load_dataset
```

to:

```python
from data_clean import data_clean
from data_loader import load_dataset
```

- [ ] **Step 7: Update `pipeline()` to clean once before loops**

At the start of `pipeline()`, replace:

```python
for i in load_target_taxon(TARGET_LEVEL):
```

with:

```python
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

for i in target_taxa:
```

- [ ] **Step 8: Update `load_dataset()` call in `main.py`**

Replace the old call arguments:

```python
dataset_path=DATASET_PATH,
year=YEAR,
continent=CONTINENT,
bounding_box=BOUNDING_BOX,
```

with:

```python
dataset=cleaned_dataset,
```

Remove:

```python
negative_sample_ratio=NAGATIVE_SAMPLE_RATIO,
```

Do not pass `random_state` to `data_clean()`.

- [ ] **Step 9: Run main tests**

Run:

```bash
conda run -n mapping pytest tests/test_model0_main.py -q
```

Expected: PASS.

- [ ] **Step 10: Run Ruff on main and its tests**

Run:

```bash
conda run -n mapping python -m ruff check model0/main.py tests/test_model0_main.py
```

Expected: PASS.

### Task 5: Final Verification and Python Review

**Files:**
- Review: `model0/data_clean.py`
- Review: `model0/data_loader.py`
- Review: `model0/main.py`
- Review: `tests/test_data_clean.py`
- Review: `tests/test_data_loader.py`
- Review: `tests/test_data_loader_api.py`
- Review: `tests/test_model0_main.py`

- [ ] **Step 1: Run all focused model0 tests touched by the change**

Run:

```bash
conda run -n mapping pytest tests/test_data_clean.py tests/test_data_loader.py tests/test_data_loader_api.py tests/test_model0_main.py -q
```

Expected: PASS.

- [ ] **Step 2: Run Ruff for every changed Python file**

Run:

```bash
conda run -n mapping python -m ruff check model0/data_clean.py model0/data_loader.py model0/main.py tests/test_data_clean.py tests/test_data_loader.py tests/test_data_loader_api.py tests/test_model0_main.py
```

Expected: PASS.

- [ ] **Step 3: Run Python completion review**

Check the changed Python files for:

- `data_clean()` returns no `LABEL_COLUMN`.
- `data_clean()` default `random_state` is `0`.
- `main.pipeline()` does not pass `random_state` to `data_clean()`.
- `data_loader.load_dataset()` no longer reads files, filters rows, or down-samples negatives.
- `main.pipeline()` passes the same cleaned dataframe to all `load_dataset()` calls.
- No tests or code use `dataset_path`, `year`, `continent`, `bounding_box`, or negative-sampling parameters with `load_dataset()`.

- [ ] **Step 4: Commit implementation**

Run:

```bash
git status --short
git add model0/data_clean.py model0/data_loader.py model0/main.py tests/test_data_clean.py tests/test_data_loader.py tests/test_data_loader_api.py tests/test_model0_main.py
git commit -m "Refactor model0 data cleaning pipeline"
```

Expected: commit succeeds. Do not add unrelated files such as `README.md`.
