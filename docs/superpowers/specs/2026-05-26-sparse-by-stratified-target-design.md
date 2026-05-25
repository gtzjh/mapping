# sparse_by_stratified_target 设计

## 背景

`model0/data_loader.py` 当前已有 `sparse_negatives_by_grid()`，用于保留目标样本并按网格稀疏化负样本。新需求是在同一模块新增 `sparse_by_stratified_target()`，对训练集负样本按指定列分层下采样。核心采样必须复用 `utils.Sampler.stratified_subsample()`，不在 helper 中重新实现分层抽样算法。

## 目标

新增一个业务 helper，并接入 `load_dataset()` 训练集流程：

- 目标样本始终完整保留。
- 默认完整保留与目标样本同科的非目标负样本。
- 只对非同科负样本按指定列分层下采样。
- 可通过开关改为对所有目标以外的负样本一起下采样。
- 训练集默认启用下采样，负样本采样目标为目标样本数量的 10 倍。
- 验证集、iNaturalist 测试集、非 iNaturalist 测试集保持完整，不做该下采样。

## Public API

在 `model0/data_loader.py` 中新增：

```python
def sparse_by_stratified_target(
    dataset: pd.DataFrame,
    *,
    label_col: str,
    target_taxon: tuple[str, ...],
    family_col: str,
    stratified_col: str,
    negative_sample_ratio: int = 10,
    exclude_target_family: bool = True,
    random_state: int = 42,
) -> pd.DataFrame:
    pass
```

`load_dataset()` 新增参数：

```python
negative_sample_ratio: int = 10
negative_stratified_col: str = SPECIES_COLUMN
exclude_target_family_from_negative_sampling: bool = True
random_state: int = 42
```

保留现有 `negative_keep_records_per_grid` 参数，避免破坏当前调用方；如果不再使用，只更新文档说明它不参与主流程。

## Data Flow

`sparse_by_stratified_target()` 的处理流程：

1. 用 `dataset[label_col].isin(target_taxon)` 识别目标样本。
2. 从目标样本的 `family_col` 自动推断目标科集合。
3. 计算 `sample_target = len(target_records) * negative_sample_ratio`。
4. 若 `exclude_target_family=True`：
   - 同科非目标负样本完整保留。
   - 非同科负样本传入 `Sampler(dataset=..., random_state=random_state).stratified_subsample(target_num=sample_target, stratified_col=stratified_col)`。
5. 若 `exclude_target_family=False`：
   - 所有非目标负样本一起传入 `Sampler.stratified_subsample()`。
6. 合并目标样本、完整保留的同科负样本、采样后的负样本，按原始索引排序并返回副本。

`load_dataset()` 的接入点：

1. 读取、筛选、建标签、初始空间 train/test 划分保持不变。
2. 训练集仍只保留 iNaturalist 记录。
3. 训练集再做 train/validation 空间划分。
4. 只对最终 `train_df` 调用 `sparse_by_stratified_target()`。
5. `val_df`、`test_inaturalist_df`、`test_non_inaturalist_df` 不调用该 helper。

## Validation And Errors

新增 helper 应显式校验会影响结果正确性的输入：

- `negative_sample_ratio` 必须是正整数，不能接受 `bool`。
- `label_col`、`family_col`、`stratified_col` 必须存在于 `dataset.columns`。
- `target_taxon` 必须至少包含一个非空目标名。
- 如果没有目标样本，抛出 `ValueError`，因为无法计算目标样本倍数或推断目标科。
- 当 `exclude_target_family=True` 时，如果目标样本的 `family_col` 没有任何非缺失科名，抛出 `ValueError`，因为同科排除逻辑无法定义目标科。
- 非同科负样本数量少于 `sample_target` 时不报错，沿用 `Sampler.stratified_subsample()` 的现有行为完整保留。

## Testing

更新 `tests/test_data_loader.py`，覆盖以下行为：

- 默认模式下目标样本完整保留，同科非目标负样本完整保留，只有非同科负样本被传给 `Sampler.stratified_subsample()` 并按指定列达到目标倍数。
- `exclude_target_family=False` 时，所有非目标负样本一起参与分层下采样。
- 当非目标负样本数量不足目标倍数时完整保留。
- 非法 `negative_sample_ratio`、缺失列、无目标样本、无法推断目标科时抛出错误。
- `load_dataset()` 只对最终训练集调用新 helper，验证集和两个测试集保持不变。

验证命令按仓库规则使用 Conda 环境：

```bash
conda run -n mapping python -m pytest tests/test_data_loader.py
conda run -n mapping python -m mypy model0/data_loader.py tests/test_data_loader.py
conda run -n mapping python -m ruff check model0/data_loader.py tests/test_data_loader.py
conda run -n mapping python -m py_compile model0/data_loader.py tests/test_data_loader.py
```
