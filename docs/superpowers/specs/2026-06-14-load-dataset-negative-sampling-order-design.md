# load_dataset 负样本采样顺序调整设计

## 背景

`model0/data_loader.py` 当前 `load_dataset()` 会在完成空间划分后，分别对 train、validation 和 test 调用 `sparse_by_stratified_target()`。用户希望改为先对过滤并打标后的完整数据集执行一次负样本分层下采样，再将下采样后的数据集划分为 train、validation 和 test。

## 目标行为

`load_dataset()` 的主流程调整为：

1. 读取 parquet 数据。
2. 按 year、continent、bounding_box 过滤。
3. 按 target_level 和 target_taxon 生成 `label`。
4. 对完整已打标数据调用一次 `sparse_by_stratified_target()`。
5. 对下采样后的数据执行空间 train/test 划分。
6. 对初始 train 再执行空间 train/validation 划分。
7. 返回 train、validation、test，列仍为 `FEATURE_COLUMNS + LABEL_COLUMN`。

## 采样语义

全局采样继续沿用现有参数：

- `negative_sample_ratio`
- `negative_stratified_col`
- `random_state`
- 默认保留目标样本和同科负样本的现有 `sparse_by_stratified_target()` 行为

该变更不新增公开参数，也不保留 split 后采样开关。采样比例只保证在划分前的整体数据中成立；空间划分后的各 split 由空间分布自然决定，不再强制每个 split 单独满足同一负样本比例。

## 测试

更新 `tests/test_data_loader.py` 中 `load_dataset()` 相关测试：

- 断言 `sparse_by_stratified_target()` 只调用一次。
- 断言第一次 `train_test_spatialsplit()` 收到的是全局下采样后的数据。
- 断言第二次 `train_test_spatialsplit()` 基于初始 train 继续划分。
- 断言最终返回的 train、validation、test 列结构保持不变。

## 非目标

- 不修改 `Sampler` 或 `sparse_by_stratified_target()` 的内部采样算法。
- 不新增 split 后采样模式。
- 不改变 `load_dataset()` 的返回数量或返回列。
