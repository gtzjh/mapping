# 按网格稀疏训练负样本设计

## 背景

`model0/data_loader.py` 当前在最终训练集 `train_data` 上使用 `Sampler.stratified_subsample()` 对负样本做按分类列的比例下采样。`model0.utils.spatialSplit.train_test_spatialsplit()` 已支持 `keep_grid_id=True`，可以把空间划分使用的内部网格组输出为公开列 `grid_id`。`Sampler` 也已经提供 `sparse_by_group(keep_records, group_id_col)`，可以限制每个分组最多保留的记录数。

## 目标

将最终训练集中的负样本下采样方式改为按空间网格稀疏化：只对 `train_data` 的负样本按 `grid_id` 分组，每个网格最多保留固定数量记录；训练正样本、验证集和三个测试集暂时不做稀疏化。

## 非目标

- 不修改第一次 initial train/test 空间划分的输出列。
- 不对 `val_data`、`test_non_inaturalist_data`、`test_inaturalist_data` 或 `test_urban_data` 做网格稀疏化。
- 不把 `grid_id` 输出给模型训练或保存结果。
- 不保留旧的 `negative_sample_multiplier` 比例下采样接口。

## 设计

### 空间划分

第一次 `train_test_spatialsplit()` 仍保持当前调用方式，不传 `keep_grid_id=True`。

第二次 `train_test_spatialsplit()` 用于从 `train_source_df` 生成 `train_data` 和 `val_data`，需要传入 `keep_grid_id=True`。这样最终 `train_data` 和 `val_data` 会临时带有 `grid_id`，其中只有 `train_data` 的负样本会使用这列做稀疏化。

### 训练负样本稀疏化

将现有 `subsample_negatives()` 改造成按网格稀疏负样本的函数，保留其“只处理训练集负样本”的职责边界：

- 通过 `label_col` 和 `target_taxon` 区分正样本与负样本。
- 正样本不采样，原样保留。
- 负样本调用 `Sampler(dataset=negative_records).sparse_by_group(keep_records=negative_keep_records_per_grid, group_id_col=GRID_ID_COLUMN)`。
- 拼回正样本和稀疏后的负样本，并按原索引排序。

新增模块常量 `GRID_ID_COLUMN = "grid_id"`，避免在多个调用点写裸字符串。

### 公共参数

`load_dataset()` 删除 `negative_sample_multiplier`，新增：

```python
negative_keep_records_per_grid: int = 1000
```

含义为每个 `grid_id` 最多保留的负样本记录数。

`model0/main.py` 同步删除 `NEGATIVE_SAMPLE_MULTIPLIER`，新增：

```python
NEGATIVE_KEEP_RECORDS_PER_GRID = 1000
```

并在调用 `load_dataset()` 时传入 `negative_keep_records_per_grid=NEGATIVE_KEEP_RECORDS_PER_GRID`。

### 输出

最终 `load_dataset()` 返回值继续只包含 `FEATURE_COLUMNS + LABEL_COLUMN`。即使第二次 split 中间带有 `grid_id`，返回给模型的数据不会包含该列。

## 错误处理

不额外吞掉 `Sampler.sparse_by_group()` 的校验错误。如果 `grid_id` 缺失、列名错误、`negative_keep_records_per_grid` 非法，直接让现有校验异常暴露出来，以便尽早发现数据流程配置问题。

## 测试建议

实现后可增加或更新 `data_loader` 相关测试，覆盖：

- 正样本全部保留。
- 负样本每个 `grid_id` 不超过 `negative_keep_records_per_grid`。
- 只有最终训练集负样本被稀疏化。
- `load_dataset()` 返回给模型的数据不包含 `grid_id`。

如果用户要求不运行测试，则只完成代码修改，不执行测试命令。
