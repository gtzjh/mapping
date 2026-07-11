# Model0 Species 错误表修订设计

## 文档关系

本文档替代 `2026-07-11-model0-taxon-error-tables-design.md` 中关于
`true_taxon`、`confused_taxa.csv` 和 `missed_taxa.csv` 内容的设计。
旧设计保留为历史记录，但后续实现和测试以本文档为准。

## 目标

修正测试集错误表，使其始终按记录原本的 `species` 汇总：

- `missed_taxa.csv`：目标记录被预测为 `background` 时，列出哪些真实
  species 被漏判。
- `confused_taxa.csv`：非目标记录被预测为当前目标时，列出哪些真实
  species 被误判为目标。

两张表只保留实际发生对应错误的 species。错误率分母仍使用该 species
在完整目标或非目标测试子集中的样本总数。

本设计必须同时支持 `TARGET_LEVEL="species"` 和
`TARGET_LEVEL="genus"`。真实 species 仅用于错误表分组，不能参与模型
预测或目标/非目标判断。

## 术语

- `actual_species`：根据测试记录的 `id` 从清理后数据集中取回的真实
  species。
- `y_true_binary`：`data[y_name] == positive_class`，表示记录是否属于当前
  二分类器的目标类。
- `y_pred_binary`：正类概率严格大于决策阈值，表示模型是否预测为当前
  目标类。
- missed：`y_true_binary & ~y_pred_binary`，即假阴性。
- confused：`~y_true_binary & y_pred_binary`，即假阳性。

`actual_species` 描述错误记录原本属于哪个 species，不表示二分类模型
预测出了某个其他 species。非目标预测的模型标签仍为 `background`。

## 方案选择

采用由 `model0/main.py` 回查真实 species、由 `model0/evaluator.py` 负责
错误筛选和聚合的方案。

未采用的方案：

- 不把 species 保留在传给 predictor 的测试 DataFrame 中，避免 species
  意外成为模型特征。
- 不让 Evaluator 接收完整清理数据集，避免评估模块依赖数据清理结构。

## 数据流和模块边界

`data_clean.read_parquet_files()` 已将 `id` 设置为 DataFrame 索引。空间切分
和 `load_dataset()` 保留该索引，因此 `main.py` 可以对每个非空测试 split
执行：

```python
actual_species = cleaned_dataset.loc[split_data.index, "species"]
```

`main.py` 将对齐后的 `actual_species` 传给 Evaluator。Evaluator 不读取
`cleaned_dataset`，也不重复查询磁盘。

Evaluator 继续负责：

- 调用 predictor 并应用现有严格阈值规则；
- 根据 `data[y_name]` 计算目标/非目标真值；
- 根据 `actual_species` 汇总测试集错误；
- 写入测试 split 专属目录下的两张 CSV。

AutoGluon 训练留在 `model0/models.py`，主流程编排和 predictor 清理继续留在
`model0/main.py`。

## Evaluator 接口

将可选参数 `true_taxon` 更名为 `actual_species`：

```python
def evaluate(
    ...,
    actual_species: pd.Series | None = None,
    confusion_table_path: Path | None = None,
) -> dict[str, Any]:
    ...
```

`actual_species` 和 `confusion_table_path` 必须同时提供或同时省略。
`actual_species` 必须是 `pandas.Series`，并且索引、顺序和长度必须与
`data` 完全一致。`confusion_table_path` 必须是 `pathlib.Path`。

删除旧接口中“`true_taxon` 必须包含 positive class”的校验。对于 genus
分类器，`actual_species` 包含的是种名，本来就不会包含目标 genus 名。
目标/非目标只能通过 `y_true_binary` 判断。

Evaluator 不要求测试 split 一定包含目标记录。没有目标记录时，missed 表
为空；confused 表仍可正常统计。

返回结果中的 `confusion_table_path`、日志路径和输出目录语义保持不变。

## `missed_taxa.csv`

固定列为：

```text
actual_species
sample_count
missed_count
miss_rate
```

计算过程：

1. 使用 `y_true_binary` 选出完整目标测试子集。
2. 按 `actual_species` 计算该子集中的 `sample_count`。
3. 在相同子集中对 `~y_pred_binary` 求和，得到 `missed_count`。
4. 计算 `miss_rate = missed_count / sample_count`。
5. 只保留 `missed_count > 0` 的 species。
6. 按 `miss_rate`、`missed_count` 降序稳定排序。

目标测试子集为空或没有漏判时，仍写出包含固定表头的空 CSV。

## `confused_taxa.csv`

固定列为：

```text
actual_species
sample_count
confused_count
confusion_rate
```

计算过程：

1. 使用 `~y_true_binary` 选出完整非目标测试子集。
2. 按 `actual_species` 计算该子集中的 `sample_count`。
3. 在相同子集中对 `y_pred_binary` 求和，得到 `confused_count`。
4. 计算 `confusion_rate = confused_count / sample_count`。
5. 只保留 `confused_count > 0` 的 species。
6. 按 `confusion_rate`、`confused_count` 降序稳定排序。

非目标测试子集为空或没有误判时，仍写出包含固定表头的空 CSV。

## 缺失 species

聚合使用 `groupby(..., dropna=False, observed=True)`。发生错误但 species
缺失的记录保留为空值分组，避免从错误总数中静默消失。未发生错误的缺失
species 分组与其他零错误 species 一样不写入最终表。

## 文件和兼容性

继续为每个非空测试 split 写入：

```text
results/<lifeform>/<target_taxon>/seed_<seed>/<split_name>/
  confused_taxa.csv
  missed_taxa.csv
```

保留文件名 `confused_taxa.csv` 和 `missed_taxa.csv`，但两张表的分类身份列
由 `actual_taxon` 更名为 `actual_species`。保留结果字典中的
`confusion_table_path`。

Train 和 Validation 不生成 species 错误表。空测试 split 继续由主流程跳过。

逐记录 prediction CSV、PR curve、阈值校准、聚合指标、AutoGluon 训练和
predictor 清理行为均不改变。本次不向 prediction CSV 添加 `id` 或
`actual_species`；`id` 仅用于 `main.py` 在运行时回查 species。

## 测试设计

Evaluator 专项测试覆盖：

- genus 目标包含多个真实 species 时，missed 表分别统计各 species 的分母、
  漏判数和漏判率；
- 多个非目标 species 的 confused 计数和比率；
- 零错误 species 不出现在结果中；
- 完全无 missed 或 confused 时输出固定表头空 CSV；
- 没有目标记录时 missed 为空而 confused 仍正常生成；
- 缺失 species 错误保留为空值分组；
- `actual_species` 参数配对、类型和精确索引校验；
- 严格的 `positive_probability > decision_threshold` 规则保持不变；
- taxonomy 信息不传入 predictor。

Main 专项测试覆盖：

- Train 和 Validation 不传 `actual_species`；
- 每个非空测试 split 都按其 `id` 索引取回真实 species；
- `TARGET_LEVEL="genus"` 时仍固定读取 `cleaned_dataset["species"]`；
- 不同测试 split 继续使用独立错误表目录。

所有 Python 验证使用 `mapping2` Conda 环境。至少运行 evaluator/main focused
pytest，以及修改文件的 Ruff format check 和 lint check。

## 非目标

- 不将二分类模型改为多分类模型。
- 不声称推断出记录被预测成了哪个其他 species；模型只预测目标或
  `background`。
- 不生成逐记录错误明细或跨 seed、跨目标 taxon、跨 lifeform 汇总。
- 不修改训练、空间切分、阈值选择或 predictor 生命周期。
