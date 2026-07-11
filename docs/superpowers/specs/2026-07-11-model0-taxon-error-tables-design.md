# Model0 Taxon 错误表设计

## 目标

将现有仅展示非目标 taxon 误判情况的 confusion CSV 拆分为两张语义明确的表：

- `confused_taxa.csv`：展示哪些非目标 taxon 被误判为当前目标 taxon，以及对应数量和比例。
- `missed_taxa.csv`：展示当前目标 taxon 被漏判为 background 的数量和比例。

两张表只为非空测试 split 生成。Train 和 Validation 不生成 taxon 错误表。

## Evaluator 接口

`Evaluator.evaluate()` 继续接收可选的 `true_taxon` 和 `confusion_table_path`，两者必须同时提供或同时省略。`confusion_table_path` 的语义从单个 CSV 文件路径改为输出目录。

提供这两个参数时，Evaluator 在 `confusion_table_path` 下固定写入：

```text
confused_taxa.csv
missed_taxa.csv
```

`true_taxon` 必须是 `pandas.Series`，且其索引和顺序必须与评估数据完全一致。`confusion_table_path` 必须是 `pathlib.Path`。Evaluator 负责创建尚不存在的输出目录。

返回结果中的 `confusion_table_path` 继续返回调用方提供的目录路径。日志分别记录两张 CSV 的实际路径。未提供 taxon 错误表参数时，返回值保持为 `None`。

## 输出目录

为避免多个测试 split 使用相同固定文件名时互相覆盖，`model0/main.py` 为每个测试 split 提供独立目录：

```text
results/<lifeform>/<target_taxon>/seed_<seed>/<split_name>/
  confused_taxa.csv
  missed_taxa.csv
```

现有 prediction CSV 和 PR curve 的路径契约不变。空测试 split 继续由主流程跳过。

## `confused_taxa.csv`

该表统计假阳性：真实 taxon 不是当前目标 taxon，但模型将样本预测为当前目标 taxon。

固定列为：

```text
actual_taxon
sample_count
confused_count
confusion_rate
```

字段定义：

- `actual_taxon`：样本的真实非目标 taxon。
- `sample_count`：当前测试 split 中该 taxon 的样本总数。
- `confused_count`：其中被预测为当前目标 taxon 的样本数。
- `confusion_rate`：`confused_count / sample_count`。

表格按 `confusion_rate`、`confused_count` 降序稳定排序。零误判的已评估 taxon 仍保留。缺失的真实 taxon 保留为空值分组，避免样本从统计中静默消失。若测试 split 没有非目标样本，则仍写出带固定表头的空 CSV。

## `missed_taxa.csv`

该表统计假阴性：真实 taxon 是当前目标 taxon，但模型将样本预测为 background。

固定列为：

```text
actual_taxon
sample_count
missed_count
miss_rate
```

每个文件包含当前目标 taxon 的一行：

- `actual_taxon`：当前目标 taxon。
- `sample_count`：当前测试 split 中目标 taxon 的样本总数。
- `missed_count`：其中被预测为 background 的样本数。
- `miss_rate`：`missed_count / sample_count`，等于 `1 - recall`。

预测规则与现有 evaluator 保持一致：只有正类概率严格大于 decision threshold 才预测为目标 taxon。因此，目标样本的正类概率小于或等于 threshold 时计为漏判。

测试 split 按数据流程约定必须包含目标 taxon。若提供 taxon 错误表参数但目标样本数为零，Evaluator 抛出明确的 `ValueError`，不写出无定义的漏判率。

## 实现结构

Evaluator 使用两个独立的私有写入函数：

- 一个按真实非目标 taxon 分组并写出 `confused_taxa.csv`。
- 一个汇总当前目标 taxon 的假阴性并写出 `missed_taxa.csv`。

两个函数共享当前评估已经计算出的 `y_pred_binary`，不重复调用 predictor，也不从 prediction CSV 读回数据。`true_taxon` 只用于评估输出，不传入 predictor，保持现有防止 taxonomy 泄漏的边界。

AutoGluon 训练、predictor 清理、阈值选择、逐样本 prediction CSV、PR curve 和聚合指标计算均不改变。

## 验证

Evaluator 测试覆盖：

- 两张表的固定文件名、列顺序、计数和比率。
- `confused_taxa.csv` 的排序、零误判行、缺失 taxon 分组和仅表头空表。
- `missed_taxa.csv` 的单行目标 taxon、漏判计数、阈值边界和零目标样本异常。
- `confusion_table_path` 的目录语义、参数配对、类型、索引校验、返回值和日志。
- taxonomy 不传入 predictor，现有预测和指标行为不变。

Main 测试覆盖：

- Train 和 Validation 不提供 taxon 错误表参数。
- 每个非空测试 split 取得正确的 `true_taxon`。
- 不同测试 split 使用独立目录，不发生文件覆盖。

所有 Python 验证使用 `mapping2` Conda 环境，至少运行 focused evaluator/main pytest，以及 changed Python files 的 Ruff lint 和 format checks。

## 非目标

- 不将 one-vs-background 模型改为多分类模型。
- 不推断漏判的目标样本具体被预测成哪个其他 taxon；二分类器只能确认其被预测为 background。
- 不生成跨 seed、跨目标 taxon 或 lifeform 的汇总表。
- 不改变训练、阈值校准或 predictor 生命周期。
