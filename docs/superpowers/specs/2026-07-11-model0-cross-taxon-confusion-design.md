# Model0 跨 Taxon 混淆表设计

## 目标

用 CSV 表替代每个 split 的二分类混淆矩阵图片，并在每个 lifeform 的全部
one-vs-background 分类器运行结束后，汇总真正可解释的类别误判方向和类别对排名。
该分析回答“真实 taxon B 有多大比例会被 taxon A 的分类器误判为 A”，不把独立
二分类器的输出表述为互斥的多分类预测。

## 统计口径

- `train`、`val` 和 `test_full` 都输出单个分类器的有方向混淆明细 CSV。
- 跨 taxon、跨 seed 的正式方向汇总和类别对排名只使用 `test_full`。
- 对目标分类器 A，真实 taxon 为 B 且二分类预测为正类的记录计为 `B -> A`。
- A 被自身分类器判为 background 是假阴性，但没有明确的替代 taxon，不进入类别对统计。
- 排名只比较当前 lifeform 配置中的目标 taxa。其他真实背景 taxa 仍保留在单分类器明细中，
  但不进入跨目标 taxon 汇总。
- 单方向混淆率为 `confused_count / evaluated_count`。
- 跨 seed 同时报告各 seed 混淆率的 mean/std，以及按样本数加权的
  `pooled_confusion_rate`。
- 无方向类别对得分为两个方向 `confusion_rate_mean` 的算术平均。若任一方向没有可评估
  样本，该类别对仍可保留方向数据，但 `pair_confusion_score` 为空，不参与有效排名。

## Evaluator 公共接口

`Evaluator.evaluate()` 调整为：

```python
def evaluate(
    self,
    *,
    split_name: str,
    data: pd.DataFrame,
    true_taxon: pd.Series,
    y_name: str,
    decision_threshold: float,
    prediction_csv_path: Path,
    pr_curve_path: Path,
    confusion_table_path: Path,
) -> dict[str, Any]:
    ...
```

接口变化：

- 新增 `true_taxon`，其值是当前 `TARGET_LEVEL` 对应的原始 species 或 genus。
- `true_taxon` 与模型输入分离；它只参与评估，绝不传给 `predict_proba()`，避免分类标签泄漏。
- 删除 `confusion_matrix_path`，新增 `confusion_table_path`。
- 返回结果删除 `confusion_matrix_path`，新增 `confusion_table_path` 和
  `confusion_records`。后者是可直接供 `main.py` 汇总的普通记录列表，避免写出 CSV 后立即
  重新读取。
- prediction CSV 和 PR 曲线契约保持不变。

新增输入校验：

- `true_taxon` 必须是 `pandas.Series`。
- `true_taxon.index` 必须与 `data.index` 完全相同且顺序一致，防止真实类别与预测错位。
- `confusion_table_path` 必须是 `pathlib.Path`。
- 缺失真实 taxon 在单分类器明细中保留为空类别；跨目标 taxon 汇总时自然排除。

## Evaluator 内部流程

1. 完成现有参数校验和新增的 `true_taxon`/路径校验。
2. 仅将现有 `data` 传给 predictor，并维持当前正类概率和严格大于阈值的预测语义。
3. 维持 prediction CSV、PR 曲线、average precision、precision、recall、F1 和日志计算。
4. 使用可保留缺失值的显式 mask 选择 `true_taxon != positive_class` 的记录，再以
   `dropna=False` 按 `true_taxon` 分组。
5. 对每个真实 taxon 计算评估数、被当前分类器判为正类的数量和混淆率。
6. 即使 `confused_count` 为 0 也保留该行，以区分“评估过但未混淆”和“没有评估样本”。
7. 按混淆率、混淆数量降序排列并写入 `confusion_table_path`；空结果仍写出带表头 CSV。
8. 删除 `_save_confusion_matrix()` 以及 `ConfusionMatrixDisplay`、`confusion_matrix` 导入。
9. 日志改为记录混淆明细 CSV 路径，不再记录或生成混淆矩阵图片。

## 单分类器输出

每个 seed/split 输出：

```text
results/<lifeform>/<taxon>/seed_<seed>/<split>_confusion.csv
```

无 lifeform 目录时沿用当前 root results 布局。CSV 列固定为：

```text
split_name
actual_taxon
predicted_taxon
evaluated_count
confused_count
confusion_rate
```

`predicted_taxon` 恒为当前 evaluator 的 `positive_class`。明细包括所有实际出现的非目标
taxa，而不仅是配置中的目标 taxa，以便诊断未列入候选模型的背景类别。

## Main 数据流与汇总

`model0/main.py` 在调用 evaluator 前，使用评估 DataFrame 保留的原始行索引，从共享的
`cleaned_dataset` 精确取得真实类别：

```python
true_taxon = cleaned_dataset.loc[split_data.index, TARGET_LEVEL]
```

`main.py` 将 `true_taxon` 和新的 CSV 路径传给 evaluator。对 `test_full` 返回的
`confusion_records` 补充 `seed`，先放入当前 seed 的临时集合。只有该 seed 的所有 split
评估和 predictor 清理全部成功后，才合并到当前 lifeform 集合；`train` 和 `val` 只保留
各自明细，不进入正式跨 taxon 排名。

一个 lifeform 的所有 taxon 和 seed 运行结束后输出两个文件：

```text
results/<lifeform>/confusion_directions.csv
results/<lifeform>/confusion_pairs.csv
```

`confusion_directions.csv` 列为：

```text
split_name
actual_taxon
predicted_taxon
seed_count
evaluated_count
confused_count
confusion_rate_mean
confusion_rate_std
pooled_confusion_rate
```

其中 `split_name` 固定为 `test_full`。方向表按 `confusion_rate_mean`、
`confused_count` 降序排列。

`confusion_pairs.csv` 将 `A -> B` 和 `B -> A` 合并为一行，列为：

```text
taxon_1
taxon_2
taxon_1_as_taxon_2_rate
taxon_2_as_taxon_1_rate
pair_confusion_score
```

`main.py` 从当前 lifeform 配置中的目标 taxa 构造所有二元组合，再关联方向汇总；因此即使
某个方向缺少样本，类别对仍会出现在表中。taxon 顺序使用稳定的字符串排序，保证重复运行
列方向一致。有效类别对按 `pair_confusion_score` 降序排列，缺少任一方向的类别对排在末尾。

## 失败与边界情况

- `true_taxon` 与评估数据索引不一致时立即抛出 `ValueError`，不尝试位置对齐或静默重排。
- evaluator 输入类型错误继续使用 `TypeError`，值或调用契约错误继续使用 `ValueError`。
- 单分类器 split 没有非目标记录时，写出空的明细 CSV；指标计算维持现有行为。
- 某个 taxon/seed 失败时，沿用当前失败隔离逻辑；即使失败前已有 split 完成，该 seed 的
  临时记录也不贡献混淆汇总。
- 某个方向没有真实样本时，不将其混淆率填成 0。
- 一个 lifeform 没有成功的 `test_full` 混淆记录时，仍写出带固定表头的两个汇总 CSV。
- 方向汇总以实际成功记录为准，并用 `seed_count` 显示每个方向的数据覆盖程度。

## 测试范围

`tests/test_model0_evaluator.py`：

- 校验 `true_taxon` 类型、索引和值顺序契约以及新的输出路径。
- 验证混淆明细列、计数、零混淆行、比率、排序和空表头行为。
- 验证真实 taxonomy 不会传入 predictor。
- 验证不再生成混淆矩阵图片，返回键和日志使用 `confusion_table_path`。
- 保持 prediction CSV、PR 曲线、阈值语义和现有指标测试。

`tests/test_model0_main.py`：

- 验证 `main.py` 按 split 索引从 `cleaned_dataset[TARGET_LEVEL]` 提取真实类别。
- 验证三个 split 都传入各自的 `true_taxon` 和 `*_confusion.csv` 路径。
- 验证只有 `test_full` 进入跨 taxon 汇总。
- 验证跨 seed 的 mean/std、pooled rate、失败 seed 和 seed coverage。
- 验证方向表筛选当前 lifeform 的目标 taxa。
- 验证双向类别对组合、稳定方向、得分、缺失方向和排序。
- 验证无成功记录时仍写出固定表头 CSV。

同步更新 `docs/dev/model0_evaluator.md` 的公共 API、输出文件、日志、主流程示例、测试覆盖
和注意事项。

## 验证

所有 Python 检查使用 `mapping2` Conda 环境。至少执行：

```bash
conda run -n mapping2 python -m pytest tests/test_model0_evaluator.py
conda run -n mapping2 python -m pytest tests/test_model0_main.py
conda run -n mapping2 python -m ruff check model0/evaluator.py model0/main.py tests/test_model0_evaluator.py tests/test_model0_main.py
conda run -n mapping2 python -m ruff format --check model0/evaluator.py model0/main.py tests/test_model0_evaluator.py tests/test_model0_main.py
conda run -n mapping2 python -m py_compile model0/evaluator.py model0/main.py
```

若 evaluator 或 main 的接口变化影响相邻测试，再运行文档列出的完整 Model0 相关 pytest
集合。

## 非目标

- 不把当前训练流程改成真正的多分类模型。
- 不比较独立二分类器的原始概率大小来强制选出唯一类别。
- 不改变 AutoGluon 训练、阈值校准、空间划分或 predictor 清理职责。
- 不删除 PR 曲线图。
- 不将真实 species/genus/family 作为模型特征。
