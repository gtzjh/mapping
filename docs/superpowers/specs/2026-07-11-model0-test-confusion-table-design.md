# Model0 测试集 Taxon 混淆表设计

## 目标

停止生成二分类 confusion matrix 图片，改为给每个目标 taxon、每个 seed 的测试集输出一张
CSV 表。该表把二分类标签 `background` 还原成样本在原始数据中的真实 taxon，并展示哪些
其他 taxon 最容易被当前分类器误判为目标 taxon。

本次不生成跨 seed、跨目标 taxon 或 lifeform 级汇总。

## 统计口径

当前模型是 one-vs-background 分类器。对目标分类器 A，真实 taxon 为 B、但二分类预测为
A 的测试样本计为一次 `B -> A` 混淆。A 被自身分类器预测为 `background` 时，无法从这个
分类器判断其被混成哪个具体 taxon，因此不进入本表。

每个实际 taxon 的统计值为：

```text
confusion_rate = confused_count / evaluated_count
```

其中 `evaluated_count` 是该实际 taxon 在当前测试 split 中的样本数，`confused_count` 是
其中被预测为目标 taxon 的样本数。表格按 `confusion_rate`、`confused_count` 降序排列。
零混淆的 taxon 仍保留，以区分“已评估但没有混淆”和“没有测试样本”。

## Evaluator 接口

`Evaluator.evaluate()` 删除 `confusion_matrix_path`，增加两个可选关键字参数：

```python
def evaluate(
    self,
    *,
    split_name: str,
    data: pd.DataFrame,
    y_name: str,
    decision_threshold: float,
    prediction_csv_path: Path,
    pr_curve_path: Path,
    true_taxon: pd.Series | None = None,
    confusion_table_path: Path | None = None,
) -> dict[str, Any]:
    ...
```

`true_taxon` 和 `confusion_table_path` 是成对可选参数：两者要么同时省略，要么同时提供。
主流程只为非空测试 split 提供它们；train 和 validation split 不生成混淆表。

提供参数时：

- `true_taxon` 必须是 `pandas.Series`。
- `true_taxon.index` 必须与 `data.index` 完全相同且顺序一致。
- `confusion_table_path` 必须是 `pathlib.Path`。
- `true_taxon` 只参与评估，绝不传入 `predict_proba()`，防止 taxonomy 泄漏到模型输入。

返回结果不再包含 `confusion_matrix_path`。生成混淆表时，结果包含
`confusion_table_path`；未生成时该键值为 `None`。其他指标和路径返回值保持不变。

## 输出文件

每个非空测试 split 输出：

```text
results/<lifeform>/<taxon>/seed_<seed>/<split_name>_confusion.csv
```

CSV 列固定为：

```text
split_name
actual_taxon
predicted_taxon
evaluated_count
confused_count
confusion_rate
```

`predicted_taxon` 恒为当前 evaluator 的目标 taxon。`actual_taxon` 包含测试集中实际出现的
所有非目标 taxon，而不只限于配置中的其他目标 taxa。没有非目标 taxon 时仍写出带固定
表头的空 CSV。

缺失的原始 taxon 保留为 CSV 中的空 `actual_taxon` 分组，使样本不会从单次评估统计中
静默消失。

## Main 数据流

`model0/main.py` 继续对 train、validation 和测试 split 调用 `evaluate()`，但不再为任何
split 传入 confusion matrix 图片路径。

对于每个非空测试 split，主流程按评估数据保留的原始索引，从共享清洗数据中取得真实
taxon：

```python
true_taxon = cleaned_dataset.loc[split_data.index, TARGET_LEVEL]
```

随后传入 `true_taxon` 和 `<split_name>_confusion.csv`。train 与 validation 不读取真实
taxon，也不生成混淆 CSV。现有 prediction CSV、PR curve、指标汇总、阈值校准和 predictor
清理流程保持不变。

## 删除内容

- 删除 confusion matrix 图片生成和相关日志。
- 删除 `_save_confusion_matrix()`。
- 删除 sklearn confusion matrix 绘图和计算导入。
- 删除 `confusion_matrix_path` 公共参数、返回键和主流程调用。

已有旧图片不会被自动删除；新运行不会再生成或覆盖它们。

## 错误与边界情况

- 可选参数只提供一个时抛出 `ValueError`。
- `true_taxon` 类型或 `confusion_table_path` 类型错误时抛出 `TypeError`。
- `true_taxon` 与 `data` 索引不完全一致时抛出 `ValueError`，不自动重排。
- 空测试 split 继续由主流程跳过，因此不生成混淆表。
- train 或 validation 的现有空数据行为不变。
- 真实 taxon 与目标 taxon 相同的样本不进入其他 taxon 混淆表。

## 测试与文档

测试覆盖：

- 成对可选参数、类型和索引校验。
- background 样本恢复为真实 taxon，且 taxonomy 不传给 predictor。
- 表格列、计数、比率、排序、零混淆行和空表头。
- train/validation 不输出混淆表，测试 split 输出正确路径。
- 不再生成或返回 confusion matrix 图片。
- 现有 prediction CSV、PR curve、阈值语义和指标行为不变。

同步更新 `docs/dev/model0_evaluator.md` 的公共接口、输出文件、日志、主流程示例和测试说明。
所有 Python 验证均使用 `conda run -n mapping2`。

