# Model0 Evaluator 设计说明

## 1. 目标

`model0/evaluator.py` 负责对已经训练完成的二分类 predictor 做统一阈值选择和
split 评估。训练逻辑仍由 `model0/models.py` 负责，实验编排由 `model0/main.py`
负责。

核心目标：

- 让 `run_autogluon()` 只负责训练并返回 predictor。
- 使用完整 validation set 选择一个正类阈值。
- 对 Train、Validation Sparse、Validation、Test Sparse、Test 五个 split 应用同一个阈值。
- 每个 split 输出逐样本 prediction CSV、正类 PR 曲线图和混淆矩阵图。
- 聚合评估指标只写入日志，不额外导出 summary CSV。
- 使用 `imblearn.metrics.classification_report_imbalanced` 输出不平衡分类报告。
- 使用 Pydantic v2 校验 evaluator 的构造参数和两个公开方法的输入。

## 2. 模块职责

### 2.1 `model0/evaluator.py`

`model0/evaluator.py` 只负责评估一个已训练 predictor：

- 校验 predictor 和评估输入。
- 从 predictor 获取 multiclass probability table。
- 根据完整 validation set 和外部传入的 sklearn 风格 metric callable 选择阈值。
- 对单个 split 生成预测标签、逐样本结果、评估指标和图像输出。
- 写入 split 级日志。

`model0/evaluator.py` 不负责：

- 训练 AutoGluon 模型。
- 读取或切分数据集。
- 管理 predictor 生命周期或清理模型文件。
- 聚合多个 split 为一个 summary CSV。
- 保存经纬度、family、genus、species、datasetKey 等 metadata 到 prediction CSV。

### 2.2 `model0/models.py`

`model0/models.py` 负责 AutoGluon 训练：

- `run_autogluon()` 使用训练集训练模型，并使用传入的 validation set 作为 AutoGluon
  `tuning_data`。
- AutoGluon 模型 artifacts 写入 `Results/<taxon>/autogluon/`。
- `cleanup_predictor()` 已移除；predictor 生命周期清理由调用方显式管理。

### 2.3 `model0/main.py`

`model0/main.py` 显式编排完整实验流程：

1. 加载目标 taxon。
2. 调用 `load_dataset()` 得到五个 split。
3. 调用 `run_autogluon()` 训练 predictor。
4. 实例化 `Evaluator`。
5. 使用完整 validation set 调用 `select_threshold()`。
6. 依次调用 `evaluate_split()` 评估五个 split。
7. 将 evaluator 输出直接写入 `Results/<taxon>/`。
8. 评估完成后直接调用 `predictor.delete_models(...); predictor.save_space()`。

## 3. Public API

### 3.1 `Evaluator`

推荐导入方式：

```python
from evaluator import Evaluator
```

在测试或包式导入场景中也可以使用：

```python
from model0.evaluator import Evaluator
```

构造器：

```python
class Evaluator:
    def __init__(
        self,
        *,
        predictor: Any,
        positive_class: Hashable,
        background_label: Hashable = "background",
    ) -> None:
        ...
```

参数：

- `predictor`：已经训练完成的 predictor，必须提供 callable `predict_proba` 方法。
- `positive_class`：正类标签，必须是 hashable。
- `background_label`：背景类标签，默认 `"background"`，必须是 hashable。

### 3.2 `select_threshold()`

```python
def select_threshold(
    self,
    *,
    data: pd.DataFrame,
    y_name: str,
    metric: Callable[..., float],
) -> _ThresholdSelectionResult:
    ...
```

用途：

- 从一个 validation-like split 中选择正类阈值。
- 主流程中应传入完整 validation set，而不是 sparse validation set。
- `metric` 接收 sklearn 风格 callable；默认主流程使用 `sklearn.metrics.f1_score`。

输入要求：

- `data` 必须是非空 `pandas.DataFrame`。
- `data` 必须包含标签列 `y_name`。
- `y_name` 必须是非空字符串。
- `metric` 必须是 callable。
- `data[y_name]` 中必须至少包含一个 `positive_class` 样本。
- predictor 返回的 probability table 必须包含 `positive_class` 对应概率列。

返回值：

`select_threshold()` 返回私有结果对象 `_ThresholdSelectionResult`。调用方只需要把它保存后
原样传给 `evaluate_split()`。

主要字段：

- `threshold`
- `metric_name`
- `metric_value`
- `precision`
- `recall`
- `f1`

阈值平局规则：

1. `metric_value` 更高优先。
2. `precision` 更高优先。
3. `threshold` 更高优先。

### 3.3 `evaluate_split()`

```python
def evaluate_split(
    self,
    *,
    split_name: str,
    data: pd.DataFrame,
    y_name: str,
    threshold_result: _ThresholdSelectionResult,
    prediction_csv_path: Path,
    pr_curve_path: Path,
    confusion_matrix_path: Path,
    precision_at_k_values: Sequence[int],
) -> _SplitEvaluationResult:
    ...
```

用途：

- 使用 `select_threshold()` 选出的统一阈值评估单个 split。
- 保存逐样本 prediction CSV。
- 保存正类 PR 曲线图。
- 保存二分类混淆矩阵图。
- 将 split 级指标写入 logger。

输入要求：

- `split_name` 必须是非空字符串。
- `data` 必须是非空 `pandas.DataFrame`。
- `data` 必须包含标签列 `y_name`。
- `threshold_result` 必须来自 `select_threshold()`。
- 三个输出路径必须是 `Path`。
- `precision_at_k_values` 必须是正整数序列，且不能包含重复值。

返回值：

`evaluate_split()` 返回私有结果对象 `_SplitEvaluationResult`。主要字段：

- `split_name`
- `sample_count`
- `positive_count`
- `average_precision`
- `pr_baseline`
- `precision_at_k`
- `prediction_csv_path`
- `pr_curve_path`
- `confusion_matrix_path`

## 4. Prediction CSV 契约

每个 split 输出一个 prediction CSV。主流程默认文件名：

```text
train_predictions.csv
validation_sparse_predictions.csv
validation_predictions.csv
test_sparse_predictions.csv
test_predictions.csv
```

CSV 列固定为：

```text
label
predicted_label
positive_probability
background_probability
prediction_threshold
TP
FP
FN
TN
```

说明：

- `label` 来自 `data[y_name]`。
- `predicted_label` 根据统一阈值生成。
- `positive_probability` 来自正类概率列。
- `background_probability` 只在 probability table 包含背景类列时填入，否则为空。
- 四个布尔列均基于正类视角。

## 5. 图片输出

每个 split 输出两张图片：

```text
*_pr_curve.jpg
*_confusion_matrix.jpg
```

PR 曲线规则：

- 只绘制正类 PR 曲线。
- 显示 average precision。
- 显示 PR baseline。
- 标出当前 split 在统一阈值下的 precision/recall 点。

混淆矩阵规则：

- 使用背景类和正类两个标签。
- 只保存图片，不把矩阵数字写入日志。

## 6. 日志内容

`evaluate_split()` 会写入 split 级日志，包括：

- split 名称。
- 样本数和正样本数。
- selected threshold。
- threshold metric name/value。
- average precision。
- PR baseline。
- precision@k。
- `classification_report_imbalanced` 输出。
- prediction CSV、PR 图和 confusion matrix 图路径。

## 7. 主流程调用示例

```python
from evaluator import Evaluator
from models import run_autogluon
from sklearn.metrics import f1_score

predictor = run_autogluon(
    train_data=train_data,
    val_data=val_data,
    results_dir=results_dir,
    y_name=Y_NAME,
    positive_class=target_taxon,
)

evaluator = Evaluator(
    predictor=predictor,
    positive_class=target_taxon,
)

threshold_result = evaluator.select_threshold(
    data=val_data,
    y_name=Y_NAME,
    metric=f1_score,
)

evaluation_splits = (
    ("Train", train_data, "train"),
    ("Validation Sparse", val_sparse_data, "validation_sparse"),
    ("Validation", val_data, "validation"),
    ("Test Sparse", test_sparse_data, "test_sparse"),
    ("Test", test_data, "test"),
)

for split_name, split_data, file_stem in evaluation_splits:
    evaluator.evaluate_split(
        split_name=split_name,
        data=split_data,
        y_name=Y_NAME,
        threshold_result=threshold_result,
        prediction_csv_path=results_dir / f"{file_stem}_predictions.csv",
        pr_curve_path=results_dir / f"{file_stem}_pr_curve.jpg",
        confusion_matrix_path=results_dir / f"{file_stem}_confusion_matrix.jpg",
        precision_at_k_values=(1, 3, 5, 10),
    )

predictor.delete_models(models_to_keep="best", dry_run=False)
predictor.save_space()
```

## 8. 测试覆盖范围

主要测试文件：

- `tests/test_model0_evaluator.py`
- `tests/test_autogluon_models.py`
- `tests/test_model0_main.py`

`tests/test_model0_evaluator.py` 覆盖：

- `Evaluator` 构造参数校验。
- `select_threshold()` 输入校验。
- 无正样本和缺少正类概率列的错误路径。
- metric callable 调用约定。
- F1 阈值选择和平局规则。
- metric name 推断。
- `evaluate_split()` 输入校验。
- prediction CSV 列和预测标签。
- TP、FP、FN、TN 布尔列。
- 正类和背景类概率输出。
- 缺少背景概率列时的 CSV 行为。
- PR 曲线图和混淆矩阵图保存。
- PR 曲线阈值标记使用统一阈值下的实际 split prediction。
- 返回结果中的路径和指标。
- 日志中的不平衡分类报告和指标。
- precision@k 的概率排序和 k 值截断。

`tests/test_autogluon_models.py` 覆盖：

- `run_autogluon()` 转发 `positive_class`。
- `run_autogluon()` 只训练并返回 predictor。
- validation set 作为 `tuning_data`。
- `run_autogluon()` 不再调用 `predict()` 或 `predict_proba()`。
- `run_autogluon()` 不再接收旧的评估 split 参数。
- validation set 为空时在 fit 前报错。

`tests/test_model0_main.py` 覆盖：

- 主流程只把训练所需数据传给 `run_autogluon()`。
- 主流程使用完整 validation set 调用 `select_threshold()`。
- 主流程对五个 split 调用 `evaluate_split()`。
- 五个 split 的输出路径命名。
- `precision_at_k_values == (1, 3, 5, 10)`。
- `predictor.delete_models(...); predictor.save_space()` 在全部评估之后调用。

## 9. 验证命令

相关验证应在项目 Conda 环境中运行：

```bash
conda run -n mapping python -m pytest tests/test_model0_evaluator.py
conda run -n mapping python -m pytest tests/test_autogluon_models.py tests/test_model0_main.py
conda run -n mapping python -m mypy model0/evaluator.py model0/models.py model0/main.py
conda run -n mapping python -m ruff check model0/evaluator.py model0/models.py model0/main.py tests/test_model0_evaluator.py tests/test_autogluon_models.py tests/test_model0_main.py
conda run -n mapping python -m py_compile model0/evaluator.py model0/models.py model0/main.py
```

## 10. 注意事项

- 完整 validation set 用于 AutoGluon tuning data 和阈值选择。
- 所有 split 使用同一个 selected threshold。
- `Evaluator` 不管理 predictor 生命周期；评估完成后由主流程直接调用
  `predictor.delete_models(...); predictor.save_space()`。
- prediction CSV 不包含坐标和 taxon metadata。
- `imbalanced-learn` 是运行 evaluator 所需依赖；本模块直接导入
  `classification_report_imbalanced`。
- `select_threshold()` 返回的 `_ThresholdSelectionResult` 和 `evaluate_split()` 返回的
  `_SplitEvaluationResult` 是私有类型；外部代码可以传递和读取结果，但不应把它们当作长期稳定的公共类型。
