# Model0 Evaluator Refactor Design

## 背景

`model0` 当前把训练、预测概率、分类报告、PR 曲线绘制和模型清理都放在
`model0/models.py` 的 `run_autogluon()` 中。这个结构让训练函数承担了过多职责，
也让阈值选择、指标输出、逐样本预测导出等后续扩展变得不清晰。

本次改动将评估逻辑抽到新的 `model0/evaluator.py` 中，并让 `model0/main.py`
显式编排完整实验流程。`run_autogluon()` 将只负责训练并返回 predictor，不再接收
测试集，也不再做评估或模型清理。

## 目标

1. 新增 `model0/evaluator.py`，提供一个 `Evaluator` 类。
2. `Evaluator` 只暴露两个公开方法：
   - `select_threshold()`
   - `evaluate_split()`
3. 其他辅助类和函数均使用 `_` 前缀，表明它们是模块内部实现细节。
4. 使用 Pydantic v2 对 `Evaluator` 构造参数、`select_threshold()` 输入、
   `evaluate_split()` 输入进行校验。
5. 阈值选择不写死 F1，而是接收 sklearn 风格的 metric callable。
6. 主流程使用完整 validation set 选择阈值，默认 metric 为 `sklearn.metrics.f1_score`。
7. 稀疏 validation 只作为 AutoGluon tuning data，不用于阈值选择。
8. 每个 split 输出逐样本 prediction CSV。
9. 每个 split 保存正类 PR 曲线图和混淆矩阵图。
10. 聚合指标只写入 log，不额外导出 summary CSV。
11. 使用 `imblearn.metrics.classification_report_imbalanced` 替代 sklearn 普通
    `classification_report`。

## 非目标

1. 本次不修改 `data_loader.py` 返回 metadata 的方式。
2. prediction CSV 不包含经纬度、family、genus、species、datasetKey 等 metadata。
3. 本次不新增一个笼统的 `evaluate_all()`。
4. 本次不在 `Evaluator` 中管理 predictor 生命周期。
5. 本次不自动安装 `imbalanced-learn`。用户将手动安装该依赖。

## 模块边界

### `model0/models.py`

训练模块只负责 AutoGluon 训练和清理 helper。

```python
def run_autogluon(
    *,
    train_data: pd.DataFrame,
    val_sparse_data: pd.DataFrame,
    results_dir: Path,
    y_name: str = "label",
    positive_class: Hashable | None = None,
) -> TabularPredictor:
    """Train AutoGluon and return the fitted predictor."""
```

行为变化：

- 不再接收 `val_data`、`test_sparse_data`、`test_data`。
- 不再循环评估 5 个 split。
- 不再生成 PR 曲线或分类报告。
- 不再调用 `predictor.delete_models()` 或 `predictor.save_space()`。
- 训练仍使用 `val_sparse_data` 作为 `tuning_data`。
- 返回训练完成的 predictor。

```python
def cleanup_predictor(predictor: Any) -> None:
    """Delete non-best models and save predictor space after evaluation."""
```

`cleanup_predictor()` 行为：

- 调用 `predictor.delete_models(models_to_keep="best", dry_run=False)`。
- 调用 `predictor.save_space()`。
- 由 `main.py` 在评估完成后显式调用。

### `model0/evaluator.py`

评估模块只负责一个已训练 predictor 的阈值选择、单个 split 评估、CSV 输出和图片输出。

公开 API 只有：

```python
class Evaluator:
    def select_threshold(...) -> _ThresholdSelectionResult: ...
    def evaluate_split(...) -> _SplitEvaluationResult: ...
```

### `model0/main.py`

主流程显式组织训练、阈值选择、split 评估和模型清理。

```python
predictor = run_autogluon(
    train_data=train_data,
    val_sparse_data=val_sparse_data,
    results_dir=results_dir,
    y_name=Y_NAME,
    positive_class=i,
)

evaluator = Evaluator(
    predictor=predictor,
    positive_class=i,
)

threshold_result = evaluator.select_threshold(
    data=val_data,
    y_name=Y_NAME,
    metric=f1_score,
)

autogluon_dir = results_dir / "autogluon"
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
        prediction_csv_path=autogluon_dir / f"{file_stem}_predictions.csv",
        pr_curve_path=autogluon_dir / f"{file_stem}_pr_curve.jpg",
        confusion_matrix_path=autogluon_dir / f"{file_stem}_confusion_matrix.jpg",
        precision_at_k_values=(1, 3, 5, 10),
    )

cleanup_predictor(predictor)
```

## `Evaluator` 详细 API

### 构造函数

```python
class Evaluator:
    def __init__(
        self,
        *,
        predictor: Any,
        positive_class: Hashable,
        background_label: Hashable = "background",
    ) -> None:
        """Store predictor and binary label definitions."""
```

职责：

- 保存已训练 predictor。
- 保存正类标签 `positive_class`。
- 保存背景类标签 `background_label`。
- 用 Pydantic 校验输入。

不放入构造函数的参数：

- `results_dir`：每个输出函数路径由 `main.py` 显式传入。
- `y_name`：每次 `select_threshold()` / `evaluate_split()` 传入。
- `precision_at_k_values`：只在 `evaluate_split()` 需要。

校验模型：

```python
class _EvaluatorConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, strict=True)

    predictor: Any
    positive_class: Hashable
    background_label: Hashable = "background"

    @model_validator(mode="after")
    def _validate_predictor_contract(self) -> Self:
        if not callable(getattr(self.predictor, "predict_proba", None)):
            raise ValueError("predictor must provide a callable predict_proba method.")
        return self
```

校验规则：

- `predictor` 必须有 callable `predict_proba`。
- `positive_class` 必须是 hashable。
- `background_label` 必须是 hashable。

### 公开方法：`select_threshold`

```python
def select_threshold(
    self,
    *,
    data: pd.DataFrame,
    y_name: str,
    metric: Callable[..., float],
) -> _ThresholdSelectionResult:
    """Select a positive-class threshold from one validation-like split."""
```

主流程中传入完整 validation set：

```python
threshold_result = evaluator.select_threshold(
    data=val_data,
    y_name=Y_NAME,
    metric=f1_score,
)
```

输入校验模型：

```python
class _SelectThresholdConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, strict=True)

    data: InstanceOf[pd.DataFrame]
    y_name: str = Field(pattern=r"\S")
    metric: Callable[..., float]

    @model_validator(mode="after")
    def _validate_data_contract(self) -> Self:
        if self.data.empty:
            raise ValueError("data must not be empty.")
        if self.y_name not in self.data.columns:
            raise ValueError(f"data is missing label column: {self.y_name}")
        return self
```

校验规则：

- `data` 必须是 `pd.DataFrame`。
- `data` 不能为空。
- `y_name` 必须是非空字符串。
- `data` 必须包含 `y_name` 列。
- `metric` 必须是 callable。

运行逻辑：

1. 调用 `_predict_proba(data)` 获取概率表。
2. 调用 `_positive_scores(probability_data)` 取正类概率列。
3. 将 `data[y_name]` 转成 bool：

   ```python
   y_true_binary = data[y_name].eq(self.positive_class)
   ```

4. 如果没有正样本，抛出 `ValueError`。没有正样本无法选择有意义的正类阈值。
5. 用 `precision_recall_curve(y_true_binary, positive_scores)` 生成候选阈值。
6. 对每个候选 threshold 生成：

   ```python
   y_pred_binary = positive_scores >= threshold
   ```

7. 调用传入 metric：

   ```python
   metric_value = metric(y_true_binary, y_pred_binary, zero_division=0)
   ```

8. 同时计算该阈值下的：
   - precision
   - recall
   - f1
9. 选择最优 threshold。

平局规则：

1. `metric_value` 更高优先。
2. `precision` 更高优先。
3. `threshold` 更高优先，减少误报。

metric 名称：

- 不要求用户传 `metric_name`。
- 内部从 callable 推断名称：
  - 普通函数：`metric.__name__`
  - `functools.partial`：`metric.func.__name__`
  - 无法推断时使用 `metric.__class__.__name__`

返回值：

```python
class _ThresholdSelectionResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    threshold: float = Field(ge=0, le=1)
    metric_name: str
    metric_value: float
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1: float = Field(ge=0, le=1)
```

虽然该类带 `_`，但 `select_threshold()` 会返回它。含义是：外部可以持有返回值并传给
`evaluate_split()`，但不鼓励依赖它作为长期公共类型。

### 公开方法：`evaluate_split`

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
    """Evaluate one split and save prediction CSV, PR curve, and confusion matrix."""
```

输入校验模型：

```python
class _EvaluateSplitConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, strict=True)

    split_name: str = Field(pattern=r"\S")
    data: InstanceOf[pd.DataFrame]
    y_name: str = Field(pattern=r"\S")
    threshold_result: InstanceOf[_ThresholdSelectionResult]
    prediction_csv_path: Path
    pr_curve_path: Path
    confusion_matrix_path: Path
    precision_at_k_values: tuple[Annotated[int, Field(gt=0)], ...]

    @model_validator(mode="after")
    def _validate_split_contract(self) -> Self:
        if self.data.empty:
            raise ValueError("data must not be empty.")
        if self.y_name not in self.data.columns:
            raise ValueError(f"data is missing label column: {self.y_name}")
        if len(set(self.precision_at_k_values)) != len(self.precision_at_k_values):
            raise ValueError("precision_at_k_values must not contain duplicates.")
        return self
```

校验规则：

- `split_name` 必须是非空字符串。
- `data` 必须是非空 `pd.DataFrame`。
- `y_name` 必须是非空字符串。
- `data` 必须包含 `y_name` 列。
- `threshold_result` 必须是 `_ThresholdSelectionResult`。
- 输出路径必须是 `Path`。
- `precision_at_k_values` 必须是正整数序列。
- `precision_at_k_values` 不能重复。

运行逻辑：

1. 调用 `_predict_proba(data)` 获取概率表。
2. 调用 `_positive_scores(probability_data)` 取正类概率。
3. 构造：

   ```python
   y_true = data[y_name]
   y_true_binary = y_true.eq(self.positive_class)
   y_pred_binary = positive_scores >= threshold_result.threshold
   y_pred = pd.Series(
       np.where(y_pred_binary, self.positive_class, self.background_label),
       index=data.index,
       name="predicted_label",
   )
   ```

4. 构造 prediction table 并保存 CSV。
5. 计算 `average_precision_score(y_true_binary, positive_scores)`。
6. 计算 PR baseline：

   ```python
   pr_baseline = float(y_true_binary.mean())
   ```

7. 计算 `precision@k`：

   - 按正类概率降序排序。
   - `effective_k = min(k, len(data))`。
   - `precision@k = top_k_true_positive_count / effective_k`。
   - 对 k 值 `1, 3, 5, 10` 分别输出。

8. 生成 imbalanced classification report：

   ```python
   classification_report_imbalanced(
       y_true_binary,
       y_pred_binary,
       target_names=[str(self.background_label), str(self.positive_class)],
       zero_division=0,
   )
   ```

9. 写 log：
   - split 名称
   - sample count
   - positive count
   - selected threshold
   - threshold metric name/value
   - AP
   - PR baseline
   - precision@1/3/5/10
   - imbalanced classification report
   - prediction CSV 路径
   - PR 图路径
   - confusion matrix 图路径

10. 调用 `_save_positive_pr_curve(...)`。
11. 调用 `_save_confusion_matrix(...)`。
12. 返回 `_SplitEvaluationResult`。

返回值：

```python
class _SplitEvaluationResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    split_name: str
    sample_count: int = Field(ge=0)
    positive_count: int = Field(ge=0)
    average_precision: float
    pr_baseline: float = Field(ge=0, le=1)
    precision_at_k: dict[int, float]
    prediction_csv_path: Path
    pr_curve_path: Path
    confusion_matrix_path: Path
```

## 私有 helper 设计

只保留复用明显或逻辑较重的私有 helper。功能简单且只调用一次的逻辑直接写进
`select_threshold()` 或 `evaluate_split()`，避免 evaluator 变成过碎的小函数集合。

### `_predict_proba`

```python
def _predict_proba(self, data: pd.DataFrame) -> pd.DataFrame:
    """Return predictor probabilities as a DataFrame."""
```

职责：

- 调用 `self.predictor.predict_proba(data, as_multiclass=True)`。
- 如果结果不是 `pd.DataFrame`，转换成 `pd.DataFrame`，并保留 `data.index`。
- 返回概率表。

### `_positive_scores`

```python
def _positive_scores(self, probability_data: pd.DataFrame) -> pd.Series:
    """Return the probability column for the positive class."""
```

职责：

- 检查 `self.positive_class` 是否存在于 `probability_data.columns`。
- 如果不存在，抛出 `ValueError`。
- 返回正类概率列。

### `_save_positive_pr_curve`

```python
def _save_positive_pr_curve(
    self,
    *,
    y_true_binary: pd.Series,
    positive_scores: pd.Series,
    threshold_result: _ThresholdSelectionResult,
    output_path: Path,
    split_name: str,
) -> None:
    """Save a positive-class-only precision-recall curve."""
```

图形规则：

- 只画正类 PR 曲线。
- 使用 `average_precision_score` 计算 AP 并显示。
- 画 PR baseline 横线。
- 标出 `threshold_result.threshold` 对应的 precision/recall 点。
- x 轴为 Recall，范围 0 到 1。
- y 轴为 Precision，范围 0 到 1。
- 使用 `axis.set_aspect("equal", adjustable="box")` 保证绘图区正方形。
- 保存为 `output_path`。

### `_save_confusion_matrix`

```python
def _save_confusion_matrix(
    self,
    *,
    y_true_binary: pd.Series,
    y_pred_binary: pd.Series,
    output_path: Path,
    split_name: str,
) -> None:
    """Save a binary confusion matrix image."""
```

图形规则：

- 使用 sklearn `confusion_matrix` 或 `ConfusionMatrixDisplay`。
- display labels 为 `[background_label, positive_class]`。
- 保存为 `output_path`。
- 不把矩阵数字写入 log。

## prediction CSV

每个 split 输出一个 CSV：

```text
train_predictions.csv
validation_sparse_predictions.csv
validation_predictions.csv
test_sparse_predictions.csv
test_predictions.csv
```

列：

```text
label
predicted_label
positive_probability
background_probability
prediction_threshold
is_true_positive
is_false_positive
is_false_negative
is_true_negative
```

说明：

- `label` 来自 `data[y_name]`。
- `predicted_label` 根据 full-validation 选出的统一 threshold 生成。
- `positive_probability` 来自 positive class 概率列。
- `background_probability` 如果概率表包含 background label 列，则填入；否则填入 `pd.NA`。
- 4 个布尔列均基于正类视角。

## 输出图片

每个 split 输出：

```text
*_pr_curve.jpg
*_confusion_matrix.jpg
```

PR 图只显示正类曲线，不再绘制 background PR 曲线。

## 日志内容

`evaluate_split()` 会沿用模块 logger，类似当前 `models.py` 的 logging 风格。

每个 split 记录：

```text
=== <split_name> Evaluation ===
Selected threshold: ...
Threshold metric: ...
Samples: ...
Positive samples: ...
Average precision: ...
PR baseline: ...
precision@1: ...
precision@3: ...
precision@5: ...
precision@10: ...
<classification_report_imbalanced output>
Saved predictions to ...
Saved PR curve to ...
Saved confusion matrix to ...
```

混淆矩阵数字本身不写入 log。

## imbalanced-learn 依赖

实现将导入：

```python
from imblearn.metrics import classification_report_imbalanced
```

当前 `mapping` conda 环境尚未安装 `imblearn`。用户会手动安装 `imbalanced-learn`。
本次设计不要求自动修改环境或提供 fallback。

## 测试计划

新增测试文件：

```text
tests/test_model0_evaluator.py
```

### 测试基础设施

测试中使用一个 fake predictor：

```python
class FakePredictor:
    def __init__(self, probability_data: pd.DataFrame) -> None: ...
    def predict_proba(self, data: pd.DataFrame, *, as_multiclass: bool) -> pd.DataFrame: ...
```

fake predictor 要验证：

- `as_multiclass is True`
- 返回值 index 与输入数据 index 对齐

### 构造函数校验测试

1. `test_evaluator_accepts_predictor_with_predict_proba`
   - 构造合法 fake predictor。
   - `Evaluator(...)` 成功。

2. `test_evaluator_rejects_predictor_without_predict_proba`
   - 传入没有 `predict_proba` 的对象。
   - 期望 Pydantic `ValidationError`。

3. `test_evaluator_rejects_unhashable_positive_class`
   - 传入 list 作为 `positive_class`。
   - 期望 Pydantic `ValidationError`。

### `select_threshold()` 校验测试

4. `test_select_threshold_rejects_non_dataframe_data`
   - `data` 传 dict。
   - 期望 `ValidationError`。

5. `test_select_threshold_rejects_empty_data`
   - 空 DataFrame。
   - 期望 `ValidationError`。

6. `test_select_threshold_rejects_missing_label_column`
   - DataFrame 不含 `y_name`。
   - 期望 `ValidationError`。

7. `test_select_threshold_rejects_non_callable_metric`
   - `metric="f1"`。
   - 期望 `ValidationError`。

8. `test_select_threshold_rejects_data_without_positive_labels`
   - 标签全是 background。
   - 期望 `ValueError`。

9. `test_select_threshold_rejects_missing_positive_probability_column`
   - 概率表没有 positive class 列。
   - 期望 `ValueError`。

### `select_threshold()` 行为测试

10. `test_select_threshold_uses_metric_callable`
    - 传入自定义 metric，记录调用参数。
    - 确认 metric 收到 bool `y_true` 和 bool `y_pred`。
    - 确认传入 `zero_division=0`。

11. `test_select_threshold_selects_best_f1_threshold`
    - 构造固定概率和标签。
    - 使用 `sklearn.metrics.f1_score`。
    - 断言返回 threshold、precision、recall、f1 符合预期。

12. `test_select_threshold_tie_breaks_by_precision_then_threshold`
    - 构造多个 threshold metric_value 相同的场景。
    - 验证先选 precision 更高者。
    - 若 precision 仍相同，选 threshold 更高者。

### `evaluate_split()` 校验测试

13. `test_evaluate_split_rejects_empty_data`
    - 空 DataFrame。
    - 期望 `ValidationError`。

14. `test_evaluate_split_rejects_missing_label_column`
    - 缺少 `y_name`。
    - 期望 `ValidationError`。

15. `test_evaluate_split_rejects_invalid_threshold_result`
    - `threshold_result` 传 dict 或错误对象。
    - 期望 `ValidationError`。

16. `test_evaluate_split_rejects_non_positive_k`
    - `precision_at_k_values=(0, 1)`。
    - 期望 `ValidationError`。

17. `test_evaluate_split_rejects_duplicate_k_values`
    - `precision_at_k_values=(1, 1)`。
    - 期望 `ValidationError`。

### `evaluate_split()` 输出测试

18. `test_evaluate_split_saves_prediction_csv`
    - 运行 `evaluate_split()`。
    - 读取 prediction CSV。
    - 验证列集合：
      - `label`
      - `predicted_label`
      - `positive_probability`
      - `background_probability`
      - `prediction_threshold`
      - `is_true_positive`
      - `is_false_positive`
      - `is_false_negative`
      - `is_true_negative`

19. `test_evaluate_split_uses_selected_threshold_for_predictions`
    - threshold 设置为固定值。
    - 验证 `predicted_label` 与正类概率比较结果一致。

20. `test_evaluate_split_marks_binary_outcomes`
    - 构造 TP、FP、FN、TN 都出现的样本。
    - 验证 4 个布尔列正确。

21. `test_evaluate_split_writes_positive_and_background_probabilities`
    - 概率表包含 background 和 positive 两列。
    - 验证 CSV 中两列概率正确。

22. `test_evaluate_split_allows_missing_background_probability_column`
    - 概率表只有 positive 列。
    - 验证 `background_probability` 为 missing 值或列存在但为空。

23. `test_evaluate_split_saves_pr_curve_and_confusion_matrix`
    - 运行后检查 PR 曲线图片和混淆矩阵图片存在。

24. `test_evaluate_split_returns_result_paths_and_metrics`
    - 验证 `_SplitEvaluationResult` 中路径、sample_count、positive_count、AP、baseline、precision@k。

25. `test_evaluate_split_logs_imbalanced_report_and_metrics`
    - 使用 `caplog`。
    - 验证 log 包含 AP、PR baseline、precision@1/3/5/10、
      `classification_report_imbalanced` 的核心表头。

### precision@k 测试

26. `test_evaluate_split_precision_at_k_uses_probability_ranking`
    - 构造概率排序与原始 index 不一致的样本。
    - 验证 precision@1、@3、@5、@10 按概率降序计算。

27. `test_evaluate_split_precision_at_k_clamps_k_to_sample_count`
    - 样本数小于 10。
    - 验证 `effective_k = min(k, sample_count)`，不因为 k 大于样本数而报错。

### main/models 集成测试调整

除新增 `tests/test_model0_evaluator.py` 外，还需要更新现有测试：

1. `tests/test_autogluon_models.py`
   - 断言 `run_autogluon()` 不再接收 `test_sparse_data` / `test_data`。
   - 断言 `run_autogluon()` 返回 predictor。
   - 断言 `run_autogluon()` 不调用 `predict()` / `predict_proba()`。
   - 断言 `cleanup_predictor()` 调用 `delete_models()` 和 `save_space()`。
   - 保留 `Validation Sparse` 作为 tuning data 的断言。

2. `tests/test_model0_main.py`
   - fake `models.run_autogluon` 返回 fake predictor。
   - fake `evaluator.Evaluator` 记录：
     - 是否用完整 `val_data` 调用 `select_threshold()`。
     - 是否对 5 个 split 调用 `evaluate_split()`。
     - `precision_at_k_values == (1, 3, 5, 10)`。
   - 断言 `cleanup_predictor()` 在评估之后调用。

## 验证命令

实现后必须在仓库要求的 conda 环境中运行：

```bash
conda run -n mapping python -m pytest tests/test_model0_evaluator.py
conda run -n mapping python -m pytest tests/test_autogluon_models.py tests/test_model0_main.py
conda run -n mapping python -m mypy model0/evaluator.py model0/models.py model0/main.py
conda run -n mapping python -m ruff check model0/evaluator.py model0/models.py model0/main.py tests/test_model0_evaluator.py tests/test_autogluon_models.py tests/test_model0_main.py
conda run -n mapping python -m py_compile model0/evaluator.py model0/models.py model0/main.py
```

如果 `imbalanced-learn` 尚未安装，相关测试会因 `ModuleNotFoundError: No module named 'imblearn'`
失败。用户已说明会手动安装该依赖。

## 开放问题

当前没有遗留开放问题。已确认的关键决策包括：

- 使用完整 validation 选择阈值。
- 默认用 `f1_score`，但 `select_threshold()` 接收 metric callable。
- 每个 split 都应用同一个 selected threshold。
- prediction CSV 不包含坐标和 metadata。
- 混淆矩阵只保存图片，不写矩阵数字到 log。
- PR 图只画正类，且绘图区为正方形。
- 不提供 `evaluate_all()`。
