# Model0 Evaluator 设计说明

## 1. 目标

`model0/evaluator.py` 负责对已经训练完成的二分类 predictor 做统一 decision threshold
下的 split 评估。训练逻辑仍由 `model0/models.py` 负责，实验编排由 `model0/main.py`
负责。

核心目标：

- 让 `run_autogluon()` 只负责训练并返回 predictor。
- 由 `model0/main.py` 使用完整 validation set 通过 AutoGluon 校准 decision threshold。
- 对 `train`、`val`、`test_full` 三个 split 应用同一个 decision threshold。
- 每个 split 输出逐样本 prediction CSV、正类 PR 曲线图和混淆矩阵图。
- split 级指标写入日志；跨 seed 核心指标由 `model0/main.py` 汇总到
  `results/<taxon>/metrics_summary.csv`。
- 使用 `imblearn.metrics.classification_report_imbalanced` 输出不平衡分类报告。
- 使用 Pydantic v2 校验 evaluator 的构造参数和公开方法输入。

## 2. 模块职责

### 2.1 `model0/evaluator.py`

`model0/evaluator.py` 只负责评估一个已训练 predictor：

- 校验 predictor 和评估输入。
- 从 predictor 获取 multiclass probability table。
- 对单个 split 生成预测标签、逐样本结果、评估指标和图像输出。
- 写入 split 级日志。

`model0/evaluator.py` 不负责：

- 训练 AutoGluon 模型。
- 读取或切分数据集。
- 管理 predictor 生命周期或清理模型文件。
- 聚合多个 seed 或 split 为 summary CSV；跨 seed 汇总由 `model0/main.py` 负责。
- 保存经纬度、family、genus、species、datasetKey 等 metadata 到 prediction CSV。

### 2.2 `model0/models.py`

`model0/models.py` 负责 AutoGluon 训练：

- `run_autogluon()` 使用训练集训练模型，并通过训练集中的 `_spatial_fold` 列传给
  AutoGluon `groups` 做空间分组 bagging。
- validation set 不再传给 AutoGluon 作为 `tuning_data`；它只用于后续 decision
  threshold 校准和 validation split 评估。
- AutoGluon 模型 artifacts 写入调用方传入的 `results_dir / "autogluon"`；repeated
  holdout 中 `results_dir` 是 `results/<taxon>/seed_<seed>/`。
- `cleanup_predictor()` 已移除；predictor 生命周期清理由调用方显式管理。

### 2.3 `model0/main.py`

`model0/main.py` 显式编排完整实验流程：

1. 加载目标 taxon。
2. 使用 `RANDOM_STATES = (1, 10, 100)` 作为默认 repeated spatial holdout seed 配置；每个
   seed 是一次完整 pipeline repeat。
3. 对每个 seed 调用 `load_dataset(random_state=seed)` 得到包含 `train`、`val`
   和 `test.test_full` 的 split 映射。
4. 调用 `run_autogluon(random_state=seed)` 训练 predictor；主流程当前传入的
   `TIME_LIMIT` 为 86400 秒，并把 `group="_spatial_fold"` 和 `num_bag_folds=5`
   传给 AutoGluon 训练。
5. 使用该 seed 的完整 validation set 调用 AutoGluon
   `predictor.calibrate_decision_threshold(data=val_data, metric="f1", subsample_size=None, verbose=False)`，
   并将返回值转换为 `float`。显式设置 `subsample_size=None`，避免 AutoGluon 在阈值
   校准中对子样本执行内部随机抽样。
6. 将该 seed 的同一个 `decision_threshold` 传给 `evaluate_split()` 评估
   `train`、`val` 和 `test` 映射中的 `test_full` split。
7. 将 evaluator 输出写入 `results/<taxon>/seed_<seed>/`。
8. split 评估成功后调用 `predictor.save_space()`；清理失败会向外抛出，直接调用
   `main()` 时由入口层记录异常并继续执行保活脚本。
9. 单个 `taxon + seed` 失败时记录异常和 failed seed，并继续下一个 seed。
10. 一个 taxon 的所有 seed 结束后写入 `results/<taxon>/metrics_summary.csv`。
11. 训练配置日志会在同一段配置输出中分别记录空间网格、缓冲区、训练 fold 数和
   `Negative_ratio`。
12. `main()` 会捕获 `pipeline()` 的未预期异常并记录日志，之后仍调用 `run.sh` 保活脚本。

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

### 3.2 `evaluate_split()`

```python
def evaluate_split(
    self,
    *,
    split_name: str,
    data: pd.DataFrame,
    y_name: str,
    decision_threshold: float,
    prediction_csv_path: Path,
    pr_curve_path: Path,
    confusion_matrix_path: Path,
    precision_at_k_values: Sequence[int],
) -> _SplitEvaluationResult:
    ...
```

用途：

- 使用外部传入的统一 decision threshold 评估单个 split。
- 保存逐样本 prediction CSV。
- 保存正类 PR 曲线图。
- 保存二分类混淆矩阵图。
- 将 split 级指标写入 logger。

输入要求：

- `split_name` 必须是非空字符串。
- `data` 必须是非空 `pandas.DataFrame`。
- `data` 必须包含标签列 `y_name`。
- `decision_threshold` 必须是严格的 `float`，范围为 `[0.0, 1.0]`。
- 三个输出路径必须是 `Path`。
- `precision_at_k_values` 必须是正整数序列，且不能包含重复值。

预测规则：

- `positive_probability > decision_threshold` 时预测为正类。
- 该规则与 AutoGluon decision threshold 语义保持一致。

返回值：

`evaluate_split()` 返回私有结果对象 `_SplitEvaluationResult`。主要字段：

- `split_name`
- `sample_count`
- `positive_count`
- `average_precision`
- `precision`
- `recall`
- `f1`
- `pr_baseline`
- `precision_at_k`
- `prediction_csv_path`
- `pr_curve_path`
- `confusion_matrix_path`

其中 `precision`、`recall` 和 `f1` 是基于 decision threshold 后二分类预测计算的指标；
`average_precision` 仍基于正类概率排序计算。

## 4. Repeated Spatial Holdout 汇总

`model0/main.py` 为每个 taxon 写一个跨 seed 汇总文件：

```text
results/<taxon>/metrics_summary.csv
```

CSV 采用 wide format，每个 taxon 一行。metadata 列为：

```text
taxon
n_success
n_failed
failed_seeds
```

指标列覆盖 `train`、`val`、`test_full` 三个 split，以及 `f1`、`precision`、
`recall`、`average_precision` 四个核心指标，列名为：

```text
<split>_<metric>_mean
<split>_<metric>_std
```

标准差使用 pandas sample std 语义（`ddof=1`）；只有一个 seed 成功时，std 列保持为空
/NaN，不强制写 0。若一个 taxon 的所有 seed 都失败，仍写一行 summary，成功数为 0，
failed seed 写入 `failed_seeds`，指标为空。

## 5. Prediction CSV 契约

每个 split 输出一个 prediction CSV。主流程默认文件名：

```text
train_predictions.csv
val_predictions.csv
test_full_predictions.csv
```

CSV 列固定为：

```text
label
predicted_label
positive_probability
background_probability
decision_threshold
TP
FP
FN
TN
```

说明：

- `label` 来自 `data[y_name]`。
- `predicted_label` 根据统一 decision threshold 生成。
- `positive_probability` 来自正类概率列。
- `background_probability` 只在 probability table 包含背景类列时填入，否则为空。
- `decision_threshold` 记录本次 split 使用的统一阈值。
- 四个布尔列均基于正类视角。

## 6. 图片输出

每个 split 输出两张图片：

```text
*_pr_curve.jpg
*_confusion_matrix.jpg
```

PR 曲线规则：

- 只绘制正类 PR 曲线。
- 显示 average precision。
- 显示 PR baseline。
- 标出当前 split 在统一 decision threshold 下的 precision/recall 点。

混淆矩阵规则：

- 使用背景类和正类两个标签。
- 只保存图片，不把矩阵数字写入日志。

## 7. 日志内容

`evaluate_split()` 会写入 split 级日志，包括：

- split 名称。
- 样本数和正样本数。
- decision threshold。
- average precision。
- precision、recall、f1。
- PR baseline。
- precision@k。
- `classification_report_imbalanced` 输出。
- prediction CSV、PR 图和 confusion matrix 图路径。

## 8. 主流程调用示例

```python
from evaluator import Evaluator
from models import run_autogluon

for seed in RANDOM_STATES:
    results_dir = taxon_results_dir / f"seed_{seed}"
    dataset_bundle = load_dataset(
        target_taxon=target_taxon,
        random_state=seed,
    )
    train_data = dataset_bundle["train"]
    val_data = dataset_bundle["val"]
    test_datasets = dataset_bundle["test"]

    predictor = run_autogluon(
        train_data=train_data,
        results_dir=results_dir,
        y_name=Y_NAME,
        group=TRAIN_GROUP_COL,
        positive_class=target_taxon,
        num_bag_folds=TRAIN_FOLD_COUNT,
        random_state=seed,
    )

    evaluator = Evaluator(
        predictor=predictor,
        positive_class=target_taxon,
    )

    decision_threshold = float(
        predictor.calibrate_decision_threshold(
            data=val_data,
            metric="f1",
            subsample_size=None,
            verbose=False,
        )
    )

    evaluation_datasets = {
        "train": train_data,
        "val": val_data,
        **test_datasets,
    }

    for split_name, split_data in evaluation_datasets.items():
        result = evaluator.evaluate_split(
            split_name=split_name,
            data=split_data,
            y_name=Y_NAME,
            decision_threshold=decision_threshold,
            prediction_csv_path=results_dir / f"{split_name}_predictions.csv",
            pr_curve_path=results_dir / f"{split_name}_pr_curve.jpg",
            confusion_matrix_path=results_dir / f"{split_name}_confusion_matrix.jpg",
            precision_at_k_values=(1, 3, 5),
        )

    predictor.save_space()
```

## 9. 测试覆盖范围

主要测试文件：

- `tests/test_model0_evaluator.py`
- `tests/test_autogluon_models.py`
- `tests/test_model0_main.py`

`tests/test_model0_evaluator.py` 覆盖：

- `Evaluator` 构造参数校验。
- `evaluate_split()` 输入校验。
- `decision_threshold` 必须是严格 `float` 且位于 `[0.0, 1.0]`。
- prediction CSV 列和预测标签。
- TP、FP、FN、TN 布尔列。
- 正类和背景类概率输出。
- 缺少背景概率列时的 CSV 行为。
- PR 曲线图和混淆矩阵图保存。
- PR 曲线阈值标记使用统一 decision threshold 下的实际 split prediction。
- 返回结果中的路径、average precision，以及阈值后二分类 `precision`、`recall`、`f1`。
- 日志中的不平衡分类报告和指标。
- precision@k 的概率排序和 k 值截断。

`tests/test_autogluon_models.py` 覆盖：

- `run_autogluon()` 转发 `positive_class`。
- `run_autogluon()` 只训练并返回 predictor。
- `run_autogluon()` 将 `_spatial_fold` 作为 AutoGluon `groups`，并设置
  `tuning_data=None`、`num_bag_folds=5`、`use_bag_holdout=False`。
- `run_autogluon()` 接收 `random_state`，并转发到 AutoGluon learner 和 bagging ensemble 配置。
- `run_autogluon()` 不再调用 `predict()` 或 `predict_proba()`。
- `run_autogluon()` 不再接收旧的评估 split 参数。
- 训练集缺少 `_spatial_fold` 时在 fit 前报错。

`tests/test_model0_main.py` 覆盖：

- 主流程只把训练所需数据传给 `run_autogluon()`。
- 主流程按 `RANDOM_STATES` 对每个 seed 分别调用数据加载和 AutoGluon 训练。
- 主流程创建 `seed_<seed>` 输出目录，且 seed 目录不补零。
- 主流程把空间 split 常量传给 `load_dataset()`，并把 `_spatial_fold`/fold 数传给
  `run_autogluon()`。
- 单个 `taxon + seed` 失败时，主流程记录异常、写入 failed seed，并继续后续 seed。
- 主流程写入 wide format 的 `metrics_summary.csv`，包含 `f1`、`precision`、`recall`、
  `average_precision` 的 mean/std。
- 所有 seed 失败时仍写入一行空指标 summary。
- 主流程使用完整 validation set 调用 AutoGluon `calibrate_decision_threshold()`，并传入
  `metric="f1"`、`subsample_size=None` 和 `verbose=False`。
- 主流程把校准结果转换为 `float`，并对三个 split 调用 `evaluate_split()`。
- 三个 split 的输出路径命名。
- 当前主流程传入 `precision_at_k_values == (1, 3, 5)`。
- `predictor.save_space()` 在单个 seed 全部评估成功之后调用。
- `predictor.save_space()` 清理失败时，`pipeline()` 会向外抛出异常。
- `main()` 捕获 `pipeline()` 异常后仍调用 `run.sh`。

## 10. 验证命令

相关验证应在项目 Conda 环境中运行：

```bash
conda run -n mapping python -m pytest tests/test_model0_evaluator.py
conda run -n mapping python -m pytest tests/test_autogluon_models.py tests/test_model0_main.py tests/test_data_loader.py
conda run -n mapping python -m mypy model0/evaluator.py model0/models.py model0/main.py model0/data_loader.py
conda run -n mapping python -m ruff check model0/evaluator.py model0/models.py model0/main.py model0/data_loader.py tests/test_model0_evaluator.py tests/test_autogluon_models.py tests/test_model0_main.py tests/test_data_loader.py
conda run -n mapping python -m py_compile model0/evaluator.py model0/models.py model0/main.py model0/data_loader.py
```

## 11. 注意事项

- 完整 validation set 只用于 decision threshold 校准和 validation split 评估，不再作为
  AutoGluon tuning data。
- AutoGluon 训练随机种子通过 `RANDOM_STATES` 循环中的
  `run_autogluon(random_state=seed)` 显式传入；当前仅做轻量控制，不展开 preset 内部各
  base model 的 hyperparameters。
- `RANDOM_STATES = (1, 10, 100)` 是默认配置；调整 tuple 中的 seed 会执行完整 pipeline repeat，
  结果表示 repeated spatial holdout 的完整流程波动。
- 主流程使用 10 km 投影空间网格、1 km split buffer 和 5 个训练空间 fold；结果目录名不带
  grid step 后缀。
- 所有 split 使用同一个 decision threshold。
- `load_dataset()` 先做空间划分，再直接使用初始训练侧继续划分 Train/Validation，并且只在
  Train split 中保留 `_spatial_fold`。
- `Evaluator` 不管理 predictor 生命周期；评估完成后由主流程直接调用
  `predictor.save_space()`。
- 单个 `taxon + seed` 在训练、阈值校准或 split 评估阶段失败时会跳过该 seed；
  `save_space()` 清理失败会向外抛出，并由 `main()` 入口层记录。
- 直接执行 `model0/main.py` 时，`main()` 捕获 `pipeline()` 未预期异常后继续调用保活脚本。
- prediction CSV 不包含坐标和 taxon metadata。
- `imbalanced-learn` 是运行 evaluator 所需依赖；本模块直接导入
  `classification_report_imbalanced`。
- `evaluate_split()` 返回的 `_SplitEvaluationResult` 是私有类型；外部代码可以读取结果，
  但不应把它当作长期稳定的公共类型。
