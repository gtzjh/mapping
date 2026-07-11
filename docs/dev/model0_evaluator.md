# Model0 Evaluator 设计说明

## 1. 目标

`model0/evaluator.py` 负责对已经训练完成的二分类 predictor 在统一 decision threshold 下
评估单个 split。训练逻辑仍由 `model0/models.py` 负责，实验编排、真实 taxon 恢复和跨
seed 指标汇总由 `model0/main.py` 负责。

核心目标：

- 让 `run_autogluon()` 只负责训练并返回 predictor。
- 由 `model0/main.py` 使用完整 validation set 通过 AutoGluon 校准 decision threshold。
- 对 `train`、`val` 和 `test` 映射中的所有非空 split 应用同一个 threshold。
- 每个被评估的 split 输出逐样本 prediction CSV 和正类 PR 曲线图。
- 仅对非空测试 split 输出按真实非目标 taxon 分组的混淆 CSV；train 和 validation 不输出。
- split 级指标写入日志；跨 seed 核心指标由 `model0/main.py` 汇总到
  `results/<lifeform>/<taxon>/metrics_summary.csv`。
- 使用 `imblearn.metrics.classification_report_imbalanced` 输出不平衡分类报告。
- 使用普通 Python 判断直接校验 evaluator 的构造参数和公开方法输入。

本流程不生成跨 seed、跨目标 taxon 或 lifeform 的 taxon 混淆汇总。

## 2. 模块职责

### 2.1 `model0/evaluator.py`

`model0/evaluator.py` 只负责评估一个已训练 predictor：

- 校验 predictor 和评估输入。
- 从 predictor 获取 multiclass probability table。
- 对单个 split 生成预测标签、逐样本结果、评估指标和 PR 曲线。
- 在调用方同时提供真实 taxon 和输出路径时，生成 taxon 混淆表。
- 写入 split 级日志。

`model0/evaluator.py` 不负责：

- 训练 AutoGluon 模型。
- 读取或切分数据集，也不负责从原始数据恢复 taxon。
- 管理 predictor 生命周期或清理模型文件。
- 聚合多个 seed、split、目标 taxon 或 lifeform 的 taxon 混淆表。
- 保存经纬度、family、genus、species、datasetKey 等 metadata 到 prediction CSV。

### 2.2 `model0/models.py`

`model0/models.py` 负责 AutoGluon 训练：

- `run_autogluon()` 使用训练集训练模型，并通过训练集中的 `_spatial_fold` 列传给
  AutoGluon `groups` 做空间分组 bagging。
- validation set 不传给 AutoGluon 作为 `tuning_data`；它只用于后续 decision threshold
  校准和 validation split 评估。
- AutoGluon artifacts 写入调用方传入的 `results_dir / "autogluon"`；repeated holdout 中
  `results_dir` 是 `results/<lifeform>/<taxon>/seed_<seed>/`。
- predictor 生命周期清理由调用方显式管理。

### 2.3 `model0/main.py`

`model0/main.py` 显式编排完整实验流程：

1. 按 lifeform 加载目标 taxon，并为该组清洗一次共享数据。
2. 对每个目标 taxon 和 `RANDOM_STATES` 中的每个 seed 执行完整 pipeline repeat。
3. 调用 `load_dataset(random_state=seed)` 得到 `train`、`val` 和 `test` split 映射。
4. 调用 `run_autogluon(random_state=seed)` 训练 predictor。
5. 使用完整 validation set 调用
   `predictor.calibrate_decision_threshold(data=val_data, metric="f1", subsample_size=None, verbose=False)`，
   并将返回值转换为 `float`。
6. 使用同一个 threshold 评估 `train`、`val` 和所有非空测试 split。
7. 对每个非空测试 split，按其保留的原始索引从共享清洗数据恢复真实 taxon，并生成
   `<split_name>_confusion.csv`；train 和 validation 不读取或传入真实 taxon。
8. 将该 seed 的 evaluator 输出写入
   `results/<lifeform>/<taxon>/seed_<seed>/`。
9. 全部 split 评估成功后调用 `predictor.save_space()`。
10. 单个 `taxon + seed` 失败时记录异常和 failed seed，并继续下一个 seed。
11. 一个 taxon 的所有 seed 结束后写入 `metrics_summary.csv`。
12. `main()` 捕获 `pipeline()` 的未预期异常并记录日志，之后仍调用 `run.sh` 保活脚本。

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

- `predictor` 必须提供 callable `predict_proba` 方法。
- `positive_class` 是目标 taxon 的正类标签，必须 hashable。
- `background_label` 默认是 `"background"`，必须 hashable。

### 3.2 `evaluate()`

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

用途：

- 使用外部传入的统一 decision threshold 评估单个 split。
- 保存逐样本 prediction CSV 和正类 PR 曲线图。
- 同时提供 `true_taxon` 和 `confusion_table_path` 时保存测试集 taxon 混淆表。
- 将 split 级指标写入 logger。

输入要求：

- `split_name` 和 `y_name` 必须是包含非空白字符的字符串。
- `data` 必须是包含 `y_name` 标签列的非空 `pandas.DataFrame`。
- `decision_threshold` 必须是严格的 `float`，范围为 `[0.0, 1.0]`。
- `prediction_csv_path` 和 `pr_curve_path` 必须是 `pathlib.Path`。
- `true_taxon` 与 `confusion_table_path` 成对可选：要么同时省略，要么同时提供。
- 提供时，`true_taxon` 必须是 `pandas.Series`，`confusion_table_path` 必须是
  `pathlib.Path`。
- `true_taxon.index` 必须与 `data.index` 完全相同且顺序一致；evaluator 不自动重排。

类型不符合要求时抛出 `TypeError`；值为空、越界、索引错位、参数未成对提供或 predictor
输出缺少正类概率列时抛出 `ValueError`。这些校验不依赖 Pydantic。

预测规则为 `positive_probability > decision_threshold` 时预测正类；等于 threshold 时预测
`background_label`，与 AutoGluon 的 threshold 语义一致。

返回字典固定包含：

```text
split_name
sample_count
positive_count
average_precision
precision
recall
f1
pr_baseline
prediction_csv_path
pr_curve_path
confusion_table_path
```

未生成 taxon 混淆表时 `confusion_table_path` 为 `None`，生成时为调用方传入的 `Path`。
`precision`、`recall` 和 `f1` 基于 threshold 后的二分类预测；`average_precision` 基于正类
概率排序。

## 4. 测试集 Taxon 混淆表契约

当前模型是 one-vs-background 分类器。对目标分类器 A，真实 taxon 为 B、但二分类预测为
A 的测试样本计为一次 `B -> A` 混淆。A 被自身分类器预测为 `background` 时，无法从该
分类器判断其被混成哪个具体 taxon，因此不进入本表。

每个实际非目标 taxon 的统计值为：

```text
confusion_rate = confused_count / evaluated_count
```

`evaluated_count` 是该 taxon 在当前测试 split 中的样本数，`confused_count` 是其中被预测为
目标 taxon 的样本数。每个非空测试 split 默认输出：

```text
results/<lifeform>/<taxon>/seed_<seed>/<split_name>_confusion.csv
```

CSV 列和顺序固定为：

```text
split_name
actual_taxon
predicted_taxon
evaluated_count
confused_count
confusion_rate
```

- `predicted_taxon` 恒为当前 evaluator 的 `positive_class`。
- `actual_taxon` 包含当前测试 split 实际出现的所有非目标 taxon，不限于配置中的其他目标
  taxa；目标 taxon 自身不进入表中。
- 缺失的真实 taxon 使用 `dropna=False` 保留为一个分组；写入 CSV 后表现为空
  `actual_taxon`，样本不会静默丢失。
- 表按 `confusion_rate`、`confused_count` 依次降序排列；完全相同的排序键使用稳定排序，
  保留各 taxon 在输入中首次出现的顺序。
- `confused_count == 0` 的 taxon 仍保留，从而区分“已评估但没有混淆”和“没有测试样本”。
- 若测试 split 中没有任何非目标 taxon，仍写出包含上述六列固定表头、零行数据的 CSV。
- 空测试 split 由主流程跳过，不调用 evaluator，也不生成任何该 split 的输出。
- 每个表只统计当前目标 taxon、当前 seed、当前测试 split；不做跨 split、seed、目标 taxon
  或 lifeform 聚合。

### 4.1 真实 taxon 恢复与防泄漏

测试集二分类标签只区分目标 taxon 和 `background`，因此主流程必须利用 split 保留的原始
索引从共享清洗数据恢复真实 taxon：

```python
true_taxon = cleaned_dataset.loc[split_data.index, TARGET_LEVEL]
```

该 `.loc` 查找同时保留测试 split 的索引和值顺序，随后由 evaluator 再做严格索引校验。
`true_taxon` 只参与评估后的分组统计，不会成为 `data` 的列，也绝不传入
`predictor.predict_proba()`，避免 taxonomy 泄漏到模型输入。

## 5. Prediction CSV 契约

每个被评估的 split 默认输出：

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

- `label` 来自 `data[y_name]`。
- `predicted_label` 根据统一 decision threshold 生成。
- `positive_probability` 来自正类概率列。
- `background_probability` 只在 probability table 包含背景类列时填入，否则为空。
- `decision_threshold` 记录本次 split 使用的统一阈值。
- 四个布尔列均基于正类视角。

## 6. PR 曲线输出

每个被评估的 split 输出一张 `<split_name>_pr_curve.jpg`：

- 只绘制正类 PR 曲线。
- 显示 average precision 和 PR baseline。
- 标出当前 split 在统一 decision threshold 下的 precision/recall 点。

## 7. 日志内容

`evaluate()` 通过一条多行 INFO 记录写入：

- split 名称、样本数、正样本数和 decision threshold。
- average precision、precision、recall、f1 和 PR baseline。
- `classification_report_imbalanced` 输出。
- prediction CSV 和 PR 曲线路径。
- 仅在实际生成 taxon 混淆表时记录其 CSV 路径。

主流程还会记录阈值、训练与空间划分配置、空测试 split 的跳过 warning，以及单个 seed
失败时的 exception。taxon 混淆表中的逐 taxon 数字不写入日志。

## 8. 主流程调用示例

```python
from evaluator import Evaluator
from models import run_autogluon

for seed in RANDOM_STATES:
    results_dir = taxon_results_dir / f"seed_{seed}"
    dataset_bundle = load_dataset(
        dataset=cleaned_dataset,
        target_level=TARGET_LEVEL,
        target_taxon=target_taxon,
        train_fold_count=TRAIN_FOLD_COUNT,
        train_group_col=TRAIN_GROUP_COL,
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
    evaluator = Evaluator(predictor=predictor, positive_class=target_taxon)
    decision_threshold = float(
        predictor.calibrate_decision_threshold(
            data=val_data,
            metric="f1",
            subsample_size=None,
            verbose=False,
        )
    )

    evaluation_datasets = {"train": train_data, "val": val_data, **test_datasets}
    for split_name, split_data in evaluation_datasets.items():
        if split_name not in {"train", "val"} and split_data.empty:
            continue

        evaluation_kwargs = {
            "split_name": split_name,
            "data": split_data,
            "y_name": Y_NAME,
            "decision_threshold": decision_threshold,
            "prediction_csv_path": results_dir
            / f"{split_name}_predictions.csv",
            "pr_curve_path": results_dir / f"{split_name}_pr_curve.jpg",
        }
        if split_name not in {"train", "val"}:
            evaluation_kwargs.update(
                true_taxon=cleaned_dataset.loc[split_data.index, TARGET_LEVEL],
                confusion_table_path=results_dir
                / f"{split_name}_confusion.csv",
            )

        result = evaluator.evaluate(**evaluation_kwargs)

    predictor.save_space()
```

## 9. Repeated Spatial Holdout 指标汇总

`model0/main.py` 为每个 taxon 写：

```text
results/<lifeform>/<taxon>/metrics_summary.csv
```

CSV 采用 wide format，每个 taxon 一行。metadata 列为 `taxon`、`n_success`、`n_failed`、
`failed_seeds`。每个成功评估的 split 汇总 `f1`、`precision`、`recall`、
`average_precision` 的 mean/std；标准差使用 pandas sample std（`ddof=1`），只有一个 seed
成功时保持为空/NaN。所有 seed 都失败时仍写 metadata 行。

该文件只汇总 evaluator 指标，不读取或聚合 `<split_name>_confusion.csv`。

## 10. 测试覆盖范围

主要测试文件：

- `tests/test_model0_evaluator.py`
- `tests/test_model0_main.py`
- `tests/test_autogluon_models.py`
- `tests/test_data_loader.py`

`tests/test_model0_evaluator.py` 覆盖：

- predictor callable、标签 hashable、名称、DataFrame、标签列、严格 float threshold 和输出
  Path 校验。
- `true_taxon`/`confusion_table_path` 成对、类型和严格索引校验。
- prediction CSV 列、标签、概率、TP/FP/FN/TN 和 threshold 语义。
- PR 曲线和 threshold 点、指标、固定返回键及日志。
- `B -> A` 的计数与比率、六列契约、按比率降序、比率相同时按混淆数降序，以及零混淆行。
- 目标 taxon 排除、缺失真实 taxon 分组和仅目标 taxon 时的零行固定表头。
- taxonomy 不传给 predictor，并且省略可选参数时不生成混淆表且返回路径为 `None`。

`tests/test_model0_main.py` 覆盖：

- 主流程训练、完整 validation threshold 校准、所有 split 评估、默认输出命名和清理顺序。
- train/validation 不接收 taxon 混淆参数；每个非空测试 split 都按原始索引与
  `TARGET_LEVEL` 恢复 taxonomy，并生成 `<split_name>_confusion.csv`。
- 空测试 split 被跳过；空 validation 不被跳过，并保留由 evaluator 触发 seed 失败的行为。
- 多 test split、species/genus 两种 target level、repeated seed、失败继续和指标汇总。
- evaluator 调用中不包含已移除的旧图片参数。

相邻测试继续覆盖 AutoGluon 参数转发、空间分组训练、数据切分和数据加载契约。

## 11. 验证命令

所有 Python 检查必须使用 `mapping2` Conda 环境：

```bash
conda run -n mapping2 python -m pytest tests/test_model0_evaluator.py tests/test_model0_main.py -v
conda run -n mapping2 python -m ruff check model0/evaluator.py model0/main.py tests/test_model0_evaluator.py tests/test_model0_main.py
conda run -n mapping2 python -m ruff format --check model0/evaluator.py model0/main.py tests/test_model0_evaluator.py tests/test_model0_main.py
conda run -n mapping2 python -m py_compile model0/evaluator.py model0/main.py
conda run -n mapping2 python -m pytest tests/test_autogluon_models.py tests/test_data_loader.py -v
```

## 12. 注意事项

- 完整 validation set 只用于 threshold 校准和 validation split 评估，不作为 AutoGluon
  tuning data。
- 所有 split 使用同一个 decision threshold。
- 当前默认 `RANDOM_STATES = (42,)`；调整该 tuple 会执行完整 pipeline repeat。
- 当前主流程使用 10 km 投影空间网格、500 m split buffer 和 10 个训练空间 fold。
- `load_dataset()` 先做空间划分，再从初始训练侧划分 Train/Validation，并且只在 Train
  split 中保留 `_spatial_fold`。
- `Evaluator` 不管理 predictor 生命周期；评估完成后由主流程调用
  `predictor.save_space()`。
- 单个 `taxon + seed` 在训练、阈值校准或 split 评估阶段失败时跳过该 seed；
  `save_space()` 清理失败向外抛出，并由 `main()` 入口层记录。
- prediction CSV 不包含坐标或 taxon metadata；真实 taxon 仅存在于独立测试混淆 CSV。
- 已有旧运行 artifacts 不会被本次流程自动删除。
- `imbalanced-learn` 是 evaluator 的运行依赖。
- `evaluate()` 返回普通字典；调用方通过固定键读取指标和输出路径。
