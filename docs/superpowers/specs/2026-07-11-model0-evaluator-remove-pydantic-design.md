# Model0 Evaluator 去除 Pydantic 设计

## 目标

从 `model0/evaluator.py` 删除 Pydantic 依赖以及 `_EvaluatorConfig`、
`_EvaluateConfig`、`_SplitEvaluationResult` 三个私有 class，同时保持 evaluator
现有输入防护、评估计算、输出文件和日志内容。

## 设计

- `Evaluator.__init__()` 和 `Evaluator.evaluate()` 直接使用公开参数，不再先构造配置对象。
- 原 Pydantic 校验改为方法内的普通 Python 判断。类型不符使用 `TypeError`，值或契约不符
  使用 `ValueError`，错误消息保持明确。
- `evaluate()` 返回 `dict[str, Any]`，键名与原 `_SplitEvaluationResult` 字段完全一致。
- `model0/main.py` 将评估结果的属性读取改为字典读取。
- 原先连续的多条 `logger.info()` 合并为一次调用，消息使用多行文本，保留所有指标、
  classification report 和输出路径。
- 不改变阈值语义、CSV 列、图像输出、指标计算或 predictor 生命周期。

## 校验契约

- predictor 必须提供可调用的 `predict_proba`。
- `positive_class` 和 `background_label` 必须可哈希。
- `split_name` 和 `y_name` 必须是包含非空白字符的字符串。
- `data` 必须是非空 `pandas.DataFrame`，且包含 `y_name` 列。
- `decision_threshold` 必须是严格的 `float`，范围为 `[0.0, 1.0]`。
- 三个输出路径必须是 `pathlib.Path`。

## 测试与文档

- 更新 evaluator 测试，将 `pydantic.ValidationError` 断言替换为对应的内置异常。
- 验证返回值为字典且键和值符合原结果契约。
- 验证一次评估只产生一条聚合 INFO 日志记录，且内容完整。
- 更新 `docs/dev/model0_evaluator.md` 中的 API、异常、返回结果和测试说明。
- 所有 Python 检查使用 `conda run -n mapping2`。

## 非目标

- 不从项目其他模块或环境依赖中移除 Pydantic。
- 不重构 evaluator 的指标或绘图逻辑。
