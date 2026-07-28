# 属级二分类分阶段测试计划

## 1. 目标

从以下 8 个候选属中筛选尽可能大的目标子集，并要求最终子集中每个属的独立二分类模型都满足测试集 `F1 > 0.5`：

- Fagus
- Juniperus
- Prunus
- Alnus
- Betula
- Populus
- Quercus
- Fraxinus

本计划依据以下多分类混淆结果制定：

- `results/20260728_cpu72h_tree_train_top_confusion_pairs.csv`
- `results/20260728_cpu72h_tree_test_top_confusion_pairs.csv`

这两个文件只包含非对角混淆，能够确定每个目标属的 FP 和 FN 来源，但不能确定 TP，也不能直接预测重新训练后的二分类 F1。因此，本文中的排除属只是优先测试方案，最终结论必须来自重新训练的二分类模型。

## 2. 固定原则

### 2.1 目标属和排除属必须互斥

`main_binary.py` 在进入逐目标训练循环之前就通过 `exclude_taxon.yaml` 删除所有排除属。因此：

- 同一阶段的目标属不能出现在该阶段的排除表中；
- 每次切换阶段时，应整体替换目标表和排除表，不能直接把新列表追加到旧列表；
- 当前 `exclude_taxon.yaml` 包含 Betula、Fraxinus 和 Populus；测试这些目标时必须先从排除表移除。

### 2.2 每个阶段使用共同背景范围

现有代码一轮运行只能使用一套全局排除表，不能为每个目标属配置不同的背景排除集。本计划因此让同一阶段的所有目标属共享相同排除表，以保证该阶段内部的结果口径一致。

### 2.3 不以平均 F1 代替逐属达标

阶段晋级以每个目标属是否单独达到标准为准。即使一组模型的平均 F1 大于 0.5，只要其中一个目标属低于 0.5，也不能认为整组通过。

### 2.4 区分筛选集和最终确认集

20260728 的 test confusion pairs 已经参与目标和排除属选择，因此对应 test split 只能作为开发和筛选依据，不能再充当最终无偏测试集。

建议：

- 阶段 1～6 使用固定的开发空间划分完成筛选；
- 阶段 7 使用未参与任何目标、背景或阈值选择的新空间 holdout、年份或区域做最终确认；
- 可比较阶段之间应尽量复用同一组空间网格分配，避免把空间划分变化误认为背景剔除效果。

### 2.5 晋级标准

筛选阶段建议至少使用 3 个预先固定的随机种子，例如：

```python
RANDOM_STATES = (0, 42, 2026)
```

单个目标属的阶段通过条件：

1. 所有成功 seed 的 test F1 都大于 0.5；
2. test precision 和 recall 均不低于 0.3，避免仅依靠极端阈值获得不稳定 F1；
3. train、validation、test 都有足够的正样本；
4. validation 到 test 没有无法解释的大幅下降；
5. 记录 AP、precision、recall、F1、阈值、正样本数和背景样本数。

如果目前只运行 seed 42，则 `test F1 > 0.5` 只能作为初筛通过，不能作为最终稳定结论。

## 3. 阶段总览

| 阶段 | 主要目标 | 默认目标属 | 排除属数量 |
| --- | --- | --- | ---: |
| 0 | 固定实验口径和留出最终确认集 | 不训练 | 0 |
| 1 | 测试最有希望的核心组合 A | Fagus, Prunus, Betula | 15 |
| 2 | 用 Juniperus 替代 Betula | Fagus, Prunus, Juniperus | 15 |
| 3 | 单独评估 Alnus 的增量价值 | Fagus, Prunus, Alnus | 15 |
| 4 | 隔离测试高冲突的 Quercus | Fagus, Quercus | 15 |
| 5 | 测试低优先级的 Fraxinus 和 Populus | Fagus, Fraxinus, Populus | 15 |
| 6 | 合并所有通过初筛且相互兼容的目标 | 按阶段结果决定 | 动态生成 |
| 7 | 使用全新 holdout 做最终确认 | 阶段 6 冻结结果 | 阶段 6 冻结结果 |

Fagus 在多个阶段中作为锚点重复训练，用来检查不同阶段的数据、背景范围和训练过程是否出现异常漂移。

## 4. 阶段 0：准备和冻结实验口径

### 4.1 工作内容

1. 冻结当前代码版本、输入数据版本、特征列和空间划分参数。
2. 为阶段 1～6 固定一套开发空间划分。
3. 另外保留一套完全未参与筛选的最终确认集。
4. 每个阶段使用独立结果目录，不能覆盖之前的模型或预测。
5. 保存每个阶段实际使用的：
   - `target_taxon.yaml`
   - `exclude_taxon.yaml`
   - 随机种子
   - Git commit
   - 各 split 的属级记录数

### 4.2 完成条件

- 开发集和最终确认集边界明确；
- 后续阶段不再根据最终确认集修改目标或排除属；
- 每个阶段可以追溯到唯一配置。

## 5. 阶段 1：核心组合 A

### 5.1 目标属

```yaml
target_genus:
  tree:
    - Fagus
    - Prunus
    - Betula
```

选择原因：

- Fagus 在已有二分类基线中已经出现 `test F1 > 0.5`；
- Prunus 的历史二分类结果接近 0.5，且主要 FP 来源可以通过排除 Quercus、Pinus、Robinia、Castanea 和 Acer 缩小；
- Betula 的 FP 高度集中，前几个稳定混淆属解释了训练和测试中的大部分 FP；
- 三者内部的相互混淆显著低于 Prunus–Quercus 和 Betula–Juniperus。

### 5.2 第一轮排除属

```yaml
genus:
  - Pinus
  - Picea
  - Quercus
  - Sorbus
  - Acer
  - Juniperus
  - Alnus
  - Salix
  - Populus
  - Castanea
  - Robinia
  - Corylus
  - Ilex
  - Sambucus
  - Frangula
```

在 20260728 test confusion pairs 的固定错误账本上，这 15 个属覆盖约：

- Fagus FP 的 68.7%；
- Prunus FP 的 56.3%；
- Betula FP 的 96.0%。

这些比例不是重训后的预期 F1，只表示该排除表与已有 FP 来源的覆盖程度。

### 5.3 条件性加强方案

只有在模型主要问题是 precision 偏低、而 recall 已经可接受时，才增加以下 5 个背景属：

```yaml
  - Viburnum
  - Juglans
  - Cornus
  - Rhododendron
  - Crataegus
```

加入后，现有测试 FP 覆盖约变为：

- Fagus：72.0%；
- Prunus：72.0%；
- Betula：96.3%。

如果失败主要来自 recall 过低，则继续删除背景属不会直接解决目标正样本漏检，应停止增加排除项并检查模型可分性、阈值和空间外推。

### 5.4 阶段决策

- Fagus 通过：作为后续阶段固定锚点。
- Prunus 通过：进入阶段 6 候选池。
- Betula 通过：进入阶段 6 候选池，并在阶段 2 与 Juniperus 比较。
- 某目标仅在 20 属排除表下通过：标记为“限制背景通过”，不能宣称能识别完整乔木背景。

## 6. 阶段 2：Juniperus 替代分支

### 6.1 目标属

```yaml
target_genus:
  tree:
    - Fagus
    - Prunus
    - Juniperus
```

本阶段用 Juniperus 替换 Betula。两者在多分类结果中有较强的双向混淆，不宜在尚未确认可分性前同时纳入核心组合。

### 6.2 排除属

```yaml
genus:
  - Pinus
  - Quercus
  - Acer
  - Betula
  - Picea
  - Salix
  - Sorbus
  - Populus
  - Alnus
  - Castanea
  - Robinia
  - Corylus
  - Ilex
  - Sambucus
  - Frangula
```

该列表与阶段 1 的主要区别是：

- Juniperus 变为目标属，因此从排除表移除；
- Betula 不再是目标属，因此加入排除表。

现有测试 FP 覆盖约为：

- Fagus：71.7%；
- Prunus：56.2%；
- Juniperus：85.1%。

### 6.3 条件性加强方案

若 Prunus 仍主要受 precision 限制，可增加阶段 1 的 5 个补充属：

```yaml
  - Viburnum
  - Juglans
  - Cornus
  - Rhododendron
  - Crataegus
```

### 6.4 阶段决策

比较阶段 1 的 Betula 与阶段 2 的 Juniperus：

1. 只有一个通过：保留通过者；
2. 两者都通过：优先保留跨 seed 最低 F1 更高、AP 更高且背景覆盖更广者；
3. 两者都通过且都必须保留：阶段 6 增加一次联合兼容性测试，不能直接假设二者同时作为硬负类时仍能通过；
4. 两者都失败：均不进入最终子集。

## 7. 阶段 3：Alnus 增量测试

### 7.1 目标属

```yaml
target_genus:
  tree:
    - Fagus
    - Prunus
    - Alnus
```

保留 Fagus 和 Prunus，是为了直接检查 Alnus 与较可能进入最终集合的目标属共同存在时能否达到 0.5，而不是把所有困难目标都从背景中删除后单独得到一个乐观结果。

### 7.2 排除属

```yaml
genus:
  - Quercus
  - Acer
  - Picea
  - Salix
  - Pinus
  - Sorbus
  - Betula
  - Fraxinus
  - Corylus
  - Populus
  - Castanea
  - Robinia
  - Frangula
  - Sambucus
  - Ilex
```

现有测试 FP 覆盖约为：

- Fagus：70.4%；
- Prunus：55.0%；
- Alnus：76.7%。

### 7.3 条件性加强方案

如果 Alnus 主要受 precision 限制，可增加：

```yaml
  - Ulmus
  - Juniperus
  - Crataegus
  - Carpinus
  - Cornus
```

### 7.4 阶段决策

- Alnus 在 15 属列表下通过：进入阶段 6 候选池；
- 仅在 20 属列表下通过：作为限制背景候选；
- 仍未通过：从最终目标子集移除，但不一定要从其他模型的背景中删除。

## 8. 阶段 4：Quercus 高冲突分支

### 8.1 目标属

```yaml
target_genus:
  tree:
    - Fagus
    - Quercus
```

Quercus 与 Prunus 是 8 个候选属中最强的目标间混淆组合，因此本阶段暂时不把 Prunus 作为目标。Fagus 仍保留为硬负类和稳定锚点，避免通过删除所有其他重要目标属人为抬高 Quercus 的结果。

### 8.2 排除属

```yaml
genus:
  - Acer
  - Prunus
  - Sorbus
  - Corylus
  - Picea
  - Pinus
  - Betula
  - Juniperus
  - Alnus
  - Fraxinus
  - Sambucus
  - Populus
  - Ilex
  - Salix
  - Frangula
```

现有测试 FP 覆盖约为：

- Fagus：66.8%；
- Quercus：65.4%。

### 8.3 条件性加强方案

如果 Quercus 主要受 precision 限制，可增加：

```yaml
  - Crataegus
  - Carpinus
  - Ulmus
  - Castanea
  - Taxus
```

### 8.4 阶段决策

- Quercus 未通过：不进入最终目标子集；
- Quercus 通过而 Prunus 未通过：Quercus 可以替代 Prunus；
- Quercus 和 Prunus 都通过：默认只保留跨 seed 最低 F1 更高者；
- 如果业务上必须同时保留二者，阶段 6 必须专门运行包含两者的联合兼容性测试。

## 9. 阶段 5：Fraxinus 和 Populus 低优先级分支

### 9.1 目标属

```yaml
target_genus:
  tree:
    - Fagus
    - Fraxinus
    - Populus
```

Fraxinus 和 Populus 的历史二分类结果较低，因此放在核心候选之后测试。保留 Fagus 作为锚点，可以判断本阶段是否出现整体数据或训练漂移。

### 9.2 排除属

```yaml
genus:
  - Quercus
  - Acer
  - Prunus
  - Salix
  - Pinus
  - Betula
  - Alnus
  - Corylus
  - Ulmus
  - Picea
  - Sorbus
  - Tilia
  - Juniperus
  - Frangula
  - Ilex
```

现有测试 FP 覆盖约为：

- Fagus：66.8%；
- Fraxinus：84.3%；
- Populus：85.4%。

### 9.3 条件性加强方案

如果弱候选主要受 precision 限制，可增加：

```yaml
  - Sambucus
  - Taxus
  - Carpinus
  - Crataegus
  - Abies
```

### 9.4 阶段决策

- 任一目标在 15 属列表下稳定通过：进入阶段 6 候选池；
- 仅在 20 属列表下通过：标记为限制背景候选；
- 未通过：从最终目标子集移除；
- Fraxinus 和 Populus 都通过时，仍需在阶段 6 检查它们与其他入选目标共同存在时的兼容性。

## 10. 阶段 6：通过目标的联合兼容性测试

### 10.1 目标

阶段 1～5 的“通过”只表示目标在各自筛选背景范围内可以达到 0.5。阶段 6 要回答的是：把通过者放进同一个最终目标集合、彼此作为硬负类保留后，是否仍能全部达到 0.5。

### 10.2 默认优先级

按照当前证据，建议使用以下顺序构建最终子集：

1. Fagus；
2. Prunus 或 Quercus 中表现更稳定者，初始优先 Prunus；
3. Betula 或 Juniperus 中表现更稳定者；
4. Alnus；
5. Fraxinus；
6. Populus。

### 10.3 推荐的默认分支

如果阶段 1 全部通过，优先直接确认：

```yaml
target_genus:
  tree:
    - Fagus
    - Prunus
    - Betula
```

排除表沿用阶段 1 的 15 属版本。只有在 precision 不足时才使用 20 属版本。

如果 Juniperus 优于 Betula，则确认：

```yaml
target_genus:
  tree:
    - Fagus
    - Prunus
    - Juniperus
```

排除表沿用阶段 2。

如果 Juniperus 和 Alnus 都通过，并希望扩大目标数，则测试：

```yaml
target_genus:
  tree:
    - Fagus
    - Prunus
    - Juniperus
    - Alnus
```

对应的共同排除表：

```yaml
genus:
  - Pinus
  - Quercus
  - Betula
  - Acer
  - Picea
  - Salix
  - Sorbus
  - Populus
  - Corylus
  - Fraxinus
  - Frangula
  - Castanea
  - Robinia
  - Sambucus
  - Ilex
```

### 10.4 动态生成排除表的规则

如果最终通过组合不属于上述默认分支，应按以下规则构造共同排除表：

1. 先取各目标属在训练和测试中都稳定出现的主要入向 FP 来源；
2. 删除其中所有最终目标属，保证目标和排除表互斥；
3. 优先保留对多个目标都产生 FP 的背景属；
4. 初始排除数量控制在 15 个；
5. 只有多数失败目标表现为 precision 不足时，才扩展到 20 个；
6. 不因某个属单次 test spike 就加入排除表；
7. 重新训练整个最终目标组合，不沿用单目标阶段的模型。

### 10.5 阶段通过条件

最终组合中的每个目标属必须同时满足：

- 每个预设 seed 的 test F1 都大于 0.5；
- 没有目标只依赖一次异常高分通过；
- Fagus 锚点没有相对前序阶段出现异常退化；
- 目标属和排除属列表完全互斥；
- 对排除背景范围和模型适用范围有明确记录。

如果某个新增目标导致已有目标跌破 0.5，应移除新增目标，而不是继续无上限扩大排除表。

## 11. 阶段 7：最终独立确认

### 11.1 冻结内容

进入本阶段后冻结：

- 最终目标属集合；
- 最终排除属集合；
- 特征和清洗参数；
- 空间划分方法；
- 随机种子；
- 决策阈值校准方法；
- AutoGluon 训练配置。

不得根据最终确认集再次修改排除属、目标属、阈值规则或模型配置。

### 11.2 最终通过标准

在全新 holdout 上：

1. 每个目标属 test F1 都大于 0.5；
2. 建议报告跨 seed 均值、标准差和最小值；
3. 最严格标准为 F1 的 95% 下置信界大于 0.5；
4. 同时报告 AP、precision、recall、PR baseline 和正样本数；
5. 保存逐样本预测，便于检查最终 FP 属来源。

### 11.3 两种评估口径

最终应同时说明：

- **限制背景结果**：只针对保留背景属，F1 是正式阶段指标；
- **完整挑战结果**：额外加入被排除属，检查模型面对现实中可能出现的困难背景时是否大量误报。

如果被排除属在实际应用区域仍然可能出现，就不能把限制背景 F1 描述成“目标属对所有乔木属”的识别能力。

## 12. 每阶段结果记录模板

建议为每个目标属记录：

| stage | target | seed | exclude_count | train_positive | val_positive | test_positive | threshold | precision | recall | f1 | AP | passed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | Fagus | 42 | 15 |  |  |  |  |  |  |  |  |  |

阶段结束后另外记录：

- 实际目标属列表；
- 实际排除属列表；
- 成功和失败 seed；
- 失败原因是 precision、recall、样本量还是运行错误；
- 是否使用了 15 属或 20 属版本；
- 是否满足进入下一阶段的条件；
- 对应结果目录和 Git commit。

## 13. 建议的停止规则

满足以下任一条件时停止继续扩大排除表：

1. 已经排除 20 个背景属，目标仍然不能稳定达到 0.5；
2. 失败主要来自 recall，而不是 precision；
3. 被排除记录比例过高，导致任务范围与实际部署范围明显不一致；
4. 新增排除属只对单个 seed 有效；
5. 新增目标使两个或更多已通过目标跌破 0.5；
6. 最终组合已满足业务所需目标数量，无需继续为增加目标而牺牲背景覆盖。

在这种情况下，应将相应目标属从最终目标子集移除，而不是继续通过删除困难负类提高表面 F1。
