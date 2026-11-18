# Round 2｜四属方案与五至八属扩展

运行记录始于 2026-10-21 17:51:52，止于 2026-10-23 09:22:47。原运行日志未标时区。八组均有各自的 `Run completed`，各有训练和测试五份 CSV。**R2-02 和 R2-03 达标，其余六组未达标。**

## 数据与流程

- 本轮以历史 Alnus、Betula、Fagus 三属结果（八年合并测试 macro F1 为 0.707868）为扩展起点，测试保留 Populus 或 Prunus、同时保留两属，以及再加入 Juniperus、Quercus、Fraxinus。历史三属组合未在本轮重跑。
- 八组均用乔木属级数据，将 2017—2024 合并训练。种子为 42，经度 −10 至 40，纬度 35 至 70，坐标不确定度 ≤ 10 米，单属至少 3 条，启用严格生活型过滤。使用 64 个特征，模型训练设置为 15 CPU、1 GPU、内存限额 250 GB、无训练时限，优化指标为 `f1_macro`。
- 外层划分在生态区内按 EPSG:3035 的 10,000 米网格抽取约 20% 测试网格。单网格生态区全部进入测试，距测试网格边缘不足 100 米的测试点被移除。内部八折只在训练数据上按网格分组。相同种子下，每组仍重新划分，样本与集成权重均可改变。
- 排除属的记录在清洗中删除。保留的非目标属合并为 `background`，参与全部测试指标门槛。D45 含 45 个非候选背景干扰属。D60 在 D45 上加 Tsuga、Thuja、Caragana、Hedlundia、Sorbaronia、Taxodium、Cormus、Aralia、Pterocarya、Ptelea、Cedrus、Phillyrea、Myrtus、Acacia、Paliurus。
- 25 个候选中，每组未选为目标的名称全部在该组排除表中，各组均排除本轮目标池以外的 17 个候选。Cocos 在本地 Step8 筛选后有 3 条记录，三源连接后为 0。Coffea 和 Triplochiton 在该筛选口径下均为 0。其余未入选候选的指标也不适用。所有计划目标均通过空间和 AutoGluon 过滤并参与拟合，各目标及背景实际测试均覆盖八年。
- 指标取最终空间隔离测试集。正式门槛为整体 macro F1 > 0.60、2017—2024 各年 macro F1 ≥ 0.55、每个实际类别的合并 F1 ≥ 0.50。以原始值判定，表格 F1、precision（P）、recall（R）显示六位小数。合并指标由八年测试预测合并计算。年度指标均来自同一个合并训练模型，逐年逐类 F1 用于诊断。
- 名单以实际 `log` 的 `Taxa` 配置为准，与实验分支 `train_r2.sh` 的 `EXP_01` 至 `EXP_08` 一致。原轮次日志 `experiments/multiclass_genus/log.md` 的 2026-10-23 复核记录包含原始 ID 回查、数据保留率、训练诊断及背景属混淆证据。

## 组合与门槛

| 实验 | 计划／实际目标数 | 排除属数 | 测试 N | 整体 macro F1 | 最低年度 macro F1 | 最低类别合并 F1 | 判定 |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| [R2-01](#r2-01) | 4／4 | 66 | 27,177 | 0.632037 | 0.590628（2024） | 0.482518（Alnus） | 未达标（类别） |
| [R2-02](#r2-02) | 4／4 | 81 | 27,254 | 0.655203 | 0.602588（2019） | 0.521279（Populus） | 达标（三项均通过） |
| [R2-03](#r2-03) | 4／4 | 81 | 34,376 | 0.635884 | 0.576730（2017） | 0.503346（Alnus） | 达标（三项均通过） |
| [R2-04](#r2-04) | 5／5 | 80 | 39,186 | 0.571688 | 0.487898（2018） | 0.437409（Populus） | 未达标（整体、年度、类别） |
| [R2-05](#r2-05) | 6／6 | 79 | 46,799 | 0.510123 | 0.461379（2018） | 0.379552（Populus） | 未达标（整体、年度、类别） |
| [R2-06](#r2-06) | 6／6 | 79 | 50,708 | 0.499932 | 0.441110（2017） | 0.372588（Alnus） | 未达标（整体、年度、类别） |
| [R2-07](#r2-07) | 7／7 | 78 | 53,141 | 0.447444 | 0.391894（2019） | 0.333158（Populus） | 未达标（整体、年度、类别） |
| [R2-08](#r2-08) | 8／8 | 77 | 61,825 | 0.410742 | 0.342603（2018） | 0.229782（Populus） | 未达标（整体、年度、类别） |

### 数据保留

同范围、同质量筛选且未作人工排除的空间划分前清洗基准为 762,926 条、181 属。D60 相比 D45 另排除了 15 个干扰属，对应划分前 9,327 条背景记录。

| 实验 | 划分前记录 | 清洗基准保留率 | 人工排除的清洗记录 | 测试边缘缓冲损失 | 最终训练 N | 最终测试 N | 划分前背景记录／属数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| R2-01 | 151,017 | 19.7944% | 611,909 | 1,152 | 122,688 | 27,177 | 16,235 / 114 |
| R2-02 | 141,690 | 18.5719% | 621,236 | 1,249 | 113,187 | 27,254 | 6,908 / 99 |
| R2-03 | 170,936 | 22.4053% | 591,990 | 1,458 | 135,102 | 34,376 | 6,908 / 99 |
| R2-04 | 196,899 | 25.8084% | 566,027 | 1,688 | 156,025 | 39,186 | 6,908 / 99 |
| R2-05 | 219,536 | 28.7755% | 543,390 | 1,956 | 170,781 | 46,799 | 6,908 / 99 |
| R2-06 | 265,303 | 34.7744% | 497,623 | 2,134 | 212,461 | 50,708 | 6,908 / 99 |
| R2-07 | 287,940 | 37.7415% | 474,986 | 2,269 | 232,530 | 53,141 | 6,908 / 99 |
| R2-08 | 317,244 | 41.5825% | 445,682 | 2,527 | 252,892 | 61,825 | 6,908 / 99 |

## R2-01

- 运行时间为 2026-10-21 17:51:52 至 2026-10-21 21:08:52。完成标记和训练、测试 CSV 齐全。以 Alnus、Betula、Fagus 三属为基础，加入 Populus，使用 D45 干扰属名单。
- 目标属（4 个，全部参与拟合）为 Alnus、Betula、Fagus、Populus。另有一类 `background`。
- 排除属（66 个）为 Pinus、Picea、Salix、Pistacia、Acer、Sorbus、Crataegus、Frangula、Corylus、Ilex、Ulmus、Sambucus、Abies、Tilia、Viburnum、Euonymus、Robinia、Cornus、Larix、Amelanchier、Rhamnus、Taxus、Scandosorbus、Pseudotsuga、Aria、Rhododendron、Aesculus、Malus、Laburnum、Buxus、Ailanthus、Cotinus、Paulownia、Rhus、Mespilus、Torminalis、Arbutus、Staphylea、Erica、Rosa、Ligustrum、Laurus、Cydonia、Pyrus、Ficus、Carpinus、Castanea、Juglans、Platanus、Broussonetia、Chamaecyparis、Cocos、Coffea、Cryptomeria、Cupressus、Morus、Olea、Ostrya、Phoenix、Syringa、Triplochiton、Vachellia、Prunus、Juniperus、Quercus、Fraxinus。
- **未达标。** 合并 F1 低于 0.50 的类别为 Alnus (0.482518)、Populus (0.487203)。
- 原始输出位于 `sync/predictors/multiclass-iter-test/round2/R2-01/20261021_175152_941001/`。运行日志中的云端模型输出为同目录 `autogluon/`，选中 `WeightedEnsemble_L2`。 [运行日志](../sync/predictors/multiclass-iter-test/round2/R2-01/20261021_175152_941001/log) · [整体与年度指标](../sync/predictors/multiclass-iter-test/round2/R2-01/20261021_175152_941001/test_metrics.csv) · [逐类指标](../sync/predictors/multiclass-iter-test/round2/R2-01/20261021_175152_941001/test_per_class_metrics.csv) · [预测明细](../sync/predictors/multiclass-iter-test/round2/R2-01/20261021_175152_941001/test_predictions.csv) · [整体混淆矩阵](../sync/predictors/multiclass-iter-test/round2/R2-01/20261021_175152_941001/test_confusion_matrix.csv)

### 最终空间测试 macro F1

| 统计范围 | 合并 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| macro F1 | 0.632037 | 0.616162 | 0.621203 | 0.600870 | 0.619512 | 0.670522 | 0.627951 | 0.625589 | 0.590628 |
| 测试 N | 27,177 | 2,649 | 2,295 | 2,513 | 2,984 | 4,148 | 5,456 | 3,681 | 3,451 |

### 最终空间测试逐类 F1

年度单元格为 F1／测试样本数。

| 类别 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 合并 F1 | 合并 P | 合并 R | 合并 N |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Alnus | 0.493438／420 | 0.556150／384 | 0.483871／319 | 0.443627／433 | 0.468048／576 | 0.462445／734 | 0.486772／635 | 0.487162／735 | 0.482518 | 0.510129 | 0.457743 | 4,236 |
| background | 0.694340／121 | 0.784946／193 | 0.752437／262 | 0.740032／320 | 0.826459／666 | 0.770788／711 | 0.776557／451 | 0.722892／450 | 0.769609 | 0.803082 | 0.738815 | 3,174 |
| Betula | 0.488031／770 | 0.541702／658 | 0.580437／667 | 0.687032／785 | 0.637644／762 | 0.606401／932 | 0.651047／962 | 0.627011／1,033 | 0.610284 | 0.632137 | 0.589892 | 6,569 |
| Fagus | 0.731966／627 | 0.765385／647 | 0.759230／831 | 0.840187／983 | 0.856246／1,354 | 0.865396／2,255 | 0.802469／1,104 | 0.704997／621 | 0.810569 | 0.735072 | 0.903348 | 8,422 |
| Populus | 0.673038／711 | 0.457831／413 | 0.428377／434 | 0.386684／463 | 0.564211／790 | 0.434725／824 | 0.411100／529 | 0.411081／612 | 0.487203 | 0.536217 | 0.446399 | 4,776 |

### 主要测试混淆

- 整体误判计数最高的三对为 Populus→Betula 1,084/4,776（22.70%）、Betula→Fagus 935/6,569（14.23%）、Alnus→Betula 897/4,236（21.18%）。比例使用真实类别样本数。 [全部整体错误对](../sync/predictors/multiclass-iter-test/round2/R2-01/20261021_175152_941001/test_top_confusion_pairs.csv)
- 既有 ID 回查识别出测试背景含 86 个原始属。计数最高的原始背景属误判为 Thuja→Fagus：97/148（65.54%），分母为该原始属的测试样本数。

| 年度 | 计数最高的误判（错误数／真实类年度 N） |
| --- | --- |
| 2017 | Betula→Fagus：185/770（24.03%） |
| 2018 | Betula→Fagus：179/658（27.20%） |
| 2019 | Betula→Fagus：167/667（25.04%） |
| 2020 | Populus→Betula：126/463（27.21%） |
| 2021 | Populus→Betula：151/790（19.11%） |
| 2022 | Populus→Fagus：193/824（23.42%） |
| 2023 | Populus→Betula：174/529（32.89%） |
| 2024 | Populus→Betula：186/612（30.39%） |

## R2-02

- 运行时间为 2026-10-21 21:09:03 至 2026-10-22 00:03:23。完成标记和训练、测试 CSV 齐全。保持 R2-01 的四个目标，将背景干扰属排除名单从 D45 扩至 D60。
- 目标属（4 个，全部参与拟合）为 Alnus、Betula、Fagus、Populus。另有一类 `background`。
- 排除属（81 个）为 Pinus、Picea、Salix、Pistacia、Acer、Sorbus、Crataegus、Frangula、Corylus、Ilex、Ulmus、Sambucus、Abies、Tilia、Viburnum、Euonymus、Robinia、Cornus、Larix、Amelanchier、Rhamnus、Taxus、Scandosorbus、Pseudotsuga、Aria、Rhododendron、Aesculus、Malus、Laburnum、Buxus、Ailanthus、Cotinus、Paulownia、Rhus、Mespilus、Torminalis、Arbutus、Staphylea、Erica、Rosa、Ligustrum、Laurus、Cydonia、Pyrus、Ficus、Carpinus、Castanea、Juglans、Platanus、Broussonetia、Chamaecyparis、Cocos、Coffea、Cryptomeria、Cupressus、Morus、Olea、Ostrya、Phoenix、Syringa、Triplochiton、Vachellia、Tsuga、Thuja、Caragana、Hedlundia、Sorbaronia、Taxodium、Cormus、Aralia、Pterocarya、Ptelea、Cedrus、Phillyrea、Myrtus、Acacia、Paliurus、Prunus、Juniperus、Quercus、Fraxinus。
- **达标。** 整体 macro F1 0.655203 > 0.60，八年最低值 0.602588 ≥ 0.55，最低类别的合并 F1 0.521279 ≥ 0.50。
- 原始输出位于 `sync/predictors/multiclass-iter-test/round2/R2-02/20261021_210903_439688/`。运行日志中的云端模型输出为同目录 `autogluon/`，选中 `WeightedEnsemble_L2`。 [运行日志](../sync/predictors/multiclass-iter-test/round2/R2-02/20261021_210903_439688/log) · [整体与年度指标](../sync/predictors/multiclass-iter-test/round2/R2-02/20261021_210903_439688/test_metrics.csv) · [逐类指标](../sync/predictors/multiclass-iter-test/round2/R2-02/20261021_210903_439688/test_per_class_metrics.csv) · [预测明细](../sync/predictors/multiclass-iter-test/round2/R2-02/20261021_210903_439688/test_predictions.csv) · [整体混淆矩阵](../sync/predictors/multiclass-iter-test/round2/R2-02/20261021_210903_439688/test_confusion_matrix.csv)

### 最终空间测试 macro F1

| 统计范围 | 合并 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| macro F1 | 0.655203 | 0.630700 | 0.630993 | 0.602588 | 0.651216 | 0.681585 | 0.664426 | 0.611563 | 0.635743 |
| 测试 N | 27,254 | 2,492 | 2,339 | 2,451 | 3,410 | 4,144 | 5,229 | 3,302 | 3,887 |

### 最终空间测试逐类 F1

年度单元格为 F1／测试样本数。

| 类别 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 合并 F1 | 合并 P | 合并 R | 合并 N |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Alnus | 0.532481／478 | 0.519403／364 | 0.527778／377 | 0.525394／546 | 0.546828／682 | 0.506667／663 | 0.510109／674 | 0.513844／790 | 0.522169 | 0.536563 | 0.508526 | 4,574 |
| background | 0.581818／56 | 0.652174／69 | 0.757991／117 | 0.706667／158 | 0.769811／282 | 0.810244／428 | 0.649351／180 | 0.812766／255 | 0.755965 | 0.798416 | 0.717799 | 1,545 |
| Betula | 0.579779／678 | 0.599517／673 | 0.616052／731 | 0.713919／976 | 0.625972／792 | 0.654956／813 | 0.616359／826 | 0.644272／1,128 | 0.636474 | 0.640073 | 0.632915 | 6,617 |
| Fagus | 0.741307／618 | 0.750793／676 | 0.774421／876 | 0.853668／1,179 | 0.854595／1,372 | 0.891397／2,562 | 0.854158／1,091 | 0.852278／1,099 | 0.840127 | 0.783069 | 0.906154 | 9,473 |
| Populus | 0.718115／662 | 0.633080／557 | 0.336700／350 | 0.456432／551 | 0.610720／1,016 | 0.458868／763 | 0.427840／531 | 0.355556／615 | 0.521279 | 0.587329 | 0.468583 | 5,045 |

### 主要测试混淆

- 整体误判计数最高的三对为 Populus→Betula 1,123/5,045（22.26%）、Alnus→Betula 981/4,574（21.45%）、Betula→Alnus 875/6,617（13.22%）。比例使用真实类别样本数。 [全部整体错误对](../sync/predictors/multiclass-iter-test/round2/R2-02/20261021_210903_439688/test_top_confusion_pairs.csv)
- 既有 ID 回查识别出测试背景含 83 个原始属。计数最高的原始背景属误判为 Hibiscus→Fagus：27/65（41.54%），分母为该原始属的测试样本数。

| 年度 | 计数最高的误判（错误数／真实类年度 N） |
| --- | --- |
| 2017 | Betula→Fagus：161/678（23.75%） |
| 2018 | Betula→Fagus：160/673（23.77%） |
| 2019 | Betula→Fagus：169/731（23.12%） |
| 2020 | Populus→Betula：132/551（23.96%） |
| 2021 | Populus→Betula：196/1016（19.29%） |
| 2022 | Populus→Fagus：213/763（27.92%） |
| 2023 | Alnus→Betula：181/674（26.85%） |
| 2024 | Populus→Betula：221/615（35.93%） |

## R2-03

- 运行时间为 2026-10-22 00:03:33 至 2026-10-22 04:11:34。完成标记和训练、测试 CSV 齐全。沿用 D60，将 R2-02 的 Populus 换成 Prunus。
- 目标属（4 个，全部参与拟合）为 Alnus、Betula、Fagus、Prunus。另有一类 `background`。
- 排除属（81 个）为 Pinus、Picea、Salix、Pistacia、Acer、Sorbus、Crataegus、Frangula、Corylus、Ilex、Ulmus、Sambucus、Abies、Tilia、Viburnum、Euonymus、Robinia、Cornus、Larix、Amelanchier、Rhamnus、Taxus、Scandosorbus、Pseudotsuga、Aria、Rhododendron、Aesculus、Malus、Laburnum、Buxus、Ailanthus、Cotinus、Paulownia、Rhus、Mespilus、Torminalis、Arbutus、Staphylea、Erica、Rosa、Ligustrum、Laurus、Cydonia、Pyrus、Ficus、Carpinus、Castanea、Juglans、Platanus、Broussonetia、Chamaecyparis、Cocos、Coffea、Cryptomeria、Cupressus、Morus、Olea、Ostrya、Phoenix、Syringa、Triplochiton、Vachellia、Tsuga、Thuja、Caragana、Hedlundia、Sorbaronia、Taxodium、Cormus、Aralia、Pterocarya、Ptelea、Cedrus、Phillyrea、Myrtus、Acacia、Paliurus、Populus、Juniperus、Quercus、Fraxinus。
- **达标。** 整体 macro F1 0.635884 > 0.60，八年最低值 0.576730 ≥ 0.55，最低类别的合并 F1 0.503346 ≥ 0.50。
- 原始输出位于 `sync/predictors/multiclass-iter-test/round2/R2-03/20261022_000333_573180/`。运行日志中的云端模型输出为同目录 `autogluon/`，选中 `WeightedEnsemble_L2`。 [运行日志](../sync/predictors/multiclass-iter-test/round2/R2-03/20261022_000333_573180/log) · [整体与年度指标](../sync/predictors/multiclass-iter-test/round2/R2-03/20261022_000333_573180/test_metrics.csv) · [逐类指标](../sync/predictors/multiclass-iter-test/round2/R2-03/20261022_000333_573180/test_per_class_metrics.csv) · [预测明细](../sync/predictors/multiclass-iter-test/round2/R2-03/20261022_000333_573180/test_predictions.csv) · [整体混淆矩阵](../sync/predictors/multiclass-iter-test/round2/R2-03/20261022_000333_573180/test_confusion_matrix.csv)

### 最终空间测试 macro F1

| 统计范围 | 合并 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| macro F1 | 0.635884 | 0.576730 | 0.588898 | 0.602417 | 0.630652 | 0.662792 | 0.635393 | 0.659956 | 0.640244 |
| 测试 N | 34,376 | 2,679 | 2,973 | 3,518 | 4,045 | 5,394 | 6,697 | 4,382 | 4,688 |

### 最终空间测试逐类 F1

年度单元格为 F1／测试样本数。

| 类别 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 合并 F1 | 合并 P | 合并 R | 合并 N |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Alnus | 0.569402／528 | 0.480000／414 | 0.534553／543 | 0.441932／540 | 0.539026／783 | 0.447587／620 | 0.459982／616 | 0.527572／961 | 0.503346 | 0.547289 | 0.465934 | 5,005 |
| background | 0.514286／40 | 0.568807／57 | 0.597826／113 | 0.625387／190 | 0.650350／330 | 0.561014／331 | 0.610738／177 | 0.570513／181 | 0.598639 | 0.692593 | 0.527132 | 1,419 |
| Betula | 0.606757／763 | 0.644514／824 | 0.588910／773 | 0.734295／1,008 | 0.702921／1,074 | 0.687602／917 | 0.685629／987 | 0.679317／1,057 | 0.672231 | 0.664642 | 0.679995 | 7,403 |
| Fagus | 0.675376／649 | 0.701422／830 | 0.716549／1,050 | 0.727823／1,184 | 0.745632／1,399 | 0.778313／2,393 | 0.843739／1,352 | 0.723026／889 | 0.750012 | 0.723914 | 0.778063 | 9,746 |
| Prunus | 0.517829／699 | 0.549745／848 | 0.574248／1,039 | 0.623822／1,123 | 0.676033／1,808 | 0.702451／2,436 | 0.699693／1,250 | 0.700794／1,600 | 0.655193 | 0.649736 | 0.660742 | 10,803 |

### 主要测试混淆

- 整体误判计数最高的三对为 Prunus→Fagus 1,755/10,803（16.25%）、Fagus→Prunus 1,501/9,746（15.40%）、Alnus→Betula 1,241/5,005（24.80%）。比例使用真实类别样本数。 [全部整体错误对](../sync/predictors/multiclass-iter-test/round2/R2-03/20261022_000333_573180/test_top_confusion_pairs.csv)
- 既有 ID 回查识别出测试背景含 84 个原始属。计数最高的原始背景属误判为 Celtis→Prunus：69/130（53.08%），分母为该原始属的测试样本数。

| 年度 | 计数最高的误判（错误数／真实类年度 N） |
| --- | --- |
| 2017 | Prunus→Fagus：185/699（26.47%） |
| 2018 | Prunus→Fagus：212/848（25.00%） |
| 2019 | Prunus→Fagus：220/1039（21.17%） |
| 2020 | Fagus→Prunus：209/1184（17.65%） |
| 2021 | Prunus→Fagus：302/1808（16.70%） |
| 2022 | Fagus→Prunus：410/2393（17.13%） |
| 2023 | Alnus→Betula：189/616（30.68%） |
| 2024 | Alnus→Prunus：236/961（24.56%） |

## R2-04

- 运行时间为 2026-10-22 04:11:43 至 2026-10-22 08:35:41。完成标记和训练、测试 CSV 齐全。沿用 D60，同时保留 Populus 和 Prunus。
- 目标属（5 个，全部参与拟合）为 Alnus、Betula、Fagus、Populus、Prunus。另有一类 `background`。
- 排除属（80 个）为 Pinus、Picea、Salix、Pistacia、Acer、Sorbus、Crataegus、Frangula、Corylus、Ilex、Ulmus、Sambucus、Abies、Tilia、Viburnum、Euonymus、Robinia、Cornus、Larix、Amelanchier、Rhamnus、Taxus、Scandosorbus、Pseudotsuga、Aria、Rhododendron、Aesculus、Malus、Laburnum、Buxus、Ailanthus、Cotinus、Paulownia、Rhus、Mespilus、Torminalis、Arbutus、Staphylea、Erica、Rosa、Ligustrum、Laurus、Cydonia、Pyrus、Ficus、Carpinus、Castanea、Juglans、Platanus、Broussonetia、Chamaecyparis、Cocos、Coffea、Cryptomeria、Cupressus、Morus、Olea、Ostrya、Phoenix、Syringa、Triplochiton、Vachellia、Tsuga、Thuja、Caragana、Hedlundia、Sorbaronia、Taxodium、Cormus、Aralia、Pterocarya、Ptelea、Cedrus、Phillyrea、Myrtus、Acacia、Paliurus、Juniperus、Quercus、Fraxinus。
- **未达标。** 整体 macro F1 0.571688 未超过 0.60。年度 macro F1 低于 0.55 的年份为 2017 年 (0.515051)、2018 年 (0.487898)、2019 年 (0.534332)。合并 F1 低于 0.50 的类别为 Alnus (0.440938)、Populus (0.437409)。
- 原始输出位于 `sync/predictors/multiclass-iter-test/round2/R2-04/20261022_041143_561287/`。运行日志中的云端模型输出为同目录 `autogluon/`，选中 `WeightedEnsemble_L2`。 [运行日志](../sync/predictors/multiclass-iter-test/round2/R2-04/20261022_041143_561287/log) · [整体与年度指标](../sync/predictors/multiclass-iter-test/round2/R2-04/20261022_041143_561287/test_metrics.csv) · [逐类指标](../sync/predictors/multiclass-iter-test/round2/R2-04/20261022_041143_561287/test_per_class_metrics.csv) · [预测明细](../sync/predictors/multiclass-iter-test/round2/R2-04/20261022_041143_561287/test_predictions.csv) · [整体混淆矩阵](../sync/predictors/multiclass-iter-test/round2/R2-04/20261022_041143_561287/test_confusion_matrix.csv)

### 最终空间测试 macro F1

| 统计范围 | 合并 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| macro F1 | 0.571688 | 0.515051 | 0.487898 | 0.534332 | 0.550062 | 0.625090 | 0.561023 | 0.577909 | 0.553369 |
| 测试 N | 39,186 | 3,552 | 3,361 | 3,617 | 5,003 | 6,159 | 7,716 | 4,766 | 5,012 |

### 最终空间测试逐类 F1

年度单元格为 F1／测试样本数。

| 类别 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 合并 F1 | 合并 P | 合并 R | 合并 N |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Alnus | 0.452790／487 | 0.457014／452 | 0.455882／442 | 0.400335／578 | 0.482853／737 | 0.390750／649 | 0.465834／731 | 0.427861／790 | 0.440938 | 0.451627 | 0.430744 | 4,866 |
| background | 0.328358／42 | 0.444444／56 | 0.509554／94 | 0.546816／162 | 0.654788／263 | 0.575862／341 | 0.632000／146 | 0.562712／184 | 0.575406 | 0.715110 | 0.481366 | 1,288 |
| Betula | 0.524778／871 | 0.526473／729 | 0.561863／721 | 0.708861／1,277 | 0.624084／905 | 0.607555／939 | 0.623845／1,076 | 0.604117／1,021 | 0.609128 | 0.609290 | 0.608967 | 7,539 |
| Fagus | 0.645449／647 | 0.687420／1,044 | 0.696861／1,007 | 0.742219／1,243 | 0.734997／1,452 | 0.763900／2,455 | 0.768817／1,074 | 0.684896／747 | 0.726290 | 0.691883 | 0.764298 | 9,669 |
| Populus | 0.635823／738 | 0.306028／356 | 0.434088／441 | 0.307839／602 | 0.581074／1,000 | 0.338316／790 | 0.323378／569 | 0.326304／592 | 0.437409 | 0.510081 | 0.382862 | 5,088 |
| Prunus | 0.503110／767 | 0.506007／724 | 0.547744／912 | 0.594300／1,141 | 0.672747／1,802 | 0.689756／2,542 | 0.653579／1,170 | 0.714325／1,678 | 0.640958 | 0.615992 | 0.668033 | 10,736 |

### 主要测试混淆

- 整体误判计数最高的三对为 Prunus→Fagus 1,577/10,736（14.69%）、Fagus→Prunus 1,481/9,669（15.32%）、Populus→Betula 1,151/5,088（22.62%）。比例使用真实类别样本数。 [全部整体错误对](../sync/predictors/multiclass-iter-test/round2/R2-04/20261022_041143_561287/test_top_confusion_pairs.csv)
- 既有 ID 回查识别出测试背景含 80 个原始属。计数最高的原始背景属误判为 Celtis→Prunus：86/154（55.84%），分母为该原始属的测试样本数。

| 年度 | 计数最高的误判（错误数／真实类年度 N） |
| --- | --- |
| 2017 | Prunus→Fagus：181/767（23.60%） |
| 2018 | Prunus→Fagus：198/724（27.35%） |
| 2019 | Prunus→Fagus：214/912（23.46%） |
| 2020 | Fagus→Prunus：186/1243（14.96%） |
| 2021 | Prunus→Fagus：256/1802（14.21%） |
| 2022 | Fagus→Prunus：456/2455（18.57%） |
| 2023 | Populus→Betula：194/569（34.09%） |
| 2024 | Populus→Betula：180/592（30.41%） |

## R2-05

- 运行时间为 2026-10-22 08:35:50 至 2026-10-22 13:28:40。完成标记和训练、测试 CSV 齐全。在 R2-04 的五目标基础上加入 Juniperus。
- 目标属（6 个，全部参与拟合）为 Alnus、Betula、Fagus、Populus、Prunus、Juniperus。另有一类 `background`。
- 排除属（79 个）为 Pinus、Picea、Salix、Pistacia、Acer、Sorbus、Crataegus、Frangula、Corylus、Ilex、Ulmus、Sambucus、Abies、Tilia、Viburnum、Euonymus、Robinia、Cornus、Larix、Amelanchier、Rhamnus、Taxus、Scandosorbus、Pseudotsuga、Aria、Rhododendron、Aesculus、Malus、Laburnum、Buxus、Ailanthus、Cotinus、Paulownia、Rhus、Mespilus、Torminalis、Arbutus、Staphylea、Erica、Rosa、Ligustrum、Laurus、Cydonia、Pyrus、Ficus、Carpinus、Castanea、Juglans、Platanus、Broussonetia、Chamaecyparis、Cocos、Coffea、Cryptomeria、Cupressus、Morus、Olea、Ostrya、Phoenix、Syringa、Triplochiton、Vachellia、Tsuga、Thuja、Caragana、Hedlundia、Sorbaronia、Taxodium、Cormus、Aralia、Pterocarya、Ptelea、Cedrus、Phillyrea、Myrtus、Acacia、Paliurus、Quercus、Fraxinus。
- **未达标。** 整体 macro F1 0.510123 未超过 0.60。年度 macro F1 低于 0.55 的年份为 2017 年 (0.467180)、2018 年 (0.461379)、2019 年 (0.473540)、2020 年 (0.496859)、2021 年 (0.548470)、2022 年 (0.517321)、2023 年 (0.493079)、2024 年 (0.513543)。合并 F1 低于 0.50 的类别为 Alnus (0.429146)、Juniperus (0.450752)、Populus (0.379552)、background (0.461538)。
- 原始输出位于 `sync/predictors/multiclass-iter-test/round2/R2-05/20261022_083550_645871/`。运行日志中的云端模型输出为同目录 `autogluon/`，选中 `WeightedEnsemble_L2`。 [运行日志](../sync/predictors/multiclass-iter-test/round2/R2-05/20261022_083550_645871/log) · [整体与年度指标](../sync/predictors/multiclass-iter-test/round2/R2-05/20261022_083550_645871/test_metrics.csv) · [逐类指标](../sync/predictors/multiclass-iter-test/round2/R2-05/20261022_083550_645871/test_per_class_metrics.csv) · [预测明细](../sync/predictors/multiclass-iter-test/round2/R2-05/20261022_083550_645871/test_predictions.csv) · [整体混淆矩阵](../sync/predictors/multiclass-iter-test/round2/R2-05/20261022_083550_645871/test_confusion_matrix.csv)

### 最终空间测试 macro F1

| 统计范围 | 合并 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| macro F1 | 0.510123 | 0.467180 | 0.461379 | 0.473540 | 0.496859 | 0.548470 | 0.517321 | 0.493079 | 0.513543 |
| 测试 N | 46,799 | 3,839 | 3,526 | 4,343 | 6,387 | 7,144 | 9,148 | 5,886 | 6,526 |

### 最终空间测试逐类 F1

年度单元格为 F1／测试样本数。

| 类别 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 合并 F1 | 合并 P | 合并 R | 合并 N |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Alnus | 0.393370／468 | 0.423927／380 | 0.454647／451 | 0.401656／736 | 0.516008／817 | 0.409714／789 | 0.345468／745 | 0.463895／949 | 0.429146 | 0.438638 | 0.420056 | 5,335 |
| background | 0.245614／41 | 0.440000／59 | 0.457516／100 | 0.454902／160 | 0.491228／285 | 0.460348／319 | 0.408602／192 | 0.528986／179 | 0.461538 | 0.637203 | 0.361798 | 1,335 |
| Betula | 0.536974／862 | 0.480867／816 | 0.479142／879 | 0.560095／1,133 | 0.545746／1,085 | 0.502454／1,029 | 0.555171／1,221 | 0.500199／1,136 | 0.523886 | 0.493976 | 0.557652 | 8,161 |
| Fagus | 0.606018／561 | 0.625647／724 | 0.678304／1,055 | 0.708116／1,329 | 0.704769／1,322 | 0.757674／2,437 | 0.728307／1,010 | 0.721432／1,048 | 0.705487 | 0.663693 | 0.752899 | 9,486 |
| Juniperus | 0.390164／378 | 0.425397／371 | 0.450425／401 | 0.449159／768 | 0.530663／879 | 0.457847／900 | 0.445553／678 | 0.385847／751 | 0.450752 | 0.536185 | 0.388802 | 5,126 |
| Populus | 0.627991／739 | 0.315485／380 | 0.268886／436 | 0.322452／823 | 0.411458／865 | 0.356280／975 | 0.331908／688 | 0.308901／660 | 0.379552 | 0.435826 | 0.336148 | 5,566 |
| Prunus | 0.470130／790 | 0.518328／796 | 0.525858／1,021 | 0.581636／1,438 | 0.639421／1,891 | 0.676928／2,699 | 0.636545／1,352 | 0.685539／1,803 | 0.620503 | 0.592756 | 0.650975 | 11,790 |

### 主要测试混淆

- 整体误判计数最高的三对为 Prunus→Fagus 1,652/11,790（14.01%）、Juniperus→Betula 1,622/5,126（31.64%）、Fagus→Prunus 1,521/9,486（16.03%）。比例使用真实类别样本数。 [全部整体错误对](../sync/predictors/multiclass-iter-test/round2/R2-05/20261022_083550_645871/test_top_confusion_pairs.csv)
- 既有 ID 回查识别出测试背景含 83 个原始属。计数最高的原始背景属误判为 Celtis→Prunus：66/150（44.00%），分母为该原始属的测试样本数。

| 年度 | 计数最高的误判（错误数／真实类年度 N） |
| --- | --- |
| 2017 | Prunus→Fagus：170/790（21.52%） |
| 2018 | Prunus→Fagus：186/796（23.37%） |
| 2019 | Prunus→Fagus：223/1021（21.84%） |
| 2020 | Juniperus→Betula：262/768（34.11%） |
| 2021 | Juniperus→Betula：271/879（30.83%） |
| 2022 | Fagus→Prunus：403/2437（16.54%） |
| 2023 | Juniperus→Betula：219/678（32.30%） |
| 2024 | Juniperus→Betula：277/751（36.88%） |

## R2-06

- 运行时间为 2026-10-22 13:28:50 至 2026-10-22 19:40:54。完成标记和训练、测试 CSV 齐全。在 R2-04 的五目标基础上加入 Quercus。
- 目标属（6 个，全部参与拟合）为 Alnus、Betula、Fagus、Populus、Prunus、Quercus。另有一类 `background`。
- 排除属（79 个）为 Pinus、Picea、Salix、Pistacia、Acer、Sorbus、Crataegus、Frangula、Corylus、Ilex、Ulmus、Sambucus、Abies、Tilia、Viburnum、Euonymus、Robinia、Cornus、Larix、Amelanchier、Rhamnus、Taxus、Scandosorbus、Pseudotsuga、Aria、Rhododendron、Aesculus、Malus、Laburnum、Buxus、Ailanthus、Cotinus、Paulownia、Rhus、Mespilus、Torminalis、Arbutus、Staphylea、Erica、Rosa、Ligustrum、Laurus、Cydonia、Pyrus、Ficus、Carpinus、Castanea、Juglans、Platanus、Broussonetia、Chamaecyparis、Cocos、Coffea、Cryptomeria、Cupressus、Morus、Olea、Ostrya、Phoenix、Syringa、Triplochiton、Vachellia、Tsuga、Thuja、Caragana、Hedlundia、Sorbaronia、Taxodium、Cormus、Aralia、Pterocarya、Ptelea、Cedrus、Phillyrea、Myrtus、Acacia、Paliurus、Juniperus、Fraxinus。
- **未达标。** 整体 macro F1 0.499932 未超过 0.60。年度 macro F1 低于 0.55 的年份为 2017 年 (0.441110)、2018 年 (0.465591)、2019 年 (0.484799)、2020 年 (0.483932)、2021 年 (0.503498)、2022 年 (0.503357)、2023 年 (0.499189)、2024 年 (0.444859)。合并 F1 低于 0.50 的类别为 Alnus (0.372588)、Populus (0.400589)、background (0.416222)。
- 原始输出位于 `sync/predictors/multiclass-iter-test/round2/R2-06/20261022_132850_369344/`。运行日志中的云端模型输出为同目录 `autogluon/`，选中 `WeightedEnsemble_L2`。 [运行日志](../sync/predictors/multiclass-iter-test/round2/R2-06/20261022_132850_369344/log) · [整体与年度指标](../sync/predictors/multiclass-iter-test/round2/R2-06/20261022_132850_369344/test_metrics.csv) · [逐类指标](../sync/predictors/multiclass-iter-test/round2/R2-06/20261022_132850_369344/test_per_class_metrics.csv) · [预测明细](../sync/predictors/multiclass-iter-test/round2/R2-06/20261022_132850_369344/test_predictions.csv) · [整体混淆矩阵](../sync/predictors/multiclass-iter-test/round2/R2-06/20261022_132850_369344/test_confusion_matrix.csv)

### 最终空间测试 macro F1

| 统计范围 | 合并 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| macro F1 | 0.499932 | 0.441110 | 0.465591 | 0.484799 | 0.483932 | 0.503498 | 0.503357 | 0.499189 | 0.444859 |
| 测试 N | 50,708 | 5,825 | 5,180 | 4,842 | 6,324 | 6,915 | 8,710 | 6,207 | 6,705 |

### 最终空间测试逐类 F1

年度单元格为 F1／测试样本数。

| 类别 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 合并 F1 | 合并 P | 合并 R | 合并 N |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Alnus | 0.376216／503 | 0.406821／404 | 0.409794／405 | 0.365974／568 | 0.377560／566 | 0.335677／579 | 0.383446／662 | 0.352141／774 | 0.372588 | 0.394684 | 0.352836 | 4,461 |
| background | 0.142857／24 | 0.353982／74 | 0.447368／93 | 0.370000／128 | 0.414773／246 | 0.525597／353 | 0.367816／111 | 0.290196／162 | 0.416222 | 0.571010 | 0.327456 | 1,191 |
| Betula | 0.498163／688 | 0.455399／690 | 0.468425／643 | 0.649260／1,034 | 0.611531／958 | 0.559902／829 | 0.618148／1,017 | 0.555406／1,038 | 0.566806 | 0.546016 | 0.589242 | 6,897 |
| Fagus | 0.539353／655 | 0.533671／789 | 0.579756／761 | 0.640320／1,114 | 0.695153／1,335 | 0.684699／1,697 | 0.745590／1,189 | 0.613541／764 | 0.642958 | 0.585426 | 0.713030 | 8,304 |
| Populus | 0.544350／944 | 0.602110／883 | 0.532544／625 | 0.219227／852 | 0.327010／742 | 0.237480／840 | 0.336723／569 | 0.228700／623 | 0.400589 | 0.555426 | 0.313261 | 6,078 |
| Prunus | 0.318182／767 | 0.383378／882 | 0.460058／1,081 | 0.547609／1,121 | 0.590883／1,734 | 0.642317／2,486 | 0.540805／1,210 | 0.583089／1,646 | 0.549849 | 0.534323 | 0.566304 | 10,927 |
| Quercus | 0.668645／2,244 | 0.523779／1,458 | 0.495645／1,234 | 0.595136／1,507 | 0.507578／1,334 | 0.537824／1,926 | 0.501792／1,449 | 0.490938／1,698 | 0.550511 | 0.537822 | 0.563813 | 12,850 |

### 主要测试混淆

- 整体误判计数最高的三对为 Quercus→Prunus 2,064/12,850（16.06%）、Prunus→Quercus 1,945/10,927（17.80%）、Quercus→Fagus 1,665/12,850（12.96%）。比例使用真实类别样本数。 [全部整体错误对](../sync/predictors/multiclass-iter-test/round2/R2-06/20261022_132850_369344/test_top_confusion_pairs.csv)
- 既有 ID 回查识别出测试背景含 72 个原始属。计数最高的原始背景属误判为 Celtis→Quercus：63/125（50.40%），分母为该原始属的测试样本数。

| 年度 | 计数最高的误判（错误数／真实类年度 N） |
| --- | --- |
| 2017 | Populus→Quercus：291/944（30.83%） |
| 2018 | Quercus→Fagus：326/1458（22.36%） |
| 2019 | Prunus→Quercus：274/1081（25.35%） |
| 2020 | Populus→Quercus：316/852（37.09%） |
| 2021 | Prunus→Quercus：275/1734（15.86%） |
| 2022 | Quercus→Prunus：375/1926（19.47%） |
| 2023 | Quercus→Prunus：347/1449（23.95%） |
| 2024 | Quercus→Prunus：505/1698（29.74%） |

## R2-07

- 运行时间为 2026-10-22 19:41:05 至 2026-10-23 02:13:12。完成标记和训练、测试 CSV 齐全。在 R2-04 的五目标基础上同时加入 Juniperus 和 Quercus。
- 目标属（7 个，全部参与拟合）为 Alnus、Betula、Fagus、Populus、Prunus、Juniperus、Quercus。另有一类 `background`。
- 排除属（78 个）为 Pinus、Picea、Salix、Pistacia、Acer、Sorbus、Crataegus、Frangula、Corylus、Ilex、Ulmus、Sambucus、Abies、Tilia、Viburnum、Euonymus、Robinia、Cornus、Larix、Amelanchier、Rhamnus、Taxus、Scandosorbus、Pseudotsuga、Aria、Rhododendron、Aesculus、Malus、Laburnum、Buxus、Ailanthus、Cotinus、Paulownia、Rhus、Mespilus、Torminalis、Arbutus、Staphylea、Erica、Rosa、Ligustrum、Laurus、Cydonia、Pyrus、Ficus、Carpinus、Castanea、Juglans、Platanus、Broussonetia、Chamaecyparis、Cocos、Coffea、Cryptomeria、Cupressus、Morus、Olea、Ostrya、Phoenix、Syringa、Triplochiton、Vachellia、Tsuga、Thuja、Caragana、Hedlundia、Sorbaronia、Taxodium、Cormus、Aralia、Pterocarya、Ptelea、Cedrus、Phillyrea、Myrtus、Acacia、Paliurus、Fraxinus。
- **未达标。** 整体 macro F1 0.447444 未超过 0.60。年度 macro F1 低于 0.55 的年份为 2017 年 (0.412989)、2018 年 (0.418854)、2019 年 (0.391894)、2020 年 (0.425417)、2021 年 (0.461239)、2022 年 (0.467462)、2023 年 (0.461021)、2024 年 (0.405054)。合并 F1 低于 0.50 的类别为 Alnus (0.372245)、Betula (0.497801)、Juniperus (0.338363)、Populus (0.333158)、Quercus (0.489852)、background (0.350464)。
- 原始输出位于 `sync/predictors/multiclass-iter-test/round2/R2-07/20261022_194105_951132/`。运行日志中的云端模型输出为同目录 `autogluon/`，选中 `WeightedEnsemble_L2`。 [运行日志](../sync/predictors/multiclass-iter-test/round2/R2-07/20261022_194105_951132/log) · [整体与年度指标](../sync/predictors/multiclass-iter-test/round2/R2-07/20261022_194105_951132/test_metrics.csv) · [逐类指标](../sync/predictors/multiclass-iter-test/round2/R2-07/20261022_194105_951132/test_per_class_metrics.csv) · [预测明细](../sync/predictors/multiclass-iter-test/round2/R2-07/20261022_194105_951132/test_predictions.csv) · [整体混淆矩阵](../sync/predictors/multiclass-iter-test/round2/R2-07/20261022_194105_951132/test_confusion_matrix.csv)

### 最终空间测试 macro F1

| 统计范围 | 合并 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| macro F1 | 0.447444 | 0.412989 | 0.418854 | 0.391894 | 0.425417 | 0.461239 | 0.467462 | 0.461021 | 0.405054 |
| 测试 N | 53,141 | 4,781 | 5,235 | 5,454 | 6,179 | 7,714 | 9,808 | 6,953 | 7,017 |

### 最终空间测试逐类 F1

年度单元格为 F1／测试样本数。

| 类别 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 合并 F1 | 合并 P | 合并 R | 合并 N |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Alnus | 0.393103／461 | 0.373016／384 | 0.381895／377 | 0.378559／640 | 0.354454／539 | 0.366242／614 | 0.385524／705 | 0.357363／772 | 0.372245 | 0.378012 | 0.366652 | 4,492 |
| background | 0.326531／31 | 0.344828／59 | 0.372093／94 | 0.285714／128 | 0.348774／237 | 0.386792／267 | 0.359551／106 | 0.320388／125 | 0.350464 | 0.498239 | 0.270296 | 1,047 |
| Betula | 0.395368／634 | 0.385159／649 | 0.361801／777 | 0.543585／917 | 0.557284／946 | 0.517261／855 | 0.543058／1,014 | 0.525682／1,119 | 0.497801 | 0.480852 | 0.515989 | 6,911 |
| Fagus | 0.554560／780 | 0.578772／881 | 0.593407／904 | 0.677591／1,066 | 0.691250／1,385 | 0.743327／2,361 | 0.744308／1,092 | 0.530744／546 | 0.662937 | 0.603072 | 0.735996 | 9,015 |
| Juniperus | 0.245614／265 | 0.252772／290 | 0.319095／426 | 0.329534／570 | 0.397486／808 | 0.430399／799 | 0.333333／581 | 0.236583／656 | 0.338363 | 0.438292 | 0.275540 | 4,395 |
| Populus | 0.585153／605 | 0.507547／595 | 0.255507／469 | 0.155878／537 | 0.318307／711 | 0.195652／730 | 0.271259／619 | 0.256034／680 | 0.333158 | 0.474235 | 0.256773 | 4,946 |
| Prunus | 0.321752／725 | 0.350804／828 | 0.374562／901 | 0.483705／1,121 | 0.584238／1,744 | 0.631505／2,642 | 0.525969／1,266 | 0.598489／1,644 | 0.534732 | 0.517283 | 0.553399 | 10,871 |
| Quercus | 0.481828／1,280 | 0.557937／1,549 | 0.476793／1,506 | 0.548767／1,200 | 0.438121／1,344 | 0.468514／1,540 | 0.525168／1,570 | 0.415146／1,475 | 0.489852 | 0.465546 | 0.516835 | 11,464 |

### 主要测试混淆

- 整体误判计数最高的三对为 Quercus→Prunus 1,993/11,464（17.38%）、Prunus→Quercus 1,910/10,871（17.57%）、Quercus→Fagus 1,611/11,464（14.05%）。比例使用真实类别样本数。 [全部整体错误对](../sync/predictors/multiclass-iter-test/round2/R2-07/20261022_194105_951132/test_top_confusion_pairs.csv)
- 既有 ID 回查识别出测试背景含 79 个原始属。计数最高的原始背景属误判为 Ceratonia→Quercus：52/108（48.15%），分母为该原始属的测试样本数。

| 年度 | 计数最高的误判（错误数／真实类年度 N） |
| --- | --- |
| 2017 | Quercus→Fagus：264/1280（20.62%） |
| 2018 | Prunus→Quercus：287/828（34.66%） |
| 2019 | Quercus→Fagus：304/1506（20.19%） |
| 2020 | Prunus→Quercus：193/1121（17.22%） |
| 2021 | Prunus→Quercus：258/1744（14.79%） |
| 2022 | Fagus→Prunus：378/2361（16.01%） |
| 2023 | Quercus→Prunus：351/1570（22.36%） |
| 2024 | Quercus→Prunus：463/1475（31.39%） |

## R2-08

- 运行时间为 2026-10-23 02:13:21 至 2026-10-23 09:22:47。完成标记和训练、测试 CSV 齐全。在 R2-07 的七目标基础上加入 Fraxinus。
- 目标属（8 个，全部参与拟合）为 Alnus、Betula、Fagus、Populus、Prunus、Juniperus、Quercus、Fraxinus。另有一类 `background`。
- 排除属（77 个）为 Pinus、Picea、Salix、Pistacia、Acer、Sorbus、Crataegus、Frangula、Corylus、Ilex、Ulmus、Sambucus、Abies、Tilia、Viburnum、Euonymus、Robinia、Cornus、Larix、Amelanchier、Rhamnus、Taxus、Scandosorbus、Pseudotsuga、Aria、Rhododendron、Aesculus、Malus、Laburnum、Buxus、Ailanthus、Cotinus、Paulownia、Rhus、Mespilus、Torminalis、Arbutus、Staphylea、Erica、Rosa、Ligustrum、Laurus、Cydonia、Pyrus、Ficus、Carpinus、Castanea、Juglans、Platanus、Broussonetia、Chamaecyparis、Cocos、Coffea、Cryptomeria、Cupressus、Morus、Olea、Ostrya、Phoenix、Syringa、Triplochiton、Vachellia、Tsuga、Thuja、Caragana、Hedlundia、Sorbaronia、Taxodium、Cormus、Aralia、Pterocarya、Ptelea、Cedrus、Phillyrea、Myrtus、Acacia、Paliurus。
- **未达标。** 整体 macro F1 0.410742 未超过 0.60。年度 macro F1 低于 0.55 的年份为 2017 年 (0.349707)、2018 年 (0.342603)、2019 年 (0.356499)、2020 年 (0.418294)、2021 年 (0.435174)、2022 年 (0.431938)、2023 年 (0.413550)、2024 年 (0.403416)。合并 F1 低于 0.50 的类别为 Alnus (0.329776)、Betula (0.494583)、Fraxinus (0.318834)、Juniperus (0.334262)、Populus (0.229782)、Prunus (0.499344)、Quercus (0.496901)、background (0.395470)。
- 原始输出位于 `sync/predictors/multiclass-iter-test/round2/R2-08/20261023_021321_790998/`。运行日志中的云端模型输出为同目录 `autogluon/`，选中 `WeightedEnsemble_L2`。 [运行日志](../sync/predictors/multiclass-iter-test/round2/R2-08/20261023_021321_790998/log) · [整体与年度指标](../sync/predictors/multiclass-iter-test/round2/R2-08/20261023_021321_790998/test_metrics.csv) · [逐类指标](../sync/predictors/multiclass-iter-test/round2/R2-08/20261023_021321_790998/test_per_class_metrics.csv) · [预测明细](../sync/predictors/multiclass-iter-test/round2/R2-08/20261023_021321_790998/test_predictions.csv) · [整体混淆矩阵](../sync/predictors/multiclass-iter-test/round2/R2-08/20261023_021321_790998/test_confusion_matrix.csv)

### 最终空间测试 macro F1

| 统计范围 | 合并 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| macro F1 | 0.410742 | 0.349707 | 0.342603 | 0.356499 | 0.418294 | 0.435174 | 0.431938 | 0.413550 | 0.403416 |
| 测试 N | 61,825 | 5,630 | 5,735 | 6,261 | 7,636 | 8,858 | 10,845 | 8,625 | 8,235 |

### 最终空间测试逐类 F1

年度单元格为 F1／测试样本数。

| 类别 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 合并 F1 | 合并 P | 合并 R | 合并 N |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Alnus | 0.296503／345 | 0.299728／367 | 0.295964／359 | 0.312741／552 | 0.340223／646 | 0.300437／598 | 0.321158／726 | 0.399531／862 | 0.329776 | 0.337324 | 0.322559 | 4,455 |
| background | 0.225352／47 | 0.312500／65 | 0.375758／111 | 0.401709／159 | 0.433333／253 | 0.509615／384 | 0.254717／120 | 0.276094／198 | 0.395470 | 0.535806 | 0.313388 | 1,337 |
| Betula | 0.456936／594 | 0.424521／725 | 0.406324／642 | 0.579696／1,028 | 0.557214／861 | 0.478181／833 | 0.490034／1,029 | 0.488603／991 | 0.494583 | 0.498862 | 0.490377 | 6,703 |
| Fagus | 0.437500／722 | 0.466071／765 | 0.533236／1,019 | 0.616016／1,146 | 0.626856／1,274 | 0.663409／2,246 | 0.725074／1,531 | 0.556588／847 | 0.597729 | 0.511275 | 0.719372 | 9,550 |
| Fraxinus | 0.187364／604 | 0.231481／606 | 0.367450／806 | 0.247021／586 | 0.272975／699 | 0.326136／767 | 0.434940／767 | 0.358052／613 | 0.318834 | 0.382913 | 0.273128 | 5,448 |
| Juniperus | 0.248139／263 | 0.300000／313 | 0.345840／356 | 0.298472／515 | 0.352627／704 | 0.409460／774 | 0.331384／589 | 0.287815／590 | 0.334262 | 0.419580 | 0.277778 | 4,104 |
| Populus | 0.406593／363 | 0.204239／345 | 0.118457／359 | 0.227433／560 | 0.287863／665 | 0.206320／774 | 0.197826／654 | 0.229911／624 | 0.229782 | 0.349976 | 0.171041 | 4,344 |
| Prunus | 0.336207／722 | 0.308651／782 | 0.381176／993 | 0.485892／1,230 | 0.555861／1,899 | 0.567919／2,537 | 0.512104／1,450 | 0.535131／1,604 | 0.499344 | 0.462304 | 0.542837 | 11,217 |
| Quercus | 0.552766／1,970 | 0.536236／1,767 | 0.384285／1,616 | 0.595662／1,860 | 0.489614／1,857 | 0.425970／1,932 | 0.454710／1,759 | 0.499022／1,906 | 0.496901 | 0.493674 | 0.500170 | 14,667 |

### 主要测试混淆

- 整体误判计数最高的三对为 Quercus→Prunus 2,381/14,667（16.23%）、Quercus→Fagus 2,247/14,667（15.32%）、Prunus→Quercus 1,786/11,217（15.92%）。比例使用真实类别样本数。 [全部整体错误对](../sync/predictors/multiclass-iter-test/round2/R2-08/20261023_021321_790998/test_top_confusion_pairs.csv)
- 既有 ID 回查识别出测试背景含 81 个原始属。计数最高的原始背景属误判为 Hibiscus→Prunus：61/84（72.62%），分母为该原始属的测试样本数。

| 年度 | 计数最高的误判（错误数／真实类年度 N） |
| --- | --- |
| 2017 | Quercus→Fagus：452/1970（22.94%） |
| 2018 | Quercus→Fagus：359/1767（20.32%） |
| 2019 | Quercus→Fagus：323/1616（19.99%） |
| 2020 | Fagus→Prunus：224/1146（19.55%） |
| 2021 | Quercus→Prunus：307/1857（16.53%） |
| 2022 | Quercus→Prunus：443/1932（22.93%） |
| 2023 | Quercus→Prunus：420/1759（23.88%） |
| 2024 | Quercus→Prunus：492/1906（25.81%） |

## 模型、耗时与训练诊断

各组成功拟合 `TabPFN-3_c01_BAG_L1`、`TabICLv2_c01_BAG_L1`、`TabM_c01_BAG_L1`、`TabM_r99_c02_BAG_L1`、`TabM_r124_c03_BAG_L1`、`TabM_r69_c04_BAG_L1`、`TabM_r184_c05_BAG_L1`、`TabM_r34_c06_BAG_L1` 和 `WeightedEnsemble_L2`，最终均选中该集成。`TabDPT-Turbo_c01_BAG_L1` 因各组训练样本数超过 100,000 行而跳过。运行日志记录 AutoGluon 1.6.1、Python 3.10.20、CUDA 12.6 和约 79.14 GB 的单 GPU 可见显存。

训练重预测 F1 来自对拟合训练集的预测。内部验证 F1 来自日志的分组 bagging 验证。两列仅用于诊断。整组耗时包含清洗、划分、拟合和评估。

| 实验 | 训练重预测 F1 | 日志内部验证 F1 | 拟合秒数 | 整组小时 | 主要集成权重（日志显示值） |
| --- | ---: | ---: | ---: | ---: | --- |
| R2-01 | 0.783102 | 0.636512 | 11,115.99 | 3.2832 | TabICLv2=0.6，TabM_r184=0.2，TabM_r99=0.1，TabM_r34=0.1 |
| R2-02 | 0.795692 | 0.633440 | 9,711.67 | 2.9055 | TabICLv2=0.727，TabPFN-3=0.182，TabM_r184=0.091 |
| R2-03 | 0.785578 | 0.623517 | 13,932.09 | 4.1337 | TabPFN-3=0.312，TabICLv2=0.281，TabM_r99=0.219，TabM_r34=0.156，TabM_r184=0.031 |
| R2-04 | 0.720800 | 0.560117 | 14,771.13 | 4.3994 | TabPFN-3=0.353，TabICLv2=0.206，TabM_r184=0.206，TabM_r99=0.147，TabM_r34=0.088 |
| R2-05 | 0.712163 | 0.526404 | 16,423.78 | 4.8804 | TabPFN-3=0.343，TabICLv2=0.314，TabM_r184=0.229，TabM_r99=0.114 |
| R2-06 | 0.684752 | 0.482387 | 20,963.00 | 6.2011 | TabICLv2=0.303，TabM_r99=0.273，TabPFN-3=0.212，TabM_r184=0.212 |
| R2-07 | 0.655311 | 0.451149 | 22,512.40 | 6.5350 | TabM_r184=0.4，TabICLv2=0.367，TabM_r99=0.233 |
| R2-08 | 0.646419 | 0.418054 | 24,606.99 | 7.1571 | TabICLv2=0.6，TabM_r99=0.2，TabM_r184=0.1，TabM_r34=0.1 |

## 总结

- D60 的四目标 Populus 方案 R2-02 比 D45 对照 R2-01 的整体测试 macro F1 高 0.023166，Alnus 和 Populus 的合并 F1 均跨过 0.50。与同样通过的 R2-03 相比，R2-02 的最低类别 F1 为 0.521279，余量较大。R2-03 保留的数据更多（22.4053% 对 18.5719%），但最低类别 Alnus 的 F1 为 0.503346。
- R2-04 合并两种达标四属的目标后，整体、年度和类别门槛均失败，主要困难包括 Populus、Alnus 的低 F1 以及 Prunus 与 Fagus 的相互混淆。R2-05 至 R2-08 的扩展组合全部未达标。R2-06 中新增的 Quercus 自身合并 F1 达 0.550511，整组仍因 Alnus、Populus、background 及整体、年度分数而失败。
- 本轮通过的组合均含四个目标。通过结论适用于当次最终空间测试和保留名单。组间还改变了训练、测试样本及集成权重，变化幅度无法从本轮实验证据分离成单一属的因果效应。
