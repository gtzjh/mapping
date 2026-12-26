# 2026-12-26 禾本科二分类实验

两组实验均以禾本科（Poaceae）为正类，其他合格草本记录归入 `background`。两组使用同一份 36 属下采样名单。第二组将坐标不确定性从 ≤4 m 放宽到 <5 m，同时将名单内保留比例从 1% 调为 0.5%。

## 下采样名单

两组均设置 `POACEAE_EXCLUSION_COUNT=36`。名单按传给 `--exclude-taxon` 的顺序排列。

```text
Cuscuta Trichophorum Narthecium Drosera Cornus Oreojuncus
Carex Eriophorum Juncus Potentilla Rumex Ranunculus
Lysimachia Luzula Hypochaeris Cirsium Trifolium Equisetum
Plantago Ophioglossum Dryopteris Veronica Galium Urtica
Solidago Rubus Epilobium Rhynchospora Melampyrum Lotus
Vicia Achillea Stellaria Cardamine Gentiana Polypodium
```

对名单内每个属，清洗程序按该属记录数乘以保留比例后向下取整，用种子 42 作无放回抽样。保留的记录仍标为 `background`。

## 运行参数

| 项目 | ≤4 m 组 | <5 m 组 |
|---|---|---|
| 运行提交 | `6b21d7b639df376764410d6b922ab693dc72c1a8` | `e515a9cf395ba923aa0454ec70920b80b35c1ed2` |
| `--max-coordinate-uncertainty-in-meters` | `4` | `4.999999999999999` |
| `POACEAE_KEEP_RATIO` 对应的 `--keep-ratio` | `0.01` | `0.005` |
| 学生模型在验证折选出的阈值 | `0.295` | `0.254` |

坐标筛选使用 `≤` 比较。对本次 Float64 数据，将上限设为 `4.999999999999999` 等价于筛选坐标不确定性 <5 m。

| 共用设置 | 实际配置 |
|---|---|
| 目标与生活型 | `--target-taxon Poaceae`、`--lifeform herb`、`--strict-lifeform-filter true`，仅使用 Rangeland 草本 |
| 年份与区域 | 2017–2024 年，经度 −10° 至 40°，纬度 35° 至 70° |
| 最低类别记录数 | `--minimum-class-records 0` |
| 空间切分 | EPSG:3035，10 km 网格，500 m 缓冲，测试比例参数 `0.2` |
| 训练与验证折 | `--train-fold-count 9`，前八折供教师训练，最后一折供学生验证 |
| 随机种子 | 数据清洗和模型训练均传入 `--random-state 42` |
| AutoGluon 选模指标 | `--eval-metric average_precision`（AP） |
| 训练资源 | `--num-cpus -1`、`--num-gpus -1`、`--memory-limit -1`、`--time-limit null` |

## 代码调整

相对于实验起点 `54aa3f16c68fc259e661fbe4b7332c4cffdcb128`，两组共用以下改动。

- `train.sh` 将目标设为 `Poaceae`，启用严格草本筛选，将 AutoGluon 选模指标从 `f1_macro` 改为 `average_precision`。通过 `POACEAE_KEEP_RATIO` 传入下采样比例，通过 `MAPPING_RUN_ROOT` 配置运行目录。
- `model0/taxon_exclude.sh` 保存按梯度排列的科外属名单，通过 `POACEAE_EXCLUSION_COUNT` 取累计前缀。两组均取前 36 个属。
- `model0/train.py` 在标签为 `Poaceae` 和 `background` 且选模指标为 AP 时，显式指定二分类及正类 `Poaceae`。蒸馏完成后，在学生验证折按正类 F1 校准阈值，并将阈值写入学生部署包。
- `model0/evaluator.py` 用部署包的阈值在独立测试集计算禾本科 F1。正类概率严格大于阈值时判为禾本科。`test_f1.csv` 包含总体 F1、逐年 F1、各年真实禾本科样本数和八年等权平均 F1。
- `tests/model0/` 下的训练、评估和启动脚本测试覆盖二分类流程、年度 F1、梯度名单及参数传递。

从第一组提交 `6b21d7b` 到第二组提交 `e515a9c`，业务代码的改动集中在 `train.sh`。新增 `POACEAE_MAX_COORDINATE_UNCERTAINTY_METERS`，将坐标上限默认设为 4 m，并允许启动时覆盖。对应的启动脚本测试检查 `4.999999999999999` 和 `5` 是否原样传入清洗程序。第二组的 `0.005` 保留比例使用已有的 `POACEAE_KEEP_RATIO` 设置。

## 保留结果

验收以蒸馏学生模型 `student_nn_torch` 的 Poaceae 测试 F1 为准。2017–2024 年每年都须有真实禾本科样本，八年等权平均 F1 至少为 0.60，每年 F1 至少为 0.55。

| 组合 | 八年平均 F1 | 最低年度 F1 | 结论 |
|---|---:|---:|---|
| ≤4 m、36 属、保留 0.01 | 0.638847 | 0.568149（2024） | 达标 |
| <5 m、36 属、保留 0.005 | 0.646248 | 0.554571（2024） | 达标 |

项目共享盘上的运行归档如下。每个目录含 `parameters.tsv`、`test_f1.csv`、`deployment_manifest.json` 和 `student_nn_torch/`。

- ≤4 m 组 `sync/predictors/poaceae-retention-6b21d7b/keep-0.01/exclude-36/20261226_124348_946957/`
- <5 m 组 `sync/predictors/poaceae-coordinate-five-20261226-161316/lt5-keep-0.005/20261226_181506_072573/`
