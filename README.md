# 数据准备：DataPreparation

## 1. 候选致敏植物分类单元标准化与扩展

> 理论上还需要继续补充其他国家和地区的花粉来源数据

输入文件为 `data/Pollination.xlsx`，其中整理了历史文献和欧洲监测站点数据中出现的致敏花粉科、属信息。

`DataPreparation/step1_gbif_species_query.py` 会完成两件事：

1. 读取 `Family` 和 `Genus` 两个 sheet，使用 GBIF `/species/match` API 对原始名称做标准化，处理异名、拼写差异和接受名映射。
2. 对科级分类单元调用 GBIF `/species/{usageKey}/childrenAll` 获取其下属，再对所有属调用 GBIF `/species/search` 获取种级名称，并按 GBIF Key 去重。

输出：
- `data/list_standardized_taxon.csv`：标准化后的科、属分类单元
- `data/list_species.csv`：扩展后的候选植物物种清单

## 2. 根据致敏蛋白确定致敏物种

### 2.1 抓取致敏蛋白信息

`DataPreparation/step2-1_allergen_query.py` 会遍历 `data/list_species.csv` 中的候选物种，从 [allergen.org](https://www.allergen.org/) 抓取对应致敏蛋白页面，并提取以下字段：

- `allergen_name`
- `biochemical_name`
- `molecular_mass`
- `allergenicity`
- `allergenicity_reference`
- `route_of_allergen_exposure`
- `created`
- `last_updated`
- `url`
- `species_name`

输出：
- `data/allergen_data.csv`
- `.logs/step2-1_allergen_query_progress.csv`

### 2.2 判定明确致敏证据并映射 speciesKey

`DataPreparation/step2-2_fetch_allergenic_speciesKey.py` 当前会读取 `data/allergen_data.csv`，调用 DeepSeek 对 `allergenicity` 文本做二分类判断，生成 `EXPLICIT` 字段：

- `EXPLICIT = 1`：文本中存在明确致敏证据
- `EXPLICIT = 0`：证据不明确或未识别到明确证据

随后脚本会将 `EXPLICIT == 1` 的 `species_name` 与 `data/list_species.csv` 对齐，导出对应的 GBIF `speciesKey` 信息。

输出：
- `data/allergen_data_explicit.csv`
- `data/allergen_data_speciesKey.csv`

## 3. 搜索存在观测记录的 国家-物种 组合

`DataPreparation/step3_GBIF_search.py` 会基于 `data/allergen_data_explicit.csv` 中 `EXPLICIT == 1` 的物种，先回溯到其属，再从 `data/list_species.csv` 中取出这些属下的全部 `speciesKey`，与 `data/ISO_3166-1_alpha-2.csv` 中的国家代码做笛卡尔积，逐个检查该 国家-物种 组合是否在 GBIF 中存在观测记录。

当前搜索条件为：
- 有地理坐标：`hasCoordinate=true`
- 人为观测：`basisOfRecord=HUMAN_OBSERVATION`
- 时间范围：`2017-2025`
- 无地理空间问题：`hasGeospatialIssue=false`
- 存在状态：`occurrenceStatus=present`

输出：
- `.logs/step3_progress_search.csv`

其中 `has_data = 1` 表示该 国家-物种 组合存在满足条件的记录，`has_data = 0` 表示不存在。

## 4. 批量下载并整理 GBIF 观测记录

`DataPreparation/step4_GBIF_download.py` 读取 `.logs/step3_progress_search.csv` 中 `has_data = 1` 的组合，按国家和物种批次提交 GBIF occurrence download 任务，等待任务完成后自动下载、解压、清洗并汇总到统一结果文件。

当前脚本中的筛选与清洗规则包括：
- 有地理坐标
- 人为观测
- 时间范围：2017-2025 年
- 存在状态：`PRESENT`
- 坐标不确定性小于 `30` 米
- 去重时主要基于 `speciesKey`、经纬度、年份等字段

输出：
- `data/geolocations.csv`
- `.logs/step4_progress_records.csv`
- `.logs/step4_progress_batch.csv`
- `.cache/gbif_downloads/`

备注：
- `DataPreparation/.abandon_step4_GBIF_fetch.py` 是旧的同步抓取实现，当前已弃用。
- 读取这些 CSV 时，代码中普遍依赖 `keep_default_na=False, encoding='utf-8'`。

## 5. 获取 Google Satellite Embedding 特征

`DataPreparation/step5_fetch_GSE.py` 使用 Google Earth Engine 的 `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` 数据集，为观测点提取 64 维年度 embedding 特征。

当前脚本行为：
- 默认输入路径：`data/geolocations.csv`
- 输出文件：`data/GSE/data.csv`
- 进度文件：`.logs/step5_fetch_GSE_progress.csv`
- 仅处理年份在 `2017-2024` 的记录

## 6. 物种性状描述信息获取

当前 `DataPreparation` 目录中暂无对应脚本。


# 致敏树种制图模型0 Model0

> 使用 Google Satellite Embedding V1 + MyModels 进行致敏植物分类。


# 致敏树种制图模型1 GeoTreeCLIP

> 参考慕尼黑工业 Mu Yang 的 GlobalGeoTree 项目


