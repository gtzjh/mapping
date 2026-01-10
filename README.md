# 数据准备：DataPreparation

## 1. 候选致敏植物（属）清单整理

> 理论上还需要对其他不同的国家和地区进行整理

`data/Pollination.xlsx`：从历史文献和欧洲监测站点数据`data/pollen_data/`中梳理的致敏花粉类别（科、属）

读取 `data/Pollination.xlsx` 的 Family 和 Genus 两个 sheet，使用 GBIF `/species/match` API 对所有科名和属名进行标准化处理，解决异名、拼写差异等问题

对于科一级的分类单元，使用 GBIF `/species/{usageKey}/childrenAll` API 获取该科下的所有属

模块：`step1_gbif_species_query.py`

结果：标准化后的分类单元（属）：`data/list_standardized_taxon.csv`
  
## 2. 候选致敏植物（种）清单获取

对所有属级分类单元（包括原始输入和科级扩展得到的），使用 GBIF `/species/search` API 查询其下所有种级学名

基于 GBIF Key 进行去重，移除已灭绝物种（`extinct=true`）

模块：`step1_gbif_species_query.py`

结果：候选致敏植物（种）清单：`data/list_species.csv`

## 3. 根据致敏蛋白确定致敏物种

### 3.1 确定致敏蛋白

从www.allergen.org爬取各候选物种的致敏蛋白信息

模块：`step2_allergen_query.py`

结果：`data/allergen_data.csv`

### 3.2 确定致敏植物

筛选原则：
- 致敏植物包含至少一种具有明确致敏证据的致敏蛋白
- 致敏蛋白的暴露途径为Airway

模块：`step3_fetch_allergenic_speciesKey.py`

结果：`data/allergen_data_speciesKey.csv`


## 4. 致敏物种观测记录获取

从GBIF的API中获取数据。分为2个阶段，阶段1先搜索存在物种观测记录的 国家-物种键 对，阶段2爬取对应的参数并筛选。

筛选原则：
   - 有地理坐标（`hasCoordinate=true`）
   - 人为观测（`basisOfRecord=HUMAN_OBSERVATION`）
   - 时间范围：2017-2025 年
   - 无地理空间问题（`hasGeospatialIssue=false`）
   - 存在状态（`occurrenceStatus=present`）
   - 按照：国家-物种键-年份-信息源 四个关键参数来去重

阶段1：搜索阶段
执行 `step4-1_search.py` 对所有需要请求的 国家-物种键 参数组合发起请求，并记录是否能获得数据。国家代码参考 `data/ISO_3166-1_alpha-2.csv`
并记录到 `progress_search.csv` 中。有数据的记录为`1`，没有数据的记录为`0`。

阶段2：数据获取阶段
方法1（推荐）：使用 `step4-2_download.py` - 异步下载API
  - 基于`progress_search.csv`中的数据，使用GBIF的下载API下载观测记录
  - 输出到 `geolocations_download.csv` 中
  - 优点：适合大规模数据下载，服务器端处理
  - 缺点：需要等待下载完成，需要GBIF账户凭证
  - 使用前需在文件中配置GBIF凭证（GBIF_USER, GBIF_PASSWORD, GBIF_EMAIL）

方法2：使用 `step4-2_fetch.py` - 同步搜索API
  - 使用GBIF的搜索API逐页获取观测记录
  - 输出到 `geolocations.csv` 中
  - 优点：无需等待，实时获取
  - 缺点：分页请求，速度可能较慢

目前已完成代码：`step4-2_download.py`（需要先注册GBIF账户），但未测试；`step4-2_fetch.py`通过了测试

注意：`pandas.read_csv()`一定要加入参数`keep_default_na=False, encoding='utf-8'`

模块：`step4-1_search.py`, `step4-2_download.py`, `step4-2_fetch.py`

结果：`data/Geolocations/`中。其中`geolocations.csv`为获取到的数据，`progress_search.csv`和`progress_fetch.csv`分别为阶段1和阶段2的进度文件


## 5. 环境变量获取

> 步骤5和6无所谓顺序

方案1：从Google Satellite Embedding V1中获取各波段的数据

模块：`step5_fetch_GSE.py`


## 6. 物种性状描述信息获取


## 7. 物种观测记录再筛选

- 筛选地理坐标不确定性小于或于指定范围的记录


# 致敏树种制图模型0 Model0

> 使用 Google Satellite Embedding V1 + MyModels 进行致敏植物分类。


# 致敏树种制图模型1 GeoTreeCLIP

> 参考慕尼黑工业 Mu Yang 的 GlobalGeoTree 项目


