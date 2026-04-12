# 数据准备：DataPreparation

## 1. 候选致敏植物分类单元标准化与扩展

> 理论上还需要继续补充其他国家和地区的花粉来源数据

输入文件为 `data/Pollination.xlsx`，其中整理了历史文献和欧洲监测站点数据中出现的致敏花粉科、属信息。

当前 Step1 分为三个脚本顺序执行：

1. `DataPreparation/step1-1_standardize_taxon.py`  
   读取 `Family` 和 `Genus` 两个 sheet，使用 GBIF `/species/match` API 标准化名称；对 FAMILY 进一步调用 `/species/{usageKey}/childrenAll` 展开为 GENUS。
2. `DataPreparation/step1-2_expand_species.py`  
   读取上一步输出的 GENUS 列表，并调用 GBIF `/species/search` 扩展到 SPECIES，写出 Parquet。
3. `DataPreparation/step1-3_combine_species.py`  
   将扩展结果与 `data/wcvp/selected_species_from_wcvp_and_GIFT.csv` 合并去重，生成候选物种库。

输出：

- `.cache/expand_standardized_taxon.csv`：标准化与 FAMILY 展开的 GENUS 结果
- `.cache/expand_species.parquet`：按 GENUS 扩展后的物种结果
- `data/candidate_species.parquet`：合并 WCVP 后的候选物种清单

## 2. 根据致敏蛋白确定致敏物种

### 2.1 抓取致敏蛋白信息

`DataPreparation/step2-1_allergen_query.py` 会遍历 `data/candidate_species.parquet` 中的候选物种，从 [allergen.org](https://www.allergen.org/) 抓取对应致敏蛋白页面，并提取以下字段：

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

随后脚本会将 `EXPLICIT == 1` 的 `species_name` 与 `data/candidate_species.parquet` 对齐，导出对应的 GBIF `speciesKey` 信息。

输出：

- `data/allergen_data_explicit.csv`
- `data/allergen_data_speciesKey.csv`

## 3. 搜索存在观测记录的 国家-物种 组合

`DataPreparation/step3_GBIF_search.py` 会读取 `data/candidate_species.parquet` 中全部 `speciesKey`，并与 `data/ISO_3166-1_alpha-2.csv` 里 `Continent = Europe` 的国家代码做笛卡尔积，逐个检查该 国家-物种 组合是否在 GBIF 中存在观测记录。脚本支持断点续跑，进度持续写入 `.logs/step3_progress_search.csv`。

当前搜索条件为：

- 有地理坐标：`hasCoordinate=true`
- 人为观测：`basisOfRecord=HUMAN_OBSERVATION`
- 时间范围：`2017-2024`
- 无地理空间问题：`hasGeospatialIssue=false`
- 存在状态：`occurrenceStatus=present`

输出：

- `.logs/step3_progress_search.csv`

其中 `has_data = 1` 表示该 国家-物种 组合存在满足条件的记录，`has_data = 0` 表示不存在。

## 4. 批量下载并整理 GBIF 观测记录

Step4 当前拆分为两个脚本：

1. `DataPreparation/step4-1_GBIF_download.py`  
   读取 `.logs/step3_progress_search.csv` 中 `has_data = 1` 的组合，按国家和物种批次提交 GBIF occurrence download 异步任务，并下载 zip 到本地缓存。
2. `DataPreparation/step4-2_clean_GBIF_download.py`  
   全量扫描 `.cache/GBIF_downloads/*.zip`，执行标准化、筛选、去重，最终写出统一的 Parquet 结果。

当前脚本中的筛选与清洗规则包括：

- 有地理坐标
- 人为观测
- 时间范围：2017-2025 年
- 存在状态：`PRESENT`
- 坐标不确定性小于 `30` 米
- 去重时主要基于 `speciesKey`、经纬度、年份等字段

输出：

- `.logs/step4_progress_batch.csv`（下载任务状态）
- `.cache/GBIF_downloads/`（GBIF 下载 zip 缓存）
- `data/GBIF_occurrences.parquet`（step4-2 清洗后统一结果）

备注：

- `step4-1` 默认从 `DataPreparation/config.yml` 读取多账号 GBIF 配置。
- 读取这些 CSV 时，代码中普遍依赖 `keep_default_na=False, encoding='utf-8'`。

## 5. 坐标清洗（CoordinateCleaner）

`DataPreparation/step5-1_CoordinateCleaner.R` 用于对 GBIF 观测点位进行自动化坐标清洗，识别和移除错误或异常的地理坐标。

当前脚本行为：

- 输入文件：`data/GBIF_occurrences.parquet`
- 前置检查：`cc_val()` 验证经纬度的有效性（范围、非 NaN 等）
- 分块处理并结合 `cc_val`、`clean_coordinates`、`cc_iucn` 执行多阶段坐标清洗
- 主要测试包含：`aohi`、`dupl`、`equal`、`gbif`、`institutions`、`zeros`、`seas`、`centroids`
- 依赖 IUCN 物种范围数据：`data/GISData/PLANTS/PLANTS_PART{1,2,3}.shp`
- 输出为分块 Parquet 文件目录，便于大规模数据处理

运行命令：

- `Rscript DataPreparation/step5-1_CoordinateCleaner.R`

输出文件：

- `data/GBIF_after_coordinatecleaner/*.parquet`

## 5.1 空间稀疏化清洗（spThin）

`DataPreparation/step5-2_spThin.R` 用于在 GSE 提取前，对 GBIF 点位做空间稀疏化，降低空间聚集采样偏倚。

当前脚本行为：

- 输入目录：`data/GBIF_after_coordinatecleaner/`
- 处理策略：按 `year × species` 分组，对 `n >= MIN_RECORDS` 的组合执行 `spThin::thin()`；小样本组合保留原始记录
- 默认参数：`MIN_RECORDS = 10000`、`THIN_PAR = 0.01`（10 km）、`REPS = 10`
- 输出按批次流式写盘，控制内存峰值

运行命令：

- `Rscript DataPreparation/step5-2_spThin.R`

输出文件：

- `data/GBIF_thinned/batch_*.parquet`

## 6. 获取 Google Earth Engine 特征

Step6 当前保留两个实现：

- `DataPreparation/step6_fetch_GSE.py`：旧版实现，读取 `data/geolocations.csv`，输出单个 `data/GSE.csv`
- `DataPreparation/step6_fetch_GSE_V2.py`：新版分块实现，默认读取 `data/GBIF_thinned/batch_*.parquet`，输出 `data/GSE/*.parquet`

### 6.1 GEE 特征提取

`step6_fetch_GSE.py` 当前行为：

- 默认输入路径：`data/geolocations.csv`
- 输出文件：`data/GSE.csv`
- 进度文件：`.logs/step6_fetch_GSE_progress.csv`
- 仅处理年份在 `2017-2024` 的记录

### 6.2 新版分块 GEE 特征提取

`DataPreparation/step6_fetch_GSE_V2.py` 当前行为：

- 输入源：`data/GBIF_thinned/batch_*.parquet`（来自 step5-2 的稀疏化结果，合并后作为输入）
- 输入索引列：`record_id`（字符串主键，必须存在；与 step4-2 清洗结果中的 `record_id` 对应）
- 输出路径：`data/GSE/` 目录下分块写入
- 输出格式：Parquet
- 进度文件：`.logs/step6_fetch_GSE_progress_thinned_v2.csv`
- 仅处理年份在 `2017-2024` 的记录

备注：

- 新版默认使用 `record_id` 作为显式索引列，不再自动补齐 `sample_id`。
- `DataPreparation/validate.py` 当前对标旧版 `sample_id` 流程，后续改造中需要兼容新的 `record_id` 索引。

## 7. 物种性状描述信息获取

当前 `DataPreparation` 目录中暂无对应脚本。

# 致敏树种制图模型0 Model0

> 使用 Google Satellite Embedding V1 + MyModels 进行致敏植物分类。

# 致敏树种制图模型1 GeoTreeCLIP

> 参考慕尼黑工业 Mu Yang 的 GlobalGeoTree 项目

