# 数据准备：DataPreparation

## 当前模块总览（不含已废弃脚本）

`DataPreparation` 目前的主流程由以下模块构成（按推荐执行顺序）：

1. `step1_1_standardize_taxon.py`
2. `step1_2_expand_species.py`
3. `step1_3_combine_species.py`
4. `step2_1_allergen_query.py`
5. `step2_2_fetch_allergenic_speciesKey.py`
6. `step3_download_aws.py`
7. `step4_clean.R`
8. `step5_format.py`
9. `step6_fetch_GSE.py`
10. `validate.py`

另有 `multimodality.py` 用于后续多模态建模的数据源与预处理约定说明。

## 1. 候选致敏植物分类单元标准化与扩展

输入文件为 `data/Pollination.xlsx`（`Family` 与 `Genus` 两个 sheet）。

### 1.1 标准化与科级扩展到属

`DataPreparation/step1_1_standardize_taxon.py`：

- 使用 GBIF `/species/match` 标准化名称
- 对 `FAMILY` 调用 `/species/{usageKey}/childrenAll` 展开到 `GENUS`
- 写出标准化结果

输出：

- `.cache/expand_standardized_taxon.csv`

### 1.2 属级扩展到种

`DataPreparation/step1_2_expand_species.py`：

- 读取 `.cache/expand_standardized_taxon.csv`
- 并行调用 GBIF `/species/search` 扩展 `GENUS -> SPECIES`
- 写出扩展结果

输出：

- `.cache/expand_species.parquet`

### 1.3 合并 WCVP 生成候选物种库

`DataPreparation/step1_3_combine_species.py`：

- 输入：
  - `.cache/expand_species.parquet`
  - `data/wcvp/selected_species_from_wcvp_and_GIFT.csv`
- 过滤 WCVP 中 `gbif_status == ACCEPTED`
- 以 `speciesKey` 去重（优先保留 Pollination 扩展结果）

输出：

- `data/candidate_species.parquet`

## 2. 根据致敏蛋白确定致敏物种

### 2.1 抓取致敏蛋白信息

`DataPreparation/step2_1_allergen_query.py`：

- 遍历 `data/candidate_species.parquet` 中的物种
- 从 [allergen.org](https://www.allergen.org/) 抓取致敏蛋白信息
- 支持并发抓取与进度续跑

输出：

- `data/allergen_data.csv`
- `data/.logs/step2-1_allergen_query_progress.csv`

### 2.2 判定明确致敏证据并映射 speciesKey

`DataPreparation/step2_2_fetch_allergenic_speciesKey.py`：

- 读取 `data/allergen_data.csv`
- 调用 DeepSeek 对 `allergenicity` 文本做二分类，生成 `EXPLICIT`（0/1）
- 将 `EXPLICIT == 1` 的 `species_name` 与 `data/candidate_species.parquet` 对齐

输出：

- `data/allergen_data_explicit.csv`
- `data/allergen_data_speciesKey.csv`

## 3. 从 AWS GBIF 开放数据下载并初筛观测记录

`DataPreparation/step3_download_aws.py`：

- 从 GBIF AWS S3 开放数据源读取 occurrence parquet
- 按“年份 × 大洲”任务导出本地 parquet
- 关键筛选条件包括：
  - `phylum = Tracheophyta`
  - `basisOfRecord = HUMAN_OBSERVATION`
  - `occurrenceStatus = PRESENT`
  - 有效经纬度
  - `coordinateUncertaintyInMeters <= 10`（默认）
  - 过滤常见地理问题标记（如零坐标、越界等）

默认输出：

- `data/GBIF_download/{continent}_{year}.parquet`

## 4. 坐标清洗 + 数据集检查

`DataPreparation/step4_clean.R`：

- 输入目录：`data/GBIF_download/`
- 候选物种过滤：仅保留 `data/candidate_species.parquet` 中的 `speciesKey`
- 坐标预处理：缺失值、坐标范围、不确定性阈值过滤（默认 10m）
- CoordinateCleaner 流程：
  - `aohi`、`dupl`、`equal`、`gbif`、`institutions`、`zeros`
  - `centroids`
  - `cd_ddmm` 与 `cd_round`（周期性与格式异常检查）

输出目录：

- `data/GBIF_clean/*.parquet`

## 4b. 空间稀疏化

`DataPreparation/step4_spThin.R`：

- 读取 `data/GBIF_clean/global_[year].parquet`
- `spThin` 稀疏化：按 `year × species` 执行，并行处理
- 低记录数物种按动态阈值跳过稀疏化并拼回结果

输出目录：

- `data/GBIF_thinned/*.parquet`

## 5. 清洗结果格式化并生成稳定 ID

`DataPreparation/step5_format.py`：

- 遍历 `INPUT_DIR` 下的 parquet 文件（默认 `data/GBIF_clean/*.parquet`）
- 每次只读取一个输入文件，并写出一个同名格式化文件
- 通过 `DATA_SCHEMA` 统一控制输出列名、列顺序和数据类型
- 不在 `DATA_SCHEMA` 的列会自动丢弃
- 为每条记录生成稳定哈希 ID（列名：`id`）
- 不再一次读取整个目录的数据，也不再分块导出

默认输出目录：

- `data/GBIF_format/*.parquet`

## 6. GEE 特征提取

`DataPreparation/step6_fetch_GSE.py`：

- 读取 `data/GBIF_CoordinateCleaner/` 数据（要求包含 `record_id/year/latitude/longitude`）
- 将样本按 `year + UTM + 纬度分箱` 切分 chunk
- 调用 GEE 抽取特征，批量写入 parquet
- 支持进度记录与断点续跑

输出：

- `data/GSE/batch_*.parquet`
- `data/.logs/step6_fetch_GSE_progress.csv`

## 7. 新旧 GSE 结果一致性校验

`DataPreparation/validate.py`：

- 对比 `data/GSE`（parquet）与 `data/GSE.csv`（旧结果）
- 支持 `record_id`/`sample_id` 归一化匹配
- 输出总量、匹配量、特征差异统计

## 8. 多模态数据设计说明

`DataPreparation/multimodality.py`：

- 描述多模态建模的数据来源与预处理建议（光学、雷达、DEM、土壤、气象、GEDI 等）
- 作为建模侧数据规范文档使用

# 致敏树种制图模型0 Model0

> 使用 Google Satellite Embedding V1 + MyModels 进行致敏植物分类。

# 致敏树种制图模型1 GeoTreeCLIP

> 参考慕尼黑工业 Mu Yang 的 GlobalGeoTree 项目
