# Mapping 项目说明

本仓库当前包含两部分：

1. `datapreparation/`：致敏植物制图数据准备主流程（GBIF + WCVP + allergen.org + GEE）。
2. `model0/`：基于表格特征的分类实验代码（AutoGluon）。


## 数据准备主流程（`datapreparation/`）

推荐顺序如下。

### Step1: 候选物种库构建

1. `step1_1_standardize_taxon.py`  
   输入：`data/Pollination.xlsx`  
   输出：`data/.cache/expand_standardized_taxon.csv`

2. `step1_2_expand_species.py`  
   输入：`data/.cache/expand_standardized_taxon.csv`  
   输出：`data/.cache/expand_species.parquet`

3. `step1_3_combine_species.py`  
   输入：`data/.cache/expand_species.parquet`、`data/wcvp/selected_species_from_wcvp_and_GIFT.csv`  
   输出：`data/candidate_species.parquet`

运行：

```bash
python datapreparation/step1_1_standardize_taxon.py
python datapreparation/step1_2_expand_species.py
python datapreparation/step1_3_combine_species.py
```

### Step2: 致敏物种筛选

1. `step2_1_allergen_query.py`  
   输出：`data/allergen_data.csv`  
   进度：`data/.logs/step2_1_allergen_query_progress.csv`

2. `step2_2_fetch_allergenic_speciesKey.py`  
   输出：`data/allergen_data_explicit.csv`、`data/allergen_data_speciesKey.csv`

运行：

```bash
python datapreparation/step2_1_allergen_query.py
python datapreparation/step2_2_fetch_allergenic_speciesKey.py
```

### Step3: GBIF AWS 下载与初筛

- 脚本：`step3_download_aws.py`
- 输出：`data/GBIF_download/{continent}_{year}.parquet`

运行：

```bash
python datapreparation/step3_download_aws.py
```

### Step4: 坐标清洗

- 脚本：`step4_clean.R`
- 输入：`data/GBIF_download/*.parquet`
- 输出：`data/GBIF_clean/global_[year].parquet`

运行：

```bash
Rscript datapreparation/step4_clean.R
```

### Step5: 格式化与稳定 ID

- 脚本：`step5_format.py`
- 输入：`data/GBIF_clean/*.parquet`（默认）
- 输出：`data/GBIF_format/*.parquet`

运行：

```bash
python datapreparation/step5_format.py
```

### Step6: GEE 特征提取

- 脚本：`step6_fetch_GEE.py`
- 输入：`data/GBIF_format/*.parquet`（默认）
- 输出：Google Drive 中 `gee_step6/<chunk_id>_r<retry>.csv`（默认）
- 进度：`data/.logs/step6_progress.csv`
- 日志：`data/.logs/step6.log`

运行：

```bash
python datapreparation/step6_fetch_GEE.py
```

Step6 现在由通用 crawler 和项目级影像构建函数组成：

- 通用接口：`from datapreparation.gee import GEEcrawler`
- 项目影像构建：`datapreparation/step6_gee_sources.py::build_step6_image`
- 入口脚本：`datapreparation/step6_fetch_GEE.py`

`GEEcrawler` 只负责读取点位、切块、提交 Drive export、轮询任务、失败重试和 progress 记录；Earth Engine 数据源选择、band 命名和 image 组合全部由外部 `image_builder(year, region, projection)` 负责。修改 source 逻辑或输出 band 时，请同步更换 `crawl_name`，或使用新的 progress 日志，避免旧进度与新导出契约混用。

### Step7: GEE 结果质量筛选与合并

- 脚本：`step7_after_GEE.py`
- 输入：`data/GEE/*.parquet`、`data/GBIF_format/*.parquet`
- 空间边界：`data/GISData/UrbanBoundary/GUB_Global_2020.shp`、`data/GISData/Ecoregions2017.shp`
- 输出：`data/GBIF_after_GEE/*.parquet`

运行：

```bash
python datapreparation/step7_after_GEE.py
```

### Step8: GEE 后空间稀疏化

- 脚本：`step8_spThin.R`
- 输入：`data/GBIF_after_GEE/*.parquet`
- 输出：`data/GBIF_spThin/*.parquet`
- 说明：每个输入文件内部按固定 `10° x 10°` 经纬度网格分块；每个网格内所有记录临时视为同一个稀疏化对象，先折叠重复坐标，再执行 `spThin`。跨网格边界不做距离协调，因此相邻网格边界附近可能保留距离较近的点。

运行：

```bash
Rscript datapreparation/step8_spThin.R
```

---

## `model0/`（实验代码）

- 入口：`model0/main.py`
- 配置：`model0/experiments.yml`
- 结果目录：`Results/<run_id>/autogluon/`

运行：

```bash
python model0/main.py
```

说明：`main.py` 在实验结束后会调用仓库根目录 `run.sh`；该脚本会持续制造 CPU 满载压测（`yes > /dev/null`），直到手动中断。


## 重要数据约定

本仓库处理国家/地区编码时，`"NA"` 可能是 Namibia 的合法 ISO 代码，不一定是缺失值。读写国家代码表时请显式控制缺失值策略，避免把 `"NA"` 误删。
