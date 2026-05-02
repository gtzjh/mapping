# Mapping 项目说明

本仓库当前包含两部分：

1. `datapreparation/`：致敏植物制图数据准备主流程（GBIF + WCVP + allergen.org + GEE）。
2. `model0/`：基于表格特征的分类实验代码（AutoGluon）。

---

## 目录结构（当前）

```text
mapping/
├── datapreparation/          # 数据准备主流程
├── model0/                   # 建模实验
├── data/                     # 数据输入与中间/输出结果
├── tests/                    # 主要是检查脚本与 step6 采样对比测试
├── Results/                  # 历史实验结果
├── environment.yml
├── Dockerfile
└── README.md
```

---

## 环境与依赖

### Python

```bash
conda env create -f environment.yml
conda activate <你的环境名>
```

`datapreparation` 里还会用到 `boto3`、`earthengine-api` 等包；`model0` 依赖 `autogluon`、`scikit-learn`、`matplotlib`、`pyyaml`。请按脚本实际 `import` 补齐。

### R

`step4_clean.R`、`step8_spThin.R` 依赖 `CoordinateCleaner`、`arrow`、`tidyverse`、`spThin`、`checkmate`、`logger` 等 R 包。仓库内有 `renv.lock`，建议按本机 R 环境恢复。

### 外部服务

- GBIF API（step1）
- allergen.org（step2_1）
- DeepSeek API（step2_2）
- AWS GBIF Open Data（step3）
- Google Earth Engine（step6）

---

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
- 输出：`data/GEE/*.parquet`
- 进度：`data/.logs/step6_fetch_GSE_progress.csv`（文件名保留了历史命名）

运行：

```bash
python datapreparation/step6_fetch_GEE.py
```

### Step7: GEE 结果质量筛选与合并

- 脚本：`step7_after_GEE.py`
- 输入：`data/GEE/*.parquet`、`data/GBIF_format/*.parquet`
- 输出：`data/GBIF_after_GEE/*.parquet`

运行：

```bash
python datapreparation/step7_after_GEE.py
```

### Step8: GEE 后空间稀疏化

- 脚本：`step8_spThin.R`
- 输入：`data/GBIF_after_GEE/*.parquet`
- 输出：`data/GBIF_spThin/*.parquet`
- 说明：每个输入文件内部按物种记录数排序，仅对前 1% 物种串行执行 `spThin`；重复坐标先折叠为一条代表记录。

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

---

## 测试与检查脚本

- `tests/test_step6_composite.py`：真实调用 GEE，验证若干点位的采样值（需要先完成 GEE 认证）。
- `tests/test_step5_inspect.py`、`tests/test_step6_inspect.py`：结果检查脚本，不是标准单元测试。

---

## Docker

仓库提供了 `Dockerfile`（基于 `autogluon/autogluon:1.3.1-cpu-framework-ubuntu22.04-py3.11`，并安装 R 4.5 前缀版本及 SSH 服务）。

示例：

```bash
docker build -t mapping:latest .
docker run -it --rm -p 2222:22 mapping:latest
```

---

## 重要数据约定

本仓库处理国家/地区编码时，`"NA"` 可能是 Namibia 的合法 ISO 代码，不一定是缺失值。读写国家代码表时请显式控制缺失值策略，避免把 `"NA"` 误删。
