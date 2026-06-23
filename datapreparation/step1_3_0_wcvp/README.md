# WCVP（世界维管植物名录）数据库使用说明

**适用对象**：初级植物学助理研究员、植物分类学与生物地理学数据分析人员  
**数据来源**：英国皇家植物园（Kew Gardens）  
**当前版本**：Version 15（提取日期：2026 年 1 月 6 日）

## 第一部分：数据集基本概述

WCVP（World Checklist of Vascular Plants）是目前全球权威且更新及时的维管植物名录数据库之一。它不仅整合了植物的接受名与同物异名，还提供了符合国际标准的地理分布数据。

**核心格式警告（导入数据前必读）**

本数据集的所有表格文件并未采用常见的逗号分隔，而是采用管道符 `|` 作为列分隔符，且文本编码格式必须指定为 `UTF-8`。如果在导入数据（如 Excel、R 或 Python）时未设置这两个参数，会导致严重的数据错位和乱码。

## 第二部分：核心数据文件与读取方法

本数据集主要由两个核心文件构成。以下提供了在 R 和 Python 中的标准读取代码，可直接复制使用。

### 1. 植物名录表（`checklist_names.txt` 或 `wcvp_names.csv`）

- **规模**：1,441,152 行 × 31 列
- **用途**：查询植物学名、分类层级、命名人及异名关系
- **R 语言读取**：

```r
wcvp_names <- read.table(
  "sync/step1_3_0_wcvp/wcvp_names.csv",
  sep = "|",
  header = TRUE,
  quote = "",
  fill = TRUE,
  encoding = "UTF-8"
)
```

- **Python（Pandas）读取**：

```python
import pandas as pd

wcvp_names = pd.read_csv(
    "sync/step1_3_0_wcvp/wcvp_names.csv",
    sep="|",
    quoting=3,
    encoding="UTF-8",
)
```

### 2. 地理分布表（`checklist_distribution.txt` 或 `wcvp_distribution.csv`）

- **规模**：1,986,879 行 × 11 列
- **用途**：查询植物在全球的分布情况，采用 TDWG（国际分类学数据库工作组）标准划定的三级地理区域
- **R 语言读取**：

```r
wcvp_dist <- read.table(
  "wcvp_distribution.csv",
  sep = "|",
  header = TRUE,
  quote = "",
  fill = TRUE,
  encoding = "UTF-8"
)
```

## 第三部分：植物名录表（`wcvp_names`）字段数据字典

`wcvp_names` 是整个数据库的核心表。为了便于理解，我们将全部 31 个字段划分为六大功能模块，便于日常数据清洗和分类学考证时查阅。

### 模块一：核心标识符（Identifiers）

用于在数据库内或跨平台唯一锁定某一种植物。

- **`plant_name_id`**：**最核心主键**。WCVP 分配的植物名称唯一标识符
- **`ipni_id`**：国际植物名称索引（IPNI）标识符。若为空，说明该名称尚未在 IPNI 建档
- **`powo_id`**：“世界植物在线”（POWO）数据库标识符，可用于拼接 POWO 网址查看植物详情

### 模块二：分类层级与学名构成（Taxonomy & Nomenclature）

记录植物的完整学名及其拆解部分。

- **`family`**：科名（本名录记录的最高分类阶元）
- **`taxon_rank`**：分类阶元（如 Genus、Species、Subspecies 等）
- **`genus_hybrid`**：属级杂交标记（如 `×` 表示杂交属，`+` 表示嵌合体）
- **`genus`**：属名
- **`species_hybrid`**：种级杂交标记（如 `×`）
- **`species`**：种加词
- **`infraspecific_rank`**：种下阶元缩写（如 `subsp.`、`var.`、`f.`）
- **`infraspecies`**：种下加词
- **`taxon_name`**：**完整拉丁学名**（自动拼接好的属名、种加词、种下加词，不含命名人）

### 模块三：接受状态与异名关系（Status & Synonymy）

这是解决“同物异名”问题的关键模块，也是分类学研究的基础。

- **`taxon_status`**：名称有效状态
  - `Accepted`：接受名（当前有效的正式学名）
  - `Synonym`：同物异名（废弃或并入其他物种的曾用名）
  - `Unplaced`：暂未确定归属的名称
  - `Invalid` / `Illegitimate`：无效或不合法的名称
- **`accepted_plant_name_id`**：**当前接受名的 ID**。如果是异名，该字段会指向其真正的接受名；如果是接受名本身，则等于它自己的 ID
- **`basionym_plant_name_id`**：基名 ID，指向该植物历史上最早发表时的原始名称
- **`parent_plant_name_id`**：父级分类单元 ID（例如“种”的父级指向其所属的“属”）
- **`homotypic_synonym`**：同模异名标志（是否基于同一份模式标本）
- **`replaced_synonym_author`**：被替代同物异名的作者

### 模块四：命名人与文献发表信息（Authorship & Publication）

记录植物的发现者及首次文献记录。

- **`parenthetical_author`**：括号命名人（最早命名该植物的学者，通常因属级变动被放在括号内）
- **`primary_author`**：主要命名人（进行新组合定名的学者）
- **`publication_author`**：文献发表作者
- **`taxon_authors`**：**完整命名人缩写**（括号命名人 + 主要命名人）
- **`place_of_pub`**：首次发表该学名的学术期刊或书籍名称
- **`volume_and_page`**：卷号与页码
- **`first_published`**：首次公开发表的年份
- **`nomenclatural_remarks`**：命名学备注（分类学家留下的特殊注释）

### 模块五：生境与基础生物特征（Biology & Geography）

- **`lifeform_description`**：生活型描述（如 Tree、Shrub、Herb、Epiphyte）
- **`climate_description`**：气候描述（该植物适宜生存的气候环境类型）
- **`geographic_area`**：简短的原生地理分布文字描述（详细地理信息需查阅分布表）

### 模块六：杂交与其他状态（Others）

- **`hybrid_formula`**：杂交亲本公式（如 `Species A × Species B`）
- **`reviewed`**：专家审核标记（`Y` 或 `N`，表示该科数据是否已通过同行专家正式复核）

## 第四部分：数据关联与实战应用指南

作为研究助理，通常需要将不同信息整合起来。以下是核心工作逻辑：

1. **确定唯一线索**：始终以 **`plant_name_id`** 作为串联整个数据库的唯一键。
2. **连接名录与分布（表连接 JOIN）**：如果您想分析“全球某种植物在哪些国家分布”，请先在名录表（Names）中提取目标植物的 `plant_name_id`，随后使用软件（如 SQL、R 的 `dplyr::left_join`、Pandas 的 `pd.merge`）将其与分布表（Distribution）进行连接。
3. **清洗无效数据（筛选接受名）**：在进行任何生物多样性统计、特有性分析之前，务必先过滤名录表，保留 `taxon_status == "Accepted"` 的行。否则，大量同物异名会被当作独立物种重复计算，导致物种丰度被严重高估。

## 第五部分：成果发表与数据引用

如果您在撰写论文、学术海报或公开发布的报告中使用了本提取数据，必须严格遵循学术规范，提供以下两项引用。

### 1. 数据集直接引用

> Govaerts R (ed.). 2026. WCVP: World Checklist of Vascular Plants. Facilitated by the Royal Botanic Gardens, Kew. [WWW document]. URL: <https://doi.org/10.34885/rvc3-4d77> [accessed 06 Jan 2026].

### 2. 相关学术论文引用

> Govaerts, R., Nic Lughadha, E. et al. The World Checklist of Vascular Plants, a continuously updated resource for exploring global plant diversity. *Sci Data* 8, 215 (2021). <https://doi.org/10.1038/s41597-021-00997-6>
