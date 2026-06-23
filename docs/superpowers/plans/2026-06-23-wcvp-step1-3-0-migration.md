# WCVP Step1_3_0 Migration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move the WCVP/GIFT preprocessing workflow into `datapreparation/step1_3_0_wcvp/` with all inputs and outputs under `sync/step1_3_0_wcvp/`, then update downstream `step1_3_combine_species.py` to read the new output path.

**Architecture:** Keep the approved four independent sub-step scripts and preserve their output schemas. Treat `sync/step1_3_0_wcvp/` as the only official data directory for WCVP raw files, GIFT helper caches, intermediate CSVs, and final GBIF-resolved WCVP output. Update moved scripts to satisfy `datapreparation/` module rules, especially top Chinese comment blocks and module-level configurable constants.

**Tech Stack:** Python, pandas, pygbif, tenacity, R, GIFT, tidyverse, repository Conda environment `mapping2` for Python checks.

---

## File Structure

- Move code/docs from `sync/wcvp/` to `datapreparation/step1_3_0_wcvp/`:
  - `step1_clean_wcvp.py`: WCVP raw names cleaning and lifeform split.
  - `step2_fetch_trait_from_GIFT.R`: GIFT lifeform completion for unclassified WCVP records.
  - `step3_combine.py`: WCVP and GIFT classified result merge plus `row_hash`.
  - `step4_fetch_from_GBIF.py`: GBIF accepted speciesKey resolution.
  - `README.md`: WCVP source/data dictionary note.
  - `README_WCVP.xlsx`: WCVP official metadata workbook.
- Move data from `sync/wcvp/` and `sync/GIFT/` to `sync/step1_3_0_wcvp/`:
  - `wcvp_names.csv`
  - `trait_meta.csv`
  - `species_traits.csv`
  - `classified_lifeform_from_wcvp.csv`
  - `unclassified_lifeform_from_wcvp.csv`
  - `classified_lifeform_from_GIFT.csv`
  - `WCVP_combined.csv`
  - `selected_species_from_wcvp_and_GIFT.csv`
- Modify `datapreparation/step1_3_combine_species.py` so `WCVP_INPUT` points at `sync/step1_3_0_wcvp/selected_species_from_wcvp_and_GIFT.csv`.
- Do not touch unrelated local changes such as `sync.ffs_gui`.

---

### Task 1: Move Files Into The New Layout

**Files:**
- Create directory: `datapreparation/step1_3_0_wcvp/`
- Create directory: `sync/step1_3_0_wcvp/`
- Move from: `sync/wcvp/*`
- Move from: `sync/GIFT/species_traits.csv`
- Move from: `sync/GIFT/trait_meta.csv`

- [ ] **Step 1: Confirm source files exist**

Run:

```bash
find sync/wcvp sync/GIFT -maxdepth 1 -type f -printf '%p\n' | sort
```

Expected output includes exactly these files:

```text
sync/GIFT/species_traits.csv
sync/GIFT/trait_meta.csv
sync/wcvp/README.md
sync/wcvp/README_WCVP.xlsx
sync/wcvp/WCVP_combined.csv
sync/wcvp/classified_lifeform_from_GIFT.csv
sync/wcvp/classified_lifeform_from_wcvp.csv
sync/wcvp/selected_species_from_wcvp_and_GIFT.csv
sync/wcvp/step1_clean_wcvp.py
sync/wcvp/step2_fetch_trait_from_GIFT.R
sync/wcvp/step3_combine.py
sync/wcvp/step4_fetch_from_GBIF.py
sync/wcvp/unclassified_lifeform_from_wcvp.csv
sync/wcvp/wcvp_names.csv
```

- [ ] **Step 2: Create destination directories**

Run:

```bash
mkdir -p datapreparation/step1_3_0_wcvp sync/step1_3_0_wcvp
```

Expected: command exits with status 0.

- [ ] **Step 3: Move WCVP code and documentation**

Run:

```bash
git mv sync/wcvp/step1_clean_wcvp.py datapreparation/step1_3_0_wcvp/step1_clean_wcvp.py
git mv sync/wcvp/step2_fetch_trait_from_GIFT.R datapreparation/step1_3_0_wcvp/step2_fetch_trait_from_GIFT.R
git mv sync/wcvp/step3_combine.py datapreparation/step1_3_0_wcvp/step3_combine.py
git mv sync/wcvp/step4_fetch_from_GBIF.py datapreparation/step1_3_0_wcvp/step4_fetch_from_GBIF.py
git mv sync/wcvp/README.md datapreparation/step1_3_0_wcvp/README.md
git mv sync/wcvp/README_WCVP.xlsx datapreparation/step1_3_0_wcvp/README_WCVP.xlsx
```

Expected: each command exits with status 0.

- [ ] **Step 4: Move WCVP data and GIFT helper caches**

Run:

```bash
git mv sync/wcvp/wcvp_names.csv sync/step1_3_0_wcvp/wcvp_names.csv
git mv sync/wcvp/classified_lifeform_from_wcvp.csv sync/step1_3_0_wcvp/classified_lifeform_from_wcvp.csv
git mv sync/wcvp/unclassified_lifeform_from_wcvp.csv sync/step1_3_0_wcvp/unclassified_lifeform_from_wcvp.csv
git mv sync/wcvp/classified_lifeform_from_GIFT.csv sync/step1_3_0_wcvp/classified_lifeform_from_GIFT.csv
git mv sync/wcvp/WCVP_combined.csv sync/step1_3_0_wcvp/WCVP_combined.csv
git mv sync/wcvp/selected_species_from_wcvp_and_GIFT.csv sync/step1_3_0_wcvp/selected_species_from_wcvp_and_GIFT.csv
git mv sync/GIFT/trait_meta.csv sync/step1_3_0_wcvp/trait_meta.csv
git mv sync/GIFT/species_traits.csv sync/step1_3_0_wcvp/species_traits.csv
```

Expected: each command exits with status 0.

- [ ] **Step 5: Remove empty deprecated directories if they are empty**

Run:

```bash
rmdir sync/wcvp sync/GIFT
```

Expected: command exits with status 0. If either directory is not empty, inspect it with `find sync/wcvp sync/GIFT -maxdepth 1 -print` and do not delete unexpected files.

- [ ] **Step 6: Inspect move status**

Run:

```bash
git status --short
```

Expected: moved files are shown as renames or delete/add pairs. `sync.ffs_gui` may remain as an unrelated modified file and must not be staged or reverted.

---

### Task 2: Update `step1_clean_wcvp.py` For The New Datapreparation Location

**Files:**
- Modify: `datapreparation/step1_3_0_wcvp/step1_clean_wcvp.py`

- [ ] **Step 1: Replace the top module documentation with a Chinese comment block**

Edit the top of `datapreparation/step1_3_0_wcvp/step1_clean_wcvp.py` so it begins with this exact block before imports:

```python
# 清洗 WCVP 植物名称数据并按生活型拆分。
#
# 核心流程：
# 1. 读取 sync/step1_3_0_wcvp/wcvp_names.csv。
# 2. 仅保留配置的 taxon_status 记录，默认 Accepted。
# 3. 保留 family、genus、taxon_name、lifeform_description 四列。
# 4. 根据目标生活型关键词拆分为已分类和未分类两份结果。
#
# 参考文档：
# - datapreparation/step1_3_0_wcvp/README.md
# - datapreparation/step1_3_0_wcvp/README_WCVP.xlsx
#
# 输入：
# - sync/step1_3_0_wcvp/wcvp_names.csv
#
# 输出：
# - sync/step1_3_0_wcvp/classified_lifeform_from_wcvp.csv
# - sync/step1_3_0_wcvp/unclassified_lifeform_from_wcvp.csv
#
# 需配置参数：
# - WCVP_NAMES_PATH、WCVP_OUTPUT_DIR、VALID_TAXON_STATUSES、
#   TARGET_LIFEFORM_KEYWORDS。
# =================================================================================================
```

Expected: the file no longer starts with a triple-quoted module docstring.

- [ ] **Step 2: Update path constants**

Set the path constants to:

```python
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "sync" / "step1_3_0_wcvp"
WCVP_NAMES_PATH = DATA_DIR / "wcvp_names.csv"
WCVP_OUTPUT_DIR = DATA_DIR
```

Expected: `DATA_DIR = Path(__file__).resolve().parent` is removed.

- [ ] **Step 3: Preserve CSV reading behavior**

Confirm the `pd.read_csv()` call still uses:

```python
wcvp_df = pd.read_csv(
    WCVP_NAMES_PATH,
    sep="|",
    encoding="utf-8",
    quoting=csv.QUOTE_NONE,
    low_memory=False,
)
```

Expected: there is no new broad `dropna()` or default missing-value policy change beyond the existing `dropna(subset=["family", "genus", "taxon_name"])`.

- [ ] **Step 4: Run Python syntax check for this file**

Run:

```bash
conda run -n mapping2 python -m py_compile datapreparation/step1_3_0_wcvp/step1_clean_wcvp.py
```

Expected: command exits with status 0.

- [ ] **Step 5: Commit this isolated script update**

Run:

```bash
git add datapreparation/step1_3_0_wcvp/step1_clean_wcvp.py
git commit -m "refactor: move wcvp cleaning step"
```

Expected: commit succeeds. If Task 1 file moves are not yet committed, include only the moved file path in this commit and leave other moved files unstaged.

---

### Task 3: Update `step2_fetch_trait_from_GIFT.R` Paths And Local Cache Handling

**Files:**
- Modify: `datapreparation/step1_3_0_wcvp/step2_fetch_trait_from_GIFT.R`

- [ ] **Step 1: Replace the top comment with a datapreparation-compliant Chinese block**

Keep the shebang as the first line, then place this block immediately after it:

```r
#!/usr/bin/env Rscript

# =================================================================================================
# 为 WCVP 未分类物种从 GIFT 数据补全生长型。
#
# 核心流程：
# 1. 读取 sync/step1_3_0_wcvp/unclassified_lifeform_from_wcvp.csv。
# 2. 标准化 WCVP 物种名并与 GIFT 物种名精确匹配。
# 3. 优先读取本地 species_traits.csv 和 trait_meta.csv；缺失时再调用 GIFT API。
# 4. 筛选 Growth_form_1 为 tree、shrub、herb 的记录并输出。
#
# 参考文档：
# - GIFT R package
# - datapreparation/step1_3_0_wcvp/README.md
#
# 输入：
# - sync/step1_3_0_wcvp/unclassified_lifeform_from_wcvp.csv
# - sync/step1_3_0_wcvp/trait_meta.csv
# - sync/step1_3_0_wcvp/species_traits.csv
#
# 输出：
# - sync/step1_3_0_wcvp/classified_lifeform_from_GIFT.csv
#
# 需配置参数：
# - TRAIT_IDS、INPUT_PATH、TRAIT_META_PATH、SPECIES_TRAITS_PATH、OUTPUT_PATH。
# =================================================================================================
```

Expected: old `data/wcvp` and `data/GIFT` comments are removed.

- [ ] **Step 2: Convert script parameters to uppercase constants**

Replace the existing lowercase parameter block:

```r
trait_ids       <- "1.2.1"
input_path      <- "data/wcvp/unclassified_lifeform_from_wcvp.csv"
trait_meta_path <- "data/GIFT/trait_meta.csv"
output_path     <- "data/wcvp/classified_lifeform_from_GIFT.csv"
```

with:

```r
TRAIT_IDS <- "1.2.1"
INPUT_PATH <- "sync/step1_3_0_wcvp/unclassified_lifeform_from_wcvp.csv"
TRAIT_META_PATH <- "sync/step1_3_0_wcvp/trait_meta.csv"
SPECIES_TRAITS_PATH <- "sync/step1_3_0_wcvp/species_traits.csv"
OUTPUT_PATH <- "sync/step1_3_0_wcvp/classified_lifeform_from_GIFT.csv"
```

Expected: all later references use the uppercase constants.

- [ ] **Step 3: Add a local trait source helper**

Insert this helper after `collapse_trait_values <- function(values) { ... }`:

```r
load_growth_form_traits <- function(species_traits_path, trait_ids, matched_species) {
  required_columns <- c("species_name", "Growth_form_1")

  if (file.exists(species_traits_path)) {
    local_traits <- read_csv(species_traits_path, show_col_types = FALSE)
    missing_columns <- setdiff(required_columns, names(local_traits))

    if (length(missing_columns) == 0) {
      message(glue::glue("Using local GIFT species traits: {species_traits_path}"))
      return(
        matched_species |>
          select(species_name, work_ID, gift_species, gift_author, matched, resolved, accepted) |>
          left_join(local_traits, by = "species_name")
      )
    }

    message(glue::glue(
      "Local species_traits.csv missing columns: {str_c(missing_columns, collapse = ', ')}; falling back to GIFT_traits()."
    ))
  }

  trait_values <- GIFT_traits(trait_IDs = trait_ids) |>
    as_tibble() |>
    mutate(work_ID = as.character(work_ID)) |>
    semi_join(distinct(matched_species, work_ID), by = "work_ID") |>
    pivot_longer(
      matches("^(trait_value|agreement|cv|n|references)_"),
      names_to = c(".value", "trait_ID"),
      names_pattern = "^(trait_value|agreement|cv|n|references)_(.+)$"
    ) |>
    distinct(work_ID, trait_ID, trait_value)

  matched_species |>
    select(species_name, work_ID, gift_species, gift_author, matched, resolved, accepted) |>
    left_join(trait_values, by = "work_ID")
}
```

Expected: the helper returns rows keyed by `species_name` with `Growth_form_1` available when local cache is usable.

- [ ] **Step 4: Update output directory and trait metadata loading**

Replace:

```r
dir.create(dirname(output_path), recursive = TRUE, showWarnings = FALSE)

if (!file.exists(trait_meta_path)) {
  GIFT_traits_meta() %>% write_csv(trait_meta_path, na = "")
}

trait_meta <- read_csv(trait_meta_path, show_col_types = FALSE) %>%
  filter(Lvl3 %in% trait_ids) %>%
  select(trait_ID = Lvl3, trait_name = Trait2)
```

with:

```r
dir.create(dirname(OUTPUT_PATH), recursive = TRUE, showWarnings = FALSE)

if (!file.exists(TRAIT_META_PATH)) {
  GIFT_traits_meta() |> write_csv(TRAIT_META_PATH, na = "")
}

trait_meta <- read_csv(TRAIT_META_PATH, show_col_types = FALSE) |>
  filter(Lvl3 %in% TRAIT_IDS) |>
  select(trait_ID = Lvl3, trait_name = Trait2)
```

Expected: no `trait_meta_path` or `trait_ids` references remain.

- [ ] **Step 5: Update WCVP input loading**

Replace:

```r
wcvp_species <- prepare_wcvp_species(input_path)
```

with:

```r
wcvp_species <- prepare_wcvp_species(INPUT_PATH)
```

Expected: no `input_path` references remain.

- [ ] **Step 6: Replace online-only trait join with local-cache-aware join**

Replace the existing `trait_values <- ...` block and the following `traits_by_species <- matched_species %>% ...` block with:

```r
traits_by_species <- load_growth_form_traits(
  species_traits_path = SPECIES_TRAITS_PATH,
  trait_ids = TRAIT_IDS,
  matched_species = matched_species
) |>
  left_join(trait_meta, by = "trait_ID") |>
  mutate(
    trait_name = if_else(is.na(trait_name) & !is.na(Growth_form_1), "Growth_form_1", trait_name),
    trait_value = coalesce(trait_value, Growth_form_1)
  ) |>
  summarise(
    trait_value = collapse_trait_values(trait_value),
    .by = c(species_name, work_ID, gift_species, gift_author,
            matched, resolved, accepted, trait_name)
  ) |>
  pivot_wider(names_from = trait_name, values_from = trait_value)
```

Expected: output still exposes `Growth_form_1` for the final `lifeform_category = Growth_form_1` select.

- [ ] **Step 7: Update output write**

Replace:

```r
write_csv(filtered_result, output_path, na = "")
```

with:

```r
write_csv(filtered_result, OUTPUT_PATH, na = "")
```

Expected: no lowercase path constants remain.

- [ ] **Step 8: Run R parse check without executing network code**

Run:

```bash
Rscript -e "parse(file = 'datapreparation/step1_3_0_wcvp/step2_fetch_trait_from_GIFT.R'); cat('parse ok\n')"
```

Expected output:

```text
parse ok
```

- [ ] **Step 9: Commit this isolated R script update**

Run:

```bash
git add datapreparation/step1_3_0_wcvp/step2_fetch_trait_from_GIFT.R
git commit -m "refactor: move wcvp gift trait step"
```

Expected: commit succeeds.

---

### Task 4: Update `step3_combine.py` For The New Data Directory

**Files:**
- Modify: `datapreparation/step1_3_0_wcvp/step3_combine.py`

- [ ] **Step 1: Replace top documentation with a Chinese comment block**

Edit the top of `step3_combine.py` so it begins with:

```python
# 合并 WCVP 与 GIFT 已分类数据，生成 GBIF 验证前的中间缓存。
#
# 核心流程：
# 1. 读取 sync/step1_3_0_wcvp/classified_lifeform_from_wcvp.csv。
# 2. 读取 sync/step1_3_0_wcvp/classified_lifeform_from_GIFT.csv。
# 3. 校验列、统一 trait 字段、按 family/genus/taxon_name 去重。
# 4. 生成 row_hash 并输出 WCVP_combined.csv。
#
# 参考文档：
# - datapreparation/step1_3_0_wcvp/README.md
#
# 输入：
# - sync/step1_3_0_wcvp/classified_lifeform_from_wcvp.csv
# - sync/step1_3_0_wcvp/classified_lifeform_from_GIFT.csv
#
# 输出：
# - sync/step1_3_0_wcvp/WCVP_combined.csv
#
# 需配置参数：
# - CLASSIFIED_INPUT_PATH、GIFT_CLASSIFIED_INPUT_PATH、CACHE_PATH。
# =================================================================================================
```

Expected: old `sync/wcvp` and `data/wcvp` docstring references are removed.

- [ ] **Step 2: Update path constants**

Set the path constants to:

```python
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "sync" / "step1_3_0_wcvp"
CLASSIFIED_INPUT_PATH = DATA_DIR / "classified_lifeform_from_wcvp.csv"
GIFT_CLASSIFIED_INPUT_PATH = DATA_DIR / "classified_lifeform_from_GIFT.csv"
CACHE_PATH = DATA_DIR / "WCVP_combined.csv"
```

Expected: `DATA_DIR = Path(__file__).resolve().parent` is removed.

- [ ] **Step 3: Run Python syntax check for this file**

Run:

```bash
conda run -n mapping2 python -m py_compile datapreparation/step1_3_0_wcvp/step3_combine.py
```

Expected: command exits with status 0.

- [ ] **Step 4: Commit this isolated script update**

Run:

```bash
git add datapreparation/step1_3_0_wcvp/step3_combine.py
git commit -m "refactor: move wcvp combine step"
```

Expected: commit succeeds.

---

### Task 5: Update `step4_fetch_from_GBIF.py` For The New Data Directory

**Files:**
- Modify: `datapreparation/step1_3_0_wcvp/step4_fetch_from_GBIF.py`

- [ ] **Step 1: Replace top documentation with a Chinese comment block**

Edit the top of `step4_fetch_from_GBIF.py` so it begins with:

```python
# 从 GBIF 查询并验证 WCVP/GIFT 候选物种，生成最终 speciesKey 清单。
#
# 核心流程：
# 1. 读取 sync/step1_3_0_wcvp/WCVP_combined.csv。
# 2. 读取既有 selected_species_from_wcvp_and_GIFT.csv 中的 row_hash 以断点续传。
# 3. 并发查询 GBIF backbone/name_usage，解析 accepted speciesKey。
# 4. 将有明确 gbif_status 的结果追加写入最终 CSV。
#
# 参考文档：
# - GBIF species.name_backbone
# - GBIF species.name_usage
#
# 输入：
# - sync/step1_3_0_wcvp/WCVP_combined.csv
#
# 输出：
# - sync/step1_3_0_wcvp/selected_species_from_wcvp_and_GIFT.csv
#
# 需配置参数：
# - CACHE_PATH、OUTPUT_PATH、MAX_WORKERS。
# =================================================================================================
```

Expected: old `sync/wcvp` and `data/wcvp` docstring references are removed.

- [ ] **Step 2: Update path constants**

Set the path constants to:

```python
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "sync" / "step1_3_0_wcvp"
CACHE_PATH = DATA_DIR / "WCVP_combined.csv"
OUTPUT_PATH = DATA_DIR / "selected_species_from_wcvp_and_GIFT.csv"
```

Expected: `DATA_DIR = Path(__file__).resolve().parent` is removed.

- [ ] **Step 3: Preserve GBIF resume behavior**

Confirm `load_completed_hashes()` still reads `row_hash` from `OUTPUT_PATH`:

```python
df = pd.read_csv(output_path, usecols=["row_hash"])
return set(df["row_hash"].dropna().astype(str))
```

Expected: no schema or resume-key change is introduced.

- [ ] **Step 4: Run Python syntax check for this file**

Run:

```bash
conda run -n mapping2 python -m py_compile datapreparation/step1_3_0_wcvp/step4_fetch_from_GBIF.py
```

Expected: command exits with status 0.

- [ ] **Step 5: Commit this isolated script update**

Run:

```bash
git add datapreparation/step1_3_0_wcvp/step4_fetch_from_GBIF.py
git commit -m "refactor: move wcvp gbif step"
```

Expected: commit succeeds.

---

### Task 6: Update Downstream Candidate Species Step

**Files:**
- Modify: `datapreparation/step1_3_combine_species.py`

- [ ] **Step 1: Update the top Chinese comment block**

In `datapreparation/step1_3_combine_species.py`, replace references to:

```text
sync/wcvp/selected_species_from_wcvp_and_GIFT.csv
```

with:

```text
sync/step1_3_0_wcvp/selected_species_from_wcvp_and_GIFT.csv
```

Expected: the documented input directory matches the new WCVP output path.

- [ ] **Step 2: Update `WCVP_INPUT`**

Replace:

```python
WCVP_INPUT = PROJECT_ROOT / "sync" / "wcvp" / "selected_species_from_wcvp_and_GIFT.csv"
```

with:

```python
WCVP_INPUT = PROJECT_ROOT / "sync" / "step1_3_0_wcvp" / "selected_species_from_wcvp_and_GIFT.csv"
```

Expected: this is the only path used by `load_wcvp_data()`.

- [ ] **Step 3: Preserve WCVP loading behavior**

Confirm `load_wcvp_data()` still reads with `keep_default_na=False`:

```python
wcvp_df = pd.read_csv(
    wcvp_path,
    usecols=["family", "genus", "taxon_name", "speciesKey", "gbif_status"],
    dtype={"family": str, "genus": str, "taxon_name": str, "speciesKey": "Int64", "gbif_status": str},
    keep_default_na=False,
)
```

Expected: no missing-value behavior change is introduced.

- [ ] **Step 4: Run Python syntax check for this file**

Run:

```bash
conda run -n mapping2 python -m py_compile datapreparation/step1_3_combine_species.py
```

Expected: command exits with status 0.

- [ ] **Step 5: Commit downstream path update**

Run:

```bash
git add datapreparation/step1_3_combine_species.py
git commit -m "refactor: read wcvp output from step1_3_0"
```

Expected: commit succeeds.

---

### Task 7: Update Documentation And Check Deprecated References

**Files:**
- Modify: `datapreparation/step1_3_0_wcvp/README.md`
- Inspect: `datapreparation/step1_3_0_wcvp/README_WCVP.xlsx`
- Inspect: repository references to old paths.

- [ ] **Step 1: Update moved README path examples**

In `datapreparation/step1_3_0_wcvp/README.md`, change local examples that read files from the current directory to mention the official sync data directory. For example, use:

```r
wcvp_names <- read.table(
  "sync/step1_3_0_wcvp/wcvp_names.csv",
  sep = "|",
  header = TRUE,
  quote = "",
  fileEncoding = "UTF-8"
)
```

and:

```python
wcvp_names = pd.read_csv(
    "sync/step1_3_0_wcvp/wcvp_names.csv",
    sep="|",
    encoding="utf-8",
    quoting=csv.QUOTE_NONE,
)
```

Expected: README no longer implies `wcvp_names.csv` lives next to the README.

- [ ] **Step 2: Search for deprecated official paths**

Run:

```bash
rg -n "sync/wcvp|sync/GIFT|data/wcvp|data/GIFT" datapreparation docs sync README.md -S
```

Expected: no matches in active scripts. Matches in design/plan documents are acceptable only when they describe old deprecated paths.

- [ ] **Step 3: Confirm new path references**

Run:

```bash
rg -n "step1_3_0_wcvp" datapreparation docs -S
```

Expected: matches include the four moved scripts, the moved README, `step1_3_combine_species.py`, the design doc, and this plan.

- [ ] **Step 4: Commit documentation updates**

Run:

```bash
git add datapreparation/step1_3_0_wcvp/README.md
git commit -m "docs: update wcvp step paths"
```

Expected: commit succeeds if README changed. If README already has no path examples requiring change, skip this commit and state that no README commit was needed.

---

### Task 8: Final Verification

**Files:**
- Verify Python scripts in `datapreparation/step1_3_0_wcvp/`
- Verify `datapreparation/step1_3_combine_species.py`
- Verify R parse for `datapreparation/step1_3_0_wcvp/step2_fetch_trait_from_GIFT.R`

- [ ] **Step 1: Run Python compile check**

Run:

```bash
conda run -n mapping2 python -m py_compile \
  datapreparation/step1_3_0_wcvp/step1_clean_wcvp.py \
  datapreparation/step1_3_0_wcvp/step3_combine.py \
  datapreparation/step1_3_0_wcvp/step4_fetch_from_GBIF.py \
  datapreparation/step1_3_combine_species.py
```

Expected: command exits with status 0.

- [ ] **Step 2: Run Ruff on changed Python files**

Run:

```bash
conda run -n mapping2 python -m ruff check \
  datapreparation/step1_3_0_wcvp/step1_clean_wcvp.py \
  datapreparation/step1_3_0_wcvp/step3_combine.py \
  datapreparation/step1_3_0_wcvp/step4_fetch_from_GBIF.py \
  datapreparation/step1_3_combine_species.py
```

Expected output includes:

```text
All checks passed!
```

- [ ] **Step 3: Run R parse check**

Run:

```bash
Rscript -e "parse(file = 'datapreparation/step1_3_0_wcvp/step2_fetch_trait_from_GIFT.R'); cat('parse ok\n')"
```

Expected output:

```text
parse ok
```

- [ ] **Step 4: Verify downstream input file exists**

Run:

```bash
test -f sync/step1_3_0_wcvp/selected_species_from_wcvp_and_GIFT.csv
```

Expected: command exits with status 0.

- [ ] **Step 5: Verify old directories are gone or empty**

Run:

```bash
find sync/wcvp sync/GIFT -maxdepth 1 -print
```

Expected: command fails because both directories no longer exist, or prints only directory names if removal was intentionally deferred. If any regular files remain there, inspect before finalizing.

- [ ] **Step 6: Inspect final status**

Run:

```bash
git status --short
```

Expected: only intentional migration changes remain staged/committed. `sync.ffs_gui` may remain modified and unrelated.

- [ ] **Step 7: Final Python completion review**

Review changed Python files:

```text
datapreparation/step1_3_0_wcvp/step1_clean_wcvp.py
datapreparation/step1_3_0_wcvp/step3_combine.py
datapreparation/step1_3_0_wcvp/step4_fetch_from_GBIF.py
datapreparation/step1_3_combine_species.py
```

Confirm:

- Top Chinese comment blocks match actual inputs and outputs.
- Module-level configurable constants are uppercase and grouped near the top.
- No old official paths remain.
- No unrelated refactors were introduced.
- WCVP CSV reading still preserves the repository's `"NA"` policy where relevant.

- [ ] **Step 8: Final commit if needed**

If any final verification fixes were made, run:

```bash
git add datapreparation/step1_3_0_wcvp datapreparation/step1_3_combine_species.py sync/step1_3_0_wcvp
git commit -m "refactor: migrate wcvp preprocessing step"
```

Expected: commit succeeds. If all previous task commits already captured the work, no final commit is needed.

---

## Self-Review Notes

- Spec coverage: This plan covers code migration, data migration, GIFT helper cache migration, downstream path update, top Chinese comment blocks, local GIFT cache behavior, and verification.
- Placeholder scan: No unfinished placeholder markers or undefined later work remains in the plan.
- Type and name consistency: The approved directory name is consistently `step1_3_0_wcvp`; the downstream final WCVP filename remains `selected_species_from_wcvp_and_GIFT.csv`; the candidate species output remains `sync/step1_3_combine_species/candidate_species.parquet`.
