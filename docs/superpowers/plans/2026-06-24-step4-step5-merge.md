# Step4/Step5 Merge Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Merge the R Step4 cleaner and Python Step5 formatter into one modular R Step4 pipeline that writes final formatted yearly parquet files to `sync/step4_clean`.

**Architecture:** Keep `datapreparation/step4_clean.R` as the only public entry point, but move processing into focused R modules under `datapreparation/step4/`. Rewrite former Step5 formatting in R using `duckdb` + `DBI` with DuckDB spatial SQL, preserving the old Step5 SQL semantics for schema casts, boundary filtering, and `id` generation. Update Step6, Step7, and Step9 to read `sync/step4_clean` instead of `sync/step5_format`, and make output skipping schema-aware so old intermediate Step4 parquet files are reprocessed instead of silently reused.

**Tech Stack:** R, `renv`, `arrow`, `CoordinateCleaner`, `tidyverse`, `logger`, `checkmate`, `DBI`, R `duckdb`, DuckDB spatial, Python pytest/ruff through `conda run -n mapping2`.

---

## File Structure

Create:

- `datapreparation/step4/config.R`: Build validated config from `step4_clean.R` defaults plus `STEP4_*` environment overrides. This module exposes functions/constants only; other modules receive `config` explicitly and must not depend on file-local variables from siblings.
- `datapreparation/step4/logging.R`: Logger setup, row-count logging, schema-aware existing-output checks, safe parquet writes.
- `datapreparation/step4/inputs.R`: Candidate species loading, Step3 input parsing, year grouping, year data loading.
- `datapreparation/step4/preprocess.R`: Candidate filtering, basic field filtering, coordinate uncertainty filtering, `cc_val`.
- `datapreparation/step4/coordinate_checks.R`: `cc_aohi`, `cc_dupl`, `cc_equ`, `cc_gbif`, `cc_inst`, `cc_zero`, `cc_cen`.
- `datapreparation/step4/dataset_checks.R`: `cd_ddmm`, `cd_round`, stable dataset summary handling.
- `datapreparation/step4/format.R`: R/DuckDB implementation of former `step5_format.py`.
- `datapreparation/step4/pipeline.R`: Main yearly orchestration.
- `tests/test_step4_config.R`: R config override tests.
- `tests/test_step4_output_check.R`: R tests for schema-aware output skipping.
- `tests/test_step4_format.R`: R DuckDB spatial formatting tests.
- `tests/test_step4_small_year_output.R`: optional integration smoke script for the smallest complete production year.
- `tests/verify_step4_large_year.R`: explicit large-year comparison script.

Modify:

- `datapreparation/step4_clean.R`: Reduce to top comment, user-editable defaults, source modules, `main()`.
- `tests/test_step4_dataset_check.R`: Load new modules instead of parsing `step4_clean.R` up to main.
- `datapreparation/step6_fetch_GEE.py`: Read `sync/step4_clean`; update top Chinese comment.
- `tests/test_step6_fetch_GEE.py`: Assert new default input path.
- `datapreparation/step7_after_GEE.py`: Read `sync/step4_clean`; update top Chinese comment.
- `tests/test_step7_after_GEE.py`: Add or update a default-path assertion.
- `datapreparation/step9_tag_ecoregion.py`: Read `sync/step4_clean`; update top Chinese comment.
- `tests/test_step9_tag_ecoregion.py`: Add or update a default-path assertion.
- `renv.lock`: Add R `duckdb` if installed by `renv::install("duckdb")`.

Delete:

- `datapreparation/step5_format.py`

Do not touch existing uncommitted Step1 renames/deletions in the main worktree.

## Review-Driven Corrections

This plan incorporates the external review attached on 2026-06-24. These items are execution requirements, not optional notes:

- Finish Task 0 before writing implementation code. R `duckdb` and the DuckDB spatial extension must be loadable, or implementation stops with the concrete dependency failure.
- Use schema-aware output skipping. A readable `sync/step4_clean/global_<year>.parquet` is skipped only when its columns exactly match the final Step5-style schema. Existing old intermediate Step4 files, including files with `month`/`day` and no `id`, are deleted/reprocessed.
- Avoid the `AGENTS.md` collaboration conflict by passing `config` through function arguments. `datapreparation/step4/*.R` modules may be sourced by the entry script, but must not rely on file-local variables from sibling modules.
- Preserve former `step5_format.py` semantics by porting the same DuckDB query shape: ordered `DATA_SCHEMA` casts, `row_number() OVER () - 1`, `ST_Read`, `ST_Intersects`, country-code equality, `json_object(...)`, `md5(CAST(... AS VARCHAR))`, and the same `substr` UUID-style text `id`.
- Update currently brittle tests explicitly: migrate `tests/test_step4_dataset_check.R` away from monolith parsing, update `tests/test_step6_fetch_GEE.py` path assertions, and add Step7/Step9 default-path assertions where missing.
- Treat 2025 as the large-sample year because it is largest by existing formatted output size, not because every Step3 input file is largest.

---

### Task 0: Isolated Workspace And Dependency Baseline

**Files:**
- Read: `docs/superpowers/specs/2026-06-24-step4-step5-merge-design.md`
- Modify: `renv.lock` only if R `duckdb` is newly installed

- [ ] **Step 1: Confirm the current checkout is not already an isolated worktree**

Run:

```bash
git rev-parse --show-toplevel
git rev-parse --git-dir
git rev-parse --git-common-dir
git rev-parse --show-superproject-working-tree 2>/dev/null || true
git branch --show-current
```

Expected: `git-dir` and `git-common-dir` are both `.git` in the main checkout, and there is no superproject path.

- [ ] **Step 2: Create an implementation worktree**

Run:

```bash
git check-ignore -q .worktrees
git worktree add .worktrees/step4-step5-merge -b step4-step5-merge
```

Expected: worktree created under `.worktrees/step4-step5-merge`.

- [ ] **Step 3: Enter the worktree and confirm data isolation**

Run:

```bash
cd .worktrees/step4-step5-merge
pwd
git status --short
test ! -e sync
```

Expected: worktree path is `.worktrees/step4-step5-merge`; `sync` does not exist unless manually created later.

- [ ] **Step 4: Verify R dependency state**

Run from the worktree root:

```bash
Rscript -e "cat('duckdb=', requireNamespace('duckdb', quietly = TRUE), '\n'); cat('DBI=', requireNamespace('DBI', quietly = TRUE), '\n'); cat('arrow=', requireNamespace('arrow', quietly = TRUE), '\n'); cat('CoordinateCleaner=', requireNamespace('CoordinateCleaner', quietly = TRUE), '\n')"
```

Expected before dependency work in the current environment:

```text
duckdb= FALSE
DBI= TRUE
arrow= TRUE
CoordinateCleaner= TRUE
```

- [ ] **Step 5: Add R `duckdb` dependency if missing**

Run only if `duckdb= FALSE`:

```bash
Rscript -e "renv::install('duckdb'); renv::snapshot(prompt = FALSE)"
```

Expected: R `duckdb` installs and `renv.lock` records it as a direct project dependency.

- [ ] **Step 6: Verify R `duckdb` can load the spatial extension**

Run:

```bash
Rscript -e "con <- DBI::dbConnect(duckdb::duckdb(), dbdir = ':memory:'); on.exit(DBI::dbDisconnect(con, shutdown = TRUE)); DBI::dbExecute(con, 'INSTALL spatial'); DBI::dbExecute(con, 'LOAD spatial'); cat('duckdb spatial ok\n')"
```

Expected:

```text
duckdb spatial ok
```

- [ ] **Step 7: Commit dependency change if `renv.lock` changed**

Run:

```bash
git status --short renv.lock
git add renv.lock
git commit -m "chore: add R duckdb dependency"
```

Expected: commit only if `renv.lock` changed. If `renv.lock` did not change, skip the commit.

---

### Task 1: Step4 Config Module

**Files:**
- Create: `tests/test_step4_config.R`
- Create: `datapreparation/step4/config.R`

- [ ] **Step 1: Write the failing config override test**

Create `tests/test_step4_config.R`:

```r
Sys.setenv(TZ = "UTC")

source("datapreparation/step4/config.R")

with_env <- function(values, code) {
  old <- Sys.getenv(names(values), unset = NA_character_)
  on.exit({
    for (env_name in names(values)) {
      old_value <- old[[env_name]]
      if (is.na(old_value)) {
        Sys.unsetenv(env_name)
      } else {
        do.call(Sys.setenv, stats::setNames(list(old_value), env_name))
      }
    }
  }, add = TRUE)
  do.call(Sys.setenv, as.list(values))
  force(code)
}

make_step4_test_defaults <- function() {
  list(
    input_dir = "sync/step3_download_aws",
    output_dir = "sync/step4_clean",
    candidate_species_file = "sync/step1_3_combine_species/candidate_species.parquet",
    region_shapefile = "sync/GISData/regions/ISO3166A2_4326.shp",
    log_file = "sync/step4_clean/step4_clean.log",
    expected_continents = c("africa", "asia", "europe", "north_america", "oceania", "south_america"),
    input_file_regex = "^(.+)_([0-9]{4})\\.parquet$",
    output_file_prefix = "global",
    max_deletion_ratio = 0.5,
    max_uncertainty = 10,
    min_year = 2016L,
    max_year = 2025L,
    lon = "decimalLongitude",
    lat = "decimalLatitude",
    species_col = "species",
    dataset_col = "datasetKey",
    uncertainty_col = "coordinateUncertaintyInMeters",
    year_col = "year",
    dataset_check_min_records = 10,
    dataset_check_min_unique_coords = 4,
    aohi_taxa = c("Aves", "Insecta", "Mammalia", "Plantae"),
    aohi_buffer = 10000,
    centroids_buffer = 1000,
    centroids_test = "both",
    gbif_buffer = 1000,
    institutions_buffer = 100,
    institutions_geod = FALSE,
    institutions_verify_mltpl = 10,
    zero_buffer = 0.5
  )
}

defaults <- make_step4_test_defaults()

with_env(
  c(
    STEP4_INPUT_DIR = "/tmp/step4/input",
    STEP4_OUTPUT_DIR = "/tmp/step4/output",
    STEP4_CANDIDATE_SPECIES_FILE = "/tmp/step4/candidate.parquet",
    STEP4_REGION_SHAPEFILE = "/tmp/step4/regions.geojson",
    STEP4_LOG_FILE = "/tmp/step4/step4.log",
    STEP4_MIN_YEAR = "2020",
    STEP4_MAX_YEAR = "2021"
  ),
  {
    config <- build_step4_config(defaults)
    stopifnot(identical(config$input_dir, "/tmp/step4/input"))
    stopifnot(identical(config$output_dir, "/tmp/step4/output"))
    stopifnot(identical(config$candidate_species_file, "/tmp/step4/candidate.parquet"))
    stopifnot(identical(config$region_shapefile, "/tmp/step4/regions.geojson"))
    stopifnot(identical(config$log_file, "/tmp/step4/step4.log"))
    stopifnot(identical(config$min_year, 2020L))
    stopifnot(identical(config$max_year, 2021L))
    stopifnot("id" %in% names(config$data_schema))
    stopifnot(identical(names(config$data_schema)[1], "specieskey"))
    stopifnot(identical(tail(names(config$data_schema), 1), "id"))
  }
)

bad_defaults <- make_step4_test_defaults()
bad_defaults$min_year <- 2025L
bad_defaults$max_year <- 2024L

failed <- FALSE
tryCatch(
  build_step4_config(bad_defaults),
  error = function(err) {
    failed <<- grepl("MIN_YEAR", conditionMessage(err), fixed = TRUE)
  }
)
stopifnot(failed)
```

- [ ] **Step 2: Run the config test to verify it fails**

Run:

```bash
Rscript tests/test_step4_config.R
```

Expected: FAIL because `datapreparation/step4/config.R` does not exist.

- [ ] **Step 3: Create `config.R` with validated defaults and environment overrides**

Create `datapreparation/step4/config.R`:

```r
# =================================================================================================
# 用途：构建 Step4 清洗与格式化流程的统一配置。
# 流程：接收入口脚本默认值，读取 STEP4_* 环境变量覆盖，并校验年份、路径和输出 schema。
# 参考：docs/superpowers/specs/2026-06-24-step4-step5-merge-design.md。
# 输入：step4_clean.R 中的默认配置列表，以及可选 STEP4_* 环境变量。
# 输出：供 pipeline.R 使用的 config list。
# 参数：STEP4_INPUT_DIR、STEP4_OUTPUT_DIR、STEP4_CANDIDATE_SPECIES_FILE、STEP4_REGION_SHAPEFILE、
#       STEP4_LOG_FILE、STEP4_MIN_YEAR、STEP4_MAX_YEAR。
# 注意：环境变量只用于测试和隔离执行；生产默认值仍在 step4_clean.R 中维护。
# =================================================================================================

STEP4_DATA_SCHEMA <- c(
  specieskey = "INTEGER",
  countryCode = "VARCHAR",
  decimalLatitude = "DOUBLE",
  decimalLongitude = "DOUBLE",
  coordinateUncertaintyInMeters = "DOUBLE",
  datasetKey = "VARCHAR",
  phylum = "VARCHAR",
  class = "VARCHAR",
  order = "VARCHAR",
  family = "VARCHAR",
  genus = "VARCHAR",
  species = "VARCHAR",
  scientificName = "VARCHAR",
  year = "SMALLINT",
  id = "VARCHAR"
)

get_env_value <- function(name, default) {
  value <- Sys.getenv(name, unset = NA_character_)
  if (is.na(value) || !nzchar(value)) {
    return(default)
  }
  value
}

get_env_integer <- function(name, default) {
  value <- get_env_value(name, as.character(default))
  if (!grepl("^[0-9]{4}$", value)) {
    stop(sprintf("%s must be a four-digit year; got %s", name, value))
  }
  as.integer(value)
}

validate_year_range <- function(min_year, max_year) {
  checkmate::assert_integerish(min_year, len = 1, lower = 1000, upper = 9999, any.missing = FALSE, .var.name = "MIN_YEAR")
  checkmate::assert_integerish(max_year, len = 1, lower = 1000, upper = 9999, any.missing = FALSE, .var.name = "MAX_YEAR")
  if (as.integer(min_year) > as.integer(max_year)) {
    stop(sprintf("MIN_YEAR (%s) cannot be greater than MAX_YEAR (%s).", min_year, max_year))
  }
}

build_step4_config <- function(defaults) {
  min_year <- get_env_integer("STEP4_MIN_YEAR", defaults$min_year)
  max_year <- get_env_integer("STEP4_MAX_YEAR", defaults$max_year)
  validate_year_range(min_year, max_year)

  list(
    input_dir = get_env_value("STEP4_INPUT_DIR", defaults$input_dir),
    output_dir = get_env_value("STEP4_OUTPUT_DIR", defaults$output_dir),
    candidate_species_file = get_env_value("STEP4_CANDIDATE_SPECIES_FILE", defaults$candidate_species_file),
    region_shapefile = get_env_value("STEP4_REGION_SHAPEFILE", defaults$region_shapefile),
    log_file = get_env_value("STEP4_LOG_FILE", defaults$log_file),
    min_year = min_year,
    max_year = max_year,
    expected_continents = defaults$expected_continents,
    input_file_regex = defaults$input_file_regex,
    output_file_prefix = defaults$output_file_prefix,
    max_deletion_ratio = defaults$max_deletion_ratio,
    max_uncertainty = defaults$max_uncertainty,
    lon = defaults$lon,
    lat = defaults$lat,
    species_col = defaults$species_col,
    dataset_col = defaults$dataset_col,
    uncertainty_col = defaults$uncertainty_col,
    year_col = defaults$year_col,
    dataset_check_min_records = defaults$dataset_check_min_records,
    dataset_check_min_unique_coords = defaults$dataset_check_min_unique_coords,
    aohi_taxa = defaults$aohi_taxa,
    aohi_buffer = defaults$aohi_buffer,
    centroids_buffer = defaults$centroids_buffer,
    centroids_test = defaults$centroids_test,
    gbif_buffer = defaults$gbif_buffer,
    institutions_buffer = defaults$institutions_buffer,
    institutions_geod = defaults$institutions_geod,
    institutions_verify_mltpl = defaults$institutions_verify_mltpl,
    zero_buffer = defaults$zero_buffer,
    data_schema = STEP4_DATA_SCHEMA,
    id_column = "id",
    id_hash_function = "md5",
    country_code_column = "countryCode",
    region_country_code_field = "ISO_A2_EH",
    row_id_column = "_step5_region_filter_row_id",
    row_hash_column = "_step5_row_hash",
    duckdb_spatial_extension = "spatial"
  )
}
```

- [ ] **Step 4: Run the config test to verify it passes**

Run:

```bash
Rscript tests/test_step4_config.R
```

Expected: PASS with exit code 0.

- [ ] **Step 5: Commit config module**

Run:

```bash
git add datapreparation/step4/config.R tests/test_step4_config.R
git commit -m "refactor: add step4 configuration module"
```

Expected: commit contains only the config module and config test.

---

### Task 2: Move Existing Step4 Cleaning Logic Into Modules

**Files:**
- Create: `tests/test_step4_output_check.R`
- Create: `datapreparation/step4/logging.R`
- Create: `datapreparation/step4/inputs.R`
- Create: `datapreparation/step4/preprocess.R`
- Create: `datapreparation/step4/coordinate_checks.R`
- Create: `datapreparation/step4/dataset_checks.R`
- Modify: `tests/test_step4_dataset_check.R`

- [ ] **Step 1: Write the failing schema-aware output-check test**

Create `tests/test_step4_output_check.R`:

```r
Sys.setenv(TZ = "UTC")

suppressPackageStartupMessages({
  library(arrow)
  library(tibble)
})

source("datapreparation/step4/config.R")
source("datapreparation/step4/logging.R")

make_defaults <- function(output_dir) {
  list(
    input_dir = "sync/step3_download_aws",
    output_dir = output_dir,
    candidate_species_file = "sync/step1_3_combine_species/candidate_species.parquet",
    region_shapefile = "sync/GISData/regions/ISO3166A2_4326.shp",
    log_file = file.path(output_dir, "step4_clean.log"),
    expected_continents = c("africa", "asia", "europe", "north_america", "oceania", "south_america"),
    input_file_regex = "^(.+)_([0-9]{4})\\.parquet$",
    output_file_prefix = "global",
    max_deletion_ratio = 0.5,
    max_uncertainty = 10,
    min_year = 2020L,
    max_year = 2020L,
    lon = "decimalLongitude",
    lat = "decimalLatitude",
    species_col = "species",
    dataset_col = "datasetKey",
    uncertainty_col = "coordinateUncertaintyInMeters",
    year_col = "year",
    dataset_check_min_records = 10,
    dataset_check_min_unique_coords = 4,
    aohi_taxa = c("Aves", "Insecta", "Mammalia", "Plantae"),
    aohi_buffer = 10000,
    centroids_buffer = 1000,
    centroids_test = "both",
    gbif_buffer = 1000,
    institutions_buffer = 100,
    institutions_geod = FALSE,
    institutions_verify_mltpl = 10,
    zero_buffer = 0.5
  )
}

make_final_output <- function() {
  tibble::tibble(
    specieskey = 1L,
    countryCode = "NA",
    decimalLatitude = -22,
    decimalLongitude = 17,
    coordinateUncertaintyInMeters = NA_real_,
    datasetKey = "dataset-a",
    phylum = "Tracheophyta",
    class = "Magnoliopsida",
    order = "Testales",
    family = "Testaceae",
    genus = "GenusA",
    species = "GenusA species",
    scientificName = "GenusA species",
    year = 2020L,
    id = "01234567-89ab-cdef-0123-456789abcdef"
  )
}

tmp_dir <- tempfile("step4-output-check-")
dir.create(tmp_dir)
config <- build_step4_config(make_defaults(tmp_dir))

old_schema_file <- file.path(tmp_dir, "old-schema.parquet")
arrow::write_parquet(
  tibble::tibble(
    specieskey = 1L,
    countryCode = "NA",
    decimalLatitude = -22,
    decimalLongitude = 17,
    coordinateUncertaintyInMeters = NA_real_,
    datasetKey = "dataset-a",
    phylum = "Tracheophyta",
    class = "Magnoliopsida",
    order = "Testales",
    family = "Testaceae",
    genus = "GenusA",
    species = "GenusA species",
    scientificName = "GenusA species",
    year = 2020L,
    month = 1L,
    day = 1L
  ),
  old_schema_file
)
stopifnot(identical(check_output_file(old_schema_file, config$data_schema), "reprocess"))
stopifnot(!file.exists(old_schema_file))

valid_file <- file.path(tmp_dir, "valid.parquet")
arrow::write_parquet(make_final_output(), valid_file)
stopifnot(identical(check_output_file(valid_file, config$data_schema), "skip"))
stopifnot(file.exists(valid_file))
```

- [ ] **Step 2: Run output-check test to verify it fails**

Run:

```bash
Rscript tests/test_step4_output_check.R
```

Expected: FAIL because `datapreparation/step4/logging.R` does not exist.

- [ ] **Step 3: Update dataset-check test to load modules**

Replace the `load_step4_definitions()` helper in `tests/test_step4_dataset_check.R` with:

```r
load_step4_definitions <- function() {
  Sys.setenv(TZ = "UTC")

  suppressPackageStartupMessages({
    library(CoordinateCleaner)
    library(tidyverse)
    library(glue)
    library(logger)
    library(checkmate)
  })

  source("datapreparation/step4/config.R")
  source("datapreparation/step4/logging.R")
  source("datapreparation/step4/dataset_checks.R")
}
```

Update calls from `load_step4_definitions(path)` to `load_step4_definitions()`. Remove the `paths <- c(...)` loop and call the two assertions once:

```r
assert_cd_round_by_dataset_uses_stable_summary_schema()
assert_dataset_check_preserves_cd_round_error_group()
```

Change both assertion function signatures to take no `path` parameter and remove `path` from their failure messages. This removes the current broken `datapreparation_v2/step4_clean_v2.R` reference and stops parsing `step4_clean.R` by looking for `Start GBIF cleaning`.

- [ ] **Step 4: Run dataset-check test to verify it fails**

Run:

```bash
Rscript tests/test_step4_dataset_check.R
```

Expected: FAIL because `datapreparation/step4/dataset_checks.R` does not exist.

- [ ] **Step 5: Create `logging.R` with schema-aware skipping**

Move these functions from the original `step4_clean.R` into `datapreparation/step4/logging.R`, replacing `check_output_file()` with a schema-aware version:

- `check_output_file`
- `log_filter_step`
- `write_parquet_safely`

Add this top Chinese comment block:

```r
# =================================================================================================
# 用途：提供 Step4 日志、输出检查和安全 parquet 写出工具。
# 流程：初始化日志后，各模块调用行数变化日志；写出时先写临时 parquet，再原子替换目标文件。
# 参考：datapreparation/step4_clean.R 历史实现。
# 输入：输出路径、处理前后行数和待写数据框。
# 输出：日志文件与最终 parquet 文件。
# 参数：config$log_file、config$max_deletion_ratio。
# 注意：只有列名完全等于最终 schema 的已有 parquet 才跳过；旧 Step4 中间 schema 会被删除重跑。
# =================================================================================================
```

`check_output_file()` must use this signature and behavior:

```r
check_output_file <- function(path, expected_schema) {
  if (!file.exists(path)) {
    return("not_found")
  }

  tryCatch(
    {
      data <- arrow::read_parquet(path)
      expected_columns <- names(expected_schema)
      actual_columns <- names(data)
      if (!identical(actual_columns, expected_columns)) {
        logger::log_warn(
          "Existing output has stale schema and will be reprocessed: {path}. Columns: {paste(actual_columns, collapse = ', ')}"
        )
        file.remove(path)
        return("reprocess")
      }
      if (nrow(data) == 0) {
        logger::log_info("Valid empty final output; skip: {path}")
        return("skip")
      }
      logger::log_info("Valid final output; skip: {path}")
      return("skip")
    },
    error = function(e) {
      logger::log_warn("Output file read failed (corrupt): {path}. Error: {e$message}")
      file.remove(path)
      return("reprocess")
    }
  )
}
```

Also add:

```r
configure_step4_logging <- function(log_file) {
  dir.create(dirname(log_file), showWarnings = FALSE, recursive = TRUE)
  logger::log_appender(logger::appender_tee(log_file))
}
```

- [ ] **Step 6: Create `inputs.R`**

Move these functions from the original `step4_clean.R` into `datapreparation/step4/inputs.R`, replacing global constants with `config` arguments where needed:

- `load_candidate_species_keys(candidate_file)`
- `parse_input_file_info(parquet_files, expected_continents, min_year, max_year, input_file_regex)`
- `build_year_file_groups(parquet_files, expected_continents, min_year, max_year, input_file_regex)`
- `format_year_range_label(min_year, max_year)`
- `filter_file_info_by_year(file_info, min_year, max_year)`
- `load_year_data(year, year_files)`
- `column_has_nonempty_values(x)`
- `validate_module_input_columns(df, required_cols, context)`

Add this top Chinese comment block:

```r
# =================================================================================================
# 用途：读取 Step4 输入并按年份组织 Step3 大洲 parquet。
# 流程：读取候选 speciesKey，解析 [continent]_[year].parquet，校验年份完整性，再合并年度输入。
# 参考：datapreparation/step4_clean.R 历史实现。
# 输入：sync/step3_download_aws/*.parquet 与 candidate_species.parquet。
# 输出：候选 speciesKey 向量、年度文件分组和年度 tibble。
# 参数：config$input_dir、config$expected_continents、config$min_year、config$max_year。
# 注意：只解析文件名中的大洲和年份，不修改 Step3 输入文件。
# =================================================================================================
```

- [ ] **Step 7: Create `preprocess.R`**

Move these functions from the original `step4_clean.R` into `datapreparation/step4/preprocess.R` without behavior changes:

- `filter_by_species_key`
- `prepare_input`

Add this top Chinese comment block:

```r
# =================================================================================================
# 用途：执行 Step4 年度数据的候选物种过滤和基础坐标预处理。
# 流程：按 speciesKey 保留候选物种，过滤缺失关键字段和高不确定性坐标，再运行 cc_val。
# 参考：CoordinateCleaner::cc_val。
# 输入：年度合并后的 Step3 记录和候选 speciesKey。
# 输出：通过基础预处理的 tibble。
# 参数：config$max_uncertainty、config$lon、config$lat、config$species_col。
# 注意：兼容 specieskey 与 speciesKey 两种上游列名。
# =================================================================================================
```

- [ ] **Step 8: Create `coordinate_checks.R`**

Move these functions from the original `step4_clean.R` into `datapreparation/step4/coordinate_checks.R`, replacing default values that used global constants with explicit parameters passed from `pipeline.R`:

- `run_serial_cleaning_step`
- `run_cc_aohi`
- `run_cc_dupl`
- `run_cc_equ`
- `run_cc_gbif`
- `run_cc_inst`
- `run_cc_zero`
- `run_cc_cen`
- `run_coordinate_cleaning_pipeline`

Add this top Chinese comment block:

```r
# =================================================================================================
# 用途：执行 CoordinateCleaner 独立坐标检查。
# 流程：按固定顺序运行 cc_aohi、cc_dupl、cc_equ、cc_gbif、cc_inst、cc_zero、cc_cen。
# 参考：CoordinateCleaner reference manual。
# 输入：基础预处理后的年度坐标记录。
# 输出：剔除可疑坐标后的 tibble。
# 参数：AOHI、centroid、GBIF、institution、zero coordinate 等 buffer 和字段名。
# 注意：不执行 cc_sea 或 cc_coun；国家/地区边界过滤在 format.R 中完成。
# =================================================================================================
```

- [ ] **Step 9: Create `dataset_checks.R`**

Move these functions from the original `step4_clean.R` into `datapreparation/step4/dataset_checks.R` without behavior changes:

- `dataset_summary_to_flags`
- `log_dataset_flag_summary`
- `combine_dataset_test_flags`
- `build_undetermined_cd_round_summary`
- `build_cd_round_summary`
- `run_cd_round_single_dataset`
- `run_cd_round_by_dataset`
- `run_dataset_check`

Add this top Chinese comment block:

```r
# =================================================================================================
# 用途：执行 Step4 dataset-level 坐标模式异常检查。
# 流程：对满足记录数阈值的 datasetKey 运行 cd_ddmm，并对唯一坐标充足的数据集运行 cd_round。
# 参考：CoordinateCleaner::cd_ddmm 与 CoordinateCleaner::cd_round。
# 输入：坐标清洗后的年度记录。
# 输出：删除明确失败 datasetKey 后的 tibble；未定结果保留。
# 参数：config$dataset_check_min_records、config$dataset_check_min_unique_coords。
# 注意：保留 CoordinateCleaner 3.0.1 在退化坐标分布上报错时的 undetermined 处理。
# =================================================================================================
```

- [ ] **Step 10: Run output-check and dataset-check tests to verify they pass**

Run:

```bash
Rscript tests/test_step4_output_check.R
Rscript tests/test_step4_dataset_check.R
```

Expected: PASS with exit code 0.

- [ ] **Step 11: Commit extracted cleaning modules**

Run:

```bash
git add datapreparation/step4/logging.R datapreparation/step4/inputs.R datapreparation/step4/preprocess.R datapreparation/step4/coordinate_checks.R datapreparation/step4/dataset_checks.R tests/test_step4_output_check.R tests/test_step4_dataset_check.R
git commit -m "refactor: split step4 cleaning modules"
```

Expected: commit contains the extracted Step4 cleaning modules and updated R tests.

---

### Task 3: R DuckDB Formatting Module

**Files:**
- Create: `tests/test_step4_format.R`
- Create: `datapreparation/step4/format.R`

- [ ] **Step 1: Write the failing format-module test**

Create `tests/test_step4_format.R`:

```r
Sys.setenv(TZ = "UTC")

suppressPackageStartupMessages({
  library(arrow)
  library(DBI)
  library(duckdb)
})

source("datapreparation/step4/config.R")
source("datapreparation/step4/format.R")

write_region_geojson <- function(path) {
  geojson <- paste0(
    '{"type":"FeatureCollection","features":[',
    '{"type":"Feature","properties":{"ISO_A2_EH":"NA"},"geometry":{"type":"Polygon","coordinates":[[[10,-30],[25,-30],[25,-15],[10,-15],[10,-30]]]}}',
    ',',
    '{"type":"Feature","properties":{"ISO_A2_EH":"US"},"geometry":{"type":"Polygon","coordinates":[[[-130,20],[-60,20],[-60,55],[-130,55],[-130,20]]]}}',
    ']}'
  )
  writeLines(geojson, path, useBytes = TRUE)
}

make_input <- function() {
  tibble::tibble(
    specieskey = c(1L, 2L, 3L, 4L),
    countryCode = c("NA", "ZA", "NA", "US"),
    decimalLatitude = c(-22, -22, 0, 40),
    decimalLongitude = c(17, 17, 0, -100),
    coordinateUncertaintyInMeters = c(NA_real_, 1, 1, 2),
    datasetKey = c("ds1", "ds2", "ds3", "ds4"),
    phylum = rep("Tracheophyta", 4),
    class = rep("Magnoliopsida", 4),
    order = rep("Testales", 4),
    family = rep("Testaceae", 4),
    genus = c("GenusA", "GenusB", "GenusC", "GenusD"),
    species = c("GenusA species", "GenusB species", "GenusC species", "GenusD species"),
    scientificName = c("GenusA species", "GenusB species", "GenusC species", "GenusD species"),
    year = c(2020L, 2020L, 2020L, 2020L),
    month = c(1L, 2L, 3L, 4L)
  )
}

tmp_dir <- tempfile("step4-format-")
dir.create(tmp_dir)
region_file <- file.path(tmp_dir, "regions.geojson")
output_file <- file.path(tmp_dir, "formatted.parquet")
write_region_geojson(region_file)

defaults <- list(
  input_dir = "unused",
  output_dir = tmp_dir,
  candidate_species_file = "unused",
  region_shapefile = region_file,
  log_file = file.path(tmp_dir, "step4.log"),
  expected_continents = c("africa", "asia", "europe", "north_america", "oceania", "south_america"),
  input_file_regex = "^(.+)_([0-9]{4})\\.parquet$",
  output_file_prefix = "global",
  max_deletion_ratio = 0.5,
  max_uncertainty = 10,
  min_year = 2020L,
  max_year = 2020L,
  lon = "decimalLongitude",
  lat = "decimalLatitude",
  species_col = "species",
  dataset_col = "datasetKey",
  uncertainty_col = "coordinateUncertaintyInMeters",
  year_col = "year",
  dataset_check_min_records = 10,
  dataset_check_min_unique_coords = 4,
  aohi_taxa = c("Aves", "Insecta", "Mammalia", "Plantae"),
  aohi_buffer = 10000,
  centroids_buffer = 1000,
  centroids_test = "both",
  gbif_buffer = 1000,
  institutions_buffer = 100,
  institutions_geod = FALSE,
  institutions_verify_mltpl = 10,
  zero_buffer = 0.5
)

config <- build_step4_config(defaults)
formatted_once <- format_cleaned_year_data(
  df = make_input(),
  output_file = output_file,
  config = config
)
formatted_twice <- format_cleaned_year_data(
  df = make_input(),
  output_file = file.path(tmp_dir, "formatted-again.parquet"),
  config = config
)

stopifnot(identical(formatted_once, output_file))
output <- arrow::read_parquet(output_file)
output_again <- arrow::read_parquet(file.path(tmp_dir, "formatted-again.parquet"))

stopifnot(identical(names(output), names(config$data_schema)))
stopifnot(identical(output$countryCode, c("NA", "US")))
stopifnot(!("month" %in% names(output)))
stopifnot(!any(is.na(output$id)))
stopifnot(identical(output$id, output_again$id))
stopifnot(all(grepl("^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", output$id)))
```

- [ ] **Step 2: Run format test to verify it fails**

Run:

```bash
Rscript tests/test_step4_format.R
```

Expected: FAIL because `datapreparation/step4/format.R` does not exist.

- [ ] **Step 3: Implement `format.R` SQL helpers and formatter**

Create `datapreparation/step4/format.R`:

```r
# =================================================================================================
# 用途：将 Step4 清洗后的年度数据格式化为最终 parquet。
# 流程：写入临时 parquet，使用 DuckDB spatial 按国家/地区边界过滤，固定输出 schema 并生成稳定 id。
# 参考：原 datapreparation/step5_format.py 的 DuckDB SQL 语义。
# 输入：清洗后的年度 tibble 与 ISO3166A2_4326 边界文件。
# 输出：sync/step4_clean/global_<year>.parquet。
# 参数：config$data_schema、config$region_shapefile、config$country_code_column、config$id_hash_function。
# 注意："NA" 是 Namibia 国家代码；不要把 countryCode 的 "NA" 当缺失值处理。
# =================================================================================================

quote_duckdb_identifier <- function(identifier) {
  sprintf('"%s"', gsub('"', '""', identifier, fixed = TRUE))
}

quote_duckdb_string_literal <- function(value) {
  sprintf("'%s'", gsub("'", "''", value, fixed = TRUE))
}

qualified_duckdb_identifier <- function(table_alias, identifier) {
  paste0(quote_duckdb_identifier(table_alias), ".", quote_duckdb_identifier(identifier))
}

normalize_duckdb_type <- function(duckdb_type) {
  toupper(trimws(as.character(duckdb_type)))
}

get_input_schema_columns <- function(data_schema, id_column) {
  if (!id_column %in% names(data_schema)) {
    stop(sprintf("DATA_SCHEMA must include the id column: %s", id_column))
  }
  setdiff(names(data_schema), id_column)
}

build_duckdb_select_expressions <- function(data_schema, id_column) {
  columns <- get_input_schema_columns(data_schema, id_column)
  vapply(
    columns,
    function(column) {
      quoted <- quote_duckdb_identifier(column)
      duckdb_type <- normalize_duckdb_type(data_schema[[column]])
      sprintf("CAST(%s AS %s) AS %s", quoted, duckdb_type, quoted)
    },
    character(1)
  )
}

build_duckdb_row_json_expression <- function(columns, table_alias) {
  if (length(columns) == 0) {
    stop("At least one column is required to build a row id")
  }
  json_args <- unlist(lapply(
    columns,
    function(column) {
      c(quote_duckdb_string_literal(column), qualified_duckdb_identifier(table_alias, column))
    }
  ))
  paste0("json_object(", paste(json_args, collapse = ", "), ")")
}

build_duckdb_row_hash_expression <- function(columns, table_alias, id_hash_function) {
  if (!grepl("^[A-Za-z_][A-Za-z0-9_]*$", id_hash_function)) {
    stop(sprintf("DuckDB ID hash function must be a simple identifier: %s", id_hash_function))
  }
  row_json <- build_duckdb_row_json_expression(columns, table_alias)
  sprintf("%s(CAST(%s AS VARCHAR))", id_hash_function, row_json)
}

build_duckdb_text_id_expression <- function(row_hash_expression, id_column, id_type) {
  normalized_id_type <- normalize_duckdb_type(id_type)
  if (!normalized_id_type %in% c("STRING", "VARCHAR")) {
    stop(sprintf("The Step4 id generator expects a text id type: %s", id_type))
  }
  text_id <- paste0(
    "substr(", row_hash_expression, ", 1, 8) || '-' || ",
    "substr(", row_hash_expression, ", 9, 4) || '-' || ",
    "substr(", row_hash_expression, ", 13, 4) || '-' || ",
    "substr(", row_hash_expression, ", 17, 4) || '-' || ",
    "substr(", row_hash_expression, ", 21, 12)"
  )
  sprintf("CAST(%s AS %s) AS %s", text_id, normalized_id_type, quote_duckdb_identifier(id_column))
}

load_duckdb_spatial_extension <- function(con, spatial_extension) {
  if (!grepl("^[A-Za-z_][A-Za-z0-9_]*$", spatial_extension)) {
    stop(sprintf("DuckDB extension name must be a simple identifier: %s", spatial_extension))
  }
  load_sql <- sprintf("LOAD %s", spatial_extension)
  install_sql <- sprintf("INSTALL %s", spatial_extension)
  tryCatch(
    DBI::dbExecute(con, load_sql),
    error = function(load_error) {
      DBI::dbExecute(con, install_sql)
      DBI::dbExecute(con, load_sql)
    }
  )
}

create_step4_duckdb_connection <- function(config) {
  con <- DBI::dbConnect(duckdb::duckdb(), dbdir = ":memory:")
  tryCatch(
    {
      load_duckdb_spatial_extension(con, config$duckdb_spatial_extension)
      con
    },
    error = function(err) {
      DBI::dbDisconnect(con, shutdown = TRUE)
      stop(err)
    }
  )
}

validate_format_input_columns <- function(df, config) {
  required <- get_input_schema_columns(config$data_schema, config$id_column)
  missing <- setdiff(required, names(df))
  if (length(missing) > 0) {
    stop(sprintf("Cleaned Step4 data is missing required columns: %s", paste(missing, collapse = ", ")))
  }
}

build_formatted_parquet_query <- function(input_file, region_file, config) {
  input_columns <- get_input_schema_columns(config$data_schema, config$id_column)
  select_sql <- paste(build_duckdb_select_expressions(config$data_schema, config$id_column), collapse = ",\n                ")
  formatted_columns <- paste(vapply(input_columns, qualified_duckdb_identifier, character(1), table_alias = "formatted"), collapse = ",\n                ")
  filtered_columns <- paste(vapply(input_columns, qualified_duckdb_identifier, character(1), table_alias = "filtered"), collapse = ",\n                ")
  output_columns <- paste(vapply(input_columns, qualified_duckdb_identifier, character(1), table_alias = "hashed"), collapse = ",\n            ")
  row_hash_expression <- build_duckdb_row_hash_expression(input_columns, "filtered", config$id_hash_function)
  id_expression <- build_duckdb_text_id_expression(
    qualified_duckdb_identifier("hashed", config$row_hash_column),
    config$id_column,
    config$data_schema[[config$id_column]]
  )

  glue::glue("
    WITH formatted AS (
      SELECT
        {select_sql},
        row_number() OVER () - 1 AS {quote_duckdb_identifier(config$row_id_column)}
      FROM read_parquet({quote_duckdb_string_literal(input_file)})
    ),
    region_matches AS (
      SELECT DISTINCT formatted.{quote_duckdb_identifier(config$row_id_column)}
      FROM formatted
      INNER JOIN ST_Read({quote_duckdb_string_literal(region_file)}) AS regions
        ON formatted.{quote_duckdb_identifier(config$lon)} IS NOT NULL
       AND formatted.{quote_duckdb_identifier(config$lat)} IS NOT NULL
       AND formatted.{quote_duckdb_identifier(config$country_code_column)} IS NOT NULL
       AND regions.{quote_duckdb_identifier(config$region_country_code_field)} IS NOT NULL
       AND formatted.{quote_duckdb_identifier(config$country_code_column)} = regions.{quote_duckdb_identifier(config$region_country_code_field)}
       AND ST_Intersects(
            regions.geom,
            ST_Point(
              CAST(formatted.{quote_duckdb_identifier(config$lon)} AS DOUBLE),
              CAST(formatted.{quote_duckdb_identifier(config$lat)} AS DOUBLE)
            )
       )
    ),
    filtered AS (
      SELECT
        {formatted_columns},
        formatted.{quote_duckdb_identifier(config$row_id_column)}
      FROM formatted
      INNER JOIN region_matches
        ON formatted.{quote_duckdb_identifier(config$row_id_column)} = region_matches.{quote_duckdb_identifier(config$row_id_column)}
    ),
    hashed AS (
      SELECT
        {filtered_columns},
        filtered.{quote_duckdb_identifier(config$row_id_column)},
        {row_hash_expression} AS {quote_duckdb_identifier(config$row_hash_column)}
      FROM filtered
    )
    SELECT
      {output_columns},
      {id_expression}
    FROM hashed
    ORDER BY hashed.{quote_duckdb_identifier(config$row_id_column)}
  ")
}

copy_query_to_parquet <- function(con, query_sql, output_file) {
  DBI::dbExecute(
    con,
    glue::glue("
      COPY (
        {query_sql}
      )
      TO {quote_duckdb_string_literal(output_file)}
      (FORMAT PARQUET)
    ")
  )
}

format_cleaned_year_data <- function(df, output_file, config) {
  validate_format_input_columns(df, config)
  if (!file.exists(config$region_shapefile)) {
    stop(sprintf("Region shapefile does not exist: %s", config$region_shapefile))
  }
  dir.create(dirname(output_file), recursive = TRUE, showWarnings = FALSE)
  temp_input <- tempfile(pattern = "step4_cleaned_", fileext = ".parquet")
  on.exit({
    if (file.exists(temp_input)) {
      file.remove(temp_input)
    }
  }, add = TRUE)
  arrow::write_parquet(df, temp_input)

  con <- create_step4_duckdb_connection(config)
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)

  query_sql <- build_formatted_parquet_query(temp_input, config$region_shapefile, config)
  tmp_output <- tempfile(pattern = paste0(basename(output_file), "_"), tmpdir = dirname(output_file), fileext = ".tmp.parquet")
  on.exit({
    if (file.exists(tmp_output)) {
      file.remove(tmp_output)
    }
  }, add = TRUE)
  copy_query_to_parquet(con, query_sql, tmp_output)
  if (file.exists(output_file)) {
    file.remove(output_file)
  }
  if (!file.rename(tmp_output, output_file)) {
    stop(sprintf("Failed to move formatted parquet into place: %s", output_file))
  }
  output_file
}
```

- [ ] **Step 4: Run format test to verify it passes**

Run:

```bash
Rscript tests/test_step4_format.R
```

Expected: PASS with exit code 0.

- [ ] **Step 5: Commit format module**

Run:

```bash
git add datapreparation/step4/format.R tests/test_step4_format.R
git commit -m "feat: add R step4 formatting module"
```

Expected: commit contains only `format.R` and its test.

---

### Task 4: Step4 Pipeline Orchestration

**Files:**
- Create: `datapreparation/step4/pipeline.R`
- Create: `tests/test_step4_small_year_output.R`
- Modify: `datapreparation/step4_clean.R`

- [ ] **Step 1: Write the small-year integration script**

Create `tests/test_step4_small_year_output.R`:

```r
Sys.setenv(TZ = "UTC")

suppressPackageStartupMessages({
  library(CoordinateCleaner)
  library(arrow)
  library(tidyverse)
  library(glue)
  library(logger)
  library(checkmate)
  library(DBI)
  library(duckdb)
})

required_env <- c(
  "STEP4_INPUT_DIR",
  "STEP4_OUTPUT_DIR",
  "STEP4_CANDIDATE_SPECIES_FILE",
  "STEP4_REGION_SHAPEFILE",
  "STEP4_MIN_YEAR",
  "STEP4_MAX_YEAR"
)

missing <- required_env[!nzchar(Sys.getenv(required_env, unset = ""))]
if (length(missing) > 0) {
  stop(sprintf("Missing required environment variables: %s", paste(missing, collapse = ", ")))
}

test_defaults <- list(
  input_dir = "sync/step3_download_aws",
  output_dir = "sync/step4_clean",
  candidate_species_file = "sync/step1_3_combine_species/candidate_species.parquet",
  region_shapefile = "sync/GISData/regions/ISO3166A2_4326.shp",
  log_file = "sync/step4_clean/step4_clean.log",
  expected_continents = c("africa", "asia", "europe", "north_america", "oceania", "south_america"),
  input_file_regex = "^(.+)_([0-9]{4})\\.parquet$",
  output_file_prefix = "global",
  max_deletion_ratio = 0.5,
  max_uncertainty = 10,
  min_year = 2016L,
  max_year = 2025L,
  lon = "decimalLongitude",
  lat = "decimalLatitude",
  species_col = "species",
  dataset_col = "datasetKey",
  uncertainty_col = "coordinateUncertaintyInMeters",
  year_col = "year",
  dataset_check_min_records = 10,
  dataset_check_min_unique_coords = 4,
  aohi_taxa = c("Aves", "Insecta", "Mammalia", "Plantae"),
  aohi_buffer = 10000,
  centroids_buffer = 1000,
  centroids_test = "both",
  gbif_buffer = 1000,
  institutions_buffer = 100,
  institutions_geod = FALSE,
  institutions_verify_mltpl = 10,
  zero_buffer = 0.5
)

source("datapreparation/step4/config.R")
source("datapreparation/step4/logging.R")
source("datapreparation/step4/inputs.R")
source("datapreparation/step4/preprocess.R")
source("datapreparation/step4/coordinate_checks.R")
source("datapreparation/step4/dataset_checks.R")
source("datapreparation/step4/format.R")
source("datapreparation/step4/pipeline.R")

config <- build_step4_config(test_defaults)
main(config)

year <- Sys.getenv("STEP4_MIN_YEAR")
output_file <- file.path(Sys.getenv("STEP4_OUTPUT_DIR"), paste0("global_", year, ".parquet"))
if (!file.exists(output_file)) {
  stop(sprintf("Expected output file does not exist: %s", output_file))
}

output <- arrow::read_parquet(output_file)
expected_columns <- names(STEP4_DATA_SCHEMA)
if (!identical(names(output), expected_columns)) {
  stop(sprintf("Unexpected columns: %s", paste(names(output), collapse = ", ")))
}
if (nrow(output) == 0) {
  stop("Small-year Step4 output should not be empty")
}
if (any(is.na(output$id))) {
  stop("Small-year Step4 output contains missing id values")
}
```

- [ ] **Step 2: Run the small-year integration script to verify it fails**

Use 2016 as the smallest complete production year and an isolated worktree-local output directory:

```bash
rm -rf sync/step4_clean_small
STEP4_INPUT_DIR=/home/junhong/mapping/sync/step3_download_aws \
STEP4_OUTPUT_DIR="$PWD/sync/step4_clean_small" \
STEP4_CANDIDATE_SPECIES_FILE=/home/junhong/mapping/sync/step1_3_combine_species/candidate_species.parquet \
STEP4_REGION_SHAPEFILE=/home/junhong/mapping/sync/GISData/regions/ISO3166A2_4326.shp \
STEP4_LOG_FILE="$PWD/sync/step4_clean_small/step4_clean.log" \
STEP4_MIN_YEAR=2016 \
STEP4_MAX_YEAR=2016 \
Rscript tests/test_step4_small_year_output.R
```

Expected: FAIL because `pipeline.R` does not exist or `main(config)` is not defined.

- [ ] **Step 3: Implement `pipeline.R`**

Create `datapreparation/step4/pipeline.R`:

```r
# =================================================================================================
# 用途：编排 Step4 年度清洗与最终格式化流程。
# 流程：按年份读取六大洲 Step3 输入，执行候选物种过滤、坐标清洗、dataset 检查和 DuckDB 格式化。
# 参考：docs/superpowers/specs/2026-06-24-step4-step5-merge-design.md。
# 输入：sync/step3_download_aws/[continent]_[year].parquet。
# 输出：sync/step4_clean/global_<year>.parquet。
# 参数：config 中的输入输出目录、年份区间、字段名、清洗阈值和格式化参数。
# 注意：只有最终 schema 的已有输出会被跳过；旧 Step4 中间 schema 会自动重跑。
# =================================================================================================

process_step4_year <- function(year, year_files, candidate_species_keys, config) {
  base_name <- glue::glue("{config$output_file_prefix}_{year}")
  out_path <- file.path(config$output_dir, paste0(base_name, ".parquet"))

  check_status <- check_output_file(out_path, config$data_schema)
  if (check_status == "skip") {
    return(out_path)
  }

  cat("\n")
  logger::log_info("Year: {year}")

  df_raw <- load_year_data(year = year, year_files = year_files)
  validate_module_input_columns(
    df_raw,
    required_cols = c(config$species_col, config$lon, config$lat, config$dataset_col, config$uncertainty_col, config$year_col),
    context = glue::glue("[{year}] module input")
  )

  df <- df_raw |>
    filter_by_species_key(candidate_species_keys) |>
    prepare_input(
      lon = config$lon,
      lat = config$lat,
      uncertainty_col = config$uncertainty_col,
      species_col = config$species_col,
      max_uncertainty_m = config$max_uncertainty
    )
  logger::log_info("[{year}] Rows after species filter + preprocessing: {nrow(df)}")

  df_clean <- run_coordinate_cleaning_pipeline(
    df = df,
    lon = config$lon,
    lat = config$lat,
    species_col = config$species_col,
    taxa = config$aohi_taxa,
    aohi_buffer = config$aohi_buffer,
    centroids_buffer = config$centroids_buffer,
    centroids_test = config$centroids_test,
    gbif_buffer = config$gbif_buffer,
    institutions_buffer = config$institutions_buffer,
    institutions_geod = config$institutions_geod,
    institutions_verify_mltpl = config$institutions_verify_mltpl,
    zero_buffer = config$zero_buffer
  )

  df_clean <- run_dataset_check(
    df = df_clean,
    lon = config$lon,
    lat = config$lat,
    dataset_col = config$dataset_col,
    min_dataset_records = config$dataset_check_min_records,
    min_unique_coords = config$dataset_check_min_unique_coords,
    warn_threshold = config$max_deletion_ratio
  )

  log_filter_step(
    step_name = glue::glue("{base_name}_overall_cleaning"),
    n_in = nrow(df),
    n_out = nrow(df_clean),
    warn_threshold = config$max_deletion_ratio
  )
  cat("\n")

  format_cleaned_year_data(df_clean, out_path, config)
}

main <- function(config) {
  configure_step4_logging(config$log_file)
  logger::log_info("Start GBIF cleaning")

  parquet_files <- list.files(config$input_dir, pattern = "\\.parquet$", full.names = TRUE)
  logger::log_info("Found {length(parquet_files)} parquet files in {config$input_dir}")
  if (length(parquet_files) == 0) {
    stop(glue::glue("No parquet files found in {config$input_dir}"))
  }

  dir.create(config$output_dir, recursive = TRUE, showWarnings = FALSE)
  candidate_species_keys <- load_candidate_species_keys(config$candidate_species_file)

  year_groups <- build_year_file_groups(
    parquet_files = parquet_files,
    expected_continents = config$expected_continents,
    min_year = config$min_year,
    max_year = config$max_year,
    input_file_regex = config$input_file_regex
  )
  n_years <- length(year_groups)
  logger::log_info("Years to process: {n_years}")

  output_paths <- character()
  for (i in seq_len(n_years)) {
    year <- names(year_groups)[i]
    logger::log_info("Year {i}/{n_years}: {year}")
    output_paths <- c(
      output_paths,
      process_step4_year(
        year = year,
        year_files = unname(year_groups[[i]]),
        candidate_species_keys = candidate_species_keys,
        config = config
      )
    )
  }
  invisible(output_paths)
}
```

- [ ] **Step 4: Adjust `run_coordinate_cleaning_pipeline()` signature**

In `datapreparation/step4/coordinate_checks.R`, make `run_coordinate_cleaning_pipeline()` accept config values explicitly:

```r
run_coordinate_cleaning_pipeline <- function(
  df,
  lon = "decimalLongitude",
  lat = "decimalLatitude",
  species_col = "species",
  taxa,
  aohi_buffer,
  centroids_buffer,
  centroids_test,
  gbif_buffer,
  institutions_buffer,
  institutions_geod,
  institutions_verify_mltpl,
  zero_buffer
) {
  df |>
    run_cc_aohi(lon = lon, lat = lat, species_col = species_col, taxa = taxa, buffer = aohi_buffer) |>
    run_cc_dupl(lon = lon, lat = lat, species_col = species_col) |>
    run_cc_equ(lon = lon, lat = lat) |>
    run_cc_gbif(lon = lon, lat = lat, species_col = species_col, buffer = gbif_buffer) |>
    run_cc_inst(
      lon = lon,
      lat = lat,
      species_col = species_col,
      buffer = institutions_buffer,
      geod = institutions_geod,
      verify_mltpl = institutions_verify_mltpl
    ) |>
    run_cc_zero(lon = lon, lat = lat, buffer = zero_buffer) |>
    run_cc_cen(lon = lon, lat = lat, species_col = species_col, buffer = centroids_buffer, test = centroids_test)
}
```

- [ ] **Step 5: Replace `step4_clean.R` with the thin main entry**

Rewrite `datapreparation/step4_clean.R` so it has the required Chinese comment block, libraries, user-editable defaults, module sourcing, and `main(config)` call. Keep all default values from the current script:

```r
# =================================================================================================
# 用途：
#   Step4 主入口：从 step3_download_aws 读取 GBIF 年度大洲 parquet，完成坐标清洗、数据集检查、
#   国家/地区边界过滤、固定 schema 格式化和稳定 id 生成。
# 核心流程：
#   1. 读取候选物种 speciesKey 与 Step3 年度六大洲输入。
#   2. 执行基础预处理、CoordinateCleaner 坐标检查和 dataset-level 检查。
#   3. 使用 DuckDB spatial 按 ISO3166A2_4326 边界过滤并生成最终 schema。
#   4. 按年份写出 sync/step4_clean/global_<year>.parquet。
# 参考文档：
#   docs/superpowers/specs/2026-06-24-step4-step5-merge-design.md
#   CoordinateCleaner reference manual
# 输入目录与命名：
#   sync/step3_download_aws/[continent]_[year].parquet
#   sync/step1_3_combine_species/candidate_species.parquet
# 输出目录与命名：
#   sync/step4_clean/global_<year>.parquet
# 用户配置：
#   修改下方 DEFAULTS；测试可用 STEP4_* 环境变量覆盖路径和年份。
# 重要说明：
#   "NA" 是 Namibia 国家代码，不是缺失值；旧 Step4 中间 schema 输出会自动重跑。
# =================================================================================================

library(CoordinateCleaner)
library(arrow)
library(tidyverse)
library(glue)
library(logger)
library(checkmate)
library(DBI)
library(duckdb)

DEFAULTS <- list(
  input_dir = "sync/step3_download_aws",
  output_dir = "sync/step4_clean",
  candidate_species_file = "sync/step1_3_combine_species/candidate_species.parquet",
  region_shapefile = "sync/GISData/regions/ISO3166A2_4326.shp",
  log_file = "sync/step4_clean/step4_clean.log",
  expected_continents = c("africa", "asia", "europe", "north_america", "oceania", "south_america"),
  input_file_regex = "^(.+)_([0-9]{4})\\.parquet$",
  output_file_prefix = "global",
  max_deletion_ratio = 0.5,
  max_uncertainty = 10,
  min_year = 2016L,
  max_year = 2025L,
  lon = "decimalLongitude",
  lat = "decimalLatitude",
  species_col = "species",
  dataset_col = "datasetKey",
  uncertainty_col = "coordinateUncertaintyInMeters",
  year_col = "year",
  dataset_check_min_records = 10,
  dataset_check_min_unique_coords = 4,
  aohi_taxa = c("Aves", "Insecta", "Mammalia", "Plantae"),
  aohi_buffer = 10000,
  centroids_buffer = 1000,
  centroids_test = "both",
  gbif_buffer = 1000,
  institutions_buffer = 100,
  institutions_geod = FALSE,
  institutions_verify_mltpl = 10,
  zero_buffer = 0.5
)

source("datapreparation/step4/config.R")
source("datapreparation/step4/logging.R")
source("datapreparation/step4/inputs.R")
source("datapreparation/step4/preprocess.R")
source("datapreparation/step4/coordinate_checks.R")
source("datapreparation/step4/dataset_checks.R")
source("datapreparation/step4/format.R")
source("datapreparation/step4/pipeline.R")

config <- build_step4_config(DEFAULTS)
main(config)
```

- [ ] **Step 6: Run focused R tests**

Run:

```bash
Rscript tests/test_step4_config.R
Rscript tests/test_step4_output_check.R
Rscript tests/test_step4_dataset_check.R
Rscript tests/test_step4_format.R
```

Expected: all pass.

- [ ] **Step 7: Run small-year output test**

Run:

```bash
rm -rf sync/step4_clean_small
STEP4_INPUT_DIR=/home/junhong/mapping/sync/step3_download_aws \
STEP4_OUTPUT_DIR="$PWD/sync/step4_clean_small" \
STEP4_CANDIDATE_SPECIES_FILE=/home/junhong/mapping/sync/step1_3_combine_species/candidate_species.parquet \
STEP4_REGION_SHAPEFILE=/home/junhong/mapping/sync/GISData/regions/ISO3166A2_4326.shp \
STEP4_LOG_FILE="$PWD/sync/step4_clean_small/step4_clean.log" \
STEP4_MIN_YEAR=2016 \
STEP4_MAX_YEAR=2016 \
Rscript tests/test_step4_small_year_output.R
```

Expected: PASS and `sync/step4_clean_small/global_2016.parquet` exists in the worktree.

- [ ] **Step 8: Run thin entry smoke test**

Run the actual public entry script with the same isolated paths:

```bash
rm -rf sync/step4_clean_small_entry
STEP4_INPUT_DIR=/home/junhong/mapping/sync/step3_download_aws \
STEP4_OUTPUT_DIR="$PWD/sync/step4_clean_small_entry" \
STEP4_CANDIDATE_SPECIES_FILE=/home/junhong/mapping/sync/step1_3_combine_species/candidate_species.parquet \
STEP4_REGION_SHAPEFILE=/home/junhong/mapping/sync/GISData/regions/ISO3166A2_4326.shp \
STEP4_LOG_FILE="$PWD/sync/step4_clean_small_entry/step4_clean.log" \
STEP4_MIN_YEAR=2016 \
STEP4_MAX_YEAR=2016 \
Rscript datapreparation/step4_clean.R
```

Expected: PASS and `sync/step4_clean_small_entry/global_2016.parquet` exists in the worktree.

- [ ] **Step 9: Commit pipeline and thin entry**

Run:

```bash
git add datapreparation/step4_clean.R datapreparation/step4/pipeline.R datapreparation/step4/coordinate_checks.R tests/test_step4_small_year_output.R
git commit -m "feat: run merged step4 pipeline"
```

Expected: commit contains the thin Step4 entry, pipeline orchestration, signature adjustment, and integration script.

---

### Task 5: Downstream Path Migration

**Files:**
- Modify: `datapreparation/step6_fetch_GEE.py`
- Modify: `tests/test_step6_fetch_GEE.py`
- Modify: `datapreparation/step7_after_GEE.py`
- Modify: `tests/test_step7_after_GEE.py`
- Modify: `datapreparation/step9_tag_ecoregion.py`
- Modify: `tests/test_step9_tag_ecoregion.py`

- [ ] **Step 1: Update Step6 path test first**

Change `tests/test_step6_fetch_GEE.py`:

```python
def test_step6_default_paths_use_sync_step_layout() -> None:
    assert step6.INPUT_DIR == step6.PROJECT_ROOT / "sync" / "step4_clean"
    assert step6.LOG_PATH == step6.PROJECT_ROOT / "sync" / "step6" / "step6.log"
    assert (
        step6.PROGRESS_PATH
        == step6.PROJECT_ROOT / "sync" / "step6" / "step6_progress.csv"
    )
    assert step6.DRIVE_FOLDER == "gee_step6"
```

- [ ] **Step 2: Add Step7 default path assertion**

Add to `tests/test_step7_after_GEE.py`:

```python
def test_step7_default_gbif_input_uses_step4_clean() -> None:
    assert step7.GBIF_INPUT_DIR == step7.PROJECT_ROOT / "sync" / "step4_clean"
```

- [ ] **Step 3: Add Step9 default path assertion**

Add to `tests/test_step9_tag_ecoregion.py`:

```python
def test_step9_default_input_uses_step4_clean(step9) -> None:
    assert step9.INPUT_DIR == step9.PROJECT_ROOT / "sync" / "step4_clean"
```

- [ ] **Step 4: Run downstream tests to verify they fail**

Run:

```bash
conda run -n mapping2 pytest tests/test_step6_fetch_GEE.py tests/test_step7_after_GEE.py tests/test_step9_tag_ecoregion.py -q
```

Expected: FAIL on path assertions while production modules still point to `sync/step5_format`.

- [ ] **Step 5: Update Step6 production path and top comment**

In `datapreparation/step6_fetch_GEE.py`, change the top comment references from `sync/step5_format` to `sync/step4_clean`, and change:

```python
INPUT_DIR = PROJECT_ROOT / "sync" / "step4_clean"
```

- [ ] **Step 6: Update Step7 production path and top comment**

In `datapreparation/step7_after_GEE.py`, change top comment references from `step5_format` and `sync/step5_format` to Step4 final output and `sync/step4_clean`. Change:

```python
GBIF_INPUT_DIR = PROJECT_ROOT / "sync" / "step4_clean"
```

Keep `GBIF_SELECTED_COLUMNS` unchanged because the new Step4 final schema matches former Step5.

- [ ] **Step 7: Update Step9 production path and top comment**

In `datapreparation/step9_tag_ecoregion.py`, change top comment references from `step5_format` and `sync/step5_format` to Step4 final output and `sync/step4_clean`. Change:

```python
INPUT_DIR = PROJECT_ROOT / "sync" / "step4_clean"
```

- [ ] **Step 8: Run downstream tests and ruff**

Run:

```bash
conda run -n mapping2 pytest tests/test_step6_fetch_GEE.py tests/test_step7_after_GEE.py tests/test_step9_tag_ecoregion.py -q
conda run -n mapping2 python -m ruff check datapreparation/step6_fetch_GEE.py datapreparation/step7_after_GEE.py datapreparation/step9_tag_ecoregion.py tests/test_step6_fetch_GEE.py tests/test_step7_after_GEE.py tests/test_step9_tag_ecoregion.py
```

Expected: all pass.

- [ ] **Step 9: Commit downstream migration**

Run:

```bash
git add datapreparation/step6_fetch_GEE.py datapreparation/step7_after_GEE.py datapreparation/step9_tag_ecoregion.py tests/test_step6_fetch_GEE.py tests/test_step7_after_GEE.py tests/test_step9_tag_ecoregion.py
git commit -m "refactor: read final gbif points from step4 clean"
```

Expected: commit contains only downstream path/code comment/test updates.

---

### Task 6: Large-Year Correctness Verification Script

**Files:**
- Create: `tests/verify_step4_large_year.R`

- [ ] **Step 1: Write the failing large verification script**

Create `tests/verify_step4_large_year.R`:

```r
Sys.setenv(TZ = "UTC")

suppressPackageStartupMessages({
  library(DBI)
  library(duckdb)
})

new_file <- Sys.getenv("STEP4_NEW_OUTPUT_FILE", unset = "")
reference_file <- Sys.getenv("STEP4_REFERENCE_FILE", unset = "")

if (!nzchar(new_file) || !file.exists(new_file)) {
  stop(sprintf("STEP4_NEW_OUTPUT_FILE does not exist: %s", new_file))
}
if (!nzchar(reference_file) || !file.exists(reference_file)) {
  stop(sprintf("STEP4_REFERENCE_FILE does not exist: %s", reference_file))
}

quote_string <- function(value) {
  sprintf("'%s'", gsub("'", "''", value, fixed = TRUE))
}

con <- DBI::dbConnect(duckdb::duckdb(), dbdir = ":memory:")
on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)

DBI::dbExecute(con, sprintf("CREATE VIEW new_output AS SELECT * FROM read_parquet(%s)", quote_string(new_file)))
DBI::dbExecute(con, sprintf("CREATE VIEW reference_output AS SELECT * FROM read_parquet(%s)", quote_string(reference_file)))

new_columns <- DBI::dbGetQuery(con, "DESCRIBE SELECT * FROM new_output")
reference_columns <- DBI::dbGetQuery(con, "DESCRIBE SELECT * FROM reference_output")
if (!identical(new_columns$column_name, reference_columns$column_name)) {
  stop("Column names differ between new and reference output")
}
if (!identical(new_columns$column_type, reference_columns$column_type)) {
  stop("Column types differ between new and reference output")
}

counts <- DBI::dbGetQuery(
  con,
  "SELECT
     (SELECT count(*) FROM new_output) AS new_count,
     (SELECT count(*) FROM reference_output) AS reference_count"
)
if (!identical(counts$new_count, counts$reference_count)) {
  stop(sprintf("Row counts differ: new=%s reference=%s", counts$new_count, counts$reference_count))
}

id_diff <- DBI::dbGetQuery(
  con,
  "SELECT
     (SELECT count(*) FROM (SELECT id FROM new_output EXCEPT SELECT id FROM reference_output)) AS missing_in_reference,
     (SELECT count(*) FROM (SELECT id FROM reference_output EXCEPT SELECT id FROM new_output)) AS missing_in_new"
)
if (id_diff$missing_in_reference != 0 || id_diff$missing_in_new != 0) {
  stop(sprintf(
    "ID sets differ: missing_in_reference=%s missing_in_new=%s",
    id_diff$missing_in_reference,
    id_diff$missing_in_new
  ))
}

row_diff <- DBI::dbGetQuery(
  con,
  "SELECT
     (SELECT count(*) FROM (SELECT * FROM new_output EXCEPT SELECT * FROM reference_output)) AS rows_missing_in_reference,
     (SELECT count(*) FROM (SELECT * FROM reference_output EXCEPT SELECT * FROM new_output)) AS rows_missing_in_new"
)
if (row_diff$rows_missing_in_reference != 0 || row_diff$rows_missing_in_new != 0) {
  stop(sprintf(
    "Rows differ: rows_missing_in_reference=%s rows_missing_in_new=%s",
    row_diff$rows_missing_in_reference,
    row_diff$rows_missing_in_new
  ))
}

cat(sprintf("Large-year verification passed: %s rows\n", counts$new_count))
```

- [ ] **Step 2: Run script without env to verify it fails correctly**

Run:

```bash
Rscript tests/verify_step4_large_year.R
```

Expected: FAIL with `STEP4_NEW_OUTPUT_FILE does not exist`.

- [ ] **Step 3: Commit verification script**

Run:

```bash
git add tests/verify_step4_large_year.R
git commit -m "test: add step4 large year verifier"
```

Expected: commit contains only the large-year verification script.

- [ ] **Step 4: Run large 2025 execution when approved**

Use 2025 because it is the largest year by existing `sync/step5_format/global_<year>.parquet` output size. This command is intentionally explicit because it may be slow:

```bash
rm -rf sync/step4_clean_2025_large
STEP4_INPUT_DIR=/home/junhong/mapping/sync/step3_download_aws \
STEP4_OUTPUT_DIR="$PWD/sync/step4_clean_2025_large" \
STEP4_CANDIDATE_SPECIES_FILE=/home/junhong/mapping/sync/step1_3_combine_species/candidate_species.parquet \
STEP4_REGION_SHAPEFILE=/home/junhong/mapping/sync/GISData/regions/ISO3166A2_4326.shp \
STEP4_LOG_FILE="$PWD/sync/step4_clean_2025_large/step4_clean.log" \
STEP4_MIN_YEAR=2025 \
STEP4_MAX_YEAR=2025 \
Rscript datapreparation/step4_clean.R
```

Expected: `sync/step4_clean_2025_large/global_2025.parquet` exists.

- [ ] **Step 5: Compare large output to old Step5 reference**

Run:

```bash
STEP4_NEW_OUTPUT_FILE="$PWD/sync/step4_clean_2025_large/global_2025.parquet" \
STEP4_REFERENCE_FILE=/home/junhong/mapping/sync/step5_format/global_2025.parquet \
Rscript tests/verify_step4_large_year.R
```

Expected: PASS and prints `Large-year verification passed`.

---

### Task 7: Remove Step5 Script And Final Verification

**Files:**
- Delete: `datapreparation/step5_format.py`
- Review: all changed R and Python files

- [ ] **Step 1: Delete the old Step5 script**

Run:

```bash
git rm datapreparation/step5_format.py
```

Expected: file is staged for deletion.

- [ ] **Step 2: Search for stale active Step5 references**

Run:

```bash
rg -n "step5_format|sync/step5_format" datapreparation tests docs/dev docs/superpowers/specs/2026-06-24-step4-step5-merge-design.md
```

Expected: Remaining references are only historical docs, the new design spec explaining migration, or large-year reference comparison. No active code path should read `sync/step5_format`.

- [ ] **Step 3: Run focused R verification**

Run:

```bash
Rscript tests/test_step4_config.R
Rscript tests/test_step4_output_check.R
Rscript tests/test_step4_dataset_check.R
Rscript tests/test_step4_format.R
```

Expected: all pass.

- [ ] **Step 4: Run focused Python verification**

Run:

```bash
conda run -n mapping2 pytest tests/test_step6_fetch_GEE.py tests/test_step7_after_GEE.py tests/test_step9_tag_ecoregion.py -q
conda run -n mapping2 python -m ruff check datapreparation/step6_fetch_GEE.py datapreparation/step7_after_GEE.py datapreparation/step9_tag_ecoregion.py tests/test_step6_fetch_GEE.py tests/test_step7_after_GEE.py tests/test_step9_tag_ecoregion.py
```

Expected: all pass.

- [ ] **Step 5: Run small-year output verification**

Run:

```bash
rm -rf sync/step4_clean_small
STEP4_INPUT_DIR=/home/junhong/mapping/sync/step3_download_aws \
STEP4_OUTPUT_DIR="$PWD/sync/step4_clean_small" \
STEP4_CANDIDATE_SPECIES_FILE=/home/junhong/mapping/sync/step1_3_combine_species/candidate_species.parquet \
STEP4_REGION_SHAPEFILE=/home/junhong/mapping/sync/GISData/regions/ISO3166A2_4326.shp \
STEP4_LOG_FILE="$PWD/sync/step4_clean_small/step4_clean.log" \
STEP4_MIN_YEAR=2016 \
STEP4_MAX_YEAR=2016 \
Rscript tests/test_step4_small_year_output.R
```

Expected: PASS.

- [ ] **Step 6: Run large-year verification if approved for this implementation pass**

Run Task 6 Step 4 and Task 6 Step 5.

Expected: PASS or a concrete mismatch report that must be debugged before completion.

- [ ] **Step 7: Run final status check**

Run:

```bash
git status --short
git diff --check
```

Expected: only intended tracked changes remain, and `git diff --check` reports no whitespace errors.

- [ ] **Step 8: Commit final removal and verification updates**

Run:

```bash
git add datapreparation/step5_format.py
git commit -m "refactor: remove standalone step5 formatter"
```

Expected: commit records the Step5 deletion. If any final small fixes were needed after verification, include only those directly related fixes in this commit.

---

## Self-Review

Spec coverage:

- Step4 as main entry: Task 1 and Task 4.
- Modules under `datapreparation/step4/`: Tasks 1 through 4.
- R rewrite of Step5 using DuckDB spatial: Task 3.
- Final output to `sync/step4_clean`: Tasks 3 and 4.
- Schema-aware skip for old intermediate Step4 outputs: Task 2 and Task 4.
- Downstream migration to `sync/step4_clean`: Task 5.
- Delete `step5_format.py`: Task 7.
- Environment variable overrides: Task 1.
- Worktree isolation: Task 0.
- Small output, small correctness, and large correctness tests: Tasks 3, 4, and 6.
- Step6 development docs already updated by spec commit `2d8c29f`.

Placeholder scan:

- No `TBD`, `TODO`, `FIXME`, or "implement later" markers.
- Steps include exact paths, commands, and expected outcomes.

Type and name consistency:

- `build_step4_config()`, `STEP4_DATA_SCHEMA`, `format_cleaned_year_data()`, `process_step4_year()`, and `main(config)` are introduced before use.
- Environment variables use the agreed `STEP4_*` names.
- Downstream paths consistently use `sync/step4_clean`.
