# Step4 合并、lifeform 拼接与去临时落盘 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 config/preprocess/pipeline 合并进 `step4_clean.R`，拼接 lifeform 列，并去掉 format 阶段的临时 parquet 落盘。

**Architecture:** `step4_clean.R` 内联三个模块并以 `sys.nframe()` 守卫入口；新增 speciesKey→lifeform 众数 lookup 在格式化前 left join；`format.R` 改用 `duckdb_register_arrow` 内存视图替代临时文件。

**Tech Stack:** R、arrow、dplyr、DuckDB(duckdb)、CoordinateCleaner。

## Global Constraints

- 国家代码策略：`"NA"` 是 Namibia 合法代码，不可当缺失值；本次改动不触碰国家代码列的 NA 处理。
- `datapreparation/` 模块顶部必须保留中文注释块，改动后同步更新，尽量 ≤50 行。
- 模块级可配置常量放文件顶部、大写命名、带注释；不要把可配置常量塞进函数体。
- 不依赖命令行参数输入。
- R 验证在项目根目录用 `Rscript tests/<file>.R` 运行，不走 conda。
- lifeform 折叠规则：按 speciesKey 取众数，出现次数最多者；平局按字母序取第一。
- lifeform 列位置：`STEP4_DATA_SCHEMA` 中 `species` 之后、`scientificName` 之前，类型 `STRING`。

---

## 文件结构

- 修改：`datapreparation/step4_clean.R`（内联 config/preprocess/pipeline + 入口守卫 + lifeform）
- 删除：`datapreparation/step4/config.R`、`datapreparation/step4/preprocess.R`、`datapreparation/step4/pipeline.R`
- 保留独立：`datapreparation/step4/{logging,inputs,coordinate_checks,dataset_checks,format}.R`
- 修改：`datapreparation/step4/format.R`（去临时落盘 + 内存注册 arrow）
- 修改测试：`tests/test_step4_config.R`、`tests/test_step4_dataset_check.R`、`tests/test_step4_output_check.R`、`tests/test_step4_small_year_output.R`、`tests/test_step4_format.R`

执行顺序：Task 1（合并 + 删文件 + 入口守卫 + 测试 source 路径）→ Task 2（lifeform）→ Task 3（去临时落盘）。每个 Task 结束时测试应为绿。

---

### Task 1: 合并 config/preprocess/pipeline 进 step4_clean.R + 入口守卫

**Files:**
- Modify: `datapreparation/step4_clean.R`
- Delete: `datapreparation/step4/config.R`, `datapreparation/step4/preprocess.R`, `datapreparation/step4/pipeline.R`
- Modify (tests): `tests/test_step4_config.R:38`, `tests/test_step4_dataset_check.R:13`, `tests/test_step4_output_check.R:33`, `tests/test_step4_small_year_output.R:31-38`

**Interfaces:**
- Produces: `step4_clean.R` 顶层定义全部常量与函数：`STEP4_DATA_SCHEMA`、`STEP4_ID_COLUMN`、`STEP4_ID_HASH_FUNCTION`、`STEP4_COUNTRY_CODE_COLUMN`、`STEP4_REGION_COUNTRY_CODE_FIELD`、`STEP4_ROW_ID_COLUMN`、`STEP4_ROW_HASH_COLUMN`、`STEP4_DUCKDB_SPATIAL_EXTENSION`；函数 `get_env_value`、`get_env_integer`、`coerce_integer_value`、`validate_year_range`、`build_step4_config(defaults)`、`filter_by_species_key(df, candidate_keys)`、`prepare_input(df, lon, lat, uncertainty_col, species_col, max_uncertainty_m)`、`build_step4_output_path(year, config)`、`validate_step4_year_input(df, year, config)`、`normalize_step4_species_key_column(df)`、`process_step4_year(year, year_files, candidate_species_keys, config)`、`main(config)`。被 `source()` 时不执行 `main()`。

- [ ] **Step 1: 改造测试 source 路径（先让测试指向合并后入口）**

把以下 4 个测试中对 config/preprocess/pipeline 的 source 改为 source `step4_clean.R`。其余独立模块的 source 行删除（因 `step4_clean.R` 已 source 它们；重复 source 安全，但删除更干净）。

`tests/test_step4_config.R` 第 38 行：
```r
source("datapreparation/step4_clean.R")
```

`tests/test_step4_dataset_check.R` 第 13-15 行（在 `load_step4_definitions` 内）替换为：
```r
  source("datapreparation/step4_clean.R")
```

`tests/test_step4_output_check.R` 第 33-35 行替换为：
```r
source("datapreparation/step4_clean.R")
```

`tests/test_step4_small_year_output.R` 第 31-38 行（8 行 source）替换为单行：
```r
source("datapreparation/step4_clean.R")
```

- [ ] **Step 2: 运行测试，确认当前失败**

Run: `Rscript tests/test_step4_config.R`
Expected: FAIL —`step4_clean.R` 末尾仍无条件执行 `main(config)`，被 source 时会尝试跑真实流水线（找不到/读不到输入而报错），且 `build_step4_config` 已定义但 `main()` 副作用导致出错。

- [ ] **Step 3: 内联三个模块进 step4_clean.R**

把 `step4_clean.R` 第 76-87 行（8 个 source + `config <- build_step4_config(DEFAULTS)` + `main(config)`）替换为：先 source 保留的 5 个模块，再内联 config/preprocess/pipeline 的函数体，最后加入口守卫。

替换第 76-83 行的 source 块为（仅保留 5 个模块）：
```r
source("datapreparation/step4/logging.R")
source("datapreparation/step4/inputs.R")
source("datapreparation/step4/coordinate_checks.R")
source("datapreparation/step4/dataset_checks.R")
source("datapreparation/step4/format.R")
```

在 source 块之后、入口守卫之前，按顺序粘贴以下内联内容（逐字来自被删文件，去掉各文件顶部中文注释块）。

config 常量与函数（来自 `config.R` 第 28-165 行）：`STEP4_DATA_SCHEMA`（**本任务暂不加 lifeform，Task 2 再加**）、`STEP4_ID_COLUMN` 等 7 个常量、`get_env_value`、`get_env_integer`、`coerce_integer_value`、`validate_year_range`、`build_step4_config`。

preprocess 函数（来自 `preprocess.R` 第 27-72 行）：`filter_by_species_key`、`prepare_input`。

pipeline 函数（来自 `pipeline.R` 第 31-172 行）：`build_step4_output_path`、`validate_step4_year_input`、`normalize_step4_species_key_column`、`process_step4_year`、`main`。

- [ ] **Step 4: 替换末尾入口为守卫**

`step4_clean.R` 末尾替换为：
```r
if (sys.nframe() == 0L) {
  config <- build_step4_config(DEFAULTS)
  main(config)
}
```

- [ ] **Step 5: 删除被合并的三个文件**

```bash
git rm datapreparation/step4/config.R datapreparation/step4/preprocess.R datapreparation/step4/pipeline.R
```

- [ ] **Step 6: 更新 step4_clean.R 顶部中文注释块**

更新"参考文档"行，去掉对已删除的 `config.R`/`pipeline.R` 的引用（preprocess 同理），保留指向 `datapreparation/step4/inputs.R`、`format.R`、`logging.R` 等仍存在的模块；其余条目不变。

- [ ] **Step 7: 运行受影响测试，确认通过**

Run: `Rscript tests/test_step4_config.R && Rscript tests/test_step4_dataset_check.R && Rscript tests/test_step4_output_check.R`
Expected: 三个均无错误退出（exit 0），无 `Error`/`Assertion failed` 输出。
（`test_step4_small_year_output.R` 需要真实输入数据与环境变量，留待 Task 2 末尾或长测一并验证。）

- [ ] **Step 8: 提交**

```bash
git add datapreparation/step4_clean.R datapreparation/step4/config.R datapreparation/step4/preprocess.R datapreparation/step4/pipeline.R tests/test_step4_config.R tests/test_step4_dataset_check.R tests/test_step4_output_check.R tests/test_step4_small_year_output.R
git commit -m "refactor: inline step4 config/preprocess/pipeline into step4_clean.R with entry guard"
```

---

### Task 2: 拼接 lifeform 列（众数折叠 + 格式化前 left join）

**Files:**
- Modify: `datapreparation/step4_clean.R`（`STEP4_DATA_SCHEMA`、新增 `load_candidate_lifeform_lookup`、`main`、`process_step4_year`）
- Modify (test): `tests/test_step4_config.R`、`tests/test_step4_small_year_output.R`

**Interfaces:**
- Consumes: Task 1 的 `process_step4_year`、`main`、`STEP4_DATA_SCHEMA`。
- Produces: `load_candidate_lifeform_lookup(candidate_file)` 返回 tibble，列 `speciesKey`(integer)、`lifeform`(character)，每个 speciesKey 唯一一行；`process_step4_year(year, year_files, candidate_species_keys, lifeform_lookup, config)` 新增第 4 参数 `lifeform_lookup`；`STEP4_DATA_SCHEMA` 在 `species` 后新增 `lifeform = "STRING"`。

- [ ] **Step 1: 写失败测试（lifeform 进 schema）**

在 `tests/test_step4_config.R` 第 94 行（最后一列断言）之后追加：
```r
assert_identical(config$data_schema[["lifeform"]], "STRING", "data_schema lifeform type")
schema_names <- names(config$data_schema)
assert_identical(
  schema_names[which(schema_names == "lifeform")],
  "lifeform",
  "lifeform present in schema"
)
assert_identical(
  which(schema_names == "lifeform") == which(schema_names == "species") + 1L,
  TRUE,
  "lifeform immediately follows species"
)
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `Rscript tests/test_step4_config.R`
Expected: FAIL —`data_schema lifeform type mismatch`（当前 schema 无 lifeform，返回 NULL）。

- [ ] **Step 3: 在 schema 中加入 lifeform**

`step4_clean.R` 的 `STEP4_DATA_SCHEMA` 内，在 `species = "STRING",` 行之后插入：
```r
  lifeform = "STRING",
```
（位于 `species` 与 `scientificName` 之间。）

- [ ] **Step 4: 运行测试，确认通过**

Run: `Rscript tests/test_step4_config.R`
Expected: PASS（exit 0）。

- [ ] **Step 5: 新增 load_candidate_lifeform_lookup 并接入 pipeline**

在 `step4_clean.R` 内 `build_step4_config` 与 preprocess 函数附近（pipeline 函数之前）新增：
```r
load_candidate_lifeform_lookup <- function(candidate_file) {
  log_info("Load candidate lifeform lookup: {candidate_file}")
  raw <- arrow::read_parquet(
    candidate_file,
    col_select = c("speciesKey", "lifeform")
  ) |>
    dplyr::filter(!is.na(.data$speciesKey), !is.na(.data$lifeform)) |>
    dplyr::mutate(speciesKey = as.integer(.data$speciesKey))

  lookup <- raw |>
    dplyr::count(.data$speciesKey, .data$lifeform, name = "n") |>
    dplyr::arrange(.data$speciesKey, dplyr::desc(.data$n), .data$lifeform) |>
    dplyr::group_by(.data$speciesKey) |>
    dplyr::slice(1L) |>
    dplyr::ungroup() |>
    dplyr::select(.data$speciesKey, .data$lifeform)

  log_info("Loaded lifeform for {nrow(lookup)} species keys")
  lookup
}
```

在 `main()` 中，`candidate_species_keys <- load_candidate_species_keys(...)` 之后新增：
```r
  lifeform_lookup <- load_candidate_lifeform_lookup(config$candidate_species_file)
```
并把 `mapply` 的 `MoreArgs` 改为同时传 `lifeform_lookup`：
```r
    MoreArgs = list(
      candidate_species_keys = candidate_species_keys,
      lifeform_lookup = lifeform_lookup,
      config = config
    ),
```

`process_step4_year` 签名改为：
```r
process_step4_year <- function(year, year_files, candidate_species_keys, lifeform_lookup, config) {
```

在 `process_step4_year` 中 `run_dataset_check(...)` 赋值给 `cleaned` 之后、`validate_module_input_columns(... "cleaned Step4 format input" ...)` 之前，插入 join：
```r
  cleaned <- dplyr::left_join(
    cleaned,
    lifeform_lookup,
    by = c("specieskey" = "speciesKey")
  )
```

- [ ] **Step 6: 在端到端测试中断言 lifeform**

在 `tests/test_step4_small_year_output.R` 的 per-year 循环内（第 145 行 id 断言之后、循环 `}` 之前）追加：
```r
  assert_true(
    "lifeform" %in% names(output_data),
    sprintf("output has lifeform column for %s", year)
  )
  assert_true(
    !any(is.na(output_data$lifeform)),
    sprintf("lifeform has no missing values for %s", year)
  )
  assert_true(
    all(output_data$lifeform %in% c("herb", "shrub", "tree")),
    sprintf("lifeform values are valid for %s", year)
  )
```
（`output columns exactly match STEP4_DATA_SCHEMA` 断言因 schema 已含 lifeform 而自动覆盖列顺序。）

- [ ] **Step 7: 提交**

```bash
git add datapreparation/step4_clean.R tests/test_step4_config.R tests/test_step4_small_year_output.R
git commit -m "feat: join lifeform onto step4 output via speciesKey mode lookup"
```

---

### Task 3: 去掉 format.R 临时落盘（内存注册 arrow 视图）

**Files:**
- Modify: `datapreparation/step4/format.R`（`format_cleaned_year_data`、`build_step4_format_query`）

**Interfaces:**
- Consumes: `arrow::as_arrow_table`、`duckdb::duckdb_register_arrow`、`duckdb::duckdb_unregister_arrow`（已确认在 mapping2/R 环境可用）。
- Produces: `format_cleaned_year_data` 不再创建输入临时 parquet；`build_step4_format_query(view_name, config)` 第一参数语义由"输入文件路径字符串"改为"已注册视图标识符"，SQL 用 `quote_duckdb_identifier(view_name)` 取代 `read_parquet(<string literal>)`。

- [ ] **Step 1: 运行现有 format 测试，确认基线通过**

Run: `Rscript tests/test_step4_format.R`
Expected: 当前应通过（exit 0）。注意：`tests/test_step4_format.R` 第 70 行 source `config.R` 已在 Task 1 删除；先把第 70 行改为：
```r
source("datapreparation/step4_clean.R")
```
保留第 71 行 `source("datapreparation/step4/format.R")`（重复 source 安全；确保 format 函数定义在最新版本）。改后再运行，Expected: PASS。

- [ ] **Step 2: 改 build_step4_format_query 使用视图标识符**

`format.R` 中 `build_step4_format_query <- function(input_file, config)` 改名第一参数为 `view_name`，函数体内：
将
```r
    quote_duckdb_string_literal(input_file),
```
（位于 `sprintf` 参数列表中，对应 `FROM read_parquet(%s)`）改为
```r
    quote_duckdb_identifier(view_name),
```
并把 SQL 模板中的 `FROM read_parquet(%s)` 改为 `FROM %s`。

- [ ] **Step 3: 改 format_cleaned_year_data 用内存注册替代临时输入文件**

在 `format_cleaned_year_data` 中：

删除 `input_file <- tempfile(pattern = "step4-format-input-", ...)` 整块定义。

`on.exit({...})` 中删除对 `input_file` 的 `if (file.exists(input_file)) unlink(input_file)` 分支（保留 `tmp_output_file` 清理）。

删除 `arrow::write_parquet(df, input_file)` 行。

在 `con <- create_step4_format_connection(...)` 与其 `on.exit(DBI::dbDisconnect(...))` 之后，新增注册（须在断开连接之前 unregister，注意 on.exit 后进先出，所以注册与 unregister 的 on.exit 要在 dbDisconnect 的 on.exit 之后登记）：
```r
  format_input_view <- "step4_format_input"
  duckdb::duckdb_register_arrow(con, format_input_view, arrow::as_arrow_table(df))
  on.exit(duckdb::duckdb_unregister_arrow(con, format_input_view), add = TRUE)
```

把 `query_sql <- build_step4_format_query(input_file, config)` 改为：
```r
  query_sql <- build_step4_format_query(format_input_view, config)
```

`input_rows <- nrow(df)` 保留不变。

- [ ] **Step 4: 运行 format 测试，确认通过**

Run: `Rscript tests/test_step4_format.R`
Expected: PASS（exit 0）。输出列、countryCode 过滤、id 稳定性、UUID 格式、缺 ISO_A2_EH 报错等断言全部满足，证明去临时落盘后行为不变。

- [ ] **Step 5: 更新 format.R 顶部中文注释块**

把"核心流程"第 2 步"将输入写入临时 parquet 后交给 DuckDB"改为"将输入内存注册为 DuckDB arrow 视图后查询"；"输入"段说明不再写中间 parquet。其余不变。

- [ ] **Step 6: 提交**

```bash
git add datapreparation/step4/format.R tests/test_step4_format.R
git commit -m "perf: register step4 format input as in-memory arrow view instead of temp parquet"
```

---

## 最终验证

- [ ] 运行全部受影响 R 测试：

```bash
Rscript tests/test_step4_config.R
Rscript tests/test_step4_dataset_check.R
Rscript tests/test_step4_output_check.R
Rscript tests/test_step4_format.R
```
Expected: 全部 exit 0、无 `Error`/`Assertion failed`。

- [ ] `tests/test_step4_small_year_output.R` 与 `tests/verify_step4_large_year.R` 依赖真实输入数据/环境变量，按既有运行方式（设置 `STEP4_*` 环境变量后）执行；若 `verify_step4_large_year.R` 不 source 被删文件则无需改动（已确认它独立读取 parquet，不 source config/pipeline）。

