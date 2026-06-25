# Step4 合并、lifeform 拼接与去临时落盘设计

日期：2026-06-25

## 背景与目标

`datapreparation/step4_clean.R` 当前作为公开入口，通过 `source()` 引入
`datapreparation/step4/` 下的 8 个模块，并在末尾直接执行 `main(config)`。本次改动有三个目标：

1. 把 `config.R`、`preprocess.R`、`pipeline.R` 三个模块内联进 `step4_clean.R`，
   减少分散文件，并删除这三个被合并的文件。
2. 读取 `sync/step1_3_combine_species/candidate_species.parquet` 时，把其中的
   `lifeform` 列拼接进最终输出。
3. 去掉 `format.R` 中在 DuckDB 处理前那次临时 parquet 落盘（写出后立即读回），
   改用内存注册 arrow 表。

保留 `logging.R`、`inputs.R`、`coordinate_checks.R`、`dataset_checks.R`、
`format.R` 为独立模块，`step4_clean.R` 仅 `source()` 这 5 个文件。

## 关键事实（已核对仓库状态）

- `candidate_species.parquet` schema：`family, genus, species, speciesKey(int64), lifeform(string)`。
- 282,886 行，276,389 个不同 speciesKey，`speciesKey` 与 `lifeform` 均无空值。
- **454 个 speciesKey 对应多个不同 lifeform**（GBIF 把变种/同义名合并到同一
  speciesKey）。观测数据只携带 speciesKey，若直接按 speciesKey join 会让这些 key
  的观测行膨胀。
- `lifeform` 取值仅 `herb / shrub / tree`。
- 多个测试通过 `source("datapreparation/step4/config.R" | "preprocess.R" | "pipeline.R")`
  引入这三个文件：`test_step4_config.R`、`test_step4_small_year_output.R`，以及
  `test_step4_dataset_check.R`、`test_step4_output_check.R`（仅引用 config.R）。

## 设计

### 1. 文件合并 + 入口守卫

把 `config.R`、`preprocess.R`、`pipeline.R` 的内容内联进 `step4_clean.R`，按以下顺序组织：

1. 顶部中文注释块（更新后）
2. `library(...)` 引入
3. `DEFAULTS` 列表（已存在）
4. `source()` 其余 5 个独立模块
5. 内联的 config 部分：`STEP4_DATA_SCHEMA` 等模块级常量、`build_step4_config()`
   及其辅助函数（`get_env_value`、`get_env_integer`、`coerce_integer_value`、
   `validate_year_range`）
6. 内联的 preprocess 部分：`filter_by_species_key()`、`prepare_input()`
7. 内联的 pipeline 部分：`build_step4_output_path()`、`validate_step4_year_input()`、
   `normalize_step4_species_key_column()`、`process_step4_year()`、`main()`
8. 入口守卫

删除 `datapreparation/step4/config.R`、`preprocess.R`、`pipeline.R`。

入口守卫替换当前末尾的 `config <- build_step4_config(DEFAULTS); main(config)`：

```r
if (sys.nframe() == 0L) {
  config <- build_step4_config(DEFAULTS)
  main(config)
}
```

`Rscript datapreparation/step4_clean.R` 时 `sys.nframe() == 0L` 为真，执行流水线；
被测试 `source()` 时不执行，仅定义函数与常量。

模块级常量（`STEP4_DATA_SCHEMA`、`STEP4_ID_COLUMN` 等）内联后仍在文件顶层定义，
测试 `source("datapreparation/step4_clean.R")` 后可正常访问。

注意 source 顺序：`logging.R` 定义 `log_info`/`log_warn`，preprocess 与 pipeline 依赖
它们，因此 `source()` 5 个模块必须在内联的 preprocess/pipeline 函数定义之前；而
函数定义在运行时才解析符号，源码顺序上常量与函数定义在 `source()` 之后即可。

### 2. lifeform 拼接（取众数折叠）

- `STEP4_DATA_SCHEMA` 在 `species` 之后、`scientificName` 之前插入
  `lifeform = "STRING"`。
- 新增 `load_candidate_lifeform_lookup(candidate_file)`：读取 `speciesKey` 与
  `lifeform` 两列（`arrow::read_parquet` 不触发国家代码 NA 问题，因这里无国家代码列），
  按 speciesKey 分组取众数 lifeform（出现次数最多者，平局按字母序取第一），返回每个
  speciesKey 唯一一行的 lookup（列：`speciesKey` int、`lifeform` chr）。
- `main()` 在加载候选 speciesKey 之外，额外加载该 lookup，并通过参数显式传入
  `process_step4_year()`（遵循 pipeline 不依赖文件局部变量、显式传参的约定）。
- `process_step4_year()` 在 `run_dataset_check` 之后、`format_cleaned_year_data`
  之前，对 `cleaned` 执行：
  `dplyr::left_join(cleaned, lookup, by = c("specieskey" = "speciesKey"))`，
  补上 `lifeform` 列。
- `process_step4_year()` 中 `format_cleaned_year_data` 前的
  `validate_module_input_columns(required_cols = setdiff(names(config$data_schema), config$id_column), ...)`
  会自动把新增的 `lifeform` 纳入必需列校验。

#### join 完整性论证

- 候选 speciesKey 全部来自 candidate_species，且 candidate_species 中 lifeform 无空值；
  众数折叠后每个 speciesKey 恰好一个 lifeform 值。
- 观测数据已在 `filter_by_species_key` 阶段过滤为只保留候选 speciesKey，因此 join 后
  每条观测行匹配到唯一一行 lookup，是一对一 left join，不增行、不产生空 lifeform。
- 由此不破坏 `format.R` 中 `output_rows <= input_rows` 不变式。

### 3. 去掉 format.R 临时落盘（内存注册 arrow）

当前 `format_cleaned_year_data` 先 `arrow::write_parquet(df, input_file)`，再让
DuckDB `read_parquet(input_file)` 读回。改为内存注册：

- 用 `duckdb::duckdb_register_arrow(con, view_name, arrow::as_arrow_table(df))`
  将 df 注册为 DuckDB 视图（`view_name` 用固定简单标识符，如 `step4_format_input`）。
- `build_step4_format_query(input_file, config)` 的第一个参数由"临时 parquet 文件路径
  字符串字面量"改为"已注册视图标识符"。SQL 中
  `FROM read_parquet(<string literal>)` 改为 `FROM <quoted identifier>`，用
  `quote_duckdb_identifier(view_name)` 而非 `quote_duckdb_string_literal`。
- `format_cleaned_year_data` 移除 `input_file` 临时文件创建、`write_parquet` 调用，
  以及 `on.exit` 中对 `input_file` 的 `unlink`。
- 在注册后用 `on.exit(duckdb::duckdb_unregister_arrow(con, view_name), add = TRUE)`
  保证清理（须在连接断开前）。
- COPY 输出仍写 `tmp_output_file` 再 `rename_step4_file_atomically` 原子改名，
  这部分不变（保证最终输出文件原子替换）。

#### 风险

依赖 DuckDB 的 arrow 类型映射。但查询中每一输入列都有显式
`CAST(<col> AS <schema_type>)`，最终类型由 `STEP4_DATA_SCHEMA` 决定而非类型推断，
因此 arrow→DuckDB 的中间类型差异不影响输出 schema。风险低。`test_step4_format.R`
覆盖此路径，验证输出 schema 与行为不变。

## 受影响的 API

- `step4_clean.R`：内联 config/preprocess/pipeline 全部函数；末尾改入口守卫。
- `STEP4_DATA_SCHEMA`：新增 `lifeform = "STRING"`（species 与 scientificName 之间）。
- 新增 `load_candidate_lifeform_lookup(candidate_file)`。
- `main(config)`：新增加载 lifeform lookup 并传入 `process_step4_year`。
- `process_step4_year(year, year_files, candidate_species_keys, lifeform_lookup, config)`：
  新增 `lifeform_lookup` 参数，并在格式化前 join。
- `format.R` 的 `format_cleaned_year_data`、`build_step4_format_query`：改内存注册，
  去临时输入文件。

## 受影响的测试

- `test_step4_config.R`：`source` 改为 `datapreparation/step4_clean.R`；若校验
  `STEP4_DATA_SCHEMA` 列集合/顺序，更新期望加入 `lifeform`。
- `test_step4_small_year_output.R`：8 个 `source` 改为单条
  `source("datapreparation/step4_clean.R")`；端到端输出 schema 期望加入 `lifeform`；
  断言每行 lifeform 非空且属于 {herb, shrub, tree}。
- `test_step4_output_check.R`、`test_step4_dataset_check.R`：把对 config.R 的
  `source` 改为 `step4_clean.R`（其余独立模块 source 不变，因 step4_clean.R 已 source
  它们，重复 source 同一文件需确认不冲突——logging.R 中 `if (!exists("log_info"))`
  保护可重入；其余模块为纯函数定义，重复 source 安全）。
- `test_step4_format.R`：`source` 保持 `config.R`→改为 `step4_clean.R` 与
  `format.R`；验证去临时落盘后输出 schema（含 lifeform 由调用方提供）与行为不变。
- `verify_step4_large_year.R`：若引用被删文件的 source，相应更新为 step4_clean.R。

测试改动遵循 AGENTS：不新增无关测试；为保持行为正确性而必须的 schema/ source 更新属于
允许范围。

## 与既有计划/文档的差异

此前 step4_clean.R 的设计是"入口文件 source 8 个模块并直接 main()"。本次：

- 合并其中 3 个模块进入口文件，模块数从 8 降到 5（加 step4_clean.R 本身）。
- 入口由"无条件执行"改为 `sys.nframe()` 守卫，使文件可安全被测试 source。
- 输出 schema 新增 lifeform 列，候选物种读取从"只取 speciesKey"扩展为"额外构建
  speciesKey→lifeform 众数 lookup"。
- format 阶段去掉一次中间 parquet 落盘，改内存注册 arrow 视图。

## 验证

R 测试通过项目根目录 `Rscript tests/<file>.R` 运行（按仓库约定 R 不走 conda）。
至少运行：`test_step4_config.R`、`test_step4_format.R`、`test_step4_output_check.R`、
`test_step4_dataset_check.R`、`test_step4_small_year_output.R`。
