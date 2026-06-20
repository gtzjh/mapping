# =================================================================================================
# 清洗流程：
#   0. 候选物种过滤：仅保留 step1_3_combine_species/candidate_species.parquet 中的目标物种记录
#   1. 数据预处理：剔除缺失经纬度、无效坐标，以及坐标不确定性 > 10m 的记录；随后执行 cc_val
#   2. 独立坐标检查：依次串行执行 cc_aohi、cc_dupl、cc_equ、cc_gbif、cc_inst、cc_zero、cc_cen
#   3. 数据集异常检查：分别执行 cd_ddmm 与 cd_round（periodicity）检测
#
# 参考文档：
#   https://cran.r-project.org/web/packages/CoordinateCleaner/refman/CoordinateCleaner.html
#
# 输入数据：
#   sync/step3_download_aws/[continent]_[year].parquet
#   sync/step1_3_combine_species/candidate_species.parquet（候选物种列表）
# 
# 输出数据：sync/step4_clean/global_[year].parquet
#   命名规则：每个年份输出一个全年全球坐标与数据集清洗结果文件
#   例如：2020 年六个大洲输入 → global_2020.parquet
# 
# 可配置参数：
#   MIN_YEAR / MAX_YEAR：处理年份区间，必须填写四位整数
#   DATASET_CHECK_MIN_RECORDS / DATASET_CHECK_MIN_UNIQUE_COORDS：dataset-level 检查的最小记录数与最小唯一坐标数
#   MAX_DELETION_RATIO：各步骤删除比例超过该阈值时记录 warning
# 
# 日志输出：
#   sync/step4_clean/step4_clean.log
# 
# 注意：
# - MAX_UNCERTAINTY 固定为 10m，不再修改
# - IUCN检查不做，因为发现没有用
# - cc_sea 和 cc_coun 不做，将会在 step5_format 模块中以更高效率的方式完成
# - cd_round 若遇到底层 quantile/NaN 缺陷，会将对应 datasetKey 标为未定并保留记录
# - 空间稀疏化已放弃，因内存占用太高
# =================================================================================================


library(CoordinateCleaner)
library(arrow)
library(tidyverse)
library(glue)
library(logger)


# =================================================================================================
# 输入目录
INPUT_DIR <- "sync/step3_download_aws"  # 输入目录
OUTPUT_DIR <- "sync/step4_clean"  # 输出目录
CANDIDATE_SPECIES_FILE <- "sync/step1_3_combine_species/candidate_species.parquet"  # 候选物种文件

# 输入输出命名参数
EXPECTED_CONTINENTS <- c("africa", "asia", "europe", "north_america", "oceania", "south_america")
INPUT_FILE_REGEX <- "^(.+)_([0-9]{4})\\.parquet$"  # 输入文件命名模式：[continent]_[year].parquet
OUTPUT_FILE_PREFIX <- "global"  # 年度全球输出文件前缀

# 删除告警阈值；超过该比例时记录 warning，但不回退结果
MAX_DELETION_RATIO <- 0.5

# 最大坐标不确定性（米，固定为 10m）
MAX_UNCERTAINTY <- 10

# 处理的年份
MIN_YEAR <- 2016L  # 最小处理年份（含），必须为四位整数且不能为空
MAX_YEAR <- 2025L  # 最大处理年份（含），必须为四位整数且不能为空


# =================================================================================================
# 日志文件路径
# =================================================================================================
LOG_FILE <- "sync/step4_clean/step4_clean.log"
dir.create(dirname(LOG_FILE), showWarnings = FALSE, recursive = TRUE)
log_appender(appender_tee(LOG_FILE))

# =================================================================================================
# 通用字段参数
# =================================================================================================
LON <- "decimalLongitude"  # 经度列名
LAT <- "decimalLatitude"  # 纬度列名
SPECIES_COL <- "species"  # 物种列名
DATASET_COL <- "datasetKey"  # 数据集列名
UNCERTAINTY_COL <- "coordinateUncertaintyInMeters"  # 坐标不确定性列名
YEAR_COL <- "year"  # 记录年份信息对应的列

# =================================================================================================
# 数据集异常检查参数
# =================================================================================================
DATASET_CHECK_MIN_RECORDS <- 10  # 仅对 complete-case 记录数 > 10 的 datasetKey 执行数据集检查
DATASET_CHECK_MIN_UNIQUE_COORDS <- 4  # 仅对唯一坐标点数 >= 4 的 datasetKey 执行 cd_round，绕过 CoordinateCleaner 3.0.1 的内部 rbind 缺陷

# =================================================================================================
# 独立坐标检查参数
# =================================================================================================
AOHI_TAXA <- c("Aves", "Insecta", "Mammalia", "Plantae")  # cc_aohi 官方默认 taxa
AOHI_BUFFER <- 10000  # cc_aohi 官方默认缓冲半径（米）
CENTROIDS_BUFFER <- 1000  # cc_cen 官方默认缓冲半径（米）
CENTROIDS_TEST <- "both"  # cc_cen 官方默认检测 country + province centroids
GBIF_BUFFER <- 1000  # cc_gbif 用法区给出的默认缓冲半径（米）
INSTITUTIONS_BUFFER <- 100  # cc_inst 官方默认缓冲半径
INSTITUTIONS_GEOD <- FALSE  # cc_inst 用法区给出的官方默认 geod
INSTITUTIONS_VERIFY_MULTPL <- 10  # cc_inst 官方默认 verify_mltpl
ZERO_BUFFER <- 0.5  # cc_zero 官方默认缓冲半径（decimal degrees）

# =================================================================================================
# 加载候选物种 speciesKey
# =================================================================================================
# 从 candidate_species.parquet 读取目标物种的 speciesKey，返回整数向量供过滤使用。
# 此函数在主流程中只调用一次，避免重复 I/O。
#
# 参数：
#   candidate_file: candidate_species.parquet 的路径
#
# 返回：
#   整数向量，包含所有候选物种的 speciesKey
load_candidate_species_keys <- function(candidate_file) {
  # 读取并整理候选物种的 speciesKey 列。
  log_info("Load candidate species keys: {candidate_file}")
  keys <- arrow::read_parquet(candidate_file, col_select = "speciesKey") |>
    dplyr::pull(speciesKey) |>
    as.integer() |>
    stats::na.omit() |>
    unique()
  # 记录候选物种键总数。
  log_info("Loaded {length(keys)} candidate species keys")
  return(keys)
}

# =================================================================================================
# 解析输入文件并按年份分组
# =================================================================================================
# 从 [continent]_[year].parquet 命名中提取大洲和年份，并验证每个年份都包含六个大洲。
#
# 参数：
#   parquet_files: 输入 parquet 文件路径向量
#   expected_continents: 期望出现的 6 个大洲名称
#
# 返回：
#   tibble，包含 path / file / continent / year 四列
parse_input_file_info <- function(
  parquet_files,
  expected_continents = EXPECTED_CONTINENTS,
  min_year = MIN_YEAR,
  max_year = MAX_YEAR
) {
  # 从文件名中提取路径、文件名、大洲和年份信息。
  file_info <- tibble::tibble(
    path = parquet_files,
    file = basename(parquet_files)
  ) |>
    dplyr::mutate(
      match = stringr::str_match(file, INPUT_FILE_REGEX),
      continent = match[, 2],
      year = as.integer(match[, 3])
    ) |>
    dplyr::select(-match)

  invalid_files <- file_info |>
    dplyr::filter(is.na(continent) | is.na(year))

  # 拒绝不符合 [continent]_[year].parquet 规则的文件。
  if (nrow(invalid_files) > 0) {
    stop(glue::glue(
      "Input files do not match pattern '[continent]_[year].parquet': {paste(invalid_files$file, collapse = ', ')}"
    ))
  }

  # 规范化年份上下限并校验区间合法性。
  min_year <- validate_year_bound(min_year, "MIN_YEAR")
  max_year <- validate_year_bound(max_year, "MAX_YEAR")
  if (min_year > max_year) {
    stop(glue::glue("MIN_YEAR ({min_year}) cannot be greater than MAX_YEAR ({max_year})."))
  }

  # 按年份范围过滤输入文件。
  file_info <- filter_file_info_by_year(
    file_info = file_info,
    min_year = min_year,
    max_year = max_year
  )

  # 检查是否存在未预期的大洲命名。
  unexpected_continents <- setdiff(sort(unique(file_info$continent)), expected_continents)
  if (length(unexpected_continents) > 0) {
    stop(glue::glue(
      "Unexpected continent names in input files: {paste(unexpected_continents, collapse = ', ')}"
    ))
  }

  # 检查同一年份下是否重复出现同一大洲文件。
  duplicate_entries <- file_info |>
    dplyr::count(year, continent, name = "n_files") |>
    dplyr::filter(n_files > 1)

  if (nrow(duplicate_entries) > 0) {
    duplicate_labels <- duplicate_entries |>
      dplyr::mutate(label = glue::glue("{continent}_{year} ({n_files} files)")) |>
      dplyr::pull(label)
    stop(glue::glue(
      "Duplicate continent-year inputs found: {paste(duplicate_labels, collapse = ', ')}"
    ))
  }

  # 检查每个年份是否凑齐六个大洲输入文件。
  completeness <- file_info |>
    dplyr::group_by(year) |>
    dplyr::summarise(
      missing_continents = list(setdiff(expected_continents, continent)),
      .groups = "drop"
    )

  incomplete_years <- completeness |>
    dplyr::filter(lengths(missing_continents) > 0)

  if (nrow(incomplete_years) > 0) {
    missing_labels <- incomplete_years |>
      dplyr::mutate(
        missing_label = purrr::map_chr(
          missing_continents,
          ~ paste(.x, collapse = ", ")
        ),
        label = glue::glue("{year}: missing {missing_label}")
      ) |>
      dplyr::pull(label)
    stop(glue::glue(
      "Incomplete yearly global inputs detected: {paste(missing_labels, collapse = '; ')}"
    ))
  }

  # 按年份和预设大洲顺序返回整理后的文件清单。
  file_info |>
    dplyr::arrange(year, match(continent, expected_continents))
}

# 将输入 parquet 文件整理为“年份 -> 文件向量”的映射。
build_year_file_groups <- function(
  parquet_files,
  expected_continents = EXPECTED_CONTINENTS,
  min_year = MIN_YEAR,
  max_year = MAX_YEAR
) {
  # 先解析文件元数据并完成完整性校验。
  file_info <- parse_input_file_info(
    parquet_files = parquet_files,
    expected_continents = expected_continents,
    min_year = min_year,
    max_year = max_year
  )

  # 仅按年份拆分，供主流程逐年处理。
  year_groups <- split(
    file_info$path,
    factor(file_info$year, levels = sort(unique(file_info$year)))
  )

  # 记录生成的年份分组规模。
  log_info("Built {length(year_groups)} yearly groups from {nrow(file_info)} parquet files")
  year_groups
}

# 将年份边界规范为单个四位整数。
validate_year_bound <- function(year_value, param_name) {
  checkmate::assert_integerish(year_value, len = 1, lower = 1000, upper = 9999, any.missing = FALSE, .var.name = param_name)
  as.integer(year_value)
}

# 将年份上下限转成日志可读的闭区间标签。
format_year_range_label <- function(min_year, max_year) {
  glue::glue("{min_year}-{max_year}")
}

# 按给定年份区间过滤解析后的文件信息表。
filter_file_info_by_year <- function(file_info, min_year = MIN_YEAR, max_year = MAX_YEAR) {
  # 直接按最小和最大年份过滤文件信息。
  filtered_file_info <- file_info |>
    dplyr::filter(year >= min_year, year <= max_year)

  # 若过滤后为空，则给出可用年份帮助定位问题。
  if (nrow(filtered_file_info) == 0) {
    available_years <- sort(unique(file_info$year))
    stop(glue::glue(
      "No input files matched the selected year range ({format_year_range_label(min_year, max_year)}). Available years: {paste(available_years, collapse = ', ')}"
    ))
  }

  # 记录最终命中的年份集合。
  log_info(
    "Year range {format_year_range_label(min_year, max_year)}; matched {paste(sort(unique(filtered_file_info$year)), collapse = ', ')}"
  )

  filtered_file_info
}

# 将同一年份的多个大洲 parquet 合并读取为一个数据框。
load_year_data <- function(year, year_files) {
  # 记录当前年份及其来源文件。
  log_info("[{year}] Load {length(year_files)} continent files")
  log_info("[{year}] Files: {paste(basename(year_files), collapse = ', ')}")

  # 利用 Arrow 数据集统一读取并收集到内存。
  df <- arrow::open_dataset(
    sources = year_files,
    format = "parquet",
    unify_schemas = TRUE
  ) |>
    dplyr::collect() |>
    tibble::as_tibble()

  # 记录合并后的原始行数。
  log_info("[{year}] Loaded {nrow(df)} rows before species filter")
  df
}

# =================================================================================================
# 按候选物种 speciesKey 过滤
# =================================================================================================
# 保留 speciesKey 在候选集合内的记录，提前缩减数据量以降低后续清洗开销。
# 兼容 GBIF 历史数据中 specieskey / speciesKey 两种列名风格。
#
# 参数：
#   df: 输入数据框
#   candidate_keys: load_candidate_species_keys() 返回的整数向量
#
# 返回：
#   仅保留目标物种记录的数据框
filter_by_species_key <- function(df, candidate_keys) {
  # 自动兼容 specieskey / speciesKey 两种列名。
  species_col <- if ("specieskey" %in% names(df)) "specieskey" else "speciesKey"
  if (!species_col %in% names(df)) {
    stop("Input dataframe must contain 'specieskey' or 'speciesKey' column.")
  }
  # 按候选物种键过滤记录并记录行数变化。
  n_in <- nrow(df)
  df_filtered <- df |>
    dplyr::filter(as.integer(.data[[species_col]]) %in% candidate_keys)
  log_filter_step("filter_by_species_key", n_in, nrow(df_filtered))
  return(df_filtered)
}

# =================================================================================================
# 检查输出文件的有效性
# =================================================================================================

check_output_file <- function(path) {
  # 文件不存在时直接进入重处理流程。
  if (!file.exists(path)) {
    return("not_found")
  }

  # 尝试读取已有输出，区分“可跳过”和“损坏需重跑”。
  tryCatch(
    {
      data <- arrow::read_parquet(path)
      if (nrow(data) == 0) {
        log_info("Valid empty output; skip: {path}")
        return("skip")
      }
      log_info("Valid output; skip: {path}")
      return("skip")
    },
    error = function(e) {
      log_warn("Output file read failed (corrupt): {path}. Error: {e$message}")
      file.remove(path)
      return("reprocess")
    }
  )
}

# =================================================================================================
# 处理前后对比日志
# =================================================================================================
log_filter_step <- function(step_name, n_in, n_out, warn_threshold = NULL) {
  # 计算本步骤的删除行数与删除比例。
  n_removed <- n_in - n_out
  deletion_ratio <- if (n_in > 0) n_removed / n_in else 0
  pct_removed <- if (n_in > 0) round(100 * deletion_ratio, 2) else 0
  log_info("[{step_name}] In {n_in} | Out {n_out} | Removed {n_removed} ({pct_removed}%)")

  # 超过阈值时额外输出 warning。
  if (!is.null(warn_threshold)) {
    warn_threshold <- as.numeric(warn_threshold)
    checkmate::assert_number(warn_threshold, lower = 0, upper = 1, finite = TRUE, .var.name = glue::glue("{step_name} warn_threshold"))
  }
  if (!is.null(warn_threshold) && n_in > 0 && n_removed > 0 && deletion_ratio > warn_threshold) {
    log_warn(
      "[{step_name}] Removal ratio {pct_removed}% exceeds warning threshold {round(100 * warn_threshold, 2)}%"
    )
  }
}

column_has_nonempty_values <- function(x) {
  # 空向量直接视为没有有效值。
  if (length(x) == 0) {
    return(FALSE)
  }

  # 因子先转字符，避免把 level 误当作有效值。
  if (is.factor(x)) {
    x <- as.character(x)
  }

  # 字符列要求至少存在一个非空白字符串。
  if (is.character(x)) {
    return(any(!is.na(x) & nzchar(trimws(x))))
  }

  # 其他类型只要存在非 NA 即视为有效。
  any(!is.na(x))
}

validate_module_input_columns <- function(
  df,
  required_cols = c(SPECIES_COL, LON, LAT, DATASET_COL, UNCERTAINTY_COL, YEAR_COL),
  context = "module input"
) {
  # 先验证关键列是否存在，且输入至少包含一行数据。
  checkmate::assert_names(names(df), must.include = required_cols, .var.name = glue::glue("{context} columns"))
  checkmate::assert_data_frame(df, min.rows = 1, .var.name = context)

  # 标记那些整列都没有有效值的关键字段。
  empty_cols <- required_cols[
    !vapply(required_cols, function(col) column_has_nonempty_values(df[[col]]), logical(1))
  ]

  # 任一关键列完全为空时直接中止。
  if (length(empty_cols) > 0) {
    stop(glue::glue(
      "{context} has required columns with no non-empty values: {paste(empty_cols, collapse = ', ')}"
    ))
  }

  # 记录关键输入列校验通过。
  log_info(
    "[{context}] Required columns OK: {paste(required_cols, collapse = ', ')}"
  )

  invisible(TRUE)
}

dataset_summary_to_flags <- function(summary_df, dataset_col, pass_col, step_name) {
  # 先确认 CoordinateCleaner 返回的是表格结果。
  if (!is.data.frame(summary_df)) {
    stop(glue::glue("{step_name} must return a data.frame for dataset-level summaries."))
  }

  # 检查通过标记列是否存在。
  if (!pass_col %in% names(summary_df)) {
    stop(glue::glue(
      "{step_name} dataset summary is missing required column '{pass_col}'."
    ))
  }

  # 兼容多种数据集标识输出格式。
  dataset_values <- NULL
  if (dataset_col %in% names(summary_df)) {
    dataset_values <- summary_df[[dataset_col]]
  } else if ("dataset" %in% names(summary_df)) {
    dataset_values <- summary_df[["dataset"]]
  } else {
    summary_rownames <- rownames(summary_df)
    if (!is.null(summary_rownames) && length(summary_rownames) == nrow(summary_df)) {
      dataset_values <- summary_rownames
    }
  }

  # 如果无法识别数据集键，则终止并提示上游输出异常。
  if (is.null(dataset_values)) {
    stop(glue::glue(
      "{step_name} dataset summary does not expose dataset identifiers via '{dataset_col}', 'dataset', or row names."
    ))
  }

  # 统一整理为 dataset -> pass 的标记表。
  flags_tbl <- tibble::tibble(
    !!dataset_col := as.character(dataset_values),
    pass = as.logical(summary_df[[pass_col]])
  )

  # 防止同一 dataset 被重复汇总。
  duplicate_datasets <- flags_tbl |>
    dplyr::count(.data[[dataset_col]], name = "n_rows") |>
    dplyr::filter(n_rows > 1)

  if (nrow(duplicate_datasets) > 0) {
    stop(glue::glue(
      "{step_name} produced duplicate dataset summaries for: {paste(duplicate_datasets[[dataset_col]], collapse = ', ')}"
    ))
  }

  flags_tbl
}

log_dataset_flag_summary <- function(step_name, flags) {
  # 统计不同数据集级检查结果的数量。
  n_pass <- sum(flags %in% TRUE)
  n_fail <- sum(flags %in% FALSE)
  n_undetermined <- sum(is.na(flags))
  log_info(
    "[{step_name}] Pass {n_pass} | Fail {n_fail} | NA {n_undetermined}"
  )
}

combine_dataset_test_flags <- function(flag_tbl, pass_cols) {
  # 至少需要一个激活的测试结果列才能合并。
  if (length(pass_cols) == 0) {
    stop("combine_dataset_test_flags requires at least one active pass column.")
  }

  # 按行汇总多个测试结果，优先保留失败结论。
  flag_tbl |>
    dplyr::rowwise() |>
    dplyr::mutate(
      combined_pass = {
        pass_values <- c_across(dplyr::all_of(pass_cols))
        if (any(!is.na(pass_values) & !pass_values)) {
          FALSE
        } else if (all(!is.na(pass_values)) && all(pass_values)) {
          TRUE
        } else {
          NA
        }
      }
    ) |>
    dplyr::ungroup()
}

build_undetermined_cd_round_summary <- function(dataset_id) {
  # 构造 run_cd_round_by_dataset 需要的稳定摘要格式。
  data.frame(
    dataset = as.character(dataset_id),
    summary = NA
  )
}

build_cd_round_summary <- function(result, dataset_id) {
  # 将 CoordinateCleaner::cd_round 的输出收敛为稳定的两列摘要。
  if (!is.data.frame(result) || nrow(result) != 1) {
    return(build_undetermined_cd_round_summary(dataset_id))
  }

  summary_value <- NA
  if ("summary" %in% names(result)) {
    summary_value <- as.logical(result[["summary"]][1])
  }

  dataset_value <- dataset_id
  if ("dataset" %in% names(result) && !is.na(result[["dataset"]][1])) {
    dataset_value <- as.character(result[["dataset"]][1])
  }

  data.frame(
    dataset = dataset_value,
    summary = summary_value
  )
}

run_cd_round_single_dataset <- function(data, lon, lat, dataset_col) {
  # 单个 datasetKey 运行 cd_round，避免一个异常数据集终止全年处理。
  dataset_id <- unique(as.character(data[[dataset_col]]))
  if (length(dataset_id) != 1) {
    stop("run_cd_round_single_dataset requires exactly one datasetKey.")
  }

  # 捕获 CoordinateCleaner 3.0.1 在退化坐标分布上可能触发的 quantile/NaN 错误。
  result <- tryCatch(
    CoordinateCleaner::cd_round(
      x = data,
      lon = lon,
      lat = lat,
      ds = dataset_col,
      value = "dataset",
      graphs = FALSE,
      verbose = FALSE
    ),
    error = function(err) {
      error_message <- conditionMessage(err)
      log_warn(
        "CoordinateCleaner::cd_round failed for datasetKey {dataset_id}; preserving rows as undetermined. Error: {error_message}"
      )
      build_undetermined_cd_round_summary(dataset_id)
    }
  )

  # 非标准输出也按未定处理，保证下游合并逻辑稳定。
  if (!is.data.frame(result) || nrow(result) != 1) {
    log_warn(
      "CoordinateCleaner::cd_round returned a non-standard summary for datasetKey {dataset_id}; preserving rows as undetermined."
    )
    return(build_undetermined_cd_round_summary(dataset_id))
  }

  build_cd_round_summary(result, dataset_id)
}

run_cd_round_by_dataset <- function(data, lon, lat, dataset_col) {
  # 按 datasetKey 拆分后逐个运行 cd_round，以隔离 CoordinateCleaner 内部异常。
  dataset_splits <- split(
    x = data,
    f = data[[dataset_col]],
    drop = TRUE
  )

  # 汇总所有 datasetKey 的周期性检查结果。
  summaries <- lapply(
    dataset_splits,
    run_cd_round_single_dataset,
    lon = lon,
    lat = lat,
    dataset_col = dataset_col
  )

  do.call("rbind.data.frame", summaries)
}

write_parquet_safely <- function(df, path) {
  # 先在目标目录生成临时文件，避免半写入状态。
  tmp_path <- tempfile(
    pattern = paste0(basename(path), "_"),
    tmpdir = dirname(path),
    fileext = ".tmp.parquet"
  )

  # 无论成功或失败，都清理残留临时文件。
  on.exit(
    {
      if (file.exists(tmp_path)) {
        file.remove(tmp_path)
      }
    },
    add = TRUE
  )

  # 先写临时文件，再原子性替换正式输出。
  arrow::write_parquet(df, tmp_path)

  if (file.exists(path)) {
    file.remove(path)
  }

  # 重命名失败时直接报错，避免误以为写出成功。
  if (!file.rename(tmp_path, path)) {
    stop(glue::glue("Failed to move temporary parquet file into place: {path}"))
  }
}

# =================================================================================================
# 输入数据预处理
# =================================================================================================
# NA 过滤、坐标不确定性上限过滤，以及 cc_val 有效性检查。
# 在分块前对全量数据运行一次，减少后续各块的处理开销。
# 参数：
#   df: 输入数据框
#   lon: 经度列名
#   lat: 纬度列名
#   uncertainty_col: 坐标不确定性列名（米）
#   species_col: 物种名列名
#   max_uncertainty_m: 允许的最大坐标不确定性（米）；NA 仍表示保留该行
prepare_input <- function(
  df,
  lon = "decimalLongitude",
  lat = "decimalLatitude",
  uncertainty_col = "coordinateUncertaintyInMeters",
  species_col = "species",
  max_uncertainty_m = 10
) {
  # 统一完成基础字段筛选和坐标合法性检查。
  log_info("Start: preprocess input")

  # 记录预处理前的行数，供后续日志对比
  n_in <- nrow(df)
  prepared <- df |>
    dplyr::filter(
      # 丢弃缺经纬度的记录
      !is.na(.data[[lon]]), !is.na(.data[[lat]]),
      # 丢弃缺种名或种名为空的记录
      !is.na(.data[[species_col]]), .data[[species_col]] != "",
      # 保留不确定性缺失或不超过上限的记录
      is.na(.data[[uncertainty_col]]) | .data[[uncertainty_col]] <= max_uncertainty_m
    )
  # 输出本步筛选前后的行数与剔除比例
  log_filter_step("prepare_input", n_in, nrow(prepared))

  result <- CoordinateCleaner::cc_val(x = prepared, lon = lon, lat = lat,
                       value = "clean", verbose = FALSE) |>
    tibble::as_tibble()

  # 输出坐标校验后的行数变化
  log_filter_step("cc_val", nrow(prepared), nrow(result))

  # 返回预处理后的数据框
  return(result)
}

# =================================================================================================
# 坐标清洗通用包装
# =================================================================================================
# CoordinateCleaner 的各个 cc_* 函数均使用 value = "clean" 返回过滤后的数据框。
# 这里统一封装日志与空输入处理。

# 串行执行单个 CoordinateCleaner 步骤并记录行数变化。
run_serial_cleaning_step <- function(df, step_name, cleaner) {
  # 空输入时直接返回，避免无意义调用底层清洗函数。
  n_in <- nrow(df)
  if (n_in == 0) {
    log_info("{step_name} skip: empty input")
    return(tibble::as_tibble(df))
  }

  # 执行实际清洗函数并统一转换为 tibble。
  result <- cleaner(df) |>
    tibble::as_tibble()

  # 记录该步骤的过滤效果。
  log_filter_step(step_name, n_in, nrow(result))
  result
}

# =================================================================================================
# 坐标清洗：cc_aohi
# =================================================================================================
run_cc_aohi <- function(
  df,
  lon = "decimalLongitude",
  lat = "decimalLatitude",
  species_col = "species",
  taxa = AOHI_TAXA,
  buffer = AOHI_BUFFER
) {
  # 清除位于高观测热点附近的可疑坐标。
  log_info("Start: cc_aohi hotspot check")
  run_serial_cleaning_step(
    df = df,
    step_name = "run_cc_aohi",
    cleaner = function(data) {
      # 调用 CoordinateCleaner 执行 aohi 检测。
      CoordinateCleaner::cc_aohi(
        x = data,
        lon = lon,
        lat = lat,
        species = species_col,
        taxa = taxa,
        buffer = buffer,
        geod = TRUE,
        value = "clean",
        verbose = FALSE
      )
    }
  )
}

# =================================================================================================
# 坐标清洗：cc_dupl
# =================================================================================================
run_cc_dupl <- function(
  df,
  lon = "decimalLongitude",
  lat = "decimalLatitude",
  species_col = "species"
) {
  # 删除同物种在同一坐标上的重复记录。
  log_info("Start: cc_dupl")
  run_serial_cleaning_step(
    df = df,
    step_name = "run_cc_dupl",
    cleaner = function(data) {
      # 调用 CoordinateCleaner 执行重复点过滤。
      CoordinateCleaner::cc_dupl(
        x = data,
        lon = lon,
        lat = lat,
        species = species_col,
        value = "clean",
        verbose = FALSE
      )
    }
  )
}

# =================================================================================================
# 坐标清洗：cc_equ
# =================================================================================================
run_cc_equ <- function(
  df,
  lon = "decimalLongitude",
  lat = "decimalLatitude"
) {
  # 识别经纬度数值完全相同的可疑坐标。
  log_info("Start: cc_equ")
  run_serial_cleaning_step(
    df = df,
    step_name = "run_cc_equ",
    cleaner = function(data) {
      # 调用 CoordinateCleaner 执行等值经纬度检测。
      CoordinateCleaner::cc_equ(
        x = data,
        lon = lon,
        lat = lat,
        test = "absolute",
        value = "clean",
        verbose = FALSE
      )
    }
  )
}

# =================================================================================================
# 坐标清洗：cc_gbif
# =================================================================================================
run_cc_gbif <- function(
  df,
  lon = "decimalLongitude",
  lat = "decimalLatitude",
  species_col = "species",
  buffer = GBIF_BUFFER
) {
  # 剔除靠近 GBIF 总部坐标的可疑记录。
  log_info("Start: cc_gbif")
  run_serial_cleaning_step(
    df = df,
    step_name = "run_cc_gbif",
    cleaner = function(data) {
      # 调用 CoordinateCleaner 执行 GBIF 总部点过滤。
      CoordinateCleaner::cc_gbif(
        x = data,
        lon = lon,
        lat = lat,
        species = species_col,
        buffer = buffer,
        geod = TRUE,
        verify = FALSE,
        value = "clean",
        verbose = FALSE
      )
    }
  )
}

# =================================================================================================
# 坐标清洗：cc_inst
# =================================================================================================
run_cc_inst <- function(
  df,
  lon = "decimalLongitude",
  lat = "decimalLatitude",
  species_col = "species",
  buffer = INSTITUTIONS_BUFFER,
  geod = INSTITUTIONS_GEOD,
  verify_mltpl = INSTITUTIONS_VERIFY_MULTPL
) {
  # 剔除靠近生物标本机构坐标的可疑记录。
  log_info("Start: cc_inst")
  run_serial_cleaning_step(
    df = df,
    step_name = "run_cc_inst",
    cleaner = function(data) {
      # 调用 CoordinateCleaner 执行机构坐标过滤。
      CoordinateCleaner::cc_inst(
        x = data,
        lon = lon,
        lat = lat,
        species = species_col,
        buffer = buffer,
        geod = geod,
        verify = FALSE,
        verify_mltpl = verify_mltpl,
        value = "clean",
        verbose = FALSE
      )
    }
  )
}

# =================================================================================================
# 坐标清洗：cc_zero
# =================================================================================================
run_cc_zero <- function(
  df,
  lon = "decimalLongitude",
  lat = "decimalLatitude",
  buffer = ZERO_BUFFER
) {
  # 剔除位于零点附近的可疑坐标。
  log_info("Start: cc_zero")
  run_serial_cleaning_step(
    df = df,
    step_name = "run_cc_zero",
    cleaner = function(data) {
      # 调用 CoordinateCleaner 执行零坐标检测。
      CoordinateCleaner::cc_zero(
        x = data,
        lon = lon,
        lat = lat,
        buffer = buffer,
        value = "clean",
        verbose = FALSE
      )
    }
  )
}

# =================================================================================================
# 坐标清洗：cc_cen
# =================================================================================================
run_cc_cen <- function(
  df,
  lon = "decimalLongitude",
  lat = "decimalLatitude",
  species_col = "species",
  buffer = CENTROIDS_BUFFER,
  test = CENTROIDS_TEST
) {
  # 剔除落在国家或省级质心附近的可疑坐标。
  log_info("Start: cc_cen")
  run_serial_cleaning_step(
    df = df,
    step_name = "run_cc_cen",
    cleaner = function(data) {
      # 调用 CoordinateCleaner 执行政治质心检测。
      CoordinateCleaner::cc_cen(
        x = data,
        lon = lon,
        lat = lat,
        species = species_col,
        buffer = buffer,
        geod = TRUE,
        verify = FALSE,
        test = test,
        value = "clean",
        verbose = FALSE
      )
    }
  )
}

# =================================================================================================
# 坐标清洗流水线：按固定顺序执行 7 个独立清洗函数
# =================================================================================================
run_coordinate_cleaning_pipeline <- function(
  df,
  lon = "decimalLongitude",
  lat = "decimalLatitude",
  species_col = "species"
) {
  # 按预设顺序串联独立坐标清洗步骤。
  df |>
    # 过滤高观测密度热点附近的异常记录。
    run_cc_aohi(
      lon = lon,
      lat = lat,
      species_col = species_col
    ) |>
    # 删除同物种重复坐标。
    run_cc_dupl(
      lon = lon,
      lat = lat,
      species_col = species_col
    ) |>
    # 删除经纬度绝对值相等的可疑坐标。
    run_cc_equ(
      lon = lon,
      lat = lat
    ) |>
    # 删除靠近 GBIF 总部的记录。
    run_cc_gbif(
      lon = lon,
      lat = lat,
      species_col = species_col
    ) |>
    # 删除靠近机构地址的记录。
    run_cc_inst(
      lon = lon,
      lat = lat,
      species_col = species_col
    ) |>
    # 删除零点附近记录。
    run_cc_zero(
      lon = lon,
      lat = lat
    ) |>
    # 删除政治质心附近记录。
    run_cc_cen(
      lon = lon,
      lat = lat,
      species_col = species_col
    )
}

# =================================================================================================
# 数据集属性检查
# =================================================================================================
# 使用 CoordinateCleaner 的 dataset-level 函数分别执行 ddmm 与 periodicity 检测。
# 注意：当前环境的 CoordinateCleaner 3.0.1 导出的真实函数名为 cd_ddmm() 与 cd_round()。
#
# 参数：
#   df: 输入数据框
#   lon: 经度列名
#   lat: 纬度列名
#   dataset_col: 数据集键列名
#   min_dataset_records: 仅对记录数严格大于该阈值的 datasetKey 执行数据集检查
#   min_unique_coords: 仅对唯一坐标点数达到该阈值的 datasetKey 执行 cd_round
#
# 返回：
#   经过数据集属性检查的数据框（仅保留通过检查的记录）
run_dataset_check <- function(
  df,
  lon = "decimalLongitude",
  lat = "decimalLatitude",
  dataset_col = "datasetKey",
  min_dataset_records = DATASET_CHECK_MIN_RECORDS,
  min_unique_coords = DATASET_CHECK_MIN_UNIQUE_COORDS,
  warn_threshold = MAX_DELETION_RATIO
) {
  # 对 datasetKey 级别的坐标模式异常做二次过滤。
  log_info("Start: dataset check (cd_ddmm + cd_round)")
  checkmate::assert_names(names(df), must.include = c(lon, lat, dataset_col), .var.name = "run_dataset_check columns")

  # 空输入直接返回，避免下游统计报错。
  n_before <- nrow(df)
  if (n_before == 0) {
    log_info("run_dataset_check skip: empty input")
    return(tibble::as_tibble(df))
  }

  # 先挂上行号，便于最终恢复原始顺序。
  df_with_row_id <- df |>
    dplyr::mutate(.row_id = dplyr::row_number())

  # 将完整记录和缺失关键字段的记录拆开处理。
  complete_idx <- !is.na(df_with_row_id[[lon]]) &
    !is.na(df_with_row_id[[lat]]) &
    !is.na(df_with_row_id[[dataset_col]])
  n_complete <- sum(complete_idx)
  n_incomplete <- sum(!complete_idx)

  if (n_incomplete > 0) {
    log_info("{n_incomplete} rows skip dataset check (missing {lon}/{lat}/{dataset_col}); kept")
  }

  # 没有 complete case 时不做 dataset-level 检查。
  if (n_complete == 0) {
    log_warn("No complete cases for dataset check; returning input unchanged")
    return(tibble::as_tibble(df))
  }

  # 校验 dataset 记录阈值参数。
  min_dataset_records <- as.numeric(min_dataset_records)
  checkmate::assert_number(min_dataset_records, lower = 0, finite = TRUE, .var.name = "min_dataset_records")

  # 校验 periodicity 唯一坐标阈值参数。
  min_unique_coords <- as.numeric(min_unique_coords)
  checkmate::assert_number(min_unique_coords, lower = 1, finite = TRUE, .var.name = "min_unique_coords")

  # 拆分出 complete case 与需原样保留的记录。
  df_complete <- df_with_row_id[complete_idx, , drop = FALSE]
  df_incomplete <- df_with_row_id[!complete_idx, , drop = FALSE]

  # 统计每个 datasetKey 的 complete-case 记录数。
  dataset_sizes <- df_complete |>
    dplyr::count(.data[[dataset_col]], name = "n_dataset_records") |>
    dplyr::arrange(.data[[dataset_col]])

  # 仅对记录数超过阈值的 datasetKey 执行数据集级检查。
  eligible_datasets <- dataset_sizes |>
    dplyr::filter(n_dataset_records > min_dataset_records)

  skipped_datasets <- dataset_sizes |>
    dplyr::filter(n_dataset_records <= min_dataset_records)

  if (nrow(skipped_datasets) > 0) {
    log_info(
      "Skip dataset check for {nrow(skipped_datasets)} datasets (<= {min_dataset_records} complete rows); keep {sum(skipped_datasets$n_dataset_records)} rows"
    )
  }

  if (nrow(eligible_datasets) == 0) {
    log_warn(
      "No datasetKey groups exceed {min_dataset_records} complete records; returning input unchanged"
    )
    return(tibble::as_tibble(df))
  }

  # 取出需要接受 dataset-level 检查的完整记录。
  df_complete_checked_input <- df_complete |>
    dplyr::semi_join(
      eligible_datasets |>
        dplyr::select(dplyr::all_of(dataset_col)),
      by = dataset_col
    ) |>
    dplyr::mutate("{dataset_col}" := as.character(.data[[dataset_col]]))

  df_complete_skipped <- df_complete |>
    dplyr::anti_join(
      eligible_datasets |>
        dplyr::select(dplyr::all_of(dataset_col)),
      by = dataset_col
    )

  # 准备数据集级通过标记表，并逐步拼入各项测试结果。
  df_complete_checked_base <- as.data.frame(df_complete_checked_input)

  dataset_flags <- df_complete_checked_input |>
    dplyr::distinct(.data[[dataset_col]]) |>
    dplyr::arrange(.data[[dataset_col]])
  pass_cols <- character()

  # 运行 ddmm 检查，识别度分转换错误导致的模式。
  ddmm_summary <- CoordinateCleaner::cd_ddmm(
    x = df_complete_checked_base,
    lon = lon,
    lat = lat,
    ds = dataset_col,
    value = "dataset",
    verbose = FALSE
  )

  ddmm_flags <- dataset_summary_to_flags(
    summary_df = ddmm_summary,
    dataset_col = dataset_col,
    pass_col = "pass",
    step_name = "CoordinateCleaner::cd_ddmm"
  ) |>
    dplyr::rename(pass_ddmm = pass)

  log_dataset_flag_summary("CoordinateCleaner::cd_ddmm", ddmm_flags$pass_ddmm)
  dataset_flags <- dplyr::left_join(dataset_flags, ddmm_flags, by = dataset_col)
  pass_cols <- c(pass_cols, "pass_ddmm")

  # 先统计每个 datasetKey 的唯一坐标点数。
  periodicity_dataset_sizes <- df_complete_checked_input |>
    dplyr::distinct(
      .data[[dataset_col]],
      .data[[lon]],
      .data[[lat]]
    ) |>
    dplyr::count(.data[[dataset_col]], name = "n_unique_coords") |>
    dplyr::arrange(.data[[dataset_col]])

  periodicity_eligible_datasets <- periodicity_dataset_sizes |>
    dplyr::filter(n_unique_coords >= min_unique_coords)

  periodicity_skipped_datasets <- periodicity_dataset_sizes |>
    dplyr::filter(n_unique_coords < min_unique_coords)

  if (nrow(periodicity_skipped_datasets) > 0) {
    log_info(
      "Skip cd_round for {nrow(periodicity_skipped_datasets)} datasets (< {min_unique_coords} unique coords); keep rows"
    )
  }

  if (nrow(periodicity_eligible_datasets) == 0) {
    log_warn(
      "No datasetKey groups meet the unique-coordinate threshold for CoordinateCleaner::cd_round; preserving all rows for periodicity."
    )
  } else {
    # 仅对唯一坐标足够多的数据集执行 periodicity 检查。
    periodicity_input <- df_complete_checked_input |>
      dplyr::semi_join(
        periodicity_eligible_datasets |>
          dplyr::select(dplyr::all_of(dataset_col)),
        by = dataset_col
      ) |>
      as.data.frame()

    periodicity_summary <- run_cd_round_by_dataset(
      data = periodicity_input,
      lon = lon,
      lat = lat,
      dataset_col = dataset_col
    )

    periodicity_flags <- dataset_summary_to_flags(
      summary_df = periodicity_summary,
      dataset_col = dataset_col,
      pass_col = "summary",
      step_name = "CoordinateCleaner::cd_round"
    ) |>
      dplyr::rename(pass_periodicity = pass)

    log_dataset_flag_summary(
      "CoordinateCleaner::cd_round",
      periodicity_flags$pass_periodicity
    )
    dataset_flags <- dplyr::left_join(
      dataset_flags,
      periodicity_flags,
      by = dataset_col
    )
    pass_cols <- c(pass_cols, "pass_periodicity")
  }

  # 将多个数据集级测试结果汇总为单个 combined_pass 标记。
  dataset_flags <- combine_dataset_test_flags(
    flag_tbl = dataset_flags,
    pass_cols = pass_cols
  ) |>
    dplyr::mutate(.has_dataset_summary = TRUE)

  log_dataset_flag_summary("run_dataset_check combined", dataset_flags$combined_pass)

  # 将数据集级结果回写到逐行记录上。
  df_complete_checked <- dplyr::left_join(
    df_complete_checked_input,
    dataset_flags |>
      dplyr::select(dplyr::all_of(dataset_col), combined_pass, .has_dataset_summary),
    by = dataset_col
  )

  n_missing_summary <- sum(is.na(df_complete_checked$.has_dataset_summary))
  if (n_missing_summary > 0) {
    log_warn(
      "Dataset check did not return summaries for {n_missing_summary} complete rows; preserving those rows."
    )
  }

  n_undetermined_rows <- sum(
    is.na(df_complete_checked$combined_pass) &
      !is.na(df_complete_checked$.has_dataset_summary)
  )
  if (n_undetermined_rows > 0) {
    log_warn(
      "Dataset check returned undetermined results for {n_undetermined_rows} complete rows; preserving those rows."
    )
  }

  # 仅删除明确判定失败的数据集记录。
  keep_flags <- is.na(df_complete_checked$combined_pass) | df_complete_checked$combined_pass

  # 将通过检查、被跳过检查和不完整记录重新拼回完整数据。
  df_checked <- dplyr::bind_rows(
    df_complete_checked[keep_flags, , drop = FALSE],
    df_complete_skipped,
    df_incomplete
  ) |>
    dplyr::arrange(.row_id) |>
    dplyr::select(-.row_id, -combined_pass, -.has_dataset_summary) |>
    tibble::as_tibble()

  # 记录数据集级检查后的总体行数变化。
  n_after <- nrow(df_checked)
  log_filter_step(
    step_name = "run_dataset_check",
    n_in = n_before,
    n_out = n_after,
    warn_threshold = warn_threshold
  )
  return(df_checked)
}

# =================================================================================================
# 主流程：按年份聚合处理 step3_download_aws 目录下的全球 parquet 数据
# =================================================================================================
#
# 整个流程分为以下步骤：
# 1. 定义常量：输入目录、输出目录
# 2. 获取输入目录中所有的 parquet 文件，并按年份分组
# 3. 对每个年份聚合同年六个大洲文件，统一读取、清洗并输出

log_info("Start GBIF cleaning")

parquet_files <- list.files(INPUT_DIR, pattern = "\\.parquet$", full.names = TRUE)
log_info("Found {length(parquet_files)} parquet files in {INPUT_DIR}")

if (length(parquet_files) == 0) {
  stop(glue::glue("No parquet files found in {INPUT_DIR}"))
}

# 创建输出目录
dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)

# 加载候选物种 speciesKey（只加载一次，所有文件共用）
candidate_species_keys <- load_candidate_species_keys(CANDIDATE_SPECIES_FILE)

# 按年份组织输入文件
year_groups <- build_year_file_groups(
  parquet_files,
  min_year = MIN_YEAR,
  max_year = MAX_YEAR
)
n_years <- length(year_groups)
log_info("Years to process: {n_years}")

# 逐年处理
for (i in seq_len(n_years)) {
  year <- names(year_groups)[i]
  year_files <- unname(year_groups[[i]])
  base_name <- glue::glue("{OUTPUT_FILE_PREFIX}_{year}")
  out_path <- file.path(OUTPUT_DIR, paste0(base_name, ".parquet"))

  # 检查输出文件是否已存在且有效
  check_status <- check_output_file(out_path)
  if (check_status == "skip") {
    next
  }

  cat("\n")
  log_info("Year {i}/{n_years}: {year}")

  # 读取全年全球 parquet 数据，先按候选物种过滤，再预处理
  df_raw <- load_year_data(year = year, year_files = year_files)
  validate_module_input_columns(
    df_raw,
    context = glue::glue("[{year}] module input")
  )

  df <- df_raw |>
    # 筛选目标物种：维管植物中的乔灌草
    filter_by_species_key(candidate_species_keys) |>
    # 数据清洗
    prepare_input(
        lon = LON,
        lat = LAT,
        uncertainty_col = UNCERTAINTY_COL,
        species_col = SPECIES_COL,
        max_uncertainty_m = MAX_UNCERTAINTY
    )
  log_info("[{year}] Rows after species filter + preprocessing: {nrow(df)}")

  # 执行清洗步骤
  df_clean <- run_coordinate_cleaning_pipeline(
    df = df,
    lon = LON,
    lat = LAT,
    species_col = SPECIES_COL
  )

  # 执行清洗步骤 2: 数据集属性检查
  df_clean <- run_dataset_check(
    df = df_clean,
    lon = LON,
    lat = LAT,
    dataset_col = DATASET_COL,
    min_dataset_records = DATASET_CHECK_MIN_RECORDS,
    warn_threshold = MAX_DELETION_RATIO
  )

  # 对比清洗前后数据的差异
  log_filter_step(
    step_name = glue::glue("{base_name}_overall_cleaning"),
    n_in = nrow(df),
    n_out = nrow(df_clean),
    warn_threshold = MAX_DELETION_RATIO
  )
  cat("\n")

  # 写出结果（out_path 已在循环开头定义）
  write_parquet_safely(df_clean, out_path)
}
