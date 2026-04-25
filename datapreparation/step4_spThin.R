# =================================================================================================
# 空间稀疏化流程：
#   1. 读取 DataPreparation/step4_clean.R 输出的年度全球清洗结果
#   2. 按 year-species-lon-lat 去重，避免重复点干扰 spThin 阈值与结果
#   3. 根据物种记录数分布计算动态阈值，仅对高记录数物种执行 spThin
#   4. 按 year × species 并行稀疏化，并与低记录数物种数据拼回
#
# 参考文档：
#   https://cran.r-project.org/web/packages/spThin/refman/spThin.html
#
# 输入数据：
#   data/GBIF_clean/global_[year].parquet
#
# 输出数据：data/GBIF_thinned/global_[year].parquet
#   命名规则：每个年份输出一个全年全球空间稀疏化结果文件
#   例如：global_2020.parquet
#
# 可配置参数：
#   MIN_YEAR / MAX_YEAR：处理年份区间，必须填写四位整数
#   N_WORKERS：spThin 并行工作进程数
#   THIN_PAR / REPS / QUANTILE_PROB：spThin 的距离阈值、重复次数与动态阈值分位数
#   MAX_DELETION_RATIO：去重或稀疏化删除比例超过该阈值时记录 warning
#
# 日志输出：
#   data/.logs/step4_spThin.log
#
# 注意：
# - 本模块不重复执行 CoordinateCleaner，只处理 step4_clean.R 已清洗的数据
# - spThin 如果并行进程数设置太高，容易被系统杀掉，导致失败
# - 输出目录与输入目录分离，避免覆盖未稀疏化的清洗结果
# =================================================================================================


library(arrow)
library(tidyverse)
library(glue)
library(spThin)
library(parallel)
library(logger)


# =================================================================================================
# 输入输出目录
INPUT_DIR <- "data/GBIF_clean"  # step4_clean.R 输出目录
OUTPUT_DIR <- "data/GBIF_thinned"  # spThin 稀疏化输出目录

# 输入输出命名参数
INPUT_FILE_REGEX <- "^global_([0-9]{4})\\.parquet$"  # 输入文件命名模式：global_[year].parquet
OUTPUT_FILE_PREFIX <- "global"  # 年度全球输出文件前缀

# spThin 并行工作进程数
N_WORKERS <- 3

# 删除告警阈值；超过该比例时记录 warning，但不回退结果
MAX_DELETION_RATIO <- 0.5

# 处理的年份
MIN_YEAR <- 2018L  # 最小处理年份（含），必须为四位整数且不能为空
MAX_YEAR <- 2025L  # 最大处理年份（含），必须为四位整数且不能为空


# =================================================================================================
# 日志文件路径
# =================================================================================================
LOG_FILE <- "data/.logs/step4_spThin.log"
dir.create(dirname(LOG_FILE), showWarnings = FALSE, recursive = TRUE)
log_appender(appender_tee(LOG_FILE))

# =================================================================================================
# 通用字段参数
# =================================================================================================
LON <- "decimalLongitude"  # 经度列名
LAT <- "decimalLatitude"  # 纬度列名
SPECIES_COL <- "species"  # 物种列名
YEAR_COL <- "year"  # 记录年份信息对应的列

# =================================================================================================
# 空间稀疏化参数
# =================================================================================================
SPTHIN_LAT_COL <- "Latitude"  # spThin 返回列名（包内固定，不用改）
SPTHIN_LONG_COL <- "Longitude"  # spThin 返回列名（包内固定，不用改）
THIN_PAR <- 0.01  # spThin 核心参数：点位间的最小距离（单位：KM）
REPS <- 10  # spThin 算法重复次数
QUANTILE_PROB <- 0.99  # 用于计算稀疏化阈值的分位数概率


# =================================================================================================
# 年份与输入文件解析
# =================================================================================================

# 将年份边界规范为单个四位整数。
validate_year_bound <- function(year_value, param_name) {
  checkmate::assert_integerish(year_value, len = 1, lower = 1000, upper = 9999, any.missing = FALSE, .var.name = param_name)
  as.integer(year_value)
}

# 将年份上下限转成日志可读的闭区间标签。
format_year_range_label <- function(min_year, max_year) {
  glue::glue("{min_year}-{max_year}")
}

# 从 global_[year].parquet 命名中提取年份，并按年份区间过滤。
parse_clean_file_info <- function(
  parquet_files,
  input_file_regex = INPUT_FILE_REGEX,
  min_year = MIN_YEAR,
  max_year = MAX_YEAR
) {
  file_info <- tibble::tibble(
    path = parquet_files,
    file = basename(parquet_files)
  ) |>
    dplyr::mutate(
      match = stringr::str_match(file, input_file_regex),
      year = as.integer(match[, 2])
    ) |>
    dplyr::select(-match)

  invalid_files <- file_info |>
    dplyr::filter(is.na(year))

  if (nrow(invalid_files) > 0) {
    stop(glue::glue(
      "Input files do not match pattern 'global_[year].parquet': {paste(invalid_files$file, collapse = ', ')}"
    ))
  }

  min_year <- validate_year_bound(min_year, "MIN_YEAR")
  max_year <- validate_year_bound(max_year, "MAX_YEAR")
  if (min_year > max_year) {
    stop(glue::glue("MIN_YEAR ({min_year}) cannot be greater than MAX_YEAR ({max_year})."))
  }

  filtered_file_info <- file_info |>
    dplyr::filter(year >= min_year, year <= max_year)

  if (nrow(filtered_file_info) == 0) {
    available_years <- sort(unique(file_info$year))
    stop(glue::glue(
      "No input files matched the selected year range ({format_year_range_label(min_year, max_year)}). Available years: {paste(available_years, collapse = ', ')}"
    ))
  }

  duplicate_years <- filtered_file_info |>
    dplyr::count(year, name = "n_files") |>
    dplyr::filter(n_files > 1)

  if (nrow(duplicate_years) > 0) {
    duplicate_labels <- duplicate_years |>
      dplyr::mutate(label = glue::glue("{year} ({n_files} files)")) |>
      dplyr::pull(label)
    stop(glue::glue(
      "Duplicate yearly clean inputs found: {paste(duplicate_labels, collapse = ', ')}"
    ))
  }

  log_info(
    "Year range {format_year_range_label(min_year, max_year)}; matched {paste(sort(unique(filtered_file_info$year)), collapse = ', ')}"
  )

  filtered_file_info |>
    dplyr::arrange(year)
}


# =================================================================================================
# 文件读写与日志工具
# =================================================================================================

load_clean_year_data <- function(year, path) {
  log_info("[{year}] Load clean data: {path}")
  df <- arrow::read_parquet(path) |>
    tibble::as_tibble()
  log_info("[{year}] Loaded {nrow(df)} rows before spThin")
  df
}

check_output_file <- function(path) {
  # 文件不存在时直接进入处理流程。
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

validate_spthin_input_columns <- function(
  df,
  required_cols = c(YEAR_COL, SPECIES_COL, LON, LAT),
  context = "spThin input"
) {
  checkmate::assert_names(names(df), must.include = required_cols, .var.name = glue::glue("{context} columns"))
  checkmate::assert_data_frame(df, .var.name = context)
  log_info("[{context}] Required columns OK: {paste(required_cols, collapse = ', ')}")
  invisible(TRUE)
}

format_label_preview <- function(labels, max_labels = 5L) {
  # 先去重并统一转成字符，便于拼接日志。
  labels <- unique(as.character(labels))
  if (length(labels) == 0) {
    return("none")
  }

  # 仅展示前几个标签，避免日志过长。
  preview <- utils::head(labels, max_labels)
  suffix <- if (length(labels) > max_labels) {
    glue::glue(" ... (+{length(labels) - max_labels} more)")
  } else {
    ""
  }

  paste0(paste(preview, collapse = ", "), suffix)
}

describe_parallel_result_issue <- function(result, empty_is_error = FALSE) {
  # 捕获 try-error 的具体错误信息。
  if (inherits(result, "try-error")) {
    condition_obj <- attr(result, "condition")
    message <- if (!is.null(condition_obj)) {
      conditionMessage(condition_obj)
    } else {
      as.character(result)
    }
    return(trimws(message))
  }

  # 逐步检查 NULL、类型错误和空结果。
  if (is.null(result)) {
    return("returned NULL")
  }

  if (!is.data.frame(result)) {
    return(glue::glue(
      "returned class {paste(class(result), collapse = '/')} instead of a data.frame"
    ))
  }

  if (empty_is_error && nrow(result) == 0) {
    return("returned 0 rows")
  }

  NA_character_
}


# =================================================================================================
# spThin 空间稀疏化
# =================================================================================================

get_thin_threshold <- function(df, spec_col = SPECIES_COL, quantile_prob = QUANTILE_PROB) {
  # 统计每个物种当前保留的记录数。
  counts <- df |>
    dplyr::count(.data[[spec_col]], name = "record_count") |>
    dplyr::pull(record_count)

  # 使用分位数生成需要做稀疏化的动态阈值。
  threshold <- as.numeric(stats::quantile(counts, probs = quantile_prob, names = FALSE))

  # 汇总阈值对应的物种覆盖范围并写入日志。
  species_stats <- dplyr::tibble(
    total_species = length(counts),
    num_species_above = sum(counts >= threshold)
  )
  pct_label <- round(quantile_prob * 100, 2)

  log_info("Thin threshold ({pct_label}th pct): {threshold}; {species_stats$num_species_above}/{species_stats$total_species} species selected")

  threshold
}

thin_species_year <- function(df_full, y, s, thin_par, reps, lat_col, long_col, spec_col, year_col, out_dir, spthin_lat_col, spthin_long_col, max_deletion_ratio) {
  # 先切出单个年份和单个物种的数据子集。
  df_species_year <- df_full |>
    dplyr::filter(.data[[year_col]] == y, .data[[spec_col]] == s)

  # 单条记录无需稀疏化，直接返回。
  if (nrow(df_species_year) <= 1) {
    return(df_species_year)
  }

  tryCatch(
    {
      # 调用 spThin 生成多组候选稀疏化结果。
      thinned_results <- suppressMessages(
        spThin::thin(
          loc.data = df_species_year,
          lat.col = lat_col,
          long.col = long_col,
          spec.col = spec_col,
          thin.par = thin_par,
          reps = reps,
          locs.thinned.list.return = TRUE,
          write.files = FALSE,
          out.dir = out_dir,
          out.base = glue::glue("{y}_{s}"),
          write.log.file = FALSE,
          verbose = FALSE
        )
      )

      # 要求 spThin 至少返回一组候选结果。
      if (!is.list(thinned_results) || length(thinned_results) == 0) {
        stop("spThin::thin returned no thinning candidates.")
      }

      # 计算每组候选结果保留的记录数。
      candidate_sizes <- vapply(
        thinned_results,
        function(result) {
          if (is.data.frame(result)) {
            nrow(result)
          } else {
            NA_integer_
          }
        },
        integer(1)
      )

      # 所有候选都不是有效数据框时直接报错。
      if (all(is.na(candidate_sizes))) {
        stop("spThin::thin did not return any data.frame candidates.")
      }

      # 选择保留记录数最多的那组结果。
      best_idx <- which.max(candidate_sizes)
      if (length(best_idx) != 1 || is.na(best_idx) || is.na(candidate_sizes[[best_idx]])) {
        stop("Failed to select a valid best thinning candidate.")
      }

      if (candidate_sizes[[best_idx]] <= 0) {
        stop("Best thinning candidate is empty.")
      }

      thinned_df <- thinned_results[[best_idx]] |>
        tibble::as_tibble()

      # 校验 spThin 返回了用于回连原始数据的坐标列。
      required_spthin_cols <- c(spthin_lat_col, spthin_long_col)
      missing_spthin_cols <- setdiff(required_spthin_cols, names(thinned_df))
      if (length(missing_spthin_cols) > 0) {
        stop(glue::glue(
          "Best thinning candidate is missing required columns: {paste(missing_spthin_cols, collapse = ', ')}"
        ))
      }

      # 补回物种列，便于与原始子集做半连接。
      thinned_df[[spec_col]] <- s

      # 用物种与坐标把 spThin 结果映射回原始完整行。
      thinned_df_joined <- dplyr::semi_join(
        df_species_year,
        thinned_df,
        by = setNames(
          c(spec_col, spthin_lat_col, spthin_long_col),
          c(spec_col, lat_col, long_col)
        )
      )
      thinned_df_joined <- tibble::as_tibble(thinned_df_joined)

      if (nrow(thinned_df_joined) == 0) {
        stop("Joined thinning result is empty.")
      }

      # 计算删除比例；这里的分母和分子都基于去重后的唯一坐标点。
      deletion_ratio <- (nrow(df_species_year) - nrow(thinned_df_joined)) / nrow(df_species_year)

      # 删除比例过高时仅记录告警；结果仍然保留。
      if (deletion_ratio > max_deletion_ratio) {
        log_warn(
          "[{y}] spThin removed {round(deletion_ratio * 100, 2)}% for {s} (exceeds {round(max_deletion_ratio * 100, 2)}%)."
        )
      } else {
        log_info(
          "[{y}] spThin {s}: removed {round(deletion_ratio * 100, 2)}%; kept {nrow(thinned_df_joined)}"
        )
      }
      thinned_df_joined
    },
    error = function(e) {
      # 为报错补充 year 与 species 上下文，便于定位失败任务。
      stop(glue::glue(
        "spThin task failed for year {y}, species {s}: {e$message}"
      ))
    }
  )
}

run_spatial_thinning <- function(
  df_clean,
  year_col          = YEAR_COL,
  species_col       = SPECIES_COL,
  lon               = LON,
  lat               = LAT,
  thin_par          = THIN_PAR,
  reps              = REPS,
  n_workers         = N_WORKERS,
  out_dir           = OUTPUT_DIR,
  spthin_lat_col    = SPTHIN_LAT_COL,
  spthin_long_col   = SPTHIN_LONG_COL,
  max_deletion_ratio = MAX_DELETION_RATIO,
  quantile_prob     = QUANTILE_PROB
) {
  # 对高密度物种执行按 year × species 的空间稀疏化。
  log_info("Start: spThin")
  checkmate::assert_names(names(df_clean), must.include = c(year_col, species_col, lon, lat), .var.name = "run_spatial_thinning columns")

  # 空输入直接返回，避免创建空任务队列。
  if (nrow(df_clean) == 0) {
    log_info("run_spatial_thinning skip: empty input")
    return(tibble::as_tibble(df_clean))
  }

  finalize_spatial_thinning <- function(result_df, input_rows) {
    # 统一记录稀疏化前后行数变化并返回 tibble。
    log_filter_step(
      step_name = "run_spatial_thinning",
      n_in = input_rows,
      n_out = nrow(result_df),
      warn_threshold = max_deletion_ratio
    )
    tibble::as_tibble(result_df)
  }

  # 先按 year-species-lon-lat 去重，避免重复点干扰阈值与 thinning。
  df_thin <- dplyr::distinct(
    df_clean,
    .data[[year_col]], .data[[species_col]], .data[[lon]], .data[[lat]],
    .keep_all = TRUE
  )
  log_filter_step(
    "deduplicate_year_species_lon_lat",
    nrow(df_clean),
    nrow(df_thin),
    warn_threshold = max_deletion_ratio
  )
  log_info("Dedup by year-species-lon-lat; later spThin counts use unique coords")
  thin_input_rows <- nrow(df_thin)

  # 去重后若为空，直接结束当前流程。
  if (nrow(df_thin) == 0) {
    log_info("No rows left after dedup")
    return(finalize_spatial_thinning(df_thin, input_rows = thin_input_rows))
  }

  # 根据当前物种分布计算稀疏化触发阈值。
  threshold <- get_thin_threshold(df_thin, quantile_prob = quantile_prob)

  # 选出记录数达到阈值、需要做稀疏化的物种。
  species_counts <- df_thin |>
    dplyr::count(.data[[species_col]], name = "record_count") |>
    dplyr::filter(record_count >= threshold)

  if (nrow(species_counts) == 0) {
    log_info("No species meet threshold; return deduplicated rows")
    return(finalize_spatial_thinning(df_thin, input_rows = thin_input_rows))
  }

  # 构造待处理的 year × species 任务队列。
  task_queue <- df_thin |>
    dplyr::filter(.data[[species_col]] %in% species_counts[[species_col]]) |>
    dplyr::count(.data[[year_col]], .data[[species_col]]) |>
    dplyr::rename(year = !!rlang::sym(year_col), species = !!rlang::sym(species_col))

  log_info("spThin tasks: {nrow(task_queue)} year-species pairs")

  # 低记录数物种不参与稀疏化，后续直接拼回结果。
  skipped_data <- df_thin |>
    dplyr::filter(!.data[[species_col]] %in% species_counts[[species_col]])

  if (nrow(skipped_data) > 0) {
    n_skipped_sp <- dplyr::n_distinct(skipped_data[[species_col]])
    log_info("Skipped {nrow(skipped_data)} dedup rows from {n_skipped_sp} low-record species")
  } else {
    skipped_data <- NULL
  }

  # 并行执行每个 year × species 的 spThin 任务。
  log_info("Run {nrow(task_queue)} spThin tasks on {n_workers} workers")
  chunk_results <- parallel::mclapply(
    seq_len(nrow(task_queue)),
    function(j) {
      row <- task_queue[j, ]
      thin_species_year(
        df_thin, row$year, row$species,
        thin_par, reps, lat, lon, species_col, year_col,
        out_dir, spthin_lat_col, spthin_long_col, max_deletion_ratio
      )
    },
    mc.cores = n_workers
  )

  # 先校验返回任务数是否与任务队列一致。
  if (length(chunk_results) != nrow(task_queue)) {
    stop(glue::glue(
      "run_spatial_thinning returned {length(chunk_results)} task results for {nrow(task_queue)} input tasks."
    ))
  }

  # 识别失败、空结果或类型异常的任务。
  task_issues <- vapply(
    chunk_results,
    describe_parallel_result_issue,
    character(1),
    empty_is_error = TRUE,
    USE.NAMES = FALSE
  )
  invalid_task_idx <- which(!is.na(task_issues) & nzchar(task_issues))
  if (length(invalid_task_idx) > 0) {
    invalid_labels <- task_queue |>
      dplyr::slice(invalid_task_idx) |>
      dplyr::transmute(
        label = glue::glue("{year}-{species} ({task_issues[invalid_task_idx]})")
      ) |>
      dplyr::pull(label)
    stop(glue::glue(
      "run_spatial_thinning failed for {length(invalid_task_idx)} spThin tasks: {format_label_preview(invalid_labels)}"
    ))
  }

  # 合并所有成功返回的稀疏化结果。
  thinned_data <- tryCatch(
    dplyr::bind_rows(chunk_results),
    error = function(e) {
      stop(glue::glue(
        "run_spatial_thinning failed while combining spThin task results: {e$message}"
      ))
    }
  )

  # 检查返回任务覆盖是否与输入任务完全一致。
  returned_tasks <- thinned_data |>
    dplyr::distinct(.data[[year_col]], .data[[species_col]]) |>
    dplyr::rename(
      year = !!rlang::sym(year_col),
      species = !!rlang::sym(species_col)
    )

  missing_tasks <- dplyr::anti_join(
    task_queue,
    returned_tasks,
    by = c("year", "species")
  )
  unexpected_tasks <- dplyr::anti_join(
    returned_tasks,
    task_queue,
    by = c("year", "species")
  )

  if (
    nrow(returned_tasks) != nrow(task_queue) ||
    nrow(missing_tasks) > 0 ||
    nrow(unexpected_tasks) > 0
  ) {
    missing_labels <- if (nrow(missing_tasks) > 0) {
      missing_tasks |>
        dplyr::transmute(label = glue::glue("{year}-{species}")) |>
        dplyr::pull(label)
    } else {
      character()
    }
    unexpected_labels <- if (nrow(unexpected_tasks) > 0) {
      unexpected_tasks |>
        dplyr::transmute(label = glue::glue("{year}-{species}")) |>
        dplyr::pull(label)
    } else {
      character()
    }

    stop(glue::glue(
      "run_spatial_thinning task coverage mismatch: expected {nrow(task_queue)} tasks but received {nrow(returned_tasks)}. Missing: {format_label_preview(missing_labels)}. Unexpected: {format_label_preview(unexpected_labels)}"
    ))
  }

  # 合并稀疏化后的唯一坐标点数据与被跳过的低频物种唯一坐标点数据。
  result <- dplyr::bind_rows(
    thinned_data,
    skipped_data
  )

  if (nrow(result) == 0) {
    stop("run_spatial_thinning produced 0 rows after combining thinned and skipped data.")
  }

  # 释放中间变量占用的内存并返回结果。
  rm(df_thin, chunk_results, thinned_data, skipped_data)
  gc()
  finalize_spatial_thinning(result, input_rows = thin_input_rows)
}


# =================================================================================================
# 主流程：逐年处理 step4_clean.R 输出的年度全球 parquet 数据
# =================================================================================================

log_info("Start GBIF spThin")

parquet_files <- list.files(INPUT_DIR, pattern = "\\.parquet$", full.names = TRUE)
log_info("Found {length(parquet_files)} parquet files in {INPUT_DIR}")

if (length(parquet_files) == 0) {
  stop(glue::glue("No parquet files found in {INPUT_DIR}"))
}

dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)

file_info <- parse_clean_file_info(
  parquet_files,
  min_year = MIN_YEAR,
  max_year = MAX_YEAR
)
n_years <- nrow(file_info)
log_info("Years to process: {n_years}")

for (i in seq_len(n_years)) {
  year <- file_info$year[[i]]
  in_path <- file_info$path[[i]]
  base_name <- glue::glue("{OUTPUT_FILE_PREFIX}_{year}")
  out_path <- file.path(OUTPUT_DIR, paste0(base_name, ".parquet"))

  # 检查输出文件是否已存在且有效。
  check_status <- check_output_file(out_path)
  if (check_status == "skip") {
    next
  }

  cat("\n")
  log_info("Year {i}/{n_years}: {year}")

  df_clean <- load_clean_year_data(year = year, path = in_path)
  validate_spthin_input_columns(
    df_clean,
    context = glue::glue("[{year}] spThin input")
  )

  df_thinned <- run_spatial_thinning(
    df_clean = df_clean,
    year_col = YEAR_COL,
    species_col = SPECIES_COL,
    lon = LON,
    lat = LAT,
    thin_par = THIN_PAR,
    reps = REPS,
    n_workers = N_WORKERS,
    out_dir = OUTPUT_DIR,
    spthin_lat_col = SPTHIN_LAT_COL,
    spthin_long_col = SPTHIN_LONG_COL,
    max_deletion_ratio = MAX_DELETION_RATIO,
    quantile_prob = QUANTILE_PROB
  )

  log_filter_step(
    step_name = glue::glue("{base_name}_overall_spThin"),
    n_in = nrow(df_clean),
    n_out = nrow(df_thinned),
    warn_threshold = MAX_DELETION_RATIO
  )
  cat("\n")

  write_parquet_safely(df_thinned, out_path)
}
