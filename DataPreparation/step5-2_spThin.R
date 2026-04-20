# 使用 `spThin` 对 GBIF occurrence 点位做空间稀疏化（thinning）
# - 输入：`data/GBIF_CoordinateCleaner/`（目录下的全部 Parquet 文件）
# - 处理：逐文件迭代；每文件内按 year × species 建任务；`parallel::mclapply` 分 worker 并行
# - 筛选：按 species 总记录数的 99% 分位数动态计算阈值；`n >= threshold` 的组合运行 spThin；`n < threshold` 的不做 thin
# - 回连：thin 结果与对应 year×species 子集按物种 + 经纬度 inner_join，保留原始表字段
# - 输出：`data/GBIF_spThin/`（与输入同名的 parquet；已存在且有效则跳过）
# - 幂等性：每个输入文件处理前检查输出，若存在、有效、非空则跳过；若损坏或空则删掉重处理

library(spThin)
library(arrow)
library(tidyverse)
library(glue)


# =================================================================================================
# 自定义日志函数（带时间戳）
# =================================================================================================
log_message <- function(msg, level = "INFO") {
  timestamp <- format(Sys.time(), "%Y-%m-%d %H:%M:%S")
  message(glue::glue("[{timestamp}] [{level}] {msg}"))
}


# =================================================================================================
# 参数配置
# =================================================================================================

N_WORKERS <- 10          # 并行工作进程数
THIN_PAR <- 0.01         # spThin 核心参数：点位间的最小距离（单位：KM）
REPS <- 10               # spThin 算法重复次数

# 列名配置
LAT_COL <- "decimalLatitude"    # 纬度列名
LONG_COL <- "decimalLongitude"  # 经度列名
SPEC_COL <- "species"           # 物种列名
YEAR_COL <- "year"              # 年份列名
INPUT_DIR <- "data/GBIF_CoordinateCleaner"  # 输入数据目录
OUT_DIR <- "data/GBIF_spThin"   # 输出数据目录

# spThin 返回数据中的列名（通常固定为 Latitude 和 Longitude）
SPTHIN_LAT_COL <- "Latitude"
SPTHIN_LONG_COL <- "Longitude"


# =================================================================================================
# 幂等性检查：检查输出文件的有效性
# =================================================================================================

check_output_file <- function(path) {
  # 如果文件不存在，返回 "not_found"
  if (!file.exists(path)) {
    return("not_found")
  }

  # 尝试读取并检查是否有效非空
  tryCatch(
    {
      data <- arrow::read_parquet(path)
      if (nrow(data) == 0) {
        log_message(glue::glue("Output file is empty (corrupt): {path}"), level = "WARN")
        file.remove(path)
        return("reprocess")
      }
      log_message(glue::glue("Output file valid, skipping: {path}"))
      return("skip")
    },
    error = function(e) {
      log_message(glue::glue("Output file read failed (corrupt): {path}. Error: {e$message}"), level = "WARN")
      file.remove(path)
      return("reprocess")
    }
  )
}


# =================================================================================================
# 计算动态阈值：基于 species 列的 99% 分位数
# =================================================================================================

get_thin_threshold <- function(df, spec_col = SPEC_COL) {
  counts <- df |>
    dplyr::count(.data[[spec_col]], name = "record_count") |>
    dplyr::pull(record_count)

  threshold <- as.numeric(stats::quantile(counts, probs = 0.99, names = FALSE))

  species_stats <- dplyr::tibble(
    total_species = length(counts),
    num_species_above = sum(counts >= threshold)
  )

  log_message(glue::glue(
    "Dynamic threshold (99th pct): {threshold} records ({species_stats$num_species_above} / {species_stats$total_species} species will be thinned)"
  ))

  threshold
}


# =================================================================================================
# 核心函数：对单个 year × species 组合进行空间稀疏化
# =================================================================================================

thin_species_year <- function(df_full, y, s, thin_par, reps, lat_col, long_col, spec_col, year_col, out_dir, spthin_lat_col, spthin_long_col) {
  tryCatch(
    {
      df_species_year <- df_full |>
        dplyr::filter(.data[[year_col]] == y, .data[[spec_col]] == s)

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

      best_idx <- which.max(sapply(thinned_results, nrow))
      thinned_df <- thinned_results[[best_idx]]

      deleted_records <- round((nrow(df_species_year) - nrow(thinned_df)) / nrow(df_species_year) * 100, 2)
      log_message(glue::glue("[{y}] {deleted_records}% records deleted for {s}, remaining: {nrow(thinned_df)}"))

      thinned_df[[spec_col]] <- s

      thinned_df_joined <- dplyr::inner_join(
        df_species_year,
        thinned_df,
        by = setNames(
          c(spec_col, spthin_lat_col, spthin_long_col),
          c(spec_col, lat_col, long_col)
        )
      )

      thinned_df_joined
    },
    error = function(e) {
      log_message(glue::glue("Error processing year {y}, species {s}: {e$message}"), level = "WARN")
      NULL
    }
  )
}


# =================================================================================================
# 主流程
# =================================================================================================

# 初始化输出目录
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

log_message("Starting spThin file-by-file processing...")

# 列出输入目录的所有 parquet 文件
parquet_files <- Sys.glob(file.path(INPUT_DIR, "*.parquet"))

if (length(parquet_files) == 0) {
  stop(glue::glue("No parquet files found in {INPUT_DIR}"))
}

n_files <- length(parquet_files)
log_message(glue::glue("Found {n_files} input parquet files to process"))

# 逐文件迭代处理
for (i in seq_len(n_files)) {
  input_file <- parquet_files[i]
  input_basename <- basename(input_file)
  base_name <- tools::file_path_sans_ext(input_basename)
  output_file <- file.path(OUT_DIR, paste0(base_name, ".parquet"))

  log_message(glue::glue("Processing file {i} / {n_files}: {input_basename}"))

  # 检查输出文件是否已存在且有效
  check_status <- check_output_file(output_file)
  if (check_status == "skip") {
    next
  }

  # 读取输入文件
  df <- tryCatch(
    {
      arrow::read_parquet(input_file)
    },
    error = function(e) {
      log_message(glue::glue("Failed to read input file {input_file}: {e$message}"), level = "ERROR")
      NULL
    }
  )

  if (is.null(df) || nrow(df) == 0) {
    log_message(glue::glue("Input file is empty or read failed, skipping: {input_basename}"), level = "WARN")
    next
  }

  log_message(glue::glue("Input file loaded: {nrow(df)} records"))

  # 计算该文件的动态阈值
  threshold <- get_thin_threshold(df)

  # 构建任务队列：统计每个 species 的总记录数（跨所有年份）
  species_counts <- df |>
    dplyr::count(.data[[SPEC_COL]], name = "record_count") |>
    dplyr::filter(record_count >= threshold)

  if (nrow(species_counts) == 0) {
    log_message(glue::glue("No species meet threshold in {input_basename}, writing all records as-is"))
    arrow::write_parquet(df, output_file)
    log_message(glue::glue("Written: {output_file} ({nrow(df)} records)"))
    next
  }

  # 对于符合阈值的物种，统计 year × species 组合
  task_queue <- df |>
    dplyr::filter(.data[[SPEC_COL]] %in% species_counts[[SPEC_COL]]) |>
    dplyr::count(.data[[YEAR_COL]], .data[[SPEC_COL]]) |>
    dplyr::rename(year = !!sym(YEAR_COL), species = !!sym(SPEC_COL))

  log_message(glue::glue("Task queue for {input_basename}: {nrow(task_queue)} year-species combinations"))

  # 识别被跳过的数据（species 记录数 < threshold）
  skipped_species <- df |>
    dplyr::filter(!.data[[SPEC_COL]] %in% species_counts[[SPEC_COL]]) |>
    dplyr::distinct(.data[[SPEC_COL]]) |>
    dplyr::pull(.data[[SPEC_COL]])

  skipped_data <- NULL
  if (length(skipped_species) > 0) {
    skipped_data <- df |>
      dplyr::filter(.data[[SPEC_COL]] %in% skipped_species)
    log_message(glue::glue("Skipped {nrow(skipped_data)} records from {length(skipped_species)} low-record species"))
  }

  # 并行处理该文件的所有 year × species 任务
  log_message(glue::glue("Parallel processing {nrow(task_queue)} tasks with {N_WORKERS} workers..."))

  chunk_results <- parallel::mclapply(
    seq_len(nrow(task_queue)),
    function(i) {
      row <- task_queue[i, ]
      thin_species_year(df, row$year, row$species, THIN_PAR, REPS, LAT_COL, LONG_COL, SPEC_COL, YEAR_COL, OUT_DIR, SPTHIN_LAT_COL, SPTHIN_LONG_COL)
    },
    mc.cores = N_WORKERS
  )

  # 过滤有效结果
  valid_results <- Filter(
    function(x) is.data.frame(x) && nrow(x) > 0,
    chunk_results
  )

  # 合并 thinned 结果和 skipped 数据
  all_output_data <- if (length(valid_results) > 0) {
    dplyr::bind_rows(valid_results)
  } else {
    NULL
  }

  if (!is.null(skipped_data)) {
    all_output_data <- if (is.null(all_output_data)) {
      skipped_data
    } else {
      dplyr::bind_rows(all_output_data, skipped_data)
    }
  }

  # 若有有效数据，写出到输出文件
  if (!is.null(all_output_data) && nrow(all_output_data) > 0) {
    arrow::write_parquet(all_output_data, output_file)
    log_message(glue::glue("Written: {output_file} ({nrow(all_output_data)} records)"))
  } else {
    log_message(glue::glue("No valid data to write for {input_basename}"), level = "WARN")
  }

  rm(df, chunk_results, valid_results, all_output_data, skipped_data)
  gc()
}

log_message("Processing complete!")
