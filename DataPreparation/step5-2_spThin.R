# 使用 `spThin` 对 GBIF occurrence 点位做空间稀疏化（thinning）
# - 输入：`data/GBIF_CoordinateCleaner/`（Parquet 数据集，与 step5-1 CoordinateCleaner 输出一致）
# - 处理：按 year × species 建任务队列；`parallel::mclapply` 分 chunk 并行；结果先入内存缓冲区，达阈值再写出（流式，降低峰值内存）
# - 筛选：`n >= MIN_RECORDS` 的组合运行 spThin；`n < MIN_RECORDS` 的不做 thin，整段原始记录后续一并写入
# - 回连：thin 结果与对应 year×species 子集按物种 + 经纬度 inner_join，保留原始表字段
# - 输出：`data/GBIF_thinned/batch_*.parquet`（每文件行数 <= BATCH_SIZE，末批可不足 BATCH_SIZE）
# - `OUT_DIR`：传给 `spThin::thin(..., out.dir)`；`write.files = FALSE` 时主要作包内部路径；勿与注释中的输入路径混淆

# 这个模块可能要在 CFFF 上运行
# **一定要等前面的所有步骤做完，才做这一步，因为没有进度记录，输出的文件也没有分区命名**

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

MIN_RECORDS <- 100       # 低于此记录数的 year × species 不跑 spThin，原始记录仍在文末整批写出
N_WORKERS <- 10          # 并行工作进程数
THIN_PAR <- 0.01         # spThin 核心参数：点位间的最小距离（单位：KM）
REPS <- 10               # spThin 算法重复次数
BATCH_SIZE <- 100000     # 每批写入的记录数
TASK_CHUNK_SIZE <- N_WORKERS   # 每轮并行处理的 year × species 任务数

# 列名配置
LAT_COL <- "decimalLatitude"    # 纬度列名
LONG_COL <- "decimalLongitude"  # 经度列名
SPEC_COL <- "species"    # 物种列名
YEAR_COL <- "year"             # 年份列名
OUT_DIR <- "data/GBIF_thinned"  # spThin::thin 的 out.dir（与最终 parquet 同目录时注意磁盘与命名）
INPUT_DIR <- "data/GBIF_CoordinateCleaner"  # 输入数据目录

# spThin 返回数据中的列名（通常固定为 Latitude 和 Longitude）
SPTHIN_LAT_COL <- "Latitude"
SPTHIN_LONG_COL <- "Longitude"


# =================================================================================================
# 核心函数：对单个 year × species 组合进行空间稀疏化
# =================================================================================================

thin_species_year <- function(df_full, y, s, thin_par, reps, lat_col, long_col, spec_col, year_col, out_dir, spthin_lat_col, spthin_long_col) {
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
  timestamp <- format(Sys.time(), "%Y-%m-%d %H:%M:%S")
  message(glue::glue("[{timestamp}] [{y}] {deleted_records}% records were deleted for {s}, remaining: {nrow(thinned_df)}"))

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
}


# =================================================================================================
# 流式写入辅助函数
# =================================================================================================

flush_buffer <- function(force = FALSE, out_dir = OUT_DIR, batch_size = BATCH_SIZE) {
  if (buffer_nrows == 0L) {
    return()
  }

  all_data <- dplyr::bind_rows(write_buffer)

  # 循环写出 >= batch_size 的部分
  while (nrow(all_data) >= batch_size) {
    file_counter <<- file_counter + 1
    out_path <- sprintf("%s/batch_%03d.parquet", out_dir, file_counter)
    arrow::write_parquet(all_data[seq_len(batch_size), ], out_path)
    timestamp <- format(Sys.time(), "%Y-%m-%d %H:%M:%S")
    message(glue::glue("[{timestamp}] Written: {out_path} ({batch_size} records)"))
    all_data <- all_data[(batch_size + 1):nrow(all_data), ]
  }

  # 强制刷新时写出剩余
  if (force && nrow(all_data) > 0) {
    file_counter <<- file_counter + 1
    out_path <- sprintf("%s/batch_%03d.parquet", out_dir, file_counter)
    arrow::write_parquet(all_data, out_path)
    timestamp <- format(Sys.time(), "%Y-%m-%d %H:%M:%S")
    message(glue::glue("[{timestamp}] Written: {out_path} ({nrow(all_data)} records)"))
    all_data <- data.frame()
  }

  # 更新缓冲区状态
  write_buffer <<- if (nrow(all_data) > 0) list(all_data) else list()
  buffer_nrows <<- nrow(all_data)
}


# =================================================================================================
# 主流程
# =================================================================================================

# 读取数据
df <- arrow::open_dataset(INPUT_DIR, format = "parquet") |>
  dplyr::collect()

log_message("Starting spThin parallel processing...")

# 构建任务队列：统计每个 year × species 组合的记录数
task_queue <- df |>
  dplyr::count(.data[[YEAR_COL]], .data[[SPEC_COL]]) |>
  dplyr::rename(year = YEAR_COL, species = SPEC_COL) |>
  dplyr::filter(n >= MIN_RECORDS)

skipped_count <- df |>
  dplyr::count(.data[[YEAR_COL]], .data[[SPEC_COL]]) |>
  dplyr::rename(year = YEAR_COL, species = SPEC_COL) |>
  dplyr::filter(n < MIN_RECORDS)

log_message(glue::glue("Total year-species combinations: {nrow(df |> dplyr::count(.data[[YEAR_COL]], .data[[SPEC_COL]]))}"))
log_message(glue::glue("Combinations with >= {MIN_RECORDS} records: {nrow(task_queue)}"))
log_message(glue::glue("Combinations to process: {nrow(task_queue)}"))

if (nrow(skipped_count) > 0) {
  log_message(glue::glue("Combinations skipped (n < {MIN_RECORDS}): {nrow(skipped_count)}"))
}

if (nrow(task_queue) == 0) {
  stop(glue::glue("No year-species combinations meet MIN_RECORDS ({MIN_RECORDS})."))
}

# 初始化流式写入状态
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)
file_counter <- 0
write_buffer <- list()
buffer_nrows <- 0L

log_message("Processing and writing data in streaming mode...")

# 分块处理任务队列
task_indices <- seq_len(nrow(task_queue))
task_chunks <- split(task_indices, ceiling(task_indices / TASK_CHUNK_SIZE))

for (chunk_i in seq_along(task_chunks)) {
  chunk <- task_chunks[[chunk_i]]
  timestamp <- format(Sys.time(), "%Y-%m-%d %H:%M:%S")
  message(glue::glue(
    "[{timestamp}] Processing chunk {chunk_i}/{length(task_chunks)} (tasks {min(chunk)}-{max(chunk)})..."
  ))

  # 并行处理当前 chunk 中的所有 year × species 任务
  chunk_results <- parallel::mclapply(
    chunk,
    function(i) {
      row <- task_queue[i, ]
      thin_species_year(df, row$year, row$species, THIN_PAR, REPS, LAT_COL, LONG_COL, SPEC_COL, YEAR_COL, OUT_DIR, SPTHIN_LAT_COL, SPTHIN_LONG_COL)
    },
    mc.cores = N_WORKERS
  )

  # 过滤有效结果并追加进缓冲区
  valid_results <- Filter(
    function(x) is.data.frame(x) && nrow(x) > 0,
    chunk_results
  )
  if (length(valid_results) > 0) {
    write_buffer <- c(write_buffer, valid_results)
    buffer_nrows <- buffer_nrows + sum(sapply(valid_results, nrow))
  }

  # 释放 chunk 结果
  rm(chunk_results, valid_results)
  gc()

  # 检查缓冲区是否需要写出
  if (buffer_nrows >= BATCH_SIZE) {
    flush_buffer()
  }
}

# 处理被跳过的数据（n < MIN_RECORDS，直接保留原始数据）
if (nrow(skipped_count) > 0) {
  log_message(glue::glue("Processing skipped records (n < {MIN_RECORDS})..."))
  skipped_data <- skipped_count |>
    dplyr::inner_join(df, by = c("year" = YEAR_COL, "species" = SPEC_COL)) |>
    dplyr::select(-n)

  write_buffer <- c(write_buffer, list(skipped_data))
  buffer_nrows <- buffer_nrows + nrow(skipped_data)

  rm(skipped_data)
  gc()
}

# 强制写出缓冲区中的所有剩余数据
flush_buffer(force = TRUE)

log_message("Processing complete!")
