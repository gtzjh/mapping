# 使用 `spThin` 对 GBIF occurrence 点位做空间稀疏化（thinning）
# - 输入：`data/GBIF_after_coordinatecleaner/`（CoordinateCleaner 清理后的数据）
# - 处理：按"年份 × 物种"分块并行处理，边计算边写出（流式处理，降低内存峰值）
# - 筛选：`n >= MIN_RECORDS` 的组合运行 spThin 稀疏化；`n < MIN_RECORDS` 的保留原始数据
# - 回连：thin 后的点位按坐标/物种与原始记录 inner_join，以保留完整字段
# - 输出：按大小分块到 `data/GBIF_thinned/batch_*.parquet`，每个文件 <= BATCH_SIZE 行

# 这个模块可能要在CFFF上运行

library(spThin)
library(arrow)
library(tidyverse)
library(glue)


# =================================================================================================
# 参数配置
# =================================================================================================

MIN_RECORDS <- 10000     # 最小记录数阈值，低于此值的 year×species 对将被跳过
N_WORKERS <- 6           # 并行工作进程数
THIN_PAR <- 0.01         # spThin 核心参数：点位间的最小距离（单位：KM）
REPS <- 10               # spThin 算法重复次数
BATCH_SIZE <- 50000      # 每批写入的记录数
TASK_CHUNK_SIZE <- N_WORKERS   # 每轮并行处理的 year × species 任务数


# =================================================================================================
# 核心函数：对单个 year×species 组合进行空间稀疏化
# =================================================================================================

thin_species_year <- function(df_full, y, s, thin_par, reps) {
  df_species_year <- df_full %>% filter(year == y, species == s)

  thinned_results <- suppressMessages(
    thin(
      loc.data = df_species_year,
      lat.col = "latitude",
      long.col = "longitude",
      spec.col = "species",
      thin.par = thin_par,
      reps = reps,
      locs.thinned.list.return = TRUE,
      write.files = FALSE,
      out.dir = ".cache/thinned",
      out.base = glue("{y}_{s}"),
      write.log.file = FALSE,
      verbose = FALSE
    )
  )

  best_idx <- which.max(sapply(thinned_results, nrow))
  thinned_df <- thinned_results[[best_idx]]

  deleted_records <- round((nrow(df_species_year) - nrow(thinned_df)) / nrow(df_species_year) * 100, 2)
  message(glue("[{y}] {deleted_records}% records were deleted for {s}, remaining: {nrow(thinned_df)}"))

  thinned_df[["species"]] <- s

  thinned_df_joined <- inner_join(
    df_species_year, thinned_df,
    by = c(
      "species" = "species",
      "latitude" = "Latitude",
      "longitude" = "Longitude"
    )
  )

  return(thinned_df_joined)
}


# =================================================================================================
# 流式写入辅助函数
# =================================================================================================

flush_buffer <- function(force = FALSE) {
  if (buffer_nrows == 0L) return()
  
  all_data <- bind_rows(write_buffer)
  
  # 循环写出 >= BATCH_SIZE 的部分
  while (nrow(all_data) >= BATCH_SIZE) {
    file_counter <<- file_counter + 1
    out_path <- glue("data/GBIF_thinned/batch_{file_counter:03d}.parquet")
    write_parquet(all_data[seq_len(BATCH_SIZE), ], out_path)
    cat("Written: ", out_path, " (", BATCH_SIZE, " records)\n", sep = "")
    all_data <- all_data[(BATCH_SIZE + 1):nrow(all_data), ]
  }
  
  # 强制刷新时写出剩余
  if (force && nrow(all_data) > 0) {
    file_counter <<- file_counter + 1
    out_path <- glue("data/GBIF_thinned/batch_{file_counter:03d}.parquet")
    write_parquet(all_data, out_path)
    cat("Written: ", out_path, " (", nrow(all_data), " records)\n", sep = "")
    all_data <- data.frame()
  }
  
  # 更新缓冲区状态
  write_buffer  <<- if (nrow(all_data) > 0) list(all_data) else list()
  buffer_nrows  <<- nrow(all_data)
}


# =================================================================================================
# 主流程
# =================================================================================================

# 读取数据
df <- open_dataset("data/GBIF_after_coordinatecleaner", format = "parquet") %>%
  collect()

cat("=== spThin Parallel Processing ===\n\n")

# 构建任务队列：统计每个 year×species 组合的记录数
task_queue <- df %>%
  count(year, species) %>%
  filter(n >= MIN_RECORDS)

skipped_count <- df %>%
  count(year, species) %>%
  filter(n < MIN_RECORDS)

cat("Total year-species combinations: ", nrow(df %>% count(year, species)), "\n")
cat("Combinations with >= ", MIN_RECORDS, " records: ", nrow(task_queue), "\n")
cat("Combinations to process: ", nrow(task_queue), "\n")

if (nrow(skipped_count) > 0) {
  cat("Combinations skipped (n < ", MIN_RECORDS, "): ", nrow(skipped_count), "\n")
}

if (nrow(task_queue) == 0) {
  stop(glue("No year-species combinations meet MIN_RECORDS ({MIN_RECORDS})."))
}

# 初始化流式写入状态
dir.create("data/GBIF_thinned", recursive = TRUE, showWarnings = FALSE)
file_counter <- 0
write_buffer <- list()
buffer_nrows <- 0L

cat("\nProcessing and writing data in streaming mode...\n\n")

# 分块处理任务队列
task_indices <- seq_len(nrow(task_queue))
task_chunks <- split(task_indices, ceiling(task_indices / TASK_CHUNK_SIZE))

for (chunk_i in seq_along(task_chunks)) {
  chunk <- task_chunks[[chunk_i]]
  cat("Processing chunk ", chunk_i, "/", length(task_chunks), " (tasks ", min(chunk), "-", max(chunk), ")...\n", sep = "")
  
  # 并行处理当前 chunk 中的所有 year×species 任务
  chunk_results <- parallel::mclapply(
    chunk,
    function(i) {
      row <- task_queue[i, ]
      thin_species_year(df, row$year, row$species, THIN_PAR, REPS)
    },
    mc.cores = N_WORKERS
  )
  
  # 过滤有效结果并追加进缓冲区
  valid_results <- Filter(function(x) is.data.frame(x) && nrow(x) > 0, chunk_results)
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
  cat("Processing skipped records (n < ", MIN_RECORDS, ")...\n", sep = "")
  skipped_data <- skipped_count %>%
    inner_join(df, by = c("year", "species")) %>%
    select(-n)
  
  write_buffer <- c(write_buffer, list(skipped_data))
  buffer_nrows <- buffer_nrows + nrow(skipped_data)
  
  rm(skipped_data)
  gc()
}

# 强制写出缓冲区中的所有剩余数据
flush_buffer(force = TRUE)

cat("\n=== Processing complete! ===\n")
