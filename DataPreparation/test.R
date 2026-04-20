library(arrow)
library(tidyverse)
library(glue)


analyze_species_records <- function(parquet_file) {
  # 读取 parquet 文件
  data <- arrow::read_parquet(parquet_file)
  
  # 对不同的物种的记录数量进行统计
  species_counts <- data |>
    dplyr::count(species, name = "record_count") |>
    dplyr::arrange(dplyr::desc(record_count))
  
  # 获取记录数量向量
  counts <- species_counts$record_count
  
  # 计算 50%, 75%, 90%, 95%, 99% 分位数
  quantiles <- stats::quantile(
    counts,
    probs = c(0.50, 0.75, 0.90, 0.95, 0.99),
    names = TRUE
  )
  
  # 获取最大记录数
  max_records <- max(counts)
  
  # 统计各分位数以上的物种数
  species_above_p50 <- sum(counts >= quantiles["50%"])
  species_above_p75 <- sum(counts >= quantiles["75%"])
  species_above_p90 <- sum(counts >= quantiles["90%"])
  species_above_p95 <- sum(counts >= quantiles["95%"])
  species_above_p99 <- sum(counts >= quantiles["99%"])
  
  # 打印分位数信息
  message("物种记录数分位数统计：")
  message(glue::glue("  50% 分位数: {quantiles['50%']} 条记录 ({species_above_p50} 个物种 >= 此值)"))
  message(glue::glue("  75% 分位数: {quantiles['75%']} 条记录 ({species_above_p75} 个物种 >= 此值)"))
  message(glue::glue("  90% 分位数: {quantiles['90%']} 条记录 ({species_above_p90} 个物种 >= 此值)"))
  message(glue::glue("  95% 分位数: {quantiles['95%']} 条记录 ({species_above_p95} 个物种 >= 此值)"))
  message(glue::glue("  99% 分位数: {quantiles['99%']} 条记录 ({species_above_p99} 个物种 >= 此值)"))
  message(glue::glue("  最大记录数: {max_records} 条"))
  
  # 返回排序后的物种统计信息和分位数
  invisible(list(
    species_stats = species_counts,
    quantiles = quantiles
  ))
}


analyze_species_records("data/GBIF_download/africa_2024.parquet")
