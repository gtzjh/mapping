# 使用 `CoordinateCleaner` 对 GBIF occurrence 点位做坐标清洗
# 这个包还有一些其他功能还没有发掘
# https://cran.r-project.org/web/packages/CoordinateCleaner/refman/CoordinateCleaner.html


# # 运行数据集属性检查
# # 需要保留 datasetKey / datasetName 才能做，
# df_dataset <- df_valid %>%
#   mutate(dataset = "GBIF_occurrences")
#
# df_dataset_clean <- clean_dataset(
#   x = df_dataset,
#   lon = "longitude",
#   lat = "latitude",
#   ds = "dataset",
#   tests = c("ddmm", "periodicity"),
#   value = "clean",
#   verbose = TRUE
# )
#
# print(paste("Dataset-clean records:", nrow(df_dataset_clean)))
# print(paste("Records removed by dataset checks:", nrow(df_valid) - nrow(df_dataset_clean)))


# 不启用的测试及原因：
# - capitals: 不太合理 物种记录距首都 10km 内不一定表示错误
# - outliers: 需要所有数据一起加载，时间太长
# - countries: 有时候会把所有样点都剔除掉


library(CoordinateCleaner)
library(arrow)
library(tidyverse)
library(terra)
library(digest)
library(rnaturalearth)


# =================================================================================================
# 辅助函数定义
# =================================================================================================

# 加载 IUCN 物种范围
# 
# 将三个分开的 IUCN shapefiles (PART1-3) 合并为一个 SpatVector 对象
# 注意：此函数在主流程中只调用一次，后续所有块都共用这个对象以避免重复 I/O
#
# 参数：
#   data_dir: 包含 PLANTS_PART[1-3].shp 的目录路径
#
# 返回：
#   terra::SpatVector 对象，包含所有物种的地理范围信息
load_iucn_ranges <- function(data_dir) {
  cat("Loading IUCN ranges from shapefiles...\n")
  iucn_ranges <- rbind(
    terra::vect(file.path(data_dir, "PLANTS_PART1.shp")),
    terra::vect(file.path(data_dir, "PLANTS_PART2.shp")),
    terra::vect(file.path(data_dir, "PLANTS_PART3.shp"))
  )
  cat("IUCN ranges loaded:", nrow(iucn_ranges), "entries\n")
  return(iucn_ranges)
}


# 加载海陆参考数据
#
# 从 Natural Earth 下载全球陆地数据，用于 CoordinateCleaner::cc_sea 测试
# 将 shapefile 转换为 terra::SpatVector 对象供所有 chunk 共用，避免重复下载
#
# 参数：
#   scale: Natural Earth 数据的分辨率，默认为 50（可选：10, 50, 110）
#
# 返回：
#   terra::SpatVector 对象，包含全球陆地范围信息
load_seas_reference <- function(scale = 50) {
  cat("Loading seas reference data from Natural Earth...\n")
  seas_ref <- terra::vect(
    rnaturalearth::ne_download(
      scale       = scale,
      type        = "land",
      category    = "physical",
      returnclass = "sf"
    )
  )
  cat("Seas reference loaded.\n")
  return(seas_ref)
}


# 坐标有效性检查
#
# 使用 CoordinateCleaner::cc_val 检查坐标格式的有效性
# 删除经纬度字段为空、非数值、超出范围等明显无效的记录
#
# 参数：
#   df: 包含 longitude、latitude 列的数据框
#
# 返回：
#   过滤后的数据框（仅保留通过有效性检查的记录）
run_validity_check <- function(df) {
  cat("Running validity checks...\n")
  valid_flag <- cc_val(
    x = df,
    lon = "longitude",
    lat = "latitude",
    value = "flagged",
    verbose = FALSE
  )
  
  df_valid <- df %>% filter(valid_flag)
  invalid_count <- nrow(df) - nrow(df_valid)
  
  cat("Invalid records removed:", invalid_count, "\n")
  return(df_valid)
}


# 坐标数据综合清洗
#
# 运行 CoordinateCleaner::clean_coordinates 执行指定的质量检查。
# 支持两种典型调用方式：
#
# 丢弃标记为 .summary = FALSE 的记录和所有清洗标记列。
#
# 参数：
#   df: 包含 longitude、latitude、species、location 列的数据框
#   tests: 执行的测试列表（字符向量），见 CoordinateCleaner::clean_coordinates 文档
#   seas_ref: 可选，预加载的海陆参考 SpatVector 对象，避免重复下载
#
# 返回：
#   过滤后的数据框（仅保留通过所有测试的记录）
run_coordinate_cleaning <- function(df, tests, seas_ref = NULL) {
  cat("Running comprehensive coordinate cleaning...\n")
  cc_result <- clean_coordinates(
    x = df,
    lon = "longitude",
    lat = "latitude",
    species = "species",
    countries = "location",
    tests = tests,
    centroids_rad = 1000,
    inst_rad = 100,
    zeros_rad = 0.5,
    aohi_rad = 10000,
    seas_ref = seas_ref,
    value = "spatialvalid",
    verbose = FALSE
  )
  
  df_clean <- as_tibble(as.data.frame(cc_result)) %>%
    filter(.summary) %>%
    select(-starts_with("."))
  
  flagged_count <- nrow(df) - nrow(df_clean)
  cat("Records flagged as problematic:", flagged_count, "\n")
  return(df_clean)
}


# IUCN 地理范围检查
#
# 使用 CoordinateCleaner::cc_iucn 验证记录点位是否在对应物种的已知分布范围内
# 这是对地理准确性的最后一步验证，确保坐标符合物种的生态地理分布
#
# 参数：
#   df: 包含 longitude、latitude、species 列的数据框
#   iucn_ranges: terra::SpatVector 对象，包含 IUCN 物种范围
#
# 返回：
#   经过 IUCN 范围检查的数据框（仅保留范围内的记录）
run_iucn_check <- function(df, iucn_ranges) {
  cat("Running IUCN range checks...\n")
  n_before <- nrow(df)
  df_iucn <- cc_iucn(
    x = df,
    range = iucn_ranges,
    lon = "longitude",
    lat = "latitude",
    species = "species",
    buffer = 0,
    value = "clean",
    verbose = FALSE
  )
  # cc_iucn() returns a custom class (e.g. spatialvalid); convert back to
  # plain tabular data so downstream clean_coordinates() works reliably.
  df_iucn <- as_tibble(as.data.frame(df_iucn))
  n_after <- nrow(df_iucn)
  
  cat("Records outside IUCN range removed:", n_before - n_after, "(", n_before, "->", n_after, ")\n")
  return(df_iucn)
}


# 清洗单个数据块
#
# 按顺序执行四个清洗步骤：有效性检查 → 初次坐标清洗 → IUCN 范围检查 → 深度坐标清洗
# 在每一步设置检查点：如果前一步返回空数据框，则终止处理
# 打印块级别的处理进度和最终保留的记录数
#   1. 初次清洗（early tests）：tests = c("seas", "centroids")
#   2. 深度清洗（comprehensive tests）：tests = c("aohi", "dupl", "equal", "gbif", "institutions", "zeros")
#
# 参数：
#   df_chunk: 当前处理的数据块（data.frame）
#   iucn_ranges: 共用的 IUCN 范围对象（terra::SpatVector）
#   chunk_idx: 当前块的序号（整数）
#   total_chunks: 总块数（整数）
#   seas_ref: 可选，预加载的海陆参考 SpatVector 对象
#
# 返回：
#   经过四个清洗步骤的数据框（可能为空）
clean_chunk <- function(df_chunk, iucn_ranges, chunk_idx, total_chunks,
                        seas_ref = NULL) {
  cat(">>> Processing chunk", chunk_idx, "/", total_chunks, "...\n")
  
  df_valid <- run_validity_check(df_chunk)
  if (nrow(df_valid) == 0) {
    cat("[WARNING] No valid records in this chunk, returning empty\n")
    return(df_valid)
  }
  
  df_clean <- run_coordinate_cleaning(df_valid, tests = c("aohi", "dupl", "equal", "gbif", "institutions", "zeros"))
  if (nrow(df_clean) == 0) {
    cat("[WARNING] No records passed coordinate cleaning, returning empty\n")
    return(df_clean)
  }
  
  df_clean <- run_iucn_check(df_clean, iucn_ranges)
  
  df_clean <- run_coordinate_cleaning(df_clean, tests = c("seas", "centroids"), seas_ref = seas_ref)

  cat("Chunk", chunk_idx, "/", total_chunks, "completed. Records retained:", nrow(df_clean), "\n")
  
  return(df_clean)
}


# =================================================================================================
# 主流程：分块处理 GBIF 物种分布记录数据
# =================================================================================================
# 
# 整个流程分为以下步骤：
# 1. 定义常量：块大小、输出目录、IUCN 数据目录
# 2. 读取完整的 GBIF 数据集
# 3. 加载 IUCN 物种范围（仅一次，所有块共用）
# 4. 按 CHUNK_SIZE 行拆分数据，逐块处理
# 5. 每块处理后写入独立的 parquet 文件

CHUNK_SIZE <- 2000000  # 每块包含的行数，调整此值可改变内存占用
OUTPUT_DIR <- "data/GBIF_after_coordinatecleaner"  # 输出目录
IUCN_DATA_DIR <- "data/GISData/PLANTS"  # IUCN shapefile 数据目录

cat("Starting GBIF data cleanning using CoordinateCleaner...`\n")

# 读取全量数据
df <- read_parquet("data/GBIF_occurrences.parquet")
cat("Input records:", nrow(df), "\n")

# 创建输出目录
dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)

# 加载 IUCN 物种范围，海洋范围
iucn_ranges <- load_iucn_ranges(IUCN_DATA_DIR)
seas_ref_preloaded <- load_seas_reference(scale = 50)

# 计算总块数，打印处理计划
n_chunks <- ceiling(nrow(df) / CHUNK_SIZE)
cat("Total chunks to process:", n_chunks, "(chunk size:", CHUNK_SIZE, ")\n\n")

# 逐块处理
for (i in seq_len(n_chunks)) {
  # 计算当前块的行索引
  start_idx <- (i - 1) * CHUNK_SIZE + 1
  end_idx <- min(i * CHUNK_SIZE, nrow(df))
  
  # 提取当前块数据并执行清洗
  df_chunk <- df[start_idx:end_idx, ]
  df_result <- clean_chunk(df_chunk, iucn_ranges, chunk_idx = i, total_chunks = n_chunks,
                           seas_ref = seas_ref_preloaded)
  
  # 对当前块数据计算 hash，生成唯一的文件标识符
  chunk_hash <- digest(df_result, algo = "md5") %>%
    substr(1, 10)  # 取前 10 位十六进制哈希码
  out_path <- file.path(OUTPUT_DIR, paste0(chunk_hash, ".parquet"))
  write_parquet(df_result, out_path)
  
  cat(">>> Written to", out_path, "\n\n")
}

cat("All chunks processed successfully!\n")
