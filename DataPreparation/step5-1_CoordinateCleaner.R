################################################################################
# 模块：GBIF 坐标质量清洗
################################################################################
#
# 功能说明：
#   - 对 GBIF 物种分布点位进行多阶段坐标质量检查与清洗
#   - 批量处理 parquet 格式的 GBIF 原始数据文件
#
# 清洗流程：
#   1. 数据预处理：剔除缺失经纬度、无效坐标、过大不确定性的记录
#   2. 综合坐标检查：异常值、重复、机构坐标、零值等多项检验
#   3. IUCN 范围检查：验证坐标是否落在物种已知分布范围内
#   4. 海陆/质心检查：排除海洋坐标与明显的质心位置
#   5. 数据集异常检查：识别周期性错误模式与数据采集异常
#
# 参考文档：
#   https://cran.r-project.org/web/packages/CoordinateCleaner/refman/CoordinateCleaner.html
#
# 输入数据：data/GBIF_download/*.parquet
# 输出数据：data/GBIF_CoordinateCleaner/*.parquet
#   命名规则：保留输入文件的基础名称，输出格式为 .parquet
#   例如：input.parquet → input.parquet（内容已清洗）
################################################################################


library(CoordinateCleaner)
library(arrow)
library(tidyverse)
library(terra)
library(rnaturalearth)
library(glue)


INPUT_DIR <- "data/GBIF_download"  # 包含 parquet 文件的输入目录
OUTPUT_DIR <- "data/GBIF_CoordinateCleaner"  # 输出目录
IUCN_DATA_DIR <- "data/GISData/PLANTS"  # IUCN shapefile 数据目录

LON <- "decimalLongitude"  # 经度列名
LAT <- "decimalLatitude"  # 纬度列名
SPECIES_COL <- "species"  # 物种列名
COUNTRIES_COL <- "countryCode"  # 国家/地区列名
DATASET_COL <- "datasetKey"  # 数据集列名
UNCERTAINTY_COL <- "coordinateUncertaintyInMeters"  # 坐标不确定性列名
MAX_UNCERTAINTY <- 10  # 最大坐标不确定性（米）

TEST1 <- c("aohi", "dupl", "equal", "gbif", "institutions", "zeros")  # 综合坐标清洗测试
TEST2 <- c("seas", "centroids")  # 海陆/质心清洗测试


# =================================================================================================
# 自定义日志函数（带时间戳）
# =================================================================================================
log_message <- function(..., level = "INFO", .envir = parent.frame()) {
  timestamp <- format(Sys.time(), "%Y-%m-%d %H:%M:%S")
  msg <- glue::glue(..., .envir = .envir)
  message(glue::glue("[{timestamp}] [{level}] {msg}"))
}

# =================================================================================================
# 加载 IUCN 物种范围
# =================================================================================================
# 将三个分开的 IUCN shapefiles (PART1-3) 合并为一个 SpatVector 对象
# 注意：此函数在主流程中只调用一次，后续所有块都共用这个对象以避免重复 I/O
#
# 参数：
#   data_dir: 包含 PLANTS_PART[1-3].shp 的目录路径
#
# 返回：
#   terra::SpatVector 对象，包含所有物种的地理范围信息
load_iucn_ranges <- function(data_dir) {
  log_message("Loading IUCN ranges from shapefiles...")
  iucn_ranges <- rbind(
    terra::vect(file.path(data_dir, "PLANTS_PART1.shp")),
    terra::vect(file.path(data_dir, "PLANTS_PART2.shp")),
    terra::vect(file.path(data_dir, "PLANTS_PART3.shp"))
  )
  log_message("IUCN ranges loaded: {nrow(iucn_ranges)} entries")
  return(iucn_ranges)
}

# =================================================================================================
# 加载海陆参考数据
# =================================================================================================
# 从 Natural Earth 下载全球陆地数据，用于 CoordinateCleaner::cc_sea 测试
# 将 shapefile 转换为 terra::SpatVector 对象供所有 chunk 共用，避免重复下载
#
# 参数：
#   scale: Natural Earth 数据的分辨率，默认为 50（可选：10, 50, 110）
#
# 返回：
#   terra::SpatVector 对象，包含全球陆地范围信息
load_seas_reference <- function(scale = 50) {
  log_message("Loading seas reference data from Natural Earth...")
  seas_ref <- terra::vect(
    rnaturalearth::ne_download(
      scale       = scale,
      type        = "land",
      category    = "physical",
      returnclass = "sf"
    )
  )
  log_message("Seas reference loaded.")
  return(seas_ref)
}

# =================================================================================================
# 处理前后对比日志
# =================================================================================================
log_filter_step <- function(step_name, description, n_in, n_out) {
  n_removed <- n_in - n_out
  pct_removed <- if (n_in > 0) round(100 * n_removed / n_in, 2) else 0
  
  log_message(
    "[{step_name}] {description}\n  Input: {n_in} | Output: {n_out} | Removed: {n_removed} ({pct_removed}%)",
    level = "INFO"
  )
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
  log_message("Start: Input data preprocessing")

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
  log_filter_step("prepare_input", "NA过滤/坐标不确定性阈值", n_in, nrow(prepared))

  result <- CoordinateCleaner::cc_val(x = prepared, lon = lon, lat = lat,
                       value = "clean", verbose = FALSE) |>
    tibble::as_tibble()
  
  # 输出坐标校验后的行数变化
  log_filter_step("cc_val", "坐标有效性检查: 过滤超范围/非数值坐标", nrow(prepared), nrow(result))

  # 描述性检查
  print(head(result))
  print(summary(result))

  # 返回预处理后的数据框
  return(result)
}

# =================================================================================================
# 坐标数据综合清洗
# =================================================================================================
# 运行 CoordinateCleaner::clean_coordinates 执行指定的质量检查。
# 使用 value = "clean" 直接返回已过滤的数据框，丢弃所有未通过测试的记录。
#
# 参数：
#   df: 输入数据框
#   tests: 执行的测试列表（字符向量），见 CoordinateCleaner::clean_coordinates 文档
#   seas_ref: 可选，预加载的海陆参考 SpatVector 对象，避免重复下载
#   lon: 经度列名
#   lat: 纬度列名
#   species_col: 物种名列名
#   countries_col: 国家/地区列名（用于 countries 参数）
#
# 返回：
#   过滤后的数据框（仅保留通过所有测试的记录）
run_coordinate_cleaning <- function(
  df,
  tests,
  seas_ref = NULL,
  lon = "decimalLongitude",
  lat = "decimalLatitude",
  species_col = "species",
  countries_col = "location"
) {
  log_message("Start: Coordinate cleaning (clean_coordinates)")
  n_in <- nrow(df)
  df_clean <- CoordinateCleaner::clean_coordinates(
    x = df,
    lon = lon,
    lat = lat,
    species = species_col,
    countries = countries_col,
    tests = tests,
    centroids_rad = 1000,
    inst_rad = 100,
    zeros_rad = 0.5,
    aohi_rad = 10000,
    seas_ref = seas_ref,
    value = "clean",
    verbose = FALSE
  ) |> tibble::as_tibble()

  n_out <- nrow(df_clean)
  log_filter_step(
    step_name = "run_coordinate_cleaning",
    description = glue::glue("Coordinate cleaning: {glue::glue_collapse(tests, sep = ', ')}"),
    n_in = n_in,
    n_out = n_out
  )
  return(df_clean)
}

# =================================================================================================
# 数据集属性检查
# =================================================================================================
# 使用 CoordinateCleaner::clean_dataset 对数据集中的周期性/异常模式进行检测
# 基于 dataset 字段进行分组检测，标记可疑的非人工观测数据
#
# 参数：
#   df: 输入数据框
#   lon: 经度列名
#   lat: 纬度列名
#   dataset_col: 数据集键列名
#
# 返回：
#   经过数据集属性检查的数据框（仅保留通过检查的记录）
run_dataset_check <- function(
  df,
  lon = "decimalLongitude",
  lat = "decimalLatitude",
  dataset_col = "datasetkey"
) {
  log_message("Start: Dataset attribute check (clean_dataset)")
  n_before <- nrow(df) # 本步输入行数（用于日志对比）
  
  # 仅保留经纬度与数据集列均非 NA 的行，避免 clean_dataset 因缺失值强制改为 dataset 模式
  complete_idx <- !is.na(df[[lon]]) & !is.na(df[[lat]]) & !is.na(df[[dataset_col]])
  n_complete <- sum(complete_idx) # 可参与检测的完整行数
  n_incomplete <- sum(!complete_idx) # 因缺失被排除的行数
  
  if (n_incomplete > 0) {
    log_message(
      glue::glue("Note: {n_incomplete} rows excluded due to missing lon/lat/dataset_col; not tested")
    )
  }
  
  if (n_complete == 0) {
    log_message("Warning: No complete cases for dataset check; returning empty result")
    return(df[0, ]) # 无完整行则返回空表（列结构与原 df 一致）
  }
  
  df_complete <- df[complete_idx, ] # 在完整行子集上检测，保留原始所有列
  
  # value="flagged" 得到每行是否通过 ddmm/periodicity 的汇总标记（summary）
  ds_flags <- CoordinateCleaner::clean_dataset(
    x = df_complete,
    lon = lon,
    lat = lat,
    ds = dataset_col,
    tests = c("ddmm", "periodicity"),
    value = "flagged",
    verbose = FALSE
  )
  
  # 按 summary 过滤原行，避免用 value="clean" 仅返回 lon/lat/ds 而丢失列
  df_checked <- df_complete[ds_flags$summary, ] |>
    tibble::as_tibble()
  
  n_after <- nrow(df_checked) # 通过检测后保留的行数
  log_filter_step(
    step_name = "run_dataset_check",
    description = glue::glue("excluded {n_incomplete} rows with missing lon/lat/dataset_col before testing"),
    n_in = n_before,
    n_out = n_after
  )
  return(df_checked)
}

# =================================================================================================
# IUCN 地理范围检查
# =================================================================================================
# 使用 CoordinateCleaner::cc_iucn 验证记录点位是否在对应物种的已知分布范围内
# 这是对地理准确性的最后一步验证，确保坐标符合物种的生态地理分布
#
# 参数：
#   df: 输入数据框
#   iucn_ranges: terra::SpatVector 对象，包含 IUCN 物种范围
#   lon: 经度列名
#   lat: 纬度列名
#   species_col: 物种名列名
#
# 返回：
#   经过 IUCN 范围检查的数据框（仅保留范围内的记录）
run_iucn_check <- function(
  df,
  iucn_ranges,
  lon = "decimalLongitude",
  lat = "decimalLatitude",
  species_col = "species"
) {
  log_message("Start: IUCN geographic range check (cc_iucn)")
  n_before <- nrow(df)
  df_iucn <- CoordinateCleaner::cc_iucn(
    x = df,
    range = iucn_ranges,
    lon = lon,
    lat = lat,
    species = species_col,
    buffer = 0,
    value = "clean",
    verbose = FALSE
  )
  df_iucn <- tibble::as_tibble(df_iucn)
  n_after <- nrow(df_iucn)

  log_filter_step(
    step_name = "run_iucn_check",
    description = glue::glue("IUCN geographic range check (cc_iucn): filter records outside distribution range"),
    n_in = n_before,
    n_out = n_after
  )
  return(df_iucn)
}

# =================================================================================================
# 主流程：处理 GBIF_download 目录下的 parquet 文件
# =================================================================================================
#
# 整个流程分为以下步骤：
# 1. 定义常量：输入目录、输出目录、IUCN 数据目录
# 2. 获取输入目录中所有的 parquet 文件
# 3. 加载 IUCN 物种范围（仅一次，所有文件共用）
# 4. 逐个文件读取、处理、输出

log_message("Starting GBIF data cleaning using CoordinateCleaner...")

# 获取输入目录中所有 parquet 文件
parquet_files <- list.files(INPUT_DIR, pattern = "\\.parquet$", full.names = TRUE)
log_message(glue::glue("Found {length(parquet_files)} parquet files in {INPUT_DIR}"))

if (length(parquet_files) == 0) {
  stop(glue::glue("No parquet files found in {INPUT_DIR}"))
}

# 创建输出目录
dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)

# 加载 IUCN 物种范围，海洋范围
iucn_ranges <- load_iucn_ranges(IUCN_DATA_DIR)
seas_ref_preloaded <- load_seas_reference(scale = 50)

# 计算总文件数，打印处理计划
n_files <- length(parquet_files)
log_message(glue::glue("Total files to process: {n_files}"))

# 逐文件处理
for (i in seq_len(n_files)) {
  input_file <- parquet_files[i]
  base_name <- tools::file_path_sans_ext(basename(input_file))
  out_path <- file.path(OUTPUT_DIR, paste0(base_name, ".parquet"))

  # 检查输出文件是否已存在且记录不为空，若是则跳过
  if (file.exists(out_path)) {
    existing_rows <- tryCatch(
      nrow(arrow::open_dataset(out_path)),
      error = function(e) 0L
    )
    if (existing_rows > 0L) {
      log_message(
        glue::glue("Skipping file {i} / {n_files} : {basename(input_file)} (already done, {existing_rows} rows)"),
        level = "INFO"
      )
      next
    }
  }

  log_message(glue::glue("Processing file {i} / {n_files} : {basename(input_file)}"))

  # 读取 parquet 文件并预处理
  df <- arrow::read_parquet(input_file) |>
    tibble::as_tibble() |>
    prepare_input(
        lon = LON,
        lat = LAT,
        uncertainty_col = UNCERTAINTY_COL,
        species_col = SPECIES_COL,
        max_uncertainty_m = MAX_UNCERTAINTY
    )
  log_message(glue::glue("Input records: {nrow(df)}"))

  # 执行清洗步骤 1: 综合坐标清洗
  df_clean <- run_coordinate_cleaning(
    df = df,
    tests = TEST1,
    lon = LON,
    lat = LAT,
    species_col = SPECIES_COL,
    countries_col = COUNTRIES_COL
  )

  # 执行清洗步骤 2: IUCN 范围检查
  df_clean <- run_iucn_check(
    df = df_clean,
    iucn_ranges = iucn_ranges,
    lon = LON,
    lat = LAT,
    species_col = SPECIES_COL
  )

  # 执行清洗步骤 3: 海陆/质心清洗
  df_clean <- run_coordinate_cleaning(
    df = df_clean,
    tests = TEST2,
    seas_ref = seas_ref_preloaded,
    lon = LON,
    lat = LAT,
    species_col = SPECIES_COL,
    countries_col = COUNTRIES_COL
  )

  # # 执行清洗步骤 4: 数据集属性检查
  df_clean <- run_dataset_check(
    df = df_clean,
    lon = LON,
    lat = LAT,
    dataset_col = DATASET_COL
  )

  print(head(df_clean))
  print(summary(df_clean))

  # 写出结果（out_path 已在循环开头定义）
  arrow::write_parquet(df_clean, out_path)
}

log_message("GBIF data cleaning completed!")
