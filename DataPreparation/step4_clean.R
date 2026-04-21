################################################################################
# 模块：GBIF 候选物种筛选 + 坐标质量清洗 + 空间稀疏化 (spThin)
################################################################################
#
# 功能说明：
#   - 按候选物种 speciesKey 提前过滤，缩减后续处理的数据量
#   - 对 GBIF 物种分布点位进行多阶段坐标质量检查与清洗
#   - 批量处理 parquet 格式的 GBIF 原始数据文件
#   - 对清洗后的数据进行空间稀疏化处理
#
# 清洗流程：
#   0. 候选物种过滤：仅保留 candidate_species.parquet 中的目标物种记录
#   1. 数据预处理：剔除缺失经纬度、无效坐标、过大不确定性的记录
#   2. 综合坐标检查：异常值、重复、机构坐标、零值等多项检验
#   3. IUCN 范围检查：验证坐标是否落在物种已知分布范围内
#   4. 海陆/质心检查：排除海洋坐标与明显的质心位置
#   5. 数据集异常检查：识别周期性错误模式与数据采集异常
#   6. spThin 空间稀疏化：按年份×物种进行空间稀疏化，去除空间冗余
#
# 参考文档：
#   https://cran.r-project.org/web/packages/CoordinateCleaner/refman/CoordinateCleaner.html
#   https://cran.r-project.org/web/packages/spThin/refman/spThin.html
#
# 输入数据：data/GBIF_download/*.parquet
#           data/candidate_species.parquet（候选物种列表）
# 输出数据：data/GBIF_cleaned/*.parquet
#   命名规则：保留输入文件的基础名称，输出格式为 .parquet
#   例如：input.parquet → input.parquet（内容已筛选、清洗并进行了 spThin 稀疏化）
#
# 注意：
# - IUCN检查先不做
# - 数据集检查中的 periodicity 先不做，因为如果某一些数据集的记录数量非常少。更加建议对庞大的数据集（比如全球的某个年份的数据）来做
# - "seas" 和 "centroids" 这两个检查的处理效率很低，建议改为分批次，并调用多核心进行
# - spThin如果并行的进程数设置太高，容易被系统杀掉，导致失败。
# - spThin最好还是对全球的数据来做，不要像现在这样只对 99% 分位数以上的物种来做，现在只是妥协
# - "seas" 检查可以考虑用 10m 的空间要素，但是可能要考虑运行时间
################################################################################


library(CoordinateCleaner)
library(arrow)
library(tidyverse)
library(terra)
library(rnaturalearth)
library(glue)
library(spThin)
library(parallel)
library(logger)



INPUT_DIR <- "data/GBIF_download"         # 输入目录
SPTHIN_OUTPUT_DIR <- "data/GBIF_cleaned"  # 输出目录
# IUCN_DATA_DIR <- "data/GISData/PLANTS"  # IUCN shapefile 数据目录
CANDIDATE_SPECIES_FILE <- "data/candidate_species.parquet"  # 候选物种文件

LON <- "decimalLongitude"  # 经度列名
LAT <- "decimalLatitude"  # 纬度列名
SPECIES_COL <- "species"  # 物种列名
COUNTRIES_COL <- "countryCode"  # 国家/地区列名
DATASET_COL <- "datasetKey"  # 数据集列名
UNCERTAINTY_COL <- "coordinateUncertaintyInMeters"  # 坐标不确定性列名
MAX_UNCERTAINTY <- 10  # 最大坐标不确定性（米）

TEST1 <- c("aohi", "dupl", "equal", "gbif", "institutions", "zeros")  # 综合坐标清洗测试
TEST2 <- c("seas", "centroids")  # 海陆/质心清洗测试
TEST_DATASET <- c("ddmm")  # 数据集检查测试：可选 "ddmm"、"periodicity" 或两者都选

# spThin 相关参数
YEAR_COL        <- "year"        # 记录年份信息对应的列
SPTHIN_LAT_COL  <- "Latitude"    # spThin 返回列名（包内固定，不用改）
SPTHIN_LONG_COL <- "Longitude"   # spThin 返回列名（包内固定，不用改）
N_WORKERS       <- 6             # 并行工作进程数
THIN_PAR        <- 0.01          # spThin 核心参数：点位间的最小距离（单位：KM）
REPS            <- 10            # spThin 算法重复次数
MAX_DELETION_RATIO <- 0.5        # 最大允许删除比例
QUANTILE_PROB   <- 0.99          # 用于计算稀疏化阈值的分位数概率

LOG_FILE <- ".logs/step4_clean.log"  # 日志文件路径

dir.create(dirname(LOG_FILE), showWarnings = FALSE, recursive = TRUE)
log_appender(appender_tee(LOG_FILE))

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
  log_info("Loading IUCN ranges from shapefiles...")
  iucn_ranges <- rbind(
    terra::vect(file.path(data_dir, "PLANTS_PART1.shp")),
    terra::vect(file.path(data_dir, "PLANTS_PART2.shp")),
    terra::vect(file.path(data_dir, "PLANTS_PART3.shp"))
  )
  log_info("IUCN ranges loaded: {nrow(iucn_ranges)} entries")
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
  log_info("Loading seas reference data from Natural Earth...")
  seas_ref <- terra::vect(
    rnaturalearth::ne_download(
      scale       = scale,
      type        = "land",
      category    = "physical",
      returnclass = "sf"
    )
  )
  log_info("Seas reference loaded.")
  return(seas_ref)
}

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
  log_info("Loading candidate species keys from {candidate_file}...")
  keys <- arrow::read_parquet(candidate_file, col_select = "speciesKey") |>
    dplyr::pull(speciesKey) |>
    as.integer() |>
    stats::na.omit() |>
    unique()
  log_info("Loaded {length(keys)} candidate species keys")
  return(keys)
}

# =================================================================================================
# 按候选物种 speciesKey 过滤
# =================================================================================================
# 保留 speciesKey 在候选集合内的记录，提前缩减数据量以降低后续清洗和 spThin 的开销。
# 兼容 GBIF 历史数据中 specieskey / speciesKey 两种列名风格。
#
# 参数：
#   df: 输入数据框
#   candidate_keys: load_candidate_species_keys() 返回的整数向量
#
# 返回：
#   仅保留目标物种记录的数据框
filter_by_species_key <- function(df, candidate_keys) {
  species_col <- if ("specieskey" %in% names(df)) "specieskey" else "speciesKey"
  if (!species_col %in% names(df)) {
    stop("Input dataframe must contain 'specieskey' or 'speciesKey' column.")
  }
  n_in <- nrow(df)
  df_filtered <- df |>
    dplyr::filter(as.integer(.data[[species_col]]) %in% candidate_keys)
  log_filter_step("filter_by_species_key", "按候选物种 speciesKey 过滤", n_in, nrow(df_filtered))
  return(df_filtered)
}

# =================================================================================================
# 幂等性检查：检查输出文件的有效性
# =================================================================================================

check_output_file <- function(path) {
  if (!file.exists(path)) {
    return("not_found")
  }

  tryCatch(
    {
      data <- arrow::read_parquet(path)
      if (nrow(data) == 0) {
        log_warn("Output file is empty (corrupt): {path}")
        file.remove(path)
        return("reprocess")
      }
      log_info("Output file valid, skipping: {path}")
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
log_filter_step <- function(step_name, description, n_in, n_out) {
  n_removed <- n_in - n_out
  pct_removed <- if (n_in > 0) round(100 * n_removed / n_in, 2) else 0
  log_info("[{step_name}] {description}\n  Input: {n_in} | Output: {n_out} | Removed: {n_removed} ({pct_removed}%)")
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
  log_info("Start: Input data preprocessing")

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
  countries_col = "countryCode"
) {
  log_info("Start: Coordinate cleaning (clean_coordinates)")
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
#   test_dataset: 要运行的测试类型。可选值：
#     - "ddmm": 测试 degree-minute 到 decimal-degree 的转换错误
#     - "periodicity": 识别数据中由于栅格化采样导致的坐标出现周期性模式
#     - c("ddmm", "periodicity"): 同时运行两种测试（默认）
#
# 返回：
#   经过数据集属性检查的数据框（仅保留通过检查的记录）
run_dataset_check <- function(
  df,
  lon = "decimalLongitude",
  lat = "decimalLatitude",
  dataset_col = "datasetKey",
  test_dataset = c("ddmm", "periodicity")
) {
  log_info("Start: Dataset attribute check (clean_dataset)")
  n_before <- nrow(df)

  complete_idx <- !is.na(df[[lon]]) & !is.na(df[[lat]]) & !is.na(df[[dataset_col]])
  n_complete <- sum(complete_idx)
  n_incomplete <- sum(!complete_idx)

  if (n_incomplete > 0) {
    log_info("Note: {n_incomplete} rows excluded due to missing lon/lat/dataset_col; not tested")
  }

  if (n_complete == 0) {
    log_warn("No complete cases for dataset check; returning empty result")
    return(df[0, ])
  }
  
  df_complete <- df[complete_idx, ] # 在完整行子集上检测，保留原始所有列
  
  # value="flagged" 得到每行是否通过指定测试的汇总标记（summary）
  ds_flags <- CoordinateCleaner::clean_dataset(
    x = df_complete,
    lon = lon,
    lat = lat,
    ds = dataset_col,
    tests = test_dataset,
    value = "flagged",
    verbose = FALSE
    # graphs = FALSE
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
  log_info("Start: IUCN geographic range check (cc_iucn)")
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
# 计算动态阈值：基于 species 列的 99% 分位数
# =================================================================================================

get_thin_threshold <- function(df, spec_col = SPECIES_COL, quantile_prob = QUANTILE_PROB) {
  counts <- df |>
    dplyr::count(.data[[spec_col]], name = "record_count") |>
    dplyr::pull(record_count)

  threshold <- as.numeric(stats::quantile(counts, probs = quantile_prob, names = FALSE))

  species_stats <- dplyr::tibble(
    total_species = length(counts),
    num_species_above = sum(counts >= threshold)
  )

  log_info("Dynamic threshold (99th pct): {threshold} records ({species_stats$num_species_above} / {species_stats$total_species} species will be thinned)")

  threshold
}


# =================================================================================================
# 核心函数：对单个 year × species 组合进行空间稀疏化
# =================================================================================================

thin_species_year <- function(df_full, y, s, thin_par, reps, lat_col, long_col, spec_col, year_col, out_dir, spthin_lat_col, spthin_long_col, max_deletion_ratio) {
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

      thinned_df[[spec_col]] <- s

      thinned_df_joined <- dplyr::semi_join(
        df_species_year,
        thinned_df,
        by = setNames(
          c(spec_col, spthin_lat_col, spthin_long_col),
          c(spec_col, lat_col, long_col)
        )
      )

      # 计算删除比例
      deletion_ratio <- (nrow(df_species_year) - nrow(thinned_df_joined)) / nrow(df_species_year)
      
      # 如果删除的比例过高，将被判定为异常，就不保留结果
      if (deletion_ratio > max_deletion_ratio) {
        log_warn("[{y}] {round(deletion_ratio * 100, 2)}% records deleted for {s} (exceeds threshold {round(max_deletion_ratio * 100, 2)}%). Keeping original data.")
        return(df_species_year)
      }

      log_info("[{y}] {round(deletion_ratio * 100, 2)}% records deleted for {s}, remaining: {nrow(thinned_df_joined)}")
      thinned_df_joined
    },
    error = function(e) {
      log_warn("Error processing year {y}, species {s}: {e$message}")
      NULL
    }
  )
}

# =================================================================================================
# 空间稀疏化：对清洗后的数据框执行 spThin
# =================================================================================================
#
# 参数：
#   df_clean: 已完成坐标清洗的数据框
#   其余参数均使用全局常量默认值，也可显式覆盖
#
# 返回：
#   稀疏化后的数据框；若无符合阈值的物种则原样返回去重后的数据
run_spatial_thinning <- function(
  df_clean,
  year_col          = YEAR_COL,
  species_col       = SPECIES_COL,
  lon               = LON,
  lat               = LAT,
  thin_par          = THIN_PAR,
  reps              = REPS,
  n_workers         = N_WORKERS,
  out_dir           = SPTHIN_OUTPUT_DIR,
  spthin_lat_col    = SPTHIN_LAT_COL,
  spthin_long_col   = SPTHIN_LONG_COL,
  max_deletion_ratio = MAX_DELETION_RATIO,
  quantile_prob     = QUANTILE_PROB
) {
  log_info("Start: spatial thinning (spThin)...")

  df_thin <- dplyr::distinct(
    df_clean,
    .data[[year_col]], .data[[species_col]], .data[[lon]], .data[[lat]],
    .keep_all = TRUE
  )
  log_info("After deduplication by year-species-lon-lat: {nrow(df_thin)} records")

  threshold <- get_thin_threshold(df_thin, quantile_prob = quantile_prob)

  species_counts <- df_thin |>
    dplyr::count(.data[[species_col]], name = "record_count") |>
    dplyr::filter(record_count >= threshold)

  if (nrow(species_counts) == 0) {
    log_info("No species meet threshold, returning deduplicated data as-is")
    return(df_thin)
  }

  task_queue <- df_thin |>
    dplyr::filter(.data[[species_col]] %in% species_counts[[species_col]]) |>
    dplyr::count(.data[[year_col]], .data[[species_col]]) |>
    dplyr::rename(year = !!rlang::sym(year_col), species = !!rlang::sym(species_col))

  log_info("Task queue: {nrow(task_queue)} year-species combinations")

  skipped_data <- df_thin |>
    dplyr::filter(!.data[[species_col]] %in% species_counts[[species_col]])

  if (nrow(skipped_data) > 0) {
    n_skipped_sp <- dplyr::n_distinct(skipped_data[[species_col]])
    log_info("Skipped {nrow(skipped_data)} records from {n_skipped_sp} low-record species")
  } else {
    skipped_data <- NULL
  }

  log_info("Parallel processing {nrow(task_queue)} tasks with {n_workers} workers...")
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

  # 过滤出有效的稀疏化结果（非NULL、非空数据框）并合并
  thinned_data <- dplyr::bind_rows(Filter(
    function(x) is.data.frame(x) && nrow(x) > 0,
    chunk_results
  ))

  # 合并稀疏化后的数据与被跳过的低频物种数据
  result <- dplyr::bind_rows(
    if (nrow(thinned_data) > 0) thinned_data else NULL,
    skipped_data
  )

  # 若无有效结果则回退到去重后的原始数据并清理内存
  if (is.null(result) || nrow(result) == 0) {
    log_warn("No valid data after spThin, returning deduplicated data as fallback")
    return(df_thin)
  }

  # 释放中间变量占用的内存
  rm(df_thin, chunk_results, thinned_data, skipped_data)
  gc()
  result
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

log_info("Starting GBIF data cleaning using CoordinateCleaner...")

parquet_files <- list.files(INPUT_DIR, pattern = "\\.parquet$", full.names = TRUE)
log_info("Found {length(parquet_files)} parquet files in {INPUT_DIR}")

if (length(parquet_files) == 0) {
  stop(glue::glue("No parquet files found in {INPUT_DIR}"))
}

# 创建输出目录
dir.create(SPTHIN_OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)

# 加载候选物种 speciesKey、IUCN 物种范围、海洋范围（均只加载一次，所有文件共用）
candidate_species_keys <- load_candidate_species_keys(CANDIDATE_SPECIES_FILE)
# iucn_ranges <- load_iucn_ranges(IUCN_DATA_DIR)
seas_ref_preloaded <- load_seas_reference(scale = 50)

# 计算总文件数，打印处理计划
n_files <- length(parquet_files)
log_info("Total files to process: {n_files}")

# 逐文件处理
for (i in seq_len(n_files)) {
  input_file <- parquet_files[i]
  base_name <- tools::file_path_sans_ext(basename(input_file))
  out_path <- file.path(SPTHIN_OUTPUT_DIR, paste0(base_name, ".parquet"))

  # 检查输出文件是否已存在且有效
  check_status <- check_output_file(out_path)
  if (check_status == "skip") {
    next
  }

  cat("\n")
  log_info("Processing file {i} / {n_files} : {basename(input_file)}")

  # 读取 parquet 文件，先按候选物种过滤，再预处理
  df <- arrow::read_parquet(input_file) |>
    tibble::as_tibble() |>
    filter_by_species_key(candidate_species_keys) |>
    prepare_input(
        lon = LON,
        lat = LAT,
        uncertainty_col = UNCERTAINTY_COL,
        species_col = SPECIES_COL,
        max_uncertainty_m = MAX_UNCERTAINTY
    )
  log_info("Input records after species filter: {nrow(df)}")

  # 执行清洗步骤 1: 综合坐标清洗
  df_clean <- run_coordinate_cleaning(
    df = df,
    tests = TEST1,
    lon = LON,
    lat = LAT,
    species_col = SPECIES_COL,
    countries_col = COUNTRIES_COL
  )

  # # 执行清洗步骤 2: IUCN 范围检查
  # df_clean <- run_iucn_check(
  #   df = df_clean,
  #   iucn_ranges = iucn_ranges,
  #   lon = LON,
  #   lat = LAT,
  #   species_col = SPECIES_COL
  # )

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
    dataset_col = DATASET_COL,
    test_dataset = TEST_DATASET
  )

  # 执行清洗步骤 5: spThin 空间稀疏化
  df_output <- run_spatial_thinning(
    df_clean = df_clean,
    year_col = YEAR_COL,
    species_col = SPECIES_COL,
    lon = LON,
    lat = LAT,
    thin_par = THIN_PAR,
    reps = REPS,
    n_workers = N_WORKERS,
    out_dir = SPTHIN_OUTPUT_DIR,
    spthin_lat_col = SPTHIN_LAT_COL,
    spthin_long_col = SPTHIN_LONG_COL,
    max_deletion_ratio = MAX_DELETION_RATIO,
    quantile_prob = QUANTILE_PROB
  )

  # 对比清洗前后数据的差异
  n_before_clean <- nrow(df)  # 清洗前的行数
  n_after_clean <- nrow(df_output)  # 清洗后的行数
  n_difference <- n_before_clean - n_after_clean
  pct_difference <- if (n_before_clean > 0) round(100 * n_difference / n_before_clean, 2) else 0
  
  log_info("[{basename(input_file)}] Data cleaning summary: Before: {n_before_clean} | After: {n_after_clean} | Removed: {n_difference} ({pct_difference}%)")
  
  if (pct_difference > 75) {
    log_warn("[{basename(input_file)}] WARNING: Data loss exceeds 75% ({pct_difference}% removed). Please review the cleaning process!")
  }
  cat("\n")
  
  # 写出结果（out_path 已在循环开头定义）
  arrow::write_parquet(df_output, out_path)
}
