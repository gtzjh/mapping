# =================================================================================================
# 清洗流程：
#   0. 候选物种过滤：仅保留 candidate_species.parquet 中的目标物种记录
#   1. 数据预处理：剔除缺失经纬度、无效坐标、以及坐标不确定性 > 10m 的记录 cc_val
#   2. 独立坐标检查：依次执行 cc_aohi、cc_dupl、cc_equ、cc_gbif、cc_inst、cc_zero、cc_cen、cc_sea
#   3. 数据集异常检查：分别执行 ddmm 转换错误检测与 periodicity 检测
#   4. spThin 空间稀疏化：按年份×物种进行空间稀疏化，去除空间冗余
#
# 参考文档：
#   https://cran.r-project.org/web/packages/CoordinateCleaner/refman/CoordinateCleaner.html
#   https://cran.r-project.org/web/packages/spThin/refman/spThin.html
#
# 输入数据：data/GBIF_download/[continent]_[year].parquet
#           data/candidate_species.parquet（候选物种列表）
# 输出数据：data/GBIF_cleaned/global_[year].parquet
#   命名规则：每个年份输出一个全年全球清洗结果文件
#   例如：2020 年六个大洲输入 → global_2020.parquet
# 可配置参数：
#   MIN_YEAR / MAX_YEAR：处理年份区间，必须填写四位整数
# 日志输出：
#   data/.logs/step4_clean.log
# 注意：
# - MAX_UNCERTAINTY 固定为 10m，不再修改
# - IUCN检查不做，因为发现没有用
# - 数据集检查中的 periodicity 现在按全年全球数据执行；对于记录过少或空间跨度不足的数据集，会保留并记录告警
# - "seas" 处理效率很低，建议改为分批次，并调用多核心进行
# - spThin如果并行的进程数设置太高，容易被系统杀掉，导致失败。
# - spThin 现在按全年全球数据执行，但仍仅对记录数达到动态阈值的物种启用
# =================================================================================================


library(CoordinateCleaner)
library(arrow)
library(tidyverse)
library(terra)
library(glue)
library(spThin)
library(parallel)
library(logger)


# =================================================================================================
# 输入目录
INPUT_DIR <- "data/GBIF_download"         # 输入目录
SPTHIN_OUTPUT_DIR <- "data/GBIF_cleaned"  # 输出目录
SEA_REF_SHAPEFILE <- "data/GISData/ne_50m_land/ne_50m_land.shp"  # cc_sea 陆地范围 shapefile 路径
CANDIDATE_SPECIES_FILE <- "data/candidate_species.parquet"  # 候选物种文件

# 输入输出命名参数
EXPECTED_CONTINENTS <- c("africa", "asia", "europe", "north_america", "oceania", "south_america")
INPUT_FILE_REGEX <- "^(.+)_([0-9]{4})\\.parquet$"  # 输入文件命名模式：[continent]_[year].parquet
OUTPUT_FILE_PREFIX <- "global"  # 年度全球输出文件前缀

# 并行工作进程数
N_WORKERS <- 40

# 删除告警阈值；超过该比例时记录 warning，但不回退结果
MAX_DELETION_RATIO <- 0.5

# 最大坐标不确定性（米，固定为 10m）
MAX_UNCERTAINTY <- 10

# 处理的年份
MIN_YEAR <- 2020L  # 最小处理年份（含），必须为四位整数且不能为空
MAX_YEAR <- 2025L  # 最大处理年份（含），必须为四位整数且不能为空


# =================================================================================================
# 日志文件路径
# =================================================================================================
LOG_FILE <- "data/.logs/step4_clean.log"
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
SEA_REF_SCALE <- 50  # cc_sea 参考陆地数据的 Natural Earth 分辨率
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
# 空间稀疏化参数
# =================================================================================================
SPTHIN_LAT_COL <- "Latitude"  # spThin 返回列名（包内固定，不用改）
SPTHIN_LONG_COL <- "Longitude"  # spThin 返回列名（包内固定，不用改）
THIN_PAR <- 0.01  # spThin 核心参数：点位间的最小距离（单位：KM）
REPS <- 50  # spThin 算法重复次数
QUANTILE_PROB <- 0.95  # 用于计算稀疏化阈值的分位数概率


# =================================================================================================
# 加载海陆参考数据
# =================================================================================================
# 加载 Natural Earth 全球陆地 shapefile，用于 CoordinateCleaner::cc_sea 测试
# 将 shapefile 转换为 terra::SpatVector 对象供所有 chunk 共用，避免重复读取
#
# 参数：
#   shapefile_path: Natural Earth 陆地 shapefile 的完整路径
#
# 返回：
#   terra::SpatVector 对象，包含全球陆地范围信息
load_seas_reference <- function(shapefile_path) {
  # 记录海陆参考数据的加载起点。
  log_info("Loading seas reference data from {shapefile_path}...")
  # 读取全球陆地矢量边界，供 cc_sea 复用。
  seas_ref <- terra::vect(shapefile_path)
  # 记录加载完成并返回预加载对象。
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
  # 读取并整理候选物种的 speciesKey 列。
  log_info("Loading candidate species keys from {candidate_file}...")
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
  log_info("Prepared {length(year_groups)} yearly global groups from {nrow(file_info)} parquet files")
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
    "Selected year range: {format_year_range_label(min_year, max_year)}; matched years: {paste(sort(unique(filtered_file_info$year)), collapse = ', ')}"
  )

  filtered_file_info
}

# 将同一年份的多个大洲 parquet 合并读取为一个数据框。
load_year_data <- function(year, year_files) {
  # 记录当前年份及其来源文件。
  log_info("[{year}] Loading global yearly dataset from {length(year_files)} continent files")
  log_info("[{year}] Source files: {paste(basename(year_files), collapse = ', ')}")

  # 利用 Arrow 数据集统一读取并收集到内存。
  df <- arrow::open_dataset(
    sources = year_files,
    format = "parquet",
    unify_schemas = TRUE
  ) |>
    dplyr::collect() |>
    tibble::as_tibble()

  # 记录合并后的原始行数。
  log_info("[{year}] Loaded {nrow(df)} rows before candidate species filtering")
  df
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
        log_info("Output file valid but empty, skipping: {path}")
        return("skip")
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
log_filter_step <- function(step_name, n_in, n_out, warn_threshold = NULL) {
  # 计算本步骤的删除行数与删除比例。
  n_removed <- n_in - n_out
  deletion_ratio <- if (n_in > 0) n_removed / n_in else 0
  pct_removed <- if (n_in > 0) round(100 * deletion_ratio, 2) else 0
  log_info("[{step_name}] Input: {n_in} | Output: {n_out} | Removed: {n_removed} ({pct_removed}%)")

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
    "[{context}] Required module input columns validated: {paste(required_cols, collapse = ', ')}"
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
    "[{step_name}] Datasets passing: {n_pass} | failing: {n_fail} | undetermined: {n_undetermined}"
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
# 这里统一封装日志、空输入处理，以及 seas/centroids 所需的可选并行切块逻辑。

# 规范化并行 worker 数，保证至少返回 1。
normalize_workers <- function(workers) {
  # 将输入安全地转为整数 worker 数。
  workers <- as.integer(workers)
  if (is.na(workers) || workers < 1L) {
    return(1L)
  }
  workers
}

# 串行执行单个 CoordinateCleaner 步骤并记录行数变化。
run_serial_cleaning_step <- function(df, step_name, cleaner) {
  # 空输入时直接返回，避免无意义调用底层清洗函数。
  n_in <- nrow(df)
  if (n_in == 0) {
    log_info("{step_name} skipped: input is empty")
    return(tibble::as_tibble(df))
  }

  # 执行实际清洗函数并统一转换为 tibble。
  result <- cleaner(df) |>
    tibble::as_tibble()

  # 记录该步骤的过滤效果。
  log_filter_step(step_name, n_in, nrow(result))
  result
}

# 生成用于日志展示的标签预览字符串。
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

# 将并行结果对象统一解释为可读的问题描述。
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

# 按需以串行或并行方式执行坐标清洗步骤。
run_parallel_cleaning_step <- function(df, step_name, cleaner, workers = 1L) {
  # 空输入直接跳过，保持返回类型稳定。
  n_in <- nrow(df)
  if (n_in == 0) {
    log_info("{step_name} skipped: input is empty")
    return(tibble::as_tibble(df))
  }

  # 根据输入规模和 worker 数决定是否启用并行。
  workers <- normalize_workers(workers)
  use_parallel <- workers > 1L && n_in > 1L

  if (!use_parallel) {
    # 串行模式下直接运行清洗函数。
    result <- cleaner(df) |>
      tibble::as_tibble()
    log_filter_step(step_name, n_in, nrow(result))
    return(result)
  }

  # 将输入数据按行切块后分发到多个进程。
  workers_eff <- min(workers, n_in)
  index_chunks <- parallel::splitIndices(n_in, workers_eff)
  log_info("{step_name}: parallel mode with {workers_eff} workers and {length(index_chunks)} chunks")

  chunk_results <- parallel::mclapply(
    seq_along(index_chunks),
    function(i) {
      idx <- index_chunks[[i]]
      chunk_df <- df[idx, , drop = FALSE]
      tryCatch(
        cleaner(chunk_df) |>
          tibble::as_tibble(),
        error = function(e) {
          stop(glue::glue("{step_name} chunk {i} failed: {e$message}"))
        }
      )
    },
    mc.cores = workers_eff
  )

  # 先检查返回块数量是否与输入块一致。
  if (length(chunk_results) != length(index_chunks)) {
    stop(glue::glue(
      "{step_name} returned {length(chunk_results)} chunk results for {length(index_chunks)} input chunks."
    ))
  }

  # 再逐块识别异常、空值或类型错误。
  chunk_issues <- vapply(
    chunk_results,
    describe_parallel_result_issue,
    character(1),
    empty_is_error = FALSE,
    USE.NAMES = FALSE
  )
  invalid_chunk_idx <- which(!is.na(chunk_issues) & nzchar(chunk_issues))
  if (length(invalid_chunk_idx) > 0) {
    invalid_labels <- paste0(
      "chunk ",
      invalid_chunk_idx,
      " (",
      chunk_issues[invalid_chunk_idx],
      ")"
    )
    stop(glue::glue(
      "{step_name} failed for {length(invalid_chunk_idx)} parallel chunks: {format_label_preview(invalid_labels)}"
    ))
  }

  # 合并所有块结果并记录整体过滤效果。
  result <- tryCatch(
    dplyr::bind_rows(chunk_results),
    error = function(e) {
      stop(glue::glue(
        "{step_name} failed while combining parallel chunk results: {e$message}"
      ))
    }
  )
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
  log_info("Start: Areas of high observation intensity check (cc_aohi)")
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
  log_info("Start: Duplicate coordinate check (cc_dupl)")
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
  log_info("Start: Equal latitude/longitude check (cc_equ)")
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
  log_info("Start: GBIF headquarters check (cc_gbif)")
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
  log_info("Start: Biodiversity institution check (cc_inst)")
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
  log_info("Start: Zero coordinate check (cc_zero)")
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
# 坐标清洗：cc_sea
# =================================================================================================
run_cc_sea <- function(
  df,
  seas_ref = NULL,
  lon = "decimalLongitude",
  lat = "decimalLatitude",
  scale = SEA_REF_SCALE,
  workers = 1L
) {
  # 剔除落在海洋中的坐标，可按块并行执行。
  log_info("Start: Sea coordinate check (cc_sea)")
  run_parallel_cleaning_step(
    df = df,
    step_name = "run_cc_sea",
    workers = workers,
    cleaner = function(data) {
      # 未预加载海陆参考时回退到 CoordinateCleaner 内置参考。
      if (is.null(seas_ref)) {
        CoordinateCleaner::cc_sea(
          x = data,
          lon = lon,
          lat = lat,
          scale = scale,
          speedup = TRUE,
          value = "clean",
          verbose = FALSE
        )
      } else {
        # 使用预加载的陆地矢量参考减少重复读取。
        CoordinateCleaner::cc_sea(
          x = data,
          lon = lon,
          lat = lat,
          ref = seas_ref,
          speedup = TRUE,
          value = "clean",
          verbose = FALSE
        )
      }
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
  test = CENTROIDS_TEST,
  workers = 1L
) {
  # 剔除落在国家或省级质心附近的可疑坐标。
  log_info("Start: Political centroid check (cc_cen)")
  run_parallel_cleaning_step(
    df = df,
    step_name = "run_cc_cen",
    workers = workers,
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
# 坐标清洗流水线：按固定顺序执行 8 个独立清洗函数
# =================================================================================================
run_coordinate_cleaning_pipeline <- function(
  df,
  seas_ref = NULL,
  lon = "decimalLongitude",
  lat = "decimalLatitude",
  species_col = "species",
  workers = 1L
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
      species_col = species_col,
      workers = workers
    ) |>
    # 删除落海记录。
    run_cc_sea(
      seas_ref = seas_ref,
      lon = lon,
      lat = lat,
      workers = workers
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
  log_info("Start: Dataset attribute check (cd_ddmm + cd_round)")
  checkmate::assert_names(names(df), must.include = c(lon, lat, dataset_col), .var.name = "run_dataset_check columns")

  # 空输入直接返回，避免下游统计报错。
  n_before <- nrow(df)
  if (n_before == 0) {
    log_info("run_dataset_check skipped: input is empty")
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
    log_info("Note: {n_incomplete} rows skipped by dataset check due to missing lon/lat/dataset_col; these rows will be preserved")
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
      "Skipping dataset-level checks for {nrow(skipped_datasets)} datasets with <= {min_dataset_records} complete records; preserving {sum(skipped_datasets$n_dataset_records)} rows as-is"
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
      "Skipping CoordinateCleaner::cd_round for {nrow(periodicity_skipped_datasets)} datasets with < {min_unique_coords} unique coordinate pairs; preserving those rows as-is"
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

    periodicity_summary <- CoordinateCleaner::cd_round(
      x = periodicity_input,
      lon = lon,
      lat = lat,
      ds = dataset_col,
      value = "dataset",
      graphs = FALSE,
      verbose = FALSE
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
# 计算动态阈值：基于 species 列的分位数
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

  log_info("Dynamic threshold (99th pct): {threshold} records ({species_stats$num_species_above} / {species_stats$total_species} species will be thinned)")

  threshold
}


# =================================================================================================
# 核心函数：对单个 year × species 组合进行空间稀疏化
# =================================================================================================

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

      # 计算删除比例；这里的分母和分子都基于去重后的唯一坐标点
      deletion_ratio <- (nrow(df_species_year) - nrow(thinned_df_joined)) / nrow(df_species_year)

      # 删除比例过高时仅记录告警；结果仍然保留
      if (deletion_ratio > max_deletion_ratio) {
        log_warn(
          "[{y}] spThin removed {round(deletion_ratio * 100, 2)}% for {s} (exceeds {round(max_deletion_ratio * 100, 2)}%)."
        )
      } else {
        log_info(
          "[{y}] spThin removed {round(deletion_ratio * 100, 2)}% for {s}; remaining: {nrow(thinned_df_joined)}"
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
  # 对高密度物种执行按 year × species 的空间稀疏化。
  log_info("Start: spatial thinning (spThin)...")
  checkmate::assert_names(names(df_clean), must.include = c(year_col, species_col, lon, lat), .var.name = "run_spatial_thinning columns")

  # 空输入直接返回，避免创建空任务队列。
  if (nrow(df_clean) == 0) {
    log_info("run_spatial_thinning skipped: input is empty")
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
  log_info("Deduplication keeps the first row for each unique year-species-lon-lat key; all subsequent spThin metrics in this function are based on deduplicated unique-coordinate rows.")
  thin_input_rows <- nrow(df_thin)

  # 去重后若为空，直接结束当前流程。
  if (nrow(df_thin) == 0) {
    log_info("No data remaining after deduplication")
    return(finalize_spatial_thinning(df_thin, input_rows = thin_input_rows))
  }

  # 根据当前物种分布计算稀疏化触发阈值。
  threshold <- get_thin_threshold(df_thin, quantile_prob = quantile_prob)

  # 选出记录数达到阈值、需要做稀疏化的物种。
  species_counts <- df_thin |>
    dplyr::count(.data[[species_col]], name = "record_count") |>
    dplyr::filter(record_count >= threshold)

  if (nrow(species_counts) == 0) {
    log_info("No species meet threshold, returning deduplicated unique-coordinate data as-is")
    return(finalize_spatial_thinning(df_thin, input_rows = thin_input_rows))
  }

  # 构造待处理的 year × species 任务队列。
  task_queue <- df_thin |>
    dplyr::filter(.data[[species_col]] %in% species_counts[[species_col]]) |>
    dplyr::count(.data[[year_col]], .data[[species_col]]) |>
    dplyr::rename(year = !!rlang::sym(year_col), species = !!rlang::sym(species_col))

  log_info("Task queue: {nrow(task_queue)} year-species combinations")

  # 低记录数物种不参与稀疏化，后续直接拼回结果。
  skipped_data <- df_thin |>
    dplyr::filter(!.data[[species_col]] %in% species_counts[[species_col]])

  if (nrow(skipped_data) > 0) {
    n_skipped_sp <- dplyr::n_distinct(skipped_data[[species_col]])
    log_info("Skipped {nrow(skipped_data)} deduplicated unique-coordinate rows from {n_skipped_sp} low-record species")
  } else {
    skipped_data <- NULL
  }

  # 并行执行每个 year × species 的 spThin 任务。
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
# 主流程：按年份聚合处理 GBIF_download 目录下的全球 parquet 数据
# =================================================================================================
#
# 整个流程分为以下步骤：
# 1. 定义常量：输入目录、输出目录
# 2. 获取输入目录中所有的 parquet 文件，并按年份分组
# 3. 对每个年份聚合同年六个大洲文件，统一读取、处理、输出

log_info("Starting GBIF data cleaning using CoordinateCleaner...")

parquet_files <- list.files(INPUT_DIR, pattern = "\\.parquet$", full.names = TRUE)
log_info("Found {length(parquet_files)} parquet files in {INPUT_DIR}")

if (length(parquet_files) == 0) {
  stop(glue::glue("No parquet files found in {INPUT_DIR}"))
}

# 创建输出目录
dir.create(SPTHIN_OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)

# 加载候选物种 speciesKey、海洋范围（均只加载一次，所有文件共用）
candidate_species_keys <- load_candidate_species_keys(CANDIDATE_SPECIES_FILE)
seas_ref_preloaded <- load_seas_reference(SEA_REF_SHAPEFILE)

# 按年份组织输入文件
year_groups <- build_year_file_groups(
  parquet_files,
  min_year = MIN_YEAR,
  max_year = MAX_YEAR
)
n_years <- length(year_groups)
log_info("Total yearly global datasets to process: {n_years}")

# 逐年处理
for (i in seq_len(n_years)) {
  year <- names(year_groups)[i]
  year_files <- unname(year_groups[[i]])
  base_name <- glue::glue("{OUTPUT_FILE_PREFIX}_{year}")
  out_path <- file.path(SPTHIN_OUTPUT_DIR, paste0(base_name, ".parquet"))

  # 检查输出文件是否已存在且有效
  check_status <- check_output_file(out_path)
  if (check_status == "skip") {
    next
  }

  cat("\n")
  log_info("Processing year {i} / {n_years} : {year}")

  # 读取全年全球 parquet 数据，先按候选物种过滤，再预处理
  df_raw <- load_year_data(year = year, year_files = year_files)
  validate_module_input_columns(
    df_raw,
    context = glue::glue("[{year}] module input")
  )

  df <- df_raw |>
    filter_by_species_key(candidate_species_keys) |>
    prepare_input(
        lon = LON,
        lat = LAT,
        uncertainty_col = UNCERTAINTY_COL,
        species_col = SPECIES_COL,
        max_uncertainty_m = MAX_UNCERTAINTY
    )
  log_info("[{year}] Input records after species filter and preprocessing: {nrow(df)}")

  # 执行清洗步骤 1: 8 个独立坐标清洗函数
  df_clean <- run_coordinate_cleaning_pipeline(
    df = df,
    seas_ref = seas_ref_preloaded,
    lon = LON,
    lat = LAT,
    species_col = SPECIES_COL,
    workers = N_WORKERS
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

  # 执行清洗步骤 3: spThin 空间稀疏化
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
  log_filter_step(
    step_name = glue::glue("{base_name}_overall_cleaning"),
    n_in = nrow(df),
    n_out = nrow(df_output),
    warn_threshold = MAX_DELETION_RATIO
  )
  cat("\n")

  # 写出结果（out_path 已在循环开头定义）
  write_parquet_safely(df_output, out_path)
}
