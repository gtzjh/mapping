################################################################################
# 模块：GBIF 候选物种筛选 + 坐标质量清洗 + 空间稀疏化 (spThin)
################################################################################
#
# 功能说明：
#   - 按候选物种 speciesKey 提前过滤，缩减后续处理的数据量
#   - 对 GBIF 物种分布点位进行多阶段坐标质量检查与清洗
#   - 按年份聚合同年各大洲 parquet，处理全年全球 GBIF 原始数据
#   - 对清洗后的数据进行空间稀疏化处理
#
# 清洗流程：
#   0. 候选物种过滤：仅保留 candidate_species.parquet 中的目标物种记录
#   1. 数据预处理：剔除缺失经纬度、无效坐标、过大不确定性的记录 cc_val
#   2. 独立坐标检查：依次执行 cc_aohi、cc_dupl、cc_equ、cc_gbif、cc_inst、cc_zero、cc_sea、cc_cen
#   3. IUCN 范围检查：验证坐标是否落在物种已知分布范围内
#   4. 数据集异常检查：分别执行 ddmm 转换错误检测与 periodicity 检测
#   5. spThin 空间稀疏化：按年份×物种进行空间稀疏化，去除空间冗余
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
# 日志输出：
#   data/.logs/step4_clean.log
#
# 注意：
# - IUCN检查先不做
# - 数据集检查中的 periodicity 现在按全年全球数据执行；对于记录过少或空间跨度不足的数据集，会保留并记录告警
# - "seas" 和 "centroids" 这两个检查的处理效率很低，建议改为分批次，并调用多核心进行
# - spThin如果并行的进程数设置太高，容易被系统杀掉，导致失败。
# - spThin 现在按全年全球数据执行，但仍仅对记录数达到动态阈值的物种启用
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

# 日志文件路径
LOG_FILE <- "data/.logs/step4_clean.log"
dir.create(dirname(LOG_FILE), showWarnings = FALSE, recursive = TRUE)
log_appender(appender_tee(LOG_FILE))


LON <- "decimalLongitude"  # 经度列名
LAT <- "decimalLatitude"  # 纬度列名
SPECIES_COL <- "species"  # 物种列名
DATASET_COL <- "datasetKey"  # 数据集列名
UNCERTAINTY_COL <- "coordinateUncertaintyInMeters"  # 坐标不确定性列名
MAX_UNCERTAINTY <- 10  # 最大坐标不确定性（米）
EXPECTED_CONTINENTS <- c("africa", "asia", "europe", "north_america", "oceania", "south_america")
INPUT_FILE_REGEX <- "^(.+)_([0-9]{4})\\.parquet$"  # 输入文件命名模式：[continent]_[year].parquet
OUTPUT_FILE_PREFIX <- "global"  # 年度全球输出文件前缀

TEST_DATASET <- c("ddmm", "periodicity")  # 数据集检查测试：可选 "ddmm"、"periodicity" 或两者都选
DATASET_CHECK_MIN_RECORDS <- 10  # 仅对 complete-case 记录数 > 10 的 datasetKey 执行数据集检查
DATASET_CHECK_MIN_UNIQUE_COORDS <- 4  # 仅对唯一坐标点数 >= 4 的 datasetKey 执行 cd_round，绕过 CoordinateCleaner 3.0.1 的内部 rbind 缺陷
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

# spThin / 删除告警相关参数
YEAR_COL        <- "year"        # 记录年份信息对应的列
SPTHIN_LAT_COL  <- "Latitude"    # spThin 返回列名（包内固定，不用改）
SPTHIN_LONG_COL <- "Longitude"   # spThin 返回列名（包内固定，不用改）
N_WORKERS       <- 10             # 并行工作进程数
THIN_PAR        <- 0.01          # spThin 核心参数：点位间的最小距离（单位：KM）
REPS            <- 10            # spThin 算法重复次数
MAX_DELETION_RATIO <- 0.5        # 删除告警阈值；超过该比例时记录 warning，但不回退结果
QUANTILE_PROB   <- 0.99          # 用于计算稀疏化阈值的分位数概率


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
load_seas_reference <- function(scale = SEA_REF_SCALE) {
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
  expected_continents = EXPECTED_CONTINENTS
) {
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

  if (nrow(invalid_files) > 0) {
    stop(glue::glue(
      "Input files do not match pattern '[continent]_[year].parquet': {paste(invalid_files$file, collapse = ', ')}"
    ))
  }

  unexpected_continents <- setdiff(sort(unique(file_info$continent)), expected_continents)
  if (length(unexpected_continents) > 0) {
    stop(glue::glue(
      "Unexpected continent names in input files: {paste(unexpected_continents, collapse = ', ')}"
    ))
  }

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

  file_info |>
    dplyr::arrange(year, match(continent, expected_continents))
}

build_year_file_groups <- function(
  parquet_files,
  expected_continents = EXPECTED_CONTINENTS
) {
  file_info <- parse_input_file_info(
    parquet_files = parquet_files,
    expected_continents = expected_continents
  )

  year_groups <- split(
    file_info$path,
    factor(file_info$year, levels = sort(unique(file_info$year)))
  )

  log_info("Prepared {length(year_groups)} yearly global groups from {nrow(file_info)} parquet files")
  year_groups
}

load_year_data <- function(year, year_files) {
  log_info("[{year}] Loading global yearly dataset from {length(year_files)} continent files")
  log_info("[{year}] Source files: {paste(basename(year_files), collapse = ', ')}")

  df <- arrow::open_dataset(
    sources = year_files,
    format = "parquet",
    unify_schemas = TRUE
  ) |>
    dplyr::collect() |>
    tibble::as_tibble()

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
  species_col <- if ("specieskey" %in% names(df)) "specieskey" else "speciesKey"
  if (!species_col %in% names(df)) {
    stop("Input dataframe must contain 'specieskey' or 'speciesKey' column.")
  }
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
  if (!file.exists(path)) {
    return("not_found")
  }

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
validate_warn_threshold <- function(warn_threshold, context = "log_filter_step") {
  if (is.null(warn_threshold)) {
    return(NULL)
  }

  warn_threshold <- as.numeric(warn_threshold)
  if (length(warn_threshold) != 1 || is.na(warn_threshold) || warn_threshold < 0 || warn_threshold > 1) {
    stop(glue::glue(
      "{context} requires warn_threshold to be a single numeric value between 0 and 1."
    ))
  }

  warn_threshold
}

log_filter_step <- function(step_name, n_in, n_out, warn_threshold = NULL) {
  n_removed <- n_in - n_out
  deletion_ratio <- if (n_in > 0) n_removed / n_in else 0
  pct_removed <- if (n_in > 0) round(100 * deletion_ratio, 2) else 0
  log_info("[{step_name}] Input: {n_in} | Output: {n_out} | Removed: {n_removed} ({pct_removed}%)")

  warn_threshold <- validate_warn_threshold(warn_threshold, context = step_name)
  if (!is.null(warn_threshold) && n_in > 0 && n_removed > 0 && deletion_ratio > warn_threshold) {
    log_warn(
      "[{step_name}] Removal ratio {pct_removed}% exceeds warning threshold {round(100 * warn_threshold, 2)}%"
    )
  }
}

assert_required_columns <- function(df, required_cols, context) {
  missing_cols <- setdiff(required_cols, names(df))
  if (length(missing_cols) > 0) {
    stop(glue::glue(
      "{context} requires missing columns: {paste(missing_cols, collapse = ', ')}"
    ))
  }
}

column_has_nonempty_values <- function(x) {
  if (length(x) == 0) {
    return(FALSE)
  }

  if (is.factor(x)) {
    x <- as.character(x)
  }

  if (is.character(x)) {
    return(any(!is.na(x) & nzchar(trimws(x))))
  }

  any(!is.na(x))
}

validate_module_input_columns <- function(
  df,
  required_cols = c(SPECIES_COL, LON, LAT, DATASET_COL, UNCERTAINTY_COL, YEAR_COL),
  context = "module input"
) {
  assert_required_columns(df, required_cols = required_cols, context = context)

  if (nrow(df) == 0) {
    stop(glue::glue("{context} contains 0 rows; required columns cannot be validated."))
  }

  empty_cols <- required_cols[
    !vapply(required_cols, function(col) column_has_nonempty_values(df[[col]]), logical(1))
  ]

  if (length(empty_cols) > 0) {
    stop(glue::glue(
      "{context} has required columns with no non-empty values: {paste(empty_cols, collapse = ', ')}"
    ))
  }

  log_info(
    "[{context}] Required module input columns validated: {paste(required_cols, collapse = ', ')}"
  )

  invisible(TRUE)
}

dataset_summary_to_flags <- function(summary_df, dataset_col, pass_col, step_name) {
  if (!is.data.frame(summary_df)) {
    stop(glue::glue("{step_name} must return a data.frame for dataset-level summaries."))
  }

  if (!pass_col %in% names(summary_df)) {
    stop(glue::glue(
      "{step_name} dataset summary is missing required column '{pass_col}'."
    ))
  }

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

  if (is.null(dataset_values)) {
    stop(glue::glue(
      "{step_name} dataset summary does not expose dataset identifiers via '{dataset_col}', 'dataset', or row names."
    ))
  }

  flags_tbl <- tibble::tibble(
    !!dataset_col := as.character(dataset_values),
    pass = as.logical(summary_df[[pass_col]])
  )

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
  n_pass <- sum(flags %in% TRUE)
  n_fail <- sum(flags %in% FALSE)
  n_undetermined <- sum(is.na(flags))
  log_info(
    "[{step_name}] Datasets passing: {n_pass} | failing: {n_fail} | undetermined: {n_undetermined}"
  )
}

combine_dataset_test_flags <- function(flag_tbl, pass_cols) {
  if (length(pass_cols) == 0) {
    stop("combine_dataset_test_flags requires at least one active pass column.")
  }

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
  tmp_path <- tempfile(
    pattern = paste0(basename(path), "_"),
    tmpdir = dirname(path),
    fileext = ".tmp.parquet"
  )

  on.exit(
    {
      if (file.exists(tmp_path)) {
        file.remove(tmp_path)
      }
    },
    add = TRUE
  )

  arrow::write_parquet(df, tmp_path)

  if (file.exists(path)) {
    file.remove(path)
  }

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

normalize_workers <- function(workers) {
  workers <- as.integer(workers)
  if (is.na(workers) || workers < 1L) {
    return(1L)
  }
  workers
}

run_serial_cleaning_step <- function(df, step_name, cleaner) {
  n_in <- nrow(df)
  if (n_in == 0) {
    log_info("{step_name} skipped: input is empty")
    return(tibble::as_tibble(df))
  }

  result <- cleaner(df) |>
    tibble::as_tibble()

  log_filter_step(step_name, n_in, nrow(result))
  result
}

format_label_preview <- function(labels, max_labels = 5L) {
  labels <- unique(as.character(labels))
  if (length(labels) == 0) {
    return("none")
  }

  preview <- utils::head(labels, max_labels)
  suffix <- if (length(labels) > max_labels) {
    glue::glue(" ... (+{length(labels) - max_labels} more)")
  } else {
    ""
  }

  paste0(paste(preview, collapse = ", "), suffix)
}

describe_parallel_result_issue <- function(result, empty_is_error = FALSE) {
  if (inherits(result, "try-error")) {
    condition_obj <- attr(result, "condition")
    message <- if (!is.null(condition_obj)) {
      conditionMessage(condition_obj)
    } else {
      as.character(result)
    }
    return(trimws(message))
  }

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

run_parallel_cleaning_step <- function(df, step_name, cleaner, workers = 1L) {
  n_in <- nrow(df)
  if (n_in == 0) {
    log_info("{step_name} skipped: input is empty")
    return(tibble::as_tibble(df))
  }

  workers <- normalize_workers(workers)
  use_parallel <- workers > 1L && n_in > 1L

  if (!use_parallel) {
    result <- cleaner(df) |>
      tibble::as_tibble()
    log_filter_step(step_name, n_in, nrow(result))
    return(result)
  }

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

  if (length(chunk_results) != length(index_chunks)) {
    stop(glue::glue(
      "{step_name} returned {length(chunk_results)} chunk results for {length(index_chunks)} input chunks."
    ))
  }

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
  log_info("Start: Areas of high observation intensity check (cc_aohi)")
  run_serial_cleaning_step(
    df = df,
    step_name = "run_cc_aohi",
    cleaner = function(data) {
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
  log_info("Start: Duplicate coordinate check (cc_dupl)")
  run_serial_cleaning_step(
    df = df,
    step_name = "run_cc_dupl",
    cleaner = function(data) {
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
  log_info("Start: Equal latitude/longitude check (cc_equ)")
  run_serial_cleaning_step(
    df = df,
    step_name = "run_cc_equ",
    cleaner = function(data) {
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
  log_info("Start: GBIF headquarters check (cc_gbif)")
  run_serial_cleaning_step(
    df = df,
    step_name = "run_cc_gbif",
    cleaner = function(data) {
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
  log_info("Start: Biodiversity institution check (cc_inst)")
  run_serial_cleaning_step(
    df = df,
    step_name = "run_cc_inst",
    cleaner = function(data) {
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
  log_info("Start: Zero coordinate check (cc_zero)")
  run_serial_cleaning_step(
    df = df,
    step_name = "run_cc_zero",
    cleaner = function(data) {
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
  log_info("Start: Sea coordinate check (cc_sea)")
  run_parallel_cleaning_step(
    df = df,
    step_name = "run_cc_sea",
    workers = workers,
    cleaner = function(data) {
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
  log_info("Start: Political centroid check (cc_cen)")
  run_parallel_cleaning_step(
    df = df,
    step_name = "run_cc_cen",
    workers = workers,
    cleaner = function(data) {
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
  df |>
    run_cc_aohi(
      lon = lon,
      lat = lat,
      species_col = species_col
    ) |>
    run_cc_dupl(
      lon = lon,
      lat = lat,
      species_col = species_col
    ) |>
    run_cc_equ(
      lon = lon,
      lat = lat
    ) |>
    run_cc_gbif(
      lon = lon,
      lat = lat,
      species_col = species_col
    ) |>
    run_cc_inst(
      lon = lon,
      lat = lat,
      species_col = species_col
    ) |>
    run_cc_zero(
      lon = lon,
      lat = lat
    ) |>
    run_cc_sea(
      seas_ref = seas_ref,
      lon = lon,
      lat = lat,
      workers = workers
    ) |>
    run_cc_cen(
      lon = lon,
      lat = lat,
      species_col = species_col,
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
#   test_dataset: 要运行的测试类型。可选值：
#     - "ddmm": 测试 degree-minute 到 decimal-degree 的转换错误
#     - "periodicity": 识别数据中由于栅格化采样导致的坐标出现周期性模式
#     - c("ddmm", "periodicity"): 同时运行两种测试（默认）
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
  test_dataset = c("ddmm", "periodicity"),
  min_dataset_records = DATASET_CHECK_MIN_RECORDS,
  min_unique_coords = DATASET_CHECK_MIN_UNIQUE_COORDS,
  warn_threshold = MAX_DELETION_RATIO
) {
  log_info("Start: Dataset attribute check (cd_ddmm + cd_round)")
  assert_required_columns(
    df,
    required_cols = c(lon, lat, dataset_col),
    context = "run_dataset_check"
  )

  n_before <- nrow(df)
  if (n_before == 0) {
    log_info("run_dataset_check skipped: input is empty")
    return(tibble::as_tibble(df))
  }

  df_with_row_id <- df |>
    dplyr::mutate(.row_id = dplyr::row_number())

  complete_idx <- !is.na(df_with_row_id[[lon]]) &
    !is.na(df_with_row_id[[lat]]) &
    !is.na(df_with_row_id[[dataset_col]])
  n_complete <- sum(complete_idx)
  n_incomplete <- sum(!complete_idx)

  if (n_incomplete > 0) {
    log_info("Note: {n_incomplete} rows skipped by dataset check due to missing lon/lat/dataset_col; these rows will be preserved")
  }

  if (n_complete == 0) {
    log_warn("No complete cases for dataset check; returning input unchanged")
    return(tibble::as_tibble(df))
  }

  valid_tests <- c("ddmm", "periodicity")
  test_dataset <- unique(test_dataset)
  invalid_tests <- setdiff(test_dataset, valid_tests)
  if (length(invalid_tests) > 0) {
    stop(glue::glue(
      "Unsupported dataset tests requested: {paste(invalid_tests, collapse = ', ')}"
    ))
  }

  if (length(test_dataset) == 0) {
    log_info("No dataset tests configured; returning input unchanged")
    return(tibble::as_tibble(df))
  }

  min_dataset_records <- as.numeric(min_dataset_records)
  if (length(min_dataset_records) != 1 || is.na(min_dataset_records) || min_dataset_records < 0) {
    stop("run_dataset_check requires min_dataset_records to be a single non-negative numeric value.")
  }

  min_unique_coords <- as.numeric(min_unique_coords)
  if (length(min_unique_coords) != 1 || is.na(min_unique_coords) || min_unique_coords < 1) {
    stop("run_dataset_check requires min_unique_coords to be a single numeric value >= 1.")
  }

  df_complete <- df_with_row_id[complete_idx, , drop = FALSE]
  df_incomplete <- df_with_row_id[!complete_idx, , drop = FALSE]

  dataset_sizes <- df_complete |>
    dplyr::count(.data[[dataset_col]], name = "n_dataset_records") |>
    dplyr::arrange(.data[[dataset_col]])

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

  df_complete_checked_base <- as.data.frame(df_complete_checked_input)

  dataset_flags <- df_complete_checked_input |>
    dplyr::distinct(.data[[dataset_col]]) |>
    dplyr::arrange(.data[[dataset_col]])
  pass_cols <- character()

  if ("ddmm" %in% test_dataset) {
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
  }

  if ("periodicity" %in% test_dataset) {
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
  }

  dataset_flags <- combine_dataset_test_flags(
    flag_tbl = dataset_flags,
    pass_cols = pass_cols
  ) |>
    dplyr::mutate(.has_dataset_summary = TRUE)

  log_dataset_flag_summary("run_dataset_check combined", dataset_flags$combined_pass)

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

  keep_flags <- is.na(df_complete_checked$combined_pass) | df_complete_checked$combined_pass

  df_checked <- dplyr::bind_rows(
    df_complete_checked[keep_flags, , drop = FALSE],
    df_complete_skipped,
    df_incomplete
  ) |>
    dplyr::arrange(.row_id) |>
    dplyr::select(-.row_id, -combined_pass, -.has_dataset_summary) |>
    tibble::as_tibble()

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
  df_species_year <- df_full |>
    dplyr::filter(.data[[year_col]] == y, .data[[spec_col]] == s)

  if (nrow(df_species_year) <= 1) {
    return(df_species_year)
  }

  tryCatch(
    {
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

      if (!is.list(thinned_results) || length(thinned_results) == 0) {
        stop("spThin::thin returned no thinning candidates.")
      }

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

      if (all(is.na(candidate_sizes))) {
        stop("spThin::thin did not return any data.frame candidates.")
      }

      best_idx <- which.max(candidate_sizes)
      if (length(best_idx) != 1 || is.na(best_idx) || is.na(candidate_sizes[[best_idx]])) {
        stop("Failed to select a valid best thinning candidate.")
      }

      if (candidate_sizes[[best_idx]] <= 0) {
        stop("Best thinning candidate is empty.")
      }

      thinned_df <- thinned_results[[best_idx]] |>
        tibble::as_tibble()

      required_spthin_cols <- c(spthin_lat_col, spthin_long_col)
      missing_spthin_cols <- setdiff(required_spthin_cols, names(thinned_df))
      if (length(missing_spthin_cols) > 0) {
        stop(glue::glue(
          "Best thinning candidate is missing required columns: {paste(missing_spthin_cols, collapse = ', ')}"
        ))
      }

      thinned_df[[spec_col]] <- s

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
          "[{y}] spThin removed {round(deletion_ratio * 100, 2)}% of deduplicated unique-coordinate rows for {s} (exceeds warning threshold {round(max_deletion_ratio * 100, 2)}%). Keeping thinned result for this group."
        )
      } else {
        log_info(
          "[{y}] spThin removed {round(deletion_ratio * 100, 2)}% of deduplicated unique-coordinate rows for {s}; remaining unique-coordinate rows: {nrow(thinned_df_joined)}"
        )
      }
      thinned_df_joined
    },
    error = function(e) {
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
  log_info("Start: spatial thinning (spThin)...")
  assert_required_columns(
    df_clean,
    required_cols = c(year_col, species_col, lon, lat),
    context = "run_spatial_thinning"
  )

  if (nrow(df_clean) == 0) {
    log_info("run_spatial_thinning skipped: input is empty")
    return(tibble::as_tibble(df_clean))
  }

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

  if (nrow(df_thin) == 0) {
    log_info("No data remaining after deduplication")
    return(tibble::as_tibble(df_thin))
  }

  threshold <- get_thin_threshold(df_thin, quantile_prob = quantile_prob)

  species_counts <- df_thin |>
    dplyr::count(.data[[species_col]], name = "record_count") |>
    dplyr::filter(record_count >= threshold)

  if (nrow(species_counts) == 0) {
    log_info("No species meet threshold, returning deduplicated unique-coordinate data as-is")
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
    log_info("Skipped {nrow(skipped_data)} deduplicated unique-coordinate rows from {n_skipped_sp} low-record species")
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

  if (length(chunk_results) != nrow(task_queue)) {
    stop(glue::glue(
      "run_spatial_thinning returned {length(chunk_results)} task results for {nrow(task_queue)} input tasks."
    ))
  }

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

  thinned_data <- tryCatch(
    dplyr::bind_rows(chunk_results),
    error = function(e) {
      stop(glue::glue(
        "run_spatial_thinning failed while combining spThin task results: {e$message}"
      ))
    }
  )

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

  # 合并稀疏化后的唯一坐标点数据与被跳过的低频物种唯一坐标点数据
  result <- dplyr::bind_rows(
    thinned_data,
    skipped_data
  )

  if (nrow(result) == 0) {
    stop("run_spatial_thinning produced 0 rows after combining thinned and skipped data.")
  }

  # 释放中间变量占用的内存
  rm(df_thin, chunk_results, thinned_data, skipped_data)
  gc()
  result
}

# =================================================================================================
# 主流程：按年份聚合处理 GBIF_download 目录下的全球 parquet 数据
# =================================================================================================
#
# 整个流程分为以下步骤：
# 1. 定义常量：输入目录、输出目录、IUCN 数据目录
# 2. 获取输入目录中所有的 parquet 文件，并按年份分组
# 3. 加载 IUCN 物种范围（仅一次，所有年份共用）
# 4. 对每个年份聚合同年六个大洲文件，统一读取、处理、输出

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
seas_ref_preloaded <- load_seas_reference(scale = SEA_REF_SCALE)

# 按年份组织输入文件
year_groups <- build_year_file_groups(parquet_files)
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

  # 执行清洗步骤 2: IUCN 范围检查
  # df_clean <- run_iucn_check(
  #   df = df_clean,
  #   iucn_ranges = iucn_ranges,
  #   lon = LON,
  #   lat = LAT,
  #   species_col = SPECIES_COL
  # )

  # 执行清洗步骤 3: 数据集属性检查
  df_clean <- run_dataset_check(
    df = df_clean,
    lon = LON,
    lat = LAT,
    dataset_col = DATASET_COL,
    test_dataset = TEST_DATASET,
    min_dataset_records = DATASET_CHECK_MIN_RECORDS,
    warn_threshold = MAX_DELETION_RATIO
  )

  # 执行清洗步骤 4: spThin 空间稀疏化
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
