# =============================================================================
# 用途
#   Step4+Step5 合并后的公开入口：清洗 GBIF 年度全球坐标并输出最终格式。
#
# 核心流程
#   1. 从 sync/step3_download_aws 读取各大洲年度 parquet，并按候选 speciesKey 过滤。
#   2. 执行坐标预处理、CoordinateCleaner 坐标检查和 dataset-level 异常检查。
#   3. 通过 speciesKey 众数折叠拼接 lifeform（herb/shrub/tree）列。
#   4. 使用区域边界完成国家/地区一致性过滤，生成稳定 id 和最终 schema。
#
# 参考文档
#   datapreparation/step4/logging.R；datapreparation/step4/inputs.R；
#   datapreparation/step4/format.R；CoordinateCleaner 与 DuckDB spatial 文档。
#
# 输入
#   sync/step3_download_aws/[continent]_[year].parquet；
#   sync/step1_3_combine_species/candidate_species.parquet（含 speciesKey + lifeform）；
#   sync/GISData/regions/ISO3166A2_4326.shp。
#
# 输出
#   sync/step4_clean/global_<year>.parquet，列名和顺序等于 STEP4_DATA_SCHEMA。
#
# 可配置参数
#   DEFAULTS 提供生产默认值；STEP4_* 环境变量可覆盖输入/输出/候选物种/区域文件/日志/年份。
#
# 重要说明
#   "NA" 是 Namibia 国家代码，不能当作缺失值；已有旧 Step4 中间 schema 输出会自动重跑。
#   lifeform 同一 speciesKey 出现多值时取众数，同频则按字母序取第一个。
# =============================================================================


suppressPackageStartupMessages({
  library(CoordinateCleaner)
  library(arrow)
  library(dplyr)
  library(tibble)
  library(stringr)
  library(purrr)
  library(glue)
  if (requireNamespace("logger", quietly = TRUE)) {
    library(logger)
  }
  if (requireNamespace("checkmate", quietly = TRUE)) {
    library(checkmate)
  }
  library(DBI)
  library(duckdb)
})


DEFAULTS <- list(
  input_dir = "sync/step3_download_aws",
  output_dir = "sync/step4_clean",
  candidate_species_file = "sync/step1_3_combine_species/candidate_species.parquet",
  region_shapefile = "sync/GISData/regions/ISO3166A2_4326.shp",
  log_file = "sync/step4_clean/step4_clean.log",
  min_year = 2016L,
  max_year = 2025L,
  expected_continents = c("africa", "asia", "europe", "north_america", "oceania", "south_america"),
  input_file_regex = "^(.+)_([0-9]{4})\\.parquet$",
  output_file_prefix = "global",
  max_deletion_ratio = 0.5,
  max_uncertainty = 10,
  lon = "decimalLongitude",
  lat = "decimalLatitude",
  species_col = "species",
  dataset_col = "datasetKey",
  uncertainty_col = "coordinateUncertaintyInMeters",
  year_col = "year",
  dataset_check_min_records = 10,
  dataset_check_min_unique_coords = 4,
  aohi_taxa = c("Aves", "Insecta", "Mammalia", "Plantae"),
  aohi_buffer = 10000,
  centroids_buffer = 1000,
  centroids_test = "both",
  gbif_buffer = 1000,
  institutions_buffer = 100,
  institutions_geod = FALSE,
  institutions_verify_mltpl = 10,
  zero_buffer = 0.5
)


source("datapreparation/step4/logging.R")
source("datapreparation/step4/inputs.R")
source("datapreparation/step4/coordinate_checks.R")
source("datapreparation/step4/dataset_checks.R")
source("datapreparation/step4/format.R")


# Step4 输出列与 DuckDB SQL 类型；顺序需与旧 Step5 格式化 schema 语义保持一致。
STEP4_DATA_SCHEMA <- c(
  specieskey = "INTEGER",
  countryCode = "STRING",
  decimalLatitude = "DOUBLE",
  decimalLongitude = "DOUBLE",
  coordinateUncertaintyInMeters = "DOUBLE",
  datasetKey = "STRING",
  phylum = "STRING",
  class = "STRING",
  order = "STRING",
  family = "STRING",
  genus = "STRING",
  species = "STRING",
  lifeform = "STRING",
  scientificName = "STRING",
  year = "SMALLINT",
  id = "STRING"
)

# 固定旧 Step5 格式化字段约定；后续模块通过 build_step4_config() 读取。
STEP4_ID_COLUMN <- "id"
STEP4_ID_HASH_FUNCTION <- "md5"
STEP4_COUNTRY_CODE_COLUMN <- "countryCode"
STEP4_REGION_COUNTRY_CODE_FIELD <- "ISO_A2_EH"
STEP4_ROW_ID_COLUMN <- "_step5_region_filter_row_id"
STEP4_ROW_HASH_COLUMN <- "_step5_row_hash"
STEP4_DUCKDB_SPATIAL_EXTENSION <- "spatial"


get_env_value <- function(name, default) {
  value <- Sys.getenv(name, unset = NA_character_)
  if (is.na(value) || identical(value, "")) {
    return(default)
  }
  value
}


get_env_integer <- function(name, default) {
  value <- get_env_value(name, default)
  coerce_integer_value(value, name)
}


coerce_integer_value <- function(value, name) {

  if (length(value) != 1 || is.na(value)) {
    stop(sprintf("%s must be a single integer value.", name))
  }

  if (is.integer(value)) {
    return(value)
  }

  if (is.numeric(value)) {
    if (!is.finite(value) || value != as.integer(value)) {
      stop(sprintf("%s must be an integer value.", name))
    }
    return(as.integer(value))
  }

  text_value <- trimws(as.character(value))
  if (!grepl("^[0-9]+$", text_value)) {
    stop(sprintf("%s must be an integer value.", name))
  }

  as.integer(text_value)
}


validate_year_range <- function(min_year, max_year) {
  min_year <- coerce_integer_value(min_year, "MIN_YEAR")
  max_year <- coerce_integer_value(max_year, "MAX_YEAR")

  if (min_year < 1000L || min_year > 9999L) {
    stop(sprintf("MIN_YEAR (%s) must be a four-digit integer.", min_year))
  }

  if (max_year < 1000L || max_year > 9999L) {
    stop(sprintf("MAX_YEAR (%s) must be a four-digit integer.", max_year))
  }

  if (min_year > max_year) {
    stop(sprintf("MIN_YEAR (%s) cannot be greater than MAX_YEAR (%s).", min_year, max_year))
  }

  list(min_year = min_year, max_year = max_year)
}


build_step4_config <- function(defaults) {
  min_year <- get_env_integer("STEP4_MIN_YEAR", defaults$min_year)
  max_year <- get_env_integer("STEP4_MAX_YEAR", defaults$max_year)
  year_range <- validate_year_range(min_year, max_year)

  list(
    input_dir = get_env_value("STEP4_INPUT_DIR", defaults$input_dir),
    output_dir = get_env_value("STEP4_OUTPUT_DIR", defaults$output_dir),
    candidate_species_file = get_env_value(
      "STEP4_CANDIDATE_SPECIES_FILE",
      defaults$candidate_species_file
    ),
    region_shapefile = get_env_value("STEP4_REGION_SHAPEFILE", defaults$region_shapefile),
    log_file = get_env_value("STEP4_LOG_FILE", defaults$log_file),
    min_year = year_range$min_year,
    max_year = year_range$max_year,
    expected_continents = defaults$expected_continents,
    input_file_regex = defaults$input_file_regex,
    output_file_prefix = defaults$output_file_prefix,
    max_deletion_ratio = defaults$max_deletion_ratio,
    max_uncertainty = defaults$max_uncertainty,
    lon = defaults$lon,
    lat = defaults$lat,
    species_col = defaults$species_col,
    dataset_col = defaults$dataset_col,
    uncertainty_col = defaults$uncertainty_col,
    year_col = defaults$year_col,
    dataset_check_min_records = defaults$dataset_check_min_records,
    dataset_check_min_unique_coords = defaults$dataset_check_min_unique_coords,
    aohi_taxa = defaults$aohi_taxa,
    aohi_buffer = defaults$aohi_buffer,
    centroids_buffer = defaults$centroids_buffer,
    centroids_test = defaults$centroids_test,
    gbif_buffer = defaults$gbif_buffer,
    institutions_buffer = defaults$institutions_buffer,
    institutions_geod = defaults$institutions_geod,
    institutions_verify_mltpl = defaults$institutions_verify_mltpl,
    zero_buffer = defaults$zero_buffer,
    data_schema = STEP4_DATA_SCHEMA,
    id_column = STEP4_ID_COLUMN,
    id_hash_function = STEP4_ID_HASH_FUNCTION,
    country_code_column = STEP4_COUNTRY_CODE_COLUMN,
    region_country_code_field = STEP4_REGION_COUNTRY_CODE_FIELD,
    row_id_column = STEP4_ROW_ID_COLUMN,
    row_hash_column = STEP4_ROW_HASH_COLUMN,
    duckdb_spatial_extension = STEP4_DUCKDB_SPATIAL_EXTENSION
  )
}


load_candidate_lifeform_lookup <- function(candidate_file) {
  log_info("Load candidate lifeform lookup: {candidate_file}")
  raw <- arrow::read_parquet(
    candidate_file,
    col_select = c("speciesKey", "lifeform")
  ) |>
    dplyr::filter(!is.na(.data$speciesKey), !is.na(.data$lifeform)) |>
    dplyr::mutate(speciesKey = as.integer(.data$speciesKey))

  lookup <- raw |>
    dplyr::count(.data$speciesKey, .data$lifeform, name = "n") |>
    dplyr::arrange(.data$speciesKey, dplyr::desc(.data$n), .data$lifeform) |>
    dplyr::group_by(.data$speciesKey) |>
    dplyr::slice(1L) |>
    dplyr::ungroup() |>
    dplyr::select(.data$speciesKey, .data$lifeform)

  log_info("Loaded lifeform for {nrow(lookup)} species keys")
  lookup
}


filter_by_species_key <- function(df, candidate_keys) {
  species_col <- if ("specieskey" %in% names(df)) "specieskey" else "speciesKey"
  if (!species_col %in% names(df)) {
    stop("Input dataframe must contain 'specieskey' or 'speciesKey' column.")
  }

  n_in <- nrow(df)
  df_filtered <- df |>
    dplyr::filter(as.integer(.data[[species_col]]) %in% candidate_keys)
  log_filter_step("filter_by_species_key", n_in, nrow(df_filtered))
  df_filtered
}


prepare_input <- function(
  df,
  lon,
  lat,
  uncertainty_col,
  species_col,
  max_uncertainty_m
) {
  log_info("Start: preprocess input")

  n_in <- nrow(df)
  prepared <- df |>
    dplyr::filter(
      !is.na(.data[[lon]]), !is.na(.data[[lat]]),
      !is.na(.data[[species_col]]), .data[[species_col]] != "",
      is.na(.data[[uncertainty_col]]) | .data[[uncertainty_col]] <= max_uncertainty_m
    )
  log_filter_step("prepare_input", n_in, nrow(prepared))

  result <- CoordinateCleaner::cc_val(
    x = prepared,
    lon = lon,
    lat = lat,
    value = "clean",
    verbose = FALSE
  ) |>
    tibble::as_tibble()

  log_filter_step("cc_val", nrow(prepared), nrow(result))

  result
}


build_step4_output_path <- function(year, config) {
  file.path(
    config$output_dir,
    paste0(config$output_file_prefix, "_", year, ".parquet")
  )
}


validate_step4_year_input <- function(df, year, config) {
  if (!("specieskey" %in% names(df)) && !("speciesKey" %in% names(df))) {
    stop(glue::glue("[{year}] Input columns must include 'specieskey' or 'speciesKey'."))
  }

  species_key_col <- if ("specieskey" %in% names(df)) "specieskey" else "speciesKey"
  schema_input_cols <- setdiff(names(config$data_schema), c(config$id_column, "specieskey", "lifeform"))
  required_cols <- unique(c(
    species_key_col,
    schema_input_cols,
    config$lon,
    config$lat,
    config$species_col,
    config$dataset_col,
    config$uncertainty_col,
    config$year_col
  ))

  validate_module_input_columns(
    df = df,
    required_cols = required_cols,
    context = glue::glue("{year} raw Step4 input")
  )
}


normalize_step4_species_key_column <- function(df) {
  if (!("specieskey" %in% names(df)) && "speciesKey" %in% names(df)) {
    df <- dplyr::rename(df, specieskey = .data$speciesKey)
  }
  df
}


process_step4_year <- function(year, year_files, candidate_species_keys, lifeform_lookup, config) {
  year <- as.integer(year)
  out_path <- build_step4_output_path(year, config)

  output_status <- check_output_file(out_path, config$data_schema)
  if (identical(output_status, "skip")) {
    return(out_path)
  }

  log_info("[{year}] Start Step4 processing")
  year_data <- load_year_data(year, year_files)
  validate_step4_year_input(year_data, year, config)
  year_data <- normalize_step4_species_key_column(year_data)

  filtered <- filter_by_species_key(year_data, candidate_species_keys)
  prepared <- prepare_input(
    df = filtered,
    lon = config$lon,
    lat = config$lat,
    uncertainty_col = config$uncertainty_col,
    species_col = config$species_col,
    max_uncertainty_m = config$max_uncertainty
  )
  coordinate_cleaned <- run_coordinate_cleaning_pipeline(
    df = prepared,
    lon = config$lon,
    lat = config$lat,
    species_col = config$species_col,
    aohi_taxa = config$aohi_taxa,
    aohi_buffer = config$aohi_buffer,
    gbif_buffer = config$gbif_buffer,
    institutions_buffer = config$institutions_buffer,
    institutions_geod = config$institutions_geod,
    institutions_verify_mltpl = config$institutions_verify_mltpl,
    zero_buffer = config$zero_buffer,
    centroids_buffer = config$centroids_buffer,
    centroids_test = config$centroids_test
  )
  cleaned <- run_dataset_check(
    df = coordinate_cleaned,
    lon = config$lon,
    lat = config$lat,
    dataset_col = config$dataset_col,
    min_dataset_records = config$dataset_check_min_records,
    min_unique_coords = config$dataset_check_min_unique_coords,
    warn_threshold = config$max_deletion_ratio
  )

  cleaned <- cleaned |>
    dplyr::mutate(specieskey = as.integer(specieskey)) |>
    dplyr::left_join(
      lifeform_lookup,
      by = c("specieskey" = "speciesKey")
    )

  validate_module_input_columns(
    df = cleaned,
    required_cols = setdiff(names(config$data_schema), config$id_column),
    context = glue::glue("{year} cleaned Step4 format input"),
    allow_empty = TRUE
  )

  format_cleaned_year_data(cleaned, out_path, config)
  log_info("[{year}] Finished Step4 output: {out_path}")
  out_path
}


main <- function(config) {
  configure_step4_logging(config$log_file)
  dir.create(config$output_dir, showWarnings = FALSE, recursive = TRUE)

  log_info("Start Step4 merged pipeline: {config$min_year}-{config$max_year}")

  parquet_files <- list.files(
    path = config$input_dir,
    pattern = "\\.parquet$",
    full.names = TRUE
  )
  if (length(parquet_files) == 0) {
    stop(glue::glue("No parquet files found in input directory: {config$input_dir}"))
  }

  year_groups <- build_year_file_groups(
    parquet_files = parquet_files,
    expected_continents = config$expected_continents,
    min_year = config$min_year,
    max_year = config$max_year,
    input_file_regex = config$input_file_regex
  )
  candidate_species_keys <- load_candidate_species_keys(config$candidate_species_file)
  lifeform_lookup <- load_candidate_lifeform_lookup(config$candidate_species_file)

  output_paths <- mapply(
    FUN = process_step4_year,
    year = as.integer(names(year_groups)),
    year_files = year_groups,
    MoreArgs = list(
      candidate_species_keys = candidate_species_keys,
      lifeform_lookup = lifeform_lookup,
      config = config
    ),
    SIMPLIFY = TRUE,
    USE.NAMES = FALSE
  )

  log_info("Finished Step4 merged pipeline: {length(output_paths)} yearly outputs")
  invisible(output_paths)
}


# 命令行 Rscript 运行（顶层框架）或交互式会话 source() 时执行整条流水线；
# 非交互式 source()（如 Rscript 批处理测试）仅加载函数定义，不触发 main()。
if (sys.nframe() == 0L || interactive()) {
  config <- build_step4_config(DEFAULTS)
  main(config)
}
