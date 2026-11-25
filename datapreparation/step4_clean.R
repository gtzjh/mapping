# =============================================================================
# 用途
#   Step4+Step5 合并后的公开入口：清洗 GBIF 年度全球坐标并输出最终格式。
#
# 核心流程
#   1. 读取候选物种表，统一各大洲年度 parquet 的物种键并筛选候选记录。
#   2. 执行坐标预处理、CoordinateCleaner 坐标检查和 dataset-level 异常检查。
#   3. 按物种键拼接候选表中最常见的 lifeform（herb/shrub/tree）。
#   4. 使用区域边界完成国家/地区一致性过滤，生成稳定 id 和最终 schema。
#
# 参考文档
#   datapreparation/step4/logging.R；datapreparation/step4/inputs.R；
#   datapreparation/step4/format.R；CoordinateCleaner 与 DuckDB spatial 文档。
#
# 输入
#   sync/step3_download_aws/[continent]_[year].parquet；
#   sync/step1_3_combine_species/candidate_species.parquet；
#   候选物种表含物种键和 lifeform。
#   sync/GISData/regions/ISO3166A2_4326.shp。
#
# 输出
#   sync/step4_clean/global_<year>.parquet，列名和顺序由 config$data_schema 指定。
#
# 可配置参数
#   DEFAULTS 提供生产默认值；STEP4_* 环境变量可覆盖输入/输出/候选物种/区域文件/日志/年份。
#   STEP4_MIN_YEAR / STEP4_MAX_YEAR 默认分别为 2016 / 2025，未设置或为空时使用默认值。
#
# 重要说明
#   "NA" 是 Namibia 国家代码，不能当作缺失值；已有旧 Step4 中间 schema 输出会自动重跑。
#   同一物种键对应多个 lifeform 时取众数，同频按字母序取第一个。
#   依赖 renv 中的 logger，运行期间将 INFO/WARN 写到控制台和日志文件。
# =============================================================================

DEFAULTS <- list(
  input_dir = file.path("sync", "step3_download_aws"),
  output_dir = file.path("sync", "step4_clean"),
  candidate_species_file = file.path(
    "sync",
    "step1_3_combine_species",
    "candidate_species.parquet"
  ),
  region_shapefile = file.path(
    "sync",
    "GISData",
    "regions",
    "ISO3166A2_4326.shp"
  ),
  log_file = file.path("sync", "step4_clean", "step4_clean.log"),
  # 填写年度 parquet 文件名所用的起始和结束年份，含两端。
  min_year = 2016L,
  max_year = 2025L,
  expected_continents = c(
    "africa",
    "asia",
    "europe",
    "north_america",
    "oceania",
    "south_america"
  ),
  input_file_regex = "^(.+)_([0-9]{4})[.]parquet$",
  output_file_prefix = "global",
  max_deletion_ratio = 0.5,
  max_uncertainty = 10.0,
  lon = "decimalLongitude",
  lat = "decimalLatitude",
  species_col = "species",
  dataset_col = "datasetKey",
  uncertainty_col = "coordinateUncertaintyInMeters",
  year_col = "year",
  dataset_check_min_records = 10.0,
  dataset_check_min_unique_coords = 4.0,
  aohi_taxa = c("Aves", "Insecta", "Mammalia", "Plantae"),
  aohi_buffer = 10000.0,
  centroids_buffer = 1000.0,
  centroids_test = "both",
  gbif_buffer = 1000.0,
  institutions_buffer = 100.0,
  institutions_geod = FALSE,
  institutions_verify_mltpl = 10.0,
  zero_buffer = 0.5,
  data_schema = c(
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
  ),
  id_column = "id",
  id_hash_function = "md5",
  country_code_column = "countryCode",
  region_country_code_field = "ISO_A2_EH",
  row_id_column = "_step5_region_filter_row_id",
  row_hash_column = "_step5_row_hash",
  duckdb_spatial_extension = "spatial"
)


source(file.path("datapreparation", "step4", "logging.R"))
source(file.path("datapreparation", "step4", "inputs.R"))
source(file.path("datapreparation", "step4", "coordinate_checks.R"))
source(file.path("datapreparation", "step4", "dataset_checks.R"))
source(file.path("datapreparation", "step4", "format.R"))


get_env_value <- function(name, default) {
  value <- Sys.getenv(name, unset = NA_character_)
  if (is.na(value) || identical(value, "")) {
    return(default)
  }
  return(value)
}


build_step4_config <- function() {
  return(utils::modifyList(
    DEFAULTS,
    list(
      input_dir = get_env_value("STEP4_INPUT_DIR", DEFAULTS$input_dir),
      output_dir = get_env_value("STEP4_OUTPUT_DIR", DEFAULTS$output_dir),
      candidate_species_file = get_env_value(
        "STEP4_CANDIDATE_SPECIES_FILE",
        DEFAULTS$candidate_species_file
      ),
      region_shapefile = get_env_value(
        "STEP4_REGION_SHAPEFILE",
        DEFAULTS$region_shapefile
      ),
      log_file = get_env_value("STEP4_LOG_FILE", DEFAULTS$log_file),
      min_year = as.integer(get_env_value("STEP4_MIN_YEAR", DEFAULTS$min_year)),
      max_year = as.integer(get_env_value("STEP4_MAX_YEAR", DEFAULTS$max_year))
    )
  ))
}


filter_by_species_key <- function(df, candidate_keys) {
  .data <- rlang::.data
  n_in <- nrow(df)
  df_filtered <- dplyr::filter(df, .data$specieskey %in% candidate_keys)
  log_filter_step <- get("log_filter_step", mode = "function")
  log_filter_step("filter_by_species_key", n_in, nrow(df_filtered))
  return(df_filtered)
}


prepare_input <- function(
  df,
  lon,
  lat,
  uncertainty_col,
  species_col,
  max_uncertainty_m
) {
  logger::log_info("Start: preprocess input")

  .data <- rlang::.data
  n_in <- nrow(df)
  prepared <- df |>
    dplyr::filter(
      !is.na(.data[[lon]]),
      !is.na(.data[[lat]]),
      !is.na(.data[[species_col]]),
      nzchar(.data[[species_col]], keepNA = TRUE),
      is.na(.data[[uncertainty_col]]) |
        .data[[uncertainty_col]] <= max_uncertainty_m
    )
  log_filter_step <- get("log_filter_step", mode = "function")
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

  return(result)
}


build_step4_output_path <- function(year, config) {
  return(file.path(
    config$output_dir,
    glue::glue("{config$output_file_prefix}_{year}.parquet")
  ))
}


validate_step4_year_input <- function(df, year, config) {
  schema_input_cols <- setdiff(
    names(config$data_schema),
    c(config$id_column, "specieskey", "lifeform")
  )
  required_cols <- unique(c(
    "specieskey",
    schema_input_cols,
    config$lon,
    config$lat,
    config$species_col,
    config$dataset_col,
    config$uncertainty_col,
    config$year_col
  ))

  validate_module_input_columns <- get(
    "validate_module_input_columns",
    mode = "function"
  )
  return(validate_module_input_columns(
    df = df,
    required_cols = required_cols,
    context = glue::glue("{year} raw Step4 input")
  ))
}


normalize_step4_species_key <- function(df) {
  if (!("specieskey" %in% names(df)) && "speciesKey" %in% names(df)) {
    df <- dplyr::rename(df, specieskey = dplyr::all_of("speciesKey"))
  }
  return(dplyr::mutate(
    df,
    dplyr::across(dplyr::any_of("specieskey"), as.integer)
  ))
}


process_step4_year <- function(
  year,
  year_files,
  candidate_species_keys,
  lifeform_lookup,
  config
) {
  out_path <- build_step4_output_path(year, config)

  check_output_file <- get("check_output_file", mode = "function")
  output_status <- check_output_file(out_path, config$data_schema)
  if (identical(output_status, "skip")) {
    return(out_path)
  }

  logger::log_info("[{year}] Start Step4 processing")
  load_year_data <- get("load_year_data", mode = "function")
  year_data <- load_year_data(year, year_files)
  year_data <- normalize_step4_species_key(year_data)
  validate_step4_year_input(year_data, year, config)

  filtered <- filter_by_species_key(year_data, candidate_species_keys)
  prepared <- prepare_input(
    df = filtered,
    lon = config$lon,
    lat = config$lat,
    uncertainty_col = config$uncertainty_col,
    species_col = config$species_col,
    max_uncertainty_m = config$max_uncertainty
  )
  run_coordinate_checks <- get("run_coordinate_checks", mode = "function")
  coordinate_cleaned <- run_coordinate_checks(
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
  run_dataset_check <- get("run_dataset_check", mode = "function")
  cleaned <- run_dataset_check(
    df = coordinate_cleaned,
    lon = config$lon,
    lat = config$lat,
    dataset_col = config$dataset_col,
    min_dataset_records = config$dataset_check_min_records,
    min_unique_coords = config$dataset_check_min_unique_coords,
    warn_threshold = config$max_deletion_ratio
  )

  cleaned <- dplyr::left_join(
    cleaned,
    lifeform_lookup,
    by = c(specieskey = "speciesKey")
  )

  validate_module_input_columns <- get(
    "validate_module_input_columns",
    mode = "function"
  )
  validate_module_input_columns(
    df = cleaned,
    required_cols = setdiff(names(config$data_schema), config$id_column),
    context = glue::glue("{year} cleaned Step4 format input"),
    allow_empty = TRUE
  )

  format_cleaned_year_data <- get("format_cleaned_year_data", mode = "function")
  format_cleaned_year_data(cleaned, out_path, config)
  logger::log_info("[{year}] Finished Step4 output: {out_path}")
  return(out_path)
}


main <- function(config) {
  configure_step4_logging <- get("configure_step4_logging", mode = "function")
  previous_appender <- configure_step4_logging(config$log_file)
  on.exit(logger::log_appender(previous_appender), add = TRUE)
  dir.create(config$output_dir, showWarnings = FALSE, recursive = TRUE)

  logger::log_info(
    "Start Step4 merged pipeline: {config$min_year}-{config$max_year}"
  )

  parquet_files <- list.files(
    path = config$input_dir,
    pattern = "\\.parquet$",
    full.names = TRUE
  )
  if (length(parquet_files) == 0.0) {
    stop(
      glue::glue(
        "No parquet files found in input directory: {config$input_dir}"
      ),
      call. = FALSE
    )
  }

  build_year_file_groups <- get("build_year_file_groups", mode = "function")
  year_groups <- build_year_file_groups(
    parquet_files = parquet_files,
    expected_continents = config$expected_continents,
    min_year = config$min_year,
    max_year = config$max_year,
    input_file_regex = config$input_file_regex
  )
  load_candidate_species <- get("load_candidate_species", mode = "function")
  candidates <- load_candidate_species(config$candidate_species_file)

  output_paths <- purrr::map2_chr(
    as.integer(names(year_groups)),
    year_groups,
    process_step4_year,
    candidate_species_keys = candidates$keys,
    lifeform_lookup = candidates$lifeform_lookup,
    config = config
  )

  logger::log_info(
    "Finished Step4 merged pipeline: {length(output_paths)} yearly outputs"
  )
  return(invisible(output_paths))
}


# 命令行 Rscript 运行（顶层框架）或交互式会话 source() 时执行整条流水线；
# 非交互式 source()（如 Rscript 批处理测试）仅加载函数定义，不触发 main()。
if (sys.nframe() == 0L || interactive()) {
  config <- build_step4_config()
  main(config)
}
