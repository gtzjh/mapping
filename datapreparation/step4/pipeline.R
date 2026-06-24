# =============================================================================
# 用途
#   编排合并后的 Step4 年度清洗流程，生成最终 Step4/Step5 合并 schema。
#
# 核心流程
#   1. 配置日志和输出目录，读取候选 speciesKey。
#   2. 从输入目录按年份收集完整六大洲 parquet 文件。
#   3. 逐年执行物种过滤、基础预处理、坐标清洗、dataset-level 检查和最终格式化。
#   4. 已存在且符合最终 schema 的年度输出会跳过；旧 Step4 中间 schema 会重跑。
#
# 参考文档
#   datapreparation/step4_clean.R；datapreparation/step4/config.R；
#   datapreparation/step4/format.R。
#
# 输入
#   sync/step3_download_aws/[continent]_[year].parquet；
#   sync/step1_3_combine_species/candidate_species.parquet；
#   sync/GISData/regions/ISO3166A2_4326.shp。
#
# 输出
#   sync/step4_clean/global_[year].parquet，列名和顺序等于 config$data_schema。
#
# 可配置参数
#   由 build_step4_config() 生成的 config 显式传入，不依赖 sibling 文件局部变量。
#
# 重要说明
#   "NA" 是 Namibia 国家代码；本流程不把字符串 "NA" 当缺失值。
# =============================================================================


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
  schema_input_cols <- setdiff(names(config$data_schema), c(config$id_column, "specieskey"))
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


process_step4_year <- function(year, year_files, candidate_species_keys, config) {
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

  output_paths <- mapply(
    FUN = process_step4_year,
    year = as.integer(names(year_groups)),
    year_files = year_groups,
    MoreArgs = list(
      candidate_species_keys = candidate_species_keys,
      config = config
    ),
    SIMPLIFY = TRUE,
    USE.NAMES = FALSE
  )

  log_info("Finished Step4 merged pipeline: {length(output_paths)} yearly outputs")
  invisible(output_paths)
}
