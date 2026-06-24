# =============================================================================
# 用途
#   集中构建 Step4 清洗流程配置，并为后续 Step5 合并逻辑提供共享字段约定。
#
# 核心流程
#   1. 定义 Step4/Step5 共用的输出 schema 与固定列名参数。
#   2. 从 defaults 接收生产默认值，并用 STEP4_* 环境变量覆盖路径和年份。
#   3. 校验年份上下限为四位整数，且 MIN_YEAR 不大于 MAX_YEAR。
#
# 参考文档
#   datapreparation/step4_clean.R；datapreparation/step5_format.py。
#
# 输入
#   defaults 列表提供 Step4 默认路径、年份和 CoordinateCleaner 参数。
#
# 输出
#   build_step4_config() 返回标准化配置列表，不直接读写数据文件。
#
# 可配置参数
#   STEP4_INPUT_DIR、STEP4_OUTPUT_DIR、STEP4_CANDIDATE_SPECIES_FILE、
#   STEP4_REGION_SHAPEFILE、STEP4_LOG_FILE、STEP4_MIN_YEAR、STEP4_MAX_YEAR。
#
# 重要说明
#   "NA" 可能是 Namibia 国家代码；本模块只传递配置，不处理国家代码缺失值。
# =============================================================================


# Step4/Step5 输出列与 DuckDB SQL 类型；顺序需与旧 step5 schema 保持一致。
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
  scientificName = "STRING",
  year = "SMALLINT",
  id = "STRING"
)

# 固定 Step5 字段约定；后续模块通过 build_step4_config() 读取。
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
