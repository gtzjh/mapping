with_env <- function(values, code) {
  names <- names(values)
  old_values <- Sys.getenv(names, unset = NA_character_)

  on.exit({
    for (i in seq_along(names)) {
      if (is.na(old_values[[i]])) {
        Sys.unsetenv(names[[i]])
      } else {
        do.call(Sys.setenv, structure(list(old_values[[i]]), names = names[[i]]))
      }
    }
  }, add = TRUE)

  for (name in names) {
    value <- values[[name]]
    if (is.na(value)) {
      Sys.unsetenv(name)
    } else {
      do.call(Sys.setenv, structure(list(as.character(value)), names = name))
    }
  }

  force(code)
}

assert_identical <- function(actual, expected, label) {
  if (!identical(actual, expected)) {
    stop(sprintf("%s mismatch: expected %s, got %s", label, expected, actual))
  }
}

source("datapreparation/step4_clean.R")

tmp_log_dir <- tempfile("step4-log-check-")
tmp_log_file <- file.path(tmp_log_dir, "step4.log")
old_require_namespace <- if (exists("requireNamespace", envir = .GlobalEnv, inherits = FALSE)) {
  get("requireNamespace", envir = .GlobalEnv, inherits = FALSE)
} else {
  NULL
}
assign(
  "requireNamespace",
  function(package, ..., quietly = FALSE) {
    if (identical(package, "logger")) {
      return(FALSE)
    }
    base::requireNamespace(package, ..., quietly = quietly)
  },
  envir = .GlobalEnv
)
on.exit({
  if (is.null(old_require_namespace)) {
    rm("requireNamespace", envir = .GlobalEnv)
  } else {
    assign("requireNamespace", old_require_namespace, envir = .GlobalEnv)
  }
}, add = TRUE)

configure_step4_logging(tmp_log_file)
log_step4_message("info", "fallback info message")
log_step4_message("warn", "fallback warn message")
if (!file.exists(tmp_log_file)) {
  stop("configure_step4_logging() should create a fallback log file when logger is unavailable")
}
tmp_log_text <- paste(readLines(tmp_log_file, warn = FALSE), collapse = "\n")
if (!grepl("fallback info message", tmp_log_text, fixed = TRUE)) {
  stop("fallback log file should contain info messages")
}
if (!grepl("fallback warn message", tmp_log_text, fixed = TRUE)) {
  stop("fallback log file should contain warn messages")
}

check_output_body <- paste(deparse(body(check_output_file)), collapse = "\n")
if (grepl("read_parquet", check_output_body, fixed = TRUE)) {
  stop("check_output_file() must inspect parquet metadata/lazily without read_parquet()")
}

defaults <- list(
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

config <- with_env(
  c(STEP4_MIN_YEAR = NA_character_, STEP4_MAX_YEAR = NA_character_),
  build_step4_config(defaults)
)

empty_cleaned <- data.frame(
  specieskey = integer(),
  countryCode = character(),
  decimalLatitude = numeric(),
  decimalLongitude = numeric(),
  coordinateUncertaintyInMeters = numeric(),
  datasetKey = character(),
  phylum = character(),
  class = character(),
  order = character(),
  family = character(),
  genus = character(),
  species = character(),
  lifeform = character(),
  scientificName = character(),
  year = integer(),
  id = character()
)

validate_module_input_columns(
  df = empty_cleaned[, setdiff(names(config$data_schema), config$id_column)],
  required_cols = setdiff(names(config$data_schema), config$id_column),
  context = "empty cleaned format input",
  allow_empty = TRUE
)

empty_error <- tryCatch(
  validate_module_input_columns(
    df = empty_cleaned[, setdiff(names(config$data_schema), config$id_column)],
    required_cols = setdiff(names(config$data_schema), config$id_column),
    context = "empty raw input"
  ),
  error = function(err) err
)
if (!inherits(empty_error, "error")) {
  stop("validate_module_input_columns() should reject empty data by default")
}

tmp_dir <- tempfile("step4-output-check-")
dir.create(tmp_dir)
on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

old_schema_path <- file.path(tmp_dir, "old-schema.parquet")
old_schema_data <- data.frame(
  specieskey = 123L,
  countryCode = "US",
  decimalLatitude = 42.1,
  decimalLongitude = -71.2,
  coordinateUncertaintyInMeters = NA_real_,
  datasetKey = "dataset-a",
  phylum = "Tracheophyta",
  class = "Magnoliopsida",
  order = "Rosales",
  family = "Rosaceae",
  genus = "Rosa",
  species = "Rosa test",
  scientificName = "Rosa test",
  year = 2020L,
  month = 6L,
  day = 12L
)
arrow::write_parquet(old_schema_data, old_schema_path)

old_status <- check_output_file(old_schema_path, expected_schema = config$data_schema)
assert_identical(old_status, "reprocess", "old schema status")
if (file.exists(old_schema_path)) {
  stop("check_output_file() should remove old-schema parquet files")
}

wrong_type_path <- file.path(tmp_dir, "wrong-type.parquet")
wrong_type_data <- data.frame(
  specieskey = 123.5,
  countryCode = "NA",
  decimalLatitude = 42.1,
  decimalLongitude = -71.2,
  coordinateUncertaintyInMeters = NA_real_,
  datasetKey = "dataset-a",
  phylum = "Tracheophyta",
  class = "Magnoliopsida",
  order = "Rosales",
  family = "Rosaceae",
  genus = "Rosa",
  species = "Rosa test",
  lifeform = "tree",
  scientificName = "Rosa test",
  year = "2020",
  id = "stable-id"
)
arrow::write_parquet(wrong_type_data, wrong_type_path)

wrong_type_status <- check_output_file(wrong_type_path, expected_schema = config$data_schema)
assert_identical(wrong_type_status, "reprocess", "wrong type schema status")
if (file.exists(wrong_type_path)) {
  stop("check_output_file() should remove wrong-type parquet files")
}

final_schema_path <- file.path(tmp_dir, "final-schema.parquet")
final_schema_data <- data.frame(
  specieskey = 123L,
  countryCode = "NA",
  decimalLatitude = 42.1,
  decimalLongitude = -71.2,
  coordinateUncertaintyInMeters = NA_real_,
  datasetKey = "dataset-a",
  phylum = "Tracheophyta",
  class = "Magnoliopsida",
  order = "Rosales",
  family = "Rosaceae",
  genus = "Rosa",
  species = "Rosa test",
  lifeform = "tree",
  scientificName = "Rosa test",
  year = 2020L,
  id = "stable-id"
)
arrow::write_parquet(final_schema_data, final_schema_path)

final_status <- check_output_file(final_schema_path, expected_schema = config$data_schema)
assert_identical(final_status, "skip", "final schema status")
if (!file.exists(final_schema_path)) {
  stop("check_output_file() should keep final-schema parquet files")
}

roundtrip <- arrow::read_parquet(final_schema_path)
assert_identical(roundtrip$countryCode[[1]], "NA", "countryCode")
