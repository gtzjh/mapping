required_env_vars <- c(
  "STEP4_INPUT_DIR",
  "STEP4_OUTPUT_DIR",
  "STEP4_CANDIDATE_SPECIES_FILE",
  "STEP4_REGION_SHAPEFILE",
  "STEP4_LOG_FILE",
  "STEP4_MIN_YEAR",
  "STEP4_MAX_YEAR"
)

missing_env_vars <- required_env_vars[Sys.getenv(required_env_vars, unset = "") == ""]
if (length(missing_env_vars) > 0) {
  stop(sprintf(
    "Missing required environment variables: %s",
    paste(missing_env_vars, collapse = ", ")
  ))
}

suppressPackageStartupMessages({
  library(CoordinateCleaner)
  library(arrow)
  library(dplyr)
  library(tibble)
  library(stringr)
  library(purrr)
  library(glue)
  library(DBI)
  library(duckdb)
})

source("datapreparation/step4_clean.R")

test_defaults <- list(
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

assert_true <- function(value, label) {
  if (!isTRUE(value)) {
    stop(sprintf("Assertion failed: %s", label))
  }
}

assert_error_matches <- function(expr, pattern, label) {
  error <- tryCatch(
    {
      force(expr)
      NULL
    },
    error = function(err) err
  )

  assert_true(inherits(error, "error"), paste(label, "errors"))
  assert_true(
    grepl(pattern, conditionMessage(error), fixed = TRUE),
    paste(label, "message contains", pattern)
  )
  invisible(error)
}

config <- build_step4_config(test_defaults)
assert_true(
  normalizePath(config$log_file, mustWork = FALSE) == normalizePath(Sys.getenv("STEP4_LOG_FILE"), mustWork = FALSE),
  "config log_file equals STEP4_LOG_FILE override"
)
assert_true(
  startsWith(
    normalizePath(config$log_file, mustWork = FALSE),
    normalizePath(config$output_dir, mustWork = FALSE)
  ),
  "config log_file is inside STEP4_OUTPUT_DIR"
)

synthetic_missing_year_files <- file.path(
  "synthetic-input",
  paste0(
    rep(config$expected_continents, times = 2),
    "_",
    rep(c(2016L, 2018L), each = length(config$expected_continents)),
    ".parquet"
  )
)
assert_error_matches(
  build_year_file_groups(
    parquet_files = synthetic_missing_year_files,
    expected_continents = config$expected_continents,
    min_year = 2016L,
    max_year = 2018L,
    input_file_regex = config$input_file_regex
  ),
  "Missing requested yearly global inputs detected: 2017",
  "missing requested year"
)

output_paths <- main(config)

expected_years <- seq.int(config$min_year, config$max_year)
for (year in expected_years) {
  output_file <- file.path(config$output_dir, paste0(config$output_file_prefix, "_", year, ".parquet"))
  assert_true(file.exists(output_file), sprintf("output file exists for %s", year))

  output_data <- arrow::read_parquet(output_file)
  assert_true(nrow(output_data) > 0, sprintf("output file is non-empty for %s", year))
  assert_true(
    identical(names(output_data), names(STEP4_DATA_SCHEMA)),
    sprintf("output columns exactly match STEP4_DATA_SCHEMA for %s", year)
  )
  assert_true(
    !any(is.na(output_data[[config$id_column]])),
    sprintf("id has no missing values for %s", year)
  )
  assert_true(
    "lifeform" %in% names(output_data),
    sprintf("output has lifeform column for %s", year)
  )
  assert_true(
    !any(is.na(output_data$lifeform)),
    sprintf("lifeform has no missing values for %s", year)
  )
  assert_true(
    all(output_data$lifeform %in% c("herb", "shrub", "tree")),
    sprintf("lifeform values are valid for %s", year)
  )
}

assert_true(
  identical(unname(output_paths), file.path(config$output_dir, paste0(config$output_file_prefix, "_", expected_years, ".parquet"))),
  "main returns expected output paths invisibly"
)
