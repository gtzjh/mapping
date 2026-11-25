required_env_vars <- c(
  "STEP4_INPUT_DIR",
  "STEP4_OUTPUT_DIR",
  "STEP4_CANDIDATE_SPECIES_FILE",
  "STEP4_REGION_SHAPEFILE",
  "STEP4_LOG_FILE",
  "STEP4_MIN_YEAR",
  "STEP4_MAX_YEAR"
)

missing_env_vars <- required_env_vars[
  !nzchar(Sys.getenv(required_env_vars, unset = ""))
]
if (length(missing_env_vars) > 0L) {
  stop(
    sprintf(
      "Missing required environment variables: %s",
      toString(missing_env_vars)
    ),
    call. = FALSE
  )
}

source(file.path("datapreparation", "step4_clean.R"))

assert_true <- function(value, label) {
  if (!isTRUE(value)) {
    stop(sprintf("Assertion failed: %s", label), call. = FALSE)
  }
  return(invisible(NULL))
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
  return(invisible(error))
}

config <- build_step4_config()
assert_true(
  normalizePath(config$log_file, mustWork = FALSE) ==
    normalizePath(Sys.getenv("STEP4_LOG_FILE"), mustWork = FALSE),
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
    rep(config$expected_continents, times = 2L),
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

check_main_logging <- function(config, run_main, assert_failure) {
  current_appender <- function(lines) {
    return(invisible(lines))
  }
  original_appender <- logger::log_appender(current_appender)
  on.exit(logger::log_appender(original_appender), add = TRUE)
  result <- withVisible(run_main(config))
  assert_true(!result$visible, "main returns invisibly")
  assert_true(
    identical(logger::log_appender(), current_appender),
    "main restores appender after success"
  )

  tmp_dir <- tempfile("step4-startup-error-")
  dir.create(tmp_dir)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)
  bad_config <- config
  bad_config$log_file <- file.path(tmp_dir, "error.log")
  bad_config$candidate_species_file <- file.path(
    tmp_dir,
    "bad-candidates.parquet"
  )
  writeLines("Invalid Parquet", bad_config$candidate_species_file)
  assert_failure(
    run_main(bad_config),
    "Parquet",
    "corrupt candidate table errors even with existing yearly outputs"
  )
  assert_true(
    identical(logger::log_appender(), current_appender),
    "main restores appender after error"
  )
  return(result$value)
}

output_paths <- check_main_logging(config, main, assert_error_matches)

expected_years <- seq.int(config$min_year, config$max_year)
for (year in expected_years) {
  output_file <- file.path(
    config$output_dir,
    paste0(config$output_file_prefix, "_", year, ".parquet")
  )
  assert_true(
    file.exists(output_file),
    sprintf("output file exists for %s", year)
  )

  output_data <- arrow::read_parquet(output_file)
  assert_true(
    nrow(output_data) > 0L,
    sprintf("output file is non-empty for %s", year)
  )
  assert_true(
    identical(names(output_data), names(config$data_schema)),
    sprintf("output columns exactly match the Step4 schema for %s", year)
  )
  assert_true(
    !anyNA(output_data[[config$id_column]]),
    sprintf("id has no missing values for %s", year)
  )
  assert_true(
    "lifeform" %in% names(output_data),
    sprintf("output has lifeform column for %s", year)
  )
  assert_true(
    !anyNA(output_data$lifeform),
    sprintf("lifeform has no missing values for %s", year)
  )
  assert_true(
    all(output_data$lifeform %in% c("herb", "shrub", "tree")),
    sprintf("lifeform values are valid for %s", year)
  )
}

assert_true(
  identical(
    unname(output_paths),
    file.path(
      config$output_dir,
      paste0(config$output_file_prefix, "_", expected_years, ".parquet")
    )
  ),
  "main returns expected output paths invisibly"
)
