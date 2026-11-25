assert_identical <- function(actual, expected, label) {
  if (!identical(actual, expected)) {
    stop(
      sprintf("%s mismatch: expected %s, got %s", label, expected, actual),
      call. = FALSE
    )
  }
  return(invisible(NULL))
}

source(file.path("datapreparation", "step4_clean.R"))

check_step4_logging <- function(configure_logging, log_filter) {
  tmp_log_dir <- tempfile("step4-log-check-")
  log_file <- file.path(tmp_log_dir, "step4.log")
  on.exit(unlink(tmp_log_dir, recursive = TRUE), add = TRUE)

  current_appender <- function(lines) {
    return(invisible(lines))
  }
  original_appender <- logger::log_appender(current_appender)
  on.exit(logger::log_appender(original_appender), add = TRUE)
  original_threshold <- logger::log_threshold(logger::INFO)
  on.exit(logger::log_threshold(original_threshold), add = TRUE)

  assert_identical(
    configure_logging(log_file),
    current_appender,
    "configure_step4_logging returns the previous appender"
  )

  console_log <- utils::capture.output(
    {
      logger::log_debug("hidden debug message")
      log_filter("no rows", 0L, 0L, warn_threshold = 0.5)
      log_filter("at threshold", 10L, 5L, warn_threshold = 0.5)
      warn_result <- withVisible(
        log_filter("above threshold", 20001L, 10000L, warn_threshold = 0.5)
      )
    },
    type = "message"
  )
  log_lines <- readLines(log_file)
  assert_identical(console_log, log_lines, "tee console")

  expected_messages <- c(
    "[no rows] In 0 | Out 0 | Removed 0 (0%)",
    "[at threshold] In 10 | Out 5 | Removed 5 (50%)",
    "[above threshold] In 20001 | Out 10000 | Removed 10001 (50%)",
    "[above threshold] Removal ratio 50% exceeds warning threshold 50%"
  )
  assert_identical(
    length(log_lines),
    length(expected_messages),
    "log entry count"
  )
  assert_identical(
    startsWith(log_lines, c("INFO", "INFO", "INFO", "WARN")),
    rep(TRUE, length(log_lines)),
    "log levels"
  )
  assert_identical(
    endsWith(log_lines, expected_messages),
    rep(TRUE, length(log_lines)),
    "log messages"
  )
  warn_template <- paste0(
    "[{step_name}] Removal ratio {pct_removed}% ",
    "exceeds warning threshold {round(100 * warn_threshold, 2)}%"
  )
  assert_identical(warn_result$visible, FALSE, "WARN return visibility")
  assert_identical(
    warn_result$value$default$params,
    list(warn_template),
    "WARN raw logger parameters"
  )
  assert_identical(
    warn_result$value$default$message,
    glue::as_glue(expected_messages[[4L]]),
    "WARN formatted logger message"
  )
  return(invisible(NULL))
}

check_step4_logging(configure_step4_logging, log_filter_step)

check_output_body <- toString(deparse(body(check_output_file)))
if (grepl("read_parquet", check_output_body, fixed = TRUE)) {
  stop(
    "check_output_file() must inspect parquet metadata ",
    "without read_parquet()",
    call. = FALSE
  )
}

config <- withr::with_envvar(
  c(STEP4_MIN_YEAR = NA_character_, STEP4_MAX_YEAR = NA_character_),
  build_step4_config()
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
  id = character(),
  stringsAsFactors = FALSE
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
  stop(
    "validate_module_input_columns() should reject empty data by default",
    call. = FALSE
  )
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
  day = 12L,
  stringsAsFactors = FALSE
)
arrow::write_parquet(old_schema_data, old_schema_path)

old_status <- check_output_file(
  old_schema_path,
  expected_schema = config$data_schema
)
assert_identical(old_status, "reprocess", "old schema status")
if (file.exists(old_schema_path)) {
  stop(
    "check_output_file() should remove old-schema parquet files",
    call. = FALSE
  )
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
  id = "stable-id",
  stringsAsFactors = FALSE
)
arrow::write_parquet(wrong_type_data, wrong_type_path)

wrong_type_status <- check_output_file(
  wrong_type_path,
  expected_schema = config$data_schema
)
assert_identical(wrong_type_status, "reprocess", "wrong type schema status")
if (file.exists(wrong_type_path)) {
  stop(
    "check_output_file() should remove wrong-type parquet files",
    call. = FALSE
  )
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
  id = "stable-id",
  stringsAsFactors = FALSE
)
arrow::write_parquet(final_schema_data, final_schema_path)

final_status <- check_output_file(
  final_schema_path,
  expected_schema = config$data_schema
)
assert_identical(final_status, "skip", "final schema status")
if (!file.exists(final_schema_path)) {
  stop(
    "check_output_file() should keep final-schema parquet files",
    call. = FALSE
  )
}

roundtrip <- arrow::read_parquet(final_schema_path)
assert_identical(roundtrip$countryCode[[1L]], "NA", "countryCode")
