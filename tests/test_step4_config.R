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
    stop(sprintf(
      "%s mismatch: expected %s, got %s",
      label,
      paste(expected, collapse = ", "),
      paste(actual, collapse = ", ")
    ))
  }
}

source("datapreparation/step4_clean.R")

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

overrides <- c(
  STEP4_INPUT_DIR = "tmp/input",
  STEP4_OUTPUT_DIR = "tmp/output",
  STEP4_CANDIDATE_SPECIES_FILE = "tmp/candidate_species.parquet",
  STEP4_REGION_SHAPEFILE = "tmp/regions.shp",
  STEP4_LOG_FILE = "tmp/step4.log",
  STEP4_MIN_YEAR = "2018",
  STEP4_MAX_YEAR = "2020"
)

config <- with_env(overrides, build_step4_config(defaults))

assert_identical(config$input_dir, "tmp/input", "input_dir")
assert_identical(config$output_dir, "tmp/output", "output_dir")
assert_identical(config$candidate_species_file, "tmp/candidate_species.parquet", "candidate_species_file")
assert_identical(config$region_shapefile, "tmp/regions.shp", "region_shapefile")
assert_identical(config$log_file, "tmp/step4.log", "log_file")
assert_identical(config$min_year, 2018L, "min_year")
assert_identical(config$max_year, 2020L, "max_year")

assert_identical(config$data_schema[["id"]], "STRING", "data_schema id type")
assert_identical(names(config$data_schema)[[1]], "specieskey", "data_schema first column")
assert_identical(names(config$data_schema)[[length(config$data_schema)]], "id", "data_schema last column")

bad_defaults <- defaults
bad_defaults$min_year <- 2025L
bad_defaults$max_year <- 2020L

error <- tryCatch(
  with_env(c(STEP4_MIN_YEAR = NA_character_, STEP4_MAX_YEAR = NA_character_), build_step4_config(bad_defaults)),
  error = function(err) err
)

if (!inherits(error, "error")) {
  stop("build_step4_config() should error when min_year is greater than max_year")
}

if (!grepl("MIN_YEAR", conditionMessage(error), fixed = TRUE)) {
  stop(sprintf("Expected MIN_YEAR in error message, got: %s", conditionMessage(error)))
}

assert_identical(config$data_schema[["lifeform"]], "STRING", "data_schema lifeform type")
schema_names <- names(config$data_schema)
assert_identical(
  schema_names[which(schema_names == "lifeform")],
  "lifeform",
  "lifeform present in schema"
)
assert_identical(
  which(schema_names == "lifeform") == which(schema_names == "species") + 1L,
  TRUE,
  "lifeform immediately follows species"
)
