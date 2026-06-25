assert_true <- function(value, label) {
  if (!isTRUE(value)) {
    stop(sprintf("Assertion failed: %s", label))
  }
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
    grepl(pattern, conditionMessage(error), ignore.case = TRUE),
    paste(label, "message matches", pattern)
  )
  invisible(error)
}


write_region_geojson <- function(path, include_region_code = TRUE) {
  code_property <- if (include_region_code) '"ISO_A2_EH": "%s"' else '"NAME": "%s"'

  namibia_feature <- sprintf(
    paste0(
      '{"type":"Feature","properties":{', code_property, '},',
      '"geometry":{"type":"Polygon","coordinates":[[[10,-30],[25,-30],[25,-15],[10,-15],[10,-30]]]}}'
    ),
    "NA"
  )
  us_feature <- sprintf(
    paste0(
      '{"type":"Feature","properties":{', code_property, '},',
      '"geometry":{"type":"Polygon","coordinates":[[[-125,25],[-65,25],[-65,50],[-125,50],[-125,25]]]}}'
    ),
    "US"
  )

  writeLines(
    paste0(
      '{"type":"FeatureCollection","features":[',
      namibia_feature,
      ",",
      us_feature,
      "]}",
      collapse = ""
    ),
    path
  )
}


source("datapreparation/step4_clean.R")
source("datapreparation/step4/format.R")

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

tmp_dir <- tempfile("step4-format-")
dir.create(tmp_dir)
on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

region_file <- file.path(tmp_dir, "regions.geojson")
write_region_geojson(region_file)

config <- build_step4_config(defaults)
config$region_shapefile <- region_file

bad_config <- config
bad_config$data_schema[["year"]] <- "VARCHAR); DROP TABLE x; --"
assert_error_matches(
  build_step4_cast_expressions(bad_config),
  "unsupported|invalid DuckDB type",
  "bad DuckDB schema type"
)

existing_output <- file.path(tmp_dir, "existing-output.parquet")
replacement_tmp <- file.path(tmp_dir, "replacement-output.tmp.parquet")
writeLines("old-good-output", existing_output)
writeLines("new-temp-output", replacement_tmp)

rename_calls <- list()
file.rename <- function(from, to) {
  rename_calls[[length(rename_calls) + 1L]] <<- c(from = from, to = to)
  if (identical(from, existing_output)) {
    return(base::file.rename(from, to))
  }
  if (identical(from, replacement_tmp) && identical(to, existing_output)) {
    return(FALSE)
  }
  base::file.rename(from, to)
}

replace_error <- tryCatch(
  rename_step4_file_atomically(replacement_tmp, existing_output),
  error = function(err) err
)
rm(file.rename)

assert_true(inherits(replace_error, "error"), "failed final rename errors")
assert_true(
  grepl("Failed to rename temporary output to final path", conditionMessage(replace_error), fixed = TRUE),
  "failed final rename error names final path"
)
assert_identical(readLines(existing_output), "old-good-output", "existing output restored after failed replace")
assert_true(file.exists(replacement_tmp), "temporary replacement remains for cleanup after failed replace")
assert_true(length(rename_calls) >= 3L, "safe replace attempts backup, final rename, and restore")

df <- data.frame(
  specieskey = c(1L, 2L, 3L, 4L),
  countryCode = c("NA", "ZA", "NA", "US"),
  decimalLatitude = c(-22, -22, 0, 40),
  decimalLongitude = c(17, 17, 0, -100),
  coordinateUncertaintyInMeters = c(5, 5, 5, 5),
  datasetKey = c("dataset-a", "dataset-b", "dataset-c", "dataset-d"),
  phylum = rep("Tracheophyta", 4),
  class = rep("Magnoliopsida", 4),
  order = c("Asterales", "Asterales", "Asterales", "Rosales"),
  family = c("Asteraceae", "Asteraceae", "Asteraceae", "Rosaceae"),
  genus = c("Welwitschia", "Mismatch", "Outside", "Rosa"),
  species = c("Welwitschia mirabilis", "Mismatch test", "Outside test", "Rosa test"),
  lifeform = c("tree", "herb", "shrub", "tree"),
  scientificName = c("Welwitschia mirabilis", "Mismatch test", "Outside test", "Rosa test"),
  year = c(2020L, 2020L, 2020L, 2021L),
  month = c(1L, 2L, 3L, 4L)
)

output_file_1 <- file.path(tmp_dir, "formatted-1.parquet")
output_file_2 <- file.path(tmp_dir, "formatted-2.parquet")

returned_path_1 <- format_cleaned_year_data(df, output_file_1, config)
returned_path_2 <- format_cleaned_year_data(df, output_file_2, config)

assert_identical(returned_path_1, output_file_1, "first returned output path")
assert_identical(returned_path_2, output_file_2, "second returned output path")
assert_true(file.exists(output_file_1), "first output file exists")
assert_true(file.exists(output_file_2), "second output file exists")

out_1 <- arrow::read_parquet(output_file_1)
out_2 <- arrow::read_parquet(output_file_2)

assert_identical(names(out_1), names(config$data_schema), "output columns")
assert_true(!("month" %in% names(out_1)), "extra input column is dropped")
assert_identical(out_1$countryCode, c("NA", "US"), "kept country codes")
assert_true(!any(is.na(out_1$id)), "ids are not missing")
assert_identical(out_1$id, out_2$id, "ids are stable across repeated runs")
assert_true(
  all(grepl("^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", out_1$id)),
  "ids match UUID-like md5 text pattern"
)

bad_region_file <- file.path(tmp_dir, "regions-missing-code.geojson")
write_region_geojson(bad_region_file, include_region_code = FALSE)
bad_config <- config
bad_config$region_shapefile <- bad_region_file

region_error <- tryCatch(
  format_cleaned_year_data(df, file.path(tmp_dir, "bad-region.parquet"), bad_config),
  error = function(err) err
)

assert_true(inherits(region_error, "error"), "region file missing ISO_A2_EH errors")
assert_true(
  grepl("ISO_A2_EH", conditionMessage(region_error), fixed = TRUE),
  "region file missing field error names ISO_A2_EH"
)
