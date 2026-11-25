assert_identical <- function(actual, expected, label) {
  if (!identical(actual, expected)) {
    stop(
      sprintf(
        "%s mismatch: expected %s, got %s",
        label,
        toString(expected),
        toString(actual)
      ),
      call. = FALSE
    )
  }
  return(invisible(NULL))
}

source(file.path("datapreparation", "step4_clean.R"))

overrides <- c(
  STEP4_INPUT_DIR = file.path("tmp", "input"),
  STEP4_OUTPUT_DIR = file.path("tmp", "output"),
  STEP4_CANDIDATE_SPECIES_FILE = file.path("tmp", "candidate_species.parquet"),
  STEP4_REGION_SHAPEFILE = file.path("tmp", "regions.shp"),
  STEP4_LOG_FILE = file.path("tmp", "step4.log"),
  STEP4_MIN_YEAR = "2018",
  STEP4_MAX_YEAR = "2020"
)

config <- withr::with_envvar(overrides, build_step4_config())

assert_identical(config$input_dir, file.path("tmp", "input"), "input_dir")
assert_identical(config$output_dir, file.path("tmp", "output"), "output_dir")
assert_identical(
  config$candidate_species_file,
  file.path("tmp", "candidate_species.parquet"),
  "candidate_species_file"
)
assert_identical(
  config$region_shapefile,
  file.path("tmp", "regions.shp"),
  "region_shapefile"
)
assert_identical(config$log_file, file.path("tmp", "step4.log"), "log_file")
assert_identical(config$min_year, 2018L, "min_year")
assert_identical(config$max_year, 2020L, "max_year")

assert_identical(config$data_schema[["id"]], "STRING", "data_schema id type")
assert_identical(
  names(config$data_schema)[[1L]],
  "specieskey",
  "data_schema first column"
)
assert_identical(
  names(config$data_schema)[[length(config$data_schema)]],
  "id",
  "data_schema last column"
)

# 测试环境变量未设置或为空时回退到 DEFAULTS 默认值
default_year_config <- withr::with_envvar(
  c(STEP4_MIN_YEAR = NA_character_, STEP4_MAX_YEAR = ""),
  build_step4_config()
)
assert_identical(
  default_year_config$min_year,
  DEFAULTS$min_year,
  "min_year fallback"
)
assert_identical(
  default_year_config$max_year,
  DEFAULTS$max_year,
  "max_year fallback"
)

assert_identical(
  config$data_schema[["lifeform"]],
  "STRING",
  "data_schema lifeform type"
)
schema_names <- names(config$data_schema)
assert_identical(
  which(schema_names == "lifeform") == which(schema_names == "species") + 1L,
  TRUE,
  "lifeform immediately follows species"
)
