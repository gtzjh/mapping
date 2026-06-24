load_step4_definitions <- function() {
  Sys.setenv(TZ = "UTC")

  suppressPackageStartupMessages(
    suppressWarnings({
      library(CoordinateCleaner)
      library(dplyr)
      library(tibble)
      library(glue)
    })
  )

  source("datapreparation/step4/config.R")
  source("datapreparation/step4/logging.R")
  source("datapreparation/step4/dataset_checks.R")
}

make_constant_axis_dataset <- function() {
  data.frame(
    decimalLongitude = seq(1, 11),
    decimalLatitude = rep(10, 11),
    datasetKey = rep("constant_latitude_dataset", 11),
    species = rep("Test species", 11),
    coordinateUncertaintyInMeters = rep(NA_real_, 11),
    year = rep(2022L, 11)
  )
}

make_normal_dataset <- function() {
  data.frame(
    decimalLongitude = c(1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8, 9.9, 10.1, 11.2),
    decimalLatitude = c(1.2, 2.4, 3.6, 4.8, 5.1, 6.3, 7.5, 8.7, 9.1, 10.3, 11.5),
    datasetKey = rep("normal_dataset", 11),
    species = rep("Test species", 11),
    coordinateUncertaintyInMeters = rep(NA_real_, 11),
    year = rep(2022L, 11)
  )
}

assert_cd_round_by_dataset_uses_stable_summary_schema <- function() {
  load_step4_definitions()

  input <- rbind(make_normal_dataset(), make_constant_axis_dataset())
  output <- tryCatch(
    suppressWarnings(
      run_cd_round_by_dataset(
        data = input,
        lon = "decimalLongitude",
        lat = "decimalLatitude",
        dataset_col = "datasetKey"
      )
    ),
    error = function(err) {
      stop(sprintf("run_cd_round_by_dataset errored: %s", conditionMessage(err)))
    }
  )

  expected_names <- c("dataset", "summary")
  if (!identical(names(output), expected_names)) {
    stop(sprintf(
      "cd_round summaries should expose only %s; got %s",
      paste(expected_names, collapse = ", "),
      paste(names(output), collapse = ", ")
    ))
  }

  if (!identical(sort(output$dataset), c("constant_latitude_dataset", "normal_dataset"))) {
    stop("cd_round summaries should include both datasetKey groups")
  }
}

assert_dataset_check_preserves_cd_round_error_group <- function() {
  load_step4_definitions()

  input <- make_constant_axis_dataset()
  output <- tryCatch(
    suppressWarnings(
      run_dataset_check(
        df = input,
        lon = "decimalLongitude",
        lat = "decimalLatitude",
        dataset_col = "datasetKey",
        min_dataset_records = 10,
        min_unique_coords = 4,
        warn_threshold = 1
      )
    ),
    error = function(err) {
      stop(sprintf("run_dataset_check errored: %s", conditionMessage(err)))
    }
  )

  if (nrow(output) != nrow(input)) {
    stop(sprintf(
      "run_dataset_check should preserve undetermined cd_round groups; expected %d rows, got %d",
      nrow(input),
      nrow(output)
    ))
  }
}

assert_cd_round_by_dataset_uses_stable_summary_schema()
assert_dataset_check_preserves_cd_round_error_group()
