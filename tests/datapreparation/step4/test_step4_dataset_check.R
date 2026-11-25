make_constant_axis_dataset <- function() {
  return(data.frame(
    decimalLongitude = seq.int(1L, 11L),
    decimalLatitude = rep(10.0, 11L),
    datasetKey = rep("constant_latitude_dataset", 11L),
    species = rep("Test species", 11L),
    coordinateUncertaintyInMeters = rep(NA_real_, 11L),
    year = rep(2022L, 11L),
    stringsAsFactors = FALSE
  ))
}

make_normal_dataset <- function() {
  return(data.frame(
    decimalLongitude = c(
      1.1,
      2.2,
      3.3,
      4.4,
      5.5,
      6.6,
      7.7,
      8.8,
      9.9,
      10.1,
      11.2
    ),
    decimalLatitude = c(
      1.2,
      2.4,
      3.6,
      4.8,
      5.1,
      6.3,
      7.5,
      8.7,
      9.1,
      10.3,
      11.5
    ),
    datasetKey = rep("normal_dataset", 11L),
    species = rep("Test species", 11L),
    coordinateUncertaintyInMeters = rep(NA_real_, 11L),
    year = rep(2022L, 11L),
    stringsAsFactors = FALSE
  ))
}

assert_cd_round_summary_schema <- function(run_cd_round_by_dataset) {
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
      stop(
        sprintf(
          "run_cd_round_by_dataset errored: %s",
          conditionMessage(err)
        ),
        call. = FALSE
      )
    }
  )

  expected_names <- c("dataset", "summary")
  if (!identical(names(output), expected_names)) {
    stop(
      sprintf(
        "cd_round summaries should expose only %s; got %s",
        toString(expected_names),
        toString(names(output))
      ),
      call. = FALSE
    )
  }

  if (
    !identical(
      sort(output$dataset),
      c("constant_latitude_dataset", "normal_dataset")
    )
  ) {
    stop(
      "cd_round summaries should include both datasetKey groups",
      call. = FALSE
    )
  }
  return(invisible(NULL))
}

assert_cd_round_keeps_errors <- function(run_dataset_check) {
  input <- make_constant_axis_dataset()
  output <- tryCatch(
    suppressWarnings(
      run_dataset_check(
        df = input,
        lon = "decimalLongitude",
        lat = "decimalLatitude",
        dataset_col = "datasetKey",
        min_dataset_records = 10.0,
        min_unique_coords = 4.0,
        warn_threshold = 1.0
      )
    ),
    error = function(err) {
      stop(
        sprintf("run_dataset_check errored: %s", conditionMessage(err)),
        call. = FALSE
      )
    }
  )

  if (nrow(output) != nrow(input)) {
    stop(
      sprintf(
        paste(
          "run_dataset_check should preserve undetermined cd_round groups;",
          "expected %d rows, got %d"
        ),
        nrow(input),
        nrow(output)
      ),
      call. = FALSE
    )
  }
  return(invisible(NULL))
}

withr::with_envvar(c(TZ = "UTC"), {
  source(file.path("datapreparation", "step4_clean.R"))
  assert_cd_round_summary_schema(run_cd_round_by_dataset)
  assert_cd_round_keeps_errors(run_dataset_check)
})
