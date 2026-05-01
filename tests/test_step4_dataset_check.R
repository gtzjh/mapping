load_step4_definitions <- function(path) {
  Sys.setenv(TZ = "UTC")

  lines <- readLines(path, warn = FALSE)
  main_start <- grep('^log_info\\("Start GBIF cleaning"\\)', lines)[1]
  if (is.na(main_start)) {
    stop(sprintf("Could not find main workflow start in %s", path))
  }

  suppressPackageStartupMessages(
    suppressWarnings(
      eval(parse(text = lines[seq_len(main_start - 1)]), envir = .GlobalEnv)
    )
  )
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

assert_dataset_check_preserves_cd_round_error_group <- function(path) {
  load_step4_definitions(path)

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
      stop(sprintf("%s run_dataset_check errored: %s", path, conditionMessage(err)))
    }
  )

  if (nrow(output) != nrow(input)) {
    stop(sprintf(
      "%s should preserve undetermined cd_round groups; expected %d rows, got %d",
      path,
      nrow(input),
      nrow(output)
    ))
  }
}

paths <- c(
  "datapreparation/step4_clean.R",
  "datapreparation_v2/step4_clean_v2.R"
)

invisible(lapply(paths, assert_dataset_check_preserves_cd_round_error_group))
