load_step8_definitions <- function(path) {
  lines <- readLines(path, warn = FALSE)
  main_start <- grep("^run_step8_spthin\\(\\)", lines)[1]
  if (is.na(main_start)) {
    stop(sprintf("Could not find run_step8_spthin() in %s", path))
  }
  definition_lines <- lines[seq_len(main_start - 1)]
  definition_lines <- definition_lines[!grepl("^library\\(", definition_lines)]

  suppressPackageStartupMessages(
    suppressWarnings(
      eval(parse(text = definition_lines), envir = .GlobalEnv)
    )
  )
}

assert_step8_input_dir_matches_pipeline_docs <- function(path) {
  load_step8_definitions(path)

  if (!identical(INPUT_DIR, "data/GBIF_after_GEE")) {
    stop(sprintf(
      "%s INPUT_DIR should default to data/GBIF_after_GEE; got %s",
      path,
      INPUT_DIR
    ))
  }
}

assert_assign_grid_cells_uses_stable_floor_boundaries <- function(path) {
  load_step8_definitions(path)

  input <- data.frame(
    decimalLongitude = c(-10.1, -10, -0.1, 0, 9.99, 10),
    decimalLatitude = c(-20.1, -20, -0.1, 0, 9.99, 10)
  )

  output <- assign_grid_cells(
    input,
    lon_col = "decimalLongitude",
    lat_col = "decimalLatitude",
    grid_cell_size_degrees = 10
  )

  expected <- c(
    "lon_-2_lat_-3",
    "lon_-1_lat_-2",
    "lon_-1_lat_-1",
    "lon_0_lat_0",
    "lon_0_lat_0",
    "lon_1_lat_1"
  )
  if (!identical(output[[GRID_ID_COL]], expected)) {
    stop(sprintf(
      "%s assign_grid_cells should return %s; got %s",
      path,
      paste(expected, collapse = ", "),
      paste(output[[GRID_ID_COL]], collapse = ", ")
    ))
  }
}

assert_process_file_data_by_grid_uses_synthetic_species_only <- function(path) {
  load_step8_definitions(path)

  input <- data.frame(
    species = c("sp_a", "sp_b"),
    decimalLongitude = c(0, 1),
    decimalLatitude = c(0, 1),
    payload = c("first", "second"),
    stringsAsFactors = FALSE
  )

  thin_calls <- list()
  thin_runner <- function(
    data,
    species_col,
    lat_col,
    lon_col,
    thin_distance_km,
    reps,
    verbose = FALSE
  ) {
    thin_calls[[length(thin_calls) + 1L]] <<- list(
      species_col = species_col,
      synthetic_values = unique(data[[species_col]]),
      original_species = unique(data[["species"]])
    )
    data.frame(
      Longitude = data[[lon_col]],
      Latitude = data[[lat_col]]
    )
  }

  output <- process_file_data_by_grid(
    input,
    species_col = "species",
    lat_col = "decimalLatitude",
    lon_col = "decimalLongitude",
    thin_runner = thin_runner
  )

  if (!identical(length(thin_calls), 1L)) {
    stop(sprintf(
      "%s process_file_data_by_grid should call thin_runner once; got %s",
      path,
      length(thin_calls)
    ))
  }
  if (!identical(thin_calls[[1L]]$species_col, THIN_SPECIES_COL)) {
    stop(sprintf(
      "%s process_file_data_by_grid should pass %s as species_col; got %s",
      path,
      THIN_SPECIES_COL,
      thin_calls[[1L]]$species_col
    ))
  }
  if (!identical(thin_calls[[1L]]$synthetic_values, THIN_SPECIES_VALUE)) {
    stop(sprintf(
      "%s process_file_data_by_grid should pass synthetic species value %s; got %s",
      path,
      THIN_SPECIES_VALUE,
      paste(thin_calls[[1L]]$synthetic_values, collapse = ", ")
    ))
  }
  if (!identical(output$data$species, input$species)) {
    stop(sprintf(
      "%s process_file_data_by_grid should preserve the original species column in output",
      path
    ))
  }
}

assert_process_file_data_by_grid_collapses_duplicates_across_species <- function(path) {
  load_step8_definitions(path)

  input <- data.frame(
    species = c("sp_a", "sp_b", "sp_c"),
    decimalLongitude = c(0, 0, 2),
    decimalLatitude = c(0, 0, 2),
    payload = c("keep_first", "drop_second", "keep_third"),
    stringsAsFactors = FALSE
  )

  thin_runner <- function(
    data,
    species_col,
    lat_col,
    lon_col,
    thin_distance_km,
    reps,
    verbose = FALSE
  ) {
    data.frame(
      Longitude = data[[lon_col]],
      Latitude = data[[lat_col]]
    )
  }

  output <- process_file_data_by_grid(
    input,
    species_col = "species",
    lat_col = "decimalLatitude",
    lon_col = "decimalLongitude",
    thin_runner = thin_runner
  )

  expected_payload <- c("keep_first", "keep_third")
  if (!identical(output$data$payload, expected_payload)) {
    stop(sprintf(
      "%s process_file_data_by_grid should keep payload %s; got %s",
      path,
      paste(expected_payload, collapse = ", "),
      paste(output$data$payload, collapse = ", ")
    ))
  }
  if (!identical(output$deleted_rows, 1L)) {
    stop(sprintf(
      "%s process_file_data_by_grid should report 1 deleted row; got %s",
      path,
      output$deleted_rows
    ))
  }
}

assert_process_file_data_by_grid_keeps_adjacent_grids_independent <- function(path) {
  load_step8_definitions(path)

  input <- data.frame(
    species = c("sp_a", "sp_b", "sp_c", "sp_d"),
    decimalLongitude = c(0, 1, 10, 11),
    decimalLatitude = c(0, 1, 0, 1),
    payload = c("grid_a_first", "grid_a_second", "grid_b_first", "grid_b_second"),
    stringsAsFactors = FALSE
  )

  thin_runner <- function(
    data,
    species_col,
    lat_col,
    lon_col,
    thin_distance_km,
    reps,
    verbose = FALSE
  ) {
    data.frame(
      Longitude = data[[lon_col]][1],
      Latitude = data[[lat_col]][1]
    )
  }

  output <- process_file_data_by_grid(
    input,
    species_col = "species",
    lat_col = "decimalLatitude",
    lon_col = "decimalLongitude",
    thin_runner = thin_runner
  )

  expected_payload <- c("grid_a_first", "grid_b_first")
  if (!identical(output$data$payload, expected_payload)) {
    stop(sprintf(
      "%s process_file_data_by_grid should keep one record per adjacent grid; got %s",
      path,
      paste(output$data$payload, collapse = ", ")
    ))
  }
}

assert_process_file_data_by_grid_restores_original_row_order <- function(path) {
  load_step8_definitions(path)

  input <- data.frame(
    species = c("sp_a", "sp_b", "sp_c", "sp_d"),
    decimalLongitude = c(10, -10, 11, -9),
    decimalLatitude = c(0, 0, 1, 1),
    payload = c("row_1", "row_2", "row_3", "row_4"),
    stringsAsFactors = FALSE
  )

  thin_runner <- function(
    data,
    species_col,
    lat_col,
    lon_col,
    thin_distance_km,
    reps,
    verbose = FALSE
  ) {
    data.frame(
      Longitude = data[[lon_col]][2],
      Latitude = data[[lat_col]][2]
    )
  }

  output <- process_file_data_by_grid(
    input,
    species_col = "species",
    lat_col = "decimalLatitude",
    lon_col = "decimalLongitude",
    thin_runner = thin_runner
  )

  expected_payload <- c("row_3", "row_4")
  if (!identical(output$data$payload, expected_payload)) {
    stop(sprintf(
      "%s process_file_data_by_grid should restore original row order as %s; got %s",
      path,
      paste(expected_payload, collapse = ", "),
      paste(output$data$payload, collapse = ", ")
    ))
  }
  reserved_columns <- c(INTERNAL_ROW_ID_COL, GRID_ID_COL, THIN_SPECIES_COL)
  if (any(reserved_columns %in% names(output$data))) {
    stop(sprintf(
      "%s process_file_data_by_grid should remove reserved columns; found %s",
      path,
      paste(intersect(reserved_columns, names(output$data)), collapse = ", ")
    ))
  }
}

assert_process_file_data_by_grid_handles_zero_row_input <- function(path) {
  load_step8_definitions(path)

  input <- data.frame(
    species = character(),
    decimalLongitude = numeric(),
    decimalLatitude = numeric(),
    payload = character(),
    stringsAsFactors = FALSE
  )

  output <- process_file_data_by_grid(
    input,
    species_col = "species",
    lat_col = "decimalLatitude",
    lon_col = "decimalLongitude"
  )

  if (!identical(nrow(output$data), 0L)) {
    stop(sprintf(
      "%s process_file_data_by_grid should return 0 output rows for empty input; got %s",
      path,
      nrow(output$data)
    ))
  }
  if (!identical(output$deleted_rows, 0L)) {
    stop(sprintf(
      "%s process_file_data_by_grid should report 0 deleted rows for empty input; got %s",
      path,
      output$deleted_rows
    ))
  }
  if (!identical(output$grid_count, 0L)) {
    stop(sprintf(
      "%s process_file_data_by_grid should report 0 grids for empty input; got %s",
      path,
      output$grid_count
    ))
  }
  if (!identical(names(output$data), names(input))) {
    stop(sprintf(
      "%s process_file_data_by_grid should preserve original columns for empty input; got %s",
      path,
      paste(names(output$data), collapse = ", ")
    ))
  }
  reserved_columns <- c(INTERNAL_ROW_ID_COL, GRID_ID_COL, THIN_SPECIES_COL)
  if (any(reserved_columns %in% names(output$data))) {
    stop(sprintf(
      "%s process_file_data_by_grid should remove reserved columns for empty input; found %s",
      path,
      paste(intersect(reserved_columns, names(output$data)), collapse = ", ")
    ))
  }
}

path <- "datapreparation/step8_spThin.R"
assert_step8_input_dir_matches_pipeline_docs(path)
assert_assign_grid_cells_uses_stable_floor_boundaries(path)
assert_process_file_data_by_grid_uses_synthetic_species_only(path)
assert_process_file_data_by_grid_collapses_duplicates_across_species(path)
assert_process_file_data_by_grid_keeps_adjacent_grids_independent(path)
assert_process_file_data_by_grid_restores_original_row_order(path)
assert_process_file_data_by_grid_handles_zero_row_input(path)
