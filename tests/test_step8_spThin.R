load_step8_definitions <- function(path) {
  lines <- readLines(path, warn = FALSE)
  main_start <- grep("^run_step8_spthin\\(\\)", lines)[1]
  if (is.na(main_start)) {
    stop(sprintf("Could not find run_step8_spthin() in %s", path))
  }

  suppressPackageStartupMessages(
    suppressWarnings(
      eval(parse(text = lines[seq_len(main_start - 1)]), envir = .GlobalEnv)
    )
  )
}

assert_top_species_selection_uses_file_level_top_one_percent <- function(path) {
  load_step8_definitions(path)

  input <- data.frame(
    species = rep(sprintf("Species_%03d", seq_len(200)), times = seq_len(200)),
    decimalLongitude = 1,
    decimalLatitude = 1,
    stringsAsFactors = FALSE
  )
  input$species <- sub("Species_0*", "Species_", input$species)

  output <- select_top_species(
    input,
    species_col = "species",
    top_fraction = 0.01
  )

  expected <- c("Species_200", "Species_199")
  if (!identical(output, expected)) {
    stop(sprintf(
      "%s select_top_species should return %s; got %s",
      path,
      paste(expected, collapse = ", "),
      paste(output, collapse = ", ")
    ))
  }
}

assert_duplicate_coordinate_collapse_keeps_first_representative <- function(path) {
  load_step8_definitions(path)

  input <- data.frame(
    .step8_row_id = seq_len(5),
    decimalLongitude = c(10, 10, 11, 12, 12),
    decimalLatitude = c(20, 20, 21, 22, 22),
    stringsAsFactors = FALSE
  )

  output <- collapse_duplicate_coordinates(
    input,
    lon_col = "decimalLongitude",
    lat_col = "decimalLatitude"
  )

  expected_representatives <- c(1L, 3L, 4L)
  expected_duplicates <- c(2L, 5L)
  if (!identical(output$representatives$.step8_row_id, expected_representatives)) {
    stop(sprintf(
      "%s collapse_duplicate_coordinates should keep representatives %s; got %s",
      path,
      paste(expected_representatives, collapse = ", "),
      paste(output$representatives$.step8_row_id, collapse = ", ")
    ))
  }

  if (!identical(output$duplicates$.step8_row_id, expected_duplicates)) {
    stop(sprintf(
      "%s collapse_duplicate_coordinates should report duplicates %s; got %s",
      path,
      paste(expected_duplicates, collapse = ", "),
      paste(output$duplicates$.step8_row_id, collapse = ", ")
    ))
  }
}

assert_process_file_data_combines_selected_and_unchanged_rows <- function(path) {
  load_step8_definitions(path)

  input <- data.frame(
    species = c(
      rep("Species_200", 5),
      rep("Species_001", 2)
    ),
    decimalLongitude = c(10, 10, 11, 12, 12, 50, 51),
    decimalLatitude = c(20, 20, 21, 22, 22, 60, 61),
    payload = letters[c(1:7)],
    stringsAsFactors = FALSE
  )

  thin_runner <- function(...) {
    data.frame(
      decimalLongitude = c(10, 11),
      decimalLatitude = c(20, 21),
      stringsAsFactors = FALSE
    )
  }

  output <- process_file_data(
    input,
    target_species = "Species_200",
    species_col = "species",
    lon_col = "decimalLongitude",
    lat_col = "decimalLatitude",
    thin_runner = thin_runner
  )

  expected_payload <- c("a", "c", "f", "g")
  if (!identical(output$data$payload, expected_payload)) {
    stop(sprintf(
      "%s process_file_data should keep payload %s; got %s",
      path,
      paste(expected_payload, collapse = ", "),
      paste(output$data$payload, collapse = ", ")
    ))
  }

  if (!identical(output$deleted_rows, 3L)) {
    stop(sprintf(
      "%s process_file_data should report 3 deleted rows; got %s",
      path,
      output$deleted_rows
    ))
  }
}

path <- "datapreparation/step8_spThin.R"
assert_top_species_selection_uses_file_level_top_one_percent(path)
assert_duplicate_coordinate_collapse_keeps_first_representative(path)
assert_process_file_data_combines_selected_and_unchanged_rows(path)
