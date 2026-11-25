quote_string <- function(value) {
  return(paste0("'", gsub("'", "''", value, fixed = TRUE), "'"))
}

get_existing_file <- function(env_var) {
  value <- Sys.getenv(env_var, unset = "")
  if (!nzchar(value) || !file.exists(value)) {
    stop(sprintf("%s does not exist: %s", env_var, value), call. = FALSE)
  }
  return(normalizePath(value, mustWork = TRUE))
}

fail_if_nonzero <- function(con, sql, message) {
  count <- DBI::dbGetQuery(con, sql)[["n"]]
  if (as.numeric(count) != 0.0) {
    stop(sprintf("%s: %s", message, count), call. = FALSE)
  }
  return(invisible(NULL))
}

withr::with_envvar(c(TZ = "UTC"), {
  new_file <- get_existing_file("STEP4_NEW_OUTPUT_FILE")
  reference_file <- get_existing_file("STEP4_REFERENCE_FILE")

  con <- DBI::dbConnect(duckdb::duckdb(), dbdir = ":memory:")
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)

  DBI::dbExecute(
    con,
    sprintf(
      "CREATE VIEW new_output AS SELECT * FROM read_parquet(%s)",
      quote_string(new_file)
    )
  )
  DBI::dbExecute(
    con,
    sprintf(
      "CREATE VIEW reference_output AS SELECT * FROM read_parquet(%s)",
      quote_string(reference_file)
    )
  )

  new_columns <- DBI::dbGetQuery(con, "DESCRIBE SELECT * FROM new_output")
  reference_columns <- DBI::dbGetQuery(
    con,
    "DESCRIBE SELECT * FROM reference_output"
  )

  if (
    !identical(new_columns[["column_name"]], reference_columns[["column_name"]])
  ) {
    stop("Column names differ between new output and reference", call. = FALSE)
  }

  if (
    !identical(new_columns[["column_type"]], reference_columns[["column_type"]])
  ) {
    stop("Column types differ between new output and reference", call. = FALSE)
  }

  counts <- DBI::dbGetQuery(
    con,
    "
    SELECT
      (SELECT count(*) FROM new_output) AS new_count,
      (SELECT count(*) FROM reference_output) AS reference_count
    "
  )

  if (
    as.numeric(counts[["new_count"]]) != as.numeric(counts[["reference_count"]])
  ) {
    stop(
      sprintf(
        "Row counts differ: new_output=%s reference=%s",
        counts[["new_count"]],
        counts[["reference_count"]]
      ),
      call. = FALSE
    )
  }

  fail_if_nonzero(
    con,
    "
    SELECT count(*) AS n
    FROM (
      SELECT id FROM new_output
      EXCEPT ALL
      SELECT id FROM reference_output
    )
    ",
    "IDs present in new output but missing from reference"
  )

  fail_if_nonzero(
    con,
    "
    SELECT count(*) AS n
    FROM (
      SELECT id FROM reference_output
      EXCEPT ALL
      SELECT id FROM new_output
    )
    ",
    "IDs present in reference but missing from new output"
  )

  fail_if_nonzero(
    con,
    "
    SELECT count(*) AS n
    FROM (
      SELECT * FROM new_output
      EXCEPT ALL
      SELECT * FROM reference_output
    )
    ",
    "Rows present in new output but missing from reference"
  )

  fail_if_nonzero(
    con,
    "
    SELECT count(*) AS n
    FROM (
      SELECT * FROM reference_output
      EXCEPT ALL
      SELECT * FROM new_output
    )
    ",
    "Rows present in reference but missing from new output"
  )

  cat(sprintf(
    "Large-year verification passed: %s rows\n",
    counts[["new_count"]]
  ))
})
