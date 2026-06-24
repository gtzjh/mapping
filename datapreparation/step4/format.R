# =============================================================================
# 用途
#   将 Step4 年度清洗结果格式化为最终 schema，按国家/地区边界过滤，并生成稳定 id。
#
# 核心流程
#   1. 校验输入 data.frame、配置 schema 和区域文件字段。
#   2. 将输入写入临时 parquet 后交给 DuckDB，按 schema 转型并建立临时 row_id。
#   3. 使用 ST_Read 区域文件做国家代码一致的空间过滤，去重 polygon 命中。
#   4. 对过滤后的转型列按 schema 顺序生成 md5 文本 id，并安全写出 parquet。
#
# 参考文档
#   datapreparation/step4/config.R；datapreparation/step5_format.py。
#
# 输入
#   format_cleaned_year_data() 接收内存数据框；region_shapefile 指向含 ISO_A2_EH 的空间文件。
#
# 输出
#   DuckDB COPY 写出的 parquet，列名和顺序等于 config$data_schema。
#
# 可配置参数
#   config$data_schema、id_column、country_code_column、region_country_code_field、
#   lon、lat、region_shapefile、id_hash_function、duckdb_spatial_extension。
#
# 重要说明
#   "NA" 是 Namibia 国家代码；本模块只检查真正的 R NA，不把字符串 "NA" 当缺失值。
# =============================================================================


STEP4_FORMAT_SUPPORTED_DUCKDB_TYPES <- c(
  INTEGER = "INTEGER",
  SMALLINT = "SMALLINT",
  DOUBLE = "DOUBLE",
  STRING = "VARCHAR",
  VARCHAR = "VARCHAR"
)

STEP4_FORMAT_TEXT_TYPES <- c("VARCHAR")


quote_duckdb_identifier <- function(identifier) {
  identifier <- as.character(identifier)
  sprintf('"%s"', gsub('"', '""', identifier, fixed = TRUE))
}


quote_duckdb_string_literal <- function(value) {
  value <- as.character(value)
  sprintf("'%s'", gsub("'", "''", value, fixed = TRUE))
}


qualified_duckdb_identifier <- function(table_alias, identifier) {
  paste0(
    quote_duckdb_identifier(table_alias),
    ".",
    quote_duckdb_identifier(identifier)
  )
}


normalize_duckdb_type <- function(duckdb_type) {
  normalized_type <- toupper(trimws(as.character(duckdb_type)))
  if (
    length(normalized_type) != 1L ||
      is.na(normalized_type) ||
      !(normalized_type %in% names(STEP4_FORMAT_SUPPORTED_DUCKDB_TYPES))
  ) {
    stop(sprintf(
      "Unsupported or invalid DuckDB type in config$data_schema: %s",
      paste(duckdb_type, collapse = ", ")
    ))
  }
  STEP4_FORMAT_SUPPORTED_DUCKDB_TYPES[[normalized_type]]
}


assert_simple_duckdb_identifier <- function(value, label) {
  value <- as.character(value)
  if (!grepl("^[A-Za-z_][A-Za-z0-9_]*$", value)) {
    stop(sprintf("%s must be a simple DuckDB identifier: %s", label, value))
  }
  invisible(TRUE)
}


step4_format_log_info <- function(message) {
  if (exists("log_info", mode = "function")) {
    log_info("{message}")
  } else {
    base::message(sprintf("[INFO] %s", message))
  }
  invisible(TRUE)
}


validate_step4_format_config <- function(config) {
  if (is.null(config$data_schema) || is.null(names(config$data_schema))) {
    stop("config$data_schema must be a named vector.")
  }
  if (any(names(config$data_schema) == "")) {
    stop("config$data_schema contains an empty column name.")
  }
  if (is.null(config$id_column) || !(config$id_column %in% names(config$data_schema))) {
    stop("config$data_schema must include config$id_column.")
  }
  if (is.null(config$region_shapefile) || !file.exists(config$region_shapefile)) {
    stop(sprintf("Region shapefile does not exist: %s", config$region_shapefile))
  }

  needed_columns <- c(config$country_code_column, config$lon, config$lat)
  input_columns <- setdiff(names(config$data_schema), config$id_column)
  missing_columns <- setdiff(needed_columns, input_columns)
  if (length(missing_columns) > 0) {
    stop(sprintf(
      "config$data_schema is missing region filter columns: %s",
      paste(missing_columns, collapse = ", ")
    ))
  }

  assert_simple_duckdb_identifier(config$id_hash_function, "config$id_hash_function")
  assert_simple_duckdb_identifier(config$duckdb_spatial_extension, "config$duckdb_spatial_extension")
  invisible(TRUE)
}


validate_step4_format_input_columns <- function(df, config) {
  required_columns <- setdiff(names(config$data_schema), config$id_column)
  missing_columns <- setdiff(required_columns, names(df))
  if (length(missing_columns) > 0) {
    stop(sprintf(
      "Input data is missing required columns: %s",
      paste(missing_columns, collapse = ", ")
    ))
  }
  invisible(TRUE)
}


load_duckdb_spatial_extension <- function(con, spatial_extension) {
  assert_simple_duckdb_identifier(spatial_extension, "spatial_extension")

  tryCatch(
    DBI::dbExecute(con, sprintf("LOAD %s", spatial_extension)),
    error = function(load_error) {
      tryCatch(
        {
          DBI::dbExecute(con, sprintf("INSTALL %s", spatial_extension))
          DBI::dbExecute(con, sprintf("LOAD %s", spatial_extension))
        },
        error = function(install_error) {
          stop(
            paste0(
              "Failed to load DuckDB extension. Install it once with ",
              "`INSTALL ",
              spatial_extension,
              "` in an environment with network access. ",
              "Original error: ",
              conditionMessage(load_error),
              "; install error: ",
              conditionMessage(install_error)
            ),
            call. = FALSE
          )
        }
      )
    }
  )

  invisible(TRUE)
}


create_step4_format_connection <- function(spatial_extension) {
  con <- DBI::dbConnect(duckdb::duckdb(), dbdir = ":memory:")
  tryCatch(
    {
      load_duckdb_spatial_extension(con, "json")
      load_duckdb_spatial_extension(con, spatial_extension)
      con
    },
    error = function(err) {
      DBI::dbDisconnect(con, shutdown = TRUE)
      stop(err)
    }
  )
}


validate_step4_region_columns <- function(con, region_file, region_country_code_field) {
  describe_sql <- sprintf(
    "DESCRIBE SELECT * FROM ST_Read(%s)",
    quote_duckdb_string_literal(region_file)
  )
  available_columns <- DBI::dbGetQuery(con, describe_sql)[["column_name"]]

  if (!(region_country_code_field %in% available_columns)) {
    stop(sprintf(
      "Region shapefile is missing required column: %s",
      region_country_code_field
    ))
  }

  invisible(TRUE)
}


build_step4_cast_expressions <- function(config) {
  input_columns <- setdiff(names(config$data_schema), config$id_column)

  vapply(
    input_columns,
    function(column) {
      duckdb_type <- normalize_duckdb_type(config$data_schema[[column]])
      quoted_column <- quote_duckdb_identifier(column)
      sprintf("CAST(%s AS %s) AS %s", quoted_column, duckdb_type, quoted_column)
    },
    character(1),
    USE.NAMES = FALSE
  )
}


build_step4_json_expression <- function(columns, table_alias) {
  json_arguments <- unlist(
    lapply(
      columns,
      function(column) {
        c(
          quote_duckdb_string_literal(column),
          qualified_duckdb_identifier(table_alias, column)
        )
      }
    ),
    use.names = FALSE
  )

  sprintf("json_object(%s)", paste(json_arguments, collapse = ", "))
}


build_step4_text_id_expression <- function(row_hash_expression, id_column, id_type) {
  normalized_id_type <- normalize_duckdb_type(id_type)
  if (!(normalized_id_type %in% STEP4_FORMAT_TEXT_TYPES)) {
    stop(sprintf("The step4 id column must use a text DuckDB type: %s", id_type))
  }

  text_id_expression <- paste0(
    "substr(", row_hash_expression, ", 1, 8) || '-' || ",
    "substr(", row_hash_expression, ", 9, 4) || '-' || ",
    "substr(", row_hash_expression, ", 13, 4) || '-' || ",
    "substr(", row_hash_expression, ", 17, 4) || '-' || ",
    "substr(", row_hash_expression, ", 21, 12)"
  )

  sprintf(
    "CAST(%s AS %s) AS %s",
    text_id_expression,
    normalized_id_type,
    quote_duckdb_identifier(id_column)
  )
}


build_step4_format_query <- function(input_file, config) {
  input_columns <- setdiff(names(config$data_schema), config$id_column)
  formatted_alias <- "formatted"
  filtered_alias <- "filtered"
  hashed_alias <- "hashed"

  row_id_column <- config$row_id_column
  row_hash_column <- config$row_hash_column
  quoted_row_id <- quote_duckdb_identifier(row_id_column)
  quoted_row_hash <- quote_duckdb_identifier(row_hash_column)
  quoted_country_code <- quote_duckdb_identifier(config$country_code_column)
  quoted_region_country_code <- quote_duckdb_identifier(config$region_country_code_field)
  quoted_lon <- quote_duckdb_identifier(config$lon)
  quoted_lat <- quote_duckdb_identifier(config$lat)

  cast_sql <- paste(build_step4_cast_expressions(config), collapse = ",\n                ")
  formatted_columns <- paste(
    vapply(input_columns, qualified_duckdb_identifier, character(1), table_alias = formatted_alias),
    collapse = ",\n                "
  )
  filtered_columns <- paste(
    vapply(input_columns, qualified_duckdb_identifier, character(1), table_alias = filtered_alias),
    collapse = ",\n                "
  )
  output_columns <- paste(
    vapply(input_columns, qualified_duckdb_identifier, character(1), table_alias = hashed_alias),
    collapse = ",\n            "
  )

  row_json_expression <- build_step4_json_expression(input_columns, filtered_alias)
  row_hash_expression <- sprintf(
    "%s(CAST(%s AS VARCHAR))",
    config$id_hash_function,
    row_json_expression
  )
  id_expression <- build_step4_text_id_expression(
    row_hash_expression = qualified_duckdb_identifier(hashed_alias, row_hash_column),
    id_column = config$id_column,
    id_type = config$data_schema[[config$id_column]]
  )

  sprintf(
    "
        WITH formatted AS (
            SELECT
                %s,
                row_number() OVER () - 1 AS %s
            FROM read_parquet(%s)
        ),
        region_matches AS (
            SELECT DISTINCT formatted.%s
            FROM formatted
            INNER JOIN ST_Read(%s) AS regions
                ON formatted.%s IS NOT NULL
               AND formatted.%s IS NOT NULL
               AND formatted.%s IS NOT NULL
               AND regions.%s IS NOT NULL
               AND formatted.%s = regions.%s
               AND ST_Intersects(
                    regions.geom,
                    ST_Point(
                        CAST(formatted.%s AS DOUBLE),
                        CAST(formatted.%s AS DOUBLE)
                    )
               )
        ),
        filtered AS (
            SELECT
                %s,
                formatted.%s
            FROM formatted
            INNER JOIN region_matches
                ON formatted.%s = region_matches.%s
        ),
        hashed AS (
            SELECT
                %s,
                filtered.%s,
                %s AS %s
            FROM filtered
        )
        SELECT
            %s,
            %s
        FROM hashed
        ORDER BY hashed.%s
    ",
    cast_sql,
    quoted_row_id,
    quote_duckdb_string_literal(input_file),
    quoted_row_id,
    quote_duckdb_string_literal(config$region_shapefile),
    quoted_lon,
    quoted_lat,
    quoted_country_code,
    quoted_region_country_code,
    quoted_country_code,
    quoted_region_country_code,
    quoted_lon,
    quoted_lat,
    formatted_columns,
    quoted_row_id,
    quoted_row_id,
    quoted_row_id,
    filtered_columns,
    quoted_row_id,
    row_hash_expression,
    quoted_row_hash,
    output_columns,
    id_expression,
    quoted_row_id
  )
}


copy_step4_query_to_parquet <- function(con, query_sql, output_file) {
  copy_sql <- sprintf(
    "
      COPY (
        %s
      )
      TO %s
      (FORMAT PARQUET)
    ",
    query_sql,
    quote_duckdb_string_literal(output_file)
  )
  DBI::dbExecute(con, copy_sql)
  invisible(TRUE)
}


count_step4_parquet_rows <- function(con, parquet_file) {
  DBI::dbGetQuery(
    con,
    sprintf("SELECT count(*) AS n FROM read_parquet(%s)", quote_duckdb_string_literal(parquet_file))
  )[["n"]][[1]]
}


rename_step4_file_atomically <- function(tmp_path, output_file) {
  backup_file <- NA_character_

  if (file.exists(output_file)) {
    backup_file <- tempfile(
      pattern = paste0(basename(output_file), "_backup_"),
      tmpdir = dirname(output_file)
    )
    if (!file.rename(output_file, backup_file)) {
      stop(sprintf("Failed to move existing output to backup path: %s", backup_file))
    }
  }

  if (!file.rename(tmp_path, output_file)) {
    if (!is.na(backup_file) && file.exists(backup_file)) {
      if (!file.rename(backup_file, output_file)) {
        stop(sprintf(
          "Failed to rename temporary output to final path: %s; also failed to restore backup: %s",
          output_file,
          backup_file
        ))
      }
    }
    stop(sprintf("Failed to rename temporary output to final path: %s", output_file))
  }

  if (!is.na(backup_file) && file.exists(backup_file)) {
    if (unlink(backup_file) != 0L) {
      stop(sprintf("Failed to remove backup output after successful replace: %s", backup_file))
    }
  }

  invisible(TRUE)
}


format_cleaned_year_data <- function(df, output_file, config) {
  validate_step4_format_config(config)
  validate_step4_format_input_columns(df, config)

  output_file <- as.character(output_file)
  output_dir <- dirname(output_file)
  dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

  input_file <- tempfile(
    pattern = "step4-format-input-",
    tmpdir = output_dir,
    fileext = ".parquet"
  )
  tmp_output_file <- tempfile(
    pattern = paste0(basename(output_file), "-"),
    tmpdir = output_dir,
    fileext = ".tmp.parquet"
  )

  on.exit({
    if (file.exists(input_file)) {
      unlink(input_file)
    }
    if (file.exists(tmp_output_file)) {
      unlink(tmp_output_file)
    }
  }, add = TRUE)

  arrow::write_parquet(df, input_file)

  con <- create_step4_format_connection(config$duckdb_spatial_extension)
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)

  validate_step4_region_columns(
    con = con,
    region_file = config$region_shapefile,
    region_country_code_field = config$region_country_code_field
  )

  input_rows <- nrow(df)
  query_sql <- build_step4_format_query(input_file, config)
  copy_step4_query_to_parquet(con, query_sql, tmp_output_file)
  output_rows <- count_step4_parquet_rows(con, tmp_output_file)

  if (output_rows > input_rows) {
    stop(sprintf(
      "Region filter output rows cannot exceed input rows: input=%s, output=%s",
      input_rows,
      output_rows
    ))
  }

  removed_rows <- input_rows - output_rows
  removed_ratio <- if (input_rows > 0) removed_rows / input_rows else 0
  step4_format_log_info(sprintf(
    "Step4 format rows: input=%s, output=%s, removed=%s (%.2f%%)",
    input_rows,
    output_rows,
    removed_rows,
    100 * removed_ratio
  ))

  rename_step4_file_atomically(tmp_output_file, output_file)
  output_file
}
