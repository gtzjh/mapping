# =============================================================================
# 用途
#   提供 Step4 清洗模块共用的日志、输出文件检查和安全写出函数。
#
# 核心流程
#   1. 配置日志文件；logger 可用时使用 tee，否则使用模块内文件追加兜底。
#   2. 通过 parquet 元数据检查已有文件是否可读且符合预期 schema。
#   3. 记录清洗步骤行数变化，并通过临时文件安全写出 parquet。
#
# 参考文档
#   datapreparation/step4_clean.R；datapreparation/step4/config.R。
#
# 输入
#   既有输出文件路径；build_step4_config() 返回的 data_schema。
#
# 输出
#   check_output_file() 返回 not_found、skip 或 reprocess；write_parquet_safely() 写出 parquet。
#
# 可配置参数
#   log_file 为日志文件路径，会在 logger 不可用时由 fallback 追加写入。
#
# 重要说明
#   "NA" 可能是 Namibia 国家代码；schema 检查列名和宽泛类型，不把字符串 "NA" 当缺失值。
# =============================================================================


STEP4_FALLBACK_LOG_FILE <- NULL


configure_step4_logging <- function(log_file) {
  STEP4_FALLBACK_LOG_FILE <<- log_file
  dir.create(dirname(log_file), showWarnings = FALSE, recursive = TRUE)

  if (requireNamespace("logger", quietly = TRUE)) {
    logger::log_appender(logger::appender_tee(log_file))
  }

  invisible(TRUE)
}


log_step4_message <- function(level, message) {
  if (requireNamespace("logger", quietly = TRUE)) {
    if (identical(level, "warn")) {
      logger::log_warn(message)
    } else {
      logger::log_info(message)
    }
    return(invisible(TRUE))
  }

  prefix <- if (identical(level, "warn")) "WARN" else "INFO"
  log_line <- sprintf("[%s] %s", prefix, message)
  base::message(log_line)

  if (!is.null(STEP4_FALLBACK_LOG_FILE)) {
    dir.create(dirname(STEP4_FALLBACK_LOG_FILE), showWarnings = FALSE, recursive = TRUE)
    write(log_line, file = STEP4_FALLBACK_LOG_FILE, append = TRUE)
  }

  invisible(TRUE)
}


assert_step4_number <- function(value, lower = -Inf, upper = Inf, var_name = "value") {
  if (length(value) != 1 || is.na(value) || !is.numeric(value) || !is.finite(value)) {
    stop(sprintf("%s must be a single finite number.", var_name))
  }
  if (value < lower || value > upper) {
    stop(sprintf("%s must be between %s and %s.", var_name, lower, upper))
  }

  invisible(TRUE)
}


if (!exists("log_info", mode = "function")) {
  log_info <- function(..., .envir = parent.frame()) {
    text <- glue::glue(..., .envir = .envir)
    log_step4_message("info", as.character(text))
  }
}


if (!exists("log_warn", mode = "function")) {
  log_warn <- function(..., .envir = parent.frame()) {
    text <- glue::glue(..., .envir = .envir)
    log_step4_message("warn", as.character(text))
  }
}


schema_names_match <- function(column_names, expected_schema) {
  if (is.null(expected_schema)) {
    return(TRUE)
  }

  identical(column_names, names(expected_schema))
}


remove_stale_output <- function(path) {
  if (!file.exists(path)) {
    return(invisible(TRUE))
  }

  removed <- file.remove(path)
  if (!isTRUE(removed) && file.exists(path)) {
    stop(glue::glue("Failed to remove stale output file: {path}"))
  }

  invisible(TRUE)
}


arrow_type_matches <- function(arrow_type, expected_type) {
  arrow_type <- tolower(as.character(arrow_type))
  expected_type <- toupper(as.character(expected_type))

  if (expected_type %in% c("TINYINT", "SMALLINT", "INTEGER", "INT", "BIGINT")) {
    return(arrow_type %in% c("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"))
  }

  if (expected_type %in% c("DOUBLE", "FLOAT", "REAL", "NUMERIC", "DECIMAL")) {
    return(arrow_type %in% c("double", "float", "halffloat") || startsWith(arrow_type, "decimal"))
  }

  if (expected_type %in% c("STRING", "VARCHAR", "TEXT", "CHAR", "CHARACTER")) {
    return(arrow_type %in% c("string", "large_string"))
  }

  TRUE
}


schema_types_match <- function(arrow_schema, expected_schema) {
  if (is.null(expected_schema)) {
    return(TRUE)
  }

  for (column_name in names(expected_schema)) {
    arrow_type <- arrow_schema$GetFieldByName(column_name)$type$ToString()
    if (!arrow_type_matches(arrow_type, expected_schema[[column_name]])) {
      return(FALSE)
    }
  }

  TRUE
}


check_output_file <- function(path, expected_schema = NULL) {
  if (!file.exists(path)) {
    return("not_found")
  }

  tryCatch(
    {
      parquet_reader <- arrow::ParquetFileReader$create(path)
      parquet_schema <- parquet_reader$GetSchema()

      if (!schema_names_match(names(parquet_schema), expected_schema)) {
        log_warn("Output file schema mismatch; reprocess: {path}")
        remove_stale_output(path)
        return("reprocess")
      }

      if (!schema_types_match(parquet_schema, expected_schema)) {
        log_warn("Output file schema type mismatch; reprocess: {path}")
        remove_stale_output(path)
        return("reprocess")
      }

      if (parquet_reader$num_rows == 0) {
        log_info("Valid empty output; skip: {path}")
        return("skip")
      }
      log_info("Valid output; skip: {path}")
      return("skip")
    },
    error = function(e) {
      log_warn("Output file read failed (corrupt): {path}. Error: {e$message}")
      remove_stale_output(path)
      return("reprocess")
    }
  )
}


log_filter_step <- function(step_name, n_in, n_out, warn_threshold = NULL) {
  n_removed <- n_in - n_out
  deletion_ratio <- if (n_in > 0) n_removed / n_in else 0
  pct_removed <- if (n_in > 0) round(100 * deletion_ratio, 2) else 0
  log_info("[{step_name}] In {n_in} | Out {n_out} | Removed {n_removed} ({pct_removed}%)")

  if (!is.null(warn_threshold)) {
    warn_threshold <- as.numeric(warn_threshold)
    assert_step4_number(
      warn_threshold,
      lower = 0,
      upper = 1,
      var_name = as.character(glue::glue("{step_name} warn_threshold"))
    )
  }
  if (!is.null(warn_threshold) && n_in > 0 && n_removed > 0 && deletion_ratio > warn_threshold) {
    log_warn(
      "[{step_name}] Removal ratio {pct_removed}% exceeds warning threshold {round(100 * warn_threshold, 2)}%"
    )
  }
}


write_parquet_safely <- function(df, path) {
  tmp_path <- tempfile(
    pattern = paste0(basename(path), "_"),
    tmpdir = dirname(path),
    fileext = ".tmp.parquet"
  )

  on.exit(
    {
      if (file.exists(tmp_path)) {
        file.remove(tmp_path)
      }
    },
    add = TRUE
  )

  arrow::write_parquet(df, tmp_path)

  if (file.exists(path)) {
    file.remove(path)
  }

  if (!file.rename(tmp_path, path)) {
    stop(glue::glue("Failed to move temporary parquet file into place: {path}"))
  }
}
