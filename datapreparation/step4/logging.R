# =============================================================================
# 用途
#   提供 Step4 清洗模块共用的运行日志和输出文件检查。
#
# 核心流程
#   1. 使用 renv 中的 logger 为当前运行安装 tee appender。
#   2. 通过 parquet 元数据检查已有文件是否可读且符合预期 schema。
#   3. 记录清洗步骤行数变化，并在删除比例严格超过阈值时报警。
#
# 参考文档
#   datapreparation/step4_clean.R。
#
# 输入
#   既有输出文件路径和配置中的 data_schema。
#
# 输出
#   check_output_file() 返回 not_found、skip 或 reprocess。
#
# 可配置参数
#   log_file 是追加写入的日志路径。调用方负责恢复原 appender。
#
# 重要说明
#   schema 检查列名和宽泛类型，不把 Namibia 字符串 "NA" 当缺失值。
# =============================================================================

configure_step4_logging <- function(log_file) {
  dir.create(dirname(log_file), showWarnings = FALSE, recursive = TRUE)
  return(logger::log_appender(logger::appender_tee(log_file)))
}


schema_names_match <- function(column_names, expected_schema) {
  if (is.null(expected_schema)) {
    return(TRUE)
  }

  return(identical(column_names, names(expected_schema)))
}


remove_stale_output <- function(path) {
  if (!file.exists(path)) {
    return(invisible(TRUE))
  }

  removed <- file.remove(path)
  if (!isTRUE(removed) && file.exists(path)) {
    stop(
      glue::glue("Failed to remove stale output file: {path}"),
      call. = FALSE
    )
  }

  return(invisible(TRUE))
}


arrow_type_matches <- function(arrow_type, expected_type) {
  arrow_type <- tolower(as.character(arrow_type))
  expected_type <- toupper(as.character(expected_type))

  if (expected_type %in% c("TINYINT", "SMALLINT", "INTEGER", "INT", "BIGINT")) {
    return(
      arrow_type %in%
        c(
          "int8",
          "int16",
          "int32",
          "int64",
          "uint8",
          "uint16",
          "uint32",
          "uint64"
        )
    )
  }

  if (expected_type %in% c("DOUBLE", "FLOAT", "REAL", "NUMERIC", "DECIMAL")) {
    return(
      arrow_type %in%
        c("double", "float", "halffloat") ||
        startsWith(arrow_type, "decimal")
    )
  }

  if (expected_type %in% c("STRING", "VARCHAR", "TEXT", "CHAR", "CHARACTER")) {
    return(arrow_type %in% c("string", "large_string"))
  }

  return(TRUE)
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

  return(TRUE)
}


check_output_file <- function(path, expected_schema = NULL) {
  if (!file.exists(path)) {
    return("not_found")
  }

  return(tryCatch(
    {
      parquet_reader <- arrow::ParquetFileReader$create(path)
      parquet_schema <- parquet_reader$GetSchema()

      if (!schema_names_match(names(parquet_schema), expected_schema)) {
        logger::log_warn("Output file schema mismatch; reprocess: {path}")
        remove_stale_output(path)
        return("reprocess")
      }

      if (!schema_types_match(parquet_schema, expected_schema)) {
        logger::log_warn("Output file schema type mismatch; reprocess: {path}")
        remove_stale_output(path)
        return("reprocess")
      }

      if (parquet_reader$num_rows == 0.0) {
        logger::log_info("Valid empty output; skip: {path}")
        return("skip")
      }
      logger::log_info("Valid output; skip: {path}")
      return("skip")
    },
    error = function(e) {
      logger::log_warn(
        "Output file read failed (corrupt): {path}. Error: {e$message}"
      )
      remove_stale_output(path)
      return("reprocess")
    }
  ))
}


log_filter_step <- function(step_name, n_in, n_out, warn_threshold = NULL) {
  n_removed <- n_in - n_out
  deletion_ratio <- if (n_in > 0.0) n_removed / n_in else 0.0
  # logger 的模板从当前调用帧读取 pct_removed。
  rlang::env_bind(
    environment(),
    pct_removed = if (n_in > 0.0) round(100.0 * deletion_ratio, 2.0) else 0.0
  )
  logger::log_info(paste0(
    "[{step_name}] In {n_in} | Out {n_out} | ",
    "Removed {n_removed} ({pct_removed}%)"
  ))

  if (!is.null(warn_threshold)) {
    warn_threshold <- as.numeric(warn_threshold)
  }

  if (
    !is.null(warn_threshold) &&
      n_in > 0.0 &&
      n_removed > 0.0 &&
      deletion_ratio > warn_threshold
  ) {
    return(logger::log_warn(paste0(
      "[{step_name}] Removal ratio {pct_removed}% exceeds warning ",
      "threshold {round(100 * warn_threshold, 2)}%"
    )))
  }
  return(invisible(NULL))
}
