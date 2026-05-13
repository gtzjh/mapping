# =================================================================================================
# 模块说明
# =================================================================================================
# 用途：
#   对 step7 输出的 GBIF_after_GEE 年度 parquet 数据按固定 10 度网格执行整文件空间稀疏化。
#
# 核心流程：
#   1. 读取 data/GBIF_after_GEE 中匹配 .parquet 的文件，并校验经纬度字段。
#   2. 为每条记录分配固定网格；每个网格内暂时把全部记录视为同一个 synthetic species。
#   3. 在网格内先折叠完全相同的经纬度，保留最早原始行，再调用 spThin 稀疏化。
#   4. 汇总保留记录，恢复原始行顺序后写入 data/GBIF_spThin，并记录日志。
#
# 参考文档：
#   spThin CRAN 文档：https://cran.r-project.org/package=spThin
#
# 输入：
#   data/GBIF_after_GEE/*.parquet，文件名沿用 step7 输出的 global_<year>.parquet。
#
# 输出：
#   data/GBIF_spThin/*.parquet，日志写入 data/.logs/step8_spThin.log。
#
# 可配置参数：
#   输入/输出/日志路径、parquet 匹配模式、固定网格边长、稀疏距离、重复次数、
#   删除告警阈值、随机种子，以及 species/经纬度/内部列名。
#
# 重要说明：
#   原始 species 列如果存在会原样保留到输出，但不会决定稀疏化分组。
#   不使用网格缓冲，也不做跨网格冲突协调；同一 parquet 文件只读取一次到内存。
#   .step8_row_id、.step8_grid_id、.step8_thin_species 是内部列，输出前会全部移除。
# =================================================================================================


INPUT_DIR <- "data/GBIF_after_GEE"         # 输入目录；默认读取 step7 输出的 parquet 文件。
OUTPUT_DIR <- "data/GBIF_spThin"           # 输出目录；默认写入空间稀疏化后的 parquet 文件。
LOG_FILE <- "data/.logs/step8_spThin.log"  # 日志文件路径；默认追加写入 step8 运行日志。
PARQUET_FILE_PATTERN <- "\\.parquet$"      # 输入 parquet 文件匹配正则；默认匹配 .parquet 结尾文件。
GRID_CELL_SIZE_DEGREES <- 10               # 固定网格边长；正数，单位为经纬度度数。
THIN_DISTANCE_KM <- 0.01                   # spThin 稀疏距离；单位为公里。
THIN_REPS <- 10                            # spThin 重复次数；默认运行 10 次。
MAX_DELETION_RATIO <- 0.5                  # 删除比例告警阈值；超过 50% 时发出 warning。
RANDOM_SEED <- 6                           # 随机种子；用于后续主流程控制可重复性。
SPECIES_COL <- "species"                   # 原始物种列名；若存在则保留到输出。
LAT_COL <- "decimalLatitude"               # 纬度列名。
LON_COL <- "decimalLongitude"              # 经度列名。
INTERNAL_ROW_ID_COL <- ".step8_row_id"     # 内部稳定行号列名；用于结果回连与顺序恢复。
THIN_SPECIES_COL <- ".step8_thin_species"  # 内部 synthetic species 列名；仅用于网格内 spThin。
GRID_ID_COL <- ".step8_grid_id"            # 内部网格编号列名；用于文件内串行网格处理。
THIN_SPECIES_VALUE <- "all_records"        # synthetic species 取值；表示整网格记录共用一组。


setup_step8_logger <- function(log_file = LOG_FILE) {
  if (!requireNamespace("logger", quietly = TRUE)) {
    return(invisible(NULL))
  }

  dir.create(dirname(log_file), showWarnings = FALSE, recursive = TRUE)
  logger::log_appender(logger::appender_tee(log_file))
  invisible(NULL)
}

log_step8 <- function(message_text, warn = FALSE) {
  if (!requireNamespace("logger", quietly = TRUE)) {
    return(invisible(message_text))
  }

  if (warn) {
    logger::log_warn(message_text)
  } else {
    logger::log_info(message_text)
  }

  invisible(message_text)
}

validate_required_columns <- function(data, required_columns) {
  missing_columns <- setdiff(required_columns, names(data))

  if (length(missing_columns) > 0L) {
    stop(
      paste(
        "Missing required columns:",
        paste(missing_columns, collapse = ", ")
      )
    )
  }

  invisible(NULL)
}

assign_grid_cells <- function(
  data,
  lon_col,
  lat_col,
  grid_cell_size_degrees = GRID_CELL_SIZE_DEGREES,
  grid_id_col = GRID_ID_COL
) {
  validate_required_columns(data, c(lon_col, lat_col))

  lon_index <- floor(data[[lon_col]] / grid_cell_size_degrees)
  lat_index <- floor(data[[lat_col]] / grid_cell_size_degrees)
  if (nrow(data) == 0L) {
    data[[grid_id_col]] <- character(0)
    return(data)
  }

  data[[grid_id_col]] <- paste0("lon_", lon_index, "_lat_", lat_index)

  data
}

collapse_duplicate_coordinates <- function(
  data,
  lon_col,
  lat_col,
  species_col = SPECIES_COL,
  row_id_col = INTERNAL_ROW_ID_COL
) {
  validate_required_columns(data, c(lon_col, lat_col, row_id_col))
  if (species_col %in% names(data)) {
    species_values <- unique(data[[species_col]][!is.na(data[[species_col]])])
    if (length(species_values) > 1L) {
      stop(
        paste(
          "collapse_duplicate_coordinates expects one species at a time;",
          "multiple non-NA species found."
        )
      )
    }
  }

  ranked_order <- order(data[[row_id_col]])
  ranked_data <- data[ranked_order, , drop = FALSE]
  coordinate_key <- paste(
    ranked_data[[lon_col]],
    ranked_data[[lat_col]],
    sep = "\r"
  )
  keep_index <- !duplicated(coordinate_key)

  list(
    representatives = ranked_data[keep_index, , drop = FALSE],
    duplicates = ranked_data[!keep_index, , drop = FALSE]
  )
}

run_spthin <- function(
  data,
  species_col,
  lat_col,
  lon_col,
  thin_distance_km,
  reps,
  verbose = FALSE
) {
  thinned_results <- spThin::thin(
    loc.data = data,
    spec.col = species_col,
    lat.col = lat_col,
    long.col = lon_col,
    thin.par = thin_distance_km,
    reps = reps,
    locs.thinned.list.return = TRUE,
    write.files = FALSE,
    write.log.file = FALSE,
    verbose = verbose
  )
  if (length(thinned_results) == 0L) {
    return(data.frame(Longitude = numeric(), Latitude = numeric()))
  }

  kept_counts <- vapply(thinned_results, nrow, integer(1L))
  thinned_results[[which.max(kept_counts)]]
}

pick_thinned_representatives <- function(
  representatives,
  thinned_coordinates,
  lon_col,
  lat_col
) {
  if (nrow(thinned_coordinates) == 0L) {
    return(representatives[0, , drop = FALSE])
  }

  coordinate_columns <- c("Longitude", "Latitude")
  if (!all(coordinate_columns %in% names(thinned_coordinates))) {
    coordinate_columns <- c(lon_col, lat_col)
  }
  validate_required_columns(thinned_coordinates, coordinate_columns)

  coordinate_lookup <- unique(
    thinned_coordinates[, coordinate_columns, drop = FALSE]
  )
  kept_coordinate_key <- paste(
    coordinate_lookup[[coordinate_columns[[1]]]],
    coordinate_lookup[[coordinate_columns[[2]]]],
    sep = "\r"
  )
  representative_key <- paste(
    representatives[[lon_col]],
    representatives[[lat_col]],
    sep = "\r"
  )

  representatives[
    representative_key %in% kept_coordinate_key,
    ,
    drop = FALSE
  ]
}

process_grid_data <- function(
  grid_data,
  grid_id,
  lat_col,
  lon_col,
  thin_distance_km = THIN_DISTANCE_KM,
  reps = THIN_REPS,
  thin_runner = run_spthin,
  max_deletion_ratio = MAX_DELETION_RATIO,
  thin_species_col = THIN_SPECIES_COL,
  thin_species_value = THIN_SPECIES_VALUE,
  row_id_col = INTERNAL_ROW_ID_COL
) {
  input_rows <- nrow(grid_data)
  grid_data[[thin_species_col]] <- thin_species_value

  collapsed <- collapse_duplicate_coordinates(
    grid_data,
    lon_col = lon_col,
    lat_col = lat_col,
    species_col = thin_species_col,
    row_id_col = row_id_col
  )
  representatives <- collapsed$representatives
  duplicate_deleted <- nrow(collapsed$duplicates)

  if (nrow(representatives) < 2L) {
    kept_data <- representatives
    spthin_deleted <- 0L
  } else {
    thinned_coordinates <- thin_runner(
      representatives,
      species_col = thin_species_col,
      lat_col = lat_col,
      lon_col = lon_col,
      thin_distance_km = thin_distance_km,
      reps = reps
    )
    kept_data <- pick_thinned_representatives(
      representatives,
      thinned_coordinates,
      lon_col = lon_col,
      lat_col = lat_col
    )
    spthin_deleted <- nrow(representatives) - nrow(kept_data)
  }

  deleted_rows <- as.integer(duplicate_deleted + spthin_deleted)
  delete_ratio <- if (input_rows == 0L) 0 else deleted_rows / input_rows
  log_step8(
    paste0(
      "grid_id=", grid_id,
      " input_rows=", input_rows,
      " duplicate_deleted=", duplicate_deleted,
      " spthin_deleted=", spthin_deleted,
      " total_deleted=", deleted_rows,
      " delete_ratio=", round(delete_ratio * 100, 2), "%"
    ),
    warn = input_rows > 0L && delete_ratio > max_deletion_ratio
  )

  list(
    data = kept_data,
    input_rows = input_rows,
    deleted_rows = deleted_rows,
    delete_ratio = delete_ratio
  )
}

process_file_data_by_grid <- function(
  data,
  species_col = SPECIES_COL,
  lat_col,
  lon_col,
  grid_cell_size_degrees = GRID_CELL_SIZE_DEGREES,
  thin_distance_km = THIN_DISTANCE_KM,
  reps = THIN_REPS,
  thin_runner = run_spthin,
  max_deletion_ratio = MAX_DELETION_RATIO
) {
  validate_required_columns(data, c(lat_col, lon_col))

  reserved_columns <- c(INTERNAL_ROW_ID_COL, GRID_ID_COL, THIN_SPECIES_COL)
  present_reserved_columns <- intersect(reserved_columns, names(data))
  if (length(present_reserved_columns) > 0L) {
    stop(
      paste(
        "Input data already contains reserved internal column:",
        paste(present_reserved_columns, collapse = ", ")
      )
    )
  }

  data_with_internal <- data
  data_with_internal[[INTERNAL_ROW_ID_COL]] <- seq_len(nrow(data_with_internal))
  data_with_internal[[THIN_SPECIES_COL]] <- rep(
    THIN_SPECIES_VALUE,
    nrow(data_with_internal)
  )
  data_with_internal <- assign_grid_cells(
    data_with_internal,
    lon_col = lon_col,
    lat_col = lat_col,
    grid_cell_size_degrees = grid_cell_size_degrees,
    grid_id_col = GRID_ID_COL
  )

  grid_ids <- sort(unique(data_with_internal[[GRID_ID_COL]]))
  if (length(grid_ids) == 0L) {
    output_data <- data_with_internal
    output_data[[INTERNAL_ROW_ID_COL]] <- NULL
    output_data[[GRID_ID_COL]] <- NULL
    output_data[[THIN_SPECIES_COL]] <- NULL

    return(list(
      data = output_data,
      input_rows = nrow(data),
      deleted_rows = 0L,
      delete_ratio = 0,
      grid_count = 0L
    ))
  }

  processed_grids <- lapply(grid_ids, function(current_grid_id) {
    tryCatch({
      grid_rows <- data_with_internal[
        data_with_internal[[GRID_ID_COL]] == current_grid_id,
        ,
        drop = FALSE
      ]
      process_grid_data(
        grid_rows,
        grid_id = current_grid_id,
        lat_col = lat_col,
        lon_col = lon_col,
        thin_distance_km = thin_distance_km,
        reps = reps,
        thin_runner = thin_runner,
        max_deletion_ratio = max_deletion_ratio
      )
    }, error = function(error) {
      log_step8(
        paste0(
          "grid_id=", current_grid_id,
          " status=error message=", conditionMessage(error)
        ),
        warn = TRUE
      )
      stop(
        paste(
          "Failed to process grid",
          current_grid_id,
          ":",
          conditionMessage(error)
        )
      )
    })
  })

  kept_row_ids <- unlist(
    lapply(processed_grids, function(result) result$data[[INTERNAL_ROW_ID_COL]]),
    use.names = FALSE
  )
  output_data <- data_with_internal[
    data_with_internal[[INTERNAL_ROW_ID_COL]] %in% kept_row_ids,
    ,
    drop = FALSE
  ]
  output_data <- output_data[
    order(output_data[[INTERNAL_ROW_ID_COL]]),
    ,
    drop = FALSE
  ]
  output_data[[INTERNAL_ROW_ID_COL]] <- NULL
  output_data[[GRID_ID_COL]] <- NULL
  output_data[[THIN_SPECIES_COL]] <- NULL

  deleted_rows <- as.integer(nrow(data) - nrow(output_data))
  delete_ratio <- if (nrow(data) == 0L) 0 else deleted_rows / nrow(data)

  list(
    data = output_data,
    input_rows = nrow(data),
    deleted_rows = deleted_rows,
    delete_ratio = delete_ratio,
    grid_count = length(grid_ids)
  )
}

list_input_files <- function(
  input_dir = INPUT_DIR,
  parquet_file_pattern = PARQUET_FILE_PATTERN
) {
  if (!dir.exists(input_dir)) {
    stop(paste("Input directory does not exist:", input_dir))
  }

  input_files <- list.files(
    input_dir,
    pattern = parquet_file_pattern,
    full.names = TRUE,
    recursive = FALSE
  )
  input_files <- sort(input_files)

  if (length(input_files) == 0L) {
    stop(
      paste(
        "No input parquet files found in",
        input_dir,
        "matching pattern",
        parquet_file_pattern
      )
    )
  }

  input_files
}

write_parquet_atomic <- function(data, output_file) {
  output_dir <- dirname(output_file)
  temp_file <- file.path(
    output_dir,
    paste0(".", basename(output_file), ".", Sys.getpid(), ".tmp.parquet")
  )

  dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)
  if (file.exists(temp_file)) {
    file.remove(temp_file)
  }

  tryCatch({
    arrow::write_parquet(data, temp_file)
    if (!file.rename(temp_file, output_file)) {
      stop(
        paste(
          "Failed to move temporary parquet file to output path:",
          output_file
        )
      )
    }
  }, error = function(error) {
    if (file.exists(temp_file)) {
      file.remove(temp_file)
    }
    stop(error)
  })

  invisible(output_file)
}

process_input_file <- function(
  input_file,
  output_dir = OUTPUT_DIR,
  grid_cell_size_degrees = GRID_CELL_SIZE_DEGREES,
  thin_distance_km = THIN_DISTANCE_KM,
  reps = THIN_REPS,
  max_deletion_ratio = MAX_DELETION_RATIO
) {
  log_step8(paste0("start_file input_file=", input_file))

  input_data <- arrow::read_parquet(input_file)
  input_data <- as.data.frame(input_data)
  validate_required_columns(input_data, c(LAT_COL, LON_COL))

  processed_result <- process_file_data_by_grid(
    input_data,
    species_col = SPECIES_COL,
    lat_col = LAT_COL,
    lon_col = LON_COL,
    grid_cell_size_degrees = grid_cell_size_degrees,
    thin_distance_km = thin_distance_km,
    reps = reps,
    max_deletion_ratio = max_deletion_ratio
  )
  log_step8(
    paste0(
      "file_input input_file=", input_file,
      " input_rows=", nrow(input_data),
      " grid_count=", processed_result$grid_count
    )
  )

  output_file <- file.path(output_dir, basename(input_file))
  write_parquet_atomic(processed_result$data, output_file)

  log_step8(
    paste0(
      "file_output input_file=", input_file,
      " output_rows=", nrow(processed_result$data),
      " deleted_rows=", processed_result$deleted_rows,
      " deletion_ratio=", round(processed_result$delete_ratio * 100, 2), "%",
      " output_file=", output_file
    ),
    warn = nrow(input_data) > 0L &&
      processed_result$delete_ratio > max_deletion_ratio
  )

  invisible(processed_result)
}

run_step8_spthin <- function() {
  set.seed(RANDOM_SEED)

  if (file.exists(LOG_FILE)) {
    unlink(LOG_FILE)
  }
  setup_step8_logger()
  log_step8(
    paste0(
      "config input_dir=", INPUT_DIR,
      " output_dir=", OUTPUT_DIR,
      " parquet_file_pattern=", PARQUET_FILE_PATTERN,
      " grid_cell_size_degrees=", GRID_CELL_SIZE_DEGREES,
      " thin_distance_km=", THIN_DISTANCE_KM,
      " reps=", THIN_REPS,
      " max_deletion_ratio=", MAX_DELETION_RATIO,
      " random_seed=", RANDOM_SEED
    )
  )

  input_files <- list_input_files()
  log_step8(paste0("discovered_files count=", length(input_files)))
  results <- lapply(input_files, process_input_file)

  total_deleted_rows <- sum(vapply(results, `[[`, integer(1L), "deleted_rows"))
  log_step8(
    paste0(
      "completed files_processed=", length(results),
      " total_deleted_rows=", total_deleted_rows
    )
  )

  invisible(results)
}

run_step8_spthin()
