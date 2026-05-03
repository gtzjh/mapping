# =================================================================================================
# 模块说明
# =================================================================================================
# 用途：
#   对 step7 输出的 GBIF_format 年度 parquet 数据执行物种级空间稀疏化准备与 spThin 调用。
#
# 核心流程：
#   1. 读取 data/GBIF_format 中匹配 .parquet 的文件。
#   2. 校验 species、decimalLatitude、decimalLongitude 等必需字段。
#   3. 选择记录数排名前 1% 的物种，折叠重复经纬度后调用 spThin 稀疏化。
#   4. 将稀疏化后的年度结果写入 data/GBIF_spThin，并记录日志。
#
# 参考文档：
#   spThin CRAN 文档：https://cran.r-project.org/package=spThin
#
# 输入：
#   data/GBIF_format/*.parquet，文件名沿用 step7 输出的 global_<year>.parquet。
#
# 输出：
#   data/GBIF_spThin/*.parquet，日志写入 data/.logs/step8_spThin.log。
#
# 可配置参数：
#   输入/输出/日志路径、parquet 匹配模式、参与稀疏化的物种比例、稀疏距离、重复次数、
#   随机种子，以及 species/经纬度/内部行号列名。
#
# 重要说明：
#   本文件提供 step8 文件工作流、物种选择、重复坐标折叠、spThin 调用和文件内数据重组辅助函数。
#   .step8_row_id 是内部稳定行号列，折叠重复坐标时用于确定代表记录。
# =================================================================================================

library(arrow)
library(dplyr)
library(glue)
library(spThin)


INPUT_DIR <- "data/GBIF_format"         # 输入目录；默认读取 step7 输出的 parquet 文件。
OUTPUT_DIR <- "data/GBIF_spThin"           # 输出目录；默认写入空间稀疏化后的 parquet 文件。
LOG_FILE <- "data/.logs/step8_spThin.log"  # 日志文件路径；默认追加写入 step8 运行日志。
PARQUET_FILE_PATTERN <- "\\.parquet$"      # 输入 parquet 文件匹配正则；默认匹配 .parquet 结尾文件。
TOP_SPECIES_FRACTION <- 0.01               # 参与 spThin 的高记录数物种比例；默认取前 1%。
THIN_DISTANCE_KM <- 0.01                   # spThin 稀疏距离；单位为公里。
THIN_REPS <- 10                            # spThin 重复次数；默认运行 10 次。
RANDOM_SEED <- 6                           # 随机种子；用于后续主流程控制可重复性。
SPECIES_COL <- "species"                   # 物种列名
LAT_COL <- "decimalLatitude"               # 纬度列名。
LON_COL <- "decimalLongitude"              # 经度列名。
INTERNAL_ROW_ID_COL <- ".step8_row_id"     # 内部稳定行号列名；用于重复坐标折叠和结果回连。

log_step8 <- function(message_text, log_file = LOG_FILE) {
  dir.create(dirname(log_file), showWarnings = FALSE, recursive = TRUE)
  timestamped_message <- glue::glue("[{format(Sys.time(), '%Y-%m-%d %H:%M:%S')}] {message_text}")
  message(timestamped_message)
  cat(timestamped_message, "\n", file = log_file, append = TRUE)
  invisible(as.character(timestamped_message))
}

validate_required_columns <- function(data, required_columns) {
  missing_columns <- setdiff(required_columns, names(data))

  if (length(missing_columns) > 0) {
    stop(glue::glue("Missing required columns: {paste(missing_columns, collapse = ', ')}"))
  }

  invisible(data)
}

select_top_species <- function(data, species_col, top_fraction = TOP_SPECIES_FRACTION) {
  # 校验输入契约，避免静默选择错误列或无效比例。
  validate_required_columns(data, species_col)
  if (
    !is.numeric(top_fraction) ||
      length(top_fraction) != 1L ||
      is.na(top_fraction) ||
      !is.finite(top_fraction) ||
      top_fraction <= 0 ||
      top_fraction > 1
  ) {
    stop("top_fraction must be a numeric scalar greater than 0 and less than or equal to 1.")
  }

  # 统计非缺失物种记录数，并按记录数降序、物种名升序稳定排序。
  species_counts <- data |>
    dplyr::filter(!is.na(.data[[species_col]])) |>
    dplyr::count(.data[[species_col]], name = "record_count") |>
    dplyr::arrange(dplyr::desc(record_count), .data[[species_col]])

  species_total <- nrow(species_counts)
  if (species_total == 0) {
    return(character())
  }

  top_n <- max(1L, ceiling(species_total * top_fraction))
  # 返回按文件内记录数排名进入前 top_fraction 的物种名。
  species_counts |>
    dplyr::slice_head(n = top_n) |>
    dplyr::pull(.data[[species_col]]) |>
    as.character()
}

collapse_duplicate_coordinates <- function(
  data,
  lon_col,
  lat_col,
  species_col = SPECIES_COL,
  row_id_col = INTERNAL_ROW_ID_COL
) {
  coord_rank_col <- ".step8_coord_rank"

  # 校验必需列，并在存在 species 列时确保调用方按单物种分组处理。
  validate_required_columns(data, c(lon_col, lat_col, row_id_col))
  if (species_col %in% names(data)) {
    species_values <- unique(data[[species_col]][!is.na(data[[species_col]])])
    if (length(species_values) > 1L) {
      stop("collapse_duplicate_coordinates expects one species at a time; multiple non-NA species found.")
    }
  }

  # 使用稳定行号排序后，仅按精确经纬度折叠单物种数据。
  ranked_data <- data |>
    dplyr::arrange(.data[[row_id_col]]) |>
    dplyr::group_by(.data[[lon_col]], .data[[lat_col]]) |>
    dplyr::mutate("{coord_rank_col}" := dplyr::row_number()) |>
    dplyr::ungroup()

  # rank 1 是代表记录，rank > 1 是被同坐标折叠的重复记录。
  representatives <- ranked_data |>
    dplyr::filter(.data[[coord_rank_col]] == 1L) |>
    dplyr::select(-dplyr::all_of(coord_rank_col))

  duplicates <- ranked_data |>
    dplyr::filter(.data[[coord_rank_col]] > 1L) |>
    dplyr::select(-dplyr::all_of(coord_rank_col))

  list(representatives = representatives, duplicates = duplicates)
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
  # 运行 spThin 的多次重复，并从返回列表中选择保留记录数最多的一次。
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

pick_thinned_representatives <- function(representatives, thinned_coordinates, lon_col, lat_col) {
  if (nrow(thinned_coordinates) == 0) {
    return(representatives[0, , drop = FALSE])
  }

  # spThin 通常返回 Longitude/Latitude；兼容已重命名经纬度列以便测试注入。
  coordinate_columns <- c("Longitude", "Latitude")
  if (!all(coordinate_columns %in% names(thinned_coordinates))) {
    coordinate_columns <- c(lon_col, lat_col)
  }
  validate_required_columns(thinned_coordinates, coordinate_columns)

  # 仅用唯一坐标回连代表记录，避免 spThin 返回重复坐标导致重复行。
  coordinate_lookup <- thinned_coordinates |>
    dplyr::select(
      Longitude = dplyr::all_of(coordinate_columns[[1]]),
      Latitude = dplyr::all_of(coordinate_columns[[2]])
    ) |>
    dplyr::distinct() |>
    dplyr::rename(
      "{lon_col}" := Longitude,
      "{lat_col}" := Latitude
    )

  dplyr::inner_join(representatives, coordinate_lookup, by = c(lon_col, lat_col))
}

process_species_data <- function(
  species_data,
  species_name,
  species_col,
  lat_col,
  lon_col,
  thin_distance_km = THIN_DISTANCE_KM,
  reps = THIN_REPS,
  thin_runner = run_spthin,
  log_function = log_step8
) {
  input_rows <- nrow(species_data)

  # 先折叠同物种精确重复坐标，保留每个坐标最早出现的代表记录。
  collapsed <- collapse_duplicate_coordinates(
    species_data,
    lon_col = lon_col,
    lat_col = lat_col,
    species_col = species_col
  )
  representatives <- collapsed$representatives
  duplicate_deleted <- nrow(collapsed$duplicates)

  # 代表记录少于 2 条时 spThin 没有可稀疏化空间，直接保留代表记录。
  if (nrow(representatives) < 2L) {
    kept_data <- representatives
    spthin_deleted <- 0L
  } else {
    thinned_coordinates <- thin_runner(
      representatives,
      species_col = species_col,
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

  # 汇总删除数量和比例，供文件级处理统计与日志追踪。
  deleted_rows <- as.integer(duplicate_deleted + spthin_deleted)
  delete_ratio <- if (input_rows == 0) {
    0
  } else {
    deleted_rows / input_rows
  }
  log_function(glue::glue(
    "species={species_name} input_rows={input_rows} duplicate_deleted={duplicate_deleted} ",
    "spthin_deleted={spthin_deleted} total_deleted={deleted_rows} ",
    "delete_ratio={round(delete_ratio * 100, 2)}%"
  ))

  list(
    data = kept_data,
    input_rows = input_rows,
    deleted_rows = deleted_rows,
    delete_ratio = delete_ratio
  )
}

process_file_data <- function(
  data,
  selected_species = NULL,
  species_col,
  lat_col,
  lon_col,
  thin_distance_km = THIN_DISTANCE_KM,
  reps = THIN_REPS,
  thin_runner = run_spthin,
  log_function = log_step8,
  target_species = NULL
) {
  if (is.null(selected_species) && !is.null(target_species)) {
    selected_species <- target_species
  }
  selected_species <- as.character(selected_species)

  # 校验输入字段，并添加内部行号用于处理后恢复文件原始顺序。
  validate_required_columns(data, c(species_col, lat_col, lon_col))
  if (INTERNAL_ROW_ID_COL %in% names(data)) {
    stop(glue::glue("Input data already contains reserved internal column: {INTERNAL_ROW_ID_COL}"))
  }
  data_with_row_id <- data |>
    dplyr::mutate("{INTERNAL_ROW_ID_COL}" := dplyr::row_number())

  # 显式保留 NA 物种和非目标物种，避免 dplyr 过滤时把 NA 当作未知条件丢弃。
  selected_rows <- data_with_row_id |>
    dplyr::filter(!is.na(.data[[species_col]]) & .data[[species_col]] %in% selected_species)
  unchanged_rows <- data_with_row_id |>
    dplyr::filter(is.na(.data[[species_col]]) | !(.data[[species_col]] %in% selected_species))

  # 按物种串行处理，便于日志定位并保持可重复的文件内重组行为。
  selected_species_present <- selected_rows |>
    dplyr::distinct(.data[[species_col]]) |>
    dplyr::pull(.data[[species_col]]) |>
    as.character()
  processed_species <- lapply(selected_species_present, function(current_species) {
    tryCatch({
      species_rows <- selected_rows |>
        dplyr::filter(.data[[species_col]] == current_species)
      process_species_data(
        species_rows,
        species_name = current_species,
        species_col = species_col,
        lat_col = lat_col,
        lon_col = lon_col,
        thin_distance_km = thin_distance_km,
        reps = reps,
        thin_runner = thin_runner,
        log_function = log_function
      )
    }, error = function(error) {
      log_function(glue::glue(
        "species={current_species} status=error message={conditionMessage(error)}"
      ))
      stop(glue::glue("Failed to process species {current_species}: {conditionMessage(error)}"))
    })
  })

  # 合并未处理行和已处理行，按内部行号恢复顺序后删除内部列。
  processed_rows <- dplyr::bind_rows(lapply(processed_species, `[[`, "data"))
  output_data <- dplyr::bind_rows(unchanged_rows, processed_rows) |>
    dplyr::arrange(.data[[INTERNAL_ROW_ID_COL]]) |>
    dplyr::select(-dplyr::all_of(INTERNAL_ROW_ID_COL))
  deleted_rows <- nrow(data) - nrow(output_data)

  list(data = output_data, deleted_rows = as.integer(deleted_rows))
}

list_input_files <- function(input_dir = INPUT_DIR, parquet_file_pattern = PARQUET_FILE_PATTERN) {
  if (!dir.exists(input_dir)) {
    stop(glue::glue("Input directory does not exist: {input_dir}"))
  }

  # Restrict discovery to the configured top-level parquet files and keep order stable.
  input_files <- list.files(
    input_dir,
    pattern = parquet_file_pattern,
    full.names = TRUE,
    recursive = FALSE
  ) |>
    sort()

  if (length(input_files) == 0L) {
    stop(glue::glue(
      "No input parquet files found in {input_dir} matching pattern {parquet_file_pattern}"
    ))
  }

  input_files
}

build_output_path <- function(input_file, output_dir = OUTPUT_DIR) {
  file.path(output_dir, basename(input_file))
}

write_parquet_atomic <- function(data, output_file) {
  output_dir <- dirname(output_file)
  temp_file <- file.path(
    output_dir,
    glue::glue(".{basename(output_file)}.{Sys.getpid()}.tmp.parquet")
  )

  # Write in the destination directory so rename is atomic on the same filesystem.
  dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)
  if (file.exists(temp_file)) {
    file.remove(temp_file)
  }

  # Clean partial temp output on either write failure or failed atomic rename.
  tryCatch({
    arrow::write_parquet(data, temp_file)
    if (!file.rename(temp_file, output_file)) {
      stop(glue::glue("Failed to move temporary parquet file to output path: {output_file}"))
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
  top_species_fraction = TOP_SPECIES_FRACTION,
  thin_distance_km = THIN_DISTANCE_KM,
  reps = THIN_REPS
) {
  log_step8(glue::glue("start_file input_file={input_file}"))

  # Read and validate the annual parquet before selecting the file-level target species.
  input_data <- arrow::read_parquet(input_file) |>
    as.data.frame()
  validate_required_columns(input_data, c(SPECIES_COL, LAT_COL, LON_COL))

  species_count <- input_data |>
    dplyr::filter(!is.na(.data[[SPECIES_COL]])) |>
    dplyr::distinct(.data[[SPECIES_COL]]) |>
    nrow()
  selected_species <- select_top_species(
    input_data,
    species_col = SPECIES_COL,
    top_fraction = top_species_fraction
  )
  log_step8(glue::glue(
    "file_input input_file={input_file} input_rows={nrow(input_data)} ",
    "species_count={species_count} selected_species_count={length(selected_species)}"
  ))

  # Process selected high-record species and persist the result using the input basename.
  processed_result <- process_file_data(
    input_data,
    selected_species = selected_species,
    species_col = SPECIES_COL,
    lat_col = LAT_COL,
    lon_col = LON_COL,
    thin_distance_km = thin_distance_km,
    reps = reps
  )
  output_file <- build_output_path(input_file, output_dir = output_dir)
  write_parquet_atomic(processed_result$data, output_file)

  output_rows <- nrow(processed_result$data)
  deletion_ratio <- if (nrow(input_data) == 0L) {
    0
  } else {
    processed_result$deleted_rows / nrow(input_data)
  }
  log_step8(glue::glue(
    "file_output input_file={input_file} output_rows={output_rows} ",
    "deleted_rows={processed_result$deleted_rows} deletion_ratio={round(deletion_ratio * 100, 2)}% ",
    "output_file={output_file}"
  ))

  invisible(processed_result)
}

run_step8_spthin <- function() {
  set.seed(RANDOM_SEED)

  # Start each run with a fresh log file before writing the configuration summary.
  dir.create(dirname(LOG_FILE), showWarnings = FALSE, recursive = TRUE)
  if (file.exists(LOG_FILE)) {
    unlink(LOG_FILE)
  }
  log_step8(glue::glue(
    "config input_dir={INPUT_DIR} output_dir={OUTPUT_DIR} parquet_file_pattern={PARQUET_FILE_PATTERN} ",
    "top_species_fraction={TOP_SPECIES_FRACTION} thin_distance_km={THIN_DISTANCE_KM} ",
    "reps={THIN_REPS} random_seed={RANDOM_SEED}"
  ))

  # Discover and process each parquet serially to keep logs and random state reproducible.
  input_files <- list_input_files()
  log_step8(glue::glue("discovered_files count={length(input_files)}"))
  results <- lapply(input_files, process_input_file)

  total_deleted_rows <- sum(vapply(results, function(result) {
    result$deleted_rows
  }, integer(1L)))
  log_step8(glue::glue(
    "completed files_processed={length(results)} total_deleted_rows={total_deleted_rows}"
  ))

  invisible(results)
}

run_step8_spthin()
