# =================================================================================================
# 模块说明
# =================================================================================================
# 用途：
#   对 step7 输出的 GBIF_after_GEE 年度 parquet 数据执行物种级空间稀疏化准备与 spThin 调用。
#
# 核心流程：
#   1. 读取 data/GBIF_after_GEE 中匹配 .parquet 的文件。
#   2. 校验 species、decimalLatitude、decimalLongitude 等必需字段。
#   3. 选择记录数排名前 1% 的物种，折叠重复经纬度后调用 spThin 稀疏化。
#   4. 将稀疏化后的年度结果写入 data/GBIF_spThin，并记录日志。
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
#   输入/输出/日志路径、parquet 匹配模式、参与稀疏化的物种比例、稀疏距离、重复次数、
#   随机种子，以及 species/经纬度/内部行号列名。
#
# 重要说明：
#   本文件当前仅提供模块骨架和纯辅助函数；主处理逻辑将在后续任务补齐。
#   .step8_row_id 是内部稳定行号列，折叠重复坐标时用于确定代表记录。
# =================================================================================================

library(arrow)
library(dplyr)
library(glue)
library(spThin)

# 输入目录；默认读取 step7 输出的 parquet 文件。
INPUT_DIR <- "data/GBIF_after_GEE"
# 输出目录；默认写入空间稀疏化后的 parquet 文件。
OUTPUT_DIR <- "data/GBIF_spThin"
# 日志文件路径；默认追加写入 step8 运行日志。
LOG_FILE <- "data/.logs/step8_spThin.log"
# 输入 parquet 文件匹配正则；默认匹配 .parquet 结尾文件。
PARQUET_FILE_PATTERN <- "\\.parquet$"
# 参与 spThin 的高记录数物种比例；默认取前 1%。
TOP_SPECIES_FRACTION <- 0.01
# spThin 稀疏距离；单位为公里。
THIN_DISTANCE_KM <- 10
# spThin 重复次数；默认运行 10 次。
THIN_REPS <- 10
# 随机种子；用于后续主流程控制可重复性。
RANDOM_SEED <- 20260502
# 物种列名。
SPECIES_COL <- "species"
# 纬度列名。
LAT_COL <- "decimalLatitude"
# 经度列名。
LON_COL <- "decimalLongitude"
# 内部稳定行号列名；用于重复坐标折叠和结果回连。
INTERNAL_ROW_ID_COL <- ".step8_row_id"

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
  # 仅封装 spThin 调用参数，实际输入契约由调用方在主流程中控制。
  spThin::thin(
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
  )[[1]]
}

run_step8_spthin <- function() {
  log_step8("Start step8 spThin")
}

run_step8_spthin()
