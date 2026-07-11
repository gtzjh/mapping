# =================================================================================================
# 2026.5.18: 放弃spThin。一是依然爆内存，二是因为发现可以删减的记录不多。
# 
# 对 GBIF_format 年度 parquet 数据按固定网格和物种执行空间稀疏化。
#
# 核心流程：
#   1. 按 YEAR_LIST 构造 sync/GBIF_format/global_<year>.parquet 文件路径，逐年读取，
#      只保留 id/species/经纬度四列，并校验这四个字段均存在。
#   2. 按全局记录数统计各物种记录数，从多到少排序，取前 TOP_SPECIES_RATIO 比例的物种
#      执行后续稀疏化处理；其余物种记录不参与稀疏化，原样直通写出。
#   3. 为每条记录分配固定网格；网格内再按 species 列分组，每个 (网格, 物种) 子集
#      独立进行稀疏化处理；日志中打印每个网格的处理进度 [i/n]。
#   4. 在每个 (网格, 物种) 子集内先折叠完全相同的经纬度，仅保留 id 最小的那行
#      （其余行包括不同字段值一律丢弃，不做合并或聚合），再调用 spThin 稀疏化；
#      日志中打印每个网格内各物种的处理进度 [i/n]。
#   5. 汇总保留记录，按 id 恢复原始行顺序后写入 sync/GBIF_spThin。
#
# 参考文档：
#   spThin CRAN 文档：https://cran.r-project.org/package=spThin
#
# 输入：
#   sync/GBIF_format/global_<year>.parquet，年份由 YEAR_LIST 指定。
#   输入数据必须包含全局唯一的 id 列（跨年份绝对唯一）以及 species 列（不应含 NA）。
#   读取后仅保留 ID_COL、SPECIES_COL、LAT_COL、LON_COL 四列，其余列不参与处理。
#
# 输出：
#   sync/GBIF_spThin/global_<year>_index.parquet；若目标文件已存在则直接覆盖；日志打印到终端。
#   输出仅含 ID_COL、SPECIES_COL、LAT_COL、LON_COL 四列。
#
# 可配置参数：
#   输入/输出路径、固定网格边长、稀疏距离、重复次数、删除告警阈值、随机种子、
#   id/species/经纬度列名、TOP_SPECIES_RATIO（稀疏化物种比例），以及 YEAR_LIST（年份列表）。
#
# 重要说明：
#   仅对按全局记录数排序后前 TOP_SPECIES_RATIO 比例的物种执行稀疏化；其余物种不参与稀疏化，原样写出。
#   按 species 列在每个网格内分组稀疏化；不同物种在同一坐标会被分别保留。
#   不使用网格缓冲，也不做跨网格冲突协调；同一 parquet 文件只读取一次到内存。
#   .step8_grid_id 是唯一的内部列，输出前会移除。
# =================================================================================================


library(glue)
library(logger)
library(arrow)
library(dplyr)
library(purrr)
library(spThin)


INPUT_DIR <- "sync/GBIF_format"            # 输入目录；读取 GBIF_format 目录下的 parquet 文件。
OUTPUT_DIR <- "sync/GBIF_spThin"           # 输出目录；默认写入空间稀疏化后的 parquet 文件。
GRID_CELL_SIZE_DEGREES <- 20               # 固定网格边长；正数，单位为经纬度度数。
THIN_DISTANCE_KM <- 0.01                   # spThin 稀疏距离；单位为公里。
THIN_REPS <- 100                           # spThin 重复次数；默认运行 10 次。
MAX_DELETION_RATIO <- 0.5                  # 删除比例告警阈值；超过 50% 时发出 warning。
RANDOM_SEED <- 6                           # 随机种子；用于后续主流程控制可重复性。
ID_COL <- "id"                             # 全局唯一 id 列名；用于去重代表点选取与输出排序。
SPECIES_COL <- "species"                   # 物种列名；用于网格内分组稀疏化，不应含 NA。
LAT_COL <- "decimalLatitude"               # 纬度列名。
LON_COL <- "decimalLongitude"              # 经度列名。
GRID_ID_COL <- ".step8_grid_id"            # 内部网格编号列名；用于文件内串行网格处理。
TOP_SPECIES_RATIO <- 0.25                  # 稀疏化物种比例；按全局记录数从多到少排序后取前N%物种执行稀疏化，其余直通；范围 (0,1]。

# 需要处理的年份列表；整数向量，每个元素对应一个待处理年份。
YEAR_LIST <- c(2019L, 2020L, 2021L, 2022L, 2023L, 2024L, 2025L)


# 按全局记录数从多到少排序各物种，取前 top_ratio 比例执行稀疏化，其余原样直通写出。
# 返回 list(top = <待稀疏化数据框>, rest = <直通数据框>)。
split_species_by_rank <- function(data, species_col, top_ratio) {
  species_counts <- dplyr::count(
    data, .data[[species_col]], name = ".n_records", sort = TRUE
  )
  n_top <- max(1L, ceiling(nrow(species_counts) * top_ratio))
  top_species <- species_counts[[species_col]][seq_len(n_top)]
  logger::log_info(glue::glue(
    "species_split total_species={nrow(species_counts)}",
    " top_ratio={top_ratio}",
    " top_species={n_top}",
    " passthrough_species={nrow(species_counts) - n_top}"
  ))
  list(
    top  = dplyr::filter(data,  .data[[species_col]] %in% top_species),
    rest = dplyr::filter(data, !.data[[species_col]] %in% top_species)
  )
}

# 检查数据框中是否存在所有必需的列，缺失则抛出错误
validate_required_columns <- function(data, required_columns) {
  missing_columns <- setdiff(required_columns, names(data))

  if (length(missing_columns) > 0L) {
    # 列出缺失的列名并停止执行
    stop(glue::glue(
      "Missing required columns: {paste(missing_columns, collapse = ', ')}"
    ))
  }

  invisible(NULL)
}

# 根据经纬度分配每条记录到固定大小的网格，返回添加了网格编号的数据
assign_grid_cells <- function(
  data,
  lon_col,
  lat_col,
  grid_cell_size_degrees = GRID_CELL_SIZE_DEGREES,
  grid_id_col = GRID_ID_COL
) {
  validate_required_columns(data, c(lon_col, lat_col))

  # 计算经度和纬度的网格索引
  lon_index <- floor(data[[lon_col]] / grid_cell_size_degrees)
  lat_index <- floor(data[[lat_col]] / grid_cell_size_degrees)
  # 生成网格编号，格式为 lon_X_lat_Y
  data[[grid_id_col]] <- as.character(glue::glue("lon_{lon_index}_lat_{lat_index}"))

  data
}

# 在同一位置的重复经纬度中保留 row_id_col 最小的那行，其余行（包括其他字段的不同值）
# 永久丢弃，不做合并或聚合。返回保留的代表点列表和被删除的重复点列表。
collapse_duplicate_coordinates <- function(
  data,
  lon_col,
  lat_col,
  row_id_col = ID_COL
) {
  validate_required_columns(data, c(lon_col, lat_col, row_id_col))

  # 按原始行号排序，确保保留最早的记录
  ranked_order <- order(data[[row_id_col]])
  ranked_data <- data[ranked_order, , drop = FALSE]
  # 生成经纬度坐标键用于去重
  coordinate_key <- paste(
    ranked_data[[lon_col]],
    ranked_data[[lat_col]],
    sep = "\r"
  )
  # 标记去重后保留的记录
  keep_index <- !duplicated(coordinate_key)

  list(
    representatives = ranked_data[keep_index, , drop = FALSE],
    duplicates = ranked_data[!keep_index, , drop = FALSE]
  )
}

# 调用 spThin 稀疏化函数，返回保留的坐标（结果最多的那组）
run_spthin <- function(
  data,
  species_col,
  lat_col,
  lon_col,
  thin_distance_km,
  reps,
  verbose = FALSE
) {
  # 调用 spThin::thin 执行空间稀疏化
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
  # 若返回结果为空，返回空数据框
  if (length(thinned_results) == 0L) {
    return(data.frame(Longitude = numeric(), Latitude = numeric()))
  }

  # 从所有重复中选择保留点最多的一组
  kept_counts <- purrr::map_int(thinned_results, nrow)
  thinned_results[[which.max(kept_counts)]]
}

# 从代表点中筛选出被 spThin 保留的点，返回保留后的代表点集合
pick_thinned_representatives <- function(
  representatives,
  thinned_coordinates,
  lon_col,
  lat_col
) {
  # 若稀疏后无点保留，返回空数据框
  if (nrow(thinned_coordinates) == 0L) {
    return(representatives[0, , drop = FALSE])
  }

  # 将 spThin 输出列名（Longitude/Latitude）统一为输入列名，再取唯一坐标
  if (all(c("Longitude", "Latitude") %in% names(thinned_coordinates))) {
    coord_lookup <- dplyr::rename(
      thinned_coordinates,
      !!lon_col := "Longitude",
      !!lat_col := "Latitude"
    )
  } else {
    coord_lookup <- thinned_coordinates
  }
  coord_lookup <- dplyr::distinct(coord_lookup, .data[[lon_col]], .data[[lat_col]])

  # 按 numeric 等值匹配，从代表点中筛选出被保留的点
  result <- dplyr::semi_join(representatives, coord_lookup, by = c(lon_col, lat_col))

  # 防御性断言：确保 semi_join 成功恢复了所有 thinned_coordinates 的行
  # 若行数不匹配，说明坐标精度或数值变换破坏了回拼前提条件
  if (nrow(result) != nrow(coord_lookup)) {
    stop(glue::glue(
      "FATAL: spThin join mismatch in pick_thinned_representatives: ",
      "expected_rows={nrow(coord_lookup)} but semi_join recovered={nrow(result)}. ",
      "This indicates coordinate precision loss or rounding in the thinning pipeline."
    ))
  }

  result
}

# 处理单一 (网格, 物种) 子集：先折叠同坐标重复点，再执行 spThin 稀疏化，返回处理统计
process_species_data <- function(
  species_data,
  grid_id,
  species_value,
  lat_col,
  lon_col,
  thin_distance_km = THIN_DISTANCE_KM,
  reps = THIN_REPS,
  thin_runner = run_spthin,
  row_id_col = ID_COL,
  species_col = SPECIES_COL,
  species_index = NULL,
  total_species = NULL
) {
  input_rows <- nrow(species_data)

  # 先折叠同一物种内完全相同的坐标
  collapsed <- collapse_duplicate_coordinates(
    species_data,
    lon_col = lon_col,
    lat_col = lat_col,
    row_id_col = row_id_col
  )
  representatives <- collapsed$representatives
  duplicate_deleted <- nrow(collapsed$duplicates)

  # 若代表点少于 2 个，跳过 spThin 稀疏化
  if (nrow(representatives) < 2L) {
    kept_data <- representatives
    spthin_deleted <- 0L
  } else {
    # 调用 spThin 进行稀疏化（每次仅含单一物种）
    thinned_coordinates <- thin_runner(
      representatives,
      species_col = species_col,
      lat_col = lat_col,
      lon_col = lon_col,
      thin_distance_km = thin_distance_km,
      reps = reps
    )
    # 筛选稀疏后保留的代表点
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

  sp_progress <- if (!is.null(species_index) && !is.null(total_species)) {
    glue::glue("[{species_index}/{total_species}] ")
  } else {
    ""
  }
  logger::log_info(glue::glue(
    "  {sp_progress}species grid_id={grid_id} species={species_value}",
    "   input_rows={input_rows}",
    "   total_deleted={deleted_rows}",
    "   delete_ratio={round(delete_ratio * 100, 2)}%"
  ))

  list(
    data = kept_data,
    input_rows = input_rows,
    deleted_rows = deleted_rows,
    duplicate_deleted = duplicate_deleted,
    spthin_deleted = spthin_deleted
  )
}

# 处理单个网格内的数据：按 species 分组后逐物种稀疏化，汇总统计并记录日志
process_grid_data <- function(
  grid_data,
  grid_id,
  lat_col,
  lon_col,
  thin_distance_km = THIN_DISTANCE_KM,
  reps = THIN_REPS,
  thin_runner = run_spthin,
  max_deletion_ratio = MAX_DELETION_RATIO,
  species_col = SPECIES_COL,
  row_id_col = ID_COL
) {
  input_rows <- nrow(grid_data)

  # 按物种拆分，对每个 (网格, 物种) 子集独立稀疏化
  species_groups <- dplyr::group_split(
    dplyr::arrange(grid_data, .data[[species_col]]),
    .data[[species_col]]
  )
  n_species <- length(species_groups)
  processed_species <- purrr::imap(species_groups, function(sp_rows, sp_idx) {
    current_species <- sp_rows[[species_col]][[1L]]
    process_species_data(
      sp_rows,
      grid_id = grid_id,
      species_value = current_species,
      lat_col = lat_col,
      lon_col = lon_col,
      thin_distance_km = thin_distance_km,
      reps = reps,
      thin_runner = thin_runner,
      row_id_col = row_id_col,
      species_col = species_col,
      species_index = sp_idx,
      total_species = n_species
    )
  })

  # 合并所有物种处理后的数据并汇总统计
  kept_data <- dplyr::bind_rows(purrr::map(processed_species, "data"))
  duplicate_deleted <- as.integer(sum(purrr::map_int(processed_species, "duplicate_deleted")))
  spthin_deleted <- as.integer(sum(purrr::map_int(processed_species, "spthin_deleted")))
  deleted_rows <- as.integer(duplicate_deleted + spthin_deleted)
  delete_ratio <- if (input_rows == 0L) 0 else deleted_rows / input_rows
  species_count <- length(species_groups)

  # 生成网格处理日志信息
  grid_msg <- glue::glue(
    "grid_id={grid_id} input_rows={input_rows}",
    " species_count={species_count}",
    " duplicate_deleted={duplicate_deleted}",
    " spthin_deleted={spthin_deleted}",
    " total_deleted={deleted_rows}",
    " delete_ratio={round(delete_ratio * 100, 2)}%"
  )
  # 根据删除比例决定日志级别：超过阈值则警告，否则信息
  if (input_rows > 0L && delete_ratio > max_deletion_ratio) {
    logger::log_warn(grid_msg)
  } else {
    logger::log_info(grid_msg)
  }

  list(
    data = kept_data,
    input_rows = input_rows,
    deleted_rows = deleted_rows,
    delete_ratio = delete_ratio
  )
}

# 按网格编号逐个处理单个文件中的所有数据：物种预筛选、分配网格、逐网格稀疏化、合并结果
process_file_data_by_grid <- function(
  data,
  species_col = SPECIES_COL,
  lat_col,
  lon_col,
  grid_cell_size_degrees = GRID_CELL_SIZE_DEGREES,
  thin_distance_km = THIN_DISTANCE_KM,
  reps = THIN_REPS,
  thin_runner = run_spthin,
  max_deletion_ratio = MAX_DELETION_RATIO,
  top_species_ratio = TOP_SPECIES_RATIO
) {
  validate_required_columns(data, c(lat_col, lon_col, ID_COL, species_col))

  # 检查数据中是否已存在内部保留列名
  reserved_columns <- c(GRID_ID_COL)
  present_reserved_columns <- intersect(reserved_columns, names(data))
  if (length(present_reserved_columns) > 0L) {
    stop(glue::glue(
      "Input data already contains reserved internal column: ",
      "{paste(present_reserved_columns, collapse = ', ')}"
    ))
  }

  # 按全局记录数拆分：前 top_species_ratio 比例执行稀疏化，其余直通写出
  species_split <- split_species_by_rank(
    data, species_col = species_col, top_ratio = top_species_ratio
  )
  top_data  <- species_split$top
  rest_data <- species_split$rest

  # 为 top_data 中每条记录分配网格编号
  data_with_grid <- assign_grid_cells(
    top_data,
    lon_col = lon_col,
    lat_col = lat_col,
    grid_cell_size_degrees = grid_cell_size_degrees,
    grid_id_col = GRID_ID_COL
  )

  # 按网格编号排序后分组，保证串行处理顺序一致
  grid_groups <- dplyr::group_split(
    dplyr::arrange(data_with_grid, .data[[GRID_ID_COL]]),
    .data[[GRID_ID_COL]]
  )
  # 处理 top_data 为空的情况：直接写出 rest_data
  if (length(grid_groups) == 0L) {
    output_data <- dplyr::arrange(
      dplyr::bind_rows(
        dplyr::select(data_with_grid, -dplyr::any_of(reserved_columns)),
        rest_data
      ),
      .data[[ID_COL]]
    )
    return(list(
      data = output_data,
      input_rows = nrow(data),
      deleted_rows = 0L,
      delete_ratio = 0,
      grid_count = 0L
    ))
  }

  n_grids <- length(grid_groups)
  logger::log_info(glue::glue("grid_count_to_process {n_grids}"))

  # 逐个网格执行稀疏化处理
  processed_grids <- purrr::imap(grid_groups, function(grid_rows, grid_idx) {
    current_grid_id <- grid_rows[[GRID_ID_COL]][[1L]]
    logger::log_info(glue::glue(
      "[{grid_idx}/{n_grids}] start grid_id={current_grid_id}"
    ))
    process_grid_data(
      grid_rows,
      grid_id = current_grid_id,
      lat_col = lat_col,
      lon_col = lon_col,
      thin_distance_km = thin_distance_km,
      reps = reps,
      thin_runner = thin_runner,
      max_deletion_ratio = max_deletion_ratio,
      species_col = species_col
    )
  })

  # 合并所有网格处理后的数据，并追加直通物种（原样写出）
  thinned_data <- dplyr::bind_rows(purrr::map(processed_grids, "data"))
  output_data <- dplyr::bind_rows(thinned_data, rest_data)
  # 按 id 列恢复原始行顺序，再移除所有内部列
  output_data <- dplyr::arrange(output_data, .data[[ID_COL]])
  output_data <- dplyr::select(output_data, -dplyr::any_of(reserved_columns))

  # 删除统计仅计 top_data 的稀疏化损耗；rest_data 原样写出不计入
  deleted_rows <- as.integer(nrow(top_data) - nrow(thinned_data))
  delete_ratio <- if (nrow(top_data) == 0L) 0 else deleted_rows / nrow(top_data)

  list(
    data = output_data,
    input_rows = nrow(data),
    deleted_rows = deleted_rows,
    delete_ratio = delete_ratio,
    grid_count = length(grid_groups)
  )
}

# 按 YEAR_LIST 构造输入文件路径列表，按年份顺序返回；若任一文件不存在则报错
list_input_files <- function(
  input_dir = INPUT_DIR,
  year_list = YEAR_LIST
) {
  # 检查输入目录是否存在
  if (!dir.exists(input_dir)) {
    stop(glue::glue("Input directory does not exist: {input_dir}"))
  }

  # 按年份构造预期文件路径（文件名格式：global_<year>.parquet）
  input_files <- file.path(input_dir, paste0("global_", year_list, ".parquet"))

  # 检查每个预期文件是否存在，若有缺失则一次性报错
  missing_files <- input_files[!file.exists(input_files)]
  if (length(missing_files) > 0L) {
    stop(glue::glue(
      "Missing input parquet files for year(s): ",
      "{paste(year_list[!file.exists(input_files)], collapse = ', ')}\n",
      "Expected paths:\n{paste(missing_files, collapse = '\n')}"
    ))
  }

  input_files
}

# 处理单个输入文件：读取、验证、按网格稀疏化、写入输出，记录详细日志
process_input_file <- function(
  input_file,
  output_dir = OUTPUT_DIR,
  grid_cell_size_degrees = GRID_CELL_SIZE_DEGREES,
  thin_distance_km = THIN_DISTANCE_KM,
  reps = THIN_REPS,
  max_deletion_ratio = MAX_DELETION_RATIO,
  thin_runner = run_spthin,
  top_species_ratio = TOP_SPECIES_RATIO
) {
  # 记录文件处理开始
  logger::log_info(glue::glue("start_file input_file={input_file}"))

  # 读取 parquet 文件（返回 tibble），只保留四个核心列
  input_data <- arrow::read_parquet(input_file)
  input_data <- dplyr::select(input_data, dplyr::all_of(c(ID_COL, SPECIES_COL, LAT_COL, LON_COL)))
  # 验证必需的 id、species 和经纬度列
  validate_required_columns(input_data, c(ID_COL, SPECIES_COL, LAT_COL, LON_COL))

  # 按网格执行稀疏化处理
  processed_result <- process_file_data_by_grid(
    input_data,
    species_col = SPECIES_COL,
    lat_col = LAT_COL,
    lon_col = LON_COL,
    grid_cell_size_degrees = grid_cell_size_degrees,
    thin_distance_km = thin_distance_km,
    reps = reps,
    max_deletion_ratio = max_deletion_ratio,
    thin_runner = thin_runner,
    top_species_ratio = top_species_ratio
  )
  # 记录文件处理状态：输入行数和网格数
  logger::log_info(glue::glue(
    "file_input input_file={input_file}\n",
    " input_rows={nrow(input_data)}\n",
    " grid_count={processed_result$grid_count}"
  ))

  # 生成输出文件路径（输入文件名去掉 .parquet 后缀后加 _index.parquet），写入 parquet（若已存在则覆盖）
  output_file <- file.path(output_dir, sub("\\.parquet$", "_index.parquet", basename(input_file)))
  dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)
  arrow::write_parquet(processed_result$data, output_file)

  # 记录文件输出统计：输出行数、删除行数、删除比例
  file_out_msg <- glue::glue(
    "file_output input_file={input_file}\n",
    " output_rows={nrow(processed_result$data)}\n",
    " deleted_rows={processed_result$deleted_rows}\n",
    " deletion_ratio={round(processed_result$delete_ratio * 100, 2)}%\n",
    " output_file={output_file}"
  )
  # 根据删除比例决定日志级别
  if (nrow(input_data) > 0L && processed_result$delete_ratio > max_deletion_ratio) {
    logger::log_warn(file_out_msg)
  } else {
    logger::log_info(file_out_msg)
  }

  invisible(processed_result)
}


# 主函数：设置随机种子、记录配置、发现输入文件、逐文件处理、汇总统计

# 设置随机种子确保可重复性
set.seed(RANDOM_SEED)

# 按 YEAR_LIST 构造输入 parquet 文件路径
input_files <- list_input_files()
logger::log_info(glue::glue(
  "discovered_files count={length(input_files)}",
  " years={paste(YEAR_LIST, collapse = ',')}"
))
# 逐文件执行处理
results <- purrr::map(input_files, process_input_file)

# 汇总所有文件的删除统计
total_deleted_rows <- sum(purrr::map_int(results, "deleted_rows"))
logger::log_info(glue::glue(
  "completed files_processed={length(results)}",
  " total_deleted_rows={total_deleted_rows}"
))
