# 模块功能：对年度 GBIF 记录去重，并对选中物种执行空间稀疏化。
# 输入：
#   INPUT_DIR 下的 global_<年份>.parquet。
# 流程：
#   校验记录，随机排序，按物种和截断坐标去重，再按物种排名筛选。
#   对选中物种按网格分组，组内去重后调用 spThin；其余物种不做稀疏化。
#   调度：小组合并为批次，每轮最多处理 WORKERS 个批次。
#   达到大组阈值或超过批次行数上限的组，在主进程中单独处理。
# 注意：
#   稀疏化仅在组内执行，不检查跨网格记录的间距。


library(glue)
library(logger)
library(arrow)
library(dplyr)
library(spThin)

INPUT_DIR <- "sync/step4_clean"  # 年度输入文件目录，相对于工作目录。
OUTPUT_DIR <- "sync/step8_spThin" # 结果文件和日志的输出目录。
LOG_FILENAME <- "step8_spThin.log" # 追加写入的日志文件名。
# 待处理年份，按列表顺序执行。
YEAR_LIST <- c(
  # 2025L, 2024L, 2023L, 2022L, 2021L, 2020L,
  2019L
  # 2018L, 2017L
)
GRID_CELL_SIZE_DEGREES <- 1     # 经纬度网格边长，单位：度。
THIN_DISTANCE_KM <- 0.01         # 传给 spThin 的组内距离阈值，单位：千米。
THIN_REPS <- 100L                # 每组调用 spThin 的重复次数。
LARGE_GROUP_ROWS <- 10000L       # 组行数达到此值时，由主进程单独处理。
WORKERS <- 8L                    # 子进程数；设为 1 时仅使用主进程。
ID_COL <- "id"                   # 记录编号列，值必须唯一且非空。
SPECIES_COL <- "species"         # 物种名称列，不允许缺失值或空白名称。
LAT_COL <- "decimalLatitude"     # 纬度列，单位：度，范围为 [-90, 90]。
LON_COL <- "decimalLongitude"    # 经度列，单位：度，范围为 [-180, 180]。
TOP_SPECIES_RATIO <- 0.5        # 去重后按记录数排名选取的物种比例，数量向上取整。

COORDINATE_PRECISION <- 10e-5    # 分组前坐标向零截断的步长，单位：度。
MAX_DELETION_RATIO <- 0.5        # 选中记录的组内删除比例超过此值时告警。
RANDOM_SEED <- 6L                # 各年度随机排序和各组随机流的起始种子。
PARALLEL_BATCH_ROWS <- LARGE_GROUP_ROWS # 小组合并为批次时的总行数上限。


# 保存随机数算法和种子，返回恢复原状态的函数。
preserve_rng_state <- function() {
  old_kind <- RNGkind()
  had_seed <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  old_seed <- if (had_seed) get(".Random.seed", envir = .GlobalEnv, inherits = FALSE) else NULL
  function() {
    do.call(RNGkind, as.list(old_kind))
    if (had_seed) {
      assign(".Random.seed", old_seed, envir = .GlobalEnv)
    } else if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
      rm(".Random.seed", envir = .GlobalEnv)
    }
    invisible(NULL)
  }
}

# 判断组行数是否达到大组阈值，或超过批次行数上限。
is_isolated_group <- function(rows, large_group_rows, batch_rows) {
  rows >= large_group_rows || rows > batch_rows
}

# 创建可更新的运行状态，初始化进度和删除计数。
# 将未选中物种的记录标记为保留。
init_run_state <- function(data, index) {
  state <- new.env(parent = emptyenv())
  state$keep_mask <- rep(FALSE, nrow(data))
  state$keep_mask[index$passthrough_rows] <- TRUE
  state$selected_rows <- length(index$selected_rows)
  state$passthrough_rows <- length(index$passthrough_rows)
  state$completed_groups <- state$completed_selected_rows <- 0L
  state$total_duplicate_deleted <- state$total_spthin_deleted <- 0L
  state
}

# 将组内保留行写入运行状态，并更新进度和删除计数。
merge_group_result <- function(state, result, group_index, input_rows) {
  state$keep_mask[result$kept_rows] <- TRUE
  state$completed_groups <- group_index
  state$completed_selected_rows <- state$completed_selected_rows + input_rows
  state$total_duplicate_deleted <- state$total_duplicate_deleted + result$duplicate_deleted
  state$total_spthin_deleted <- state$total_spthin_deleted + result$spthin_deleted
  invisible(NULL)
}

# 报告处理完成，返回保留行号、输出行数和两类删除计数。
# 选中记录的删除比例超过阈值时，写入警告日志。
finalize_run <- function(state, max_deletion_ratio, report_progress) {
  kept_rows <- which(state$keep_mask)
  deleted_rows <- state$total_duplicate_deleted + state$total_spthin_deleted
  selected_delete_ratio <- if (state$selected_rows == 0L) 0 else deleted_rows / state$selected_rows
  report_progress("complete")
  if (selected_delete_ratio > max_deletion_ratio) {
    logger::log_warn(glue::glue(
      "Selected records: {state$selected_rows}\n",
      "Deleted selected records: {deleted_rows}\n",
      "Selected delete ratio: {selected_delete_ratio}"
    ))
  }
  list(kept_rows = kept_rows, output_rows = length(kept_rows),
       duplicate_deleted = state$total_duplicate_deleted,
       spthin_deleted = state$total_spthin_deleted)
}

# 从指定种子生成各组的 L'Ecuyer-CMRG 随机流。
# 按组序号返回随机状态，退出时恢复调用前的随机状态。
build_group_rng_states <- function(group_count, random_seed = RANDOM_SEED) {
  if (group_count == 0L) return(list())
  restore_rng <- preserve_rng_state()
  on.exit(restore_rng(), add = TRUE)
  RNGkind("L'Ecuyer-CMRG", "Inversion", "Rejection")
  set.seed(random_seed)
  states <- vector("list", group_count)
  states[[1L]] <- get(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  if (group_count > 1L) {
    for (group_index in seq.int(2L, group_count)) {
      states[[group_index]] <- parallel::nextRNGStream(states[[group_index - 1L]])
    }
  }
  states
}

# 按组顺序生成批次，不拆分组。
# 达到大组阈值或超过批次上限的组单独成批；其余组按行数合并。
build_parallel_batches <- function(groups, large_group_rows = LARGE_GROUP_ROWS,
                                    batch_rows = PARALLEL_BATCH_ROWS) {
  batches <- vector("list", nrow(groups))
  batch_count <- 0L
  current <- integer(min(nrow(groups), batch_rows))
  current_count <- current_rows <- 0L
  for (group_index in seq_len(nrow(groups))) {
    rows <- groups$input_rows[[group_index]]
    isolated <- is_isolated_group(rows, large_group_rows, batch_rows)
    if (current_count > 0L &&
        (isolated || current_rows + rows > batch_rows)) {
      batch_count <- batch_count + 1L
      batches[[batch_count]] <- current[seq_len(current_count)]
      current_count <- current_rows <- 0L
    }
    if (isolated) {
      batch_count <- batch_count + 1L
      batches[[batch_count]] <- as.integer(group_index)
    } else {
      current_count <- current_count + 1L
      current[[current_count]] <- as.integer(group_index)
      current_rows <- current_rows + rows
    }
  }
  if (current_count > 0L) {
    batch_count <- batch_count + 1L
    batches[[batch_count]] <- current[seq_len(current_count)]
  }
  batches[seq_len(batch_count)]
}

# 创建 PSOCK 子进程，设置工作目录和排序区域，并加载本脚本。
# 初始化失败时关闭已创建的子进程。
create_step8_cluster <- function(workers,
                                 module_file = "datapreparation/step8_spThin.R") {
  root <- normalizePath(getwd(), mustWork = TRUE)
  module_file <- normalizePath(module_file, mustWork = TRUE)
  cluster <- parallel::makePSOCKcluster(as.integer(workers), rscript_args = "--vanilla")
  initialized <- FALSE
  on.exit({
    if (!initialized) try(parallel::stopCluster(cluster), silent = TRUE)
  }, add = TRUE)
  # 将启动函数绑定到基础环境，避免携带当前函数环境。
  bootstrap <- eval(quote(function(root, module_file) {
    setwd(root)
    Sys.setlocale("LC_COLLATE", "C")
    suppressPackageStartupMessages(source(module_file, local = .GlobalEnv, encoding = "UTF-8"))
    Sys.getpid()
  }), envir = baseenv())
  parallel::clusterCall(cluster, bootstrap, root, module_file)
  initialized <- TRUE
  cluster
}

# 按任务顺序处理各组，处理前设置该组的随机状态。
# 返回组结果、组序号和进程编号；失败时补充组、网格和物种信息。
run_spthin_batch <- function(task, settings) {
  restore_rng <- preserve_rng_state()
  on.exit(restore_rng(), add = TRUE)
  RNGkind("L'Ecuyer-CMRG", "Inversion", "Rejection")
  results <- vector("list", length(task))
  for (task_index in seq_along(task)) {
    group <- task[[task_index]]
    assign(".Random.seed", group$rng_state, envir = .GlobalEnv)
    result <- tryCatch(
      process_species_data(
        group$data,
        lat_col = settings$lat_col, lon_col = settings$lon_col,
        thin_distance_km = settings$thin_distance_km, reps = settings$reps,
        thin_runner = settings$thin_runner, row_id_col = settings$row_id_col,
        species_col = settings$species_col, source_rows = group$source_rows
      ),
      error = function(error) {
        stop("Failed spThin group ", group$group_index, " (", group$grid_id,
             ", ", group$species, "): ", conditionMessage(error), call. = FALSE)
      }
    )
    result$group_index <- group$group_index
    result$worker_pid <- Sys.getpid()
    results[[task_index]] <- result
  }
  results
}

# 对选中物种按网格分组，分批执行稀疏化，汇总保留行号和删除计数。
# 单独成批的组由主进程处理；其余批次在子进程间分配。
# 每轮全部完成后再处理下一轮；无子进程时在主进程中顺序执行。
# 各组使用预先分配的随机流，避免任务分配改变随机状态。
process_file_data_by_grid <- function(data, species_col = SPECIES_COL,
                                      lat_col = LAT_COL, lon_col = LON_COL,
                                      grid_cell_size_degrees = GRID_CELL_SIZE_DEGREES,
                                      thin_distance_km = THIN_DISTANCE_KM,
                                      reps = THIN_REPS, thin_runner = run_spthin,
                                      max_deletion_ratio = MAX_DELETION_RATIO,
                                      top_species_ratio = TOP_SPECIES_RATIO,
                                      row_id_col = ID_COL,
                                      large_group_rows = LARGE_GROUP_ROWS,
                                      progress_callback = NULL,
                                      workers = 1L, random_seed = RANDOM_SEED,
                                      parallel_batch_rows = PARALLEL_BATCH_ROWS,
                                      year = NA_integer_) {
  restore_rng <- preserve_rng_state()
  on.exit(restore_rng(), add = TRUE)
  index <- build_group_index(data, species_col, lat_col, lon_col,
                             grid_cell_size_degrees, top_species_ratio)
  groups <- index$groups
  total_groups <- nrow(groups)
  rng_states <- build_group_rng_states(total_groups, random_seed)
  batches <- build_parallel_batches(groups, large_group_rows, parallel_batch_rows)
  state <- init_run_state(data, index)
  index$selected_rows <- index$passthrough_rows <- NULL
  report_progress <- function(phase, group_index = state$completed_groups,
                              grid_id = NA_character_, species = NA_character_,
                              input_rows = 0L, worker_pid = NA_integer_) {
    event <- list(phase = phase, group_index = group_index, total_groups = total_groups,
                  grid_id = grid_id, species = species, input_rows = input_rows,
                  completed_groups = state$completed_groups,
                  completed_selected_rows = state$completed_selected_rows,
                  selected_rows = state$selected_rows,
                  duplicate_deleted = state$total_duplicate_deleted,
                  spthin_deleted = state$total_spthin_deleted, worker_pid = worker_pid,
                  workers = workers, rng_mode = "L'Ecuyer-CMRG per group")
    if (!is.null(progress_callback)) progress_callback(event)
    invisible(NULL)
  }
  report_progress("indexed")
  logger::log_info(glue::glue(
    "Data indexing completed\n",
    "Input records               : {nrow(data)}\n",
    "Records selected for thinning: {state$selected_rows}\n",
    "Records kept without thinning: {state$passthrough_rows}\n",
    "Selected species            : {index$selected_species}\n",
    "Total species               : {index$total_species}\n",
    "Grid cells                  : {index$grid_count}\n",
    "Total groups                : {total_groups}\n",
    "Workers                     : {workers}\n",
    "Random number method        : L'Ecuyer-CMRG per group"
  ))
  # 集中设置组处理参数，供主进程和子进程调用。
  settings <- list(row_id_col = row_id_col, species_col = species_col,
                   lat_col = lat_col, lon_col = lon_col,
                   thin_distance_km = thin_distance_km, reps = reps, thin_runner = thin_runner)
  worker_settings <- settings
  worker_batch_runner <- run_spthin_batch
  environment(worker_batch_runner) <- .GlobalEnv
  if (identical(thin_runner, run_spthin)) {
    worker_native_runner <- run_spthin
    environment(worker_native_runner) <- .GlobalEnv
    worker_settings$thin_runner <- worker_native_runner
  }
  cluster <- NULL
  on.exit({
    if (!is.null(cluster)) try(parallel::stopCluster(cluster), silent = TRUE)
  }, add = TRUE)
  if (total_groups > 0L && workers > 1L) cluster <- create_step8_cluster(workers)
  batch_position <- 1L
  while (batch_position <= length(batches)) {
    first_indices <- batches[[batch_position]]
    first_rows <- groups$input_rows[[first_indices[[1L]]]]
    isolated <- length(first_indices) == 1L &&
      is_isolated_group(first_rows, large_group_rows, parallel_batch_rows)
    in_main <- isolated || is.null(cluster)
    if (isolated) {
      # 单独处理该组前，在主进程和子进程中执行垃圾回收。
      if (!is.null(cluster)) parallel::clusterCall(cluster, gc, verbose = FALSE)
      gc(verbose = FALSE)
      wave_positions <- batch_position
    } else {
      wave_positions <- integer(workers)
      wave_count <- 0L
      candidate <- batch_position
      while (candidate <= length(batches) && wave_count < workers) {
        candidate_indices <- batches[[candidate]]
        candidate_rows <- groups$input_rows[[candidate_indices[[1L]]]]
        if (length(candidate_indices) == 1L &&
            is_isolated_group(candidate_rows, large_group_rows, parallel_batch_rows)) break
        wave_count <- wave_count + 1L
        wave_positions[[wave_count]] <- candidate
        candidate <- candidate + 1L
      }
      wave_positions <- wave_positions[seq_len(wave_count)]
    }
    # 仅为本轮批次构建任务，限制同时持有的数据量。
    tasks <- vector("list", length(wave_positions))
    for (wave_index in seq_along(wave_positions)) {
      group_indices <- batches[[wave_positions[[wave_index]]]]
      task <- vector("list", length(group_indices))
      for (task_index in seq_along(group_indices)) {
        group_index <- group_indices[[task_index]]
        grid_id <- groups$grid_id[[group_index]]
        species <- groups$species[[group_index]]
        input_rows <- groups$input_rows[[group_index]]
        report_progress("group_start", group_index, grid_id, species, input_rows,
                        if (in_main) Sys.getpid() else NA_integer_)
        logger::log_info(glue::glue(
          "Processing {group_index}/{total_groups} | Year: {year} | Species: {species}",
          " | Input: {input_rows}"
        ))
        source_rows <- index$row_groups[[group_index]]
        task[[task_index]] <- list(
          group_index = group_index, grid_id = grid_id, species = species,
          data = data[source_rows, c(row_id_col, species_col, lat_col, lon_col), drop = FALSE],
          source_rows = source_rows, rng_state = rng_states[[group_index]]
        )
        # 任务已保存行号和随机状态，此处移除索引中的引用。
        index$row_groups[group_index] <- list(NULL)
        rng_states[group_index] <- list(NULL)
      }
      tasks[[wave_index]] <- task
      rm(task, source_rows)
    }
    if (in_main) {
      wave_results <- lapply(tasks, run_spthin_batch, settings = settings)
    } else {
      wave_results <- parallel::clusterApplyLB(
        cluster, tasks, worker_batch_runner, settings = worker_settings
      )
    }
    rm(tasks)
    # 按输入顺序合并结果，使进度报告保持组序号顺序。
    for (batch_results in wave_results) {
      for (result in batch_results) {
        group_index <- result$group_index
        grid_id <- groups$grid_id[[group_index]]
        species <- groups$species[[group_index]]
        input_rows <- groups$input_rows[[group_index]]
        merge_group_result(state, result, group_index, input_rows)
        report_progress("group_done", group_index, grid_id, species, input_rows, result$worker_pid)
        if (group_index == total_groups || groups$grid_id[[group_index + 1L]] != grid_id) {
          gc(verbose = FALSE)
        }
      }
    }
    rm(wave_results, batch_results, result)
    if (isolated) gc(verbose = FALSE)
    batch_position <- wave_positions[[length(wave_positions)]] + 1L
  }
  finalize_run(state, max_deletion_ratio, report_progress)
}

# 检查必需列，缺列时列出列名并停止处理。
validate_required_columns <- function(data, required_columns) {
  missing_columns <- setdiff(required_columns, names(data))
  if (length(missing_columns) > 0L) {
    stop("Missing required columns: ", paste(missing_columns, collapse = ", "),
         call. = FALSE)
  }
  invisible(NULL)
}

# 检查编号是否唯一且非空，物种名称是否非空。
# 经纬度必须是有限数值，且分别在正负 180 度和正负 90 度内。
validate_input_data <- function(data, id_col = ID_COL, species_col = SPECIES_COL,
                                lat_col = LAT_COL, lon_col = LON_COL) {
  validate_required_columns(data, c(id_col, species_col, lat_col, lon_col))
  ids <- data[[id_col]]
  if (anyNA(ids) || anyDuplicated(ids) ||
      (is.character(ids) && any(!nzchar(trimws(ids))))) {
    stop("Input id must be unique and nonmissing", call. = FALSE)
  }
  species <- data[[species_col]]
  if (anyNA(species) || any(!nzchar(trimws(as.character(species))))) {
    stop("Input species must be nonmissing and nonempty", call. = FALSE)
  }
  for (column in c(lat_col, lon_col)) {
    coordinates <- data[[column]]
    limit <- if (column == lat_col) 90 else 180
    if (!is.numeric(coordinates) || any(!is.finite(coordinates)) ||
        any(abs(coordinates) > limit)) {
      stop("Invalid finite numeric coordinates in ", column, call. = FALSE)
    }
  }
  invisible(NULL)
}

# 按记录数降序排列物种，记录数相同时按物种名称排序。
# 按指定比例选取物种，数量向上取整，返回选中和其余记录的行号。
split_species_by_rank <- function(data, species_col, top_ratio) {
  species_counts <- dplyr::count(data, .data[[species_col]], name = ".n_records")
  total_species <- nrow(species_counts)
  ranked <- order(-species_counts$.n_records,
                  as.character(species_counts[[species_col]]), method = "radix")
  n_top <- ceiling(total_species * top_ratio)
  top_species <- as.character(species_counts[[species_col]][ranked[seq_len(n_top)]])
  selected <- data[[species_col]] %in% top_species
  list(top_species = top_species, selected_rows = which(selected),
       passthrough_rows = which(!selected), total_species = total_species)
}

# 将经纬度除以网格边长并向下取整，组合为网格编号。
assign_grid_cells <- function(data, lon_col, lat_col,
                              grid_cell_size_degrees = GRID_CELL_SIZE_DEGREES) {
  if (nrow(data) == 0L) return(character())
  paste0("lon_", floor(data[[lon_col]] / grid_cell_size_degrees),
         "_lat_", floor(data[[lat_col]] / grid_cell_size_degrees))
}

# 对选中物种建立网格与物种的分组索引，按网格编号和物种名称排序。
# 返回组信息、输入行号，以及选中和未选中记录的索引。
build_group_index <- function(data, species_col = SPECIES_COL,
                              lat_col = LAT_COL, lon_col = LON_COL,
                              grid_cell_size_degrees = GRID_CELL_SIZE_DEGREES,
                              top_species_ratio = TOP_SPECIES_RATIO) {
  ranked <- split_species_by_rank(data, species_col, top_species_ratio)
  selected <- ranked$selected_rows
  grid_ids <- assign_grid_cells(data, lon_col, lat_col, grid_cell_size_degrees)[selected]
  species <- as.character(data[[species_col]][selected])
  ordered <- order(grid_ids, species, method = "radix")
  grid_ids <- grid_ids[ordered]
  species <- species[ordered]
  if (length(ordered) == 0L) {
    groups <- data.frame(group_index = integer(), grid_id = character(),
                         species = character(), input_rows = integer())
    row_groups <- list()
  } else {
    starts <- c(TRUE, grid_ids[-1L] != grid_ids[-length(grid_ids)] |
                  species[-1L] != species[-length(species)])
    group_numbers <- cumsum(starts)
    row_groups <- unname(split(selected[ordered], group_numbers))
    groups <- data.frame(group_index = seq_along(row_groups),
                         grid_id = grid_ids[starts], species = species[starts],
                         input_rows = lengths(row_groups), stringsAsFactors = FALSE)
  }
  list(groups = groups, row_groups = row_groups,
       selected_rows = selected, passthrough_rows = ranked$passthrough_rows,
       selected_species = length(ranked$top_species), total_species = ranked$total_species,
       grid_count = length(unique(groups$grid_id)))
}

# 按记录编号升序排列，对相同经纬度保留首条记录。
# 返回代表记录、组内行号和删除数量。
collapse_duplicate_coordinates <- function(data, lon_col, lat_col, row_id_col = ID_COL) {
  ranked_order <- order(data[[row_id_col]], method = "radix")
  # 保留数值坐标，直接按经纬度组合去重。
  coordinates <- data.frame(longitude = data[[lon_col]][ranked_order],
                            latitude = data[[lat_col]][ranked_order],
                            source_row = ranked_order)
  coordinates <- dplyr::distinct(coordinates, longitude, latitude, .keep_all = TRUE)
  representative_rows <- coordinates$source_row
  list(representatives = data[representative_rows, , drop = FALSE],
       representative_rows = representative_rows,
       duplicate_deleted = nrow(data) - length(representative_rows))
}

# 调用 spThin 重复稀疏化，返回保留点最多的结果。
# 点数相同时取首个结果；没有结果时返回空坐标表。
run_spthin <- function(data, species_col, lat_col, lon_col,
                       thin_distance_km, reps, verbose = FALSE) {
  thinned_results <- spThin::thin(
    loc.data = data, spec.col = species_col, lat.col = lat_col, long.col = lon_col,
    thin.par = thin_distance_km, reps = reps, locs.thinned.list.return = TRUE,
    write.files = FALSE, write.log.file = FALSE, verbose = verbose
  )
  if (length(thinned_results) == 0L) {
    return(data.frame(Longitude = numeric(), Latitude = numeric()))
  }
  best <- thinned_results[[which.max(vapply(thinned_results, nrow, integer(1)))]]
  rm(thinned_results)
  best
}

# 按经纬度匹配稀疏化结果，保留代表记录的原顺序。
# 非空输入对应空结果，或匹配行数与结果行数不符时，停止处理。
pick_thinned_representatives <- function(representatives, thinned_coordinates, lon_col, lat_col) {
  if (all(c("Longitude", "Latitude") %in% names(thinned_coordinates))) {
    coordinates <- thinned_coordinates[c("Longitude", "Latitude")]
    names(coordinates) <- c(lon_col, lat_col)
  } else {
    coordinates <- thinned_coordinates[c(lon_col, lat_col)]
  }
  if (nrow(representatives) > 0L && nrow(coordinates) == 0L) {
    stop("spThin returned empty coordinates for nonempty input", call. = FALSE)
  }
  result <- dplyr::semi_join(representatives, coordinates, by = c(lon_col, lat_col))
  if (nrow(result) != nrow(coordinates)) {
    stop("spThin coordinate join mismatch: unknown or inexact coordinates", call. = FALSE)
  }
  result
}

# 对单个物种网格组去重；代表记录不足两条时跳过稀疏化。
# 将保留记录映射到 source_rows，返回行号和删除计数。
process_species_data <- function(species_data, lat_col, lon_col,
                                 thin_distance_km = THIN_DISTANCE_KM, reps = THIN_REPS,
                                 thin_runner = run_spthin, row_id_col = ID_COL,
                                 species_col = SPECIES_COL,
                                 source_rows = seq_len(nrow(species_data))) {
  collapsed <- collapse_duplicate_coordinates(species_data, lon_col, lat_col, row_id_col)
  representatives <- collapsed$representatives
  if (nrow(representatives) < 2L) {
    representative_indices <- seq_len(nrow(representatives))
  } else {
    coordinates <- thin_runner(representatives, species_col = species_col,
                               lat_col = lat_col, lon_col = lon_col,
                               thin_distance_km = thin_distance_km, reps = reps)
    kept <- pick_thinned_representatives(representatives, coordinates, lon_col, lat_col)
    representative_indices <- match(kept[[row_id_col]], representatives[[row_id_col]])
  }
  kept_rows <- source_rows[collapsed$representative_rows[representative_indices]]
  spthin_deleted <- nrow(representatives) - length(kept_rows)
  list(kept_rows = kept_rows, input_rows = nrow(species_data),
       output_rows = length(kept_rows), duplicate_deleted = collapsed$duplicate_deleted,
       spthin_deleted = spthin_deleted,
       deleted_rows = collapsed$duplicate_deleted + spthin_deleted)
}

# 按源文件行组读取数据，筛选保留行，并将全部字段写入暂存文件。
# 核对字段结构和输出行数后，将暂存文件重命名为目标文件。
# 退出时关闭写入资源；暂存文件仍存在时，保留文件并记录路径。
write_kept_parquet <- function(input_file, kept_rows, output_file,
                               expected_schema = NULL, expected_rows = NULL) {
  source_reader <- arrow::ParquetFileReader$create(input_file)
  schema <- source_reader$GetSchema()
  input_rows <- source_reader$num_rows
  if (!is.null(expected_schema) && !schema$Equals(expected_schema, check_metadata = TRUE)) {
    stop("Source schema changed after thinning input was read", call. = FALSE)
  }
  if (!is.null(expected_rows) && expected_rows != input_rows) {
    stop("Source row count changed after thinning input was read", call. = FALSE)
  }
  if (!is.numeric(kept_rows) || anyNA(kept_rows) || any(!is.finite(kept_rows)) ||
      any(kept_rows != floor(kept_rows)) || any(kept_rows < 1L | kept_rows > input_rows) ||
      anyDuplicated(kept_rows)) {
    stop("kept_rows must contain unique valid input row positions", call. = FALSE)
  }
  output_directory <- dirname(output_file)
  if (!dir.exists(output_directory) &&
      !dir.create(output_directory, recursive = TRUE, showWarnings = FALSE)) {
    stop("Cannot create output directory: ", output_directory, call. = FALSE)
  }
  kept_rows <- sort(kept_rows, method = "radix")
  temporary_file <- tempfile(".step8-write-", tmpdir = output_directory, fileext = ".parquet")
  sink <- writer <- NULL
  on.exit({
    if (!is.null(writer)) try(writer$Close(), silent = TRUE)
    if (!is.null(sink)) try(sink$close(), silent = TRUE)
    if (file.exists(temporary_file)) {
      logger::log_warn("Temporary Parquet file retained\nFile path: {temporary_file}")
    }
  }, add = TRUE)
  sink <- arrow::FileOutputStream$create(temporary_file)
  properties <- arrow::ParquetWriterProperties$create(column_names = schema$names)
  writer <- arrow::ParquetFileWriter$create(schema, sink, properties = properties)
  if (length(kept_rows) == 0L) {
    writer$WriteTable(arrow::Table$create(schema = schema), chunk_size = 1L)
  }
  # 将从 1 开始的源文件行号，转换为行组内从 0 开始的索引。
  source_offset <- 0
  next_position <- 1
  for (row_group in seq_len(source_reader$num_row_groups)) {
    source_group <- source_reader$ReadRowGroup(row_group - 1L)
    group_end <- source_offset + source_group$num_rows
    last_position <- findInterval(group_end, kept_rows)
    if (last_position >= next_position) {
      positions <- kept_rows[seq.int(next_position, last_position)]
      indices <- arrow::Array$create(positions - source_offset - 1, type = arrow::int64())
      selected <- source_group$Take(indices)
      writer$WriteTable(selected, chunk_size = selected$num_rows)
      rm(selected, indices, positions)
      next_position <- last_position + 1
    }
    source_offset <- group_end
    rm(source_group)
  }
  writer$Close()
  writer <- NULL
  sink$close()
  sink <- NULL
  # 逐个读取输出行组并累计行数，限制校验时的数据量。
  reader <- arrow::ParquetFileReader$create(temporary_file)
  if (!reader$GetSchema()$Equals(schema, check_metadata = TRUE)) {
    stop("Written Parquet schema differs from source schema", call. = FALSE)
  }
  validated_rows <- 0
  for (row_group in seq_len(reader$num_row_groups)) {
    checked <- reader$ReadRowGroup(row_group - 1L)
    validated_rows <- validated_rows + checked$num_rows
    rm(checked)
  }
  rm(reader, source_reader)
  gc(verbose = FALSE)
  if (validated_rows != length(kept_rows)) {
    stop("Written Parquet row count differs from kept row count", call. = FALSE)
  }
  if (!file.rename(temporary_file, output_file)) {
    stop("Cannot replace output with validated Parquet file", call. = FALSE)
  }
  list(output_file = output_file, output_rows = length(kept_rows))
}

# 按年份列表生成输入路径，保持指定顺序。
# 目录不存在或文件缺失时停止处理，并列出缺失年份和路径。
list_input_files <- function(input_dir = INPUT_DIR, year_list = YEAR_LIST) {
  if (!dir.exists(input_dir)) stop("Input directory does not exist: ", input_dir, call. = FALSE)
  input_files <- file.path(input_dir, paste0("global_", year_list, ".parquet"))
  missing <- !file.exists(input_files)
  if (any(missing)) {
    stop("Missing input parquet files for years: ", paste(year_list[missing], collapse = ", "),
         "\nExpected paths:\n", paste(input_files[missing], collapse = "\n"), call. = FALSE)
  }
  input_files
}

# 读取并校验编号、物种和经纬度，用指定种子打乱记录顺序。
# 按物种和向零截断的坐标去重，保留随机排序后的首条记录。
# 对选中物种分组稀疏化，再按源行号写出全部字段。
# 返回年度统计和文件路径，删除计数包含分组前的去重。
process_input_file <- function(input_file, output_dir = OUTPUT_DIR,
                               grid_cell_size_degrees = GRID_CELL_SIZE_DEGREES,
                               thin_distance_km = THIN_DISTANCE_KM, reps = THIN_REPS,
                               max_deletion_ratio = MAX_DELETION_RATIO,
                               thin_runner = run_spthin, top_species_ratio = TOP_SPECIES_RATIO,
                               id_col = ID_COL, species_col = SPECIES_COL,
                               lat_col = LAT_COL, lon_col = LON_COL,
                               large_group_rows = LARGE_GROUP_ROWS,
                               progress_callback = NULL,
                               workers = 1L, random_seed = RANDOM_SEED,
                               parallel_batch_rows = PARALLEL_BATCH_ROWS) {
  columns <- c(id_col, species_col, lat_col, lon_col)
  logger::log_info(glue::glue("File processing started\nInput file: {input_file}"))
  reader <- arrow::ParquetFileReader$create(input_file)
  input_schema <- reader$GetSchema()
  input_rows <- reader$num_rows
  rm(reader)
  validate_required_columns(input_schema, columns)
  input_data <- arrow::read_parquet(input_file, col_select = dplyr::all_of(columns))
  if (nrow(input_data) != input_rows) {
    stop("Source row count changed while thinning input was read", call. = FALSE)
  }
  validate_input_data(input_data, id_col, species_col, lat_col, lon_col)
  restore_rng <- preserve_rng_state()
  on.exit(restore_rng(), add = TRUE)
  RNGkind("L'Ecuyer-CMRG", "Inversion", "Rejection")
  set.seed(random_seed)
  source_rows <- sample.int(input_rows)
  keys <- input_data[source_rows, c(species_col, lon_col, lat_col), drop = FALSE]
  keys[c(lon_col, lat_col)] <- lapply(keys[c(lon_col, lat_col)], function(x) {
    scale <- 1 / COORDINATE_PRECISION
    boundary <- round(abs(x) * scale)
    # 用原坐标比较边界，修正缩放和舍入对向零截断的影响。
    sign(x) * (boundary - (abs(x) < boundary / scale))
  })
  source_rows <- source_rows[!duplicated(keys)]
  rm(keys)
  input_data <- input_data[source_rows, , drop = FALSE]
  result <- process_file_data_by_grid(
    input_data, species_col = species_col, lat_col = lat_col, lon_col = lon_col,
    grid_cell_size_degrees = grid_cell_size_degrees, thin_distance_km = thin_distance_km,
    reps = reps, thin_runner = thin_runner, max_deletion_ratio = max_deletion_ratio,
    top_species_ratio = top_species_ratio, row_id_col = id_col,
    large_group_rows = large_group_rows, progress_callback = progress_callback,
    workers = workers, random_seed = random_seed,
    parallel_batch_rows = parallel_batch_rows,
    year = sub("^global_([0-9]{4})\\.parquet$", "\\1", basename(input_file))
  )
  result$kept_rows <- source_rows[result$kept_rows]
  result$input_rows <- input_rows
  result$duplicate_deleted <- result$duplicate_deleted + input_rows - length(source_rows)
  result$deleted_rows <- input_rows - result$output_rows
  result$annual_delete_ratio <- if (input_rows == 0L) 0 else result$deleted_rows / input_rows
  output_file <- file.path(output_dir, basename(input_file))
  rm(input_data, source_rows)
  gc(verbose = FALSE)
  written <- write_kept_parquet(input_file, result$kept_rows, output_file,
                                expected_schema = input_schema, expected_rows = input_rows)
  result$kept_rows <- NULL
  result$input_file <- input_file
  result$output_file <- written$output_file
  gc(verbose = FALSE)
  logger::log_info(glue::glue(
    "Input records  : {input_rows}\n",
    "Output records : {result$output_rows}（{sprintf('%.2f%%', if (input_rows == 0L) 0 else 100 * result$output_rows / input_rows)}）\n",
    "Deleted records: {result$deleted_rows}（{sprintf('%.2f%%', 100 * result$annual_delete_ratio)}）\n",
    "Input files    : {input_file}\n",
    "Output files   : {output_file}"
  ))
  result
}

# 按指定年份顺序处理输入文件，返回各年的处理结果。
# 将日志写入控制台并追加到文件，退出时恢复原日志输出设置。
main <- function(input_dir = INPUT_DIR, output_dir = OUTPUT_DIR, year_list = YEAR_LIST,
                  random_seed = RANDOM_SEED, grid_cell_size_degrees = GRID_CELL_SIZE_DEGREES,
                  thin_distance_km = THIN_DISTANCE_KM, reps = THIN_REPS,
                  top_species_ratio = TOP_SPECIES_RATIO,
                  max_deletion_ratio = MAX_DELETION_RATIO,
                  id_col = ID_COL, species_col = SPECIES_COL,
                  lat_col = LAT_COL, lon_col = LON_COL,
                  large_group_rows = LARGE_GROUP_ROWS,
                  thin_runner = run_spthin, progress_callback = NULL,
                  workers = WORKERS, parallel_batch_rows = PARALLEL_BATCH_ROWS) {
  if (!dir.exists(output_dir) &&
      !dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)) {
    stop("Cannot create output directory: ", output_dir, call. = FALSE)
  }
  log_file <- file.path(output_dir, LOG_FILENAME)
  log_connection <- file(log_file, open = "a")
  close(log_connection)
  # 保存设置调用返回的原输出函数，供退出时恢复。
  original_appender <- logger::log_appender(logger::appender_tee(log_file, append = TRUE))
  on.exit(logger::log_appender(original_appender), add = TRUE)
  logger::log_info("Processing started\nYears   : {paste(year_list, collapse = ',')}\nLog file: {log_file}")
  tryCatch({
    input_files <- list_input_files(input_dir, year_list)
    logger::log_info(glue::glue(
      "Input file search completed\n",
      "Input files found              : {length(input_files)}\n",
      "Years                          : {paste(year_list, collapse = ',')}\n",
      "Random seed                    : {random_seed}\n",
      "Thinning repetitions           : {reps}\n",
      "Minimum distance (km)          : {thin_distance_km}\n",
      "Workers                        : {workers}\n",
      "Record limit per parallel batch: {parallel_batch_rows}"
    ))
    results <- vector("list", length(input_files))
    for (file_index in seq_along(input_files)) {
      results[[file_index]] <- process_input_file(
        input_files[[file_index]], output_dir = output_dir,
        grid_cell_size_degrees = grid_cell_size_degrees, thin_distance_km = thin_distance_km,
        reps = reps, max_deletion_ratio = max_deletion_ratio, thin_runner = thin_runner,
        top_species_ratio = top_species_ratio, id_col = id_col, species_col = species_col,
        lat_col = lat_col, lon_col = lon_col,
        large_group_rows = large_group_rows, progress_callback = progress_callback,
        workers = workers, random_seed = random_seed,
        parallel_batch_rows = parallel_batch_rows
      )
      gc(verbose = FALSE)
    }
    invisible(results)
  }, error = function(error) {
    try(logger::log_error("Processing failed\nError: {message}", message = conditionMessage(error)),
        silent = TRUE)
    stop(error)
  })
}

if (sys.nframe() == 0L) {
  main()
}
