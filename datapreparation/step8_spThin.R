# 用途：对 Step4 年度 GBIF parquet 数据执行原生 spThin 空间稀疏化。
# 流程：四列计算稀疏行号；全年物种排序；有界并行稀疏；逐 row group 回读全列并分批写出。
# 输入：sync/step4_clean/global_<year>.parquet，包含唯一 id、species 和有效经纬度。
# 输出：sync/step8_spThin/global_<year>.parquet，保留源字段、schema 和值，按源行顺序写出。
# 日志：输出目录中的 step8_spThin.log 追加保存主进程日志，同时保留控制台输出。
# 参数：目录、年份、列名、网格边长、稀疏距离、重复次数、物种比例、种子、进程数和批大小。
# 日志文件名由 LOG_FILENAME 配置；日志初始化失败时停止，主入口退出时恢复原日志配置。
# 注意：网格间不协调；未选物种原样保留；同坐标保留最小 id；source() 不启动任务。
# 写出失败时保留暂存文件并记录路径，便于检查部分结果；校验通过后直接覆盖目标文件。
# 计算前后核对源 schema 和行数；全列数据仅保留当前 row group，不转换为 R data.frame。
# 每组按固定序号分配独立 L'Ecuyer-CMRG 随机流，结果不随进程数改变；各年度使用同一种子。
# 大组在主进程独占运行；workers=1 时不启动子进程，全部组在主进程运行。
# 配置参数不做校验，由用户保证取值合理；输入数据和文件仍做校验。
# 参考：https://cran.r-project.org/package=spThin

library(glue)
library(logger)
library(arrow)
library(dplyr)
library(spThin)

INPUT_DIR <- "sync/step4_clean"  # Step4 年度输入目录。
OUTPUT_DIR <- "sync/step8_spThin" # 生产输出目录；测试通过参数覆盖。
LOG_FILENAME <- "step8_spThin.log" # 日志文件名；写入输出目录，每次运行追加。
# 数据处理年份
YEAR_LIST <- c(2025L, 2024L, 2023L, 2022L, 2021L, 2020L, 2019L, 2018L, 2017L)
GRID_CELL_SIZE_DEGREES <- 60     # 固定网格边长，单位：度。
THIN_DISTANCE_KM <- 0.01         # 原生 spThin 最小间距，单位：千米。
THIN_REPS <- 100L                # 每组原生 spThin 重复次数。
LARGE_GROUP_ROWS <- 5000L        # 达到此输入行数的组回收内存后在主进程独占运行。
WORKERS <- 6L                    # 主入口默认 R 进程数；设为 1 时只在主进程运行。
ID_COL <- "id"                   # 唯一记录标识列。
SPECIES_COL <- "species"         # 物种列，不允许空值。
LAT_COL <- "decimalLatitude"     # 纬度列。
LON_COL <- "decimalLongitude"    # 经度列。
TOP_SPECIES_RATIO <- 0.25        # 按记录数排序后选取的物种比例。

MAX_DELETION_RATIO <- 0.5        # 选中记录删除比例告警阈值。
RANDOM_SEED <- 6L                # 每年度固定组随机流的初始种子。
OUTPUT_BATCH_ROWS <- 100000L     # 每次写入单个 Parquet writer 的行数。
ARROW_THREADS <- 1L              # 每个 R 进程的 Arrow 线程数。
PARALLEL_BATCH_ROWS <- 10000L     # 每个并行任务最多携带的输入行数。
PARALLEL_BATCH_GROUPS <- 64L      # 每个并行任务最多携带的独立物种网格组数。


# 保存调用者的 RNG 类型及可选的种子；返回在函数退出时调用的恢复函数。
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

# 超过独占阈值或单任务上限的组，不与其他组组成同一批。
is_isolated_group <- function(rows, large_group_rows, batch_rows) {
  rows >= large_group_rows || rows > batch_rows
}

# 创建可变运行状态；只保存行掩码、计数和各组统计，不复制全年数据。
init_run_state <- function(data, index) {
  state <- new.env(parent = emptyenv())
  state$keep_mask <- rep(FALSE, nrow(data))
  state$keep_mask[index$passthrough_rows] <- TRUE
  state$selected_rows <- length(index$selected_rows)
  state$passthrough_rows <- length(index$passthrough_rows)
  total_groups <- nrow(index$groups)
  state$output_rows <- state$duplicate_deleted <- state$spthin_deleted <- integer(total_groups)
  state$elapsed_seconds <- numeric(total_groups)
  state$completed_groups <- state$completed_selected_rows <- 0L
  state$total_duplicate_deleted <- state$total_spthin_deleted <- 0L
  state
}

# 按组序号合并 run_spthin_batch 的单组结果。
merge_group_result <- function(state, result, group_index, input_rows) {
  state$keep_mask[result$kept_rows] <- TRUE
  state$output_rows[[group_index]] <- result$output_rows
  state$duplicate_deleted[[group_index]] <- result$duplicate_deleted
  state$spthin_deleted[[group_index]] <- result$spthin_deleted
  state$elapsed_seconds[[group_index]] <- result$elapsed_seconds
  state$completed_groups <- group_index
  state$completed_selected_rows <- state$completed_selected_rows + input_rows
  state$total_duplicate_deleted <- state$total_duplicate_deleted + result$duplicate_deleted
  state$total_spthin_deleted <- state$total_spthin_deleted + result$spthin_deleted
  invisible(NULL)
}

# 发出完成事件和完成日志，返回字段顺序固定的运行结果。
finalize_run <- function(data, index, state, max_deletion_ratio,
                         report_progress, workers) {
  groups <- index$groups
  groups$output_rows <- state$output_rows
  groups$duplicate_deleted <- state$duplicate_deleted
  groups$spthin_deleted <- state$spthin_deleted
  groups$elapsed_seconds <- state$elapsed_seconds
  deleted_rows <- state$total_duplicate_deleted + state$total_spthin_deleted
  selected_delete_ratio <- if (state$selected_rows == 0L) 0 else deleted_rows / state$selected_rows
  annual_delete_ratio <- if (nrow(data) == 0L) 0 else deleted_rows / nrow(data)
  report_progress("complete")
  message <- glue::glue(
    "completed input_rows={nrow(data)} output_rows={sum(state$keep_mask)} workers={workers}",
    " deleted_rows={deleted_rows} selected_delete_ratio={selected_delete_ratio}",
    " annual_delete_ratio={annual_delete_ratio} rng_mode=L'Ecuyer-CMRG_per_group"
  )
  if (selected_delete_ratio > max_deletion_ratio) {
    logger::log_warn(message)
  } else {
    logger::log_info(message)
  }
  list(kept_rows = which(state$keep_mask), group_results = groups,
       input_rows = nrow(data), output_rows = sum(state$keep_mask),
       selected_rows = state$selected_rows, passthrough_rows = state$passthrough_rows,
       selected_species = index$selected_species, total_species = index$total_species,
       completed_groups = state$completed_groups,
       completed_selected_rows = state$completed_selected_rows,
       duplicate_deleted = state$total_duplicate_deleted, spthin_deleted = state$total_spthin_deleted,
       deleted_rows = deleted_rows, selected_delete_ratio = selected_delete_ratio,
       annual_delete_ratio = annual_delete_ratio, grid_count = index$grid_count,
       workers = as.integer(workers), rng_mode = "L'Ecuyer-CMRG per group")
}

# 从给定种子生成每个固定组序号的 L'Ecuyer-CMRG 独立流；恢复调用者的 RNG 类型和状态。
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

# 仅返回组序号列表，不包含数据副本。大组独占一项；小组受记录数和组数双重限制。
# 返回顺序必须等于 groups 的顺序；不得把一个科学分组拆开。
build_parallel_batches <- function(groups, large_group_rows = LARGE_GROUP_ROWS,
                                    batch_rows = PARALLEL_BATCH_ROWS,
                                    batch_groups = PARALLEL_BATCH_GROUPS) {
  if (nrow(groups) == 0L) return(list())
  if (anyNA(groups$input_rows) || any(groups$input_rows < 1L) ||
      any(groups$input_rows != floor(groups$input_rows)) ||
      !identical(as.integer(groups$group_index), seq_len(nrow(groups)))) {
    stop("groups must contain ordered consecutive indices and positive input counts", call. = FALSE)
  }
  batches <- vector("list", nrow(groups))
  batch_count <- 0L
  current <- integer(min(batch_groups, nrow(groups)))
  current_count <- current_rows <- 0L
  for (group_index in seq_len(nrow(groups))) {
    rows <- groups$input_rows[[group_index]]
    isolated <- is_isolated_group(rows, large_group_rows, batch_rows)
    if (current_count > 0L &&
        (isolated || current_count == batch_groups || current_rows + rows > batch_rows)) {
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

# 创建干净的 PSOCK 进程；使用 --vanilla，并在每个进程加载本模块定义。
# 每个进程设置 C 排序和 Arrow 单线程；不传入全年数据或主进程回调。
create_step8_cluster <- function(workers,
                                 module_file = "datapreparation/step8_spThin.R") {
  root <- normalizePath(getwd(), mustWork = TRUE)
  module_file <- normalizePath(module_file, mustWork = TRUE)
  cluster <- parallel::makePSOCKcluster(as.integer(workers), rscript_args = "--vanilla")
  initialized <- FALSE
  on.exit({
    if (!initialized) try(parallel::stopCluster(cluster), silent = TRUE)
  }, add = TRUE)
  # bootstrap 在 base 环境定义，传输内容只有路径；模块在 worker 全局环境独立加载。
  bootstrap <- eval(quote(function(root, module_file) {
    setwd(root)
    Sys.setlocale("LC_COLLATE", "C")
    Sys.setenv(ARROW_NUM_THREADS = "1")
    suppressPackageStartupMessages(source(module_file, local = .GlobalEnv, encoding = "UTF-8"))
    arrow::set_cpu_count(get("ARROW_THREADS", envir = .GlobalEnv))
    Sys.getpid()
  }), envir = baseenv())
  parallel::clusterCall(cluster, bootstrap, root, module_file)
  initialized <- TRUE
  cluster
}

# task 是组描述列表，每项含 group_index、grid_id、species、data、source_rows、rng_state。
# settings 仅含列名、距离、重复次数和 thin_runner，不包含全年对象或回调。
# 逐组设置对应 RNG 流并调用 process_species_data；恢复原 RNG，返回统计与 kept_rows。
# 每项结果还含 group_index、elapsed_seconds、worker_pid；任何失败注明组编号并抛错。
run_spthin_batch <- function(task, settings) {
  restore_rng <- preserve_rng_state()
  on.exit(restore_rng(), add = TRUE)
  RNGkind("L'Ecuyer-CMRG", "Inversion", "Rejection")
  results <- vector("list", length(task))
  for (task_index in seq_along(task)) {
    group <- task[[task_index]]
    assign(".Random.seed", group$rng_state, envir = .GlobalEnv)
    started <- proc.time()[["elapsed"]]
    result <- tryCatch(
      process_species_data(
        group$data, group$grid_id, group$species,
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
    result$elapsed_seconds <- proc.time()[["elapsed"]] - started
    result$worker_pid <- Sys.getpid()
    results[[task_index]] <- result
  }
  results
}

# 逐波处理全部组；保留一个全年 keep_mask，并预分配 group_results 的统计向量。
# workers=1 时不创建 cluster，全部任务在主进程运行；大组总在主进程独占运行。
# 只创建至多 workers 个小任务的数据载荷；clusterApplyLB 只接收 run_spthin_batch 和小载荷。
# 每波返回后主进程按固定组序号合并；不可向 worker 发送回调闭包。
# 使用固定组顺序的种子流，独立于 worker 数量与调度；每个文件以 random_seed 初始化。
# progress_callback(event) 接收 phase、group_index、total_groups、grid_id、species、input_rows、
# completed_groups、completed_selected_rows、duplicate_deleted、spthin_deleted 等字段。
# 返回 kept_rows、group_results、各类计数、selected_delete_ratio、annual_delete_ratio、grid_count。
# group_results 列：group_index、grid_id、species、input_rows、output_rows、duplicate_deleted、
# spthin_deleted、elapsed_seconds。不得返回全年数据或分组数据副本。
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
                                      parallel_batch_groups = PARALLEL_BATCH_GROUPS) {
  validate_input_data(data, row_id_col, species_col, lat_col, lon_col)
  restore_rng <- preserve_rng_state()
  on.exit(restore_rng(), add = TRUE)
  index <- build_group_index(data, species_col, lat_col, lon_col,
                             grid_cell_size_degrees, top_species_ratio)
  groups <- index$groups
  total_groups <- nrow(groups)
  rng_states <- build_group_rng_states(total_groups, random_seed)
  batches <- build_parallel_batches(groups, large_group_rows,
                                    parallel_batch_rows, parallel_batch_groups)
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
    "indexed input_rows={nrow(data)} selected_rows={state$selected_rows}",
    " passthrough_rows={state$passthrough_rows} selected_species={index$selected_species}",
    " total_species={index$total_species} grid_count={index$grid_count}",
    " total_groups={total_groups} workers={workers} rng_mode=L'Ecuyer-CMRG_per_group"
  ))
  # 只有这些标量设置和有界任务载荷可发送给 worker；主进程回调不进入 settings。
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
      # 所有上一波结果已经合并，空闲 worker 回收内存后才启动独占大组。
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
    # 每波只实体化至多 workers 个小任务；大组波只含主进程的一个完整组。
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
          "group_start group={group_index}/{total_groups} grid_id={grid_id}",
          " species={species} input_rows={input_rows} workers={workers}",
          " completed_groups={state$completed_groups} completed_selected_rows={state$completed_selected_rows}"
        ))
        source_rows <- index$row_groups[[group_index]]
        task[[task_index]] <- list(
          group_index = group_index, grid_id = grid_id, species = species,
          data = data[source_rows, c(row_id_col, species_col, lat_col, lon_col), drop = FALSE],
          source_rows = source_rows, rng_state = rng_states[[group_index]]
        )
        # 行号和 RNG 状态已经归任务持有，不保留第二个长期引用。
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
    # clusterApplyLB 的返回列表保持任务输入顺序；逐组按固定序号合并，不按完成时间合并。
    for (batch_results in wave_results) {
      for (result in batch_results) {
        group_index <- result$group_index
        grid_id <- groups$grid_id[[group_index]]
        species <- groups$species[[group_index]]
        input_rows <- groups$input_rows[[group_index]]
        merge_group_result(state, result, group_index, input_rows)
        report_progress("group_done", group_index, grid_id, species, input_rows, result$worker_pid)
        logger::log_info(glue::glue(
          "group_done group={group_index}/{total_groups} grid_id={grid_id}",
          " species={species} output_rows={result$output_rows} worker_pid={result$worker_pid}",
          " duplicate_deleted={result$duplicate_deleted} spthin_deleted={result$spthin_deleted}",
          " elapsed_seconds={round(result$elapsed_seconds, 3)}",
          " completed_groups={state$completed_groups} completed_selected_rows={state$completed_selected_rows}"
        ))
        if (group_index == total_groups || groups$grid_id[[group_index + 1L]] != grid_id) {
          gc(verbose = FALSE)
        }
      }
    }
    rm(wave_results, batch_results, result)
    if (isolated) gc(verbose = FALSE)
    batch_position <- wave_positions[[length(wave_positions)]] + 1L
  }
  finalize_run(data, index, state, max_deletion_ratio, report_progress, workers)
}

# 校验列是否存在；仅检查结构，不读取额外列。
validate_required_columns <- function(data, required_columns) {
  missing_columns <- setdiff(required_columns, names(data))
  if (length(missing_columns) > 0L) {
    stop("Missing required columns: ", paste(missing_columns, collapse = ", "),
         call. = FALSE)
  }
  invisible(NULL)
}

# 校验唯一 id、物种以及有限且合法的经纬度；不丢弃异常行。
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

# 返回 top_species、selected_rows、passthrough_rows、total_species，均不含数据子表。
split_species_by_rank <- function(data, species_col, top_ratio) {
  validate_required_columns(data, species_col)
  species_counts <- dplyr::count(data, .data[[species_col]], name = ".n_records")
  total_species <- nrow(species_counts)
  ranked <- order(-species_counts$.n_records,
                  as.character(species_counts[[species_col]]), method = "radix")
  n_top <- if (total_species == 0L) 0L else ceiling(total_species * top_ratio)
  top_species <- as.character(species_counts[[species_col]][ranked[seq_len(n_top)]])
  selected <- data[[species_col]] %in% top_species
  list(top_species = top_species, selected_rows = which(selected),
       passthrough_rows = which(!selected), total_species = total_species)
}

# 返回与 data 行数相同的字符网格编号向量；保留原来的 floor 规则。
assign_grid_cells <- function(data, lon_col, lat_col,
                              grid_cell_size_degrees = GRID_CELL_SIZE_DEGREES) {
  validate_required_columns(data, c(lon_col, lat_col))
  if (nrow(data) == 0L) return(character())
  paste0("lon_", floor(data[[lon_col]] / grid_cell_size_degrees),
         "_lat_", floor(data[[lat_col]] / grid_cell_size_degrees))
}

# 返回 groups 元数据和 row_groups 行号列表，以及 selected/passthrough 行号和物种数量。
# groups 列：group_index、grid_id、species、input_rows，按网格和物种的 C 顺序排列。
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

# 按 id 排序后做数值精确去重；返回 representatives、representative_rows、duplicate_deleted。
# representative_rows 是相对于传入 data 的行号，不创建被删除数据的完整副本。
collapse_duplicate_coordinates <- function(data, lon_col, lat_col, row_id_col = ID_COL) {
  validate_required_columns(data, c(lon_col, lat_col, row_id_col))
  ranked_order <- order(data[[row_id_col]], method = "radix")
  # distinct 使用数值列本身，避免字符坐标键的有效位数损失。
  coordinates <- data.frame(longitude = data[[lon_col]][ranked_order],
                            latitude = data[[lat_col]][ranked_order],
                            source_row = ranked_order)
  coordinates <- dplyr::distinct(coordinates, longitude, latitude, .keep_all = TRUE)
  representative_rows <- coordinates$source_row
  list(representatives = data[representative_rows, , drop = FALSE],
       representative_rows = representative_rows,
       duplicate_deleted = nrow(data) - length(representative_rows))
}

# 原样调用 spThin::thin；返回保留点最多的首个结果，释放其他重复结果。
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

# 用数值精确匹配恢复代表点；未知坐标、重复返回坐标和非空输入的空结果均报错。
pick_thinned_representatives <- function(representatives, thinned_coordinates, lon_col, lat_col) {
  if (all(c("Longitude", "Latitude") %in% names(thinned_coordinates))) {
    coordinates <- thinned_coordinates[c("Longitude", "Latitude")]
    names(coordinates) <- c(lon_col, lat_col)
  } else {
    validate_required_columns(thinned_coordinates, c(lon_col, lat_col))
    coordinates <- thinned_coordinates[c(lon_col, lat_col)]
  }
  if (nrow(representatives) > 0L && nrow(coordinates) == 0L) {
    stop("spThin returned empty coordinates for nonempty input", call. = FALSE)
  }
  if (nrow(dplyr::distinct(coordinates, .data[[lon_col]], .data[[lat_col]])) !=
      nrow(coordinates)) {
    stop("spThin returned duplicate coordinates", call. = FALSE)
  }
  for (column in c(lon_col, lat_col)) {
    if (!is.numeric(coordinates[[column]]) || any(!is.finite(coordinates[[column]]))) {
      stop("spThin returned invalid numeric coordinates", call. = FALSE)
    }
  }
  result <- dplyr::semi_join(representatives, coordinates, by = c(lon_col, lat_col))
  if (nrow(result) != nrow(coordinates)) {
    stop("spThin coordinate join mismatch: unknown or inexact coordinates", call. = FALSE)
  }
  result
}

# 返回 kept_rows 和 input_rows、output_rows、duplicate_deleted、spthin_deleted、deleted_rows。
# kept_rows 使用传入 source_rows 的坐标系统；不返回完整组数据。
process_species_data <- function(species_data, grid_id, species_value, lat_col, lon_col,
                                 thin_distance_km = THIN_DISTANCE_KM, reps = THIN_REPS,
                                 thin_runner = run_spthin, row_id_col = ID_COL,
                                 species_col = SPECIES_COL,
                                 source_rows = seq_len(nrow(species_data))) {
  if (length(source_rows) != nrow(species_data)) {
    stop("source_rows must identify each input group row", call. = FALSE)
  }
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

# 按源行位置排序，逐 row group 读取全列并分批写出；失败时保留已有目标和暂存文件。
# 关闭并重新读取临时文件，确认行数和 schema，再覆盖目标；返回 output_file、output_rows。
write_kept_parquet <- function(input_file, kept_rows, output_file,
                               batch_rows = OUTPUT_BATCH_ROWS,
                               expected_schema = NULL, expected_rows = NULL) {
  source_reader <- arrow::ParquetFileReader$create(input_file)
  schema <- source_reader$GetSchema()
  input_rows <- source_reader$num_rows
  if (!is.null(expected_schema) && !schema$Equals(expected_schema, check_metadata = TRUE)) {
    stop("Source schema changed after thinning input was read", call. = FALSE)
  }
  if (!is.null(expected_rows) &&
      (!is.numeric(expected_rows) || length(expected_rows) != 1L ||
       !is.finite(expected_rows) || expected_rows != input_rows)) {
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
      logger::log_warn("preserved_staged_parquet path={temporary_file}")
    }
  }, add = TRUE)
  sink <- arrow::FileOutputStream$create(temporary_file)
  properties <- arrow::ParquetWriterProperties$create(column_names = schema$names)
  writer <- arrow::ParquetFileWriter$create(schema, sink, properties = properties)
  if (length(kept_rows) == 0L) {
    writer$WriteTable(arrow::Table$create(schema = schema),
                      chunk_size = as.integer(batch_rows))
  }
  # kept_rows 使用 1-based 源行号；Arrow Take 使用 0-based row group 内行号。
  source_offset <- 0
  next_position <- 1
  if (source_reader$num_row_groups > 0L) {
    for (row_group in seq_len(source_reader$num_row_groups)) {
      source_group <- source_reader$ReadRowGroup(row_group - 1L)
      group_end <- source_offset + source_group$num_rows
      last_position <- findInterval(group_end, kept_rows)
      if (last_position >= next_position) {
        for (start in seq.int(next_position, last_position, by = batch_rows)) {
          positions <- kept_rows[seq.int(start, min(start + batch_rows - 1L, last_position))]
          indices <- arrow::Array$create(positions - source_offset - 1, type = arrow::int64())
          batch <- source_group$Take(indices)
          writer$WriteTable(batch, chunk_size = as.integer(batch_rows))
          rm(batch, indices, positions)
        }
        next_position <- last_position + 1
      }
      source_offset <- group_end
      rm(source_group)
    }
  }
  if (source_offset != input_rows || next_position != length(kept_rows) + 1) {
    stop("Source row count differs while writing retained rows", call. = FALSE)
  }
  writer$Close()
  writer <- NULL
  sink$close()
  sink <- NULL
  # 逐 row group 解码验证，避免为检查重新加载全年输出。
  reader <- arrow::ParquetFileReader$create(temporary_file)
  if (!reader$GetSchema()$Equals(schema, check_metadata = TRUE)) {
    stop("Written Parquet schema differs from source schema", call. = FALSE)
  }
  validated_rows <- 0
  if (reader$num_row_groups > 0L) {
    for (row_group in seq_len(reader$num_row_groups)) {
      checked <- reader$ReadRowGroup(row_group - 1L)
      validated_rows <- validated_rows + checked$num_rows
      rm(checked)
    }
  }
  rm(reader, source_reader)
  gc(verbose = FALSE)
  if (validated_rows != length(kept_rows)) {
    stop("Written Parquet row count differs from kept row count", call. = FALSE)
  }
  # file.rename 直接覆盖已有目标；失败时已有目标不变，暂存文件保留。
  if (!file.rename(temporary_file, output_file)) {
    stop("Cannot replace output with validated Parquet file", call. = FALSE)
  }
  list(output_file = output_file, output_rows = length(kept_rows))
}

# 按指定年份顺序检查并返回输入文件；缺失文件一次性报错。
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

# 校验 schema 后仅加载四列计算；释放四列后回读全列写出，返回紧凑统计。
process_input_file <- function(input_file, output_dir = OUTPUT_DIR,
                               grid_cell_size_degrees = GRID_CELL_SIZE_DEGREES,
                               thin_distance_km = THIN_DISTANCE_KM, reps = THIN_REPS,
                               max_deletion_ratio = MAX_DELETION_RATIO,
                               thin_runner = run_spthin, top_species_ratio = TOP_SPECIES_RATIO,
                               id_col = ID_COL, species_col = SPECIES_COL,
                               lat_col = LAT_COL, lon_col = LON_COL,
                               batch_rows = OUTPUT_BATCH_ROWS,
                               large_group_rows = LARGE_GROUP_ROWS,
                               progress_callback = NULL,
                               workers = 1L, random_seed = RANDOM_SEED,
                               parallel_batch_rows = PARALLEL_BATCH_ROWS,
                               parallel_batch_groups = PARALLEL_BATCH_GROUPS) {
  columns <- c(id_col, species_col, lat_col, lon_col)
  logger::log_info(glue::glue("start_file input_file={input_file}"))
  arrow::set_cpu_count(ARROW_THREADS)
  reader <- arrow::ParquetFileReader$create(input_file)
  input_schema <- reader$GetSchema()
  input_rows <- reader$num_rows
  rm(reader)
  validate_required_columns(input_schema, columns)
  input_data <- arrow::read_parquet(input_file, col_select = dplyr::all_of(columns))
  if (nrow(input_data) != input_rows) {
    stop("Source row count changed while thinning input was read", call. = FALSE)
  }
  result <- process_file_data_by_grid(
    input_data, species_col = species_col, lat_col = lat_col, lon_col = lon_col,
    grid_cell_size_degrees = grid_cell_size_degrees, thin_distance_km = thin_distance_km,
    reps = reps, thin_runner = thin_runner, max_deletion_ratio = max_deletion_ratio,
    top_species_ratio = top_species_ratio, row_id_col = id_col,
    large_group_rows = large_group_rows, progress_callback = progress_callback,
    workers = workers, random_seed = random_seed,
    parallel_batch_rows = parallel_batch_rows, parallel_batch_groups = parallel_batch_groups
  )
  output_file <- file.path(output_dir, basename(input_file))
  rm(input_data)
  gc(verbose = FALSE)
  written <- write_kept_parquet(input_file, result$kept_rows, output_file,
                                batch_rows = batch_rows, expected_schema = input_schema,
                                expected_rows = input_rows)
  result$kept_rows <- NULL
  result$input_file <- input_file
  result$output_file <- written$output_file
  gc(verbose = FALSE)
  logger::log_info(glue::glue(
    "file_output input_file={input_file} output_file={output_file}",
    " input_rows={result$input_rows} output_rows={result$output_rows}",
    " deleted_rows={result$deleted_rows} selected_delete_ratio={result$selected_delete_ratio}",
    " annual_delete_ratio={result$annual_delete_ratio}"
  ))
  result
}

# 主入口逐年处理；每年度以 random_seed 生成固定组随机流；逐年只保存统计信息。
main <- function(input_dir = INPUT_DIR, output_dir = OUTPUT_DIR, year_list = YEAR_LIST,
                  random_seed = RANDOM_SEED, grid_cell_size_degrees = GRID_CELL_SIZE_DEGREES,
                  thin_distance_km = THIN_DISTANCE_KM, reps = THIN_REPS,
                  top_species_ratio = TOP_SPECIES_RATIO,
                  max_deletion_ratio = MAX_DELETION_RATIO,
                  id_col = ID_COL, species_col = SPECIES_COL,
                  lat_col = LAT_COL, lon_col = LON_COL,
                  batch_rows = OUTPUT_BATCH_ROWS, large_group_rows = LARGE_GROUP_ROWS,
                  thin_runner = run_spthin, progress_callback = NULL,
                  workers = WORKERS, parallel_batch_rows = PARALLEL_BATCH_ROWS,
                  parallel_batch_groups = PARALLEL_BATCH_GROUPS) {
  if (!dir.exists(output_dir) &&
      !dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)) {
    stop("Cannot create output directory: ", output_dir, call. = FALSE)
  }
  log_file <- file.path(output_dir, LOG_FILENAME)
  log_connection <- file(log_file, open = "a")
  close(log_connection)
  # setter 返回原 appender 函数，避免 getter 将其转换为生成表达式。
  original_appender <- logger::log_appender(logger::appender_tee(log_file, append = TRUE))
  on.exit(logger::log_appender(original_appender), add = TRUE)
  logger::log_info("run_start years={paste(year_list, collapse = ',')} log_file={log_file}")
  tryCatch({
    input_files <- list_input_files(input_dir, year_list)
    logger::log_info(glue::glue(
      "discovered_files count={length(input_files)} years={paste(year_list, collapse = ',')}",
      " random_seed={random_seed} reps={reps} thin_distance_km={thin_distance_km}",
      " workers={workers} parallel_batch_rows={parallel_batch_rows}",
      " parallel_batch_groups={parallel_batch_groups}"
    ))
    results <- vector("list", length(input_files))
    for (file_index in seq_along(input_files)) {
      results[[file_index]] <- process_input_file(
        input_files[[file_index]], output_dir = output_dir,
        grid_cell_size_degrees = grid_cell_size_degrees, thin_distance_km = thin_distance_km,
        reps = reps, max_deletion_ratio = max_deletion_ratio, thin_runner = thin_runner,
        top_species_ratio = top_species_ratio, id_col = id_col, species_col = species_col,
        lat_col = lat_col, lon_col = lon_col, batch_rows = batch_rows,
        large_group_rows = large_group_rows, progress_callback = progress_callback,
        workers = workers, random_seed = random_seed,
        parallel_batch_rows = parallel_batch_rows, parallel_batch_groups = parallel_batch_groups
      )
      gc(verbose = FALSE)
    }
    total_deleted_rows <- sum(vapply(results, function(result) result$deleted_rows, numeric(1)))
    logger::log_info(glue::glue(
      "completed files_processed={length(results)} total_deleted_rows={total_deleted_rows}"
    ))
    results
  }, error = function(error) {
    try(logger::log_error("failed error={message}", message = conditionMessage(error)),
        silent = TRUE)
    stop(error)
  })
}

if (sys.nframe() == 0L) {
  main()
}
