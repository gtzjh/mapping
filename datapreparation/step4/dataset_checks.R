# =============================================================================
# 用途
#   提供 Step4 dataset-level 异常检查逻辑。
#
# 核心流程
#   1. 将完整记录、缺失关键字段记录和小数据集拆开处理。
#   2. 对符合阈值的数据集运行 cd_ddmm 与逐 dataset 的 cd_round。
#   3. 合并测试标记，仅删除明确 FALSE 的数据集记录。
#
# 参考文档
#   datapreparation/step4_clean.R；CoordinateCleaner::cd_ddmm / cd_round。
#
# 输入
#   经过独立坐标检查后的年度 GBIF 数据框。
#
# 输出
#   保留通过、跳过、缺失摘要或未定结果记录后的 tibble。
#
# 可配置参数
#   lon、lat、dataset_col、min_dataset_records、min_unique_coords、warn_threshold。
#
# 重要说明
#   cd_round 遇到 CoordinateCleaner 3.0.1 退化坐标错误时标记为未定并保留记录。
# =============================================================================

dataset_summary_to_flags <- function(
  summary_df,
  dataset_col,
  pass_col,
  step_name
) {
  if (!is.data.frame(summary_df)) {
    stop(
      glue::glue(
        "{step_name} must return a data.frame for dataset-level summaries."
      ),
      call. = FALSE
    )
  }

  if (!pass_col %in% names(summary_df)) {
    stop(
      glue::glue(
        "{step_name} dataset summary is missing required column '{pass_col}'."
      ),
      call. = FALSE
    )
  }

  dataset_values <- NULL
  if (dataset_col %in% names(summary_df)) {
    dataset_values <- summary_df[[dataset_col]]
  } else if ("dataset" %in% names(summary_df)) {
    dataset_values <- summary_df[["dataset"]]
  } else {
    summary_rownames <- rownames(summary_df)
    if (
      !is.null(summary_rownames) && length(summary_rownames) == nrow(summary_df)
    ) {
      dataset_values <- summary_rownames
    }
  }

  if (is.null(dataset_values)) {
    stop(
      glue::glue(
        "{step_name} dataset summary does not expose dataset identifiers ",
        "via '{dataset_col}', 'dataset', or row names."
      ),
      call. = FALSE
    )
  }

  dataset_field <- stats::setNames(
    list(quote(as.character(dataset_values))),
    dataset_col
  )
  flags_tbl <- tibble::tibble(
    !!!dataset_field,
    pass = as.logical(summary_df[[pass_col]])
  )

  .data <- rlang::.data
  duplicate_datasets <- flags_tbl |>
    dplyr::count(.data[[dataset_col]], name = "n_rows") |>
    dplyr::filter(.data$n_rows > 1.0)

  if (nrow(duplicate_datasets) > 0.0) {
    stop(
      glue::glue(
        "{step_name} produced duplicate dataset summaries for: ",
        "{paste(duplicate_datasets[[dataset_col]], collapse = ', ')}"
      ),
      call. = FALSE
    )
  }

  return(flags_tbl)
}


log_dataset_flag_summary <- function(step_name, flags) {
  rlang::env_bind(
    environment(),
    n_pass = sum(match(flags, TRUE, nomatch = 0L) > 0L),
    n_fail = sum(match(flags, FALSE, nomatch = 0L) > 0L),
    n_undetermined = sum(is.na(flags))
  )
  return(logger::log_info(
    "[{step_name}] Pass {n_pass} | Fail {n_fail} | NA {n_undetermined}"
  ))
}


combine_dataset_test_flags <- function(flag_tbl, pass_cols) {
  combined <- flag_tbl |>
    dplyr::rowwise() |>
    dplyr::mutate(
      combined_pass = {
        pass_values <- dplyr::c_across(dplyr::all_of(pass_cols))
        if (any(!is.na(pass_values) & !pass_values)) {
          FALSE
        } else if (!anyNA(pass_values) && all(pass_values)) {
          TRUE
        } else {
          NA
        }
      }
    ) |>
    dplyr::ungroup()
  return(combined)
}


build_undetermined_summary <- function(dataset_id) {
  return(data.frame(
    dataset = as.character(dataset_id),
    summary = NA,
    stringsAsFactors = FALSE
  ))
}


build_cd_round_summary <- function(result, dataset_id) {
  if (!is.data.frame(result) || nrow(result) != 1.0) {
    return(build_undetermined_summary(dataset_id))
  }

  summary_value <- NA
  if ("summary" %in% names(result)) {
    summary_value <- as.logical(result[["summary"]][1.0])
  }

  dataset_value <- dataset_id
  if ("dataset" %in% names(result) && !is.na(result[["dataset"]][1.0])) {
    dataset_value <- as.character(result[["dataset"]][1.0])
  }

  return(data.frame(
    dataset = dataset_value,
    summary = summary_value,
    stringsAsFactors = FALSE
  ))
}


run_cd_round_single_dataset <- function(data, lon, lat, dataset_col) {
  dataset_id <- unique(as.character(data[[dataset_col]]))
  if (length(dataset_id) != 1.0) {
    stop(
      "run_cd_round_single_dataset requires exactly one datasetKey.",
      call. = FALSE
    )
  }

  result <- tryCatch(
    CoordinateCleaner::cd_round(
      x = data,
      lon = lon,
      lat = lat,
      ds = dataset_col,
      value = "dataset",
      graphs = FALSE,
      verbose = FALSE
    ),
    error = function(err) {
      rlang::env_bind(environment(), error_message = conditionMessage(err))
      logger::log_warn(
        paste0(
          "CoordinateCleaner::cd_round failed for datasetKey {dataset_id}; ",
          "preserving rows as undetermined. Error: {error_message}"
        )
      )
      return(build_undetermined_summary(dataset_id))
    }
  )

  if (!is.data.frame(result) || nrow(result) != 1.0) {
    logger::log_warn(
      paste0(
        "CoordinateCleaner::cd_round returned a non-standard summary ",
        "for datasetKey {dataset_id}; preserving rows as undetermined."
      )
    )
    return(build_undetermined_summary(dataset_id))
  }

  return(build_cd_round_summary(result, dataset_id))
}


run_cd_round_by_dataset <- function(data, lon, lat, dataset_col) {
  dataset_splits <- split(
    x = data,
    f = data[[dataset_col]],
    drop = TRUE
  )

  summaries <- lapply(
    dataset_splits,
    run_cd_round_single_dataset,
    lon = lon,
    lat = lat,
    dataset_col = dataset_col
  )

  return(do.call("rbind.data.frame", summaries))
}


run_dataset_check <- function(
  df,
  lon,
  lat,
  dataset_col,
  min_dataset_records,
  min_unique_coords,
  warn_threshold
) {
  logger::log_info("Start: dataset check (cd_ddmm + cd_round)")
  .data <- rlang::.data
  missing_cols <- setdiff(c(lon, lat, dataset_col), names(df))
  if (length(missing_cols) > 0.0) {
    stop(
      glue::glue(
        "run_dataset_check columns must include: ",
        "{paste(missing_cols, collapse = ', ')}"
      ),
      call. = FALSE
    )
  }

  n_before <- nrow(df)
  if (n_before == 0.0) {
    logger::log_info("run_dataset_check skip: empty input")
    return(tibble::as_tibble(df))
  }

  df_with_row_id <- df |>
    dplyr::mutate(.row_id = dplyr::row_number())

  complete_idx <- !is.na(df_with_row_id[[lon]]) &
    !is.na(df_with_row_id[[lat]]) &
    !is.na(df_with_row_id[[dataset_col]])
  n_complete <- sum(complete_idx)
  n_incomplete <- sum(!complete_idx)

  if (n_incomplete > 0.0) {
    logger::log_info(
      paste0(
        "{n_incomplete} rows skip dataset check ",
        "(missing {lon}{'/'}{lat}{'/'}{dataset_col}); kept"
      )
    )
  }

  if (n_complete == 0.0) {
    logger::log_warn(
      "No complete cases for dataset check; returning input unchanged"
    )
    return(tibble::as_tibble(df))
  }

  min_dataset_records <- as.numeric(min_dataset_records)

  min_unique_coords <- as.numeric(min_unique_coords)

  df_complete <- df_with_row_id[complete_idx, , drop = FALSE]
  df_incomplete <- df_with_row_id[!complete_idx, , drop = FALSE]

  dataset_sizes <- df_complete |>
    dplyr::count(.data[[dataset_col]], name = "n_dataset_records") |>
    dplyr::arrange(.data[[dataset_col]])

  eligible_datasets <- dplyr::filter(
    dataset_sizes,
    .data$n_dataset_records > min_dataset_records
  )

  skipped_datasets <- dplyr::filter(
    dataset_sizes,
    .data$n_dataset_records <= min_dataset_records
  )

  if (nrow(skipped_datasets) > 0.0) {
    logger::log_info(
      paste0(
        "Skip dataset check for {nrow(skipped_datasets)} datasets ",
        "(<= {min_dataset_records} complete rows); ",
        "keep {sum(skipped_datasets$n_dataset_records)} rows"
      )
    )
  }

  if (nrow(eligible_datasets) == 0.0) {
    logger::log_warn(
      paste0(
        "No datasetKey groups exceed {min_dataset_records} complete records; ",
        "returning input unchanged"
      )
    )
    return(tibble::as_tibble(df))
  }

  dataset_character <- stats::setNames(
    list(rlang::expr(as.character(.data[[!!dataset_col]]))),
    dataset_col
  )
  df_complete_checked_input <- df_complete |>
    dplyr::semi_join(
      dplyr::select(eligible_datasets, dplyr::all_of(dataset_col)),
      by = dataset_col
    ) |>
    dplyr::mutate(!!!dataset_character)

  df_complete_skipped <- df_complete |>
    dplyr::anti_join(
      dplyr::select(eligible_datasets, dplyr::all_of(dataset_col)),
      by = dataset_col
    )

  df_complete_checked_base <- as.data.frame(df_complete_checked_input)

  dataset_flags <- df_complete_checked_input |>
    dplyr::distinct(.data[[dataset_col]]) |>
    dplyr::arrange(.data[[dataset_col]])
  pass_cols <- character()

  ddmm_summary <- CoordinateCleaner::cd_ddmm(
    x = df_complete_checked_base,
    lon = lon,
    lat = lat,
    ds = dataset_col,
    value = "dataset",
    verbose = FALSE
  )

  ddmm_flags <- dataset_summary_to_flags(
    summary_df = ddmm_summary,
    dataset_col = dataset_col,
    pass_col = "pass",
    step_name = "CoordinateCleaner::cd_ddmm"
  ) |>
    dplyr::rename(pass_ddmm = dplyr::all_of("pass"))

  log_dataset_flag_summary("CoordinateCleaner::cd_ddmm", ddmm_flags$pass_ddmm)
  dataset_flags <- dplyr::left_join(dataset_flags, ddmm_flags, by = dataset_col)
  pass_cols <- c(pass_cols, "pass_ddmm")

  periodicity_dataset_sizes <- df_complete_checked_input |>
    dplyr::distinct(
      .data[[dataset_col]],
      .data[[lon]],
      .data[[lat]]
    ) |>
    dplyr::count(.data[[dataset_col]], name = "n_unique_coords") |>
    dplyr::arrange(.data[[dataset_col]])

  periodicity_eligible_datasets <- dplyr::filter(
    periodicity_dataset_sizes,
    .data$n_unique_coords >= min_unique_coords
  )

  periodicity_skipped_datasets <- dplyr::filter(
    periodicity_dataset_sizes,
    .data$n_unique_coords < min_unique_coords
  )

  if (nrow(periodicity_skipped_datasets) > 0.0) {
    logger::log_info(
      paste0(
        "Skip cd_round for {nrow(periodicity_skipped_datasets)} datasets ",
        "(< {min_unique_coords} unique coords); keep rows"
      )
    )
  }

  if (nrow(periodicity_eligible_datasets) == 0.0) {
    logger::log_warn(
      paste0(
        "No datasetKey groups meet the unique-coordinate threshold ",
        "for CoordinateCleaner::cd_round; preserving all rows for periodicity."
      )
    )
  } else {
    periodicity_input <- df_complete_checked_input |>
      dplyr::semi_join(
        dplyr::select(
          periodicity_eligible_datasets,
          dplyr::all_of(dataset_col)
        ),
        by = dataset_col
      ) |>
      as.data.frame()

    periodicity_summary <- run_cd_round_by_dataset(
      data = periodicity_input,
      lon = lon,
      lat = lat,
      dataset_col = dataset_col
    )

    periodicity_flags <- dataset_summary_to_flags(
      summary_df = periodicity_summary,
      dataset_col = dataset_col,
      pass_col = "summary",
      step_name = "CoordinateCleaner::cd_round"
    ) |>
      dplyr::rename(pass_periodicity = dplyr::all_of("pass"))

    log_dataset_flag_summary(
      "CoordinateCleaner::cd_round",
      periodicity_flags$pass_periodicity
    )
    dataset_flags <- dplyr::left_join(
      dataset_flags,
      periodicity_flags,
      by = dataset_col
    )
    pass_cols <- c(pass_cols, "pass_periodicity")
  }

  dataset_flags <- combine_dataset_test_flags(
    flag_tbl = dataset_flags,
    pass_cols = pass_cols
  ) |>
    dplyr::mutate(.has_dataset_summary = TRUE)

  log_dataset_flag_summary(
    "run_dataset_check combined",
    dataset_flags$combined_pass
  )

  df_complete_checked <- dplyr::left_join(
    df_complete_checked_input,
    dplyr::select(
      dataset_flags,
      dplyr::all_of(c(dataset_col, "combined_pass", ".has_dataset_summary"))
    ),
    by = dataset_col
  )

  n_missing_summary <- sum(is.na(df_complete_checked$.has_dataset_summary))
  if (n_missing_summary > 0.0) {
    logger::log_warn(
      paste0(
        "Dataset check did not return summaries for ",
        "{n_missing_summary} complete rows; preserving those rows."
      )
    )
  }

  n_undetermined_rows <- sum(
    is.na(df_complete_checked$combined_pass) &
      !is.na(df_complete_checked$.has_dataset_summary)
  )
  if (n_undetermined_rows > 0.0) {
    logger::log_warn(
      paste0(
        "Dataset check returned undetermined results for ",
        "{n_undetermined_rows} complete rows; preserving those rows."
      )
    )
  }

  keep_flags <- is.na(df_complete_checked$combined_pass) |
    df_complete_checked$combined_pass

  df_checked <- dplyr::bind_rows(
    df_complete_checked[keep_flags, , drop = FALSE],
    df_complete_skipped,
    df_incomplete
  ) |>
    dplyr::arrange(.data$.row_id) |>
    dplyr::select(-".row_id", -"combined_pass", -".has_dataset_summary") |>
    tibble::as_tibble()

  n_after <- nrow(df_checked)
  log_filter_step <- get("log_filter_step", mode = "function")
  log_filter_step(
    step_name = "run_dataset_check",
    n_in = n_before,
    n_out = n_after,
    warn_threshold = warn_threshold
  )
  return(df_checked)
}
