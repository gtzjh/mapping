# =============================================================================
# 用途
#   提供 Step4 候选物种过滤和输入预处理逻辑。
#
# 核心流程
#   1. 按 candidate speciesKey 保留目标物种记录。
#   2. 去除缺经纬度、缺物种名和坐标不确定性过高的记录。
#   3. 调用 CoordinateCleaner::cc_val 保留有效经纬度。
#
# 参考文档
#   datapreparation/step4_clean.R；CoordinateCleaner::cc_val。
#
# 输入
#   年度合并后的 GBIF parquet 数据框。
#
# 输出
#   经过候选物种过滤和基础坐标预处理的数据框。
#
# 可配置参数
#   candidate_keys、lon、lat、uncertainty_col、species_col、max_uncertainty_m。
#
# 重要说明
#   specieskey 优先于 speciesKey；未对 countryCode 做缺失过滤，保留字符串 "NA"。
# =============================================================================


filter_by_species_key <- function(df, candidate_keys) {
  species_col <- if ("specieskey" %in% names(df)) "specieskey" else "speciesKey"
  if (!species_col %in% names(df)) {
    stop("Input dataframe must contain 'specieskey' or 'speciesKey' column.")
  }

  n_in <- nrow(df)
  df_filtered <- df |>
    dplyr::filter(as.integer(.data[[species_col]]) %in% candidate_keys)
  log_filter_step("filter_by_species_key", n_in, nrow(df_filtered))
  df_filtered
}


prepare_input <- function(
  df,
  lon,
  lat,
  uncertainty_col,
  species_col,
  max_uncertainty_m
) {
  log_info("Start: preprocess input")

  n_in <- nrow(df)
  prepared <- df |>
    dplyr::filter(
      !is.na(.data[[lon]]), !is.na(.data[[lat]]),
      !is.na(.data[[species_col]]), .data[[species_col]] != "",
      is.na(.data[[uncertainty_col]]) | .data[[uncertainty_col]] <= max_uncertainty_m
    )
  log_filter_step("prepare_input", n_in, nrow(prepared))

  result <- CoordinateCleaner::cc_val(
    x = prepared,
    lon = lon,
    lat = lat,
    value = "clean",
    verbose = FALSE
  ) |>
    tibble::as_tibble()

  log_filter_step("cc_val", nrow(prepared), nrow(result))

  result
}
