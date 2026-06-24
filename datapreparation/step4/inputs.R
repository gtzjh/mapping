# =============================================================================
# 用途
#   提供 Step4 输入文件解析、年份分组、候选 speciesKey 读取和模块输入校验。
#
# 核心流程
#   1. 读取候选物种 speciesKey。
#   2. 从 continent_year.parquet 文件名解析大洲和年份，并校验请求年份完整性。
#   3. 按年份组织输入文件，读取全年数据并校验关键列。
#
# 参考文档
#   datapreparation/step4_clean.R。
#
# 输入
#   sync/step3_download_aws/[continent]_[year].parquet；
#   sync/step1_3_combine_species/candidate_species.parquet。
#
# 输出
#   文件信息 tibble、年份文件分组、年度输入 tibble 或候选 speciesKey 向量。
#
# 可配置参数
#   expected_continents、min_year、max_year、input_file_regex、required_cols。
#
# 重要说明
#   本模块不依赖 sibling 文件中的局部变量；调用者需显式传入配置。
# =============================================================================


load_candidate_species_keys <- function(candidate_file) {
  log_info("Load candidate species keys: {candidate_file}")
  keys <- arrow::read_parquet(candidate_file, col_select = "speciesKey") |>
    dplyr::pull(speciesKey) |>
    as.integer() |>
    stats::na.omit() |>
    unique()
  log_info("Loaded {length(keys)} candidate species keys")
  keys
}


validate_year_bound <- function(year_value, param_name) {
  if (length(year_value) != 1 || is.na(year_value)) {
    stop(sprintf("%s must be a single four-digit integer.", param_name))
  }

  numeric_year <- suppressWarnings(as.numeric(year_value))
  if (!is.finite(numeric_year) || numeric_year != as.integer(numeric_year)) {
    stop(sprintf("%s must be a single four-digit integer.", param_name))
  }

  year <- as.integer(numeric_year)
  if (year < 1000L || year > 9999L) {
    stop(sprintf("%s must be a single four-digit integer.", param_name))
  }

  year
}


format_year_range_label <- function(min_year, max_year) {
  glue::glue("{min_year}-{max_year}")
}


filter_file_info_by_year <- function(file_info, min_year, max_year) {
  filtered_file_info <- file_info |>
    dplyr::filter(year >= min_year, year <= max_year)

  if (nrow(filtered_file_info) == 0) {
    available_years <- sort(unique(file_info$year))
    stop(glue::glue(
      "No input files matched the selected year range ({format_year_range_label(min_year, max_year)}). Available years: {paste(available_years, collapse = ', ')}"
    ))
  }

  log_info(
    "Year range {format_year_range_label(min_year, max_year)}; matched {paste(sort(unique(filtered_file_info$year)), collapse = ', ')}"
  )

  filtered_file_info
}


validate_requested_years_complete <- function(file_info, min_year, max_year) {
  requested_years <- seq.int(min_year, max_year)
  present_years <- sort(unique(file_info$year))
  missing_years <- setdiff(requested_years, present_years)

  if (length(missing_years) > 0) {
    stop(glue::glue(
      "Missing requested yearly global inputs detected: {paste(missing_years, collapse = ', ')}"
    ))
  }

  invisible(TRUE)
}


parse_input_file_info <- function(
  parquet_files,
  expected_continents,
  min_year,
  max_year,
  input_file_regex
) {
  file_info <- tibble::tibble(
    path = parquet_files,
    file = basename(parquet_files)
  ) |>
    dplyr::mutate(
      match = stringr::str_match(file, input_file_regex),
      continent = match[, 2],
      year = as.integer(match[, 3])
    ) |>
    dplyr::select(-match)

  invalid_files <- file_info |>
    dplyr::filter(is.na(continent) | is.na(year))

  if (nrow(invalid_files) > 0) {
    stop(glue::glue(
      "Input files do not match pattern '[continent]_[year].parquet': {paste(invalid_files$file, collapse = ', ')}"
    ))
  }

  min_year <- validate_year_bound(min_year, "MIN_YEAR")
  max_year <- validate_year_bound(max_year, "MAX_YEAR")
  if (min_year > max_year) {
    stop(glue::glue("MIN_YEAR ({min_year}) cannot be greater than MAX_YEAR ({max_year})."))
  }

  file_info <- filter_file_info_by_year(
    file_info = file_info,
    min_year = min_year,
    max_year = max_year
  )
  validate_requested_years_complete(file_info, min_year, max_year)

  unexpected_continents <- setdiff(sort(unique(file_info$continent)), expected_continents)
  if (length(unexpected_continents) > 0) {
    stop(glue::glue(
      "Unexpected continent names in input files: {paste(unexpected_continents, collapse = ', ')}"
    ))
  }

  duplicate_entries <- file_info |>
    dplyr::count(year, continent, name = "n_files") |>
    dplyr::filter(n_files > 1)

  if (nrow(duplicate_entries) > 0) {
    duplicate_labels <- duplicate_entries |>
      dplyr::mutate(label = glue::glue("{continent}_{year} ({n_files} files)")) |>
      dplyr::pull(label)
    stop(glue::glue(
      "Duplicate continent-year inputs found: {paste(duplicate_labels, collapse = ', ')}"
    ))
  }

  completeness <- file_info |>
    dplyr::group_by(year) |>
    dplyr::summarise(
      missing_continents = list(setdiff(expected_continents, continent)),
      .groups = "drop"
    )

  incomplete_years <- completeness |>
    dplyr::filter(lengths(missing_continents) > 0)

  if (nrow(incomplete_years) > 0) {
    missing_labels <- incomplete_years |>
      dplyr::mutate(
        missing_label = purrr::map_chr(
          missing_continents,
          ~ paste(.x, collapse = ", ")
        ),
        label = glue::glue("{year}: missing {missing_label}")
      ) |>
      dplyr::pull(label)
    stop(glue::glue(
      "Incomplete yearly global inputs detected: {paste(missing_labels, collapse = '; ')}"
    ))
  }

  file_info |>
    dplyr::arrange(year, match(continent, expected_continents))
}


build_year_file_groups <- function(
  parquet_files,
  expected_continents,
  min_year,
  max_year,
  input_file_regex
) {
  file_info <- parse_input_file_info(
    parquet_files = parquet_files,
    expected_continents = expected_continents,
    min_year = min_year,
    max_year = max_year,
    input_file_regex = input_file_regex
  )

  year_groups <- split(
    file_info$path,
    factor(file_info$year, levels = sort(unique(file_info$year)))
  )

  log_info("Built {length(year_groups)} yearly groups from {nrow(file_info)} parquet files")
  year_groups
}


load_year_data <- function(year, year_files) {
  log_info("[{year}] Load {length(year_files)} continent files")
  log_info("[{year}] Files: {paste(basename(year_files), collapse = ', ')}")

  df <- arrow::open_dataset(
    sources = year_files,
    format = "parquet",
    unify_schemas = TRUE
  ) |>
    dplyr::collect() |>
    tibble::as_tibble()

  log_info("[{year}] Loaded {nrow(df)} rows before species filter")
  df
}


column_has_nonempty_values <- function(x) {
  if (length(x) == 0) {
    return(FALSE)
  }

  if (is.factor(x)) {
    x <- as.character(x)
  }

  if (is.character(x)) {
    return(any(!is.na(x) & nzchar(trimws(x))))
  }

  any(!is.na(x))
}


validate_module_input_columns <- function(
  df,
  required_cols,
  context = "module input",
  allow_empty = FALSE
) {
  missing_cols <- setdiff(required_cols, names(df))
  if (length(missing_cols) > 0) {
    stop(glue::glue(
      "{context} columns must include: {paste(missing_cols, collapse = ', ')}"
    ))
  }
  if (!is.data.frame(df)) {
    stop(glue::glue("{context} must be a data frame."))
  }
  if (!allow_empty && nrow(df) < 1) {
    stop(glue::glue("{context} must be a data frame with at least one row."))
  }
  if (allow_empty && nrow(df) == 0) {
    log_info(
      "[{context}] Required columns OK for empty input: {paste(required_cols, collapse = ', ')}"
    )
    return(invisible(TRUE))
  }

  empty_cols <- required_cols[
    !vapply(required_cols, function(col) column_has_nonempty_values(df[[col]]), logical(1))
  ]

  if (length(empty_cols) > 0) {
    stop(glue::glue(
      "{context} has required columns with no non-empty values: {paste(empty_cols, collapse = ', ')}"
    ))
  }

  log_info(
    "[{context}] Required columns OK: {paste(required_cols, collapse = ', ')}"
  )

  invisible(TRUE)
}
