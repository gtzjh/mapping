# =============================================================================
# 用途
#   提供 Step4 输入文件解析、年份分组、候选物种读取和模块输入校验。
#
# 核心流程
#   1. 读取候选物种的 speciesKey 和 lifeform，生成物种键向量和 lifeform 众数表。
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
#   文件信息 tibble、年份文件分组、年度输入 tibble 或候选物种键和 lifeform 众数表。
#
# 可配置参数
#   expected_continents、min_year、max_year、input_file_regex、required_cols。
#
# 重要说明
#   本模块不依赖 sibling 文件中的局部变量；调用者需显式传入配置。
# =============================================================================

load_candidate_species <- function(candidate_file) {
  logger::log_info("Load candidate species keys: {candidate_file}")
  .data <- rlang::.data
  candidates <- arrow::read_parquet(
    candidate_file,
    col_select = c("speciesKey", "lifeform")
  )
  keys <- candidates |>
    dplyr::pull(dplyr::all_of("speciesKey")) |>
    as.integer() |>
    stats::na.omit() |>
    unique()
  logger::log_info("Loaded {length(keys)} candidate species keys")

  logger::log_info("Load candidate lifeform lookup: {candidate_file}")
  lifeform_lookup <- candidates |>
    dplyr::filter(!is.na(.data$speciesKey), !is.na(.data$lifeform)) |>
    dplyr::mutate(speciesKey = as.integer(.data$speciesKey)) |>
    dplyr::count(.data$speciesKey, .data$lifeform, name = "n") |>
    dplyr::arrange(.data$speciesKey, dplyr::desc(.data$n), .data$lifeform) |>
    dplyr::slice(1L, .by = dplyr::all_of("speciesKey")) |>
    dplyr::select(dplyr::all_of(c("speciesKey", "lifeform")))
  logger::log_info("Loaded lifeform for {nrow(lifeform_lookup)} species keys")

  return(list(keys = keys, lifeform_lookup = lifeform_lookup))
}


format_year_range_label <- function(min_year, max_year) {
  return(glue::glue("{min_year}-{max_year}"))
}


filter_file_info_by_year <- function(file_info, min_year, max_year) {
  .data <- rlang::.data
  filtered_file_info <- dplyr::filter(
    file_info,
    .data$year >= min_year,
    .data$year <= max_year
  )

  if (nrow(filtered_file_info) == 0.0) {
    available_years <- sort(unique(file_info$year))
    stop(
      glue::glue(
        "No input files matched the selected year range ",
        "({format_year_range_label(min_year, max_year)}). ",
        "Available years: {paste(available_years, collapse = ', ')}"
      ),
      call. = FALSE
    )
  }

  logger::log_info(
    paste0(
      "Year range {format_year_range_label(min_year, max_year)}; ",
      "matched {paste(sort(unique(filtered_file_info$year)), collapse = ', ')}"
    )
  )

  return(filtered_file_info)
}


validate_requested_years <- function(file_info, min_year, max_year) {
  requested_years <- seq.int(min_year, max_year)
  present_years <- sort(unique(file_info$year))
  missing_years <- setdiff(requested_years, present_years)

  if (length(missing_years) > 0.0) {
    stop(
      glue::glue(
        "Missing requested yearly global inputs detected: ",
        "{paste(missing_years, collapse = ', ')}"
      ),
      call. = FALSE
    )
  }

  return(invisible(TRUE))
}


parse_input_file_info <- function(
  parquet_files,
  expected_continents,
  min_year,
  max_year,
  input_file_regex
) {
  .data <- rlang::.data
  file_info <- tibble::tibble(
    path = parquet_files,
    file = basename(parquet_files)
  ) |>
    dplyr::mutate(
      match = stringr::str_match(.data$file, input_file_regex),
      continent = .data$match[, 2.0],
      year = as.integer(.data$match[, 3.0])
    ) |>
    dplyr::select(-dplyr::all_of("match"))

  invalid_files <- file_info |>
    dplyr::filter(is.na(.data$continent) | is.na(.data$year))

  if (nrow(invalid_files) > 0.0) {
    stop(
      glue::glue(
        "Input files do not match pattern '[continent]_[year].parquet': ",
        "{paste(invalid_files$file, collapse = ', ')}"
      ),
      call. = FALSE
    )
  }

  min_year <- as.integer(suppressWarnings(as.numeric(min_year)))
  max_year <- as.integer(suppressWarnings(as.numeric(max_year)))

  file_info <- filter_file_info_by_year(
    file_info = file_info,
    min_year = min_year,
    max_year = max_year
  )
  validate_requested_years(file_info, min_year, max_year)

  unexpected_continents <- setdiff(
    sort(unique(file_info$continent)),
    expected_continents
  )
  if (length(unexpected_continents) > 0.0) {
    stop(
      glue::glue(
        "Unexpected continent names in input files: ",
        "{paste(unexpected_continents, collapse = ', ')}"
      ),
      call. = FALSE
    )
  }

  duplicate_entries <- file_info |>
    dplyr::count(.data$year, .data$continent, name = "n_files") |>
    dplyr::filter(.data$n_files > 1.0)

  if (nrow(duplicate_entries) > 0.0) {
    duplicate_labels <- duplicate_entries |>
      dplyr::mutate(
        label = glue::glue("{continent}_{year} ({n_files} files)")
      ) |>
      dplyr::pull(dplyr::all_of("label"))
    stop(
      glue::glue(
        "Duplicate continent-year inputs found: ",
        "{paste(duplicate_labels, collapse = ', ')}"
      ),
      call. = FALSE
    )
  }

  completeness <- file_info |>
    dplyr::group_by(.data$year) |>
    dplyr::summarise(
      missing_continents = list(setdiff(expected_continents, .data$continent)),
      .groups = "drop"
    )

  incomplete_years <- completeness |>
    dplyr::filter(lengths(.data$missing_continents) > 0.0)

  if (nrow(incomplete_years) > 0.0) {
    missing_labels <- incomplete_years |>
      dplyr::mutate(
        missing_label = purrr::map_chr(
          .data$missing_continents,
          paste,
          collapse = ", "
        ),
        label = glue::glue("{year}: missing {missing_label}")
      ) |>
      dplyr::pull(dplyr::all_of("label"))
    stop(
      glue::glue(
        "Incomplete yearly global inputs detected: ",
        "{paste(missing_labels, collapse = '; ')}"
      ),
      call. = FALSE
    )
  }

  return(dplyr::arrange(
    file_info,
    .data$year,
    match(.data$continent, expected_continents)
  ))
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

  logger::log_info(
    paste0(
      "Built {length(year_groups)} yearly groups ",
      "from {nrow(file_info)} parquet files"
    )
  )
  return(year_groups)
}


load_year_data <- function(year, year_files) {
  logger::log_info("[{year}] Load {length(year_files)} continent files")
  logger::log_info(
    "[{year}] Files: {paste(basename(year_files), collapse = ', ')}"
  )

  year_data <- arrow::open_dataset(
    sources = year_files,
    format = "parquet",
    unify_schemas = TRUE
  ) |>
    dplyr::collect() |>
    tibble::as_tibble()

  logger::log_info(
    "[{year}] Loaded {nrow(year_data)} rows before species filter"
  )
  return(year_data)
}


column_has_nonempty_values <- function(x) {
  if (length(x) == 0.0) {
    return(FALSE)
  }

  if (is.factor(x)) {
    x <- as.character(x)
  }

  if (is.character(x)) {
    return(any(!is.na(x) & nzchar(trimws(x))))
  }

  return(!all(is.na(x)))
}


validate_module_input_columns <- function(
  df,
  required_cols,
  context = "module input",
  allow_empty = FALSE
) {
  missing_cols <- setdiff(required_cols, names(df))
  if (length(missing_cols) > 0.0) {
    stop(
      glue::glue(
        "{context} columns must include: {paste(missing_cols, collapse = ', ')}"
      ),
      call. = FALSE
    )
  }
  if (!is.data.frame(df)) {
    stop(glue::glue("{context} must be a data frame."), call. = FALSE)
  }
  if (!allow_empty && nrow(df) < 1.0) {
    stop(
      glue::glue("{context} must be a data frame with at least one row."),
      call. = FALSE
    )
  }
  if (allow_empty && nrow(df) == 0.0) {
    logger::log_info(
      paste0(
        "[{context}] Required columns OK for empty input: ",
        "{paste(required_cols, collapse = ', ')}"
      )
    )
    return(invisible(TRUE))
  }

  empty_cols <- required_cols[
    !vapply(
      required_cols,
      function(col) return(column_has_nonempty_values(df[[col]])),
      logical(1L)
    )
  ]

  if (length(empty_cols) > 0.0) {
    stop(
      glue::glue(
        "{context} has required columns with no non-empty values: ",
        "{paste(empty_cols, collapse = ', ')}"
      ),
      call. = FALSE
    )
  }

  logger::log_info(
    "[{context}] Required columns OK: {paste(required_cols, collapse = ', ')}"
  )

  return(invisible(TRUE))
}
