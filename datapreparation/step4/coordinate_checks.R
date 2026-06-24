# =============================================================================
# 用途
#   提供 Step4 独立坐标清洗函数和固定顺序的坐标清洗流水线。
#
# 核心流程
#   依次运行 cc_aohi、cc_dupl、cc_equ(test = "absolute")、cc_gbif、
#   cc_inst、cc_zero、cc_cen。
#
# 参考文档
#   datapreparation/step4_clean.R；CoordinateCleaner cc_* 文档。
#
# 输入
#   经过 prepare_input() 预处理的年度 GBIF 数据框。
#
# 输出
#   经过独立坐标检查过滤后的 tibble。
#
# 可配置参数
#   lon、lat、species_col、taxa、buffer、geod、verify_mltpl、test 等。
#
# 重要说明
#   不执行 cc_sea 或 cc_coun；区域边界过滤由 format.R/合并后的 Step4 执行。
# =============================================================================


run_serial_cleaning_step <- function(df, step_name, cleaner) {
  n_in <- nrow(df)
  if (n_in == 0) {
    log_info("{step_name} skip: empty input")
    return(tibble::as_tibble(df))
  }

  result <- cleaner(df) |>
    tibble::as_tibble()

  log_filter_step(step_name, n_in, nrow(result))
  result
}


run_cc_aohi <- function(
  df,
  lon,
  lat,
  species_col,
  taxa,
  buffer
) {
  log_info("Start: cc_aohi hotspot check")
  run_serial_cleaning_step(
    df = df,
    step_name = "run_cc_aohi",
    cleaner = function(data) {
      CoordinateCleaner::cc_aohi(
        x = data,
        lon = lon,
        lat = lat,
        species = species_col,
        taxa = taxa,
        buffer = buffer,
        geod = TRUE,
        value = "clean",
        verbose = FALSE
      )
    }
  )
}


run_cc_dupl <- function(df, lon, lat, species_col) {
  log_info("Start: cc_dupl")
  run_serial_cleaning_step(
    df = df,
    step_name = "run_cc_dupl",
    cleaner = function(data) {
      CoordinateCleaner::cc_dupl(
        x = data,
        lon = lon,
        lat = lat,
        species = species_col,
        value = "clean",
        verbose = FALSE
      )
    }
  )
}


run_cc_equ <- function(df, lon, lat) {
  log_info("Start: cc_equ")
  run_serial_cleaning_step(
    df = df,
    step_name = "run_cc_equ",
    cleaner = function(data) {
      CoordinateCleaner::cc_equ(
        x = data,
        lon = lon,
        lat = lat,
        test = "absolute",
        value = "clean",
        verbose = FALSE
      )
    }
  )
}


run_cc_gbif <- function(df, lon, lat, species_col, buffer) {
  log_info("Start: cc_gbif")
  run_serial_cleaning_step(
    df = df,
    step_name = "run_cc_gbif",
    cleaner = function(data) {
      CoordinateCleaner::cc_gbif(
        x = data,
        lon = lon,
        lat = lat,
        species = species_col,
        buffer = buffer,
        geod = TRUE,
        verify = FALSE,
        value = "clean",
        verbose = FALSE
      )
    }
  )
}


run_cc_inst <- function(
  df,
  lon,
  lat,
  species_col,
  buffer,
  geod,
  verify_mltpl
) {
  log_info("Start: cc_inst")
  run_serial_cleaning_step(
    df = df,
    step_name = "run_cc_inst",
    cleaner = function(data) {
      CoordinateCleaner::cc_inst(
        x = data,
        lon = lon,
        lat = lat,
        species = species_col,
        buffer = buffer,
        geod = geod,
        verify = FALSE,
        verify_mltpl = verify_mltpl,
        value = "clean",
        verbose = FALSE
      )
    }
  )
}


run_cc_zero <- function(df, lon, lat, buffer) {
  log_info("Start: cc_zero")
  run_serial_cleaning_step(
    df = df,
    step_name = "run_cc_zero",
    cleaner = function(data) {
      CoordinateCleaner::cc_zero(
        x = data,
        lon = lon,
        lat = lat,
        buffer = buffer,
        value = "clean",
        verbose = FALSE
      )
    }
  )
}


run_cc_cen <- function(df, lon, lat, species_col, buffer, test) {
  log_info("Start: cc_cen")
  run_serial_cleaning_step(
    df = df,
    step_name = "run_cc_cen",
    cleaner = function(data) {
      CoordinateCleaner::cc_cen(
        x = data,
        lon = lon,
        lat = lat,
        species = species_col,
        buffer = buffer,
        geod = TRUE,
        verify = FALSE,
        test = test,
        value = "clean",
        verbose = FALSE
      )
    }
  )
}


run_coordinate_cleaning_pipeline <- function(
  df,
  lon,
  lat,
  species_col,
  aohi_taxa,
  aohi_buffer,
  gbif_buffer,
  institutions_buffer,
  institutions_geod,
  institutions_verify_mltpl,
  zero_buffer,
  centroids_buffer,
  centroids_test
) {
  df |>
    run_cc_aohi(
      lon = lon,
      lat = lat,
      species_col = species_col,
      taxa = aohi_taxa,
      buffer = aohi_buffer
    ) |>
    run_cc_dupl(
      lon = lon,
      lat = lat,
      species_col = species_col
    ) |>
    run_cc_equ(
      lon = lon,
      lat = lat
    ) |>
    run_cc_gbif(
      lon = lon,
      lat = lat,
      species_col = species_col,
      buffer = gbif_buffer
    ) |>
    run_cc_inst(
      lon = lon,
      lat = lat,
      species_col = species_col,
      buffer = institutions_buffer,
      geod = institutions_geod,
      verify_mltpl = institutions_verify_mltpl
    ) |>
    run_cc_zero(
      lon = lon,
      lat = lat,
      buffer = zero_buffer
    ) |>
    run_cc_cen(
      lon = lon,
      lat = lat,
      species_col = species_col,
      buffer = centroids_buffer,
      test = centroids_test
    )
}
