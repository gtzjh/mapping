# =============================================================================
# 用途
#   Step4+Step5 合并后的公开入口：清洗 GBIF 年度全球坐标并输出最终格式。
#
# 核心流程
#   1. 从 sync/step3_download_aws 读取各大洲年度 parquet，并按候选 speciesKey 过滤。
#   2. 执行坐标预处理、CoordinateCleaner 坐标检查和 dataset-level 异常检查。
#   3. 使用区域边界完成国家/地区一致性过滤，生成稳定 id 和最终 schema。
#
# 参考文档
#   datapreparation/step4/config.R；datapreparation/step4/pipeline.R；
#   CoordinateCleaner 与 DuckDB spatial 文档。
#
# 输入
#   sync/step3_download_aws/[continent]_[year].parquet；
#   sync/step1_3_combine_species/candidate_species.parquet；
#   sync/GISData/regions/ISO3166A2_4326.shp。
#
# 输出
#   sync/step4_clean/global_<year>.parquet，列名和顺序等于 STEP4_DATA_SCHEMA。
#
# 可配置参数
#   DEFAULTS 提供生产默认值；STEP4_* 环境变量可覆盖输入/输出/候选物种/区域文件/日志/年份。
#
# 重要说明
#   "NA" 是 Namibia 国家代码，不能当作缺失值；已有旧 Step4 中间 schema 输出会自动重跑。
# =============================================================================


suppressPackageStartupMessages({
  library(CoordinateCleaner)
  library(arrow)
  library(dplyr)
  library(tibble)
  library(stringr)
  library(purrr)
  library(glue)
  if (requireNamespace("logger", quietly = TRUE)) {
    library(logger)
  }
  if (requireNamespace("checkmate", quietly = TRUE)) {
    library(checkmate)
  }
  library(DBI)
  library(duckdb)
})


DEFAULTS <- list(
  input_dir = "sync/step3_download_aws",
  output_dir = "sync/step4_clean",
  candidate_species_file = "sync/step1_3_combine_species/candidate_species.parquet",
  region_shapefile = "sync/GISData/regions/ISO3166A2_4326.shp",
  log_file = "sync/step4_clean/step4_clean.log",
  min_year = 2016L,
  max_year = 2025L,
  expected_continents = c("africa", "asia", "europe", "north_america", "oceania", "south_america"),
  input_file_regex = "^(.+)_([0-9]{4})\\.parquet$",
  output_file_prefix = "global",
  max_deletion_ratio = 0.5,
  max_uncertainty = 10,
  lon = "decimalLongitude",
  lat = "decimalLatitude",
  species_col = "species",
  dataset_col = "datasetKey",
  uncertainty_col = "coordinateUncertaintyInMeters",
  year_col = "year",
  dataset_check_min_records = 10,
  dataset_check_min_unique_coords = 4,
  aohi_taxa = c("Aves", "Insecta", "Mammalia", "Plantae"),
  aohi_buffer = 10000,
  centroids_buffer = 1000,
  centroids_test = "both",
  gbif_buffer = 1000,
  institutions_buffer = 100,
  institutions_geod = FALSE,
  institutions_verify_mltpl = 10,
  zero_buffer = 0.5
)


source("datapreparation/step4/config.R")
source("datapreparation/step4/logging.R")
source("datapreparation/step4/inputs.R")
source("datapreparation/step4/preprocess.R")
source("datapreparation/step4/coordinate_checks.R")
source("datapreparation/step4/dataset_checks.R")
source("datapreparation/step4/format.R")
source("datapreparation/step4/pipeline.R")


config <- build_step4_config(DEFAULTS)
main(config)
