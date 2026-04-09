# 使用 `CoordinateCleaner` 对 GBIF occurrence 点位做坐标清洗
# 这个包还有一些其他功能还没有发掘，后续再说

library(CoordinateCleaner)
library(arrow)
library(tidyverse)
library(glue)


# 读取 data/GBIF_occurrences.parquet 文件
df <- read_parquet("data/GBIF_occurrences.parquet")

cat("Input records:", nrow(df), "\n")


# 第一步：前置有效性检查
valid_flag <- cc_val(
  x = df,
  lon = "longitude",
  lat = "latitude",
  value = "flagged",
  verbose = TRUE
)

df_valid <- df %>% filter(valid_flag)

cat("Valid records:", nrow(df_valid), "\n")
cat("Invalid records removed:", nrow(df) - nrow(df_valid), "\n\n")


# # 第二步：运行数据集属性检查
# # 需要保留 datasetKey / datasetName 才能做，
# df_dataset <- df_valid %>%
#   mutate(dataset = "GBIF_occurrences")
#
# df_dataset_clean <- clean_dataset(
#   x = df_dataset,
#   lon = "longitude",
#   lat = "latitude",
#   ds = "dataset",
#   tests = c("ddmm", "periodicity"),
#   value = "clean",
#   verbose = TRUE
# )
#
# cat("Dataset-clean records:", nrow(df_dataset_clean), "\n")
# cat("Records removed by dataset checks:", nrow(df_valid) - nrow(df_dataset_clean), "\n\n")


# 第三步：运行完整坐标清洗
# 不启用的测试及原因：
# - capitals: 物种记录距首都 10km 内不一定表示错误
# - outliers: 需要物种有足够记录数，较为保守
# - seas: 对陆生生物有用，但会过度过滤
# - urban: 需要额外的城市范围数据，默认跳过
# - iucn: 需要额外的 IUCN 范围数据，默认跳过
# - countries: 时间太长
cc_result <- clean_coordinates(
  x = df_dataset_clean,
  lon = "longitude",
  lat = "latitude",
  species = "species",
  countries = "location",
  tests = c("aohi", "centroids", "dupl", "equal", "gbif", "institutions", "zeros"),
  centroids_rad = 1000,
  inst_rad = 100,
  zeros_rad = 0.5,
  aohi_rad = 10000,  # AHOI 缓冲区，单位米
  value = "spatialvalid",
  verbose = TRUE
)

# 筛选通过所有测试的记录（.summary == TRUE）
df_clean <- cc_result %>%
  filter(.summary) %>%
  select(-dataset, -starts_with("."))  # 丢弃临时列和 CoordinateCleaner 生成的标记列

cat("Clean records:", nrow(df_clean), "\n")
cat("Records flagged as problematic:", nrow(df_dataset_clean) - nrow(df_clean), "\n")

print(df_clean)


# 可选：IUCN 范围检查 (需要额外的范围数据)
# 如果有 IUCN 范围多边形数据，可以取消注释以下代码：
# library(sf)
# iucn_ranges <- read_sf("path/to/iucn/ranges.shp")
# df_clean <- cc_iucn(
#   x = df_clean,
#   range = iucn_ranges,`1`
#   lon = "longitude",
#   lat = "latitude",
#   species = "species",
#   buffer = 0,
#   value = "clean",
#   verbose = TRUE
# )


# 第四步：输出到 data/GBIF_after_coordinatecleaner.parquet
dir.create("data", recursive = TRUE, showWarnings = FALSE)
write_parquet(df_clean, "data/GBIF_after_coordinatecleaner.parquet")

cat("Output saved to: data/GBIF_after_coordinatecleaner.parquet\n")
