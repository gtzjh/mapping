# 使用 `spThin` 对 GBIF occurrence 点位做空间稀疏化（thinning）
# - 输入：`data/GBIF_occurrences.parquet`
# - 处理：按“年份 × 物种”分别运行 `thin()`（`thin.par = 0.05` 度、`reps = 100`）
# - 回连：将保留下来的点位按坐标/物种与原始记录 inner_join，以保留完整字段
# - 输出：按年份导出到 `data/thinned/{year}.parquet`

library(spThin)
library(arrow)
library(tidyverse)
library(glue)


# 读取 data/GBIF_occurrences.parquet 文件
df <- read_parquet("data/GBIF_after_coordinatecleaner.parquet")


# 遍历年份，对每个年份进行稀疏化处理
for (y in unique(df$year)[1]) {

  df_year <- df %>% filter(year == y)

  # 用一个列表存储所有的结果
  thinned_list <- list()
  
  for (s in head(unique(df_year$species), 20)) {
  # for (s in unique(df_year$species)) {

    df_species_year <- df_year %>% filter(species == s)

    # 执行空间稀疏化操作
    thinned_results <- thin(
      loc.data = df_species_year,         # 变量名
      lat.col = "latitude",               # 纬度列名
      long.col = "longitude",             # 经度列名
      spec.col = "species",               # 物种列名
      thin.par = 0.005,                   # 核心参数：保留的记录之间至少相隔的距离（单位：km）。
      reps = 20,                          # 算法重复运行的次数，设为 20 。
      locs.thinned.list.return = TRUE,    # 必须为 TRUE，在内存中保留结果以便后续评估
      write.files = FALSE,                # 必须为 TRUE，将清洗后的结果输出为本地文件
      # max.files = 1,                    # 最多输出几个结果文件（保存记录数最多的前几个）
      out.dir = ".cache/thinned",         # 输出清洗后 CSV 文件的目标文件夹路径
      out.base = glue("{y}_{s}"),         # 输出文件名的前缀
      write.log.file = FALSE,             # 自动生成运行日志
      verbose = FALSE                     # 在控制台打印运行进度
    )

    # 从多次重复中选出保留记录数最多的结果（最优结果）
    best_idx <- which.max(sapply(thinned_results, nrow))
    thinned_df <- thinned_results[[best_idx]]

    # 检查被删除了多少记录
    deleted_records <- round((nrow(df_species_year) - nrow(thinned_df)) / nrow(df_species_year) * 100, 2)
    print(glue("{deleted_records} % records were deleted for {s}, remaining: {nrow(thinned_df)}"))

    # 把物种名称放进去
    thinned_df[["species"]] <- s

    # 把thinned_df和df按照 species, latitude, longitude 进行inner_join
    # 注意
    # thinned_df <- df 的字段匹配对照
    #  Longitude <- longitude
    #  Latitude  <- latitude
    #  species   <- species
    thinned_df_joined <- inner_join(
      df_species_year, thinned_df,
      by = c(
        "species" = "species",
        "latitude" = "Latitude",
        "longitude" = "Longitude"
      )
    )

    # 存储
    thinned_list[[s]] <- thinned_df_joined
  }

  # 把一个年份内的合并起来
  thinned_yearly <- bind_rows(thinned_list)
  
  # 把一年的导出到 data/thinned/ 目录下，保存为 parquet文件，使用年份命名
  dir.create("data/thinned", recursive = TRUE, showWarnings = FALSE)
  write_parquet(thinned_yearly, glue("data/thinned/{y}.parquet"))
  
}