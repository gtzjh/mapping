#!/usr/bin/env Rscript

# 用途：
#   为 WCVP 未分类生活型物种补齐 GIFT Growth_form_1，并输出 lifeform_category。
# 流程：
#   规范化物种名，与 GIFT_species() 在线返回的名录精确匹配。
#   按 Growth_form_1 筛选出 tree、shrub、herb。
# 参考文档：
#   sync/step1_3_0_wcvp/README.md；
#   sync/step1_3_0_wcvp/README_WCVP.xlsx。
# 输入目录与命名：
#   sync/step1_3_0_wcvp/unclassified_lifeform_from_wcvp.csv。
# 本地缓存（sync/step1_3_0_wcvp/）：
#   trait_meta.csv 缓存 GIFT 性状元数据。存在时读取，缺失时调用
#   GIFT_traits_meta() 在线获取并写回该文件。
#   species_traits.csv 是可选的只读物种性状缓存。仅在 species_name 和
#   Growth_form_1 两列齐全且覆盖全部已匹配物种时采用。
#   缓存缺失或不满足上述条件时，通过 GIFT_traits() 在线获取性状。
# 输出目录与命名：
#   sync/step1_3_0_wcvp/classified_lifeform_from_GIFT.csv。
# 需配置参数：
#   TRAIT_IDS、INPUT_PATH、TRAIT_META_PATH、SPECIES_TRAITS_PATH、OUTPUT_PATH。
# 重要说明：
#   从仓库根目录运行 Rscript。

# dplyr 数据掩码中的列由 rlang 提供的代词引用。
.data <- rlang::.data

# 设置脚本参数
TRAIT_IDS <- "1.2.1"
INPUT_PATH <- file.path(
  "sync",
  "step1_3_0_wcvp",
  "unclassified_lifeform_from_wcvp.csv"
)
TRAIT_META_PATH <- file.path("sync", "step1_3_0_wcvp", "trait_meta.csv")
SPECIES_TRAITS_PATH <- file.path("sync", "step1_3_0_wcvp", "species_traits.csv")
OUTPUT_PATH <- file.path(
  "sync",
  "step1_3_0_wcvp",
  "classified_lifeform_from_GIFT.csv"
)

# 配置GIFT网络连接，禁用代理以直连
configure_gift_network <- function() {
  # 清除所有代理环境变量
  proxy_vars <- c(
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY"
  )
  Sys.unsetenv(proxy_vars)

  # 设置GIFT服务器的直连配置
  no_proxy <- "gift.uni-goettingen.de,.uni-goettingen.de,localhost,127.0.0.1"
  xfun::set_envvar(c(no_proxy = no_proxy, NO_PROXY = no_proxy))
  configured <- Sys.getenv(c("no_proxy", "NO_PROXY"), names = FALSE) == no_proxy
  return(invisible(configured))
}

# 规范化物种名（去掉杂交符号和空白）
normalize_taxon_name <- function(name) {
  # 替换杂交符号和空白，返回标准二名法格式
  normalized <- name |>
    stringr::str_replace_all(stringr::fixed("×"), " ") |>
    stringr::str_replace_all("\\b[xX]\\b", " ") |>
    stringr::str_squish()
  return(normalized)
}

# 从WCVP文件读取并清洗物种信息
prepare_wcvp_species <- function(input_path) {
  # 读取原始数据并提取相关字段
  species <- readr::read_csv(input_path, show_col_types = FALSE) |>
    # 标准化物种名并提取属名和种加词
    dplyr::mutate(
      genus_input = .data$genus,
      taxon_name = stringr::str_squish(.data$taxon_name),
      normalized_name = normalize_taxon_name(.data$taxon_name),
      genus = stringr::word(.data$normalized_name, 1L),
      epithet = stringr::word(.data$normalized_name, 2L),
      species_name = stringr::str_c(.data$genus, .data$epithet, sep = " "),
      has_species_rank = !is.na(.data$epithet)
    ) |>
    # 过滤掉无效的物种名记录
    dplyr::filter(
      !is.na(.data$taxon_name),
      nzchar(.data$taxon_name, keepNA = TRUE)
    ) |>
    # 仅保留关键列
    dplyr::select(
      "family",
      "genus_input",
      "taxon_name",
      "lifeform_description",
      "normalized_name",
      "genus",
      "epithet",
      "species_name",
      "has_species_rank"
    )
  return(species)
}

# 从GIFT数据库查询未精确匹配的物种
lookup_gift_species <- function(unmatched) {
  # 如果无未匹配物种，返回空表
  if (nrow(unmatched) == 0L) {
    return(tibble::tibble())
  }

  # 对单个物种进行GIFT库查询
  lookup_one <- function(species_name, genus, epithet) {
    lookup_result <- tryCatch(
      # 调用GIFT API查询该属和种加词
      GIFT::GIFT_species_lookup(genus, epithet, FALSE) |>
        tibble::as_tibble() |>
        dplyr::mutate(species_name = species_name),
      error = function(e) return(tibble::tibble())
    )
    return(lookup_result)
  }

  # 对所有未匹配物种并行查询并合并结果
  matches <- purrr::pmap_dfr(unmatched, lookup_one) |>
    # 过滤掉没有有效work_ID的结果
    dplyr::filter(!is.na(.data$work_ID), !is.na(.data$work_species)) |>
    # 按匹配质量指标排序
    dplyr::arrange(
      .data$species_name,
      dplyr::desc(.data$accepted),
      dplyr::desc(.data$resolved),
      dplyr::desc(.data$matched),
      dplyr::desc(.data$overallscore),
      dplyr::desc(.data$epithetscore)
    ) |>
    # 每个物种只保留排名最高的匹配
    dplyr::slice_head(n = 1L, by = "species_name") |>
    # 提取并重命名关键字段
    dplyr::transmute(
      .data$species_name,
      work_ID = as.character(.data$work_ID),
      gift_species = .data$work_species,
      gift_author = .data$work_author,
      .data$matched,
      .data$resolved,
      .data$accepted
    )
  return(matches)
}

# 将多个trait值折叠为分号分隔的字符串
collapse_trait_values <- function(values) {
  # 移除NA并排序
  vals <- sort(unique(stats::na.omit(values)))
  # 如果无值则返回NA，否则用分号连接
  if (!length(vals)) {
    return(NA_character_)
  }
  return(stringr::str_c(vals, collapse = "; "))
}

# 读取或下载trait元数据，并筛选目标trait
load_trait_meta <- function(trait_meta_path, trait_ids) {
  if (!file.exists(trait_meta_path)) {
    GIFT::GIFT_traits_meta() |> readr::write_csv(trait_meta_path, na = "")
  }

  meta <- readr::read_csv(trait_meta_path, show_col_types = FALSE) |>
    dplyr::filter(.data$Lvl3 %in% trait_ids) |>
    dplyr::select(trait_ID = "Lvl3", trait_name = "Trait2")
  return(meta)
}

# 从本地缓存或GIFT数据库获取Growth_form_1性状数据
load_growth_form_traits <- function(
  species_traits_path,
  matched_species,
  trait_ids,
  trait_meta
) {
  if (file.exists(species_traits_path)) {
    cached_traits <- readr::read_csv(
      species_traits_path,
      show_col_types = FALSE
    )
    required_columns <- c("species_name", "Growth_form_1")
    missing_columns <- setdiff(required_columns, names(cached_traits))
    if (length(missing_columns) == 0L) {
      matched_species_names <- sort(unique(matched_species$species_name))
      cached_species_names <- sort(unique(cached_traits$species_name))
      uncovered_species_names <- setdiff(
        matched_species_names,
        cached_species_names
      )

      if (length(uncovered_species_names) == 0L) {
        cached_values <- cached_traits |>
          dplyr::transmute(
            .data$species_name,
            trait_name = "Growth_form_1",
            trait_value = .data$Growth_form_1
          ) |>
          dplyr::distinct()
        return(cached_values)
      }

      message(
        "species_traits cache coverage incomplete: cached species count = ",
        length(cached_species_names),
        ", matched species count = ",
        length(matched_species_names),
        ", missing count = ",
        length(uncovered_species_names),
        "; falling back to online GIFT_traits()."
      )
    } else {
      message(
        "species_traits cache missing required columns: ",
        stringr::str_c(missing_columns, collapse = ", "),
        "; falling back to online GIFT_traits()."
      )
    }
  }

  online_values <- GIFT::GIFT_traits(trait_IDs = trait_ids) |>
    tibble::as_tibble() |>
    # 统一work_ID为字符类型
    dplyr::mutate(work_ID = as.character(.data$work_ID)) |>
    # 仅保留已匹配物种的性状数据
    dplyr::semi_join(
      dplyr::distinct(matched_species, .data$work_ID),
      by = "work_ID"
    ) |>
    # 将宽格式性状数据转换为长格式
    tidyr::pivot_longer(
      tidyselect::matches("^(trait_value|agreement|cv|n|references)_"),
      names_to = c(".value", "trait_ID"),
      names_pattern = "^(trait_value|agreement|cv|n|references)_(.+)$"
    ) |>
    # 去重并仅保留关键列
    dplyr::distinct(.data$work_ID, .data$trait_ID, .data$trait_value) |>
    dplyr::left_join(trait_meta, by = "trait_ID") |>
    dplyr::left_join(
      dplyr::distinct(matched_species, .data$species_name, .data$work_ID),
      by = "work_ID"
    ) |>
    dplyr::select("species_name", "trait_name", "trait_value")
  return(online_values)
}

# 配置GIFT网络连接
configure_gift_network()

# 创建输出目录
dir.create(dirname(OUTPUT_PATH), recursive = TRUE, showWarnings = FALSE)

# 读取并过滤trait元数据
trait_meta <- load_trait_meta(TRAIT_META_PATH, TRAIT_IDS)

# 读取并清洗WCVP未知物种列表
wcvp_species <- prepare_wcvp_species(INPUT_PATH)


# 提取具有完整属名和种加词的物种用于GIFT查询
lookup_species <- wcvp_species |>
  dplyr::filter(has_species_rank) |>
  dplyr::distinct(species_name, genus, epithet)


# 从GIFT数据库获取标准物种名列表
gift_species <- GIFT::GIFT_species() |>
  tibble::as_tibble() |>
  # 提取work_ID和物种名用于匹配
  dplyr::transmute(
    work_ID = as.character(work_ID),
    gift_species = stringr::str_squish(work_species),
    gift_author = work_author
  ) |>
  # 每个物种名仅保留一条记录
  dplyr::distinct(gift_species, .keep_all = TRUE)


# 精确匹配WCVP物种到GIFT数据库
matched_exact <- lookup_species |>
  # 基于物种名进行左连接
  dplyr::left_join(gift_species, by = c(species_name = "gift_species")) |>
  # 为未匹配物种标记匹配状态
  dplyr::mutate(
    gift_species = dplyr::if_else(is.na(work_ID), NA_character_, species_name),
    matched = dplyr::if_else(is.na(work_ID), NA, TRUE),
    resolved = dplyr::if_else(is.na(work_ID), NA, TRUE),
    accepted = dplyr::if_else(is.na(work_ID), NA, TRUE)
  )


# 精确匹配的物种进入下一步
matched_species <- matched_exact |>
  # 仅保留精确匹配成功的记录
  dplyr::filter(!is.na(work_ID)) |>
  # 每个物种仅保留一条记录
  dplyr::distinct(species_name, .keep_all = TRUE)

# 从本地缓存或GIFT获取Growth_form_1性状数据
trait_values <- load_growth_form_traits(
  SPECIES_TRAITS_PATH,
  matched_species,
  TRAIT_IDS,
  trait_meta
)

# 按物种聚合性状数据
traits_by_species <- matched_species |>
  # 提取匹配和来源信息
  dplyr::select(
    species_name,
    work_ID,
    gift_species,
    gift_author,
    matched,
    resolved,
    accepted
  ) |>
  # 关联性状值
  dplyr::left_join(trait_values, by = "species_name") |>
  # 按物种和trait分组并折叠多个trait值
  dplyr::summarise(
    trait_value = collapse_trait_values(trait_value),
    .by = c(
      species_name,
      work_ID,
      gift_species,
      gift_author,
      matched,
      resolved,
      accepted,
      trait_name
    )
  ) |>
  # 将长格式转回宽格式（每个trait为一列）
  tidyr::pivot_wider(names_from = trait_name, values_from = trait_value)

# 生成最终输出并保存
result <- wcvp_species |>
  # 关联GIFT匹配和性状数据
  dplyr::left_join(traits_by_species, by = "species_name") |>
  # 前四列沿用 step1_1 的 family、genus、taxon_name、lifeform_description。
  # 后续列记录名称规范化、GIFT 匹配和生活型分类结果。
  dplyr::select(
    family,
    genus = genus_input,
    taxon_name,
    lifeform_description,
    normalized_name,
    species_name,
    has_species_rank,
    work_ID,
    gift_species,
    gift_author,
    matched,
    resolved,
    accepted,
    lifeform_category = Growth_form_1
  ) |>
  # 按原始物种名排序
  dplyr::arrange(taxon_name)

# 计算筛选前后的记录数
total_records <- nrow(result)

# 筛选lifeform_category为tree、shrub或herb的记录
filtered_result <- result |>
  dplyr::filter(lifeform_category %in% c("tree", "shrub", "herb"))

kept_records <- nrow(filtered_result)
removed_records <- total_records - kept_records


# 统计排除的记录详情
excluded_result <- result |>
  dplyr::filter(!lifeform_category %in% c("tree", "shrub", "herb"))

excluded_other <- sum(
  excluded_result$lifeform_category == "other",
  na.rm = TRUE
)
excluded_na <- sum(is.na(excluded_result$lifeform_category))
excluded_other_values <- removed_records - excluded_other - excluded_na

# 打印统计信息
cat("\n=== lifeform_category 筛选统计 ===\n")
cat("筛选前总记录数：", total_records, "\n")
cat("保留的记录数：", kept_records, "\n")
cat("排除的记录数：", removed_records, "  其中：\n")
cat("  ├─ lifeform_category = 'other'：", excluded_other, "\n")
cat("  ├─ lifeform_category = NA（空值）：", excluded_na, "\n")
cat("  └─ 其他值：", excluded_other_values, "\n")
cat(
  "保留比例：",
  sprintf("%.2f%%", kept_records / total_records * 100L),
  "\n\n"
)

# 写入CSV文件
readr::write_csv(filtered_result, OUTPUT_PATH, na = "")
