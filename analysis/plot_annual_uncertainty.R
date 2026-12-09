# 从项目根目录运行 Rscript analysis/plot_annual_uncertainty.R。
# 读取年度瓦片 CSV，各瓦片等权绘制 UNCERT 箱线图。
# UNCERT 是瓦片内的平均像元不确定性，计算时包含背景像元。
# 对年度瓦片中位数拟合线性趋势，并标注年度斜率。
# 输入和输出路径相对项目根目录。每次运行生成同名的 PNG 和 PDF。

input_dir <- file.path("LargeImages", "analysis")
output_path <- file.path("article", "figures", "annual_uncertainty")

years <- 2017L:2024L
width_mm <- 90L
height_mm <- 90L
font_family <- "Times New Roman"
box_color <- "#58778B"
trend_color <- "#8B1E2D"

read_tiles <- function(year) {
  path <- file.path(input_dir, glue::glue("tile_label_counts_{year}.csv"))
  tiles <- readr::read_csv(
    path,
    col_select = tidyselect::all_of(c("TILE", "YEAR", "UTM", "UNCERT")),
    col_types = readr::cols(
      TILE = readr::col_character(),
      YEAR = readr::col_integer(),
      UTM = readr::col_character(),
      UNCERT = readr::col_double()
    )
  )
  readr::stop_for_problems(tiles)

  keys <- tiles[c("UTM", "TILE")]
  values <- tiles$UNCERT
  observed <- values[!is.na(values)]
  stopifnot(
    "The CSV must contain records for its designated year" = nrow(tiles) > 0L &&
      isTRUE(all(tiles$YEAR == year)),
    "UTM and TILE must form a complete, unique key" = !anyNA(keys) &&
      anyDuplicated(keys) == 0L,
    "Uncertainty values must be in [0, 1] or missing" = !any(is.nan(values)) &&
      all(observed >= 0.0 & observed <= 1.0),
    "Each year must have at least one uncertainty value" = length(observed) > 0L
  )

  return(tiles)
}

annual_tiles <- purrr::map(years, read_tiles) |>
  dplyr::bind_rows()
annual_medians <- annual_tiles |>
  dplyr::summarize(
    UNCERT = stats::median(.data$UNCERT, na.rm = TRUE),
    .by = YEAR
  )
fit <- stats::lm(UNCERT ~ YEAR, data = annual_medians)
fitted_medians <- annual_medians |>
  dplyr::mutate(UNCERT = unname(stats::fitted(fit)))
slope_label <- scales::number(
  stats::coef(fit)[["YEAR"]],
  accuracy = 0.0001,
  style_negative = "minus"
)

plot_theme <- ggplot2::theme_classic(
  base_size = 10L,
  base_family = font_family
) +
  ggplot2::theme(
    text = ggplot2::element_text(color = "black"),
    plot.margin = ggplot2::margin(4L, 6L, 3L, 4L),
    panel.grid.major.y = ggplot2::element_line(
      color = "#E5E5E5",
      linewidth = 0.22
    ),
    axis.line = ggplot2::element_line(color = "black", linewidth = 0.25),
    axis.ticks = ggplot2::element_line(color = "black", linewidth = 0.25),
    axis.ticks.length = grid::unit(1L, "mm"),
    axis.text = ggplot2::element_text(size = 9L, color = "black"),
    axis.title.y = ggplot2::element_text(margin = ggplot2::margin(r = 4L)),
    legend.position = "inside",
    legend.position.inside = c(0.05, 0.96),
    legend.justification.inside = c(0.0, 1.0),
    legend.background = ggplot2::element_blank(),
    legend.key.width = grid::unit(6L, "mm"),
    legend.margin = ggplot2::margin(0L, 0L, 0L, 0L),
    legend.text = ggplot2::element_text(size = 11L, color = "black")
  )

uncertainty_plot <- ggplot2::ggplot(
  annual_tiles,
  ggplot2::aes(x = .data$YEAR, y = .data$UNCERT)
) +
  ggplot2::geom_boxplot(
    ggplot2::aes(group = .data$YEAR),
    color = box_color,
    fill = scales::alpha(box_color, 0.28),
    width = 0.58,
    linewidth = 0.42,
    staplewidth = 0.38,
    outlier.size = 1.1,
    coef = 1.5,
    na.rm = TRUE
  ) +
  ggplot2::geom_line(
    ggplot2::aes(color = "trend"),
    data = fitted_medians,
    linetype = "solid",
    linewidth = 0.9
  ) +
  ggplot2::scale_color_manual(
    values = c(trend = trend_color),
    labels = glue::glue("Slope = {slope_label}"),
    name = NULL
  ) +
  ggplot2::scale_x_continuous(
    breaks = years,
    expand = ggplot2::expansion(add = 0.6)
  ) +
  ggplot2::scale_y_continuous(
    limits = c(0.0, 1.0),
    breaks = seq(0.0, 1.0, by = 0.2),
    labels = scales::label_number(accuracy = 0.1),
    expand = ggplot2::expansion(mult = 0.0)
  ) +
  ggplot2::labs(x = NULL, y = "Mean uncertainty per tile") +
  plot_theme

dir.create(dirname(output_path), recursive = TRUE, showWarnings = FALSE)
png_file <- glue::glue("{output_path}.png")
pdf_file <- glue::glue("{output_path}.pdf")

grDevices::png(
  filename = png_file,
  width = width_mm,
  height = height_mm,
  units = "mm",
  res = 508L,
  type = "cairo",
  bg = "white"
)
figure <- ggplot2::ggplotGrob(uncertainty_plot)
grid::grid.newpage()
grid::grid.draw(figure)
invisible(grDevices::dev.off())

# Cairo 的 PDF 页面尺寸以整点保存，转换到最接近目标尺寸的点数。
pdf_inches <- round(c(width_mm, height_mm) * 72.0 / 25.4) / 72.0
grDevices::cairo_pdf(
  filename = pdf_file,
  width = pdf_inches[[1L]],
  height = pdf_inches[[2L]],
  family = font_family,
  bg = "white"
)
grid::grid.newpage()
grid::grid.draw(figure)
invisible(grDevices::dev.off())
logger::log_info(glue::glue("Figures written to {png_file} and {pdf_file}"))
