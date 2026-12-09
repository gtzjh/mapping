# 从项目根目录运行 Rscript analysis/plot_annual_genus_area.R。
# 读取年度瓦片面积表（km²），绘制四属的分组柱状图和线性趋势图。
# 趋势线图例显示线性回归斜率，数值按 10⁵ km²/年换算。
# 将 190 × 130 mm 的合图导出为同名的 PNG 和 PDF。

# 输出路径相对于项目根目录，默认使用带运行时间的临时目录。
run_time <- format(Sys.time(), "%Y%m%d-%H%M%S")
output_path <- file.path(
  ".tmp",
  glue::glue("{run_time}-AnnualGenusSlope"),
  "annual_trend"
)

input_dir <- file.path("LargeImages", "analysis")
years <- 2017L:2024L
genus_colors <- c(
  Alnus = "#58778B",
  Betula = "#A07E55",
  Fagus = "#668476",
  Populus = "#8B657B"
)
area_columns <- toupper(names(genus_colors))
area_axis_label <- "Area (10\u2075 km\u00b2)"
area_scale <- 1e-5
area_labels <- scales::label_number(scale = area_scale)
font_family <- "Times New Roman"

annual_areas <- purrr::map(years, function(year) {
  path <- file.path(input_dir, glue::glue("tile_label_counts_{year}.csv"))
  columns <- c("TILE", "YEAR", "UTM", area_columns)
  tiles <- readr::read_csv(
    path,
    col_select = tidyselect::all_of(columns),
    col_types = readr::cols(
      .default = readr::col_double(),
      TILE = readr::col_character(),
      YEAR = readr::col_integer(),
      UTM = readr::col_character()
    )
  )
  readr::stop_for_problems(tiles)
  keys <- tiles[c("UTM", "TILE")]
  areas <- as.matrix(tiles[area_columns])
  stopifnot(
    "The CSV must contain records for its designated year" = nrow(tiles) > 0L &&
      isTRUE(all(tiles$YEAR == year)),
    "UTM and TILE must form a complete, unique key" = !anyNA(keys) &&
      anyDuplicated(keys) == 0L,
    "Genus areas must be finite and nonnegative" = is.finite(areas) &
      areas >= 0.0
  )

  annual <- tiles |>
    dplyr::summarize(dplyr::across(tidyselect::all_of(area_columns), sum)) |>
    tidyr::pivot_longer(
      tidyselect::all_of(area_columns),
      names_to = "genus",
      values_to = "area"
    ) |>
    dplyr::mutate(year = year)
  return(annual)
}) |>
  dplyr::bind_rows() |>
  dplyr::mutate(
    genus = factor(
      .data$genus,
      levels = area_columns,
      labels = names(genus_colors)
    )
  )

genus_gradients <- purrr::map(genus_colors, function(color) {
  pale <- grDevices::colorRampPalette(c(color, "white"))(4L)[[3L]]
  fill <- grid::linearGradient(
    colours = c(color, pale),
    x1 = 0.5,
    y1 = 1.0,
    x2 = 0.5,
    y2 = 0.0,
    group = FALSE
  )
  return(fill)
})

plot_theme <- ggplot2::theme_classic(
  base_size = 10L,
  base_family = font_family
) +
  ggplot2::theme(
    text = ggplot2::element_text(color = "black"),
    plot.margin = ggplot2::margin(19L, 6L, 4L, 6L),
    panel.grid.major.y = ggplot2::element_line(
      color = "#E5E5E5",
      linewidth = 0.22
    ),
    axis.line = ggplot2::element_line(color = "black", linewidth = 0.25),
    axis.ticks = ggplot2::element_line(color = "black", linewidth = 0.25),
    axis.ticks.length = grid::unit(1L, "mm"),
    axis.text = ggplot2::element_text(size = 9L, color = "black"),
    axis.text.x = ggplot2::element_text(angle = 45L, hjust = 1L, vjust = 1L),
    axis.title.y = ggplot2::element_text(margin = ggplot2::margin(r = 3L)),
    plot.tag = ggplot2::element_text(
      face = "bold",
      size = 10.5,
      hjust = 1L,
      vjust = 0L,
      margin = ggplot2::margin(r = 3L, b = 7L)
    ),
    plot.tag.position = c(0.0, 1.0),
    plot.tag.location = "panel"
  )

grouped_area <- ggplot2::ggplot(
  annual_areas,
  ggplot2::aes(x = .data$year, y = .data$area, fill = .data$genus)
) +
  ggplot2::geom_col(
    position = ggplot2::position_dodge2(padding = 0.15),
    width = 0.74
  ) +
  ggplot2::scale_x_continuous(breaks = years) +
  ggplot2::scale_y_continuous(
    limits = c(0.0, NA_real_),
    breaks = scales::breaks_pretty(n = 5L),
    labels = area_labels,
    expand = ggplot2::expansion(mult = c(0.0, 0.07))
  ) +
  ggplot2::scale_fill_manual(
    values = genus_gradients,
    name = NULL,
    guide = ggplot2::guide_legend(
      override.aes = list(fill = unname(genus_colors))
    )
  ) +
  ggplot2::labs(x = NULL, y = area_axis_label, tag = "(a)") +
  plot_theme +
  ggplot2::theme(
    legend.position = "bottom",
    legend.margin = ggplot2::margin(0L, 0L, 0L, 0L),
    legend.key.size = grid::unit(3.5, "mm"),
    legend.key.spacing.x = grid::unit(5L, "mm"),
    legend.text = ggplot2::element_text(face = "italic", size = 10L)
  )

trend_plots <- purrr::imap(genus_colors, function(color, genus) {
  annual <- dplyr::filter(annual_areas, .data$genus == .env$genus)
  fit <- stats::lm(area ~ year, data = annual)
  annual$fitted_area <- stats::fitted(fit)
  slope <- scales::number(
    stats::coef(fit)[["year"]],
    accuracy = 0.001,
    scale = area_scale,
    style_negative = "minus"
  )
  slope_label <- glue::glue("Slope = {slope}")
  genus_position <- match(genus, names(genus_colors))
  tag <- glue::glue("({letters[[genus_position + 1L]]})")

  figure <- ggplot2::ggplot(annual, ggplot2::aes(x = .data$year)) +
    ggplot2::geom_line(
      ggplot2::aes(y = .data$fitted_area, color = "trend"),
      linewidth = 0.62
    ) +
    ggplot2::geom_point(
      ggplot2::aes(y = .data$area),
      shape = 21L,
      size = 2.05,
      stroke = 0.4,
      color = color,
      fill = scales::alpha(color, 0.65)
    ) +
    ggplot2::scale_x_continuous(breaks = years) +
    ggplot2::scale_y_continuous(
      breaks = scales::breaks_extended(n = 4L),
      labels = area_labels,
      expand = ggplot2::expansion(mult = c(0.10, 0.16))
    ) +
    ggplot2::scale_color_manual(
      values = color,
      breaks = "trend",
      labels = slope_label,
      name = NULL
    ) +
    ggplot2::labs(
      x = NULL,
      y = if (genus_position == 2L) area_axis_label else NULL,
      tag = tag
    ) +
    plot_theme +
    ggplot2::theme(
      legend.position = "inside",
      legend.position.inside = c(0.02, 0.98),
      legend.justification.inside = c(0.0, 1.0),
      legend.margin = ggplot2::margin(0L, 0L, 0L, 0L),
      legend.key.width = grid::unit(4L, "mm"),
      legend.key.height = grid::unit(3.5, "mm"),
      legend.text = ggplot2::element_text(size = 9L)
    )
  return(figure)
})

output_dir <- dirname(output_path)
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)
if (!dir.exists(output_dir)) {
  stop(
    glue::glue("Could not create output directory: {output_dir}"),
    call. = FALSE
  )
}
png_file <- glue::glue("{output_path}.png")
pdf_file <- glue::glue("{output_path}.pdf")
width_mm <- 190L
height_mm <- 130L
grDevices::png(
  png_file,
  width = width_mm,
  height = height_mm,
  units = "mm",
  res = 508L,
  type = "cairo",
  bg = "white"
)
grid::grid.newpage()

legend <- gtable::gtable_filter(
  ggplot2::ggplotGrob(grouped_area),
  "^guide-box-bottom$"
)
overview <- grouped_area + ggplot2::theme(legend.position = "none")
panels <- purrr::map(c(list(overview), trend_plots), ggplot2::ggplotGrob)
shared_widths <- do.call(grid::unit.pmax, purrr::map(panels, "widths"))
panels <- purrr::map(panels, function(panel) {
  panel$widths <- shared_widths
  return(panel)
})
page <- grid::frameGrob(
  layout = grid::grid.layout(
    nrow = 3L,
    ncol = 3L,
    heights = grid::unit.c(
      grid::unit(c(1.0, 1.0), "null"),
      grid::unit(8L, "mm")
    )
  )
)
page <- grid::placeGrob(
  page,
  panels[[1L]],
  row = 1L,
  col = c(1L, 2L)
)
page <- grid::placeGrob(
  page,
  panels[[2L]],
  row = 1L,
  col = 3L
)
for (column in 1L:3L) {
  page <- grid::placeGrob(page, panels[[column + 2L]], row = 2L, col = column)
}
page <- grid::placeGrob(page, legend, row = 3L, col = c(1L, 3L))

grid::grid.draw(page)
invisible(grDevices::dev.off())
logger::log_info(glue::glue("Figure written to {png_file}"))

grDevices::cairo_pdf(
  filename = pdf_file,
  width = width_mm / 25.4,
  height = height_mm / 25.4,
  family = font_family,
  bg = "white"
)
grid::grid.newpage()
grid::grid.draw(page)
invisible(grDevices::dev.off())
logger::log_info(glue::glue("Figure written to {pdf_file}"))
