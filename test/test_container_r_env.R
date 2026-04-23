required_packages <- c(
  "CoordinateCleaner",
  "arrow",
  "tidyverse",
  "terra",
  "rnaturalearth",
  "glue",
  "spThin",
  "parallel",
  "logger"
)

r_version <- getRversion()
if (r_version < "4.5.0" || r_version >= "4.6.0") {
  stop(sprintf("Expected R 4.5.x, but found R %s", as.character(r_version)))
}

message(sprintf("Detected R version: %s", as.character(r_version)))

for (pkg in required_packages) {
  suppressPackageStartupMessages(
    library(pkg, character.only = TRUE)
  )
  message(sprintf("Loaded %s %s", pkg, as.character(packageVersion(pkg))))
}

message("All required R packages loaded successfully.")
