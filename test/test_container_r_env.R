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

script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
script_path <- normalizePath(sub("^--file=", "", script_arg[[1]]))
expected_version_path <- file.path(dirname(script_path), "expected_r_version.txt")

r_version <- as.character(getRversion())
if (!file.exists(expected_version_path)) {
  stop(sprintf("Expected version marker file not found: %s", expected_version_path))
}

expected_r_version <- trimws(readLines(expected_version_path, warn = FALSE, n = 1))
if (!nzchar(expected_r_version)) {
  stop(sprintf("Expected version marker file is empty: %s", expected_version_path))
}

if (!identical(r_version, expected_r_version)) {
  stop(sprintf("Expected R %s, but found R %s", expected_r_version, r_version))
}

message(sprintf("Detected R version: %s", r_version))

for (pkg in required_packages) {
  suppressPackageStartupMessages(
    library(pkg, character.only = TRUE)
  )
  message(sprintf("Loaded %s %s", pkg, as.character(packageVersion(pkg))))
}

message("All required R packages loaded successfully.")
