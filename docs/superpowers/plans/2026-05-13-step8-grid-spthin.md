# Step8 Grid spThin Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace species-selected thinning in `step8_spThin.R` with fixed-grid thinning where every record in each grid is treated as one thinning group.

**Architecture:** Keep the workflow in the existing standalone R script. Read each parquet file once from `data/GBIF_after_GEE`, add internal row/grid/thinning-species columns, process one fixed grid at a time, collect kept row ids, restore original order, remove internal columns, and write one output parquet per input file.

**Tech Stack:** R, `dplyr`, `arrow`, `glue`, `logger`, `spThin`, repository Conda environment `mapping`.

---

### Task 1: Implement Fixed-Grid Whole-File Thinning

**Files:**
- Modify: `tests/test_step8_spThin.R`
- Modify: `datapreparation/step8_spThin.R`

- [ ] **Step 1: Replace Step8 tests with failing grid behavior tests**

Update `tests/test_step8_spThin.R` so it loads `step8_spThin.R` definitions before the final `run_step8_spthin()` call and verifies the new behavior:

```r
load_step8_definitions <- function(path) {
  lines <- readLines(path, warn = FALSE)
  main_start <- grep("^run_step8_spthin\\(\\)", lines)[1]
  if (is.na(main_start)) {
    stop(sprintf("Could not find run_step8_spthin() in %s", path))
  }

  suppressPackageStartupMessages(
    suppressWarnings(
      eval(parse(text = lines[seq_len(main_start - 1)]), envir = .GlobalEnv)
    )
  )
}

assert_assign_grid_cells_handles_positive_and_negative_coordinates <- function(path) {
  load_step8_definitions(path)

  input <- data.frame(
    decimalLongitude = c(-10.1, -10, -0.1, 0, 9.99, 10),
    decimalLatitude = c(-20.1, -20, -0.1, 0, 9.99, 10),
    stringsAsFactors = FALSE
  )

  output <- assign_grid_cells(
    input,
    lon_col = "decimalLongitude",
    lat_col = "decimalLatitude",
    grid_cell_size_degrees = 10
  )

  expected <- c(
    "lon_-2_lat_-3",
    "lon_-1_lat_-2",
    "lon_-1_lat_-1",
    "lon_0_lat_0",
    "lon_0_lat_0",
    "lon_1_lat_1"
  )

  if (!identical(output$.step8_grid_id, expected)) {
    stop(sprintf(
      "%s assign_grid_cells should return %s; got %s",
      path,
      paste(expected, collapse = ", "),
      paste(output$.step8_grid_id, collapse = ", ")
    ))
  }
}

assert_grid_processing_treats_all_records_as_one_group <- function(path) {
  load_step8_definitions(path)

  input <- data.frame(
    species = c("Species_a", "Species_b", "Species_c", NA),
    decimalLongitude = c(1, 1, 2, 3),
    decimalLatitude = c(1, 1, 2, 3),
    payload = c("first", "duplicate", "third", "fourth"),
    stringsAsFactors = FALSE
  )

  seen_species_values <- list()
  thin_runner <- function(data, species_col, lat_col, lon_col, ...) {
    seen_species_values[[length(seen_species_values) + 1L]] <<- unique(data[[species_col]])
    data.frame(
      Longitude = c(1, 2),
      Latitude = c(1, 2),
      stringsAsFactors = FALSE
    )
  }

  output <- process_file_data_by_grid(
    input,
    lat_col = "decimalLatitude",
    lon_col = "decimalLongitude",
    grid_cell_size_degrees = 10,
    thin_runner = thin_runner
  )

  expected_payload <- c("first", "third")
  if (!identical(output$data$payload, expected_payload)) {
    stop(sprintf(
      "%s grid thinning should keep payload %s; got %s",
      path,
      paste(expected_payload, collapse = ", "),
      paste(output$data$payload, collapse = ", ")
    ))
  }

  if (!identical(seen_species_values[[1]], "all_records")) {
    stop(sprintf(
      "%s spThin should receive one synthetic species value; got %s",
      path,
      paste(seen_species_values[[1]], collapse = ", ")
    ))
  }
}

assert_grid_processing_runs_each_grid_independently <- function(path) {
  load_step8_definitions(path)

  input <- data.frame(
    species = c("Species_a", "Species_a"),
    decimalLongitude = c(9.99, 10),
    decimalLatitude = c(0, 0),
    payload = c("left_grid", "right_grid"),
    stringsAsFactors = FALSE
  )

  call_sizes <- integer()
  thin_runner <- function(data, ...) {
    call_sizes <<- c(call_sizes, nrow(data))
    data.frame(
      Longitude = data$decimalLongitude,
      Latitude = data$decimalLatitude,
      stringsAsFactors = FALSE
    )
  }

  output <- process_file_data_by_grid(
    input,
    lat_col = "decimalLatitude",
    lon_col = "decimalLongitude",
    grid_cell_size_degrees = 10,
    thin_runner = thin_runner
  )

  if (!identical(call_sizes, c(1L, 1L))) {
    stop(sprintf(
      "%s should call thin_runner once per populated grid; got sizes %s",
      path,
      paste(call_sizes, collapse = ", ")
    ))
  }

  if (!identical(output$data$payload, input$payload)) {
    stop(sprintf(
      "%s adjacent grid records should both be retained; got %s",
      path,
      paste(output$data$payload, collapse = ", ")
    ))
  }
}

assert_process_file_data_by_grid_restores_original_order <- function(path) {
  load_step8_definitions(path)

  input <- data.frame(
    species = c("Species_a", "Species_b", "Species_c"),
    decimalLongitude = c(20, 0, 10),
    decimalLatitude = c(0, 0, 0),
    payload = c("third_grid", "first_grid", "second_grid"),
    stringsAsFactors = FALSE
  )

  thin_runner <- function(data, ...) {
    data.frame(
      Longitude = data$decimalLongitude,
      Latitude = data$decimalLatitude,
      stringsAsFactors = FALSE
    )
  }

  output <- process_file_data_by_grid(
    input,
    lat_col = "decimalLatitude",
    lon_col = "decimalLongitude",
    grid_cell_size_degrees = 10,
    thin_runner = thin_runner
  )

  if (!identical(output$data$payload, input$payload)) {
    stop(sprintf(
      "%s output should restore original order; got %s",
      path,
      paste(output$data$payload, collapse = ", ")
    ))
  }
}

path <- "datapreparation/step8_spThin.R"
assert_assign_grid_cells_handles_positive_and_negative_coordinates(path)
assert_grid_processing_treats_all_records_as_one_group(path)
assert_grid_processing_runs_each_grid_independently(path)
assert_process_file_data_by_grid_restores_original_order(path)
```

- [ ] **Step 2: Run the new tests and verify they fail for missing grid API**

Run:

```bash
conda run -n mapping Rscript tests/test_step8_spThin.R
```

Expected: FAIL because `assign_grid_cells()` or `process_file_data_by_grid()` is not found.

- [ ] **Step 3: Update the Step8 module comment and configuration**

Modify `datapreparation/step8_spThin.R` top comment to describe:

```r
#   1. 读取 data/GBIF_after_GEE 中匹配 .parquet 的文件。
#   2. 校验 decimalLatitude、decimalLongitude 等必需字段。
#   3. 将每个文件按 GRID_CELL_SIZE_DEGREES 固定经纬度网格分组。
#   4. 每个网格内把所有记录临时视为同一个物种，折叠重复经纬度后调用 spThin。
#   5. 合并所有网格保留记录，按原始行号恢复顺序后写入 data/GBIF_spThin。
```

Remove `TOP_SPECIES_FRACTION`. Add:

```r
GRID_CELL_SIZE_DEGREES <- 10               # 固定网格边长；单位为经纬度度数，必须为正数。
THIN_SPECIES_COL <- ".step8_thin_species"  # 内部临时物种列名；用于把网格内全部记录视为同一物种。
GRID_ID_COL <- ".step8_grid_id"            # 内部网格编号列名；用于固定经纬度网格分组。
THIN_SPECIES_VALUE <- "all_records"        # 内部临时物种值；所有记录使用同一个值参与 spThin。
```

- [ ] **Step 4: Replace species-selection helpers with grid helpers**

Delete `select_top_species()` and replace it with:

```r
assign_grid_cells <- function(
  data,
  lon_col,
  lat_col,
  grid_cell_size_degrees = GRID_CELL_SIZE_DEGREES,
  grid_id_col = GRID_ID_COL
) {
  validate_required_columns(data, c(lon_col, lat_col))

  lon_index <- floor(data[[lon_col]] / grid_cell_size_degrees)
  lat_index <- floor(data[[lat_col]] / grid_cell_size_degrees)

  data |>
    dplyr::mutate(
      "{grid_id_col}" := glue::glue(
        "lon_{lon_index}_lat_{lat_index}"
      ) |>
        as.character()
    )
}
```

- [ ] **Step 5: Add grid-level processing**

Add:

```r
process_grid_data <- function(
  grid_data,
  lat_col,
  lon_col,
  thin_distance_km = THIN_DISTANCE_KM,
  reps = THIN_REPS,
  thin_runner = run_spthin,
  max_deletion_ratio = MAX_DELETION_RATIO
) {
  input_rows <- nrow(grid_data)
  grid_id <- unique(grid_data[[GRID_ID_COL]])
  if (length(grid_id) != 1L) {
    stop("process_grid_data expects exactly one grid id.")
  }

  thinning_data <- grid_data |>
    dplyr::mutate("{THIN_SPECIES_COL}" := THIN_SPECIES_VALUE)

  collapsed <- collapse_duplicate_coordinates(
    thinning_data,
    lon_col = lon_col,
    lat_col = lat_col,
    species_col = THIN_SPECIES_COL
  )
  representatives <- collapsed$representatives
  duplicate_deleted <- nrow(collapsed$duplicates)

  if (nrow(representatives) < 2L) {
    kept_data <- representatives
    spthin_deleted <- 0L
  } else {
    thinned_coordinates <- thin_runner(
      representatives,
      species_col = THIN_SPECIES_COL,
      lat_col = lat_col,
      lon_col = lon_col,
      thin_distance_km = thin_distance_km,
      reps = reps
    )
    kept_data <- pick_thinned_representatives(
      representatives,
      thinned_coordinates,
      lon_col = lon_col,
      lat_col = lat_col
    )
    spthin_deleted <- nrow(representatives) - nrow(kept_data)
  }

  deleted_rows <- as.integer(duplicate_deleted + spthin_deleted)
  delete_ratio <- if (input_rows == 0L) 0 else deleted_rows / input_rows
  warn_large_deletion <- input_rows > 0L && delete_ratio > max_deletion_ratio
  log_step8(glue::glue(
    "grid={grid_id} input_rows={input_rows} duplicate_deleted={duplicate_deleted} ",
    "spthin_deleted={spthin_deleted} total_deleted={deleted_rows} ",
    "delete_ratio={round(delete_ratio * 100, 2)}%"
  ), warn = warn_large_deletion)

  list(
    data = kept_data,
    input_rows = input_rows,
    deleted_rows = deleted_rows,
    delete_ratio = delete_ratio
  )
}
```

- [ ] **Step 6: Add file-level grid processing**

Add:

```r
process_file_data_by_grid <- function(
  data,
  lat_col,
  lon_col,
  grid_cell_size_degrees = GRID_CELL_SIZE_DEGREES,
  thin_distance_km = THIN_DISTANCE_KM,
  reps = THIN_REPS,
  thin_runner = run_spthin,
  max_deletion_ratio = MAX_DELETION_RATIO
) {
  validate_required_columns(data, c(lat_col, lon_col))
  reserved_columns <- c(INTERNAL_ROW_ID_COL, GRID_ID_COL, THIN_SPECIES_COL)
  conflicting_columns <- intersect(reserved_columns, names(data))
  if (length(conflicting_columns) > 0L) {
    stop(glue::glue(
      "Input data already contains reserved internal columns: ",
      "{paste(conflicting_columns, collapse = ', ')}"
    ))
  }

  data_with_grid <- data |>
    dplyr::mutate(
      "{INTERNAL_ROW_ID_COL}" := dplyr::row_number(),
      "{THIN_SPECIES_COL}" := THIN_SPECIES_VALUE
    ) |>
    assign_grid_cells(
      lon_col = lon_col,
      lat_col = lat_col,
      grid_cell_size_degrees = grid_cell_size_degrees
    )

  grid_ids <- data_with_grid |>
    dplyr::pull(.data[[GRID_ID_COL]]) |>
    unique() |>
    sort()

  processed_grids <- lapply(grid_ids, function(current_grid_id) {
    tryCatch({
      grid_rows <- data_with_grid |>
        dplyr::filter(.data[[GRID_ID_COL]] == current_grid_id)
      process_grid_data(
        grid_rows,
        lat_col = lat_col,
        lon_col = lon_col,
        thin_distance_km = thin_distance_km,
        reps = reps,
        thin_runner = thin_runner,
        max_deletion_ratio = max_deletion_ratio
      )
    }, error = function(error) {
      log_step8(glue::glue(
        "grid={current_grid_id} status=error message={conditionMessage(error)}"
      ), warn = TRUE)
      stop(glue::glue(
        "Failed to process grid {current_grid_id}: {conditionMessage(error)}"
      ))
    })
  })

  kept_row_ids <- processed_grids |>
    lapply(function(result) result$data[[INTERNAL_ROW_ID_COL]]) |>
    unlist(use.names = FALSE)

  output_data <- data_with_grid |>
    dplyr::filter(.data[[INTERNAL_ROW_ID_COL]] %in% kept_row_ids) |>
    dplyr::arrange(.data[[INTERNAL_ROW_ID_COL]]) |>
    dplyr::select(
      -dplyr::all_of(c(INTERNAL_ROW_ID_COL, GRID_ID_COL, THIN_SPECIES_COL))
    )
  deleted_rows <- nrow(data) - nrow(output_data)

  list(data = output_data, deleted_rows = as.integer(deleted_rows))
}
```

- [ ] **Step 7: Wire `process_input_file()` and logging to grid workflow**

In `process_input_file()`:

```r
input_data <- arrow::read_parquet(input_file) |>
  as.data.frame()
validate_required_columns(input_data, c(LAT_COL, LON_COL))

data_with_grid <- assign_grid_cells(
  input_data,
  lon_col = LON_COL,
  lat_col = LAT_COL,
  grid_cell_size_degrees = GRID_CELL_SIZE_DEGREES
)
grid_count <- length(unique(data_with_grid[[GRID_ID_COL]]))
log_step8(glue::glue(
  "file_input input_file={input_file} input_rows={nrow(input_data)} ",
  "grid_cell_size_degrees={GRID_CELL_SIZE_DEGREES} grid_count={grid_count}"
))

processed_result <- process_file_data_by_grid(
  input_data,
  lat_col = LAT_COL,
  lon_col = LON_COL,
  grid_cell_size_degrees = GRID_CELL_SIZE_DEGREES,
  thin_distance_km = thin_distance_km,
  reps = reps,
  max_deletion_ratio = max_deletion_ratio
)
```

Remove file-level species counts and selected-species logging.

- [ ] **Step 8: Update `run_step8_spthin()` config logging**

Log the grid size instead of the species fraction:

```r
log_step8(glue::glue(
  "config input_dir={INPUT_DIR} output_dir={OUTPUT_DIR} parquet_file_pattern={PARQUET_FILE_PATTERN} ",
  "grid_cell_size_degrees={GRID_CELL_SIZE_DEGREES} thin_distance_km={THIN_DISTANCE_KM} ",
  "reps={THIN_REPS} max_deletion_ratio={MAX_DELETION_RATIO} random_seed={RANDOM_SEED}"
))
```

- [ ] **Step 9: Run tests and verify they pass**

Run:

```bash
conda run -n mapping Rscript tests/test_step8_spThin.R
```

Expected: PASS with no errors.

- [ ] **Step 10: Self-review implementation**

Check:

```bash
rg -n "TOP_SPECIES_FRACTION|select_top_species|target_species|selected_species" datapreparation/step8_spThin.R tests/test_step8_spThin.R
rg -n "GRID_CELL_SIZE_DEGREES|process_file_data_by_grid|process_grid_data|assign_grid_cells" datapreparation/step8_spThin.R tests/test_step8_spThin.R
```

Expected: first command returns no active old workflow references; second command shows the new grid workflow.

### Task 2: Update README Step8 Description

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Update Step8 description**

Replace the Step8 explanation with:

```markdown
- 说明：每个输入文件内部按固定 `10° x 10°` 经纬度网格分块；每个网格内所有记录临时视为同一个稀疏化对象，先折叠重复坐标，再执行 `spThin`。跨网格边界不做距离协调，因此相邻网格边界附近可能保留距离较近的点。
```

- [ ] **Step 2: Verify README no longer describes top species selection**

Run:

```bash
rg -n "前 1%|TOP_SPECIES|物种串行|top species" README.md
```

Expected: no matches in the Step8 section.

### Task 3: Final Verification

**Files:**
- Verify only.

- [ ] **Step 1: Run the Step8 R tests**

Run:

```bash
conda run -n mapping Rscript tests/test_step8_spThin.R
```

Expected: PASS.

- [ ] **Step 2: Run R parse check for the modified script**

Run:

```bash
conda run -n mapping Rscript -e "parse('datapreparation/step8_spThin.R'); invisible(TRUE)"
```

Expected: exits successfully with no parse error.

- [ ] **Step 3: Review git diff**

Run:

```bash
git diff -- datapreparation/step8_spThin.R tests/test_step8_spThin.R README.md
```

Expected: diff is limited to fixed-grid Step8 thinning, related tests, and README wording.
