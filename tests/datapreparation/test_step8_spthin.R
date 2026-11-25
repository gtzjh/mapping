# Run from the repository root: Rscript --vanilla tests/datapreparation/test_step8_spthin.R
# Tiny synthetic fixtures only; no annual input data or spatial split tests.
# Native spThin fixtures use reps = 3; PSOCK cases start at most four local workers.

assert_true <- function(value, label) {
  if (!isTRUE(value)) stop(paste("Assertion failed:", label), call. = FALSE)
}

assert_identical <- function(actual, expected, label) {
  if (!identical(actual, expected)) {
    stop(
      paste(
        "Assertion failed:",
        label,
        "\nactual:",
        paste(capture.output(str(actual)), collapse = " "),
        "\nexpected:",
        paste(capture.output(str(expected)), collapse = " ")
      ),
      call. = FALSE
    )
  }
}

# Check that expr errors; an optional pattern checks the message. Return the error.
assert_error <- function(expr, label, pattern = NULL) {
  error <- tryCatch(
    {
      force(expr)
      NULL
    },
    error = base::identity
  )
  assert_true(inherits(error, "error"), paste(label, "must error"))
  if (!is.null(pattern)) {
    assert_true(
      grepl(pattern, conditionMessage(error), ignore.case = TRUE),
      paste(label, "must explain", pattern)
    )
  }
  invisible(error)
}

run_step8_acceptance <- function() {
  failures <- character()
  test_case <- function(label, code) {
    tryCatch(
      {
        force(code)
        cat("PASS:", label, "\n")
      },
      error = function(error) {
        failures <<- c(
          failures,
          paste(label, conditionMessage(error), sep = ": ")
        )
        cat("FAIL:", label, "-", conditionMessage(error), "\n")
      }
    )
  }
  artifact_dir <- "tests/test_data/spthin"
  dir.create(artifact_dir, recursive = TRUE, showWarnings = FALSE)
  work_dir <- tempfile("unit-", tmpdir = artifact_dir)
  dir.create(work_dir)
  work_dir <- normalizePath(work_dir, mustWork = TRUE)
  old_wd <- getwd()
  completed <- FALSE
  # Keep the work directory after a failure or when a staged write file remains.
  on.exit(
    {
      setwd(old_wd)
      staged_files <- list.files(work_dir, all.files = TRUE, recursive = TRUE)
      has_failure_artifact <- any(startsWith(
        basename(staged_files),
        ".step8-write-"
      ))
      if (completed && length(failures) == 0L && !has_failure_artifact) {
        unlink(work_dir, recursive = TRUE)
      } else {
        message("Preserved Step8 unit failure artifacts: ", work_dir)
      }
    },
    add = TRUE
  )
  module_file <- normalizePath("datapreparation/step8_spThin.R")
  module <- new.env(parent = globalenv())

  test_case("source is safe from an unrelated directory and leaves RNG/files alone", {
    set.seed(937)
    seed_before <- .Random.seed
    setwd(work_dir)
    files_before <- list.files(all.files = TRUE, recursive = TRUE)
    suppressPackageStartupMessages(source(
      module_file,
      local = module,
      encoding = "UTF-8"
    ))
    assert_identical(.Random.seed, seed_before, "source does not reset RNG")
    assert_identical(
      list.files(all.files = TRUE, recursive = TRUE),
      files_before,
      "source does not produce files"
    )
    assert_true(is.function(module$main), "main is defined")
    setwd(old_wd)
  })
  setwd(old_wd)
  assert_true(
    is.function(module$process_input_file),
    "production module sourced successfully"
  )

  make_data <- function(
    id = seq_len(4L),
    species = rep("oak", length(id)),
    lon = seq_along(id),
    lat = rep(1, length(id))
  ) {
    data.frame(
      id = id,
      species = species,
      decimalLatitude = lat,
      decimalLongitude = lon,
      stringsAsFactors = FALSE
    )
  }
  keep_all <- function(
    data,
    species_col,
    lat_col,
    lon_col,
    thin_distance_km,
    reps
  ) {
    data.frame(Longitude = data[[lon_col]], Latitude = data[[lat_col]])
  }
  fail_runner <- function(
    data,
    species_col,
    lat_col,
    lon_col,
    thin_distance_km,
    reps
  ) {
    stop("run_spthin should not be called")
  }
  write_source <- function(data, name, chunk_size = 3L, schema = NULL) {
    input <- file.path(work_dir, name)
    table <- arrow::Table$create(data, schema = schema)
    arrow::write_parquet(table, input, chunk_size = chunk_size)
    input
  }
  read_bytes <- function(path) readBin(path, "raw", n = file.info(path)$size)
  # Expected first source rows use fixture keys, not the production coordinate code.
  annual_first_rows <- function(keys, random_seed = 6L) {
    old_kind <- RNGkind()
    had_seed <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
    old_seed <- if (had_seed) get(".Random.seed", envir = .GlobalEnv) else NULL
    on.exit(
      {
        do.call(RNGkind, as.list(old_kind))
        if (had_seed) {
          assign(".Random.seed", old_seed, envir = .GlobalEnv)
        } else if (
          exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
        ) {
          rm(".Random.seed", envir = .GlobalEnv)
        }
      },
      add = TRUE
    )
    RNGkind("L'Ecuyer-CMRG", "Inversion", "Rejection")
    set.seed(random_seed)
    shuffled <- sample.int(length(keys))
    sort(shuffled[!duplicated(keys[shuffled])])
  }
  # Replace one module binding; return a function that restores the original state.
  override_module <- function(name, value) {
    had_binding <- exists(name, envir = module, inherits = FALSE)
    original <- if (had_binding) {
      get(name, envir = module, inherits = FALSE)
    } else {
      NULL
    }
    assign(name, value, envir = module)
    function() {
      if (had_binding) {
        assign(name, original, envir = module)
      } else {
        rm(list = name, envir = module)
      }
    }
  }
  assert_parquet_subset <- function(input, output, kept_rows, label) {
    source <- arrow::read_parquet(input, as_data_frame = FALSE)
    actual <- arrow::read_parquet(output, as_data_frame = FALSE)
    assert_true(
      actual$schema$Equals(source$schema),
      paste(label, "full Arrow schema")
    )
    expected <- as.data.frame(source)[sort(kept_rows), , drop = FALSE]
    rownames(expected) <- NULL
    assert_identical(
      as.data.frame(actual),
      expected,
      paste(label, "all selected fields in source row order")
    )
  }
  count_names <- c("output_rows", "duplicate_deleted", "spthin_deleted")
  annual_count_names <- c(
    "input_rows",
    count_names,
    "deleted_rows",
    "annual_delete_ratio"
  )
  # Inner results have four fields; annual results have eight scalar fields.
  assert_compact <- function(value, label, allow_kept_rows = FALSE) {
    assert_true(is.list(value), paste(label, "is a list"))
    if (allow_kept_rows) {
      assert_identical(
        names(value),
        c("kept_rows", count_names),
        paste(label, "ordered four-field schema")
      )
      assert_true(
        is.integer(value$kept_rows) &&
          !anyNA(value$kept_rows) &&
          !anyDuplicated(value$kept_rows),
        paste(label, "unique integer source rows")
      )
      assert_identical(
        value$kept_rows,
        sort(value$kept_rows),
        paste(label, "source row order")
      )
      assert_true(
        length(value$kept_rows) == value$output_rows,
        paste(label, "retained row count")
      )
      scalar_counts <- count_names
    } else {
      assert_identical(
        sort(names(value)),
        sort(c(annual_count_names, "input_file", "output_file")),
        paste(label, "exact eight-field schema")
      )
      scalar_counts <- annual_count_names
      for (name in c("input_file", "output_file")) {
        assert_true(
          is.character(value[[name]]) &&
            length(value[[name]]) == 1L &&
            !is.na(value[[name]]),
          paste(label, "scalar path", name)
        )
      }
    }
    for (name in scalar_counts) {
      assert_true(
        is.numeric(value[[name]]) &&
          length(value[[name]]) == 1L &&
          is.finite(value[[name]]) &&
          value[[name]] >= 0,
        paste(label, "finite nonnegative scalar", name)
      )
    }
    if (!allow_kept_rows) {
      assert_true(
        value$deleted_rows == value$duplicate_deleted + value$spthin_deleted &&
          value$input_rows == value$output_rows + value$deleted_rows,
        paste(label, "annual count balance")
      )
      expected_ratio <- if (value$input_rows == 0L) {
        0
      } else {
        value$deleted_rows / value$input_rows
      }
      assert_true(
        value$annual_delete_ratio == expected_ratio,
        paste(label, "annual ratio")
      )
    }
  }
  # Six selected groups each contain an exact duplicate and one nearby neighbor;
  # the final species must pass through with both duplicate coordinates intact.
  fixture <- make_data(
    20L:1L,
    c(rep(c("pine", "birch", "oak"), each = 6L), "rest", "rest"),
    c(rep(c(1, 1, 1.000001, 21, 21, 21.000001), 3L), 5, 5)
  )
  parallel_run <- function(data = fixture, workers = 2L, ...) {
    module$process_file_data_by_grid(
      data,
      workers = workers,
      random_seed = 6L,
      grid_cell_size_degrees = 20,
      top_species_ratio = 0.75,
      reps = 3L,
      large_group_rows = 6L,
      ...
    )
  }
  # Direct helper fixtures do not call spThin or start worker processes.
  helper_data <- make_data(
    8L:1L,
    c(rep("a", 3L), rep("b", 3L), "rest", "rest"),
    seq_len(8L)
  )
  helper_index <- list(
    groups = data.frame(
      grid_id = rep("lon_0_lat_0", 2L),
      species = c("a", "b"),
      input_rows = c(3L, 3L)
    ),
    row_groups = list(1:3, 4:6),
    selected_rows = 1:6,
    passthrough_rows = 7:8,
    selected_species = 2L,
    total_species = 3L,
    grid_count = 1L
  )
  helper_results <- list(
    list(kept_rows = c(3L, 1L), duplicate_deleted = 1L, spthin_deleted = 0L),
    list(kept_rows = 5L, duplicate_deleted = 0L, spthin_deleted = 2L)
  )
  species_result_names <- c("kept_rows", "duplicate_deleted", "spthin_deleted")

  # Input checks, ranking, grids, deduplication and native results.
  test_case("required column and input value validation", {
    valid <- make_data()
    module$validate_input_data(valid)
    module$validate_input_data(valid[0, ])
    assert_error(
      module$validate_required_columns(valid, c("id", "absent")),
      "missing required column",
      "absent"
    )
    bad_cases <- list(
      missing_id = transform(valid, id = c(1, 2, NA, 4)),
      duplicate_id = transform(valid, id = c(1, 2, 2, 4)),
      missing_species = transform(valid, species = c("oak", NA, "oak", "oak")),
      empty_species = transform(valid, species = c("oak", "", "oak", "oak")),
      whitespace_species = transform(
        valid,
        species = c("oak", "  ", "oak", "oak")
      ),
      missing_latitude = transform(valid, decimalLatitude = c(1, NA, 1, 1)),
      infinite_longitude = transform(valid, decimalLongitude = c(1, Inf, 1, 1)),
      invalid_latitude = transform(valid, decimalLatitude = c(1, 90.01, 1, 1)),
      invalid_longitude = transform(
        valid,
        decimalLongitude = c(1, -180.01, 1, 1)
      ),
      non_numeric_latitude = transform(
        valid,
        decimalLatitude = as.character(decimalLatitude)
      )
    )
    for (label in names(bad_cases)) {
      assert_error(module$validate_input_data(bad_cases[[label]]), label)
    }
    edges <- make_data(c("01", "02"), lon = c(-180, 180), lat = c(-90, 90))
    module$validate_input_data(edges)
    module$validate_input_data(make_data(species = rep("NA", 4)))
  })

  test_case("rank cutoff selects a count with deterministic species ties", {
    data <- make_data(seq_len(8L), c("b", "a", "b", "a", "c", "c", "d", "d"))
    rank <- module$split_species_by_rank(data, "species", 0.25)
    assert_identical(rank$top_species, "a", "C order breaks frequency ties")
    assert_identical(
      rank$selected_rows,
      c(2L, 4L),
      "rank selected source positions"
    )
    assert_identical(
      rank$passthrough_rows,
      c(1L, 3L, 5L, 6L, 7L, 8L),
      "rank rest positions"
    )
    assert_true(rank$total_species == 4L, "total species")
    rank_ceil <- module$split_species_by_rank(data, "species", 0.26)
    assert_identical(
      rank_ceil$top_species,
      c("a", "b"),
      "ceil selects two species"
    )
    rank_empty <- module$split_species_by_rank(data[0, ], "species", 0.25)
    assert_identical(
      rank_empty$selected_rows,
      integer(),
      "empty rank positions"
    )
    assert_true(rank_empty$total_species == 0L, "empty rank count")
  })

  test_case("coordinate dedup uses exact numeric pairs and minimum source ID", {
    (function() {
      restore_runner <- override_module("run_spthin", keep_all)
      on.exit(restore_runner(), add = TRUE)
      data <- make_data(c(9L, 2L, 5L, 4L), lon = c(1, 1, 1 + 1e-15, 2))
      collapsed <- module$collapse_duplicate_coordinates(
        data,
        "decimalLongitude",
        "decimalLatitude"
      )
      assert_identical(
        collapsed$representatives$id,
        c(2L, 4L, 5L),
        "minimum ID representatives"
      )
      assert_identical(
        collapsed$representative_rows,
        c(2L, 4L, 3L),
        "relative source positions"
      )
      assert_true(
        collapsed$duplicate_deleted == 1L,
        "near coordinates are not duplicates"
      )
      result <- module$process_species_data(
        data,
        "decimalLatitude",
        "decimalLongitude",
        source_rows = c(10L, 20L, 30L, 40L)
      )
      assert_identical(
        sort(result$kept_rows),
        c(20L, 30L, 40L),
        "global source rows restored"
      )
      assert_identical(
        names(result),
        species_result_names,
        "species result has only three fields"
      )
    })()
  })

  test_case("native coordinate lookup rejects unknown, repeated and empty results", {
    data <- make_data(1:2)
    picked <- module$pick_thinned_representatives(
      data,
      data.frame(Longitude = 2, Latitude = 1),
      "decimalLongitude",
      "decimalLatitude"
    )
    assert_identical(picked$id, 2L, "exact coordinate lookup")
    for (coords in list(
      data.frame(Longitude = 7, Latitude = 1),
      data.frame(Longitude = 1 + 1e-15, Latitude = 1),
      data.frame(Longitude = c(1, 1), Latitude = c(1, 1)),
      data.frame(Longitude = numeric(), Latitude = numeric()),
      data.frame(wrong = 1, Latitude = 1)
    )) {
      assert_error(
        module$pick_thinned_representatives(
          data,
          coords,
          "decimalLongitude",
          "decimalLatitude"
        ),
        "invalid native result"
      )
    }
  })

  test_case("tiny real native thinning respects distance", {
    data <- make_data(1:4, lon = c(1, 1.000001, 1.1, 1.100001))
    set.seed(106)
    native <- module$run_spthin(
      data,
      "species",
      "decimalLatitude",
      "decimalLongitude",
      0.01,
      3L
    )
    assert_true(nrow(native) == 2L, "two far-apart clusters retain two points")
    assert_true(
      abs(diff(sort(native$Longitude))) > 0.09,
      "near neighbors are thinned"
    )
    result <- module$process_file_data_by_grid(
      data,
      top_species_ratio = 1,
      reps = 3L
    )
    assert_true(
      result$output_rows == 2L && result$spthin_deleted == 2L,
      "native summary"
    )
  })

  # Parallel helpers: RNG streams, batches, run state and final result.
  test_case("RNG restore closure recovers kind and optional seed after failure", {
    (function() {
      restore_caller <- module$preserve_rng_state()
      on.exit(restore_caller(), add = TRUE)
      for (has_seed in c(TRUE, FALSE)) {
        RNGkind("Mersenne-Twister", "Inversion", "Rejection")
        set.seed(97L)
        if (!has_seed) {
          rm(".Random.seed", envir = .GlobalEnv)
        }
        before_kind <- RNGkind()
        before_seed <- if (has_seed) {
          get(".Random.seed", envir = .GlobalEnv)
        } else {
          NULL
        }
        error <- assert_error(
          (function() {
            restore <- module$preserve_rng_state()
            on.exit(restore(), add = TRUE)
            RNGkind("L'Ecuyer-CMRG", "Inversion", "Rejection")
            set.seed(6L)
            runif(2L)
            stop("injected RNG failure", call. = FALSE)
          })(),
          "RNG failure cleanup"
        )
        assert_identical(
          conditionMessage(error),
          "injected RNG failure",
          "original failure"
        )
        assert_identical(
          RNGkind(),
          before_kind,
          "RNG kind is restored after failure"
        )
        assert_identical(
          exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE),
          has_seed,
          "seed presence is restored after failure"
        )
        if (has_seed) {
          assert_identical(
            get(".Random.seed", envir = .GlobalEnv),
            before_seed,
            "seed value is restored after failure"
          )
        }
      }
    })()
  })

  test_case("group seed streams repeat and restore the caller's RNG kind and state", {
    set.seed(97L)
    before_kind <- RNGkind()
    before_seed <- .Random.seed
    first <- module$build_group_rng_states(6L, random_seed = 6L)
    assert_identical(
      RNGkind(),
      before_kind,
      "stream construction preserves RNG kind"
    )
    assert_identical(
      .Random.seed,
      before_seed,
      "stream construction preserves caller seed"
    )
    second <- module$build_group_rng_states(6L, random_seed = 6L)
    assert_identical(
      first,
      second,
      "same fixed group indices receive the same streams"
    )
    assert_true(
      length(first) == 6L &&
        all(vapply(first, is.integer, logical(1))) &&
        all(lengths(first) == 7L),
      "one L'Ecuyer-CMRG state per group"
    )
    assert_true(
      !identical(first[[1L]], first[[2L]]),
      "different groups receive distinct streams"
    )
    assert_identical(
      module$build_group_rng_states(0L, 6L),
      list(),
      "zero groups need no seeds"
    )
    (function() {
      saved_seed <- .Random.seed
      on.exit(
        assign(".Random.seed", saved_seed, envir = .GlobalEnv),
        add = TRUE
      )
      rm(".Random.seed", envir = .GlobalEnv)
      module$build_group_rng_states(2L, 6L)
      assert_true(
        !exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE),
        "stream construction preserves absence of a caller seed"
      )
    })()
  })

  test_case("ordered batches conserve whole groups and isolate large groups", {
    groups <- data.frame(
      grid_id = rep("lon_0_lat_0", 8L),
      species = letters[1:8],
      input_rows = c(2L, 3L, 8L, 1L, 5L, 6L, 2L, 1L)
    )
    batches <- module$build_parallel_batches(groups, large_group_rows = 5L)
    assert_true(
      is.list(batches) && all(lengths(batches) > 0L),
      "nonempty index batches"
    )
    assert_identical(
      unlist(batches, use.names = FALSE),
      seq_len(nrow(groups)),
      "every group occurs once in original order"
    )
    for (batch in batches) {
      assert_true(is.integer(batch), "batch carries only integer group indices")
      if (any(groups$input_rows[batch] >= 5L)) {
        assert_true(
          length(batch) == 1L,
          "isolated group occupies an entire batch"
        )
      } else {
        assert_true(
          sum(groups$input_rows[batch]) <= 5L,
          "small batch obeys the row limit"
        )
      }
    }
    assert_identical(
      batches,
      list(1:2, 3L, 4L, 5L, 6L, 7:8),
      "groups at the limit are isolated; small groups merge up to the limit"
    )
    assert_identical(
      module$build_parallel_batches(groups[0, ], 5L),
      list(),
      "empty group metadata has no batches"
    )
  })

  test_case("one task can contain more than 64 groups within the row limit", {
    groups <- data.frame(input_rows = rep(1L, 65L))
    batches <- module$build_parallel_batches(groups, large_group_rows = 65L)
    assert_identical(
      batches,
      list(seq_len(65L)),
      "all 65 ordered groups share one task"
    )
    batches <- module$build_parallel_batches(groups, large_group_rows = 64L)
    assert_identical(
      batches,
      list(seq_len(64L), 65L),
      "only the row limit divides small groups"
    )
  })

  test_case("batch results keep task order and RNG behavior without extra fields", {
    (function() {
      restore_runner <- override_module(
        "run_spthin",
        function(data, species_col, lat_col, lon_col, thin_distance_km, reps) {
          keep_all(
            data[sample.int(nrow(data), 1L), ],
            species_col,
            lat_col,
            lon_col,
            thin_distance_km,
            reps
          )
        }
      )
      on.exit(restore_runner(), add = TRUE)
      set.seed(107L)
      before_kind <- RNGkind()
      before_seed <- .Random.seed
      seeds <- module$build_group_rng_states(2L, 6L)
      task <- lapply(1:2, function(group_index) {
        rows <- helper_index$row_groups[[group_index]]
        list(
          group_index = group_index,
          grid_id = "lon_0_lat_0",
          species = helper_index$groups$species[[group_index]],
          data = helper_data[rows, ],
          source_rows = rows,
          rng_state = seeds[[group_index]]
        )
      })
      settings <- list(
        row_id_col = "id",
        species_col = "species",
        lat_col = "decimalLatitude",
        lon_col = "decimalLongitude",
        thin_distance_km = 0.01,
        reps = 3L
      )
      first <- module$run_spthin_batch(task, settings)
      assert_identical(RNGkind(), before_kind, "batch restores caller RNG kind")
      assert_identical(.Random.seed, before_seed, "batch restores caller seed")
      assert_identical(
        module$run_spthin_batch(task, settings),
        first,
        "batch group streams repeat"
      )
      assert_true(length(first) == 2L, "one result per task group")
      for (group_index in 1:2) {
        result <- first[[group_index]]
        assert_identical(
          names(result),
          species_result_names,
          "batch result has only three fields"
        )
        assert_true(
          length(result$kept_rows) == 1L &&
            result$kept_rows %in% helper_index$row_groups[[group_index]],
          "batch retains a source row from its own group in task order"
        )
        assert_true(
          result$duplicate_deleted == 0L && result$spthin_deleted == 2L,
          "batch keeps both deletion counts"
        )
      }
    })()
  })

  test_case("run state merges in group order and finalizer keeps the result schema", {
    (function() {
      logs <- character()
      old_appender <- logger::log_appender(function(lines) {
        logs <<- c(logs, lines)
      })
      old_threshold <- logger::log_threshold()
      on.exit(
        {
          logger::log_appender(old_appender)
          logger::log_threshold(old_threshold)
        },
        add = TRUE
      )
      logger::log_threshold(logger::INFO)
      state <- module$init_run_state(helper_data, helper_index)
      assert_true(is.environment(state), "run state is a mutable environment")
      assert_identical(
        state$keep_mask,
        c(rep(FALSE, 6L), TRUE, TRUE),
        "initial passthrough mask"
      )
      assert_identical(state$selected_rows, 6L, "selected row count")
      assert_identical(state$passthrough_rows, 2L, "passthrough row count")
      state_names <- c(
        "keep_mask",
        "selected_rows",
        "passthrough_rows",
        "total_duplicate_deleted",
        "total_spthin_deleted"
      )
      assert_identical(
        sort(ls(state)),
        sort(state_names),
        "state has only mask and scalar counters"
      )
      for (name in c("total_duplicate_deleted", "total_spthin_deleted")) {
        assert_identical(state[[name]], 0L, paste("initial counter", name))
      }
      alias <- state
      module$merge_group_result(state, helper_results[[1L]])
      assert_identical(
        alias$total_duplicate_deleted,
        1L,
        "merge mutates the same environment"
      )
      assert_identical(
        state$keep_mask,
        c(TRUE, FALSE, TRUE, FALSE, FALSE, FALSE, TRUE, TRUE),
        "first merge marks only retained rows"
      )
      assert_identical(
        state$total_spthin_deleted,
        0L,
        "first group thinning count"
      )
      module$merge_group_result(state, helper_results[[2L]])
      assert_identical(
        sort(ls(state)),
        sort(state_names),
        "merge adds no group vectors"
      )
      assert_identical(
        state$total_duplicate_deleted,
        1L,
        "total duplicate count"
      )
      assert_identical(state$total_spthin_deleted, 2L, "total thinning count")
      result <- module$finalize_run(state, 0.5)
      assert_identical(
        result$kept_rows,
        c(1L, 3L, 5L, 7L, 8L),
        "source row order"
      )
      assert_true(
        result$output_rows == 5L &&
          result$duplicate_deleted == 1L &&
          result$spthin_deleted == 2L,
        "final count accounting"
      )
      assert_identical(
        logs,
        character(),
        "ratio equal to the threshold has no warning"
      )
      exceeded <- module$finalize_run(state, 0.4)
      assert_identical(
        exceeded,
        result,
        "warning threshold does not change retained rows or counts"
      )
      warning_lines <- unlist(
        strsplit(logs, "\n", fixed = TRUE),
        use.names = FALSE
      )
      expected_lines <- c(
        "Selected records: 6",
        "Deleted selected records: 3",
        "Selected delete ratio: 0.5"
      )
      for (line in expected_lines) {
        assert_true(
          sum(endsWith(warning_lines, line)) == 1L,
          paste("warning reports", line)
        )
      }
      logs <- character()
      empty_state <- module$init_run_state(
        helper_data[0, ],
        list(
          selected_rows = integer(),
          passthrough_rows = integer(),
          groups = helper_index$groups[0, ]
        )
      )
      empty <- module$finalize_run(empty_state, 0)
      assert_identical(
        logs,
        character(),
        "zero selected rows have ratio zero and no warning"
      )
      assert_compact(
        empty,
        "zero-selected final result",
        allow_kept_rows = TRUE
      )
      assert_compact(result, "direct final result", allow_kept_rows = TRUE)
    })()
  })

  # Whole-file processing: empty data, passthrough, groups, group logs and workers.
  test_case("empty and singleton groups skip native calls", {
    (function() {
      restore_runner <- override_module("run_spthin", fail_runner)
      on.exit(restore_runner(), add = TRUE)
      data <- make_data()[0, ]
      result <- module$process_file_data_by_grid(data)
      assert_identical(result$kept_rows, integer(), "empty kept rows")
      assert_compact(result, "empty inner result", allow_kept_rows = TRUE)
      assert_true(
        result$output_rows == 0L &&
          result$duplicate_deleted == 0L &&
          result$spthin_deleted == 0L,
        "empty summary"
      )
      singleton <- make_data(9L)
      result <- module$process_file_data_by_grid(singleton)
      assert_identical(result$kept_rows, 1L, "singleton kept position")
      assert_compact(result, "singleton inner result", allow_kept_rows = TRUE)
      assert_true(
        result$output_rows == 1L &&
          result$duplicate_deleted == 0L &&
          result$spthin_deleted == 0L,
        "singleton summary"
      )
    })()
  })

  test_case("unselected species pass through without coordinate deduplication", {
    (function() {
      restore_runner <- override_module("run_spthin", fail_runner)
      on.exit(restore_runner(), add = TRUE)
      logs <- character()
      old_appender <- logger::log_appender(function(lines) {
        logs <<- c(logs, lines)
      })
      on.exit(logger::log_appender(old_appender), add = TRUE)
      data <- make_data(
        c(8L, 7L, 6L, 5L, 4L, 3L),
        c("oak", "oak", "oak", "oak", "pine", "pine"),
        lon = rep(1, 6)
      )
      result <- module$process_file_data_by_grid(data, top_species_ratio = 0.5)
      assert_identical(
        sort(result$kept_rows),
        c(4L, 5L, 6L),
        "selected min ID and all rest"
      )
      assert_identical(
        data[result$kept_rows[result$kept_rows %in% c(5L, 6L)], ],
        data[c(5L, 6L), ],
        "passthrough values unchanged"
      )
      log_lines <- unlist(strsplit(logs, "\n", fixed = TRUE), use.names = FALSE)
      assert_true(
        any(endsWith(log_lines, "Records selected for thinning: 4")),
        "index log reports four selected rows"
      )
      selected_rows <- 4L
      assert_true(
        result$duplicate_deleted == 3L &&
          result$spthin_deleted == 0L &&
          (nrow(data) - result$output_rows) / selected_rows == 0.75 &&
          (nrow(data) - result$output_rows) / nrow(data) == 0.5,
        "selected and annual denominators differ"
      )
    })()
  })

  test_case("species and grid groups are independent with no boundary coordination", {
    data <- make_data(
      seq_len(8L),
      rep(c("oak", "pine"), each = 4L),
      lon = rep(c(19.99999, 19.99998, 20, 20.00001), 2)
    )
    index <- module$build_group_index(
      data,
      grid_cell_size_degrees = 20,
      top_species_ratio = 1
    )
    assert_true(
      nrow(index$groups) == 4L && length(index$row_groups) == 4L,
      "four species-grid groups"
    )
    assert_identical(
      sort(unlist(index$row_groups, use.names = FALSE)),
      seq_len(8L),
      "each source position indexed once"
    )
    calls <- list()
    first_only <- function(
      data,
      species_col,
      lat_col,
      lon_col,
      thin_distance_km,
      reps
    ) {
      calls[[length(calls) + 1L]] <<- data
      keep_all(
        data[1L, ],
        species_col,
        lat_col,
        lon_col,
        thin_distance_km,
        reps
      )
    }
    restore <- override_module("run_spthin", first_only)
    result <- tryCatch(
      module$process_file_data_by_grid(
        data,
        grid_cell_size_degrees = 20,
        top_species_ratio = 1
      ),
      finally = restore()
    )
    assert_true(
      length(calls) == 4L && result$output_rows == 4L,
      "one survivor per group"
    )
    for (call in calls) {
      assert_true(length(unique(call$species)) == 1L, "runner sees one species")
      assert_true(
        length(unique(floor(call$decimalLongitude / 20))) == 1L,
        "runner sees one grid"
      )
    }
    grids <- module$assign_grid_cells(
      make_data(1:5, lon = c(-0.1, 0, 19.9, 20, -20.1)),
      "decimalLongitude",
      "decimalLatitude",
      grid_cell_size_degrees = 20
    )
    assert_identical(
      grids,
      c(
        "lon_-1_lat_0",
        "lon_0_lat_0",
        "lon_0_lat_0",
        "lon_1_lat_0",
        "lon_-2_lat_0"
      ),
      "floor grid boundaries"
    )
  })

  test_case("group logs follow index order and totals agree with retained output", {
    (function() {
      restore_runner <- override_module("run_spthin", fail_runner)
      on.exit(restore_runner(), add = TRUE)
      logs <- character()
      old_appender <- logger::log_appender(function(lines) {
        logs <<- c(logs, lines)
      })
      on.exit(logger::log_appender(old_appender), add = TRUE)
      data <- make_data(
        1:4,
        c("oak", "oak", "pine", "pine"),
        lon = c(1, 1, 2, 2)
      )
      result <- module$process_file_data_by_grid(data, top_species_ratio = 1)
      assert_compact(result, "inner result", allow_kept_rows = TRUE)
      log_lines <- unlist(strsplit(logs, "\n", fixed = TRUE), use.names = FALSE)
      processing <- log_lines[grepl("Processing [0-9]+/[0-9]+", log_lines)]
      assert_true(
        length(processing) == 2L &&
          grepl("Processing 1/2 .*Species: oak", processing[[1L]]) &&
          grepl("Processing 2/2 .*Species: pine", processing[[2L]]),
        "groups are logged once each in index order"
      )
      for (line in c(
        "Records selected for thinning: 4",
        "Total groups                : 2"
      )) {
        assert_true(
          any(endsWith(log_lines, line)),
          paste("index log reports", line)
        )
      }
      assert_true(
        result$duplicate_deleted == 2L &&
          result$spthin_deleted == 0L &&
          result$output_rows == 2L,
        "totals agree with retained output"
      )
    })()
  })

  two_worker <- NULL
  test_case("one, two and four workers retain identical native rows under seed six", {
    two_worker <- parallel_run(workers = 2L)
    selected_rows <- length(
      module$build_group_index(
        fixture,
        grid_cell_size_degrees = 20,
        top_species_ratio = 0.75
      )$selected_rows
    )
    for (workers in c(1L, 4L, 2L)) {
      other <- parallel_run(workers = workers)
      assert_identical(
        other$kept_rows,
        two_worker$kept_rows,
        paste(workers, "workers keep the same source rows")
      )
      assert_identical(
        other[count_names],
        two_worker[count_names],
        paste(workers, "workers keep the same counts")
      )
    }
    assert_compact(
      two_worker,
      "in-memory parallel result",
      allow_kept_rows = TRUE
    )
    assert_true(
      nrow(fixture) == 20L &&
        two_worker$output_rows == 8L &&
        selected_rows == 18L &&
        nrow(fixture) - selected_rows == 2L &&
        two_worker$duplicate_deleted == 6L &&
        two_worker$spthin_deleted == 6L,
      "expected selected, passthrough and deletion counts"
    )
    passthrough <- which(fixture$species == "rest")
    assert_true(
      all(passthrough %in% two_worker$kept_rows),
      "both passthrough duplicates survive"
    )
  })

  test_case("mixed native groups isolate forced large groups in the main process", {
    data <- make_data(
      13L:1L,
      rep(c("a", "b", "c", "d"), c(2L, 4L, 2L, 5L)),
      c(
        1,
        1.000001,
        2,
        2.000001,
        2.1,
        2.100001,
        3,
        3.000001,
        4,
        4.000001,
        4.1,
        4.100001,
        4.1
      )
    )
    (function() {
      # Each run_spthin call appends "<pid> <species>" in execution order.
      pid_log <- file.path(work_dir, "mixed-pids.txt")
      original <- module$run_spthin
      original_factory <- module$create_step8_cluster
      worker_recorder <- function(
        data,
        species_col,
        lat_col,
        lon_col,
        thin_distance_km,
        reps
      ) {
        cat(
          Sys.getpid(),
          data[[species_col]][[1L]],
          "\n",
          file = STEP8_PID_LOG,
          append = TRUE
        )
        step8_original_run_spthin(
          data,
          species_col,
          lat_col,
          lon_col,
          thin_distance_km,
          reps
        )
      }
      environment(worker_recorder) <- .GlobalEnv
      install <- eval(
        quote(function(recorder, path) {
          assign(
            "step8_original_run_spthin",
            get("run_spthin", envir = .GlobalEnv),
            envir = .GlobalEnv
          )
          assign("STEP8_PID_LOG", path, envir = .GlobalEnv)
          assign("run_spthin", recorder, envir = .GlobalEnv)
          NULL
        }),
        envir = baseenv()
      )
      restore_run <- override_module(
        "run_spthin",
        function(data, species_col, lat_col, lon_col, thin_distance_km, reps) {
          cat(
            Sys.getpid(),
            data[[species_col]][[1L]],
            "\n",
            file = pid_log,
            append = TRUE
          )
          original(data, species_col, lat_col, lon_col, thin_distance_km, reps)
        }
      )
      restore_factory <- override_module(
        "create_step8_cluster",
        function(workers, module_file = "datapreparation/step8_spThin.R") {
          pool <- original_factory(workers, module_file)
          parallel::clusterCall(pool, install, worker_recorder, pid_log)
          pool
        }
      )
      on.exit(
        {
          restore_run()
          restore_factory()
          unlink(pid_log)
        },
        add = TRUE
      )
      result <- module$process_file_data_by_grid(
        data,
        workers = 2L,
        random_seed = 6L,
        top_species_ratio = 1,
        reps = 3L,
        large_group_rows = 4L
      )
      calls <- read.table(
        pid_log,
        col.names = c("pid", "species"),
        stringsAsFactors = FALSE
      )
      assert_identical(
        calls$species,
        c("a", "b", "c", "d"),
        "each group runs once and earlier groups finish before a large group"
      )
      main_pid <- Sys.getpid()
      assert_true(
        all(calls$pid[calls$species %in% c("b", "d")] == main_pid),
        "large groups execute in main process"
      )
      assert_true(
        all(calls$pid[calls$species %in% c("a", "c")] != main_pid),
        "small groups execute in PSOCK process"
      )
      assert_true(
        result$output_rows == 6L &&
          result$duplicate_deleted == 1L &&
          result$spthin_deleted == 6L,
        "mixed execution preserves group accounting"
      )
    })()
  })

  test_case("a worker error identifies its group and closes every PSOCK connection", {
    (function() {
      original_factory <- module$create_step8_cluster
      pool <- NULL
      # A base-only function avoids serializing the test environment into workers.
      failing_runner <- eval(
        quote(function(
          data,
          species_col,
          lat_col,
          lon_col,
          thin_distance_km,
          reps
        ) {
          if (data[[species_col]][[1L]] == "birch") {
            stop("injected worker failure")
          }
          data.frame(Longitude = data[[lon_col]], Latitude = data[[lat_col]])
        }),
        envir = baseenv()
      )
      install <- eval(
        quote(function(runner) {
          assign("run_spthin", runner, envir = .GlobalEnv)
          NULL
        }),
        envir = baseenv()
      )
      restore <- override_module(
        "create_step8_cluster",
        function(workers, module_file = "datapreparation/step8_spThin.R") {
          pool <<- original_factory(workers, module_file)
          parallel::clusterCall(pool, install, failing_runner)
          pool
        }
      )
      on.exit(
        {
          restore()
          if (!is.null(pool)) try(parallel::stopCluster(pool), silent = TRUE)
        },
        add = TRUE
      )
      error <- assert_error(
        parallel_run(workers = 2L),
        "worker failure",
        "group"
      )
      assert_true(
        grepl("injected worker failure", conditionMessage(error), fixed = TRUE),
        "worker error comes from the injected run_spthin"
      )
      assert_true(
        !is.null(pool) && length(pool) == 2L,
        "failure occurred after pool creation"
      )
      closed <- vapply(
        pool,
        function(node) {
          tryCatch(!isOpen(node$con), error = function(error) TRUE)
        },
        logical(1)
      )
      assert_true(
        all(closed),
        "all worker connections close before error returns"
      )
    })()
  })

  # Annual prefilter: decimal buckets, species ranking, source mapping and RNG.
  test_case(
    "annual coordinates truncate toward zero at decimal and machine boundaries",
    (function() {
      restore_runner <- override_module("run_spthin", keep_all)
      on.exit(restore_runner(), add = TRUE)
      below <- 0.0297 - .Machine$double.eps * 0.0297 / 2
      assert_true(
        below < 0.0297,
        "fixture is the next representable value below the boundary"
      )
      values <- c(
        1.2345,
        1.23459,
        1.23449,
        -1.2345,
        -1.23459,
        -1.23449,
        12.3456,
        12.34569,
        12.3456 - 1e-12,
        -12.3456,
        -12.34569,
        -12.3456 + 1e-12,
        -0.000099,
        0,
        0.000099,
        0.0001,
        -0.0001,
        0.0297,
        0.0297 + 1e-14,
        below,
        -0.0297,
        -0.0297 - 1e-14,
        -below
      )
      keys <- c(
        1,
        1,
        2,
        3,
        3,
        4,
        5,
        5,
        6,
        7,
        7,
        8,
        9,
        9,
        9,
        10,
        11,
        12,
        12,
        13,
        14,
        14,
        15
      )
      expected <- annual_first_rows(keys)
      assert_identical(
        module$COORDINATE_PRECISION,
        10e-5,
        "four-decimal precision constant"
      )
      for (axis in c("decimalLongitude", "decimalLatitude")) {
        data <- make_data(seq_along(values), lon = rep(1, length(values)))
        data[[axis]] <- values
        data$countryCode <- rep(
          c("NA", NA_character_, ""),
          length.out = nrow(data)
        )
        data$future_payload <- lapply(seq_len(nrow(data)), function(row) {
          c(paste0("p-", row), NA)
        })
        input <- write_source(data, paste0("precision-", axis, ".parquet"))
        result <- module$process_input_file(
          input,
          file.path(work_dir, "precision-output"),
          top_species_ratio = 1
        )
        assert_parquet_subset(
          input,
          result$output_file,
          expected,
          paste(axis, "truncation")
        )
        assert_true(
          result$output_rows == 15L &&
            result$duplicate_deleted == 8L &&
            result$spthin_deleted == 0L,
          paste(axis, "bucket counts")
        )
      }
      data <- make_data(
        1:5,
        c(rep("oak", 4L), "pine"),
        lon = c(7.00001, 7.00009, 7.00001, 7.00011, 7.00001),
        lat = c(8.00001, 8.00009, 8.00011, 8.00001, 8.00001)
      )
      input <- write_source(data, "species-coordinate-keys.parquet")
      result <- module$process_input_file(
        input,
        file.path(work_dir, "precision-output"),
        top_species_ratio = 1
      )
      assert_parquet_subset(
        input,
        result$output_file,
        annual_first_rows(c(1, 1, 2, 3, 4)),
        "species and both coordinates form the key"
      )
    })()
  )

  test_case("all species deduplicate before ranking and annual counts include both stages", {
    (function() {
      logs <- character()
      old_appender <- logger::log_appender(function(lines) {
        logs <<- c(logs, lines)
      })
      on.exit(logger::log_appender(old_appender), add = TRUE)
      data <- make_data(
        1:11,
        c(rep("a", 6L), rep("b", 3L), rep("c", 2L)),
        lon = c(rep(1, 6L), 2, 3, 4, 5, 5)
      )
      input <- write_source(data, "post-dedup-rank.parquet")
      calls <- list()
      first_only <- function(
        data,
        species_col,
        lat_col,
        lon_col,
        thin_distance_km,
        reps
      ) {
        calls[[length(calls) + 1L]] <<- data
        keep_all(
          data[1L, ],
          species_col,
          lat_col,
          lon_col,
          thin_distance_km,
          reps
        )
      }
      restore_runner <- override_module("run_spthin", first_only)
      on.exit(restore_runner(), add = TRUE)
      result <- module$process_input_file(
        input,
        file.path(work_dir, "rank-output"),
        top_species_ratio = 1 / 3,
        max_deletion_ratio = 0.7,
        grid_cell_size_degrees = 20
      )
      assert_compact(result, "annual ranked result")
      assert_true(
        length(calls) == 1L && nrow(calls[[1L]]) == 3L,
        "only the selected reduced group reaches the runner"
      )
      assert_identical(
        unique(calls[[1L]]$species),
        "b",
        "rank uses reduced species counts"
      )
      assert_true(
        result$input_rows == 11L &&
          result$output_rows == 3L &&
          result$duplicate_deleted == 6L &&
          result$spthin_deleted == 2L &&
          result$deleted_rows == 8L &&
          result$annual_delete_ratio == 8 / 11,
        "original denominator includes prefilter and thinning deletion"
      )
      log_lines <- unlist(strsplit(logs, "\n", fixed = TRUE), use.names = FALSE)
      for (line in c(
        "Input records               : 5",
        "Records selected for thinning: 3"
      )) {
        assert_true(
          any(endsWith(log_lines, line)),
          paste("selected counts describe only the reduced core input:", line)
        )
      }
      selected <- annual_first_rows(c(rep(1, 6L), 2, 3, 4, 5, 5))
      expected <- c(selected[data$species[selected] != "b"], 7L)
      assert_parquet_subset(
        input,
        result$output_file,
        expected,
        "rank output source mapping"
      )
      assert_true(
        !any(grepl("Selected delete ratio:", logs, fixed = TRUE)),
        "annual ratio alone does not cause a selected-deletion warning"
      )
    })()
  })

  test_case("annual shuffle keeps its seeded first row and restores the caller RNG", {
    (function() {
      restore_caller <- module$preserve_rng_state()
      on.exit(restore_caller(), add = TRUE)
      restore_runner <- override_module("run_spthin", fail_runner)
      on.exit(restore_runner(), add = TRUE)
      expected <- annual_first_rows(rep(1L, 6L))
      data <- make_data(2:7, lon = 1 + seq_len(6L) * 1e-6)
      data$id[setdiff(seq_len(6L), expected)[[1L]]] <- 1L
      input <- write_source(data, "seeded-winner.parquet")
      for (has_seed in c(TRUE, FALSE)) {
        RNGkind("Mersenne-Twister", "Inversion", "Rejection")
        set.seed(103L)
        if (!has_seed) {
          rm(".Random.seed", envir = .GlobalEnv)
        }
        before_kind <- RNGkind()
        before_seed <- if (has_seed) {
          get(".Random.seed", envir = .GlobalEnv)
        } else {
          NULL
        }
        result <- module$process_input_file(
          input,
          file.path(work_dir, paste0("winner-", has_seed)),
          random_seed = 6L
        )
        assert_identical(
          RNGkind(),
          before_kind,
          "annual success restores RNG kind"
        )
        assert_identical(
          exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE),
          has_seed,
          "annual success restores seed presence"
        )
        if (has_seed) {
          assert_identical(
            .Random.seed,
            before_seed,
            "annual success restores seed"
          )
        }
        assert_parquet_subset(
          input,
          result$output_file,
          expected,
          "seeded first winner"
        )
        assert_true(
          arrow::read_parquet(result$output_file)$id != min(data$id),
          "annual winner does not use the minimum ID"
        )
        assert_true(
          result$input_rows == 6L &&
            result$output_rows == 1L &&
            result$duplicate_deleted == 5L &&
            result$spthin_deleted == 0L &&
            result$deleted_rows == 5L,
          "all-duplicate annual counts"
        )
        assert_compact(result, "all-duplicate annual result")
      }
      singleton <- write_source(make_data(9L), "annual-singleton.parquet")
      result <- module$process_input_file(
        singleton,
        file.path(work_dir, "singleton-output")
      )
      assert_true(
        result$input_rows == 1L &&
          result$output_rows == 1L &&
          result$deleted_rows == 0L,
        "annual singleton skips native thinning"
      )
    })()
  })

  test_case("annual native rows and counts are the same with one or two workers", {
    data <- make_data(
      10L:1L,
      c(rep("oak", 6L), rep("pine", 4L)),
      lon = c(
        1.00001,
        1.00009,
        1.00011,
        1.1,
        1.10001,
        1.10011,
        2.00001,
        2.00009,
        2.1,
        2.10001
      )
    )
    input <- write_source(data, "annual-native-workers.parquet")
    results <- lapply(c(1L, 2L), function(workers) {
      module$process_input_file(
        input,
        file.path(work_dir, paste0("annual-workers-", workers)),
        workers = workers,
        random_seed = 6L,
        thin_distance_km = 0.02,
        reps = 3L,
        top_species_ratio = 1,
        grid_cell_size_degrees = 20
      )
    })
    assert_identical(
      results[[1L]][annual_count_names],
      results[[2L]][annual_count_names],
      "worker counts have the same annual statistics"
    )
    assert_identical(
      arrow::read_parquet(results[[1L]]$output_file),
      arrow::read_parquet(results[[2L]]$output_file),
      "worker counts retain the same records"
    )
    assert_true(
      results[[1L]]$duplicate_deleted == 4L &&
        results[[1L]]$spthin_deleted == 2L &&
        results[[1L]]$output_rows == 4L,
      "native annual accounting covers both stages"
    )
    for (result in results) {
      assert_compact(result, "native annual result")
    }
  })

  # Parquet output: fields, types, empty sources and failure safety.
  test_case("Parquet keeps every field and type across selected source row groups", {
    data <- make_data(c("9", "02", "10", "1", "03", "8", "4", "7", "6", "5"))
    data$countryCode <- c(
      "NA",
      NA_character_,
      "US",
      "",
      "CN",
      "NA",
      "GB",
      "DE",
      "JP",
      "AU"
    )
    data$year <- c(2024L, NA_integer_, rep(2025L, 8L))
    data$quality <- c(TRUE, FALSE, NA, rep(TRUE, 7L))
    data$eventDate <- as.Date("2025-01-01") + seq_len(10L)
    data$recorded <- as.POSIXct("2025-01-01", tz = "UTC") + seq_len(10L)
    data$score <- c(NA_real_, seq_len(9L) / 4)
    data$future_payload <- lapply(seq_len(10L), function(row) {
      c(paste0("new-", row), NA_character_)
    })
    data <- data[c(
      "countryCode",
      "id",
      "year",
      "species",
      "quality",
      "decimalLatitude",
      "eventDate",
      "decimalLongitude",
      "recorded",
      "score",
      "future_payload"
    )]
    schema <- arrow::schema(
      countryCode = arrow::utf8(),
      id = arrow::large_utf8(),
      year = arrow::int32(),
      species = arrow::utf8(),
      quality = arrow::boolean(),
      decimalLatitude = arrow::float64(),
      eventDate = arrow::date32(),
      decimalLongitude = arrow::float64(),
      recorded = arrow::timestamp("us", timezone = "UTC"),
      score = arrow::float32(),
      future_payload = arrow::list_of(arrow::utf8())
    )
    input <- write_source(data, "all-fields-source.parquet", schema = schema)
    output <- file.path(work_dir, "selected-row-groups.parquet")
    kept_rows <- c(10L, 6L, 2L, 9L, 1L, 4L)
    wrote <- module$write_kept_parquet(input, kept_rows, output)
    assert_parquet_subset(input, output, kept_rows, "noncontiguous selection")
    assert_true(wrote$output_rows == length(kept_rows), "write summary rows")
    actual <- arrow::read_parquet(output)
    assert_identical(
      actual$countryCode,
      c("NA", NA_character_, "", "NA", "JP", "AU"),
      "Namibia code, missing country and empty country remain distinct"
    )
    reader <- arrow::ParquetFileReader$create(output)
    output_group_rows <- vapply(
      seq_len(reader$num_row_groups),
      function(row_group) {
        as.integer(reader$ReadRowGroup(row_group - 1L)$num_rows)
      },
      integer(1L)
    )
    assert_identical(
      output_group_rows,
      c(2L, 2L, 1L, 1L),
      "each selected source row group is written once"
    )
    rm(reader)
    replacement <- write_source(
      make_data(c(7L, 3L)),
      "replacement-source.parquet"
    )
    module$write_kept_parquet(replacement, 1:2, output)
    assert_parquet_subset(replacement, output, 1:2, "existing target replaced")
  })

  test_case("all rows, no rows and an empty source preserve the full source schema", {
    data <- make_data(c("9", "02", "10", "1", "03"))
    data$future_column <- c("new", NA_character_, "payload", "", "NA")
    input <- write_source(data, "all-or-empty-source.parquet", chunk_size = 2L)
    output <- file.path(work_dir, "all-or-empty.parquet")
    module$write_kept_parquet(input, c(5L, 1L, 3L, 2L, 4L), output)
    assert_parquet_subset(input, output, seq_len(nrow(data)), "all rows")
    module$write_kept_parquet(input, integer(), output)
    assert_parquet_subset(input, output, integer(), "no kept rows")
    empty_input <- write_source(data[0, ], "empty-source.parquet")
    wrote <- module$write_kept_parquet(empty_input, integer(), output)
    assert_parquet_subset(empty_input, output, integer(), "empty source")
    assert_true(wrote$output_rows == 0L, "empty write summary")
    restore <- override_module("run_spthin", fail_runner)
    printed <- capture.output(
      messages <- capture.output(
        result <- tryCatch(
          module$process_input_file(
            empty_input,
            file.path(work_dir, "empty-result")
          ),
          finally = restore()
        ),
        type = "message"
      )
    )
    assert_true(
      result$input_rows == 0L &&
        result$output_rows == 0L &&
        result$deleted_rows == 0L &&
        result$annual_delete_ratio == 0,
      "empty process summary"
    )
    assert_compact(result, "empty annual result")
    for (line in c(
      "Input records  : 0",
      "Output records : 0（0.00%）",
      "Deleted records: 0（0.00%）"
    )) {
      assert_true(
        any(endsWith(c(printed, messages), line)),
        paste("empty summary", line)
      )
    }
    assert_parquet_subset(
      empty_input,
      result$output_file,
      integer(),
      "empty process output"
    )
  })

  test_case("more than 100000 retained rows stay in one selected source row group", {
    # One integer column tests the writer directly without native thinning or workers.
    data <- data.frame(id = seq_len(100010L))
    input <- write_source(
      data,
      "large-row-group-source.parquet",
      chunk_size = 100005L
    )
    output <- file.path(work_dir, "large-row-group-output.parquet")
    kept_rows <- c(100008L:100010L, seq_len(100001L))
    wrote <- module$write_kept_parquet(input, kept_rows, output)
    assert_parquet_subset(input, output, kept_rows, "large selected row group")
    assert_true(
      wrote$output_rows == length(kept_rows),
      "large row-group write count"
    )
    reader <- arrow::ParquetFileReader$create(output)
    output_group_rows <- vapply(
      seq_len(reader$num_row_groups),
      function(row_group) {
        as.integer(reader$ReadRowGroup(row_group - 1L)$num_rows)
      },
      integer(1L)
    )
    assert_identical(
      output_group_rows,
      c(100001L, 3L),
      "retained source groups are not split at the former output row limit"
    )
    rm(reader)
  })

  test_case("large integer IDs and payloads retain exact values in source order", {
    data <- make_data(c(
      "9007199254740993",
      "9007199254740992",
      "9007199254740994"
    ))
    data$id <- bit64::as.integer64(data$id)
    data$large_payload <- bit64::as.integer64(c(
      "9223372036854775807",
      NA,
      "-9007199254740993"
    ))
    input <- write_source(data, "integer64-source.parquet", chunk_size = 2L)
    output <- file.path(work_dir, "integer64.parquet")
    module$write_kept_parquet(input, c(3L, 1L, 2L), output)
    assert_parquet_subset(input, output, 1:3, "integer64 subset")
    actual <- arrow::read_parquet(output)$id
    assert_true(inherits(actual, "integer64"), "integer64 ID type preserved")
    assert_identical(
      as.character(actual),
      c("9007199254740993", "9007199254740992", "9007199254740994"),
      "integer64 IDs retain source order without lossy conversion"
    )
  })

  test_case("source snapshots fail before replacement", {
    data <- make_data(1:4)
    data$countryCode <- c("NA", NA_character_, "US", "CN")
    input <- write_source(data, "snapshot-source.parquet")
    output <- file.path(work_dir, "snapshot-output.parquet")
    arrow::write_parquet(make_data(99L), output)
    before <- read_bytes(output)
    source_schema <- arrow::read_parquet(input, as_data_frame = FALSE)$schema
    assert_error(
      module$write_kept_parquet(
        input,
        1L,
        output,
        expected_schema = source_schema,
        expected_rows = nrow(data) + 1L
      ),
      "row count snapshot mismatch",
      "row"
    )
    changed_schema <- arrow::Table$create(data[c(
      "id",
      "species",
      "countryCode",
      "decimalLatitude",
      "decimalLongitude"
    )])$schema
    assert_error(
      module$write_kept_parquet(
        input,
        1L,
        output,
        expected_schema = changed_schema,
        expected_rows = nrow(data)
      ),
      "schema snapshot mismatch",
      "schema"
    )
    assert_identical(
      read_bytes(output),
      before,
      "snapshot mismatch preserves output bytes"
    )
    module$write_kept_parquet(
      input,
      c(4L, 1L),
      output,
      expected_schema = source_schema,
      expected_rows = nrow(data)
    )
    assert_parquet_subset(input, output, c(1L, 4L), "matching snapshot")
  })

  test_case("a processing error leaves existing output bytes untouched", {
    input <- file.path(work_dir, "global_2025.parquet")
    output_dir <- file.path(work_dir, "preserved")
    dir.create(output_dir)
    output <- file.path(output_dir, "global_2025.parquet")
    arrow::write_parquet(make_data(1:2), input)
    arrow::write_parquet(make_data(99L), output)
    before <- read_bytes(output)
    set.seed(119L)
    before_kind <- RNGkind()
    before_seed <- .Random.seed
    restore <- override_module(
      "run_spthin",
      function(data, species_col, lat_col, lon_col, thin_distance_km, reps) {
        stop("injected thinning failure")
      }
    )
    printed <- capture.output(
      messages <- capture.output(
        error <- tryCatch(
          assert_error(
            module$process_input_file(
              input,
              output_dir,
              grid_cell_size_degrees = 20
            ),
            "runner failure"
          ),
          finally = restore()
        ),
        type = "message"
      )
    )
    assert_true(
      grepl("injected thinning failure", conditionMessage(error), fixed = TRUE),
      "failure comes from the injected run_spthin"
    )
    assert_identical(RNGkind(), before_kind, "annual failure restores RNG kind")
    assert_identical(
      .Random.seed,
      before_seed,
      "annual failure restores caller seed"
    )
    assert_true(
      !any(grepl(
        "Input records  :|Output records :|Deleted records:",
        c(printed, messages)
      )),
      "processing failure has no success summary"
    )
    assert_identical(
      read_bytes(output),
      before,
      "runner failure preserves previous output"
    )
    invalid_input <- write_source(
      make_data(c(1L, 1L), lon = c(1, 1)),
      "invalid-id.parquet"
    )
    assert_error(
      module$process_input_file(invalid_input, output_dir),
      "annual raw ID validation precedes duplicate removal",
      "unique"
    )
    assert_identical(
      read_bytes(output),
      before,
      "raw validation failure preserves output"
    )
  })

  test_case("failed staged replacement keeps old bytes and retains staged Parquet", {
    (function() {
      output_dir <- file.path(work_dir, "replace-failure")
      dir.create(output_dir)
      output <- file.path(output_dir, "global_2025.parquet")
      input <- write_source(make_data(c(7L, 3L)), "rollback-source.parquet")
      arrow::write_parquet(make_data(99L), output)
      before <- read_bytes(output)
      blocked_installs <- 0L
      restore <- override_module("file.rename", function(from, to) {
        if (
          startsWith(basename(from), ".step8-write-") && identical(to, output)
        ) {
          blocked_installs <<- blocked_installs + 1L
          return(FALSE)
        }
        base::file.rename(from, to)
      })
      on.exit(restore(), add = TRUE)
      assert_error(
        module$write_kept_parquet(input, 1:2, output),
        "injected final replacement failure",
        "replace"
      )
      assert_true(
        blocked_installs == 1L,
        "failure injection reached staged final installation"
      )
      assert_identical(
        read_bytes(output),
        before,
        "failed installation leaves the original target bytes untouched"
      )
      staged <- list.files(
        output_dir,
        pattern = "^\\.step8-write-.*\\.parquet$",
        all.files = TRUE,
        full.names = TRUE
      )
      assert_true(
        length(staged) == 1L,
        "failed staged Parquet remains for diagnosis"
      )
      assert_identical(
        arrow::read_parquet(staged)$id,
        c(7L, 3L),
        "retained staged Parquet contains the attempted replacement"
      )
      unlink(staged)
    })()
  })

  test_case("source changes before write fail the process snapshot check", {
    (function() {
      original_writer <- module$write_kept_parquet
      for (change in c("schema", "rows")) {
        data <- make_data(1:3)
        input <- write_source(data, paste0("changed-", change, ".parquet"))
        output_dir <- file.path(work_dir, paste0("changed-output-", change))
        dir.create(output_dir)
        output <- file.path(output_dir, basename(input))
        arrow::write_parquet(make_data(99L), output)
        before <- read_bytes(output)
        changed <- FALSE
        restore <- override_module(
          "write_kept_parquet",
          function(input_file, kept_rows, output_file, ...) {
            replacement <- if (change == "rows") {
              data[-1L, ]
            } else {
              transform(data, future = "new")
            }
            arrow::write_parquet(replacement, input_file)
            changed <<- TRUE
            original_writer(input_file, kept_rows, output_file, ...)
          }
        )
        restore_runner <- override_module("run_spthin", keep_all)
        on.exit(
          {
            restore()
            restore_runner()
          },
          add = TRUE
        )
        change_error <- assert_error(
          module$process_input_file(input, output_dir, top_species_ratio = 1),
          paste("process detects changed", change),
          if (change == "rows") "row" else "schema"
        )
        restore()
        restore_runner()
        assert_true(
          changed,
          paste(
            "source change happened before write:",
            conditionMessage(change_error)
          )
        )
        assert_identical(
          read_bytes(output),
          before,
          "changed source does not replace existing output"
        )
      }
    })()
  })

  # Entry points: year discovery, custom columns and compact yearly summaries.
  test_case("custom columns, names and multi-year parallel summaries preserve full records", {
    input_dir <- file.path(work_dir, "years")
    output_dir <- file.path(work_dir, "year_output")
    dir.create(input_dir)
    data <- fixture
    names(data) <- c("record", "taxon", "north", "east")
    data$future_column <- paste0("payload-", seq_len(nrow(data)))
    data$future_column[[1L]] <- "NA"
    for (year in c(2024L, 2025L)) {
      arrow::write_parquet(
        data,
        file.path(input_dir, paste0("global_", year, ".parquet"))
      )
    }
    files <- module$list_input_files(input_dir, c(2025L, 2024L))
    assert_identical(
      basename(files),
      c("global_2025.parquet", "global_2024.parquet"),
      "configured year order"
    )
    assert_error(
      module$list_input_files(input_dir, c(2023L, 2022L)),
      "missing years",
      "2023.*2022|2022.*2023"
    )
    printed <- capture.output(
      messages <- capture.output(
        visible <- withVisible(
          module$main(
            input_dir,
            output_dir,
            c(2025L, 2024L),
            workers = 2L,
            random_seed = 6L,
            grid_cell_size_degrees = 20,
            id_col = "record",
            species_col = "taxon",
            lat_col = "north",
            lon_col = "east",
            top_species_ratio = 0.75,
            reps = 3L,
            large_group_rows = 6L
          )
        ),
        type = "message"
      )
    )
    results <- visible$value
    assert_identical(
      visible$visible,
      FALSE,
      "main returns its result invisibly"
    )
    assert_true(
      is.list(results) && length(results) == 2L,
      "one compact result per year"
    )
    expected <- annual_first_rows(c(rep(1:6, each = 3L), 7, 7))
    log_lines <- readLines(
      file.path(output_dir, module$LOG_FILENAME),
      encoding = "UTF-8"
    )
    console_lines <- c(printed, messages)
    for (line in c(
      "Input records  : 20",
      "Output records : 7（35.00%）",
      "Deleted records: 13（65.00%）"
    )) {
      assert_true(
        sum(endsWith(log_lines, line)) == 2L &&
          sum(endsWith(console_lines, line)) == 2L,
        paste("each year reports to console and tee log", line)
      )
    }
    assert_true(
      !any(grepl(
        "completed input_rows|completed files_processed|file_output input_file",
        log_lines
      )),
      "ordinary completion logs do not repeat annual summaries"
    )
    assert_true(
      !any(grepl("^\\[\\[|^\\$", console_lines)),
      "main does not print its result list"
    )
    for (result in results) {
      assert_compact(result, "year summary")
      assert_true(
        result$input_rows == 20L &&
          result$output_rows == 7L &&
          result$duplicate_deleted == 13L,
        "per-year prefilter counts"
      )
      assert_identical(
        basename(result$output_file),
        basename(result$input_file),
        "annual filename has no index suffix"
      )
      actual <- arrow::read_parquet(result$output_file)
      assert_identical(
        names(actual),
        names(data),
        "custom output retains every column"
      )
      assert_parquet_subset(
        result$input_file,
        result$output_file,
        expected,
        "custom columns retain the seeded annual rows"
      )
      for (line in c(
        paste0("Input files    : ", result$input_file),
        paste0("Output files   : ", result$output_file)
      )) {
        assert_true(
          any(endsWith(log_lines, line)) && any(endsWith(console_lines, line)),
          paste("summary reports path", line)
        )
      }
    }
    custom_input <- write_source(data, "custom-survey-name.parquet")
    restore <- override_module("run_spthin", keep_all)
    custom_result <- tryCatch(
      module$process_input_file(
        custom_input,
        output_dir,
        id_col = "record",
        species_col = "taxon",
        lat_col = "north",
        lon_col = "east",
        top_species_ratio = 1
      ),
      finally = restore()
    )
    assert_identical(
      basename(custom_result$output_file),
      "custom-survey-name.parquet",
      "custom input basename is preserved"
    )
    assert_true(
      custom_result$duplicate_deleted == 13L,
      "custom single-worker prefilter count"
    )
    assert_compact(custom_result, "custom annual result")
  })

  test_case("main logs one ordered Configuration block with the values it uses", {
    input_dir <- file.path(work_dir, "years")
    output_dir <- file.path(work_dir, "config_output")
    capture.output(capture.output(
      module$main(
        input_dir = input_dir,
        output_dir = output_dir,
        year_list = c(2025L, 2024L),
        random_seed = 7L,
        grid_cell_size_degrees = 20,
        thin_distance_km = 0.03,
        reps = 2L,
        top_species_ratio = 0.75,
        max_deletion_ratio = 0.9,
        id_col = "record",
        species_col = "taxon",
        lat_col = "north",
        lon_col = "east",
        large_group_rows = 6L,
        workers = 1L
      ),
      type = "message"
    ))
    log_lines <- readLines(
      file.path(output_dir, module$LOG_FILENAME),
      encoding = "UTF-8"
    )
    values <- c(
      INPUT_DIR = input_dir,
      OUTPUT_DIR = output_dir,
      LOG_FILENAME = module$LOG_FILENAME,
      YEAR_LIST = "2025,2024",
      GRID_CELL_SIZE_DEGREES = "20",
      THIN_DISTANCE_KM = "0.03",
      THIN_REPS = "2",
      LARGE_GROUP_ROWS = "6",
      WORKERS = "1",
      ID_COL = "record",
      SPECIES_COL = "taxon",
      LAT_COL = "north",
      LON_COL = "east",
      TOP_SPECIES_RATIO = "0.75",
      COORDINATE_PRECISION = as.character(module$COORDINATE_PRECISION),
      MAX_DELETION_RATIO = "0.9",
      RANDOM_SEED = "7"
    )
    expected <- paste0(formatC(names(values), width = -22L), ": ", values)
    start <- which(endsWith(log_lines, "Configuration"))
    assert_true(length(start) == 1L, "one Configuration block")
    assert_true(
      grepl("INFO", log_lines[[start]], fixed = TRUE) && start == 1L,
      "Configuration is the first INFO entry"
    )
    assert_identical(
      log_lines[start + seq_along(expected)],
      expected,
      "configuration lines keep declaration order, width and values"
    )
    for (removed in c(
      "Processing started",
      "Random seed",
      "Random number method",
      "Record limit per parallel batch",
      "Thinning repetitions",
      "Minimum distance",
      "Workers   ",
      "Years   "
    )) {
      assert_true(
        !any(grepl(removed, log_lines, fixed = TRUE)),
        paste("log omits", removed)
      )
    }
    assert_true(
      any(endsWith(log_lines, "Input files found: 2")),
      "search log keeps file count"
    )
    assert_true(
      is.null(module$PARALLEL_BATCH_ROWS),
      "PARALLEL_BATCH_ROWS does not exist"
    )
  })

  completed <- TRUE
  if (length(failures) > 0L) {
    stop(
      paste(
        c(
          sprintf("Step8 acceptance failed (%s cases):", length(failures)),
          failures
        ),
        collapse = "\n"
      ),
      call. = FALSE
    )
  }
  cat("All Step8 acceptance tests passed.\n")
  invisible(TRUE)
}

run_step8_acceptance()
