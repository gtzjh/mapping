# Step11 Compression And Overviews Design

Date: 2026-07-08

## Goal

Extend `datapreparation/step11_extract.py` so Step11 outputs can be configured with a compression method and can build internal GeoTIFF overviews after each successful tile is written.

The change keeps the script's current operating model: user-adjustable settings are module-level constants near the top of the file, and no command-line interface is added.

## Configuration

Add top-level constants beside the existing output profile settings:

- `OUTPUT_COMPRESSION = "deflate"` keeps the current default behavior.
- `OUTPUT_PREDICTOR = 2` preserves the current horizontal differencing predictor.
- `OUTPUT_ZLEVEL = None` lets GDAL use its default DEFLATE level unless a user sets an integer.
- `OUTPUT_ZSTD_LEVEL = None` lets GDAL use its default ZSTD level unless a user sets an integer.
- `OUTPUT_NUM_THREADS = None` leaves compression threading unset unless a user sets a value such as `"ALL_CPUS"`.
- `BUILD_OVERVIEWS = True` enables internal overview generation by default.
- `OVERVIEW_LEVELS = (2, 4, 8, 16, 32)` defines the overview decimation factors.
- `OVERVIEW_RESAMPLING = Resampling.nearest` uses nearest-neighbor overviews because the output includes categorical LULC data and quantized integer AEF bands.

The profile builder should include only compression options that are meaningful for the selected compression. For example, `zlevel` is written only when `OUTPUT_COMPRESSION == "deflate"` and `OUTPUT_ZLEVEL` is not `None`; `zstd_level` is written only when `OUTPUT_COMPRESSION == "zstd"` and `OUTPUT_ZSTD_LEVEL` is not `None`.

This supports the common edit:

```python
OUTPUT_COMPRESSION = "zstd"
OUTPUT_ZSTD_LEVEL = 9
OUTPUT_NUM_THREADS = "ALL_CPUS"
```

## Data Flow

`process_aef_tile()` continues to write each output through a same-directory temporary GeoTIFF. After all windows are written and at least one valid LULC value is found, it builds overviews on the temporary output before `os.replace()` moves it to the final path.

Building overviews on the temporary file means a failed overview build is treated like a failed tile: the temporary output is cleaned up and no stale final output is left behind.

## Overview Behavior

Overviews are internal GeoTIFF overviews. The module should call Rasterio's `build_overviews()` on the open output dataset, then set an `rio_overview` resampling tag so the resampling method is discoverable when the file is reopened.

When `BUILD_OVERVIEWS` is false or `OVERVIEW_LEVELS` is empty, no overviews are generated.

## Tests

Add focused tests in `tests/test_step11_extract.py`:

- `build_output_profile()` preserves the existing DEFLATE default and accepts ZSTD-related constants through monkeypatching.
- A small end-to-end tile write produces internal overviews when `BUILD_OVERVIEWS` is true.
- The same end-to-end path produces no overviews when `BUILD_OVERVIEWS` is false.

Verification must run in the repository Conda environment:

```bash
conda run -n mapping2 pytest tests/test_step11_extract.py -q
conda run -n mapping2 ruff check datapreparation/step11_extract.py tests/test_step11_extract.py
```

## Non-Goals

- Do not add CLI arguments.
- Do not change the default output directory, dtype, block size, nodata, or 65-band layout.
- Do not convert outputs to COG in this change.
- Do not use lossy compression methods such as JPEG or WEBP.
