# Step11 LULC-AEF Alignment Design

Date: 2026-07-08

## Goal

Create a new independent preprocessing module, `datapreparation/step11_extract.py`, that adds an aligned `LULC` band to each AEF annual raster tile. The module must not modify or depend on the existing point-extraction module `datapreparation/step11_extract_from_AEF_LULC.py`.

Each successful output is a 65-band GeoTIFF:

- Bands 1-64: original AEF bands, preserving the AEF VRT band descriptions when available (`A00` through `A63`).
- Band 65: aligned LULC class band with band description `LULC`.

The AEF VRT is the spatial reference standard. Output rasters use the AEF VRT CRS, transform, width, height, and grid alignment.

## Non-Goals

- Do not extract point-level AEF embeddings.
- Do not dequantize or normalize AEF values.
- Do not add command-line arguments.
- Do not modify the old Step11 module.
- Do not implement parallel processing in the first version.

## Default Configuration

The new module keeps user-adjustable constants at the top of the file:

- `YEARS = (2024,)`
- `AEF_DIR = Path("LargeImages/AEF/v1/annual")`
- `LULC_DIR = Path("LargeImages/LULC")`
- `OUTPUT_DIR = PROJECT_ROOT / "sync" / "step11_extract"`
- `LOG_FILE = OUTPUT_DIR / "step11_extract.log"`
- `AEF_NODATA = -128`
- `LULC_SOURCE_NODATA = 0`
- `OUTPUT_NODATA = -128`
- `OUTPUT_DTYPE = "int8"`

Existing output files are overwritten.

## Inputs

AEF inputs are VRT files under:

```text
LargeImages/AEF/v1/annual/<year>/**/*.vrt
```

Each AEF VRT is rewritten into a temporary directory so its `SourceDataset` points to the same-name local `.tiff` beside the original VRT. The rewritten VRT is used for both reading AEF values and defining the output grid.

LULC inputs are year-specific GeoTIFF files under:

```text
LargeImages/LULC/*_<year>.tif
```

## Outputs

Outputs preserve the AEF relative path below the year directory and use `.tif`:

```text
sync/step11_extract/<year>/<zone>/<aef_stem>.tif
```

For example:

```text
sync/step11_extract/2024/30N/xchz5sv1i1og5miw0-0000000000-0000000000.tif
```

The output profile uses:

- `driver="GTiff"`
- `count=65`
- `dtype="int8"`
- `nodata=-128`
- AEF VRT CRS, transform, width, and height
- `tiled=True`
- `blockxsize=512`
- `blockysize=512`
- `compress="deflate"`
- `predictor=2`
- `BIGTIFF="IF_SAFER"`

Writes go to a temporary `.tmp.tif` first. A successful tile is atomically moved into its final output path. A skipped or failed tile leaves no final output.

## Data Flow

For each configured year:

1. Clean `sync/step11_extract/_tmp_<year>`.
2. Find AEF VRT files sorted by path.
3. Find LULC GeoTIFF files sorted by path.
4. Process AEF tiles serially.

For each AEF tile:

1. Rewrite the AEF VRT to point at the local `.tiff`.
2. Open the rewritten VRT.
3. Validate that the AEF raster has 64 bands, a CRS, and valid geometry metadata.
4. Transform the AEF bounds to WGS84 and use that bbox to select LULC rasters whose WGS84 bboxes intersect it.
5. If no candidate LULC raster exists, log a warning and do not output the tile.
6. Create the output temporary GeoTIFF.
7. Iterate over AEF block windows.
8. Read the AEF 64-band window.
9. Reproject candidate LULC rasters into the same window using nearest-neighbor resampling.
10. Apply LULC mosaic order: candidates are sorted by path; overlapping pixels from later paths override earlier paths.
11. Convert LULC source nodata `0` to output nodata `-128`.
12. If any AEF band is `-128` at a pixel, set the aligned LULC pixel to `-128`.
13. Write the AEF bands and the `LULC` band to the output window.
14. Track whether any valid LULC class value was written.

If no valid LULC value remains after alignment and nodata masking, delete the temporary output and log a warning. Otherwise, replace any existing final output with the temporary file.

## Resampling And Alignment

LULC is categorical data, so alignment must use nearest-neighbor resampling only. The destination grid is always the current AEF VRT grid. This means the `LULC` band has exactly the same pixel shape, CRS, transform, and bounds as the AEF tile.

## Nodata And Dtype Rules

All output bands use `int8` with nodata `-128`.

AEF values are copied unchanged from the VRT. LULC values are copied as class IDs after nearest-neighbor alignment, except:

- LULC source value `0` becomes `-128`.
- Pixels with any AEF band equal to `-128` get `LULC=-128`.
- Pixels without LULC coverage get `LULC=-128`.

The current downloaded LULC sample has values in the range `0-11`, so storing valid LULC classes as `int8` is safe for the current data. The implementation should still validate candidate LULC values before casting and skip a tile with a warning if values outside the `int8` valid range would be written.

## Error Handling

Tile-level errors are isolated. If one AEF tile cannot be opened, validated, aligned, or written, the module logs a warning and continues with the next tile.

`main()` should fail fast only for clearly invalid global configuration, such as a missing `AEF_DIR` or `LULC_DIR`.

Logs include:

- Year start and finish.
- Number of AEF VRTs and LULC rasters discovered.
- Candidate LULC count per AEF tile.
- Output path for successful tiles.
- Warning reason for skipped tiles.
- Final output count per year.

## Tests

Add `tests/test_step11_extract.py` with small synthetic rasters. Tests should cover:

- Default constants and path helpers.
- Rewriting AEF VRT `SourceDataset` to local `.tiff`.
- AEF/LULC WGS84 bbox candidate filtering.
- Nearest-neighbor LULC alignment to an AEF grid.
- Multiple LULC candidates with later paths overriding earlier overlaps.
- LULC source nodata `0` converting to `-128`.
- AEF nodata mask forcing `LULC=-128`.
- No LULC candidate means no output and a warning.
- No valid LULC after alignment means no output and a warning.
- Output band descriptions include `A00` through `A63` and `LULC`.

## Verification

Run checks in the repository Conda environment:

```bash
conda run -n mapping2 pytest tests/test_step11_extract.py
conda run -n mapping2 ruff check datapreparation/step11_extract.py tests/test_step11_extract.py
```

These are the minimum required checks for the implementation.
