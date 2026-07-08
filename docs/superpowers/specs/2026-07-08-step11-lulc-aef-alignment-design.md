# Step11 LULC-AEF Alignment Design

Date: 2026-07-08

## Goal

Create a new independent preprocessing module, `datapreparation/step11_extract.py`, that adds an aligned `LULC` band to each AEF annual raster tile. The module must not modify or depend on the existing point-extraction module `datapreparation/step11_extract_from_AEF_LULC.py`.

Each successful output is a 65-band GeoTIFF:

- Bands 1-64: original AEF bands, preserving the AEF VRT band descriptions when available (`A00` through `A63`).
- Band 65: aligned LULC class band with band description `LULC`.

The AEF VRT is the spatial reference standard. Output rasters use the AEF VRT CRS, transform, width, height, and grid alignment.

## Output Shape Decision

Version 1 writes a physical 65-band GeoTIFF per successful AEF tile. This matches the accepted requirement that the LULC band be placed into the AEF image and that the result be a TIFF.

An alternate storage-saving design would write only a single aligned LULC GeoTIFF plus a VRT that virtually stacks the original AEF 64 bands and the aligned LULC band. That approach would reduce storage substantially, but it makes downstream consumers depend on VRT references to both the original AEF data and generated LULC data. It is explicitly deferred as a future optimization, not part of this implementation.

## Non-Goals

- Do not extract point-level AEF embeddings.
- Do not dequantize or normalize AEF values.
- Do not add command-line arguments.
- Do not modify the old Step11 module.
- Do not implement parallel processing in the first version.
- Do not replace the physical 65-band GeoTIFF output with a LULC-only raster plus VRT stack.

## Default Configuration

The new module keeps user-adjustable constants at the top of the file:

- `YEARS = (2024,)`
- `AEF_DIR = Path("LargeImages/AEF/v1/annual")`
- `LULC_DIR = Path("LargeImages/LULC")`
- `OUTPUT_DIR = PROJECT_ROOT / "sync" / "step11_extract"`
- `LOG_FILE = OUTPUT_DIR / "step11_extract.log"`
- `TMP_DIR_TEMPLATE = "_tmp_{year}"`
- `OUTPUT_BLOCK_SIZE = 512`
- `AEF_NODATA = -128`
- `LULC_SOURCE_NODATA = 0`
- `OUTPUT_NODATA = -128`
- `OUTPUT_DTYPE = "int8"`

The implementation must follow the repository `datapreparation/` rules:

- The module starts with a concise Chinese comment block covering purpose, core flow, references, inputs, outputs, configurable parameters, and important notes.
- Configurable constants are uppercase, grouped after imports and before main logic, and each has a short Chinese comment explaining purpose, default, format, or unit.
- The module remains independent. Helpers such as AEF VRT source rewriting and raster bounds checks are intentionally reimplemented locally instead of imported from the old Step11 module.
- The module note should state that relative default paths assume the script is run from the project root.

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

For each tile, any existing final output is removed before writing begins. Writes go to a temporary file in the same directory as the final output, using a name like `<final>.tmp.tif`. A successful tile replaces the final output with `os.replace()`. A skipped or failed tile deletes the temporary file and leaves no final output, avoiding stale files from earlier runs.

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
6. Remove any existing final output for this tile.
7. Create the output temporary GeoTIFF beside the final output path.
8. Iterate over fixed `512 x 512` destination windows aligned to the output grid, clipping edge windows as needed. Do not rely on AEF VRT `block_windows()`, because VRT block shapes may not match the intended output tiling.
9. Read the AEF 64-band window.
10. Reproject candidate LULC rasters into the same destination window using nearest-neighbor resampling.
11. Apply LULC mosaic order: candidates are sorted by path; pixels from later paths override earlier values only where the later candidate has a valid LULC value. Later nodata must not overwrite earlier valid values.
12. Convert LULC source nodata `0` to output nodata `-128`.
13. If any AEF band is `-128` at a pixel, set the aligned LULC pixel to `-128`.
14. Write the AEF bands and the `LULC` band to the output window.
15. Track whether any valid LULC class value was written.

If no valid LULC value remains after alignment and nodata masking, delete the temporary output and log a warning. Otherwise, replace the final output with the temporary file.

The tile processing function should remain easy to wrap in future task-style parallelism, but version 1 runs it serially.

## LULC Reprojection And Mosaic Mechanism

Each candidate LULC raster is opened through `rasterio.vrt.WarpedVRT` with:

- `crs` set to the AEF CRS.
- `transform` set to the full AEF transform.
- `width` and `height` set to the full AEF raster shape.
- nearest-neighbor resampling.
- source nodata `0`.
- destination nodata `-128`.

For each destination window, the module reads the same window from each candidate `WarpedVRT`. The in-memory mosaic starts as all `-128`. For each candidate in sorted order, update:

```text
mosaic = where(candidate_window != -128, candidate_window, mosaic)
```

This makes overlap behavior stable while preventing a later candidate's nodata from erasing an earlier candidate's valid class.

## Resampling And Alignment

LULC is categorical data, so alignment must use nearest-neighbor resampling only. The destination grid is always the current AEF VRT grid. This means the `LULC` band has exactly the same pixel shape, CRS, transform, and bounds as the AEF tile.

## Nodata And Dtype Rules

All output bands use `int8` with nodata `-128`.

AEF values are copied unchanged from the VRT. LULC values are copied as class IDs after nearest-neighbor alignment, except:

- LULC source value `0` becomes `-128`.
- Pixels with any AEF band equal to `-128` get `LULC=-128`.
- Pixels without LULC coverage get `LULC=-128`.

Valid LULC class values for this output format are integers in `[1, 127]`. Source value `0` is nodata and is converted to `-128`. Source values greater than or equal to `128` are invalid for the chosen `int8` output because they would either overflow or collide with signed nodata semantics. If any candidate LULC value `>= 128` would be written for a tile, skip that tile, delete its temporary output, and log a warning.

The current downloaded LULC sample has values in the range `0-11`, so storing valid LULC classes as `int8` is safe for the current data.

The implementation should include a small round-trip test proving that written output reopens as a signed `int8` or equivalent GDAL signed-byte representation with nodata `-128` and the expected band descriptions.

## Error Handling

Tile-level errors are isolated. If one AEF tile cannot be opened, validated, aligned, or written, the module logs a warning and continues with the next tile.

`main()` should fail fast only for clearly invalid global configuration, such as a missing `AEF_DIR` or `LULC_DIR`.

Because existing final outputs are removed before tile processing starts, a skipped or failed tile leaves no stale final file from a previous run.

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
- Multiple LULC candidates with later valid pixels overriding earlier overlaps.
- Multiple LULC candidates where later nodata does not overwrite an earlier valid value.
- LULC source nodata `0` converting to `-128`.
- AEF nodata mask forcing `LULC=-128`.
- AEF band values are preserved byte-for-byte in output bands 1-64.
- LULC source values `>= 128` skip the tile and log a warning.
- Existing final output is removed when a tile is skipped or fails during rerun.
- No LULC candidate means no output and a warning.
- No valid LULC after alignment means no output and a warning.
- Output band descriptions include `A00` through `A63` and `LULC`.
- One test where AEF and LULC share the same origin and resolution, confirming 1:1 nearest-neighbor behavior.
- One test with an offset grid or different CRS, confirming that real nearest-neighbor reprojection still aligns to the AEF grid.
- Output round-trip metadata confirms dtype/nodata/band descriptions after reopening the GeoTIFF.

## Verification

Run checks in the repository Conda environment:

```bash
conda run -n mapping2 pytest tests/test_step11_extract.py
conda run -n mapping2 ruff check datapreparation/step11_extract.py tests/test_step11_extract.py
```

These are the minimum required checks for the implementation.
