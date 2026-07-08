# Step11 LULC Retained Classes Mask Design

Date: 2026-07-08

## Goal

Change `datapreparation/step11_extract.py` so the final 65-band Step11 GeoTIFF:

1. Keeps only pixels whose aligned LULC class is tree (`2`) or rangeland (`11`).
2. Writes pixels outside those classes as output nodata in both the LULC band and all 64 AEF bands.
3. Exposes GeoTIFF compression settings as top-level constants.
4. Builds internal GeoTIFF overviews after each successful tile is written.

This is a required output semantic, not an optional mode.

## Confirmed Decisions

- Do not add an enable/disable switch.
- Add a module-level retained-class constant, for example `LULC_RETAINED_CLASSES = (2, 11)`, so the class list is visible near the other Step11 parameters instead of hidden inside a function.
- If a tile has LULC coverage but no remaining `2` or `11` pixels after all masks, do not output that tile.
- Non-retained LULC classes, including values that would not fit in the final `int8` output, are treated as other classes and become nodata. They should not cause the tile to be skipped merely because they are not writable as `int8`.
- Existing LULC mosaic order remains unchanged: candidate rasters are sorted by path and later valid pixels override earlier valid pixels. The retained-class filter runs after this mosaic is complete.
- Compression remains configurable through module-level constants, with `DEFLATE` preserving current behavior by default and `ZSTD` available for newer readers.
- Internal overviews are built from the already-masked temporary GeoTIFF before it is moved to the final path.
- The final keep mask is:

```text
aligned_lulc_is_2_or_11 AND every_AEF_band_is_not_AEF_NODATA
```

If a pixel fails that mask, its LULC value and all AEF bands are written as `OUTPUT_NODATA`.

## Configuration

Add or update these top-level constants near the existing output settings:

- `LULC_RETAINED_CLASSES = (2, 11)` defines the required final retained LULC classes.
- `OUTPUT_COMPRESSION = "deflate"` keeps the current default compression.
- `OUTPUT_PREDICTOR = 2` preserves the current horizontal differencing predictor.
- `OUTPUT_ZLEVEL = None` lets GDAL use its default DEFLATE level unless a user sets an integer.
- `OUTPUT_ZSTD_LEVEL = None` lets GDAL use its default ZSTD level unless a user sets an integer.
- `OUTPUT_NUM_THREADS = None` leaves compression threading unset unless a user sets a value such as `"ALL_CPUS"`.
- `BUILD_OVERVIEWS = True` enables internal overview generation by default.
- `OVERVIEW_LEVELS = (2, 4, 8, 16, 32)` defines overview decimation factors.
- `OVERVIEW_RESAMPLING = Resampling.nearest` uses nearest-neighbor overviews because the output contains categorical LULC data and quantized integer AEF bands.

`build_output_profile()` should include only compression options that are meaningful for the selected compression. For example, `zlevel` is written only when `OUTPUT_COMPRESSION == "deflate"` and `OUTPUT_ZLEVEL` is not `None`; `zstd_level` is written only when `OUTPUT_COMPRESSION == "zstd"` and `OUTPUT_ZSTD_LEVEL` is not `None`.

## Data Flow

The per-window processing order becomes:

1. Read the 64-band AEF window.
2. Read the aligned LULC mosaic window using the existing nearest-neighbor `WarpedVRT` logic.
3. Compute the final retained-class keep mask from the aligned LULC mosaic and AEF nodata state.
4. Create masked output arrays:
   - LULC is unchanged only where the keep mask is true.
   - AEF values are unchanged only where the keep mask is true.
   - All other LULC and AEF pixels become `OUTPUT_NODATA`.
5. Track tile validity using the final keep mask, not merely any non-nodata LULC value.
6. Write the masked AEF bands and masked LULC band with the configured GeoTIFF compression profile.
7. If the tile has at least one retained pixel and overview generation is enabled, build internal overviews on the temporary output file.
8. Move the temporary output to the final path only after data writing and overview generation both succeed.

Because non-retained classes are removed before output casting, `validate_lulc_class_range()` should validate only values that remain after the retained-class mask.

## Interaction With Existing Behavior

This change preserves the current rule that AEF nodata invalidates the corresponding LULC pixel, but broadens the outcome: the same final invalid pixel is also nodata in all AEF output bands.

The current "no valid LULC values after alignment" skip condition should be interpreted as "no retained `2` or `11` LULC pixels after alignment and AEF nodata masking."

Existing stale-output cleanup and same-directory temporary-output behavior remain unchanged.

## Compression And Overviews

The compression and overview behavior from `docs/superpowers/specs/2026-07-08-step11-compression-overviews-design.md` is included in this implementation.

The output file should first receive the masked AEF and LULC data. Internal overviews, if enabled, are then built from that masked temporary GeoTIFF before it is moved to the final output path. If overview generation fails, the tile is treated as failed: temporary output is cleaned up and no stale final output is left behind.

This supports the common edit:

```python
OUTPUT_COMPRESSION = "zstd"
OUTPUT_ZSTD_LEVEL = 9
OUTPUT_NUM_THREADS = "ALL_CPUS"
```

## Tests

Add focused coverage in `tests/test_step11_extract.py`:

- A helper-level test proves that LULC classes `2` and `11` are retained, while `0`, other classes, and pixels with any AEF nodata become `OUTPUT_NODATA`.
- The same helper-level test or a second one proves that AEF bands are also set to `OUTPUT_NODATA` outside the final keep mask.
- An end-to-end tile write test verifies that output band 65 contains only `2`, `11`, and nodata, and that AEF bands are nodata wherever the LULC band is nodata.
- A tile with LULC values but no retained `2` or `11` pixels is skipped and leaves no final output.
- A non-retained LULC value such as `128` does not cause a tile skip when retained classes remain elsewhere.
- `build_output_profile()` preserves the existing DEFLATE default and accepts ZSTD-related constants through monkeypatching.
- A small end-to-end tile write produces internal overviews when `BUILD_OVERVIEWS` is true.
- The same end-to-end path produces no overviews when `BUILD_OVERVIEWS` is false.

Verification must run in the repository Conda environment:

```bash
conda run -n mapping2 pytest tests/test_step11_extract.py -q
conda run -n mapping2 ruff check datapreparation/step11_extract.py tests/test_step11_extract.py
```

## Non-Goals

- Do not add command-line arguments.
- Do not add a feature switch for this mask.
- Do not change the LULC candidate discovery or mosaic ordering.
- Do not change output dtype, nodata value, output directory, or the 65-band layout.
- Do not implement a separate output product for non-tree/rangeland pixels.
- Do not convert outputs to COG in this change.
- Do not use lossy compression methods such as JPEG or WEBP.
