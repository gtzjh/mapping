# Step11 LULC-First Mask Optimization Design

Date: 2026-07-08

## Goal

Optimize the final Step11 LULC mask extraction for speed while preserving the current output contract.

The output remains a complete physical 65-band GeoTIFF for each successful AEF tile:

- Bands 1-64: masked AEF values.
- Band 65: masked aligned LULC class values.
- Shape, CRS, transform, dtype, nodata value, band descriptions, output path, and retained-class semantics remain unchanged.

The accepted optimization is aggressive internally but conservative externally: use the aligned LULC window as a cheap prefilter before reading and writing the expensive 64-band AEF window.

## Current Bottleneck

The current per-window flow always reads the 64-band AEF window before checking whether the aligned LULC window contains retained classes. For windows dominated by non-retained classes or LULC nodata, this does unnecessary work:

1. Read 64 AEF bands.
2. Build the LULC mosaic.
3. Compute the final keep mask.
4. Allocate masked AEF and LULC arrays.
5. Write 64 masked AEF bands and one masked LULC band, even when no output pixel can be retained.

The largest avoidable cost is AEF I/O and 64-band output writing for windows where aligned LULC has no tree (`2`) or rangeland (`11`) pixels.

## Confirmed Requirements

- Optimize for faster runtime.
- Keep the output as a full-size 65-band GeoTIFF.
- Do not switch to a VRT stack, LULC-only product, sparse table, crop, or valid-pixel index.
- Preserve the final keep rule:

```text
aligned_lulc_is_2_or_11 AND every_AEF_band_is_not_AEF_NODATA
```

- Pixels outside the final keep mask must read back as `OUTPUT_NODATA` in all 65 bands.
- Retained classes remain controlled by `LULC_RETAINED_CLASSES`.
- LULC alignment remains nearest-neighbor through the existing `WarpedVRT` mechanism.
- Existing LULC candidate discovery, sorted mosaic order, source nodata handling, tile-level failure handling, temporary output replacement, dtype, and compression settings remain unchanged.

## Proposed Data Flow

For each destination window:

1. Read the aligned LULC mosaic window first.
2. Compute:

```python
retained_lulc = np.isin(lulc_window, LULC_RETAINED_CLASSES)
```

3. If `retained_lulc` has no true pixel, skip the AEF read and skip writing this window.
4. If the LULC prefilter passes, read the 64-band AEF window.
5. Compute AEF validity:

```python
aef_valid = (aef_window != AEF_NODATA).all(axis=0)
keep = retained_lulc & aef_valid
```

6. If `keep` has no true pixel, skip writing this window.
7. If `keep` has true pixels, write masked AEF bands and masked LULC band for the window.
8. Mark the tile as valid only when at least one final `keep` pixel is written.

This preserves output semantics but avoids reading and writing AEF data for windows that cannot contribute retained pixels.

## Nodata Guarantee For Skipped Windows

Skipping a window is only safe if unwritten pixels reopen as `OUTPUT_NODATA`.

The implementation must make this explicit by one of these equivalent safe mechanisms:

- initialize the output raster to `OUTPUT_NODATA` before selective window writes; or
- rely on a verified Rasterio/GDAL behavior that unwritten blocks in this configured GeoTIFF reopen as the dataset nodata value.

The implementation must include a focused test that creates an output with a skipped window, reopens it, and confirms all bands in the skipped window read back as `OUTPUT_NODATA`.

If reliable nodata-on-unwritten-block behavior cannot be proven, the implementation should initialize the output explicitly rather than silently depending on driver defaults.

## Code Structure

Keep the public shape of `process_aef_tile()` familiar, but move the per-window decision into small helpers so the optimized flow remains readable.

Suggested helpers:

- `retained_lulc_mask(lulc_window) -> np.ndarray`: returns the retained-class boolean mask.
- `final_keep_mask(aef_window, retained_lulc) -> np.ndarray`: combines retained LULC pixels with AEF validity.
- `mask_output_window(aef_window, lulc_window, keep) -> tuple[np.ndarray, np.ndarray]`: applies final nodata masking before writing.

The exact helper names can follow nearby code style, but the implementation should keep three concepts separate:

1. LULC-only prefilter.
2. AEF validity check.
3. Final output masking.

## Error Handling

Tile-level exception handling remains unchanged. If a tile fails during reading, masking, validation, writing, or final replacement, clean up the temporary output and continue with the next tile.

The "no retained LULC values" skip reason should continue to mean no final retained pixel after LULC class filtering and AEF nodata filtering.

## Expected Performance Impact

The speedup depends on how sparse retained LULC classes are within AEF tiles.

Expected wins:

- windows with no LULC `2` or `11` avoid AEF 64-band reads;
- those same windows avoid 65-band writes;
- fewer large intermediate masked arrays are allocated;
- tiles with no retained pixels can be rejected after cheaper window-level checks.

Expected limits:

- LULC mosaic reads still happen for every window;
- windows with any retained LULC still need a full AEF window read to verify all 64 bands;
- very dense tree/rangeland tiles may see only modest gains.

## Tests

Update `tests/test_step11_extract.py` with focused coverage:

- A helper-level test verifies `retained_lulc_mask()` keeps only `2` and `11`.
- A helper-level test verifies the final keep mask still requires all AEF bands to be non-`AEF_NODATA`.
- A process-level test verifies a window with no retained LULC classes does not read AEF data.
- A process-level or integration test verifies skipped windows reopen as `OUTPUT_NODATA` in all 65 bands.
- A process-level test verifies a window with retained LULC but no final keep pixels after AEF nodata is skipped for writing.
- Existing tests continue to prove final output values match the current semantics.

Verification must run in the repository Conda environment:

```bash
conda run -n mapping2 pytest tests/test_step11_extract.py -q
conda run -n mapping2 ruff check datapreparation/step11_extract.py tests/test_step11_extract.py
```

## Non-Goals

- Do not add command-line arguments.
- Do not change output dtype, nodata value, output directory, or the 65-band layout.
- Do not change LULC retained classes.
- Do not change LULC candidate discovery or mosaic ordering.
- Do not change compression settings as part of this optimization.
- Do not reintroduce internal overviews.
- Do not implement process-level parallelism in this change.
- Do not convert outputs to COG.
