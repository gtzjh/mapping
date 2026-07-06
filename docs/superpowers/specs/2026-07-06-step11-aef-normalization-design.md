# Step11 AEF Normalization Design

Date: 2026-07-06

## Goal

Bring `datapreparation/step11_extract_from_AEF.py` into closer alignment with the
AlphaEarth Foundations README:

- output complete AEF embeddings only;
- de-quantize raw AEF values with the documented formula;
- L2-normalize each final 64-dimensional embedding;
- remove antimeridian-specific candidate filtering that is unnecessary for AEF.

The public output schema remains unchanged:

```text
id, year, decimalLatitude, decimalLongitude, A00...A63
```

The `A00...A63` columns will directly contain the de-quantized and L2-normalized
embedding values.

## Current Context

Step11 reads yearly point parquet files, extracts raw AEF raster values from
provided VRTs, writes temporary part parquet files, combines parts, deduplicates
by `id`, de-quantizes AEF bands, and writes the yearly output parquet.

The current implementation:

- de-quantizes values but does not L2-normalize the 64-band vector;
- masks `-128` per band and may preserve partial embeddings;
- contains antimeridian-aware longitude filtering in `wgs84_candidate_mask()`.

The AEF README states that `-128` is a masked pixel value present in all channels
when present at all, and that de-quantized pixel vectors have Euclidean length 1.
It also notes that AEF index geometries do not cross the antimeridian.

## Data Flow

`extract_raster_points()` will keep extracting raw AEF values from rasters and
writing raw integer part parquet files. After sampling a raster, it will filter
rows with an all-channel pixel validity rule:

```python
valid_embedding_mask = ~(band_values == AEF_NODATA).any(axis=1)
```

Only rows whose 64 AEF bands are all valid will be included in the returned part
frame. This keeps temporary parts as complete raw embeddings. The current
per-band masking step, `band_df.mask(band_df == AEF_NODATA)`, will be removed,
because Step11 no longer represents partial AEF embeddings. The trailing
`drop_all_empty_band_rows(result)` call inside `extract_raster_points()` will
also be removed, because NoData filtering will already happen before the result
frame is assembled.

`finalize_year()` will keep its existing responsibility: read parts, combine
them, remove empty rows defensively, deduplicate by `id`, transform AEF values
to final output values, write the yearly parquet, and clean the temporary
directory. The `drop_all_empty_band_rows()` call in `finalize_year()` remains as
a defensive cleanup for old or manually created part files; normal Step11 parts
should already contain only complete embeddings.

Rename `dequantize_aef_band_values()` to `prepare_aef_embeddings()` so the
function name reflects its full responsibility. This function will be the final
embedding preparation step:

1. Convert raw AEF band values to `float64`.
2. Apply the documented de-quantization formula:

   ```python
   ((raw_values / AEF_DEQUANTIZATION_SCALE) ** 2) * np.sign(raw_values)
   ```

3. Compute the row-wise L2 norm across `A00...A63`.
4. Keep only rows with finite, positive norms.
5. Divide each row by its norm.
6. Return the unchanged output column set.

Rows removed because of invalid norms will be excluded from final output.
`prepare_aef_embeddings()` will remain a data transformation function without
logging side effects. `finalize_year()` will compare the row count before and
after calling it, and will log a warning if any rows were removed because their
de-quantized embeddings were not normalizable.

`wgs84_candidate_mask()` will become a plain buffered WGS84 bounding-box filter:
latitude between `lat_min` and `lat_max`, and longitude between `lon_min` and
`lon_max`. Longitude wrapping and `lon_min > lon_max` antimeridian behavior will
be removed.

## Boundary Behavior

NoData behavior:

- If any AEF band in a sampled pixel equals `AEF_NODATA`, the whole sampled row
  is invalid.
- Invalid sampled rows are removed before writing part parquet files.
- Partial AEF embeddings are not valid Step11 output.

Normalization behavior:

- Rows with non-finite norms or norms less than or equal to zero are removed.
- If any rows are removed for invalid norms, `finalize_year()` logs a warning
  with the removed row count after `prepare_aef_embeddings()` returns.
- Normal AEF data should not trigger this warning.

Empty output behavior:

- If there are no part files, Step11 still writes an empty parquet with the full
  output schema.
- If all rows are removed by NoData or normalization filtering, Step11 still
  writes an empty parquet with the full output schema.

Antimeridian behavior:

- Step11 does not support antimeridian-crossing candidate bounds because AEF
  index geometries do not require it.
- Final pixel safety still comes from projected bounds checks and raster row/col
  validation.

## Tests

Update `tests/test_step11_extract_from_AEF.py` to reflect the stricter AEF
contract:

- update de-quantization tests to verify both formula behavior and row-wise L2
  norm approximately equal to 1;
- verify that the raw input DataFrame is not mutated;
- add coverage for invalid, non-normalizable vectors such as all-zero raw bands;
- update NoData extraction tests so any `-128` band drops the whole sampled row;
- update extraction tests so part frames do not contain per-band `NaN` values
  created from `AEF_NODATA`;
- update finalization tests to call `prepare_aef_embeddings()` and assert that
  invalid-norm row warnings are emitted by `finalize_year()`, not by the
  transform helper;
- remove antimeridian-specific tests;
- keep ordinary WGS84 bbox filtering coverage, including buffered bounds;
- update finalization expectations where normalized values replace plain
  de-quantized values.

## Documentation

Update the Chinese module comment block at the top of
`datapreparation/step11_extract_from_AEF.py` so it matches the new behavior:

- part parquet files contain complete raw integer AEF embeddings;
- final yearly parquet files contain de-quantized and L2-normalized AEF values;
- any sampled pixel with `AEF_NODATA` in any band is removed;
- any non-normalizable embedding is removed;
- antimeridian candidate filtering is not part of the Step11 AEF contract.

## Verification

Run verification in the required Conda environment:

```bash
conda run -n mapping2 pytest tests/test_step11_extract_from_AEF.py
conda run -n mapping2 ruff check datapreparation/step11_extract_from_AEF.py tests/test_step11_extract_from_AEF.py
```

No long real execution test is required for this Step11-only change unless the
user asks for one.

## Out of Scope

- No new output columns.
- No new dependencies.
- No changes to downstream `model0` feature loading.
- No rewrite of Step11 into multiple modules.
- No changes to existing local dirty edits unrelated to this design.
