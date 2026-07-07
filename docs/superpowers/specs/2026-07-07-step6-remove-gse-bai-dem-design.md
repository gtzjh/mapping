# Design: Remove GSE, LandsatBAI, DEM from step6_gee_sources.py

**Date:** 2026-07-07  
**Scope:** `datapreparation/step6_gee_sources.py` and its tests

---

## Background

`step6_gee_sources.py` currently defines five GEE data sources:
`GSE`, `LandsatEVI`, `LandsatBAI`, `DynamicWorld`, `DEM`.

The downstream model no longer needs the features produced by GSE (64-band satellite
embeddings), LandsatBAI (burn area index), and DEM (elevation, slope, aspect). Step7
is being updated in a parallel task to stop reading those columns. The existing progress
file will be cleared and the crawl re-run from scratch.

---

## Goal

Hard-delete all code for the three removed sources from `step6_gee_sources.py` and
its tests. After the change, only `LandsatEVI` and `DynamicWorld` remain.

---

## What Changes

### Constants and module-level variables

| Item | Action |
|---|---|
| `GSE_COLLECTION_ID` | delete |
| `LANDSAT_BAI_COLLECTION_ID` | delete |
| `DEM_IMAGE_ID` | delete |
| `GSE_START_MONTH_DAY` | delete |
| `GSE_END_MONTH_DAY` | delete |
| `_GSE_NATIVE_BANDS` | delete |
| `_gse_band_count_checked` | delete |
| `DEFAULT_SOURCE_NAMES` | `("LandsatEVI", "DynamicWorld")` |
| `SOURCE_OUTPUT_COLUMNS` | remove `"GSE"`, `"LandsatBAI"`, `"DEM"` keys |
| `LANDSAT_EVI_COLLECTION_ID` | keep |
| `DYNAMIC_WORLD_COLLECTION_ID` | keep |
| `YEAR_START_MONTH_DAY`, `YEAR_END_MONTH_DAY` | keep (used by EVI and DynamicWorld) |
| `LANDSAT_PERCENTILE` | keep |

### Functions

| Function | Action |
|---|---|
| `_build_gse_image` | delete |
| `_build_dem_image` | delete |
| `_assert_gse_native_band_count` | delete |
| `_gse_year_window` | delete |
| `_build_source_image` | remove `GSE`, `LandsatBAI`, `DEM` branches; keep `LandsatEVI`, `DynamicWorld`, `raise ValueError` |
| `_build_percentile_image` | keep (still called by LandsatEVI) |
| `_build_dynamic_world_image` | keep |
| `_finalize_image` | keep |
| `_validate_source_names` | keep (no change needed; removed names simply become invalid) |
| `_year_window` | keep |
| `build_step6_image` | keep |
| `__all__` | keep unchanged |

### Tests

**Delete:**
- Test cases for `_build_gse_image`, `_build_dem_image`, `_assert_gse_native_band_count`, `_gse_year_window`
- Test cases for `LandsatBAI` source building
- Positive test cases that pass `"GSE"`, `"LandsatBAI"`, or `"DEM"` to `_validate_source_names` / `build_step6_image`

**Update:**
- `DEFAULT_SOURCE_NAMES` assertion: `("LandsatEVI", "DynamicWorld")`
- `SOURCE_OUTPUT_COLUMNS` assertion: only `"LandsatEVI"` and `"DynamicWorld"` keys

**Keep:**
- LandsatEVI and DynamicWorld source-building tests
- `_validate_source_names` boundary tests (empty list, duplicates, non-string)
- `build_step6_image` integration path tests using the two remaining sources
- Passing a removed source name (`"GSE"`, `"BAI"`, `"DEM"`) now raises `ValueError` — this behavior is unchanged, the names are just no longer in `SOURCE_OUTPUT_COLUMNS`

### Module top comment block

Update the Chinese comment block to reflect:
- only LandsatEVI and DynamicWorld as active sources
- remove references to GSE 64-band embeddings, BAI, and DEM/terrain

---

## Out of Scope

- `step6_fetch_GEE.py`: no changes needed (it only binds `year` to `build_step6_image`; it does not reference individual source names)
- `datapreparation/gee/`: no changes (it is source-agnostic)
- Step7 changes: handled in a separate parallel task
- Progress file cleanup: user will handle manually before re-running

---

## Acceptance Criteria

- `DEFAULT_SOURCE_NAMES == ("LandsatEVI", "DynamicWorld")`
- `SOURCE_OUTPUT_COLUMNS` has exactly two keys: `"LandsatEVI"` and `"DynamicWorld"`
- No function or constant for GSE, BAI, or DEM remains in the module
- `_build_percentile_image` still exists and is called by the EVI path
- Passing `"GSE"`, `"LandsatBAI"`, or `"DEM"` to `build_step6_image` raises `ValueError`
- All relevant `pytest` and `ruff` checks pass under `conda run -n mapping2`
