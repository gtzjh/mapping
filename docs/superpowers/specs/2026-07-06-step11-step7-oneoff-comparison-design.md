# Step11 Step7 One-Off Comparison Design

Date: 2026-07-06

## Goal

Turn the existing local `test_step11.py` note into a one-off exploration script
for checking whether Step11 AEF output is consistent with the matching Step7 AEF
columns after row-wise L2 normalization.

This script is not a formal pytest test and is not part of the repository's
regular verification workflow. It is intended for a local, repeatable data
inspection run.

## Input Files

The script reads:

- `sync/step11_extract_from_AEF/global_2024.parquet`
- `sync/step7_after_GEE/global_2024.parquet`

It only needs these columns from each file:

- `id`
- `A00` through `A63`

## Data Loading

The script first reads `id` and `A00...A63` from the Step11 parquet file.

It then uses the Step11 `id` values as a predicate filter when reading the Step7
parquet file through `pyarrow.dataset`. The Step7 read must request only `id`
and `A00...A63`, and should filter to rows whose `id` appears in the Step11
output.

The comparison data frame is built by left-joining Step11 to the filtered Step7
subset on `id`, so Step11 remains the reference set.

The script does not check for duplicate Step11 `id` values.

## Comparison Rule

For each matched row:

1. Take the Step7 `A00...A63` values.
2. Compute the row-wise L2 norm.
3. Divide the Step7 AEF vector by that norm.
4. Compare the normalized Step7 AEF vector with the Step11 `A00...A63` values.

The row-level difference is the maximum absolute difference across `A00...A63`.
The pass threshold for reporting is:

```text
1e-6
```

Rows whose maximum absolute difference is greater than `1e-6` are reported as
inconsistent.

## Missing IDs

If a Step11 `id` is not found in the filtered Step7 data, the script prints a
Chinese warning and continues comparing rows that did match.

Missing Step11 IDs do not cause a non-zero exit code.

The script does not report Step7 rows that are absent from Step11.

## Output

The script prints Chinese status messages and summaries. Column names remain in
English.

The output should include:

- Step11 rows read.
- Step7 rows read after filtering by Step11 IDs.
- Number of Step11 rows missing from Step7, if any.
- Number of matched rows compared.
- Maximum row-level absolute difference.
- Number of rows above the `1e-6` threshold.

If rows exceed the threshold, print the first 20 inconsistent examples. For each
example, include:

- `id`
- the maximum absolute difference for that row
- the column name with the maximum difference

The script always exits normally. It does not call `sys.exit(1)` when missing IDs
or above-threshold rows are found.

## Out of Scope

- No changes to `datapreparation/step11_extract_from_AEF.py`.
- No changes to `tests/test_step11_extract_from_AEF.py`.
- No formal pytest integration.
- No report of Step7 rows that did not enter Step11.
- No duplicate-ID validation.
- No generated output files.

## Run Command

Use the repository's required Python environment:

```bash
conda run -n mapping2 python test_step11.py
```
