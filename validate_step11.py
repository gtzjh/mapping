"""
一次性检查 Step11 与 Step7 (从google earth engine上下载的)的 AEF 特征是否一致。

流程：
  1. 读取 sync/step11_extract_from_AEF/global_2024.parquet 的 id 与 A00-A63。
  2. 用 Step11 的 id 过滤读取 sync/step7_after_GEE/global_2024.parquet 的 id 与 A00-A63。
  3. 按 id 将 Step11 左连接到 Step7 子集。
  4. 将 Step7 的 A00-A63 按行 L2 归一化，再与 Step11 的 A00-A63 比较。
  5. 用 1e-6 作为最大绝对误差阈值，打印中文检查结果；脚本始终正常退出。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds


STEP11_PATH = Path("sync/step11_extract_from_AEF/global_2024.parquet")
STEP7_PATH = Path("sync/step7_after_GEE/global_2024.parquet")
BAND_COLUMNS = [f"A{i:02d}" for i in range(64)]
READ_COLUMNS = ["id", *BAND_COLUMNS]
DIFF_THRESHOLD = 1e-6
EXAMPLE_LIMIT = 20


def main() -> None:
    step11 = pd.read_parquet(STEP11_PATH, columns=READ_COLUMNS)
    step11_ids = step11["id"].dropna().tolist()
    print(f"读取 Step11 行数: {len(step11):,}")

    step7_dataset = ds.dataset(STEP7_PATH, format="parquet")
    step7 = step7_dataset.to_table(
        columns=READ_COLUMNS,
        filter=ds.field("id").isin(step11_ids),
    ).to_pandas()
    print(f"按 Step11 id 过滤后读取 Step7 行数: {len(step7):,}")

    merged = step11.merge(
        step7,
        on="id",
        how="left",
        suffixes=("_step11", "_step7"),
        indicator=True,
    )
    missing_step7 = merged["_merge"].eq("left_only")
    missing_count = int(missing_step7.sum())
    if missing_count:
        print(
            "警告: 有 "
            f"{missing_count:,} 条 Step11 记录没有在 Step7 中找到匹配 id。"
        )
        sample_missing_ids = merged.loc[missing_step7, "id"].head(EXAMPLE_LIMIT)
        print(f"前 {EXAMPLE_LIMIT} 个缺失 id 样例:")
        for missing_id in sample_missing_ids:
            print(f"- {missing_id}")

    matched = merged.loc[~missing_step7].copy()
    print(f"参与 A00-A63 比较的匹配行数: {len(matched):,}")

    if matched.empty:
        print("没有可比较的匹配行，检查结束。")
    else:
        step11_values = matched[
            [f"{column}_step11" for column in BAND_COLUMNS]
        ].to_numpy(dtype="float64")
        step7_values = matched[[f"{column}_step7" for column in BAND_COLUMNS]].to_numpy(
            dtype="float64"
        )

        step7_norms = np.linalg.norm(step7_values, axis=1, keepdims=True)
        normalizable = np.isfinite(step7_norms[:, 0]) & (step7_norms[:, 0] > 0)
        non_normalizable_count = int((~normalizable).sum())
        if non_normalizable_count:
            print(
                "警告: 有 "
                f"{non_normalizable_count:,} 条匹配 Step7 记录无法进行 L2 归一化，"
                "这些行不参与差异统计。"
            )

        comparable = matched.loc[normalizable].copy()
        if comparable.empty:
            print("没有可归一化并比较的匹配行，检查结束。")
        else:
            normalized_step7 = step7_values[normalizable] / step7_norms[normalizable]
            differences = np.abs(step11_values[normalizable] - normalized_step7)
            max_column_positions = differences.argmax(axis=1)
            row_max_abs_diff = differences.max(axis=1)
            above_threshold = row_max_abs_diff > DIFF_THRESHOLD
            above_threshold_count = int(above_threshold.sum())

            comparable["row_max_abs_diff"] = row_max_abs_diff
            comparable["max_diff_column"] = [
                BAND_COLUMNS[position] for position in max_column_positions
            ]

            print(f"最大逐行绝对误差: {row_max_abs_diff.max():.12g}")
            print(f"超过阈值 {DIFF_THRESHOLD:g} 的行数: {above_threshold_count:,}")

            if above_threshold_count:
                print(f"前 {EXAMPLE_LIMIT} 条超阈值样例:")
                examples = comparable.loc[
                    above_threshold,
                    ["id", "row_max_abs_diff", "max_diff_column"],
                ].head(EXAMPLE_LIMIT)
                for row in examples.itertuples(index=False):
                    print(
                        f"- id={row.id}, "
                        f"row_max_abs_diff={row.row_max_abs_diff:.12g}, "
                        f"max_diff_column={row.max_diff_column}"
                    )
            else:
                print("Step7 归一化后的 A00-A63 与 Step11 在阈值内一致。")


if __name__ == "__main__":
    main()
