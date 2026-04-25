"""
从 data/GSE 目录读取 parquet 文件（一次性读取文件夹，不用迭代读取）
把 -9999 设定为空
做一个描述性统计
"""

from pathlib import Path

import numpy as np
import pandas as pd


GSE_PATH = Path("data/GSE")
MISSING_SENTINEL = -9999


def main() -> None:
    if not GSE_PATH.exists():
        raise FileNotFoundError(f"找不到目录: {GSE_PATH}")

    # 直接读取 parquet 目录，让 pandas 一次性拼接所有分片文件。
    df = pd.read_parquet(GSE_PATH)
    print(f"Loaded {len(df):,} rows x {df.shape[1]} columns from {GSE_PATH}")

    numeric_columns = df.select_dtypes(include="number").columns
    sentinel_counts = (df[numeric_columns] == MISSING_SENTINEL).sum()
    sentinel_counts = sentinel_counts[sentinel_counts > 0].sort_values(ascending=False)

    if not sentinel_counts.empty:
        print(f"\nColumns containing {MISSING_SENTINEL}:")
        print(sentinel_counts)

    df = df.replace(MISSING_SENTINEL, np.nan)
    print("\nData overview:")
    print(df.info(show_counts=True))

    print("\nDescriptive statistics:")
    with pd.option_context("display.float_format", "{:.3f}".format):
        print(df.describe())


if __name__ == "__main__":
    main()
