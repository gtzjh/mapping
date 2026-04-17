from __future__ import annotations

from pathlib import Path

import pandas as pd


CSV_PATH = Path("/home/junhong/mapping/.logs/step3_progress_search - 副本.csv")
SPLIT_LINE = 158500
TARGET_COLUMN = "has_data"
TARGET_VALUE = 1


def count_ones_by_split_line(
    csv_path: Path,
    split_line: int,
    target_column: str = TARGET_COLUMN,
    target_value: int = TARGET_VALUE,
) -> tuple[int, int]:
    """Count target values before and after a given file line."""
    df = pd.read_csv(csv_path, encoding="utf-8")
    split_index = split_line - 2
    target_mask = df[target_column] == target_value

    before_count = int((target_mask & (df.index < split_index)).sum())
    after_count = int((target_mask & (df.index > split_index)).sum())

    return before_count, after_count


if __name__ == "__main__":
    before, after = count_ones_by_split_line(CSV_PATH, SPLIT_LINE)
    print(f"分界线: 第 {SPLIT_LINE} 行")
    print(f"{TARGET_COLUMN} == {TARGET_VALUE} 的数量（前面）: {before}")
    print(f"{TARGET_COLUMN} == {TARGET_VALUE} 的数量（后面）: {after}")