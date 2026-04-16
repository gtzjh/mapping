"""读取进度文件，删除 `has_data == 1` 的记录后重写。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


PROGRESS_FILE = Path(".logs/step3_progress_search.csv")


def rewrite_progress_file(progress_file: Path) -> None:
    """删除进度文件中 `has_data == 1` 的行并原地重写。"""
    temp_file = progress_file.with_suffix(".tmp")
    try:
        dataframe = pd.read_csv(progress_file)
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"CSV header is missing: {progress_file}") from error

    if "has_data" in dataframe.columns:
        dataframe = dataframe.loc[dataframe["has_data"].astype(str) != "1"]

    dataframe.to_csv(temp_file, index=False)

    temp_file.replace(progress_file)


if __name__ == "__main__":
    rewrite_progress_file(PROGRESS_FILE)