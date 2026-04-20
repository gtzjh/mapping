from pathlib import Path

import pandas as pd


def main() -> None:
    parquet_path = Path("data/GBIF_download/europe_2022.parquet")
    df = pd.read_parquet(parquet_path)
    df.dropna(inplace=True)
    print(df.info(show_counts=True))

    # 用 describe 函数，并让输出保留3位小数，不要用科学计数法
    with pd.option_context("display.float_format", "{:.3f}".format):
        print(df.describe())
    # 统计一下specieskey中的唯一值
    # unique = df["species"].dropna().unique()
    # print(f"Unique specieskey count: {len(unique)}")


if __name__ == "__main__":
    main()