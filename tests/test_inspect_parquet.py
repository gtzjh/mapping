from pathlib import Path

import pandas as pd

PARQUET_PATH = Path("data/GBIF_after_GEE/global_2024.parquet")
DATASET_KEY_COLUMN = "datasetKey"
RECORD_COUNT_COLUMN = "record_count"


def main() -> None:
    """Load the configured parquet file for manual inspection."""
    df = pd.read_parquet(PARQUET_PATH)
    df.set_index("id", inplace=True)
    dataset_counts = (
        df.groupby(DATASET_KEY_COLUMN, dropna=False)
        .size()
        .reset_index(name=RECORD_COUNT_COLUMN)
        .sort_values(RECORD_COUNT_COLUMN, ascending=False)
    )
    print(dataset_counts)


if __name__ == "__main__":
    main()
