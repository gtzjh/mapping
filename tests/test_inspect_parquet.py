from pathlib import Path

import pandas as pd

PARQUET_PATH = Path("data/GBIF_after_GEE/global_2024.parquet")
DATASET_KEY_COLUMN = "datasetKey"
RECORD_COUNT_COLUMN = "record_count"


def main() -> None:
    """Load the configured parquet file for manual inspection."""
    df = pd.read_parquet(PARQUET_PATH)
    print(df.info())


if __name__ == "__main__":
    main()
