"""Simple SpatialSplitter demo for the test2 points dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from model0.utils.spatialSplit import SpatialSplitter


INPUT_PATH = Path("tests/test_data/test2_points.csv")
OUTPUT_PATH = Path("tests/test_data/test2_points_spatialsplit_demo.csv")
REGION_PATH = Path("sync/GISData/regions/ISO3166A2_4326.shp")

LONGITUDE_COLUMN = "decimalLongitude"
LATITUDE_COLUMN = "decimalLatitude"
REGION_COLUMN = "ISO_A2_EH"

GRID_SIZE_METERS = 100_000
BUFFER_DISTANCE_METERS = 10_000
GRID_CRS_WKID = 3035
TEST_SIZE = 0.2
RANDOM_STATE = 42


def main() -> None:
    points = pd.read_csv(INPUT_PATH, keep_default_na=False)

    splitter = SpatialSplitter(
        grid_size=GRID_SIZE_METERS,
        crs=GRID_CRS_WKID,
    )
    train_df, test_df = splitter.split(
        points,
        lon_col=LONGITUDE_COLUMN,
        lat_col=LATITUDE_COLUMN,
        region_path=REGION_PATH,
        region_col=REGION_COLUMN,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        keep_grid_id=True,
        buffer_distance=BUFFER_DISTANCE_METERS,
    )

    train_df = train_df.assign(split="train")
    test_df = test_df.assign(split="test")
    output = pd.concat([train_df, test_df]).sort_index()
    output.to_csv(OUTPUT_PATH, index=False)


if __name__ == "__main__":
    main()
