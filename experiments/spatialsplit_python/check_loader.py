"""Check the real loader against frozen spatial outputs on the 2024 fixture."""

import json
import pickle
import sys
from pathlib import Path

import pandas as pd

TASK = Path(__file__).resolve().parent
ROOT = TASK.parents[1]
SOURCE = ROOT.parents[1]
sys.path.insert(0, str(ROOT / "model0"))
import data_loader
from utils import spatialSplit

spatialSplit.REGION_CACHE_DIR = TASK / "caches/cold-r1"
data_loader.REGION_PATH = str(SOURCE / "sync/GISData/Ecoregions2017.shp")
data = pd.read_parquet(TASK / "input_2024.parquet")
original = data.copy(deep=True)
result = data_loader.load_multiclass_dataset(
    data, target_level="genus", target_taxa=["Fagus", "Alnus", "Betula"],
    spatial_grid_size=10000, spatial_crs=3035, spatial_buffer_distance=100,
    train_fold_count=8, train_group_col="spatial_fold", random_state=42,
)
with (TASK / "reference-0.pickle").open("rb") as stream:
    train, test, folds, *_ = pickle.load(stream)
coverage = folds.groupby(train.label).nunique()
assert (coverage >= 2).all()
columns = [*[f"A{i:02d}" for i in range(64)], "label"]
expected_train = train.loc[folds.index, columns].copy()
expected_train["spatial_fold"] = folds.astype("int64")
pd.testing.assert_frame_equal(result["train"], expected_train, check_exact=True)
pd.testing.assert_frame_equal(result["test"], test[columns], check_exact=True)
pd.testing.assert_frame_equal(data, original, check_exact=True)
report = {"passed": True, "train_rows": len(result["train"]), "test_rows": len(result["test"]),
          "train_columns": len(result["train"].columns), "test_columns": len(result["test"].columns),
          "fold_counts_per_label": coverage.to_dict(), "input_unchanged": True}
(TASK / "loader-integration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report), flush=True)
