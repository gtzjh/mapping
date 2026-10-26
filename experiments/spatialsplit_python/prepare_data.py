"""Freeze the same cleaned 2024 input for old and new implementations."""

import importlib.metadata
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

TASK = Path(__file__).resolve().parent
ROOT = TASK.parents[1]
SOURCE = ROOT.parents[1]
BASELINE = TASK / "baseline"
sys.path.insert(0, str(BASELINE / "model0"))
import data_clean

for name, folder in (("STEP4_DIR", "step8_spThin"), ("STEP9_DIR", "step9_tag_ecoregion"),
                     ("STEP12_DIR", "step12_extract")):
    setattr(data_clean, name, SOURCE / "sync" / folder)

targets = re.findall(r'^\s*"([^"]+)"',
                     (BASELINE / "model0/taxon_target.sh").read_text(encoding="utf-8"), re.MULTILINE)
excluded = re.findall(r'^\s*"([^"]+)"',
                      (BASELINE / "model0/taxon_exclude.sh").read_text(encoding="utf-8"), re.MULTILINE)
started = time.perf_counter()
data = data_clean.Cleaner(target_level="genus").clean(
    year=[2024], bounding_box={"lon_min": -10, "lon_max": 40, "lat_min": 35, "lat_max": 70},
    lifeform="tree", exclude_taxa=excluded, max_coordinate_uncertainty_in_meters=10,
    minimum_records=3, strict_lifeform_filter=True,
)
data["label"] = data["genus"].astype(object).where(data["genus"].isin(targets), "background")
data.to_parquet(TASK / "input_2024.parquet")
restored = pd.read_parquet(TASK / "input_2024.parquet")
pd.testing.assert_frame_equal(restored, data, check_exact=True)
info = {"rows": len(data), "columns": len(data.columns), "labels": data.label.value_counts().to_dict(),
        "clean_and_save_seconds": time.perf_counter()-started,
        "versions": {name: importlib.metadata.version(name) for name in
                     ("duckdb", "numpy", "pandas", "scikit-learn", "geopandas", "pyogrio", "pyproj", "shapely", "pyarrow")},
        "sources": {folder: {"rows": pq.read_metadata(SOURCE / "sync" / folder / "global_2024.parquet").num_rows,
                              "bytes": (SOURCE / "sync" / folder / "global_2024.parquet").stat().st_size}
                    for folder in ("step8_spThin", "step9_tag_ecoregion", "step12_extract")}}
(TASK / "input_manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
print(json.dumps(info), flush=True)
