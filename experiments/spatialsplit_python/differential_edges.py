"""Check reviewer-requested numeric region and projected dtype contracts."""

import importlib.util
import json
import sys
from pathlib import Path

import duckdb
import pandas as pd

TASK = Path(__file__).resolve().parent
ROOT = TASK.parents[1]
connect = duckdb.connect


def configured_connect(*args, **kwargs):
    kwargs.setdefault("config", {}).update(extension_directory=str(TASK / "extensions"))
    return connect(*args, **kwargs)


duckdb.connect = configured_connect
modules = {}
for name, root in (("baseline", TASK / "baseline"), ("candidate", ROOT)):
    spec = importlib.util.spec_from_file_location(f"edge_{name}", root / "model0/utils/spatialSplit.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if name == "candidate":
        module.REGION_CACHE_DIR = TASK / "edge-cache"
    modules[name] = module

regions = TASK / "numeric-regions.geojson"
features = []
for left, right, region in ((0, 4, 9007199254740993), (4, 8, 9007199254740995), (0, 8, None)):
    features.append({"type": "Feature", "properties": {"region": region},
                     "geometry": {"type": "Polygon", "coordinates":
                                  [[[left, 0], [right, 0], [right, 1], [left, 1], [left, 0]]]}})
regions.write_text(json.dumps({"type": "FeatureCollection",
                               "crs": {"type": "name", "properties": {"name": "EPSG:4326"}},
                               "features": features}), encoding="utf-8")
data = pd.DataFrame({"lon": [i+.2 for i in range(8)], "lat": [.2]*8,
                     "label": ["a", "b"]*4})
results = {}
for name, module in modules.items():
    splitter = module.SpatialSplitter(1, region_path=regions, region_col="region")
    prepared = splitter._prepare_data(data, "lon", "lat", label_col="label")
    train, test = splitter.split(data, "lon", "lat", label_col="label", test_size=.25)
    folds = splitter.assign_folds(train, "lon", "lat", 2, "label")
    values = prepared[module._ASSIGNED_REGION_COL]
    results[name] = {"regions": values, "train": train, "test": test, "folds": folds}

report = {"numeric_regions": {name: {"values": item["regions"].tolist(),
                                     "dtype": str(item["regions"].dtype)} for name, item in results.items()}}
for key in ("regions", "train", "test", "folds"):
    try:
        if key in ("train", "test"):
            pd.testing.assert_frame_equal(results["candidate"][key], results["baseline"][key], check_exact=True)
        else:
            pd.testing.assert_series_equal(results["candidate"][key], results["baseline"][key], check_exact=True)
        report["numeric_regions"][key + "_equal"] = True
    except AssertionError as exc:
        report["numeric_regions"][key + "_equal"] = False
        report["numeric_regions"][key + "_error"] = str(exc)

data = pd.DataFrame({
    "lon": [i+.2 for i in range(12)], "lat": [50.2]*12, "label": ["a", "b"]*6,
    "nullable": pd.Series([1, None, 3]*4, dtype="Int64"),
    "text": pd.Series(["x", None, "y"]*4, dtype="string"),
    "category": pd.Categorical(["x", "y"]*6, categories=["y", "x", "unused"], ordered=True),
    "clock": pd.date_range("2024-01-01", periods=12, tz="Asia/Shanghai"),
})
frames = {}
for name, module in modules.items():
    splitter = module.SpatialSplitter(100000, crs=3857)
    frames[name] = splitter.split(data, "lon", "lat", label_col="label", test_size=.25)[0]
report["projected_dtypes"] = {name: frame.dtypes.astype(str).to_dict() for name, frame in frames.items()}
report["projected_dtypes"]["input"] = data.dtypes.astype(str).to_dict()
try:
    pd.testing.assert_frame_equal(frames["candidate"], frames["baseline"], check_exact=True)
    report["projected_dtypes"]["exact_equal"] = True
except AssertionError as exc:
    report["projected_dtypes"]["exact_equal"] = False
    report["projected_dtypes"]["error"] = str(exc)
pd.testing.assert_frame_equal(frames["candidate"], data.loc[frames["candidate"].index], check_exact=True)
report["projected_dtypes"]["candidate_preserves_input"] = True
report["projected_dtypes"]["policy"] = "User approved preserving input dtypes and timestamp precision. Legacy coercion is not required."
report["contract_pass"] = all(report["numeric_regions"][key + "_equal"]
                              for key in ("regions", "train", "test", "folds"))
(TASK / "differential-edges.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2), flush=True)
