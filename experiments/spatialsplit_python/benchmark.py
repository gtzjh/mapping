"""Compare frozen baseline and production candidate in fresh processes."""

import functools
import hashlib
import importlib.util
import io
import json
import logging
import os
import pickle
import sys
import threading
import time
from pathlib import Path

import duckdb
import pandas as pd
import psutil

TASK = Path(__file__).resolve().parent
ROOT = TASK.parents[1]
SOURCE = ROOT.parents[1]
CASE = os.environ.get("BENCH_CASE", "baseline")
SIZE = int(os.environ.get("BENCH_SIZE", "2000"))
TAG = os.environ.get("BENCH_TAG", f"{CASE}-{SIZE}")
CODE_ROOT = TASK / "baseline" if CASE == "baseline" else ROOT
file = CODE_ROOT / "model0/utils/spatialSplit.py"
spec = importlib.util.spec_from_file_location("benchmark_spatial", file)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
code_hash = hashlib.sha256(file.read_bytes()).hexdigest()
real_connect = duckdb.connect
connections = 0


def connect(*args, **kwargs):
    global connections
    connections += 1
    kwargs.setdefault("config", {}).update(extension_directory=str(TASK / "extensions"), threads=12)
    return real_connect(*args, **kwargs)


duckdb.connect = connect
if CASE != "baseline":
    module.REGION_CACHE_DIR = TASK / "caches" / os.environ.get("CACHE_NAME", TAG)
    module.INTERSECTION_WORKERS = int(os.environ.get("WORKERS", "4"))

data = pd.read_parquet(TASK / "input_2024.parquet")
if SIZE and SIZE < len(data):
    data = data.sample(n=SIZE, random_state=42).sort_index()
input_hash = hashlib.sha256(pd.util.hash_pandas_object(data, index=True).values.tobytes()).hexdigest()
warnings = io.StringIO()
handler = logging.StreamHandler(warnings)
handler.setLevel(logging.WARNING)
module.logger.addHandler(handler)
module.logger.propagate = False
stages = []
phase = "setup"
prepared = {}
resources = []
process = psutil.Process()
stop = threading.Event()


def monitor():
    while not stop.wait(0.1):
        resources.append({"time": time.perf_counter(), "phase": phase,
                          "rss": process.memory_info().rss, "cpu": sum(process.cpu_times()[:2])})


def timed(function):
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        started, cpu = time.perf_counter(), time.process_time()
        result = function(*args, **kwargs)
        item = {"phase": phase, "function": function.__name__,
                "seconds": time.perf_counter()-started, "cpu_seconds": time.process_time()-cpu}
        stages.append(item)
        print(json.dumps(item), flush=True)
        if function.__name__ == "_prepare_data":
            prepared[phase] = result[[module._GROUP_COL, module._ASSIGNED_REGION_COL]].copy()
        return result
    return wrapped


for name in ("_add_projected_grid_coordinates_duckdb", "_add_projected_grid_coordinates",
             "_assign_region_by_grid_area_duckdb", "_assign_region_by_grid_area", "_region_context",
             "_build_fold_grid_metadata", "_assign_spatial_fold_groups", "_warn_about_fold_class_coverage"):
    if hasattr(module, name):
        setattr(module, name, timed(getattr(module, name)))
module.SpatialSplitter._prepare_data = timed(module.SpatialSplitter._prepare_data)
splitter = module.SpatialSplitter(10000, crs=3035,
                                 region_path=SOURCE / "sync/GISData/Ecoregions2017.shp",
                                 region_col="ECO_NAME")
worker = threading.Thread(target=monitor, daemon=True)
worker.start()
started, cpu = time.perf_counter(), time.process_time()
phase = "split"
train, test = splitter.split(data, "decimalLongitude", "decimalLatitude", label_col="label",
                             random_state=42, test_size=0.2, buffer_distance=100)
phase = "folds"
folds = splitter.assign_folds(train, "decimalLongitude", "decimalLatitude", 8, "label", random_state=42)
elapsed, cpu_used = time.perf_counter()-started, time.process_time()-cpu
stop.set()
worker.join()
assert input_hash == hashlib.sha256(pd.util.hash_pandas_object(data, index=True).values.tobytes()).hexdigest()
reference = TASK / f"reference-{SIZE}.pickle"
payload = (train, test, folds, prepared, warnings.getvalue().splitlines())
equality = {}
if CASE == "baseline" and not reference.exists():
    with reference.open("wb") as stream:
        pickle.dump(payload, stream)
else:
    with reference.open("rb") as stream:
        expected = pickle.load(stream)
    for name, actual, previous in zip(("train", "test"), payload[:2], expected[:2]):
        pd.testing.assert_frame_equal(actual, previous, check_exact=True)
        equality[name] = True
    pd.testing.assert_series_equal(folds, expected[2], check_exact=True)
    equality["folds"] = True
    for key in ("split", "folds"):
        pd.testing.assert_frame_equal(prepared[key], expected[3][key], check_exact=True)
    equality["grid_regions"] = True
    assert payload[4] == expected[4]
    equality["warnings"] = True
if CASE != "baseline":
    assert connections == 0
assert code_hash == hashlib.sha256(file.read_bytes()).hexdigest()
report = {"tag": TAG, "case": CASE, "input_rows": len(data), "input_hash": input_hash,
          "code_hash": code_hash, "seconds": elapsed, "cpu_seconds": cpu_used,
          "mean_cpu_cores": cpu_used/elapsed, "peak_rss_gib": max(x["rss"] for x in resources)/2**30,
          "train_rows": len(train), "test_rows": len(test), "fold_counts": folds.value_counts().to_dict(),
          "spatial_grids": prepared["split"][module._GROUP_COL].nunique(),
          "train_grids": prepared["folds"][module._GROUP_COL].nunique(),
          "equality": equality, "input_unchanged": True, "duckdb_connections": connections,
          "workers": getattr(module, "INTERSECTION_WORKERS", None),
          "cache_name": os.environ.get("CACHE_NAME"), "warnings": payload[4],
          "stages": stages, "resources": resources,
          "machine": {"cpu_count": psutil.cpu_count(), "memory_gib": psutil.virtual_memory().total/2**30}}
(TASK / f"{TAG}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps({key: value for key, value in report.items()
                  if key not in ("resources", "stages", "warnings")}), flush=True)
