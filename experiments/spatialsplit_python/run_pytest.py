"""Run local acceptance checks with all test outputs under this task."""

import os
import sys
from pathlib import Path

import duckdb
import pytest

TASK = Path(__file__).resolve().parent
ROOT = TASK.parents[1]
sys.path.insert(0, str(ROOT))
import model0.utils.spatialSplit as spatial

connect = duckdb.connect


def configured_connect(*args, **kwargs):
    kwargs.setdefault("config", {}).update(extension_directory=str(TASK / "extensions"))
    return connect(*args, **kwargs)


duckdb.connect = configured_connect
spatial.REGION_CACHE_DIR = TASK / "pytest-region-cache"
tag = os.environ.get("TEST_TAG", "candidate-r1")
raise SystemExit(pytest.main([
    str(ROOT / "tests/test_spatialSplit.py"),
    str(ROOT / "tests/test_spatialSplit_cache.py"),
    str(ROOT / "tests/test_model0_multiclass_data_loader.py"),
    str(ROOT / "tests/test_data_loader_api.py"),
    "-q", "--basetemp", str(TASK / f"pytest-{tag}"),
    "-o", f"cache_dir={TASK / 'pytest-cache'}",
    f"--junitxml={TASK / (tag + '.xml')}",
]))
