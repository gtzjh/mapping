"""Enforce the process boundary between preparation and training."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest

from model0 import data_loader

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("path", "forbidden"),
    [
        ("datapreparation/data_clean.py", "model0"),
        ("datapreparation/utils/spatialsplit.py", "model0"),
        ("model0/data_loader.py", "datapreparation"),
    ],
)
def test_no_cross_package_imports(path: str, forbidden: str) -> None:
    """Both processes must run without importing the other package."""
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    np.testing.assert_equal(forbidden in imports, False)


def test_load_requires_only_data_dir() -> None:
    """A prepared pair is the only input to training data loading."""
    params = inspect.signature(data_loader.load).parameters
    np.testing.assert_equal(list(params), ["data_dir"])
    np.testing.assert_equal(
        params["data_dir"].default, inspect.Parameter.empty
    )
