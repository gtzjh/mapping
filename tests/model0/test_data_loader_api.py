from __future__ import annotations

import ast
import importlib.util
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import get_args
from unittest.mock import Mock
from unittest.mock import patch

import pytest

MODEL0_DIR = Path(__file__).resolve().parents[2] / "model0"


def _load_module(name):
    spec = importlib.util.spec_from_file_location(
        f"_{name}_api_test", MODEL0_DIR / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    with (
        patch.object(sys, "path", [str(MODEL0_DIR), *sys.path]),
        patch.dict(
            sys.modules,
            {"utils.spatialSplit": SimpleNamespace(SpatialSplitter=Mock())},
        ),
    ):
        spec.loader.exec_module(module)
    return module


data_clean = _load_module("data_clean")
data_loader = _load_module("data_loader")


def test_data_clean_and_data_loader_only_import_utils_from_project_modules():
    project_modules = {path.stem for path in MODEL0_DIR.glob("*.py")}
    project_modules.update(
        path.name
        for path in MODEL0_DIR.iterdir()
        if (path / "__init__.py").exists()
    )
    for name in ("data_clean", "data_loader"):
        tree = ast.parse(
            (MODEL0_DIR / f"{name}.py").read_text(encoding="utf-8")
        )
        roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots.add(node.module.split(".")[0])
        assert roots.intersection(project_modules) <= {"utils"}


def test_data_clean_and_data_loader_share_common_dataframe_contract_values():
    assert get_args(data_clean.TargetLevel) == get_args(
        data_loader.TargetLevel
    )
    for name in (
        "SPECIES_COLUMN",
        "GENUS_COLUMN",
        "FAMILY_COLUMN",
        "LATITUDE_COLUMN",
        "LONGITUDE_COLUMN",
        "FEATURE_COLUMNS",
    ):
        assert getattr(data_clean, name) == getattr(data_loader, name)


def test_loader_imports_splitter_directly_and_defines_no_classes():
    tree = ast.parse(
        (MODEL0_DIR / "data_loader.py").read_text(encoding="utf-8")
    )
    assert any(
        isinstance(node, ast.ImportFrom)
        and node.module == "utils.spatialSplit"
        and any(alias.name == "SpatialSplitter" for alias in node.names)
        for node in tree.body
    )
    assert not any(isinstance(node, ast.ClassDef) for node in ast.walk(tree))
    assert not any(
        isinstance(node, ast.FunctionDef) and node.name == "SpatialSplitter"
        for node in tree.body
    )


@pytest.mark.parametrize(
    "name",
    [
        "load_dataset",
        "_split_labeled_dataset",
        "DEFAULT_VALIDATION_SIZE",
        "DEFAULT_TRAIN_FOLD_COUNT",
    ],
)
def test_data_loader_has_no_binary_api(name):
    assert not hasattr(data_loader, name)


def test_load_multiclass_dataset_keeps_public_signature_and_defaults():
    parameters = inspect.signature(
        data_loader.load_multiclass_dataset
    ).parameters
    assert list(parameters) == [
        "dataset",
        "target_level",
        "spatial_grid_size",
        "spatial_crs",
        "spatial_buffer_distance",
        "test_size",
        "train_fold_count",
        "train_group_col",
        "random_state",
        "target_taxa",
    ]
    assert (
        parameters["dataset"].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
    )
    assert parameters["target_level"].default is inspect.Parameter.empty
    assert all(
        parameter.kind == inspect.Parameter.KEYWORD_ONLY
        for name, parameter in parameters.items()
        if name != "dataset"
    )
    assert {
        name: parameter.default
        for name, parameter in parameters.items()
        if name not in {"dataset", "target_level"}
    } == {
        "spatial_grid_size": 10_000,
        "spatial_crs": 3035,
        "spatial_buffer_distance": 500,
        "test_size": 0.2,
        "train_fold_count": data_loader.DEFAULT_MULTICLASS_TRAIN_FOLD_COUNT,
        "train_group_col": None,
        "random_state": 42,
        "target_taxa": None,
    }
    assert data_loader.DEFAULT_MULTICLASS_TRAIN_FOLD_COUNT == 10
