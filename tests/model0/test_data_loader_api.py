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
        patch.dict(
            sys.modules,
            {
                "model0.utils.spatialsplit": SimpleNamespace(
                    spatialsplit=Mock()
                )
            },
        ),
    ):
        spec.loader.exec_module(module)
    return module


data_clean = _load_module("data_clean")
data_loader = _load_module("data_loader")


def test_data_clean_and_data_loader_only_import_utils_from_project_modules():
    project_modules = {"model0"}
    project_modules.update(path.stem for path in MODEL0_DIR.glob("*.py"))
    project_modules.update(
        path.name
        for path in MODEL0_DIR.iterdir()
        if (path / "__init__.py").exists()
    )
    for name in ("data_clean", "data_loader"):
        tree = ast.parse(
            (MODEL0_DIR / f"{name}.py").read_text(encoding="utf-8")
        )
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module)
        project_imports = {
            name for name in imports if name.split(".")[0] in project_modules
        }
        assert project_imports <= {"model0.utils.spatialsplit"}


def test_data_clean_and_data_loader_share_target_levels():
    assert get_args(data_clean.TargetLevel) == get_args(
        data_loader.TargetLevel
    )


def test_loader_imports_splitter_directly_and_defines_no_classes():
    tree = ast.parse(
        (MODEL0_DIR / "data_loader.py").read_text(encoding="utf-8")
    )
    assert any(
        isinstance(node, ast.ImportFrom)
        and node.module == "model0.utils.spatialsplit"
        and any(alias.name == "spatialsplit" for alias in node.names)
        for node in tree.body
    )
    assert not any(isinstance(node, ast.ClassDef) for node in ast.walk(tree))
    assert not any(
        isinstance(node, ast.FunctionDef) and node.name == "spatialsplit"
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


def test_load_exposes_explicit_keyword_arguments_with_existing_defaults():
    parameters = inspect.signature(data_loader.load).parameters
    defaults = {
        "spatial_grid_size": 10_000,
        "spatial_crs": 3035,
        "spatial_buffer_distance": 500,
        "test_size": 0.2,
        "train_fold_count": 10,
        "train_group_col": None,
        "random_state": 42,
        "target_taxa": None,
    }
    assert list(parameters) == ["dataset", "target_level", *defaults]
    assert (
        parameters["dataset"].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
    )
    assert parameters["target_level"].default is inspect.Parameter.empty
    assert parameters["target_level"].kind == inspect.Parameter.KEYWORD_ONLY
    for name, default in defaults.items():
        assert parameters[name].kind == inspect.Parameter.KEYWORD_ONLY
        assert parameters[name].default == default
