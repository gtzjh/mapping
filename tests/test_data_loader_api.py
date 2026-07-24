from __future__ import annotations

import ast
import inspect
import sys
import types
from pathlib import Path
from typing import get_args


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL0_DIR = PROJECT_ROOT / "model0"
if str(MODEL0_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL0_DIR))


class ImportOnlySpatialSplitter:
    pass


spatial_split_module = types.ModuleType("utils.spatialSplit")
spatial_split_module.SpatialSplitter = ImportOnlySpatialSplitter
sys.modules["utils.spatialSplit"] = spatial_split_module

import data_clean  # noqa: E402
import data_loader  # noqa: E402


def _project_import_roots(module_path: Path) -> set[str]:
    tree = ast.parse(module_path.read_text(encoding="utf-8"))

    import_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            import_roots.update(
                alias.name.split(".", maxsplit=1)[0] for alias in node.names
            )
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            import_roots.add(node.module.split(".", maxsplit=1)[0])

    return import_roots


def test_data_clean_and_data_loader_only_import_utils_from_project_modules() -> None:
    project_modules = {path.stem for path in MODEL0_DIR.glob("*.py")}
    project_modules.update(
        path.name for path in MODEL0_DIR.iterdir() if (path / "__init__.py").exists()
    )
    allowed_project_imports = {"utils"}

    for module_name in ("data_clean", "data_loader"):
        module_path = MODEL0_DIR / f"{module_name}.py"
        forbidden_imports = (
            _project_import_roots(module_path)
            .intersection(project_modules)
            .difference(allowed_project_imports)
        )

        assert forbidden_imports == set()


def test_data_clean_and_data_loader_share_equal_dataframe_contract_values() -> None:
    assert get_args(data_clean.TargetLevel) == get_args(data_loader.TargetLevel)
    assert data_clean.SPECIES_COLUMN == data_loader.SPECIES_COLUMN
    assert data_clean.GENUS_COLUMN == data_loader.GENUS_COLUMN
    assert data_clean.FAMILY_COLUMN == data_loader.FAMILY_COLUMN
    assert data_clean.LABEL_COLUMN == data_loader.LABEL_COLUMN
    assert data_clean.LATITUDE_COLUMN == data_loader.LATITUDE_COLUMN
    assert data_clean.LONGITUDE_COLUMN == data_loader.LONGITUDE_COLUMN
    assert data_clean.FEATURE_COLUMNS == data_loader.FEATURE_COLUMNS
    assert data_clean.BACKGROUND_LABEL == data_loader.BACKGROUND_LABEL


def test_data_loader_imports_spatial_splitter_directly_from_utils() -> None:
    module_path = MODEL0_DIR / "data_loader.py"
    tree = ast.parse(module_path.read_text(encoding="utf-8"))

    has_direct_import = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "utils.spatialSplit"
        and any(alias.name == "SpatialSplitter" for alias in node.names)
        for node in tree.body
    )
    wrapper_functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "SpatialSplitter"
    ]

    assert has_direct_import
    assert wrapper_functions == []


def test_data_loader_uses_assign_folds_api() -> None:
    module_path = MODEL0_DIR / "data_loader.py"
    source = module_path.read_text(encoding="utf-8")

    assert ".assign_folds(" in source
    removed_method_call = "." + "group_folds" + "("
    assert removed_method_call not in source


def test_load_dataset_public_api_starts_from_cleaned_dataset() -> None:
    signature = inspect.signature(data_loader.load_dataset)
    docstring = inspect.getdoc(data_loader.load_dataset) or ""

    assert next(iter(signature.parameters)) == "dataset"

    for removed_parameter in (
        "dataset_path",
        "year",
        "continent",
        "bounding_box",
        "negative_sample_ratio",
        "negative_stratified_col",
    ):
        assert removed_parameter not in signature.parameters
        assert removed_parameter not in docstring

    assert "negative_keep_records_per_grid" not in signature.parameters
    assert "negative_keep_records_per_grid" not in docstring


def test_load_multiclass_dataset_public_api_uses_one_split_and_ten_folds() -> None:
    signature = inspect.signature(data_loader.load_multiclass_dataset)
    docstring = inspect.getdoc(data_loader.load_multiclass_dataset) or ""

    assert next(iter(signature.parameters)) == "dataset"
    assert "minimum_class_grid_count" not in signature.parameters
    assert "validation_size" not in signature.parameters
    assert (
        signature.parameters["train_fold_count"].default
        == data_loader.DEFAULT_MULTICLASS_TRAIN_FOLD_COUNT
        == 10
    )
    assert data_loader.DEFAULT_TRAIN_FOLD_COUNT == 5
    assert "train/test" in docstring
    assert "validation" not in docstring.lower()


def test_multiclass_loader_no_longer_prechecks_grid_coverage() -> None:
    module_path = MODEL0_DIR / "data_loader.py"
    source = module_path.read_text(encoding="utf-8")

    assert "DEFAULT_MINIMUM_CLASS_GRID_COUNT" not in source
    assert "_validate_minimum_class_grid_count" not in source
    assert "_validate_input_grid_coverage" not in source
    assert ".assign_grid_ids(" not in source
    assert "always_assign_folds" not in source
