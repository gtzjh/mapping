from __future__ import annotations

import inspect
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL0_DIR = PROJECT_ROOT / "model0"
if str(MODEL0_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL0_DIR))

import data_loader  # noqa: E402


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
