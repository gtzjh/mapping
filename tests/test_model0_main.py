from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAIN_PATH = PROJECT_ROOT / "model0" / "main.py"


def _load_main_module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Load main.py with fake top-level dependencies."""
    train_data = pd.DataFrame({"feature": [1], "label": ["Target species"]})
    val_sparse_data = pd.DataFrame({"feature": [2], "label": ["background"]})
    val_data = pd.DataFrame({"feature": [3], "label": ["background"]})
    test_sparse_data = pd.DataFrame({"feature": [4], "label": ["background"]})
    test_data = pd.DataFrame({"feature": [5], "label": ["background"]})
    run_kwargs: dict[str, Any] = {}

    data_loader_module = types.ModuleType("data_loader")
    models_module = types.ModuleType("models")
    taxon_config_module = types.ModuleType("taxon_config")

    def fake_load_dataset(**_kwargs: object) -> tuple[pd.DataFrame, ...]:
        return (
            train_data,
            val_sparse_data,
            val_data,
            test_sparse_data,
            test_data,
        )

    def fake_run_autogluon(**kwargs: Any) -> None:
        run_kwargs.update(kwargs)

    setattr(data_loader_module, "load_dataset", fake_load_dataset)
    setattr(models_module, "run_autogluon", fake_run_autogluon)
    setattr(taxon_config_module, "load_target_taxon", lambda _level: ("Target species",))
    monkeypatch.setitem(sys.modules, "data_loader", data_loader_module)
    monkeypatch.setitem(sys.modules, "models", models_module)
    monkeypatch.setitem(sys.modules, "taxon_config", taxon_config_module)

    spec = importlib.util.spec_from_file_location("model0_main_under_test", MAIN_PATH)
    assert spec is not None
    assert spec.loader is not None
    main_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main_module)

    setattr(main_module, "_test_dataframes", fake_load_dataset())
    setattr(main_module, "_test_run_kwargs", run_kwargs)
    return main_module


def test_main_saves_five_csvs_and_forwards_exact_dataframes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main_module(monkeypatch)
    dataframes = cast(tuple[pd.DataFrame, ...], main_module._test_dataframes)
    run_kwargs = cast(dict[str, Any], main_module._test_run_kwargs)

    main_module.main()

    results_dir = tmp_path / "Results" / "Target_species"
    expected_feature_by_filename = {
        "train.csv": 1,
        "val_sparse.csv": 2,
        "val.csv": 3,
        "test_sparse.csv": 4,
        "test.csv": 5,
    }
    for filename, expected_feature in expected_feature_by_filename.items():
        csv_path = results_dir / filename
        assert csv_path.is_file()
        saved_data = pd.read_csv(csv_path, index_col=0)
        assert saved_data["feature"].iloc[0] == expected_feature

    (
        train_data,
        val_sparse_data,
        val_data,
        test_sparse_data,
        test_data,
    ) = dataframes
    assert val_sparse_data is not val_data
    assert run_kwargs["train_data"] is train_data
    assert run_kwargs["val_sparse_data"] is val_sparse_data
    assert run_kwargs["val_data"] is val_data
    assert run_kwargs["test_sparse_data"] is test_sparse_data
    assert run_kwargs["test_data"] is test_data
    assert (tmp_path / run_kwargs["results_dir"]).resolve() == results_dir
    assert run_kwargs["y_name"] == "label"
    assert run_kwargs["positive_class"] == "Target species"
