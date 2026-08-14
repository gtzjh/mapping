from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAIN_PATH = PROJECT_ROOT / "model0" / "main_binary.py"


def _load_main_module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    clean_calls: list[dict[str, object]] = []
    load_calls: list[dict[str, Any]] = []
    run_calls: list[dict[str, Any]] = []
    calibration_calls: list[dict[str, Any]] = []
    evaluate_calls: list[dict[str, Any]] = []

    cleaned_data = pd.DataFrame(
        {
            "year": [2023, 2024] * 100,
            "genus": ["Target genus"] * 200,
        }
    )
    train_data = pd.DataFrame(
        {
            "feature": [1, 2, 3],
            "_spatial_fold": [0, 1, 0],
            "label": ["Target genus", "background", "Target genus"],
        }
    )
    validation_data = pd.DataFrame(
        {"feature": [4, 5], "label": ["Target genus", "background"]}
    )
    test_data = pd.DataFrame(
        {"feature": [6, 7], "label": ["background", "Target genus"]}
    )

    class FakeCleaner:
        def __init__(self, **kwargs: object) -> None:
            assert kwargs == {"target_level": "genus"}

        def clean(self, **kwargs: object) -> pd.DataFrame:
            clean_calls.append(dict(kwargs))
            return cleaned_data

    def fake_load_dataset(**kwargs: Any) -> dict[str, pd.DataFrame]:
        load_calls.append(dict(kwargs))
        return {
            "train": train_data,
            "val": validation_data,
            "test": test_data,
        }

    class FakePredictor:
        def __init__(self) -> None:
            self.decision_thresholds: list[float] = []
            self.save_calls = 0
            self.save_space_calls = 0

        def calibrate_decision_threshold(self, **kwargs: Any) -> float:
            calibration_calls.append(dict(kwargs))
            return 0.65

        def set_decision_threshold(self, threshold: float) -> None:
            self.decision_thresholds.append(threshold)

        def save(self) -> None:
            self.save_calls += 1

        def save_space(self) -> None:
            self.save_space_calls += 1

    predictor = FakePredictor()

    def fake_run_autogluon(
        predictor_kwargs: dict[str, Any],
        fit_kwargs: dict[str, Any],
        mode: str,
        random_state: int,
        prue: bool = False,
    ) -> FakePredictor:
        run_calls.append(
            {
                "predictor_kwargs": predictor_kwargs,
                "fit_kwargs": fit_kwargs,
                "mode": mode,
                "random_state": random_state,
                "prue": prue,
            }
        )
        return predictor

    class FakeEvaluator:
        def __init__(self, **kwargs: object) -> None:
            assert kwargs == {
                "predictor": predictor,
                "positive_class": "Target genus",
            }

        def evaluate(self, **kwargs: Any) -> dict[str, object]:
            evaluate_calls.append(dict(kwargs))
            return {"f1": 0.5, "split_name": kwargs["split_name"]}

    def fake_load_target_taxon(level: str) -> dict[str, tuple[str, ...]]:
        assert level == "genus"
        return {"tree": ("Target genus",), "shrub": (), "herb": ()}

    data_clean_module = types.ModuleType("data_clean")
    data_loader_module = types.ModuleType("data_loader")
    evaluator_module = types.ModuleType("evaluator")
    models_module = types.ModuleType("models")
    taxon_config_module = types.ModuleType("taxon_config")
    setattr(data_clean_module, "Cleaner", FakeCleaner)
    setattr(data_loader_module, "load_dataset", fake_load_dataset)
    setattr(evaluator_module, "Evaluator", FakeEvaluator)
    setattr(models_module, "run_autogluon", fake_run_autogluon)
    setattr(taxon_config_module, "load_target_taxon", fake_load_target_taxon)
    monkeypatch.setitem(sys.modules, "data_clean", data_clean_module)
    monkeypatch.setitem(sys.modules, "data_loader", data_loader_module)
    monkeypatch.setitem(sys.modules, "evaluator", evaluator_module)
    monkeypatch.setitem(sys.modules, "models", models_module)
    monkeypatch.setitem(sys.modules, "taxon_config", taxon_config_module)

    spec = importlib.util.spec_from_file_location(
        "model0_main_binary_under_test", MAIN_PATH
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    setattr(module, "_test_clean_calls", clean_calls)
    setattr(module, "_test_load_calls", load_calls)
    setattr(module, "_test_run_calls", run_calls)
    setattr(module, "_test_calibration_calls", calibration_calls)
    setattr(module, "_test_evaluate_calls", evaluate_calls)
    setattr(module, "_test_predictor", predictor)
    setattr(module, "_test_cleaned_data", cleaned_data)
    setattr(module, "_test_validation_data", validation_data)
    return module


def test_pipeline_runs_binary_model_and_persists_calibrated_threshold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)

    module.pipeline()

    clean_calls = cast(list[dict[str, Any]], module._test_clean_calls)
    load_calls = cast(list[dict[str, Any]], module._test_load_calls)
    run_calls = cast(list[dict[str, Any]], module._test_run_calls)
    calibration_calls = cast(list[dict[str, Any]], module._test_calibration_calls)
    evaluate_calls = cast(list[dict[str, Any]], module._test_evaluate_calls)
    predictor = cast(Any, module._test_predictor)
    cleaned_data = cast(pd.DataFrame, module._test_cleaned_data)
    validation_data = cast(pd.DataFrame, module._test_validation_data)

    assert len(clean_calls) == 1
    assert clean_calls[0]["lifeform"] == "tree"
    assert len(load_calls) == 1
    assert load_calls[0]["dataset"] is cleaned_data
    assert load_calls[0]["target_taxon"] == "Target genus"
    assert load_calls[0]["random_state"] == 42

    assert len(run_calls) == 1
    run_call = run_calls[0]
    assert run_call["mode"] == module.MODE
    assert run_call["random_state"] == 42
    assert run_call["prue"] is True
    assert run_call["predictor_kwargs"]["positive_class"] == "Target genus"
    assert run_call["predictor_kwargs"]["groups"] == "_spatial_fold"
    assert all(
        run_call["fit_kwargs"][key] == value
        for key, value in module.MODE_TRAINING_CONFIG.items()
    )

    assert calibration_calls == [
        {
            "data": validation_data,
            "metric": "f1",
            "subsample_size": None,
            "verbose": False,
        }
    ]
    assert predictor.decision_thresholds == [0.65]
    assert predictor.save_calls == 1
    assert predictor.save_space_calls == 1
    assert [call["split_name"] for call in evaluate_calls] == [
        "train",
        "val",
        "test",
    ]
    assert all(
        call["year_values"].index.equals(call["data"].index) for call in evaluate_calls
    )
    assert [call["year_values"].tolist() for call in evaluate_calls] == [
        [2023, 2024, 2023],
        [2023, 2024],
        [2023, 2024],
    ]
