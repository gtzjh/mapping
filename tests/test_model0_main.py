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
    val_data = pd.DataFrame({"feature": [2], "label": ["Target species"]})
    test_inaturalist_data = pd.DataFrame({"feature": [3], "label": ["background"]})
    test_non_inaturalist_data = pd.DataFrame({"feature": [4], "label": ["background"]})
    events: list[tuple[str, object]] = []
    load_kwargs: dict[str, Any] = {}
    run_kwargs: dict[str, Any] = {}
    evaluator_instances: list[Any] = []

    class FakePredictor:
        def __init__(self) -> None:
            self.calibrate_kwargs: dict[str, Any] = {}

        def calibrate_decision_threshold(self, **kwargs: Any) -> float:
            self.calibrate_kwargs = kwargs
            events.append(("calibrate_decision_threshold", kwargs["data"]))
            return 0.42

        def save_space(self) -> None:
            events.append(("save_space", self))

    predictor = FakePredictor()

    data_loader_module = types.ModuleType("data_loader")
    evaluator_module = types.ModuleType("evaluator")
    models_module = types.ModuleType("models")
    taxon_config_module = types.ModuleType("taxon_config")

    def fake_load_dataset(**kwargs: object) -> tuple[pd.DataFrame, ...]:
        load_kwargs.update(kwargs)
        return (
            train_data,
            val_data,
            test_inaturalist_data,
            test_non_inaturalist_data,
        )

    class FakeEvaluator:
        def __init__(self, **kwargs: Any) -> None:
            self.init_kwargs = kwargs
            self.evaluate_split_kwargs: list[dict[str, Any]] = []
            evaluator_instances.append(self)
            events.append(("evaluator_init", kwargs["predictor"]))

        def evaluate_split(self, **kwargs: Any) -> object:
            self.evaluate_split_kwargs.append(kwargs)
            events.append(("evaluate_split", kwargs["split_name"]))
            return object()

    def fake_run_autogluon(**kwargs: Any) -> object:
        run_kwargs.update(kwargs)
        events.append(("run_autogluon", kwargs["positive_class"]))
        return predictor

    setattr(data_loader_module, "load_dataset", fake_load_dataset)
    setattr(evaluator_module, "Evaluator", FakeEvaluator)
    setattr(models_module, "run_autogluon", fake_run_autogluon)
    setattr(
        taxon_config_module, "load_target_taxon", lambda _level: ("Target species",)
    )
    monkeypatch.setitem(sys.modules, "data_loader", data_loader_module)
    monkeypatch.setitem(sys.modules, "evaluator", evaluator_module)
    monkeypatch.setitem(sys.modules, "models", models_module)
    monkeypatch.setitem(sys.modules, "taxon_config", taxon_config_module)

    spec = importlib.util.spec_from_file_location("model0_main_under_test", MAIN_PATH)
    assert spec is not None
    assert spec.loader is not None
    main_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main_module)

    setattr(main_module, "_test_dataframes", fake_load_dataset())
    setattr(main_module, "_test_load_kwargs", load_kwargs)
    setattr(main_module, "_test_run_kwargs", run_kwargs)
    setattr(main_module, "_test_events", events)
    setattr(main_module, "_test_evaluator_instances", evaluator_instances)
    setattr(main_module, "_test_predictor", predictor)
    return main_module


def test_main_trains_calibrates_threshold_evaluates_four_splits_and_cleans_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main_module(monkeypatch)
    dataframes = cast(tuple[pd.DataFrame, ...], main_module._test_dataframes)
    run_kwargs = cast(dict[str, Any], main_module._test_run_kwargs)
    events = cast(list[tuple[str, object]], main_module._test_events)

    main_module.main()

    results_dir = tmp_path / "Results" / "Target_species"
    (
        train_data,
        val_data,
        test_inaturalist_data,
        test_non_inaturalist_data,
    ) = dataframes
    load_kwargs = cast(dict[str, Any], main_module._test_load_kwargs)
    assert run_kwargs["train_data"] is train_data
    assert run_kwargs["val_data"] is val_data
    assert "test_inaturalist_data" not in run_kwargs
    assert "test_non_inaturalist_data" not in run_kwargs
    assert (tmp_path / run_kwargs["results_dir"]).resolve() == results_dir
    assert run_kwargs["y_name"] == "label"
    assert run_kwargs["positive_class"] == "Target species"
    assert load_kwargs["random_state"] == main_module.RANDOM_STATE
    assert run_kwargs["random_state"] == main_module.RANDOM_STATE

    evaluator = cast(list[Any], main_module._test_evaluator_instances)[0]
    assert evaluator.init_kwargs == {
        "predictor": main_module._test_predictor,
        "positive_class": "Target species",
    }
    predictor = cast(Any, main_module._test_predictor)
    assert predictor.calibrate_kwargs == {
        "data": val_data,
        "metric": "f1",
        "subsample_size": None,
        "verbose": False,
    }

    split_calls = evaluator.evaluate_split_kwargs
    assert [call["split_name"] for call in split_calls] == [
        "Train",
        "Validation",
        "Test iNaturalist",
        "Test non-iNaturalist",
    ]
    assert [call["data"] for call in split_calls] == [
        train_data,
        val_data,
        test_inaturalist_data,
        test_non_inaturalist_data,
    ]
    assert [call["prediction_csv_path"].resolve() for call in split_calls] == [
        results_dir / "train_predictions.csv",
        results_dir / "validation_predictions.csv",
        results_dir / "test_inaturalist_predictions.csv",
        results_dir / "test_non_inaturalist_predictions.csv",
    ]
    assert [call["pr_curve_path"].resolve() for call in split_calls] == [
        results_dir / "train_pr_curve.jpg",
        results_dir / "validation_pr_curve.jpg",
        results_dir / "test_inaturalist_pr_curve.jpg",
        results_dir / "test_non_inaturalist_pr_curve.jpg",
    ]
    assert [call["confusion_matrix_path"].resolve() for call in split_calls] == [
        results_dir / "train_confusion_matrix.jpg",
        results_dir / "validation_confusion_matrix.jpg",
        results_dir / "test_inaturalist_confusion_matrix.jpg",
        results_dir / "test_non_inaturalist_confusion_matrix.jpg",
    ]
    assert all(call["decision_threshold"] == 0.42 for call in split_calls)
    assert all("threshold_result" not in call for call in split_calls)
    assert all(call["precision_at_k_values"] == (1, 3, 5, 10) for call in split_calls)

    assert ("calibrate_decision_threshold", val_data) in events
    assert events[-2:] == [
        ("evaluate_split", "Test non-iNaturalist"),
        ("save_space", main_module._test_predictor),
    ]
