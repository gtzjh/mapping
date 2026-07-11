from __future__ import annotations

import importlib.util
import io
import logging
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAIN_PATH = PROJECT_ROOT / "model0" / "main.py"


def _target_taxa_for_level(
    expected_level: str,
    grouped_taxa: dict[str, tuple[str, ...]],
) -> Callable[[str], dict[str, tuple[str, ...]]]:
    def fake_load_target_taxon(level: str) -> dict[str, tuple[str, ...]]:
        assert level == expected_level
        return grouped_taxa

    return fake_load_target_taxon


def _load_main_module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Load main.py with fake top-level dependencies."""
    train_data = pd.DataFrame(
        {"feature": [1], "_spatial_fold": [0], "label": ["Target species"]},
        index=[10],
    )
    val_data = pd.DataFrame({"feature": [2], "label": ["Target species"]}, index=[20])
    test_data = pd.DataFrame({"feature": [3], "label": ["background"]}, index=[30])
    events: list[tuple[str, object]] = []
    load_calls: list[dict[str, Any]] = []
    clean_calls: list[dict[str, Any]] = []
    run_calls: list[dict[str, Any]] = []
    evaluator_instances: list[Any] = []
    predictors: list[Any] = []
    cleaned_dataset = pd.DataFrame(
        {
            "cleaned": [1, 1, 1],
            "species": ["Target species", "Target species", "Other species"],
            "genus": ["Acer", "Acer", "Other genus"],
        },
        index=[10, 20, 30],
    )

    class FakePredictor:
        def __init__(self, seed: int) -> None:
            self.seed = seed
            self.calibrate_kwargs: dict[str, Any] = {}

        def calibrate_decision_threshold(self, **kwargs: Any) -> float:
            self.calibrate_kwargs = kwargs
            events.append(("calibrate_decision_threshold", self.seed))
            return 0.42 + self.seed / 1000

        def save_space(self) -> None:
            events.append(("save_space", self.seed))

    data_clean_module = types.ModuleType("data_clean")
    data_loader_module = types.ModuleType("data_loader")
    evaluator_module = types.ModuleType("evaluator")
    models_module = types.ModuleType("models")
    taxon_config_module = types.ModuleType("taxon_config")

    def fake_load_dataset(**kwargs: object) -> dict[str, object]:
        load_calls.append(dict(kwargs))
        return {
            "train": train_data,
            "val": val_data,
            "test": {
                "test_full": test_data,
            },
        }

    def fake_data_clean(**kwargs: object) -> pd.DataFrame:
        clean_calls.append(dict(kwargs))
        return cleaned_dataset

    class FakeEvaluator:
        def __init__(self, **kwargs: Any) -> None:
            self.init_kwargs = kwargs
            self.evaluate_kwargs: list[dict[str, Any]] = []
            evaluator_instances.append(self)
            events.append(("evaluator_init", kwargs["predictor"]))

        def evaluate(self, **kwargs: Any) -> dict[str, object]:
            self.evaluate_kwargs.append(kwargs)
            seed = self.init_kwargs["predictor"].seed
            split_name = kwargs["split_name"]
            events.append(("evaluate", (seed, split_name)))
            split_offsets = {
                "train": 0.1,
                "val": 0.2,
                "test_full": 0.3,
                "test_regional": 0.4,
            }
            return {
                "split_name": split_name,
                "sample_count": len(kwargs["data"]),
                "positive_count": 1,
                "average_precision": seed + split_offsets[split_name],
                "precision": seed + split_offsets[split_name] + 0.01,
                "recall": seed + split_offsets[split_name] + 0.02,
                "f1": seed + split_offsets[split_name] + 0.03,
                "pr_baseline": 1.0,
                "prediction_csv_path": kwargs["prediction_csv_path"],
                "pr_curve_path": kwargs["pr_curve_path"],
                "confusion_table_path": kwargs.get("confusion_table_path"),
            }

    def fake_run_autogluon(**kwargs: Any) -> object:
        run_calls.append(dict(kwargs))
        events.append(("run_autogluon", kwargs["positive_class"]))
        predictor = FakePredictor(kwargs["random_state"])
        predictors.append(predictor)
        return predictor

    setattr(data_clean_module, "data_clean", fake_data_clean)
    setattr(data_loader_module, "load_dataset", fake_load_dataset)
    setattr(evaluator_module, "Evaluator", FakeEvaluator)
    setattr(models_module, "run_autogluon", fake_run_autogluon)
    setattr(
        taxon_config_module,
        "load_target_taxon",
        _target_taxa_for_level(
            "species", {"tree": ("Target species", "Second species")}
        ),
    )
    monkeypatch.setitem(sys.modules, "data_clean", data_clean_module)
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
    load_calls.clear()
    setattr(main_module, "_test_clean_calls", clean_calls)
    setattr(main_module, "_test_cleaned_dataset", cleaned_dataset)
    setattr(main_module, "_test_load_calls", load_calls)
    setattr(main_module, "_test_run_calls", run_calls)
    setattr(main_module, "_test_events", events)
    setattr(main_module, "_test_evaluator_instances", evaluator_instances)
    setattr(main_module, "_test_predictors", predictors)
    return main_module


def test_pipeline_trains_calibrates_threshold_evaluates_three_splits_and_cleans_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main_module(monkeypatch)
    setattr(
        main_module,
        "load_target_taxon",
        _target_taxa_for_level("species", {"tree": ("Target species",)}),
    )
    main_module.RANDOM_STATES = (42,)
    dataframes = cast(dict[str, Any], main_module._test_dataframes)
    run_calls = cast(list[dict[str, Any]], main_module._test_run_calls)
    events = cast(list[tuple[str, object]], main_module._test_events)

    main_module.pipeline()

    clean_calls = cast(list[dict[str, Any]], main_module._test_clean_calls)
    cleaned_dataset = cast(pd.DataFrame, main_module._test_cleaned_dataset)
    results_dir = tmp_path / "results" / "tree" / "Target_species" / "seed_42"
    train_data = cast(pd.DataFrame, dataframes["train"])
    val_data = cast(pd.DataFrame, dataframes["val"])
    test_datasets = cast(dict[str, pd.DataFrame], dataframes["test"])
    test_data = test_datasets["test_full"]
    load_calls = cast(list[dict[str, Any]], main_module._test_load_calls)
    assert len(load_calls) == 1
    assert len(run_calls) == 1
    load_kwargs = load_calls[0]
    run_kwargs = run_calls[0]
    assert clean_calls == [
        {
            "dataset_path": main_module.DATASET_PATH,
            "year": main_module.YEAR,
            "continent": main_module.CONTINENT,
            "bounding_box": main_module.BOUNDING_BOX,
            "target_level": main_module.TARGET_LEVEL,
            "target_taxon": ("Target species",),
            "lifeform": "tree",
            "negative_sample_ratio": main_module.NEGATIVE_SAMPLE_RATIO,
            "exclude_target_genus": main_module.EXCLUDE_TARGET_GENUS,
            "record_threshold": main_module.RECORD_THRESHOLD,
        }
    ]
    assert load_kwargs["dataset"] is cleaned_dataset
    assert "dataset_path" not in load_kwargs
    assert "year" not in load_kwargs
    assert "continent" not in load_kwargs
    assert "bounding_box" not in load_kwargs
    assert "negative_sample_ratio" not in load_kwargs
    assert run_kwargs["train_data"] is train_data
    assert "val_data" not in run_kwargs
    assert "test_data" not in run_kwargs
    assert (tmp_path / run_kwargs["results_dir"]).resolve() == results_dir
    assert run_kwargs["y_name"] == "label"
    assert run_kwargs["positive_class"] == "Target species"
    assert load_kwargs["spatial_grid_size"] == main_module.SPATIAL_GRID_SIZE
    assert load_kwargs["spatial_crs"] == main_module.SPATIAL_CRS
    assert load_kwargs["spatial_buffer_distance"] == main_module.SPATIAL_BUFFER_DISTANCE
    assert load_kwargs["validation_size"] == main_module.VALIDATION_SIZE
    assert load_kwargs["train_fold_count"] == main_module.TRAIN_FOLD_COUNT
    assert main_module.TRAIN_GROUP_COL == "_spatial_fold"
    assert load_kwargs["train_group_col"] == main_module.TRAIN_GROUP_COL
    assert "negative_keep_records_per_grid" not in load_kwargs
    assert load_kwargs["random_state"] == 42
    assert run_kwargs["random_state"] == 42
    assert run_kwargs["group"] == main_module.TRAIN_GROUP_COL
    assert run_kwargs["num_bag_folds"] == main_module.TRAIN_FOLD_COUNT

    evaluator = cast(list[Any], main_module._test_evaluator_instances)[0]
    predictor = cast(list[Any], main_module._test_predictors)[0]
    assert evaluator.init_kwargs == {
        "predictor": predictor,
        "positive_class": "Target species",
    }
    assert predictor.calibrate_kwargs == {
        "data": val_data,
        "metric": "f1",
        "subsample_size": None,
        "verbose": False,
    }

    split_calls = evaluator.evaluate_kwargs
    assert [call["split_name"] for call in split_calls] == [
        "train",
        "val",
        "test_full",
    ]
    assert [call["data"] for call in split_calls] == [
        train_data,
        val_data,
        test_data,
    ]
    assert [call["prediction_csv_path"].resolve() for call in split_calls] == [
        results_dir / "train_predictions.csv",
        results_dir / "val_predictions.csv",
        results_dir / "test_full_predictions.csv",
    ]
    assert [call["pr_curve_path"].resolve() for call in split_calls] == [
        results_dir / "train_pr_curve.jpg",
        results_dir / "val_pr_curve.jpg",
        results_dir / "test_full_pr_curve.jpg",
    ]
    train_call, val_call, test_call = split_calls
    assert "actual_species" not in train_call
    assert "confusion_table_path" not in train_call
    assert "actual_species" not in val_call
    assert "confusion_table_path" not in val_call
    assert test_call["actual_species"].equals(
        cleaned_dataset.loc[test_data.index, "species"]
    )
    assert test_call["confusion_table_path"].resolve() == (results_dir / "test_full")
    assert all("confusion_matrix_path" not in call for call in split_calls)
    assert all(
        call["decision_threshold"] == pytest.approx(0.462) for call in split_calls
    )
    assert all("threshold_result" not in call for call in split_calls)
    common_keys = {
        "split_name",
        "data",
        "y_name",
        "decision_threshold",
        "prediction_csv_path",
        "pr_curve_path",
    }
    assert set(train_call) == common_keys
    assert set(val_call) == common_keys
    assert set(test_call) == common_keys | {"actual_species", "confusion_table_path"}

    assert ("calibrate_decision_threshold", 42) in events
    assert events[-2:] == [
        ("evaluate", (42, "test_full")),
        ("save_space", 42),
    ]


def test_pipeline_supplies_actual_species_for_every_test_split(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main_module(monkeypatch)
    setattr(
        main_module,
        "load_target_taxon",
        _target_taxa_for_level("species", {"tree": ("Target species",)}),
    )
    main_module.RANDOM_STATES = (42,)
    dataframes = cast(dict[str, Any], main_module._test_dataframes)
    test_datasets = cast(dict[str, pd.DataFrame], dataframes["test"])
    test_regional = pd.DataFrame(
        {
            "feature": [4, 5],
            "label": ["background", "Target species"],
        },
        index=[40, 10],
    )
    test_datasets["test_regional"] = test_regional
    cleaned_dataset = cast(pd.DataFrame, main_module._test_cleaned_dataset)
    cleaned_dataset.loc[40] = {
        "cleaned": 1,
        "species": "Regional species",
        "genus": "Regional genus",
    }
    setattr(main_module, "load_dataset", lambda **_kwargs: dataframes)

    main_module.pipeline()

    evaluator = cast(list[Any], main_module._test_evaluator_instances)[0]
    split_calls = {call["split_name"]: call for call in evaluator.evaluate_kwargs}
    assert list(split_calls) == ["train", "val", "test_full", "test_regional"]
    for split_name in ("train", "val"):
        assert "actual_species" not in split_calls[split_name]
        assert "confusion_table_path" not in split_calls[split_name]

    results_dir = tmp_path / "results" / "tree" / "Target_species" / "seed_42"
    for split_name, split_data in test_datasets.items():
        test_call = split_calls[split_name]
        assert test_call["actual_species"].equals(
            cleaned_dataset.loc[split_data.index, "species"]
        )
        assert test_call["confusion_table_path"].resolve() == (results_dir / split_name)
        assert "confusion_matrix_path" not in test_call

    test_confusion_paths = {
        split_calls[split_name]["confusion_table_path"].resolve()
        for split_name in test_datasets
    }
    assert test_confusion_paths == {
        results_dir / "test_full",
        results_dir / "test_regional",
    }

    events = cast(list[tuple[str, object]], main_module._test_events)
    assert events[-1] == ("save_space", 42)


def test_pipeline_runs_configured_random_states_and_writes_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main_module(monkeypatch)
    setattr(
        main_module,
        "load_target_taxon",
        _target_taxa_for_level("species", {"tree": ("Target species",)}),
    )
    main_module.RANDOM_STATES = (1, 100)

    main_module.pipeline()

    load_calls = cast(list[dict[str, Any]], main_module._test_load_calls)
    run_calls = cast(list[dict[str, Any]], main_module._test_run_calls)
    taxon_dir = tmp_path / "results" / "tree" / "Target_species"
    assert [call["random_state"] for call in load_calls] == [1, 100]
    assert [call["random_state"] for call in run_calls] == [1, 100]
    assert [call["results_dir"].resolve() for call in run_calls] == [
        taxon_dir / "seed_1",
        taxon_dir / "seed_100",
    ]

    summary = pd.read_csv(taxon_dir / "metrics_summary.csv")
    expected_metric_columns = [
        f"{split}_{metric}_{stat}"
        for split in ("train", "val", "test_full")
        for metric in ("f1", "precision", "recall", "average_precision")
        for stat in ("mean", "std")
    ]
    assert summary.columns.tolist() == [
        "taxon",
        "n_success",
        "n_failed",
        "failed_seeds",
        *expected_metric_columns,
    ]
    row = summary.iloc[0]
    assert row["taxon"] == "Target species"
    assert row["n_success"] == 2
    assert row["n_failed"] == 0
    assert pd.isna(row["failed_seeds"])
    assert row["train_f1_mean"] == pytest.approx((1.13 + 100.13) / 2)
    assert row["val_f1_mean"] == pytest.approx((1.23 + 100.23) / 2)
    assert row["test_full_f1_mean"] == pytest.approx((1.33 + 100.33) / 2)
    assert row["test_full_f1_std"] == pytest.approx(pd.Series([1.33, 100.33]).std())
    assert row["test_full_precision_mean"] == pytest.approx((1.31 + 100.31) / 2)
    assert row["test_full_recall_mean"] == pytest.approx((1.32 + 100.32) / 2)
    assert row["test_full_average_precision_mean"] == pytest.approx((1.3 + 100.3) / 2)


def test_pipeline_skips_empty_evaluation_splits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main_module(monkeypatch)
    setattr(
        main_module,
        "load_target_taxon",
        _target_taxa_for_level("species", {"tree": ("Target species",)}),
    )
    main_module.RANDOM_STATES = (42,)
    dataframes = cast(dict[str, object], main_module._test_dataframes)
    test_datasets = cast(dict[str, pd.DataFrame], dataframes["test"])
    test_datasets["test_full"] = test_datasets["test_full"].iloc[0:0].copy()
    setattr(main_module, "load_dataset", lambda **_kwargs: dataframes)

    main_module.pipeline()

    evaluator = cast(list[Any], main_module._test_evaluator_instances)[0]
    assert [call["split_name"] for call in evaluator.evaluate_kwargs] == [
        "train",
        "val",
    ]


def test_pipeline_does_not_skip_empty_train_or_validation_splits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main_module(monkeypatch)
    setattr(
        main_module,
        "load_target_taxon",
        _target_taxa_for_level("species", {"tree": ("Target species",)}),
    )
    main_module.RANDOM_STATES = (42,)
    dataframes = cast(dict[str, object], main_module._test_dataframes)
    dataframes["val"] = cast(pd.DataFrame, dataframes["val"]).iloc[0:0].copy()
    setattr(main_module, "load_dataset", lambda **_kwargs: dataframes)

    class RejectEmptyEvaluator:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def evaluate(self, **kwargs: Any) -> dict[str, float]:
            if kwargs["data"].empty:
                raise ValueError(f"empty split: {kwargs['split_name']}")
            return {
                "f1": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "average_precision": 0.0,
            }

    setattr(main_module, "Evaluator", RejectEmptyEvaluator)

    main_module.pipeline()

    summary = pd.read_csv(
        tmp_path / "results" / "tree" / "Target_species" / "metrics_summary.csv"
    )
    row = summary.iloc[0]
    assert row["n_success"] == 0
    assert row["n_failed"] == 1


def test_write_metrics_summary_discovers_splits_in_metric_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main_module(monkeypatch)
    output_path = tmp_path / "metrics_summary.csv"

    main_module.write_metrics_summary(
        taxon="Target species",
        seed_metrics=[
            {
                "seed": 1,
                "split": "train",
                "f1": 0.1,
                "precision": 0.2,
                "recall": 0.3,
                "average_precision": 0.4,
            },
            {
                "seed": 1,
                "split": "external_test",
                "f1": 0.5,
                "precision": 0.6,
                "recall": 0.7,
                "average_precision": 0.8,
            },
        ],
        failed_seeds=(),
        output_path=output_path,
    )

    summary = pd.read_csv(output_path)
    expected_metric_columns = [
        f"{split}_{metric}_{stat}"
        for split in ("train", "external_test")
        for metric in ("f1", "precision", "recall", "average_precision")
        for stat in ("mean", "std")
    ]
    assert summary.columns.tolist() == [
        "taxon",
        "n_success",
        "n_failed",
        "failed_seeds",
        *expected_metric_columns,
    ]
    row = summary.iloc[0]
    assert row["external_test_f1_mean"] == pytest.approx(0.5)
    assert row["external_test_average_precision_mean"] == pytest.approx(0.8)


def test_pipeline_cleans_once_and_reuses_dataframe_for_all_taxa_and_seeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main_module(monkeypatch)
    main_module.RANDOM_STATES = (1, 2)

    main_module.pipeline()

    clean_calls = cast(list[dict[str, Any]], main_module._test_clean_calls)
    cleaned_dataset = cast(pd.DataFrame, main_module._test_cleaned_dataset)
    load_calls = cast(list[dict[str, Any]], main_module._test_load_calls)

    assert len(clean_calls) == 1
    assert "random_state" not in clean_calls[0]
    assert clean_calls[0]["lifeform"] == "tree"
    assert clean_calls[0]["target_taxon"] == ("Target species", "Second species")
    assert [call["target_taxon"] for call in load_calls] == [
        "Target species",
        "Target species",
        "Second species",
        "Second species",
    ]
    assert [call["random_state"] for call in load_calls] == [1, 2, 1, 2]
    assert all(call["dataset"] is cleaned_dataset for call in load_calls)


def test_pipeline_groups_genus_by_lifeform_and_reuses_dataframe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main_module(monkeypatch)
    main_module.TARGET_LEVEL = "genus"
    main_module.RANDOM_STATES = (1, 2)
    setattr(
        main_module,
        "load_target_taxon",
        _target_taxa_for_level("genus", {"tree": ("Acer", "Quercus")}),
    )

    main_module.pipeline()

    clean_calls = cast(list[dict[str, Any]], main_module._test_clean_calls)
    cleaned_dataset = cast(pd.DataFrame, main_module._test_cleaned_dataset)
    load_calls = cast(list[dict[str, Any]], main_module._test_load_calls)
    evaluators = cast(list[Any], main_module._test_evaluator_instances)
    events = cast(list[tuple[str, object]], main_module._test_events)

    assert len(clean_calls) == 1
    assert clean_calls[0]["target_level"] == "genus"
    assert clean_calls[0]["lifeform"] == "tree"
    assert clean_calls[0]["target_taxon"] == ("Acer", "Quercus")
    assert [call["target_level"] for call in load_calls] == [
        "genus",
        "genus",
        "genus",
        "genus",
    ]
    assert [call["target_taxon"] for call in load_calls] == [
        "Acer",
        "Acer",
        "Quercus",
        "Quercus",
    ]
    assert [call["random_state"] for call in load_calls] == [1, 2, 1, 2]
    assert all(call["dataset"] is cleaned_dataset for call in load_calls)
    assert [
        [call["split_name"] for call in evaluator.evaluate_kwargs]
        for evaluator in evaluators
    ] == [["train", "val", "test_full"]] * 4
    test_data = cast(
        pd.DataFrame,
        cast(dict[str, Any], main_module._test_dataframes)["test"]["test_full"],
    )
    expected_species = cleaned_dataset.loc[test_data.index, "species"]
    for evaluator in evaluators:
        test_call = next(
            call
            for call in evaluator.evaluate_kwargs
            if call["split_name"] == "test_full"
        )
        assert test_call["actual_species"].equals(expected_species)
    assert [event for event in events if event[0] == "save_space"] == [
        ("save_space", 1),
        ("save_space", 2),
        ("save_space", 1),
        ("save_space", 2),
    ]
    for taxon in ("Acer", "Quercus"):
        summary = pd.read_csv(
            tmp_path / "results" / "tree" / taxon / "metrics_summary.csv"
        )
        assert summary.loc[0, "n_success"] == 2
        assert summary.loc[0, "n_failed"] == 0


def test_pipeline_records_failed_seed_and_continues(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main_module(monkeypatch)
    setattr(
        main_module,
        "load_target_taxon",
        _target_taxa_for_level("species", {"tree": ("Target species",)}),
    )
    main_module.RANDOM_STATES = (1, 2)
    original_run_autogluon = main_module.run_autogluon

    def fake_run_autogluon(**kwargs: Any) -> object:
        if kwargs["random_state"] == 1:
            raise RuntimeError("training failed")
        return original_run_autogluon(**kwargs)

    setattr(main_module, "run_autogluon", fake_run_autogluon)
    log_stream = io.StringIO()
    log_handler = logging.StreamHandler(log_stream)
    log_handler.setLevel(logging.ERROR)
    main_module.logger.addHandler(log_handler)

    try:
        main_module.pipeline()
    finally:
        main_module.logger.removeHandler(log_handler)

    summary = pd.read_csv(
        tmp_path / "results" / "tree" / "Target_species" / "metrics_summary.csv"
    )
    row = summary.iloc[0]
    assert row["n_success"] == 1
    assert row["n_failed"] == 1
    assert str(row["failed_seeds"]) == "1"
    assert row["test_full_f1_mean"] == pytest.approx(2.33)
    assert pd.isna(row["test_full_f1_std"])
    log_text = log_stream.getvalue()
    assert "Pipeline failed for species: Target species, seed 1" in log_text
    assert "RuntimeError: training failed" in log_text


def test_pipeline_propagates_cleanup_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main_module(monkeypatch)
    setattr(
        main_module,
        "load_target_taxon",
        _target_taxa_for_level("species", {"tree": ("Target species",)}),
    )
    main_module.RANDOM_STATES = (42,)
    original_run_autogluon = main_module.run_autogluon

    def fake_run_autogluon(**kwargs: Any) -> object:
        predictor = original_run_autogluon(**kwargs)

        def fake_save_space() -> None:
            raise RuntimeError("cleanup failed")

        predictor.save_space = fake_save_space
        return predictor

    setattr(main_module, "run_autogluon", fake_run_autogluon)

    with pytest.raises(RuntimeError, match="cleanup failed"):
        main_module.pipeline()

    assert not (
        tmp_path / "results" / "tree" / "Target_species" / "metrics_summary.csv"
    ).exists()


def test_pipeline_writes_empty_summary_when_all_seeds_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main_module(monkeypatch)
    setattr(
        main_module,
        "load_target_taxon",
        _target_taxa_for_level("species", {"tree": ("Target species",)}),
    )
    main_module.RANDOM_STATES = (1, 2)

    def fake_run_autogluon(**_kwargs: Any) -> object:
        raise RuntimeError("training failed")

    setattr(main_module, "run_autogluon", fake_run_autogluon)

    main_module.pipeline()

    summary = pd.read_csv(
        tmp_path / "results" / "tree" / "Target_species" / "metrics_summary.csv"
    )
    row = summary.iloc[0]
    assert row["n_success"] == 0
    assert row["n_failed"] == 2
    assert row["failed_seeds"] == "1,2"
    assert summary.columns.tolist() == [
        "taxon",
        "n_success",
        "n_failed",
        "failed_seeds",
    ]


def test_pipeline_continues_to_next_taxon_when_autogluon_training_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main_module(monkeypatch)
    main_module.RANDOM_STATES = (42,)
    events = cast(list[tuple[str, object]], main_module._test_events)
    original_run_autogluon = main_module.run_autogluon

    def fake_run_autogluon(**kwargs: Any) -> object:
        positive_class = kwargs["positive_class"]
        events.append(("run_autogluon", positive_class))
        if positive_class == "Failing species":
            raise RuntimeError("training failed")
        return original_run_autogluon(**kwargs)

    setattr(
        main_module,
        "load_target_taxon",
        _target_taxa_for_level(
            "species", {"tree": ("Failing species", "Recovered species")}
        ),
    )
    setattr(main_module, "run_autogluon", fake_run_autogluon)

    main_module.pipeline()

    assert ("run_autogluon", "Failing species") in events
    assert ("run_autogluon", "Recovered species") in events
    assert ("save_space", 42) in events


def test_main_catches_pipeline_exception_and_still_runs_keepalive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main_module(monkeypatch)
    keepalive_calls: list[dict[str, object]] = []

    def fake_pipeline() -> None:
        raise RuntimeError("main failed")

    def fake_run(*args: object, **kwargs: object) -> object:
        keepalive_calls.append({"args": args, "kwargs": kwargs})
        return object()

    setattr(main_module, "pipeline", fake_pipeline)
    setattr(main_module.subprocess, "run", fake_run)

    main_module.main()

    assert keepalive_calls == [
        {
            "args": (["bash", "./run.sh", "80"],),
            "kwargs": {"check": True, "cwd": PROJECT_ROOT},
        }
    ]
