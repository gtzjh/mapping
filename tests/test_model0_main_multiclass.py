from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAIN_PATH = PROJECT_ROOT / "model0" / "main_multiclass.py"


def _load_main_module(
    monkeypatch: pytest.MonkeyPatch,
    *,
    failing_load: tuple[str, int] | None = None,
    failing_cleanup: tuple[str, int] | None = None,
) -> types.ModuleType:
    cleaner_init_calls: list[dict[str, object]] = []
    clean_calls: list[tuple[int, dict[str, object]]] = []
    load_calls: list[dict[str, Any]] = []
    run_calls: list[dict[str, Any]] = []
    evaluate_calls: list[dict[str, Any]] = []
    predictors: list[FakePredictor] = []

    cleaned_frames = (
        pd.DataFrame({"species": ["Beech", "Beech", "Oak", "Oak", "Oak"]}),
        pd.DataFrame({"species": ["Grass", "Grass", "Heather", "Heather"]}),
    )

    class FakeCleaner:
        def __init__(self, **kwargs: object) -> None:
            self.instance_number = len(cleaner_init_calls)
            cleaner_init_calls.append(dict(kwargs))

        def clean(self, **kwargs: object) -> pd.DataFrame:
            clean_calls.append((self.instance_number, dict(kwargs)))
            return cleaned_frames[self.instance_number]

        def sparse(self, **_kwargs: object) -> pd.DataFrame:
            raise AssertionError("Cleaner.sparse must not be called")

    def fake_load_multiclass_dataset(**kwargs: Any) -> dict[str, object]:
        load_calls.append(dict(kwargs))
        input_data = cast(pd.DataFrame, kwargs["dataset"])
        group_name = "tree" if input_data is cleaned_frames[0] else "shrub_herb"
        seed = cast(int, kwargs["random_state"])
        if failing_load == (group_name, seed):
            raise RuntimeError("planned split failure")

        labels = input_data["species"].drop_duplicates().tolist()
        train = pd.DataFrame(
            {
                "feature": [1, 2, 3],
                "label": [labels[0], labels[0], labels[1]],
                "_spatial_fold": [0, 1, 0],
            }
        )
        val = pd.DataFrame({"feature": [4, 5], "label": labels})
        test = pd.DataFrame({"feature": [6, 7], "label": labels})
        return {"train": train, "val": val, "test": {"test_full": test}}

    class FakePredictor:
        def __init__(self, *, group_name: str, seed: int) -> None:
            self.group_name = group_name
            self.seed = seed
            self.save_space_calls = 0

        def calibrate_decision_threshold(self, **_kwargs: object) -> float:
            raise AssertionError("threshold calibration must not be called")

        def save_space(self) -> None:
            self.save_space_calls += 1
            if failing_cleanup == (self.group_name, self.seed):
                raise RuntimeError("planned cleanup failure")

    def fake_run_autogluon(**kwargs: Any) -> FakePredictor:
        run_calls.append(dict(kwargs))
        results_dir = cast(Path, kwargs["results_dir"])
        predictor = FakePredictor(
            group_name=results_dir.parent.name,
            seed=cast(int, kwargs["random_state"]),
        )
        predictors.append(predictor)
        return predictor

    class FakeMulticlassEvaluator:
        def __init__(self, *, predictor: FakePredictor) -> None:
            assert predictor in predictors

        def evaluate(self, **kwargs: Any) -> dict[str, object]:
            evaluate_calls.append(dict(kwargs))
            for path_key in (
                "prediction_csv_path",
                "per_class_csv_path",
                "confusion_matrix_csv_path",
                "top_confusion_pairs_csv_path",
            ):
                cast(Path, kwargs[path_key]).touch()
            split_name = cast(str, kwargs["split_name"])
            data = cast(pd.DataFrame, kwargs["data"])
            return {
                "split_name": split_name,
                "sample_count": len(data),
                "class_count": data["label"].nunique(),
                "accuracy": 0.75,
                "balanced_accuracy": 0.70,
                "macro_f1": 0.65,
                "weighted_f1": 0.72,
                "macro_precision": 0.66,
                "macro_recall": 0.64,
                "log_loss": 0.45,
                "top_3_accuracy": 1.0,
                "top_5_accuracy": 1.0,
                "prediction_csv_path": kwargs["prediction_csv_path"],
                "per_class_csv_path": kwargs["per_class_csv_path"],
                "confusion_matrix_csv_path": kwargs["confusion_matrix_csv_path"],
                "top_confusion_pairs_csv_path": kwargs["top_confusion_pairs_csv_path"],
            }

    data_clean_module = types.ModuleType("data_clean")
    data_loader_module = types.ModuleType("data_loader")
    evaluator_module = types.ModuleType("multiclass_evaluator")
    models_module = types.ModuleType("models")
    setattr(data_clean_module, "Cleaner", FakeCleaner)
    setattr(data_loader_module, "load_multiclass_dataset", fake_load_multiclass_dataset)
    setattr(evaluator_module, "MulticlassEvaluator", FakeMulticlassEvaluator)
    setattr(models_module, "run_autogluon", fake_run_autogluon)
    monkeypatch.setitem(sys.modules, "data_clean", data_clean_module)
    monkeypatch.setitem(sys.modules, "data_loader", data_loader_module)
    monkeypatch.setitem(sys.modules, "multiclass_evaluator", evaluator_module)
    monkeypatch.setitem(sys.modules, "models", models_module)

    spec = importlib.util.spec_from_file_location(
        "model0_main_multiclass_under_test", MAIN_PATH
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    setattr(module, "_test_cleaner_init_calls", cleaner_init_calls)
    setattr(module, "_test_clean_calls", clean_calls)
    setattr(module, "_test_load_calls", load_calls)
    setattr(module, "_test_run_calls", run_calls)
    setattr(module, "_test_evaluate_calls", evaluate_calls)
    setattr(module, "_test_predictors", predictors)
    return module


def test_pipeline_runs_one_multiclass_model_per_group_and_seed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    module.RANDOM_STATES = (1, 2)

    module.pipeline()

    clean_calls = cast(list[tuple[int, dict[str, object]]], module._test_clean_calls)
    load_calls = cast(list[dict[str, Any]], module._test_load_calls)
    run_calls = cast(list[dict[str, Any]], module._test_run_calls)
    evaluate_calls = cast(list[dict[str, Any]], module._test_evaluate_calls)
    predictors = cast(list[Any], module._test_predictors)

    assert module.TARGET_LEVEL == "species"
    assert module.MINIMUM_CLASS_RECORDS == 200
    assert module.MINIMUM_CLASS_GRIDS == 10
    assert [call[1]["lifeform"] for call in clean_calls] == [
        "tree",
        ("shrub", "herb"),
    ]
    assert all(call[1]["minimum_records"] == 200 for call in clean_calls)
    assert len(load_calls) == 4
    assert [call["random_state"] for call in load_calls] == [1, 2, 1, 2]
    assert all(call["minimum_class_grid_count"] == 10 for call in load_calls)
    assert len(run_calls) == 4
    assert all(call["problem_type"] == "multiclass" for call in run_calls)
    assert all(call["eval_metric"] == "f1_macro" for call in run_calls)
    assert all(call["positive_class"] is None for call in run_calls)
    assert all(call["group"] == "_spatial_fold" for call in run_calls)
    assert all(predictor.save_space_calls == 1 for predictor in predictors)
    assert len(evaluate_calls) == 12
    assert {call["split_name"] for call in evaluate_calls} == {
        "train",
        "val",
        "test_full",
    }

    for group_name in ("tree", "shrub_herb"):
        group_dir = tmp_path / "results_multiclass" / "species" / group_name
        summary = pd.read_csv(group_dir / "metrics_summary.csv")
        assert summary.loc[0, "group"] == group_name
        assert summary.loc[0, "n_success"] == 2
        assert summary.loc[0, "n_failed"] == 0
        assert "train_accuracy_mean" in summary.columns
        for seed in (1, 2):
            seed_dir = group_dir / f"seed_{seed}"
            metrics = pd.read_csv(seed_dir / "metrics.csv")
            assert metrics["seed"].tolist() == [seed, seed, seed]
            assert metrics["split_name"].tolist() == ["train", "val", "test_full"]
            assert "prediction_csv_path" not in metrics.columns
            distribution = pd.read_csv(seed_dir / "class_distribution.csv")
            assert distribution.columns.tolist() == [
                "class_label",
                "input_count",
                "train_count",
                "val_count",
                "test_full_count",
                "train_fold_count",
            ]
            assert distribution["class_label"].tolist() == sorted(
                distribution["class_label"].tolist()
            )
            assert distribution["train_fold_count"].tolist() == [2, 1]


def test_pipeline_has_no_binary_taxon_or_threshold_workflow() -> None:
    source = MAIN_PATH.read_text(encoding="utf-8")

    assert "target_taxon.yaml" not in source
    assert "load_target_taxon" not in source
    assert ".sparse(" not in source
    assert "calibrate_decision_threshold" not in source
    assert "decision_threshold" not in source
    assert "background" not in source


def test_pipeline_rejects_duplicate_random_states_before_cleaning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    module.RANDOM_STATES = (1, 2, 1)

    with pytest.raises(ValueError, match="must not contain duplicate seeds"):
        module.pipeline()

    cleaner_init_calls = cast(list[dict[str, object]], module._test_cleaner_init_calls)
    assert cleaner_init_calls == []


def test_pipeline_isolates_seed_failure_and_keeps_groups_separate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch, failing_load=("tree", 2))
    module.RANDOM_STATES = (1, 2)

    module.pipeline()

    run_calls = cast(list[dict[str, Any]], module._test_run_calls)
    assert len(run_calls) == 3

    result_root = tmp_path / "results_multiclass" / "species"
    tree_summary = pd.read_csv(result_root / "tree" / "metrics_summary.csv")
    shrub_summary = pd.read_csv(result_root / "shrub_herb" / "metrics_summary.csv")
    assert tree_summary.loc[0, "n_success"] == 1
    assert tree_summary.loc[0, "n_failed"] == 1
    assert tree_summary.loc[0, "failed_seeds"] == 2
    assert shrub_summary.loc[0, "n_success"] == 2
    assert shrub_summary.loc[0, "n_failed"] == 0
    assert not (result_root / "tree" / "seed_2" / "metrics.csv").exists()
    assert (result_root / "shrub_herb" / "seed_2" / "metrics.csv").exists()


def test_pipeline_rejects_existing_seed_directory_and_continues(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    module.RANDOM_STATES = (1, 2, 3)
    existing_seed_dir = tmp_path / "results_multiclass" / "species" / "tree" / "seed_2"
    existing_seed_dir.mkdir(parents=True)
    sentinel_path = existing_seed_dir / "existing.txt"
    sentinel_path.write_text("preserve", encoding="utf-8")

    module.pipeline()

    load_calls = cast(list[dict[str, Any]], module._test_load_calls)
    assert [call["random_state"] for call in load_calls] == [1, 3, 1, 2, 3]
    result_root = tmp_path / "results_multiclass" / "species"
    tree_summary = pd.read_csv(result_root / "tree" / "metrics_summary.csv")
    shrub_summary = pd.read_csv(result_root / "shrub_herb" / "metrics_summary.csv")
    assert tree_summary.loc[0, "n_success"] == 2
    assert tree_summary.loc[0, "n_failed"] == 1
    assert tree_summary.loc[0, "failed_seeds"] == 2
    assert shrub_summary.loc[0, "n_success"] == 3
    assert sentinel_path.read_text(encoding="utf-8") == "preserve"
    assert not (existing_seed_dir / "metrics.csv").exists()
    assert (result_root / "tree" / "seed_3" / "metrics.csv").exists()


def test_pipeline_isolates_seed_directory_setup_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    module.RANDOM_STATES = (1, 2, 3)
    failed_seed_dir = Path("results_multiclass/species/tree/seed_2")
    original_mkdir = Path.mkdir

    def fail_one_seed_mkdir(
        path: Path,
        mode: int = 0o777,
        parents: bool = False,
        exist_ok: bool = False,
    ) -> None:
        if path == failed_seed_dir:
            raise OSError("planned seed directory failure")
        original_mkdir(path, mode=mode, parents=parents, exist_ok=exist_ok)

    monkeypatch.setattr(Path, "mkdir", fail_one_seed_mkdir)

    module.pipeline()

    load_calls = cast(list[dict[str, Any]], module._test_load_calls)
    run_calls = cast(list[dict[str, Any]], module._test_run_calls)
    assert len(load_calls) == 5
    assert len(run_calls) == 5
    assert [call["random_state"] for call in load_calls] == [1, 3, 1, 2, 3]

    result_root = tmp_path / "results_multiclass" / "species"
    tree_summary = pd.read_csv(result_root / "tree" / "metrics_summary.csv")
    shrub_summary = pd.read_csv(result_root / "shrub_herb" / "metrics_summary.csv")
    assert tree_summary.loc[0, "n_success"] == 2
    assert tree_summary.loc[0, "n_failed"] == 1
    assert tree_summary.loc[0, "failed_seeds"] == 2
    assert shrub_summary.loc[0, "n_success"] == 3
    assert shrub_summary.loc[0, "n_failed"] == 0
    assert not (tmp_path / failed_seed_dir).exists()
    assert (result_root / "tree" / "seed_3" / "metrics.csv").exists()
    assert (result_root / "shrub_herb" / "seed_3" / "metrics.csv").exists()


def test_cleanup_failure_keeps_completed_seed_successful(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch, failing_cleanup=("tree", 1))
    module.RANDOM_STATES = (1, 2)

    module.pipeline()

    predictors = cast(list[Any], module._test_predictors)
    failed_cleanup_predictor = next(
        predictor
        for predictor in predictors
        if predictor.group_name == "tree" and predictor.seed == 1
    )
    assert failed_cleanup_predictor.save_space_calls == 1
    result_root = tmp_path / "results_multiclass" / "species"
    tree_summary = pd.read_csv(result_root / "tree" / "metrics_summary.csv")
    assert tree_summary.loc[0, "n_success"] == 2
    assert tree_summary.loc[0, "n_failed"] == 0
    assert (result_root / "tree" / "seed_1" / "metrics.csv").exists()
    assert (result_root / "shrub_herb" / "seed_2" / "metrics.csv").exists()


def test_all_failed_seeds_write_stable_empty_summary_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    module.RANDOM_STATES = (1, 2)

    def always_fail_load(**_kwargs: object) -> None:
        raise RuntimeError("planned failure for every seed")

    monkeypatch.setattr(module, "load_multiclass_dataset", always_fail_load)

    module.pipeline()

    expected_columns = ["group", "n_success", "n_failed", "failed_seeds"]
    metric_columns: list[str] = []
    for split_name in module.EVALUATION_SPLITS:
        for metric_name in module.EVALUATION_METRICS:
            metric_columns.extend(
                (
                    f"{split_name}_{metric_name}_mean",
                    f"{split_name}_{metric_name}_std",
                )
            )
    expected_columns.extend(metric_columns)

    result_root = tmp_path / "results_multiclass" / "species"
    for group_name in ("tree", "shrub_herb"):
        summary = pd.read_csv(result_root / group_name / "metrics_summary.csv")
        assert summary.columns.tolist() == expected_columns
        assert summary.loc[0, "group"] == group_name
        assert summary.loc[0, "n_success"] == 0
        assert summary.loc[0, "n_failed"] == 2
        assert summary.loc[0, "failed_seeds"] == "1,2"
        assert summary.loc[0, metric_columns].isna().all()


def test_main_runs_keepalive_script_after_pipeline_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    subprocess_calls: list[tuple[list[str], dict[str, object]]] = []

    def fail_pipeline() -> None:
        raise RuntimeError("planned pipeline failure")

    def fake_subprocess_run(
        command: list[str], **kwargs: object
    ) -> types.SimpleNamespace:
        subprocess_calls.append((command, kwargs))
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(module, "pipeline", fail_pipeline)
    monkeypatch.setattr(module.subprocess, "run", fake_subprocess_run)

    module.main()

    assert subprocess_calls == [
        (
            ["bash", "./run.sh", "80"],
            {"check": True, "cwd": PROJECT_ROOT},
        )
    ]
