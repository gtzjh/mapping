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
    source_path: Path = MAIN_PATH,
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
        test = pd.DataFrame({"feature": [6, 7], "label": labels})
        return {"train": train, "test": test}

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

    def fake_run_autogluon(
        predictor_kwargs: dict[str, Any],
        fit_kwargs: dict[str, Any],
        mode: str,
        random_state: int,
        # prue: bool = False,  # CatBoost feature pruning is disabled.
    ) -> FakePredictor:
        run_calls.append(
            {
                "predictor_kwargs": predictor_kwargs,
                "fit_kwargs": fit_kwargs,
                "mode": mode,
                "random_state": random_state,
                # "prue": prue,
            }
        )
        model_dir = cast(Path, predictor_kwargs["path"])
        group_name = model_dir.name.split("-")[-3]
        predictor = FakePredictor(
            group_name=group_name,
            seed=random_state,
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
                "macro_precision": 0.66,
                "macro_recall": 0.64,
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
        "model0_main_multiclass_under_test", source_path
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


def test_year_range_format_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)

    assert module.YEAR_PREFIX == "2017-2024"
    assert module.output_name("tree") == "2017-2024-tree-cpu-seed_42"
    assert module._format_year_range((2024, 2022, 2023, 2023)) == "2022-2024"
    for invalid in (None, (), (0,), (True,), (2020, 2022), [2024]):
        with pytest.raises(ValueError):
            module._format_year_range(invalid)


@pytest.mark.parametrize("year_assignment", ["None", "(2020, 2022)", "(True,)"])
def test_invalid_year_fails_before_model_root_creation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    year_assignment: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    invalid_script = tmp_path / "main_multiclass_invalid.py"
    source = MAIN_PATH.read_text(encoding="utf-8")
    year_start = source.index("YEAR = (")
    comment_start = source.index("# 数据清洗年份", year_start)
    line_end = source.index("\n", comment_start)
    source = source[:year_start] + f"YEAR = {year_assignment}" + source[line_end:]
    invalid_script.write_text(source, encoding="utf-8")

    with pytest.raises(ValueError, match="YEAR"):
        _load_main_module(monkeypatch, source_path=invalid_script)

    assert not (tmp_path / "sync" / "predictors").exists()
    assert not (tmp_path / "results").exists()


def test_pipeline_runs_one_multiclass_model_per_group_with_seed_42(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)

    module.pipeline()

    clean_calls = cast(list[tuple[int, dict[str, object]]], module._test_clean_calls)
    load_calls = cast(list[dict[str, Any]], module._test_load_calls)
    run_calls = cast(list[dict[str, Any]], module._test_run_calls)
    evaluate_calls = cast(list[dict[str, Any]], module._test_evaluate_calls)
    predictors = cast(list[Any], module._test_predictors)

    assert module.TARGET_LEVEL == "genus"
    assert module.MINIMUM_CLASS_RECORDS == 3
    assert [call[1]["lifeform"] for call in clean_calls] == [
        "tree",
        ("shrub", "herb"),
    ]
    assert all(
        call[1]["minimum_records"] == module.MINIMUM_CLASS_RECORDS
        for call in clean_calls
    )
    assert len(load_calls) == 2
    assert [call["random_state"] for call in load_calls] == [42, 42]
    assert all("minimum_class_grid_count" not in call for call in load_calls)
    assert all("validation_size" not in call for call in load_calls)
    assert all(
        call["train_fold_count"] == module.TRAIN_FOLD_COUNT for call in load_calls
    )
    assert len(run_calls) == 2
    assert all(call["mode"] == module.MODE for call in run_calls)
    assert [call["random_state"] for call in run_calls] == [42, 42]
    # assert all(call["prue"] is True for call in run_calls)
    assert all(
        all(
            call["fit_kwargs"][key] == value
            for key, value in module.MODE_TRAINING_CONFIG.items()
        )
        for call in run_calls
    )
    assert all("learner_kwargs" not in call["predictor_kwargs"] for call in run_calls)
    assert all("ag_args_ensemble" not in call["fit_kwargs"] for call in run_calls)
    assert all("problem_type" not in call["predictor_kwargs"] for call in run_calls)
    assert all(
        call["predictor_kwargs"]["eval_metric"] == "f1_macro" for call in run_calls
    )
    assert all(call["predictor_kwargs"]["positive_class"] is None for call in run_calls)
    assert all(
        call["predictor_kwargs"]["groups"] == "_spatial_fold" for call in run_calls
    )
    default_fit_keys = {
        "excluded_model_types",
        "keep_only_best",
        "refit_full",
        "set_best_to_refit_full",
    }
    assert all(not (call["fit_kwargs"].keys() & default_fit_keys) for call in run_calls)
    assert all(predictor.save_space_calls == 1 for predictor in predictors)
    assert len(evaluate_calls) == 4
    assert {call["split_name"] for call in evaluate_calls} == {"train", "test"}

    for group_name in ("tree", "shrub_herb"):
        run_name = module.output_name(group_name)
        group_dir = tmp_path / module.MODEL_ROOT / run_name
        model_dir = module.MODEL_ROOT / run_name
        assert all(
            call["predictor_kwargs"]["path"] != group_dir / "autogluon"
            for call in run_calls
        )
        assert any(call["predictor_kwargs"]["path"] == model_dir for call in run_calls)
        assert (group_dir / "log").is_file()
        for split_name in ("train", "test"):
            assert (group_dir / f"{split_name}_predictions.csv").exists()
            assert (group_dir / f"{split_name}_per_class_metrics.csv").exists()
            assert (group_dir / f"{split_name}_confusion_matrix.csv").exists()
            assert (group_dir / f"{split_name}_top_confusion_pairs.csv").exists()
        for diagnostic_name in (
            "predictions",
            "per_class_metrics",
            "confusion_matrix",
            "top_confusion_pairs",
        ):
            assert not (group_dir / f"val_{diagnostic_name}.csv").exists()
    assert (tmp_path / module.MODEL_ROOT / "2017-2024-multiclass-cpu.log").is_file()
    assert not (tmp_path / "results").exists()


def test_pipeline_has_no_binary_taxon_or_threshold_workflow() -> None:
    source = MAIN_PATH.read_text(encoding="utf-8")

    assert "target_taxon.yaml" not in source
    assert "load_target_taxon" not in source
    assert ".sparse(" not in source
    assert "calibrate_decision_threshold" not in source
    assert "decision_threshold" not in source
    assert "background" not in source


def test_pipeline_isolates_group_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch, failing_load=("tree", 42))

    module.pipeline()

    run_calls = cast(list[dict[str, Any]], module._test_run_calls)
    assert len(run_calls) == 1

    model_root = tmp_path / module.MODEL_ROOT
    evaluate_calls = cast(list[dict[str, Any]], module._test_evaluate_calls)
    assert len(evaluate_calls) == 2
    tree_dir = model_root / module.output_name("tree")
    shrub_dir = model_root / module.output_name("shrub_herb")
    assert not tree_dir.exists()
    assert (shrub_dir / "test_predictions.csv").exists()


def test_pipeline_overwrites_existing_named_group_directories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    run_name = module.output_name("tree")
    model_dir = tmp_path / module.MODEL_ROOT / run_name
    historical_results_dir = tmp_path / "results" / run_name
    model_dir.mkdir(parents=True)
    historical_results_dir.mkdir(parents=True)
    model_sentinel = model_dir / "existing-model.txt"
    results_sentinel = historical_results_dir / "existing-results.txt"
    model_sentinel.write_text("stale", encoding="utf-8")
    results_sentinel.write_text("stale", encoding="utf-8")
    other_year_name = "2016-2023-tree-cpu-seed_42"
    other_year_model = module.MODEL_ROOT / other_year_name
    other_year_results = Path("results") / other_year_name
    other_year_model.mkdir(parents=True)
    other_year_results.mkdir(parents=True)
    (other_year_model / "keep.txt").write_text("keep", encoding="utf-8")
    (other_year_results / "keep.txt").write_text("keep", encoding="utf-8")

    module.pipeline()

    run_calls = cast(list[dict[str, Any]], module._test_run_calls)
    assert len(run_calls) == 2
    assert not model_sentinel.exists()
    assert results_sentinel.read_text(encoding="utf-8") == "stale"
    assert run_calls[0]["predictor_kwargs"]["path"] == module.MODEL_ROOT / run_name
    assert (model_dir / "log").is_file()
    assert (model_dir / "test_predictions.csv").is_file()
    assert (tmp_path / module.MODEL_ROOT / "2017-2024-multiclass-cpu.log").is_file()
    assert (other_year_model / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert (other_year_results / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_pipeline_skips_group_when_output_cleanup_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    run_name = module.output_name("tree")
    model_dir = module.MODEL_ROOT / run_name
    model_dir.mkdir(parents=True)
    sentinel_path = model_dir / "existing-model.txt"
    sentinel_path.write_text("keep", encoding="utf-8")
    original_rmtree = module.shutil.rmtree

    def fail_tree_cleanup(path: Path, *args: object, **kwargs: object) -> None:
        if path == model_dir:
            raise OSError("planned output cleanup failure")
        original_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(module.shutil, "rmtree", fail_tree_cleanup)
    module.pipeline()

    run_calls = cast(list[dict[str, Any]], module._test_run_calls)
    assert len(run_calls) == 1
    assert run_calls[0]["predictor_kwargs"][
        "path"
    ] == module.MODEL_ROOT / module.output_name("shrub_herb")
    assert sentinel_path.read_text(encoding="utf-8") == "keep"


def test_cleanup_failure_keeps_completed_seed_successful(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch, failing_cleanup=("tree", 42))

    module.pipeline()

    predictors = cast(list[Any], module._test_predictors)
    failed_cleanup_predictor = next(
        predictor
        for predictor in predictors
        if predictor.group_name == "tree" and predictor.seed == 42
    )
    assert failed_cleanup_predictor.save_space_calls == 1
    result_root = tmp_path / module.MODEL_ROOT / module.output_name("tree")
    assert not (result_root / "metrics_summary.csv").exists()
    assert (result_root / "test_predictions.csv").exists()


def test_failed_run_does_not_write_metrics_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)

    def always_fail_load(**_kwargs: object) -> None:
        raise RuntimeError("planned failure for every seed")

    monkeypatch.setattr(module, "load_multiclass_dataset", always_fail_load)

    module.pipeline()

    result_root = tmp_path / module.MODEL_ROOT
    for group_name in ("tree", "shrub_herb"):
        group_dir = result_root / module.output_name(group_name)
        assert not group_dir.exists()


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
