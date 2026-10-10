from __future__ import annotations

import importlib.util
import logging
import sys
import types
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAIN_PATH = PROJECT_ROOT / "model0" / "main_multiclass.py"


@pytest.fixture(autouse=True)
def _restore_root_logger() -> Any:
    """``main()`` calls ``logging.basicConfig(force=True)``, which replaces the
    root logger's handlers (including pytest's own) and may change its level.
    Snapshot both beforehand and restore them afterwards, closing whatever
    handlers the test installed so a FileHandler never leaks an open file
    lock on ``tmp_path``.
    """

    root_logger = logging.getLogger()
    baseline_handlers = list(root_logger.handlers)
    baseline_level = root_logger.level
    yield None
    for handler in list(root_logger.handlers):
        if handler not in baseline_handlers:
            handler.close()
    root_logger.handlers = baseline_handlers
    root_logger.setLevel(baseline_level)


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
        pd.DataFrame(
            {"species": ["Beech", "Beech", "Oak", "Oak", "Oak"]},
            index=[101, 102, 103, 104, 105],
        ),
        pd.DataFrame(
            {"species": ["Grass", "Grass", "Heather", "Heather", "Heather"]},
            index=[201, 202, 203, 204, 205],
        ),
    )

    class FakeCleaner:
        def __init__(self, **kwargs: object) -> None:
            self.instance_number = len(cleaner_init_calls)
            cleaner_init_calls.append(dict(kwargs))

        def clean(self, **kwargs: object) -> pd.DataFrame:
            clean_calls.append((self.instance_number, dict(kwargs)))
            frame = cleaned_frames[self.instance_number]
            years = cast(tuple[int, ...], kwargs["year"])
            frame["year"] = [years[offset % len(years)] for offset in range(len(frame))]
            return frame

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
            },
            index=input_data.index[[2, 0, 1]],
        )
        test = pd.DataFrame(
            {"feature": [6, 7], "label": labels}, index=input_data.index[[4, 3]]
        )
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
                "metrics_csv_path",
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
                "macro_ap": 0.68,
                "metrics_csv_path": kwargs["metrics_csv_path"],
                "prediction_csv_path": kwargs["prediction_csv_path"],
                "per_class_csv_path": kwargs["per_class_csv_path"],
                "confusion_matrix_csv_path": kwargs["confusion_matrix_csv_path"],
                "top_confusion_pairs_csv_path": kwargs["top_confusion_pairs_csv_path"],
            }

    target_taxon_calls: list[str] = []
    target_taxon_by_lifeform = {
        "tree": ("Beech",),
        "shrub": ("Grass",),
        "herb": ("Heather", "Grass"),
    }

    def fake_load_target_taxon(level: str) -> dict[str, tuple[str, ...]]:
        target_taxon_calls.append(level)
        return target_taxon_by_lifeform

    data_clean_module = types.ModuleType("data_clean")
    data_loader_module = types.ModuleType("data_loader")
    evaluator_module = types.ModuleType("multiclass_evaluator")
    models_module = types.ModuleType("models")
    taxon_config_module = types.ModuleType("taxon_config")
    taxon_config_module.load_exclude_taxon = lambda level: ("Excluded",)
    taxon_config_module.load_target_taxon = fake_load_target_taxon
    data_clean_module.Cleaner = FakeCleaner
    data_loader_module.load_multiclass_dataset = fake_load_multiclass_dataset
    evaluator_module.MulticlassEvaluator = FakeMulticlassEvaluator
    models_module.run_autogluon = fake_run_autogluon
    monkeypatch.setitem(sys.modules, "data_clean", data_clean_module)
    monkeypatch.setitem(sys.modules, "data_loader", data_loader_module)
    monkeypatch.setitem(sys.modules, "multiclass_evaluator", evaluator_module)
    monkeypatch.setitem(sys.modules, "models", models_module)
    monkeypatch.setitem(sys.modules, "taxon_config", taxon_config_module)

    spec = importlib.util.spec_from_file_location(
        "model0_main_multiclass_under_test", source_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Pin both groups so group-isolation tests do not depend on the experiment config.
    module.MODEL_GROUPS = ("tree", "tree"), ("shrub_herb", ("shrub", "herb"))

    module._test_cleaner_init_calls = cleaner_init_calls
    module._test_clean_calls = clean_calls
    module._test_load_calls = load_calls
    module._test_run_calls = run_calls
    module._test_evaluate_calls = evaluate_calls
    module._test_predictors = predictors
    module._test_target_taxon_calls = target_taxon_calls
    module._test_cleaned_frames = cleaned_frames
    return module


def _run_name(module: types.ModuleType, year_name: str, group_name: str) -> str:
    return f"{year_name}-{group_name}-{module.MODE}-seed_{module.RANDOM_STATE}"


def test_group_target_taxa_reads_single_lifeform(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    mapping = {"tree": ("Beech",), "shrub": ("Grass",), "herb": ("Heather", "Grass")}

    assert module._group_target_taxa("tree", mapping) == ("Beech",)


def test_group_target_taxa_merges_multiple_lifeforms_preserving_order_and_dedup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    mapping = {"tree": ("Beech",), "shrub": ("Grass",), "herb": ("Heather", "Grass")}

    assert module._group_target_taxa(("shrub", "herb"), mapping) == (
        "Grass",
        "Heather",
    )


def test_group_target_taxa_missing_key_returns_empty_tuple(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    mapping = {"tree": ("Beech",)}

    assert module._group_target_taxa("shrub", mapping) == ()
    assert module._group_target_taxa(("shrub", "herb"), mapping) == ()


def test_year_range_format_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)

    assert module._format_year_range((2024, 2022, 2023, 2023)) == "2022-2024"
    for invalid in (None, (), (0,), (True,), (2020, 2022), [2024]):
        with pytest.raises(ValueError):
            module._format_year_range(invalid)


@pytest.mark.parametrize(
    "years",
    [
        None,
        (),
        (2020, 2022),
        (True,),
        [2024],
        ((2019, 2021),),
        (2020, ()),
        (2020, (True,)),
        (2020, (2021, "2022")),
        (2020, [2021]),
    ],
)
def test_invalid_year_task_fails_before_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    years: object,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    monkeypatch.setattr(module, "YEAR", years)
    shutdown_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    pipeline_calls: list[object] = []

    def fake_shutdown(*args: object, **kwargs: object) -> None:
        shutdown_calls.append((args, kwargs))

    monkeypatch.setattr(module.subprocess, "run", fake_shutdown)
    monkeypatch.setattr(module, "pipeline", pipeline_calls.append)

    with pytest.raises(ValueError, match="YEAR"):
        module.main()

    assert pipeline_calls == []
    # main() now creates MODEL_ROOT before validating YEAR, so the directory
    # exists even though YEAR is invalid; only the log file/pipeline never run.
    assert (tmp_path / "sync" / "predictors").is_dir()
    assert not any((tmp_path / "sync" / "predictors").iterdir())
    assert not (tmp_path / "results").exists()
    # main()'s finally clause still shuts down even when YEAR fails validation.
    assert len(shutdown_calls) == 1
    assert shutdown_calls[0][0] == (["bash", "./run.sh", "80"],)
    assert shutdown_calls[0][1]["check"] is True
    assert shutdown_calls[0][1]["cwd"] == PROJECT_ROOT


def test_importing_module_does_not_create_model_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    _load_main_module(monkeypatch)

    assert not (tmp_path / "sync" / "predictors").exists()


def test_pipeline_runs_one_multiclass_model_per_group_with_seed_42(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)

    module.pipeline(2020)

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
    assert all(call[1]["year"] == (2020,) for call in clean_calls)
    assert all(call[1]["exclude_taxa"] == ("Excluded",) for call in clean_calls)
    assert all(
        call[1]["minimum_records"] == module.MINIMUM_CLASS_RECORDS
        for call in clean_calls
    )
    assert len(load_calls) == 2
    assert [call["random_state"] for call in load_calls] == [42, 42]
    target_taxon_calls = cast(list[str], module._test_target_taxon_calls)
    assert target_taxon_calls == ["genus"]
    assert [call["target_taxa"] for call in load_calls] == [
        ("Beech",),
        ("Grass", "Heather"),
    ]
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
        run_name = _run_name(module, "2020", group_name)
        group_dir = tmp_path / module.MODEL_ROOT / run_name
        model_dir = module.MODEL_ROOT / run_name
        assert all(
            call["predictor_kwargs"]["path"] != group_dir / "autogluon"
            for call in run_calls
        )
        assert any(call["predictor_kwargs"]["path"] == model_dir for call in run_calls)
        assert not (group_dir / "log").exists()
        for split_name in ("train", "test"):
            assert (group_dir / f"{split_name}_metrics.csv").exists()
            assert (group_dir / f"{split_name}_predictions.csv").exists()
            assert (group_dir / f"{split_name}_per_class_metrics.csv").exists()
            assert (group_dir / f"{split_name}_confusion_matrix.csv").exists()
            assert (group_dir / f"{split_name}_top_confusion_pairs.csv").exists()
        for diagnostic_name in (
            "metrics",
            "predictions",
            "per_class_metrics",
            "confusion_matrix",
            "top_confusion_pairs",
        ):
            assert not (group_dir / f"val_{diagnostic_name}.csv").exists()
    assert not (tmp_path / "results").exists()


def test_pipeline_has_no_threshold_or_sparse_workflow() -> None:
    source = MAIN_PATH.read_text(encoding="utf-8")

    assert ".sparse(" not in source
    assert "calibrate_decision_threshold" not in source
    assert "decision_threshold" not in source


@pytest.mark.parametrize(
    ("task", "expected_years"),
    [(2020, (2020,)), ((2022, 2020, 2021, 2020), (2020, 2021, 2022))],
)
def test_pipeline_passes_aligned_year_metadata_without_training_feature(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task: int | tuple[int, ...],
    expected_years: tuple[int, ...],
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)

    module.pipeline(task)

    calls = cast(list[dict[str, Any]], module._test_evaluate_calls)
    cleaned = cast(tuple[pd.DataFrame, ...], module._test_cleaned_frames)
    assert len(calls) == 4
    for offset, call in enumerate(calls):
        frame = cleaned[offset // 2]
        split_data = cast(pd.DataFrame, call["data"])
        assert "year" not in split_data.columns
        pd.testing.assert_series_equal(
            call["year_values"], frame.loc[split_data.index, "year"]
        )
        assert call["evaluation_years"] == expected_years
        assert call["metrics_csv_path"] == call["prediction_csv_path"].with_name(
            f"{call['split_name']}_metrics.csv"
        )
    for call in module._test_run_calls:
        assert "year" not in call["fit_kwargs"]["train_data"].columns


def test_pipeline_isolates_group_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch, failing_load=("tree", 42))

    module.pipeline(2020)

    run_calls = cast(list[dict[str, Any]], module._test_run_calls)
    assert len(run_calls) == 1

    model_root = tmp_path / module.MODEL_ROOT
    evaluate_calls = cast(list[dict[str, Any]], module._test_evaluate_calls)
    assert len(evaluate_calls) == 2
    tree_dir = model_root / _run_name(module, "2020", "tree")
    shrub_dir = model_root / _run_name(module, "2020", "shrub_herb")
    assert not tree_dir.exists()
    assert (shrub_dir / "test_predictions.csv").exists()


def test_pipeline_overwrites_existing_named_group_directories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    run_name = _run_name(module, "2020", "tree")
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

    module.pipeline(2020)

    run_calls = cast(list[dict[str, Any]], module._test_run_calls)
    assert len(run_calls) == 2
    assert not model_sentinel.exists()
    assert results_sentinel.read_text(encoding="utf-8") == "stale"
    assert run_calls[0]["predictor_kwargs"]["path"] == module.MODEL_ROOT / run_name
    assert not (model_dir / "log").exists()
    assert (model_dir / "test_predictions.csv").is_file()
    assert (other_year_model / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert (other_year_results / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_pipeline_skips_group_when_output_cleanup_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    run_name = _run_name(module, "2020", "tree")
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
    module.pipeline(2020)

    run_calls = cast(list[dict[str, Any]], module._test_run_calls)
    assert len(run_calls) == 1
    assert run_calls[0]["predictor_kwargs"]["path"] == module.MODEL_ROOT / _run_name(
        module, "2020", "shrub_herb"
    )
    assert sentinel_path.read_text(encoding="utf-8") == "keep"


def test_cleanup_failure_keeps_completed_seed_successful(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch, failing_cleanup=("tree", 42))

    module.pipeline(2020)

    predictors = cast(list[Any], module._test_predictors)
    failed_cleanup_predictor = next(
        predictor
        for predictor in predictors
        if predictor.group_name == "tree" and predictor.seed == 42
    )
    assert failed_cleanup_predictor.save_space_calls == 1
    result_root = tmp_path / module.MODEL_ROOT / _run_name(module, "2020", "tree")
    assert not (result_root / "metrics_summary.csv").exists()
    assert (result_root / "test_predictions.csv").exists()

    shrub_herb_predictor = next(
        predictor
        for predictor in predictors
        if predictor.group_name == "shrub_herb" and predictor.seed == 42
    )
    assert shrub_herb_predictor.save_space_calls == 1
    shrub_herb_result_root = (
        tmp_path / module.MODEL_ROOT / _run_name(module, "2020", "shrub_herb")
    )
    assert (shrub_herb_result_root / "test_predictions.csv").exists()


def test_failed_run_does_not_write_metrics_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)

    def always_fail_load(**_kwargs: object) -> None:
        raise RuntimeError("planned failure for every seed")

    monkeypatch.setattr(module, "load_multiclass_dataset", always_fail_load)

    module.pipeline(2020)

    result_root = tmp_path / module.MODEL_ROOT
    for group_name in ("tree", "shrub_herb"):
        group_dir = result_root / _run_name(module, "2020", group_name)
        assert not group_dir.exists()


def test_pipeline_merged_years_use_one_model_and_preserve_group_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)

    module.pipeline((2019, 2020, 2021))

    clean_calls = cast(list[tuple[int, dict[str, object]]], module._test_clean_calls)
    run_calls = cast(list[dict[str, Any]], module._test_run_calls)
    assert [call[1]["lifeform"] for call in clean_calls] == [
        "tree",
        ("shrub", "herb"),
    ]
    assert all(call[1]["year"] == (2019, 2020, 2021) for call in clean_calls)
    tree_dir = module.MODEL_ROOT / _run_name(module, "2019-2021", "tree")
    shrub_dir = module.MODEL_ROOT / _run_name(module, "2019-2021", "shrub_herb")
    assert [call["predictor_kwargs"]["path"] for call in run_calls] == [
        tree_dir,
        shrub_dir,
    ]
    assert (tmp_path / tree_dir / "test_predictions.csv").is_file()
    assert (tmp_path / shrub_dir / "test_predictions.csv").is_file()


def test_main_runs_keepalive_script_after_pipeline_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    subprocess_calls: list[tuple[list[str], dict[str, object]]] = []

    def fail_pipeline(year: int | tuple[int, ...]) -> None:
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


def test_main_writes_run_log_and_no_per_model_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    subprocess_calls: list[tuple[list[str], dict[str, object]]] = []

    def fake_subprocess_run(
        command: list[str], **kwargs: object
    ) -> types.SimpleNamespace:
        subprocess_calls.append((command, kwargs))
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(module.subprocess, "run", fake_subprocess_run)

    module.main()

    all_years = [
        year
        for task in module.YEAR
        for year in ((task,) if isinstance(task, int) else task)
    ]
    run_log_path = (
        tmp_path
        / module.MODEL_ROOT
        / (
            f"{module._format_year_range(tuple(all_years))}"
            f"-multiclass-{module.MODE}.log"
        )
    )
    assert run_log_path.is_file()
    assert run_log_path.read_text(encoding="utf-8").strip() != ""

    for task in module.YEAR:
        year_name = module._format_year_range(
            (task,) if isinstance(task, int) else task
        )
        for group_name in ("tree", "shrub_herb"):
            model_dir = (
                tmp_path / module.MODEL_ROOT / _run_name(module, year_name, group_name)
            )
            assert not (model_dir / "log").exists()

    assert subprocess_calls == [
        (
            ["bash", "./run.sh", "80"],
            {"check": True, "cwd": PROJECT_ROOT},
        )
    ]


def test_main_reraises_keyboard_interrupt_but_still_runs_keepalive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    subprocess_calls: list[tuple[list[str], dict[str, object]]] = []

    def raise_keyboard_interrupt(year: int | tuple[int, ...]) -> None:
        raise KeyboardInterrupt

    def fake_subprocess_run(
        command: list[str], **kwargs: object
    ) -> types.SimpleNamespace:
        subprocess_calls.append((command, kwargs))
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(module, "pipeline", raise_keyboard_interrupt)
    monkeypatch.setattr(module.subprocess, "run", fake_subprocess_run)

    with pytest.raises(KeyboardInterrupt):
        module.main()

    assert subprocess_calls == [
        (
            ["bash", "./run.sh", "80"],
            {"check": True, "cwd": PROJECT_ROOT},
        )
    ]


def test_main_runs_tasks_in_config_order_with_dedup_and_single_run_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    module.YEAR = (2022, (2020, 2021, 2022), 2020, 2022)
    tasks_seen: list[int | tuple[int, ...]] = []
    subprocess_calls: list[tuple[list[str], dict[str, object]]] = []

    def fake_pipeline(year: int | tuple[int, ...]) -> None:
        tasks_seen.append(year)
        logging.getLogger("dedup-order-test").info("task-marker-%s", year)

    def fake_subprocess_run(
        command: list[str], **kwargs: object
    ) -> types.SimpleNamespace:
        subprocess_calls.append((command, kwargs))
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(module, "pipeline", fake_pipeline)
    monkeypatch.setattr(module.subprocess, "run", fake_subprocess_run)

    module.main()

    assert tasks_seen == [2022, (2020, 2021, 2022), 2020]
    run_log_path = (
        tmp_path / module.MODEL_ROOT / f"2020-2022-multiclass-{module.MODE}.log"
    )
    log_text = run_log_path.read_text(encoding="utf-8")
    assert "task-marker-2022" in log_text
    assert "task-marker-(2020, 2021, 2022)" in log_text
    assert "task-marker-2020" in log_text
    assert subprocess_calls == [
        (
            ["bash", "./run.sh", "80"],
            {"check": True, "cwd": PROJECT_ROOT},
        )
    ]


def test_main_continues_after_one_task_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    module.YEAR = (2020, 2021, 2022, 2023)
    years_seen: list[int] = []
    subprocess_calls: list[tuple[list[str], dict[str, object]]] = []

    def fake_pipeline(year: int) -> None:
        years_seen.append(year)
        logging.getLogger("annual-failure-test").info("annual-marker-%s", year)
        if year == 2021:
            raise RuntimeError("planned annual failure")

    def fake_subprocess_run(
        command: list[str], **kwargs: object
    ) -> types.SimpleNamespace:
        subprocess_calls.append((command, kwargs))
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(module, "pipeline", fake_pipeline)
    monkeypatch.setattr(module.subprocess, "run", fake_subprocess_run)

    module.main()

    assert years_seen == [2020, 2021, 2022, 2023]
    run_log_path = (
        tmp_path / module.MODEL_ROOT / f"2020-2023-multiclass-{module.MODE}.log"
    )
    log_text = run_log_path.read_text(encoding="utf-8")
    for year in (2020, 2021, 2022, 2023):
        assert f"annual-marker-{year}" in log_text
    assert "planned annual failure" in log_text
    assert subprocess_calls == [
        (
            ["bash", "./run.sh", "80"],
            {"check": True, "cwd": PROJECT_ROOT},
        )
    ]
