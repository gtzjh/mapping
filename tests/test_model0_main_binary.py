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
MAIN_PATH = PROJECT_ROOT / "model0" / "main_binary.py"


@pytest.fixture
def restore_root_handlers() -> Any:
    """`main()` calls ``logging.basicConfig(force=True)``, replacing root
    handlers (including pytest's caplog handler) with its own StreamHandler
    and FileHandler. Snapshot the handlers beforehand and restore them
    afterwards, closing whatever `main()` installed so the FileHandler does
    not leak an open file lock.
    """

    root_logger = logging.getLogger()
    baseline_handlers = list(root_logger.handlers)
    yield None
    for handler in list(root_logger.handlers):
        if handler not in baseline_handlers:
            handler.close()
    root_logger.handlers = baseline_handlers


def _load_main_module(
    monkeypatch: pytest.MonkeyPatch,
    *,
    source_path: Path = MAIN_PATH,
) -> types.ModuleType:
    clean_calls: list[dict[str, object]] = []
    load_calls: list[dict[str, Any]] = []
    run_calls: list[dict[str, Any]] = []
    calibration_calls: list[dict[str, Any]] = []
    evaluate_calls: list[dict[str, Any]] = []

    cleaned_data = pd.DataFrame(
        {
            "year": [2024] * 200,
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
            assert isinstance(kwargs["year"], tuple)
            years = cast(tuple[int, ...], kwargs["year"])
            assert years
            cleaned_data["year"] = [years[index % len(years)] for index in range(200)]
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
        return predictor

    class FakeEvaluator:
        def __init__(self, **kwargs: object) -> None:
            assert kwargs == {
                "predictor": predictor,
                "positive_class": "Target genus",
            }

        def evaluate(self, **kwargs: Any) -> dict[str, object]:
            evaluate_calls.append(
                {**kwargs, "year_values_snapshot": kwargs["year_values"].tolist()}
            )
            cast(Path, kwargs["prediction_csv_path"]).touch()
            cast(Path, kwargs["pr_curve_path"]).touch()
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
        "model0_main_binary_under_test", source_path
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


def test_year_range_format_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)

    assert module.YEAR == (2020, 2021, 2022, 2023, (2020, 2021, 2022, 2023, 2024))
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
    restore_root_handlers: None,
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
    assert shutdown_calls[0][0] == (["bash", "./keepcpualive.sh", "80"],)
    assert shutdown_calls[0][1]["check"] is True
    assert shutdown_calls[0][1]["cwd"] == PROJECT_ROOT


def test_pipeline_merged_years_use_one_model_and_preserve_year_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)

    module.pipeline((2019, 2020, 2021))

    clean_calls = cast(list[dict[str, Any]], module._test_clean_calls)
    run_calls = cast(list[dict[str, Any]], module._test_run_calls)
    evaluate_calls = cast(list[dict[str, Any]], module._test_evaluate_calls)
    model_dir = module.MODEL_ROOT / "2019-2021-Target_genus-cpu-seed_42"

    assert [call["lifeform"] for call in clean_calls] == ["tree", ("shrub", "herb")]
    assert [call["year"] for call in clean_calls] == [
        (2019, 2020, 2021),
        (2019, 2020, 2021),
    ]
    assert len(run_calls) == 1
    assert run_calls[0]["predictor_kwargs"]["path"] == model_dir
    assert [call["year_values_snapshot"] for call in evaluate_calls] == [
        [2019, 2020, 2021],
        [2019, 2020],
        [2019, 2020],
    ]
    assert all(
        call["prediction_csv_path"].parent == model_dir
        and call["pr_curve_path"].parent == model_dir
        for call in evaluate_calls
    )
    assert (tmp_path / model_dir / "test_predictions.csv").is_file()


def test_pipeline_runs_binary_model_and_persists_calibrated_threshold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    run_name = "2024-Target_genus-cpu-seed_42"
    model_dir = tmp_path / module.MODEL_ROOT / run_name
    historical_results_dir = tmp_path / "results" / run_name
    model_dir.mkdir(parents=True)
    (model_dir / "stale-model.txt").write_text("stale", encoding="utf-8")
    historical_results_dir.mkdir(parents=True)
    (historical_results_dir / "keep.txt").write_text("keep", encoding="utf-8")
    unrelated_dir = tmp_path / module.MODEL_ROOT / "Other-cpu-seed_42"
    unrelated_dir.mkdir(parents=True)
    (unrelated_dir / "keep.txt").write_text("keep", encoding="utf-8")
    previous_year_name = "2023-Target_genus-cpu-seed_42"
    previous_year_model = tmp_path / module.MODEL_ROOT / previous_year_name
    previous_year_results = tmp_path / "results" / previous_year_name
    previous_year_model.mkdir(parents=True)
    previous_year_results.mkdir(parents=True)
    (previous_year_model / "keep.txt").write_text("keep", encoding="utf-8")
    (previous_year_results / "keep.txt").write_text("keep", encoding="utf-8")

    with caplog.at_level(logging.INFO):
        module.pipeline(2024)

    clean_calls = cast(list[dict[str, Any]], module._test_clean_calls)
    load_calls = cast(list[dict[str, Any]], module._test_load_calls)
    run_calls = cast(list[dict[str, Any]], module._test_run_calls)
    calibration_calls = cast(list[dict[str, Any]], module._test_calibration_calls)
    evaluate_calls = cast(list[dict[str, Any]], module._test_evaluate_calls)
    predictor = cast(Any, module._test_predictor)
    cleaned_data = cast(pd.DataFrame, module._test_cleaned_data)
    validation_data = cast(pd.DataFrame, module._test_validation_data)

    # 每年按 tree 与 shrub/herb 两组各清洗一次，即使某组没有目标分类群。
    assert [call["lifeform"] for call in clean_calls] == ["tree", ("shrub", "herb")]
    assert all(call["year"] == (2024,) for call in clean_calls)
    assert len(load_calls) == 1
    assert load_calls[0]["dataset"] is cleaned_data
    assert load_calls[0]["target_taxon"] == "Target genus"
    assert load_calls[0]["random_state"] == 42

    assert len(run_calls) == 1
    run_call = run_calls[0]
    assert run_call["mode"] == module.MODE
    assert run_call["random_state"] == 42
    # assert run_call["prue"] is True
    assert run_call["predictor_kwargs"]["positive_class"] == "Target genus"
    assert run_call["predictor_kwargs"]["path"] == module.MODEL_ROOT / run_name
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
        [2024, 2024, 2024],
        [2024, 2024],
        [2024, 2024],
    ]
    assert all(
        call["prediction_csv_path"].parent == module.MODEL_ROOT / run_name
        and call["pr_curve_path"].parent == module.MODEL_ROOT / run_name
        for call in evaluate_calls
    )
    for split_name in ("train", "val", "test"):
        assert (model_dir / f"{split_name}_predictions.csv").is_file()
        assert (model_dir / f"{split_name}_pr_curve.jpg").is_file()
    # pipeline() no longer manages its own log handlers/files; it just logs
    # through the module logger, which caplog captures directly.
    log_messages = [record.getMessage() for record in caplog.records]
    assert any("Starting binary model" in message for message in log_messages)
    assert any("Load config:" in message for message in log_messages)
    assert any("Training config:" in message for message in log_messages)
    assert not (tmp_path / module.MODEL_ROOT / "2024-binary-cpu.log").exists()
    assert not (model_dir / "stale-model.txt").exists()
    assert (historical_results_dir / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert not (tmp_path / "results" / "2024-binary-cpu.log").exists()
    assert (unrelated_dir / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert (previous_year_model / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert (previous_year_results / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_pipeline_preserves_outputs_when_data_preparation_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    run_name = "2024-Target_genus-cpu-seed_42"
    model_dir = tmp_path / module.MODEL_ROOT / run_name
    historical_results_dir = tmp_path / "results" / run_name
    model_dir.mkdir(parents=True)
    historical_results_dir.mkdir(parents=True)
    model_sentinel = model_dir / "existing-model.txt"
    results_sentinel = historical_results_dir / "existing-results.txt"
    model_sentinel.write_text("keep", encoding="utf-8")
    results_sentinel.write_text("keep", encoding="utf-8")

    def fail_data_preparation(**_kwargs: object) -> None:
        raise RuntimeError("planned split failure")

    monkeypatch.setattr(module, "load_dataset", fail_data_preparation)
    module.pipeline(2024)

    assert not module._test_run_calls
    assert model_sentinel.read_text(encoding="utf-8") == "keep"
    assert results_sentinel.read_text(encoding="utf-8") == "keep"


def test_pipeline_skips_fit_when_output_cleanup_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    run_name = "2024-Target_genus-cpu-seed_42"
    model_dir = module.MODEL_ROOT / run_name
    historical_results_dir = Path("results") / run_name
    model_dir.mkdir(parents=True)
    historical_results_dir.mkdir(parents=True)
    model_sentinel = model_dir / "existing-model.txt"
    results_sentinel = historical_results_dir / "existing-results.txt"
    model_sentinel.write_text("keep", encoding="utf-8")
    results_sentinel.write_text("keep", encoding="utf-8")
    original_rmtree = module.shutil.rmtree

    def fail_model_cleanup(path: Path, *args: object, **kwargs: object) -> None:
        if path == model_dir:
            raise OSError("planned output cleanup failure")
        original_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(module.shutil, "rmtree", fail_model_cleanup)
    module.pipeline(2024)

    assert not module._test_run_calls
    assert model_sentinel.read_text(encoding="utf-8") == "keep"
    assert results_sentinel.read_text(encoding="utf-8") == "keep"


def test_run_failure_for_one_seed_does_not_block_next_seed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    module.RANDOM_STATES = (42, 43)
    original_run = module.run_autogluon

    def fail_first_run(
        predictor_kwargs: dict[str, Any],
        fit_kwargs: dict[str, Any],
        mode: str,
        random_state: int,
        # prue: bool = False,  # CatBoost feature pruning is disabled.
    ) -> Any:
        if random_state == 42:
            logging.getLogger("fake-autogluon").warning("first-run-marker")
            raise RuntimeError("planned first-run failure")
        logging.getLogger("fake-autogluon").warning("second-run-marker")
        # return original_run(predictor_kwargs, fit_kwargs, mode, random_state, prue)
        return original_run(predictor_kwargs, fit_kwargs, mode, random_state)

    monkeypatch.setattr(module, "run_autogluon", fail_first_run)

    with caplog.at_level(logging.INFO):
        module.pipeline(2024)

    log_messages = [record.getMessage() for record in caplog.records]
    assert any("first-run-marker" in message for message in log_messages)
    assert any("second-run-marker" in message for message in log_messages)
    assert any(
        "Run failed: year=2024" in message and "seed=42" in message
        for message in log_messages
    )
    # Second seed still completes and saves its model despite the first
    # seed's failure.
    predictor = cast(Any, module._test_predictor)
    assert predictor.save_space_calls == 1
    assert not (tmp_path / module.MODEL_ROOT / "2024-binary-cpu.log").exists()
    assert not (tmp_path / "results").exists()


def test_main_trains_four_years_in_config_order_with_single_run_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restore_root_handlers: None,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    module.YEAR = (2023, 2021, 2022, 2020, 2022)
    shutdown_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def fake_shutdown(*args: object, **kwargs: object) -> None:
        shutdown_calls.append((args, kwargs))

    monkeypatch.setattr(module.subprocess, "run", fake_shutdown)

    module.main()

    years = (2023, 2021, 2022, 2020)
    clean_calls = cast(list[dict[str, Any]], module._test_clean_calls)
    run_calls = cast(list[dict[str, Any]], module._test_run_calls)
    evaluate_calls = cast(list[dict[str, Any]], module._test_evaluate_calls)
    assert [call["year"] for call in clean_calls] == [
        (year,) for year in years for _group in ("tree", "shrub_herb")
    ]
    assert [call["predictor_kwargs"]["path"] for call in run_calls] == [
        module.MODEL_ROOT / f"{year:04d}-Target_genus-cpu-seed_42" for year in years
    ]
    assert [call["year_values_snapshot"] for call in evaluate_calls] == [
        [year] * split_size for year in years for split_size in (3, 2, 2)
    ]
    # All four years share a single combined run log ("2020-2023-binary-cpu.log").
    run_log = tmp_path / module.MODEL_ROOT / "2020-2023-binary-cpu.log"
    log_text = run_log.read_text(encoding="utf-8")
    for year in years:
        run_name = f"{year:04d}-Target_genus-cpu-seed_42"
        model_dir = tmp_path / module.MODEL_ROOT / run_name
        assert (model_dir / "test_predictions.csv").is_file()
        assert f"Resetting outputs for {run_name}" in log_text
    assert not any(
        (tmp_path / module.MODEL_ROOT / f"{year}-binary-{module.MODE}.log").exists()
        for year in years
    )
    assert len(shutdown_calls) == 1
    assert shutdown_calls[0][0] == (["bash", "./keepcpualive.sh", "80"],)
    assert shutdown_calls[0][1]["check"] is True
    assert shutdown_calls[0][1]["cwd"] == PROJECT_ROOT


def test_main_mixed_tasks_deduplicates_in_config_order_and_continues_after_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restore_root_handlers: None,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    module.YEAR = (2022, (2019, 2020, 2021), 2020, (2019, 2020, 2021), 2022)
    tasks_seen: list[int | tuple[int, ...]] = []
    shutdown_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def fake_pipeline(year: int | tuple[int, ...]) -> None:
        tasks_seen.append(year)
        logging.getLogger("mixed-task-test").info("task-marker-%s", year)
        if isinstance(year, tuple):
            raise RuntimeError("planned merged task failure")

    def fake_shutdown(*args: object, **kwargs: object) -> None:
        shutdown_calls.append((args, kwargs))

    monkeypatch.setattr(module, "pipeline", fake_pipeline)
    monkeypatch.setattr(module.subprocess, "run", fake_shutdown)

    module.main()

    assert tasks_seen == [2022, (2019, 2020, 2021), 2020]
    run_log = tmp_path / module.MODEL_ROOT / "2019-2022-binary-cpu.log"
    log_text = run_log.read_text(encoding="utf-8")
    assert "task-marker-2022" in log_text
    assert "task-marker-(2019, 2020, 2021)" in log_text
    assert "task-marker-2020" in log_text
    assert "planned merged task failure" in log_text
    assert len(shutdown_calls) == 1
    assert shutdown_calls[0][0] == (["bash", "./keepcpualive.sh", "80"],)
    assert shutdown_calls[0][1]["check"] is True
    assert shutdown_calls[0][1]["cwd"] == PROJECT_ROOT


def test_main_continues_after_annual_failure_and_shuts_down_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restore_root_handlers: None,
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    module.YEAR = (2020, 2021, 2022, 2023)
    years_seen: list[int] = []
    shutdown_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def fake_pipeline(year: int) -> None:
        years_seen.append(year)
        logging.getLogger("annual-test").info("annual-marker-%s", year)
        if year == 2021:
            raise RuntimeError("planned annual failure")

    def fake_shutdown(*args: object, **kwargs: object) -> None:
        shutdown_calls.append((args, kwargs))

    monkeypatch.setattr(module, "pipeline", fake_pipeline)
    monkeypatch.setattr(module.subprocess, "run", fake_shutdown)

    module.main()

    # main()'s per-year try/except swallows the pipeline failure and logs it,
    # so the loop continues through all years.
    assert years_seen == [2020, 2021, 2022, 2023]
    assert len(shutdown_calls) == 1
    assert shutdown_calls[0][0] == (["bash", "./keepcpualive.sh", "80"],)
    assert shutdown_calls[0][1]["check"] is True
    assert shutdown_calls[0][1]["cwd"] == PROJECT_ROOT

    # All four years append to the single combined run log.
    run_log_text = (
        tmp_path
        / module.MODEL_ROOT
        / f"{module._format_year_range(module.YEAR)}-binary-{module.MODE}.log"
    ).read_text(encoding="utf-8")
    for year in (2020, 2021, 2022, 2023):
        assert f"annual-marker-{year}" in run_log_text
    assert "Annual binary pipeline failed: year=2021" in run_log_text
    assert "planned annual failure" in run_log_text
