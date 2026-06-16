# Model0 Repeated Spatial Holdout Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add configurable repeated spatial holdout runs to `model0`, with seed-specific artifacts and a wide `metrics_summary.csv` reporting Train, Validation, and Test mean/std for F1, precision, recall, and average precision.

**Architecture:** Extend the existing evaluator result so `model0/main.py` can aggregate metrics without parsing logs. Keep the current worktree's `pipeline()`/`main()` entrypoint split, add a `RANDOM_STATES` tuple, run taxon-by-seed repeats under `Results/<taxon>/seed_<seed>/`, and write one summary CSV per taxon. Keep `run_autogluon()` unchanged because its existing `results_dir / "autogluon"` layout works when `results_dir` is seed-specific.

**Tech Stack:** Python 3.12, pandas, scikit-learn metrics, AutoGluon Tabular, pytest, Ruff, Conda environment `mapping`.

---

## File Structure

- Modify `model0/evaluator.py`: extend `_SplitEvaluationResult` with thresholded `precision`, `recall`, and `f1`.
- Modify `tests/test_model0_evaluator.py`: assert the new returned metrics.
- Modify `model0/main.py`: preserve the current uncommitted `ROOT_DIR`, `pipeline()`, and `main()` structure; add repeated-seed orchestration and summary writing.
- Modify `tests/test_model0_main.py`: update tests to call `pipeline()` for orchestration, patch `main()` only for keepalive behavior, and verify seed-specific paths and summary CSV.
- Modify `docs/dev/model0_evaluator.md`: document repeated spatial holdout, seed directories, returned metrics, and the summary CSV.

Important current-worktree context:

- `model0/main.py` currently has an uncommitted user change that replaces the old `run_entrypoint()` shape with `pipeline()` plus `main()`.
- Do not revert that change.
- Preserve `ROOT_DIR = Path("Results/")`.
- The implementation should adapt tests to `pipeline()` and `main()` rather than reintroducing `run_entrypoint()`.

## Task 1: Return Thresholded Core Metrics From Evaluator

**Files:**
- Modify: `tests/test_model0_evaluator.py`
- Modify: `model0/evaluator.py`

- [ ] **Step 1: Write the failing evaluator result assertion**

In `tests/test_model0_evaluator.py`, update `test_evaluate_split_returns_result_paths_and_metrics()` so it also asserts thresholded precision, recall, and F1.

Use this exact assertion block after the existing `average_precision` assertion:

```python
    assert result.average_precision == pytest.approx(5 / 6)
    assert result.precision == pytest.approx(0.5)
    assert result.recall == pytest.approx(0.5)
    assert result.f1 == pytest.approx(0.5)
    assert result.pr_baseline == pytest.approx(2 / 3)
```

Reasoning for these expected values:

- labels are `["target", "background", "target"]`
- positive scores are `[0.9, 0.8, 0.7]`
- threshold is `0.75`
- predictions are `[True, True, False]`
- TP=1, FP=1, FN=1, so precision=1/2, recall=1/2, F1=1/2

- [ ] **Step 2: Run the focused evaluator test and verify it fails**

Run:

```bash
conda run -n mapping python -m pytest tests/test_model0_evaluator.py::test_evaluate_split_returns_result_paths_and_metrics -q
```

Expected: FAIL because `_SplitEvaluationResult` has no `precision`, `recall`, or `f1` attributes.

- [ ] **Step 3: Add F1 import and result fields**

In `model0/evaluator.py`, extend the sklearn metrics import:

```python
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
```

Then add these fields to `_SplitEvaluationResult` after `average_precision`:

```python
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1: float = Field(ge=0, le=1)
```

- [ ] **Step 4: Compute and return thresholded metrics**

In `Evaluator.evaluate_split()`, immediately after `average_precision` and `pr_baseline` are computed, add:

```python
        precision = float(
            precision_score(y_true_binary, y_pred_binary, zero_division=0)
        )
        recall = float(
            recall_score(y_true_binary, y_pred_binary, zero_division=0)
        )
        f1 = float(
            f1_score(y_true_binary, y_pred_binary, zero_division=0)
        )
```

Add these log lines after the existing average precision and PR baseline log lines:

```python
        logger.info(f"Precision: {precision:.6f}")
        logger.info(f"Recall: {recall:.6f}")
        logger.info(f"F1: {f1:.6f}")
```

Add the fields to the `_SplitEvaluationResult(...)` return object:

```python
            precision=precision,
            recall=recall,
            f1=f1,
```

- [ ] **Step 5: Run evaluator tests**

Run:

```bash
conda run -n mapping python -m pytest tests/test_model0_evaluator.py -q
```

Expected: PASS.

- [ ] **Step 6: Run focused Ruff for evaluator changes**

Run:

```bash
conda run -n mapping python -m ruff check model0/evaluator.py tests/test_model0_evaluator.py
```

Expected: PASS.

- [ ] **Step 7: Commit Task 1**

Run:

```bash
git add model0/evaluator.py tests/test_model0_evaluator.py
git commit -m "feat: return thresholded evaluator metrics"
```

Expected: one commit that only touches `model0/evaluator.py` and `tests/test_model0_evaluator.py`.

## Task 2: Add Repeated Seed Orchestration And Wide Summary

**Files:**
- Modify: `tests/test_model0_main.py`
- Modify: `model0/main.py`

- [ ] **Step 1: Replace the main test helper with call-list tracking**

In `tests/test_model0_main.py`, update imports:

```python
import types
from pathlib import Path
from typing import Any, cast
from types import SimpleNamespace
```

Then replace `_load_main_module()` with this version. It records every loader and trainer call, creates one fake predictor per seed, and returns deterministic evaluator metrics.

```python
def _load_main_module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Load main.py with fake top-level dependencies."""
    train_data = pd.DataFrame(
        {"feature": [1], "_spatial_fold": [0], "label": ["Target species"]}
    )
    val_data = pd.DataFrame({"feature": [2], "label": ["Target species"]})
    test_data = pd.DataFrame({"feature": [3], "label": ["background"]})
    events: list[tuple[str, object]] = []
    load_calls: list[dict[str, Any]] = []
    run_calls: list[dict[str, Any]] = []
    evaluator_instances: list[Any] = []
    predictors: list[Any] = []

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

    data_loader_module = types.ModuleType("data_loader")
    evaluator_module = types.ModuleType("evaluator")
    models_module = types.ModuleType("models")
    taxon_config_module = types.ModuleType("taxon_config")

    def fake_load_dataset(**kwargs: Any) -> tuple[pd.DataFrame, ...]:
        load_calls.append(kwargs)
        events.append(("load_dataset", kwargs["random_state"]))
        return (
            train_data,
            val_data,
            test_data,
        )

    class FakeEvaluator:
        def __init__(self, **kwargs: Any) -> None:
            self.init_kwargs = kwargs
            self.evaluate_split_kwargs: list[dict[str, Any]] = []
            evaluator_instances.append(self)
            events.append(("evaluator_init", kwargs["predictor"].seed))

        def evaluate_split(self, **kwargs: Any) -> object:
            self.evaluate_split_kwargs.append(kwargs)
            split_name = kwargs["split_name"]
            seed = self.init_kwargs["predictor"].seed
            events.append(("evaluate_split", (seed, split_name)))
            split_offsets = {"Train": 0.1, "Validation": 0.2, "Test": 0.3}
            return SimpleNamespace(
                split_name=split_name,
                sample_count=len(kwargs["data"]),
                positive_count=1,
                average_precision=seed + split_offsets[split_name],
                precision=seed + split_offsets[split_name] + 0.01,
                recall=seed + split_offsets[split_name] + 0.02,
                f1=seed + split_offsets[split_name] + 0.03,
                pr_baseline=1.0,
                precision_at_k={1: 1.0},
                prediction_csv_path=kwargs["prediction_csv_path"],
                pr_curve_path=kwargs["pr_curve_path"],
                confusion_matrix_path=kwargs["confusion_matrix_path"],
            )

    def fake_run_autogluon(**kwargs: Any) -> object:
        run_calls.append(kwargs)
        seed = kwargs["random_state"]
        events.append(("run_autogluon", seed))
        predictor = FakePredictor(seed)
        predictors.append(predictor)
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
    load_calls.clear()
    setattr(main_module, "_test_load_calls", load_calls)
    setattr(main_module, "_test_run_calls", run_calls)
    setattr(main_module, "_test_events", events)
    setattr(main_module, "_test_evaluator_instances", evaluator_instances)
    setattr(main_module, "_test_predictors", predictors)
    return main_module
```

- [ ] **Step 2: Update the single-seed orchestration test**

Replace `test_main_trains_calibrates_threshold_evaluates_three_splits_and_cleans_up()` with this version. It calls `pipeline()`, not `main()`, because the current worktree's `main()` also runs the keepalive script.

```python
def test_pipeline_trains_calibrates_threshold_evaluates_three_splits_and_cleans_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main_module(monkeypatch)
    dataframes = cast(tuple[pd.DataFrame, ...], main_module._test_dataframes)
    events = cast(list[tuple[str, object]], main_module._test_events)

    main_module.pipeline()

    results_dir = tmp_path / "Results" / "Target_species" / "seed_42"
    (
        train_data,
        val_data,
        test_data,
    ) = dataframes
    load_calls = cast(list[dict[str, Any]], main_module._test_load_calls)
    run_calls = cast(list[dict[str, Any]], main_module._test_run_calls)
    assert len(load_calls) == 1
    assert len(run_calls) == 1
    load_kwargs = load_calls[0]
    run_kwargs = run_calls[0]
    assert run_kwargs["train_data"] is train_data
    assert "val_data" not in run_kwargs
    assert "test_data" not in run_kwargs
    assert (tmp_path / run_kwargs["results_dir"]).resolve() == results_dir
    assert run_kwargs["y_name"] == "label"
    assert run_kwargs["positive_class"] == "Target species"
    assert load_kwargs["random_state"] == 42
    assert load_kwargs["spatial_grid_size"] == main_module.SPATIAL_GRID_SIZE
    assert load_kwargs["spatial_crs"] == main_module.SPATIAL_CRS
    assert load_kwargs["spatial_buffer_distance"] == main_module.SPATIAL_BUFFER_DISTANCE
    assert load_kwargs["validation_size"] == main_module.VALIDATION_SIZE
    assert load_kwargs["train_fold_count"] == main_module.TRAIN_FOLD_COUNT
    assert main_module.TRAIN_GROUP_COL == "_spatial_fold"
    assert load_kwargs["train_group_col"] == main_module.TRAIN_GROUP_COL
    assert "negative_keep_records_per_grid" not in load_kwargs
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

    split_calls = evaluator.evaluate_split_kwargs
    assert [call["split_name"] for call in split_calls] == [
        "Train",
        "Validation",
        "Test",
    ]
    assert [call["data"] for call in split_calls] == [
        train_data,
        val_data,
        test_data,
    ]
    assert [call["prediction_csv_path"].resolve() for call in split_calls] == [
        results_dir / "train_predictions.csv",
        results_dir / "validation_predictions.csv",
        results_dir / "test_predictions.csv",
    ]
    assert [call["pr_curve_path"].resolve() for call in split_calls] == [
        results_dir / "train_pr_curve.jpg",
        results_dir / "validation_pr_curve.jpg",
        results_dir / "test_pr_curve.jpg",
    ]
    assert [call["confusion_matrix_path"].resolve() for call in split_calls] == [
        results_dir / "train_confusion_matrix.jpg",
        results_dir / "validation_confusion_matrix.jpg",
        results_dir / "test_confusion_matrix.jpg",
    ]
    assert all(call["decision_threshold"] == pytest.approx(0.462) for call in split_calls)
    assert all("threshold_result" not in call for call in split_calls)
    assert all(call["precision_at_k_values"] == (1, 3, 5) for call in split_calls)

    assert ("calibrate_decision_threshold", 42) in events
    assert events[-2:] == [
        ("evaluate_split", (42, "Test")),
        ("save_space", 42),
    ]
```

- [ ] **Step 3: Add a multi-seed summary test**

Add this new test after the single-seed orchestration test:

```python
def test_pipeline_runs_configured_random_states_and_writes_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main_module(monkeypatch)
    setattr(main_module, "RANDOM_STATES", (1, 100))

    main_module.pipeline()

    load_calls = cast(list[dict[str, Any]], main_module._test_load_calls)
    run_calls = cast(list[dict[str, Any]], main_module._test_run_calls)
    assert [call["random_state"] for call in load_calls] == [1, 100]
    assert [call["random_state"] for call in run_calls] == [1, 100]

    taxon_dir = tmp_path / "Results" / "Target_species"
    assert [call["results_dir"].resolve() for call in run_calls] == [
        taxon_dir / "seed_1",
        taxon_dir / "seed_100",
    ]

    summary = pd.read_csv(taxon_dir / "metrics_summary.csv")
    assert summary.loc[0, "taxon"] == "Target species"
    assert summary.loc[0, "n_success"] == 2
    assert summary.loc[0, "n_failed"] == 0
    assert pd.isna(summary.loc[0, "failed_seeds"])
    assert summary.loc[0, "train_f1_mean"] == pytest.approx((1.13 + 100.13) / 2)
    assert summary.loc[0, "validation_f1_mean"] == pytest.approx((1.23 + 100.23) / 2)
    assert summary.loc[0, "test_f1_mean"] == pytest.approx((1.33 + 100.33) / 2)
    assert summary.loc[0, "test_f1_std"] == pytest.approx(
        pd.Series([1.33, 100.33]).std()
    )
    assert summary.loc[0, "test_precision_mean"] == pytest.approx(
        (1.31 + 100.31) / 2
    )
    assert summary.loc[0, "test_recall_mean"] == pytest.approx(
        (1.32 + 100.32) / 2
    )
    assert summary.loc[0, "test_average_precision_mean"] == pytest.approx(
        (1.3 + 100.3) / 2
    )
```

- [ ] **Step 4: Add a failing-seed continuation test**

Add this test after the multi-seed summary test:

```python
def test_pipeline_records_failed_seed_and_continues(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main_module(monkeypatch)
    setattr(main_module, "RANDOM_STATES", (1, 2))
    original_run_autogluon = main_module.run_autogluon

    def fake_run_autogluon(**kwargs: Any) -> object:
        if kwargs["random_state"] == 1:
            raise RuntimeError("training failed")
        return original_run_autogluon(**kwargs)

    setattr(main_module, "run_autogluon", fake_run_autogluon)

    main_module.pipeline()

    taxon_dir = tmp_path / "Results" / "Target_species"
    summary = pd.read_csv(taxon_dir / "metrics_summary.csv")
    assert summary.loc[0, "taxon"] == "Target species"
    assert summary.loc[0, "n_success"] == 1
    assert summary.loc[0, "n_failed"] == 1
    assert str(summary.loc[0, "failed_seeds"]) == "1"
    assert summary.loc[0, "test_f1_mean"] == pytest.approx(2.33)
    assert pd.isna(summary.loc[0, "test_f1_std"])
```

- [ ] **Step 5: Add an all-seeds-fail summary test**

Add this test after the failing-seed continuation test:

```python
def test_pipeline_writes_empty_summary_when_all_seeds_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main_module(monkeypatch)
    setattr(main_module, "RANDOM_STATES", (1, 2))

    def fake_run_autogluon(**kwargs: Any) -> object:
        raise RuntimeError("training failed")

    setattr(main_module, "run_autogluon", fake_run_autogluon)

    main_module.pipeline()

    summary = pd.read_csv(tmp_path / "Results" / "Target_species" / "metrics_summary.csv")
    assert summary.loc[0, "taxon"] == "Target species"
    assert summary.loc[0, "n_success"] == 0
    assert summary.loc[0, "n_failed"] == 2
    assert str(summary.loc[0, "failed_seeds"]) == "1,2"
    assert pd.isna(summary.loc[0, "test_f1_mean"])
    assert pd.isna(summary.loc[0, "test_f1_std"])
```

- [ ] **Step 6: Update the taxon-failure and keepalive tests**

Replace `test_main_continues_to_next_taxon_when_autogluon_training_fails()` with:

```python
def test_pipeline_continues_to_next_taxon_when_all_seeds_for_one_taxon_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main_module(monkeypatch)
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
        lambda _level: ("Failing species", "Recovered species"),
    )
    setattr(main_module, "run_autogluon", fake_run_autogluon)

    main_module.pipeline()

    assert ("run_autogluon", "Failing species") in events
    assert ("run_autogluon", "Recovered species") in events
```

Replace `test_script_entrypoint_catches_main_exception_and_still_runs_keepalive()` with:

```python
def test_main_catches_pipeline_exception_and_still_runs_keepalive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main_module(monkeypatch)
    keepalive_calls: list[dict[str, object]] = []

    def fake_pipeline() -> None:
        raise RuntimeError("pipeline failed")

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
```

- [ ] **Step 7: Run main tests and verify they fail**

Run:

```bash
conda run -n mapping python -m pytest tests/test_model0_main.py -q
```

Expected: FAIL because `model0/main.py` does not yet define `RANDOM_STATES`, does not create seed directories, does not aggregate returned metrics, and does not write `metrics_summary.csv`.

- [ ] **Step 8: Add imports and constants to `model0/main.py`**

In `model0/main.py`, add pandas and sequence imports:

```python
from collections.abc import Sequence
import pandas as pd
```

Keep the existing imports for `logging`, `subprocess`, `Path`, and `Literal`.

Replace:

```python
RANDOM_STATE = 42                            # 空间切分和负采样共用随机种子。
```

with:

```python
RANDOM_STATES = (42,)                        # repeated spatial holdout 使用的随机种子。
SUMMARY_METRICS = ("f1", "precision", "recall", "average_precision")
SUMMARY_SPLITS = ("train", "validation", "test")
```

- [ ] **Step 9: Add summary helper functions**

In `model0/main.py`, add these helpers above `pipeline()`:

```python
def _seed_results_dir(taxon_results_dir: Path, seed: int) -> Path:
    """Return the per-seed output directory without zero-padding."""

    return taxon_results_dir / f"seed_{seed}"


def _failed_seeds_value(failed_seeds: Sequence[int]) -> str | None:
    """Return a compact CSV cell value for failed seed IDs."""

    if not failed_seeds:
        return None
    return ",".join(str(seed) for seed in failed_seeds)


def _write_metrics_summary(
    *,
    taxon: str,
    seed_metrics: list[dict[str, object]],
    failed_seeds: Sequence[int],
    output_path: Path,
) -> None:
    """Write one wide summary row for a taxon's repeated spatial holdout runs."""

    successful_seeds = {
        int(metric_row["seed"])
        for metric_row in seed_metrics
    }
    summary_row: dict[str, object] = {
        "taxon": taxon,
        "n_success": len(successful_seeds),
        "n_failed": len(failed_seeds),
        "failed_seeds": _failed_seeds_value(failed_seeds),
    }

    for split in SUMMARY_SPLITS:
        split_rows = [
            metric_row
            for metric_row in seed_metrics
            if metric_row["split"] == split
        ]
        for metric in SUMMARY_METRICS:
            values = pd.Series(
                [float(metric_row[metric]) for metric_row in split_rows],
                dtype="float64",
            )
            summary_row[f"{split}_{metric}_mean"] = values.mean()
            summary_row[f"{split}_{metric}_std"] = values.std()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summary_row]).to_csv(output_path, index=False)
```

- [ ] **Step 10: Refactor `pipeline()` into taxon and seed loops**

Replace the body of `pipeline()` with this structure, keeping the existing config constants:

```python
def pipeline() -> None:
    for taxon in load_target_taxon(TARGET_LEVEL):
        logger.info(f"============================================ Start: {str(taxon)} ============================================")

        taxon_results_dir = ROOT_DIR / str(taxon.replace(" ", "_"))
        taxon_results_dir.mkdir(parents=True, exist_ok=True)
        seed_metrics: list[dict[str, object]] = []
        failed_seeds: list[int] = []

        for seed in RANDOM_STATES:
            results_dir = _seed_results_dir(taxon_results_dir, seed)
            results_dir.mkdir(parents=True, exist_ok=True)
            logger.info(
                f"-------------------- Start seed {seed} for {TARGET_LEVEL}: {taxon} --------------------"
            )

            try:
                (
                    train_data,
                    val_data,
                    test_data,
                ) = load_dataset(
                    dataset_path=DATASET_PATH,
                    year=YEAR,
                    continent=CONTINENT,
                    bounding_box=BOUNDING_BOX,
                    target_level=TARGET_LEVEL,
                    target_taxon=taxon,
                    spatial_grid_size=SPATIAL_GRID_SIZE,
                    spatial_crs=SPATIAL_CRS,
                    spatial_buffer_distance=SPATIAL_BUFFER_DISTANCE,
                    validation_size=VALIDATION_SIZE,
                    train_fold_count=TRAIN_FOLD_COUNT,
                    train_group_col=TRAIN_GROUP_COL,
                    random_state=seed,
                    negative_sample_ratio=NAGATIVE_SAMPLE_RATIO,
                )
                logger.info(
                    "\n".join(
                        (
                            "Training config:",
                            f"  Target:           {TARGET_LEVEL}: {taxon}",
                            f"  Seed:             {seed}",
                            f"  Random_states:    {RANDOM_STATES}",
                            f"  Year:             {YEAR}",
                            f"  Continent:        {CONTINENT}",
                            f"  Boundary:         {BOUNDING_BOX}",
                            f"  Spatial grid:     {SPATIAL_GRID_SIZE}m / EPSG:{SPATIAL_CRS}",
                            f"  Split buffer:     {SPATIAL_BUFFER_DISTANCE}m",
                            f"  Validation size:  {VALIDATION_SIZE}",
                            f"  Train folds:      {TRAIN_FOLD_COUNT}",
                            f"  Negative_ratio:   {NAGATIVE_SAMPLE_RATIO}",
                            f"  AutoGluon:        problem_type: {PROBLEM_TYPE} / eval_metric: {EVAL_METRIC} / presets: {PRESETS}",
                            f"  Time limit:       {TIME_LIMIT}s",
                            f"  CPUs:             {NUM_CPUS}",
                            f"  Threshold_metric: {THRESHOLD_OPTIMIZED_METRIC}",
                        )
                    )
                )

                predictor = run_autogluon(
                    train_data=train_data,
                    results_dir=results_dir,
                    y_name=Y_NAME,
                    group=TRAIN_GROUP_COL,
                    positive_class=taxon,
                    problem_type=PROBLEM_TYPE,
                    eval_metric=EVAL_METRIC,
                    presets=PRESETS,
                    time_limit=TIME_LIMIT,
                    num_cpus=NUM_CPUS,
                    num_bag_folds=TRAIN_FOLD_COUNT,
                    random_state=seed,
                )

                decision_threshold = float(
                    predictor.calibrate_decision_threshold(
                        data=val_data,
                        metric=THRESHOLD_OPTIMIZED_METRIC,
                        subsample_size=None,
                        verbose=False,
                    )
                )
                logger.info(f"Selected decision threshold: {THRESHOLD_OPTIMIZED_METRIC}: {decision_threshold:.6f}")

                evaluator = Evaluator(
                    predictor=predictor,
                    positive_class=taxon,
                )
                current_seed_metrics: list[dict[str, object]] = []
                evaluation_splits = (
                    ("Train", train_data, "train"),
                    ("Validation", val_data, "validation"),
                    ("Test", test_data, "test"),
                )
                for split_name, split_data, file_stem in evaluation_splits:
                    result = evaluator.evaluate_split(
                        split_name=split_name,
                        data=split_data,
                        y_name=Y_NAME,
                        decision_threshold=decision_threshold,
                        prediction_csv_path=results_dir / f"{file_stem}_predictions.csv",
                        pr_curve_path=results_dir / f"{file_stem}_pr_curve.jpg",
                        confusion_matrix_path=results_dir / f"{file_stem}_confusion_matrix.jpg",
                        precision_at_k_values=(1, 3, 5),
                    )
                    current_seed_metrics.append(
                        {
                            "seed": seed,
                            "split": file_stem,
                            "f1": result.f1,
                            "precision": result.precision,
                            "recall": result.recall,
                            "average_precision": result.average_precision,
                        }
                    )

                predictor.save_space()
                seed_metrics.extend(current_seed_metrics)
                logger.info(
                    f"-------------------- Finished seed {seed} for {TARGET_LEVEL}: {taxon} --------------------"
                )

            except Exception as exc:
                failed_seeds.append(seed)
                logger.exception(
                    f"Pipeline failed for {TARGET_LEVEL}: {taxon}; seed={seed}; "
                    f"continuing to next seed. Error: {type(exc).__name__}: {exc}"
                )
                continue

        _write_metrics_summary(
            taxon=taxon,
            seed_metrics=seed_metrics,
            failed_seeds=failed_seeds,
            output_path=taxon_results_dir / "metrics_summary.csv",
        )
        logger.info(f"Saved repeated spatial holdout summary to {taxon_results_dir / 'metrics_summary.csv'}")
        logger.info(f"============================================ Finished: {str(taxon)} ============================================\n\n\n")
```

Keep the current `main()` wrapper:

```python
def main() -> None:
    try:
        pipeline()
    except Exception as exc:
        logger.exception(f"main failed: {type(exc).__name__}: {exc}")

    repo_root = Path(__file__).resolve().parent.parent
    subprocess.run(["bash", "./run.sh", "80"], check=True, cwd=repo_root)
```

- [ ] **Step 11: Run main tests**

Run:

```bash
conda run -n mapping python -m pytest tests/test_model0_main.py -q
```

Expected: PASS.

- [ ] **Step 12: Run focused Ruff for main changes**

Run:

```bash
conda run -n mapping python -m ruff check model0/main.py tests/test_model0_main.py
```

Expected: PASS. If Ruff flags import order, apply its suggested ordering while preserving the exact behavior.

- [ ] **Step 13: Commit Task 2**

Run:

```bash
git add model0/main.py tests/test_model0_main.py
git commit -m "feat: add repeated spatial holdout summary"
```

Expected: one commit that only touches `model0/main.py` and `tests/test_model0_main.py`.

## Task 3: Update Evaluator Documentation And Final Verification

**Files:**
- Modify: `docs/dev/model0_evaluator.md`
- Possibly modify: `model0/evaluator.py`, `model0/main.py`, `tests/test_model0_evaluator.py`, `tests/test_model0_main.py` only if verification exposes mismatches.

- [ ] **Step 1: Update the goal section**

In `docs/dev/model0_evaluator.md`, replace the current bullet:

```markdown
- 聚合评估指标只写入日志，不额外导出 summary CSV。
```

with:

```markdown
- 每个 seed 的 split 级指标继续写入日志；跨 seed 的核心指标由 `model0/main.py`
  汇总到 `Results/<taxon>/metrics_summary.csv`。
```

- [ ] **Step 2: Update module responsibilities**

In section `2.1 model0/evaluator.py`, keep the statement that evaluator does not aggregate multiple splits into CSV, but make it precise:

```markdown
- 聚合多个 seed 或多个 split 为 summary CSV；跨 seed 汇总由 `model0/main.py` 负责。
```

In section `2.2 model0/models.py`, replace the AutoGluon artifact bullet with:

```markdown
- AutoGluon 模型 artifacts 写入调用方传入的 `results_dir / "autogluon"`；
  repeated spatial holdout 运行时该 `results_dir` 是 `Results/<taxon>/seed_<seed>/`。
```

- [ ] **Step 3: Update main flow documentation**

Replace section `2.3 model0/main.py` steps with this behavior:

```markdown
1. 加载目标 taxon。
2. 对 `RANDOM_STATES` 中的每个 seed 运行一次完整 pipeline；默认 `RANDOM_STATES = (42,)`。
3. 每个 seed 调用 `load_dataset(random_state=seed)`，因此 seed 控制负样本下采样、
   spatial train/test split、spatial train/validation split 和训练集 `_spatial_fold` 分组。
4. 每个 seed 调用 `run_autogluon(random_state=seed)` 训练 predictor；主流程当前传入的
   `TIME_LIMIT` 为 86400 秒，并把 `group="_spatial_fold"` 和 `num_bag_folds=5`
   传给 AutoGluon 训练。
5. 每个 seed 使用自己的完整 validation set 调用 AutoGluon
   `predictor.calibrate_decision_threshold(data=val_data, metric="f1", subsample_size=None, verbose=False)`。
6. 将该 seed 的同一个 `decision_threshold` 传给 `evaluate_split()` 评估 Train、Validation 和 Test。
7. 每个 seed 的 evaluator 输出写入 `Results/<taxon>/seed_<seed>/`，例如 `seed_1`、`seed_42`
   或 `seed_100`，seed 目录不补零。
8. 每个成功 seed 评估完成后调用 `predictor.save_space()`。
9. 单个 `taxon + seed` 失败时记录异常并继续下一个 seed；该 seed 会写入 summary 的
   `failed_seeds`。
10. 一个 taxon 的全部 seed 结束后，主流程写入 `Results/<taxon>/metrics_summary.csv`。
11. 脚本入口 `main()` 会捕获 `pipeline()` 的未预期异常并记录日志，之后仍调用 `run.sh`
    保活脚本。
```

- [ ] **Step 4: Update returned fields for `evaluate_split()`**

In the `evaluate_split()` return value list, add:

```markdown
- `precision`
- `recall`
- `f1`
```

Then add a sentence after the prediction rule:

```markdown
`precision`、`recall` 和 `f1` 均基于该 threshold 下的二分类预测结果；
`average_precision` 仍基于正类概率排序。
```

- [ ] **Step 5: Add summary CSV contract section**

After the image output or logging section, add this section:

```markdown
## 7. Repeated spatial holdout summary

当 `model0/main.py` 配置多个 `RANDOM_STATES` 时，每个 seed 代表一次完整 pipeline
重复，包括负样本下采样、空间 train/validation/test 划分、训练 fold 分组和 AutoGluon
训练。该评估应表述为 repeated spatial holdout 的 `mean ± std`，不是单纯模型初始化随机性。

每个 taxon 输出一个 summary：

```text
Results/<taxon>/metrics_summary.csv
```

summary 使用宽表，一行一个 taxon。固定元数据列：

```text
taxon
n_success
n_failed
failed_seeds
```

核心指标列覆盖 train、validation 和 test 三个 split，以及 `f1`、`precision`、`recall`
和 `average_precision` 四个指标：

```text
<split>_<metric>_mean
<split>_<metric>_std
```

例如：

```text
test_f1_mean
test_f1_std
validation_average_precision_mean
validation_average_precision_std
```

标准差使用 pandas 默认样本标准差语义；如果只有一个成功 seed，std 为空值。
```
```

If this insertion shifts numbering, renumber the later headings so the document remains readable.

- [ ] **Step 6: Update the main flow example**

Update the example so it shows seed-specific `results_dir` and `group=` instead of the outdated `groups_col=`:

```python
for seed in RANDOM_STATES:
    results_dir = ROOT_DIR / target_taxon.replace(" ", "_") / f"seed_{seed}"
    train_data, val_data, test_data = load_dataset(
        ...,
        random_state=seed,
    )

    predictor = run_autogluon(
        train_data=train_data,
        results_dir=results_dir,
        y_name=Y_NAME,
        group=TRAIN_GROUP_COL,
        positive_class=target_taxon,
        num_bag_folds=TRAIN_FOLD_COUNT,
        random_state=seed,
    )
```

Keep the existing evaluator example but assign the return value:

```python
        result = evaluator.evaluate_split(
            ...
        )
```

- [ ] **Step 7: Update test coverage documentation**

In the `tests/test_model0_evaluator.py` coverage list, add:

```markdown
- 返回结果中的 thresholded `precision`、`recall` 和 `f1`。
```

In the `tests/test_model0_main.py` coverage list, replace the single-seed random-state bullet with:

```markdown
- 主流程对 `RANDOM_STATES` 中的每个 seed 分别调用数据加载和 AutoGluon 训练。
- 主流程使用 `Results/<taxon>/seed_<seed>/` 隔离每个 seed 的 AutoGluon、prediction CSV 和图像输出。
- 主流程写入宽表 `metrics_summary.csv`，并记录 `n_success`、`n_failed` 和 `failed_seeds`。
- 单个 seed 失败时继续后续 seed；全部 seed 失败时仍写 summary 行。
```

- [ ] **Step 8: Run focused verification**

Run:

```bash
conda run -n mapping python -m pytest tests/test_model0_evaluator.py tests/test_model0_main.py
conda run -n mapping python -m ruff check model0/evaluator.py model0/main.py tests/test_model0_evaluator.py tests/test_model0_main.py
conda run -n mapping python -m py_compile model0/evaluator.py model0/main.py
```

Expected: all commands exit 0.

- [ ] **Step 9: Inspect the final diff**

Run:

```bash
git diff --stat HEAD~2..HEAD
git diff -- docs/dev/model0_evaluator.md
```

Expected: documentation matches the implemented behavior. No unrelated files are changed.

- [ ] **Step 10: Commit Task 3**

Run:

```bash
git add docs/dev/model0_evaluator.md
git commit -m "docs: document repeated spatial holdout summary"
```

Expected: one documentation commit.

## Final Review Requirements

After all tasks finish:

1. Run final verification:

```bash
conda run -n mapping python -m pytest tests/test_model0_evaluator.py tests/test_model0_main.py
conda run -n mapping python -m ruff check model0/evaluator.py model0/main.py tests/test_model0_evaluator.py tests/test_model0_main.py
conda run -n mapping python -m py_compile model0/evaluator.py model0/main.py
```

2. Run a final Python completion review over changed Python files:

```text
model0/evaluator.py
model0/main.py
tests/test_model0_evaluator.py
tests/test_model0_main.py
```

3. Inspect `git status --short` and make sure no unrelated user changes were staged or committed.

4. Do not run the real long AutoGluon pipeline unless the user explicitly asks.

## Self-Review

- Spec coverage: The plan implements configurable `RANDOM_STATES`, full-pipeline repeated spatial holdout, seed-specific `seed_<seed>` directories without zero-padding, independent threshold calibration per seed, Train/Validation/Test wide summary, no `metrics_by_seed.csv`, failure continuation, evaluator return expansion, documentation, and focused verification.
- Placeholder scan: No `TBD`, `TODO`, or unspecified implementation steps remain.
- Type consistency: The plan consistently uses `RANDOM_STATES`, `seed_metrics`, `failed_seeds`, `precision`, `recall`, `f1`, `average_precision`, `pipeline()`, and `main()` with the current worktree entrypoint shape.
