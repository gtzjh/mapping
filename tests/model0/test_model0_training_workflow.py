"""Check teacher selection, refit and read-only deployment export."""

# Semgrep requires assertions that also run under Python -O.
# ruff: file-ignore[pytest-unittest-assertion]

import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from types import SimpleNamespace
from typing import Any
from unittest import TestCase
from unittest.mock import call
from unittest.mock import Mock

import pandas as pd
import pytest

CHECK = TestCase()


@pytest.fixture(name="workflow_models")
def _workflow_models(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[ModuleType, Mock]:
    """Load the workflow with a stub AutoGluon constructor."""
    constructor = Mock()
    tabular = ModuleType("autogluon.tabular")
    tabular.__dict__["TabularPredictor"] = constructor
    configuration = ModuleType(
        "autogluon.tabular.configs.hyperparameter_configs"
    )
    configuration.__dict__["get_hyperparameter_config"] = Mock()
    monkeypatch.setitem(sys.modules, "autogluon.tabular", tabular)
    monkeypatch.setitem(
        sys.modules,
        "autogluon.tabular.configs.hyperparameter_configs",
        configuration,
    )
    path = Path(__file__).resolve().parents[2] / "model0" / "models.py"
    spec = importlib.util.spec_from_file_location("workflow_models", path)
    if spec is None or spec.loader is None:
        pytest.fail("Unable to load model0/models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, constructor


WEIGHTED = "WeightedEnsemble_L2"
LGBM_STACK = "LightGBM_STACK_BAG_L2"
NN_STACK = "NeuralNetTorch_STACK_BAG_L2"
L2_NAMES = (WEIGHTED, LGBM_STACK, NN_STACK)
FULL_MODELS = {
    name: f"{name}_FULL" for name in ("base_a", "base_b", *L2_NAMES)
}
FULL_MODELS[LGBM_STACK] = "LightGBM_STACK_BAG_L2_refit_FULL"
CLASSES = ["a", "b", "background"]


def teacher_predictor() -> SimpleNamespace:
    """Build a predictor with a top L1 and three L2 candidates."""
    leaderboard = pd.DataFrame(
        {
            "model": ["base_a", "base_b", *L2_NAMES, "failed_base"],
            "score_val": [0.97, 0.68, 0.75, 0.70, 0.71, 0.99],
            "stack_level": [1, 1, 2, 2, 2, 1],
            "can_infer": [True, True, True, True, True, False],
        }
    )
    return SimpleNamespace(
        label="label",
        class_labels=CLASSES,
        model_best="base_a",
        leaderboard=Mock(return_value=leaderboard),
        model_names=Mock(return_value=list(FULL_MODELS.values())),
        model_info=Mock(
            return_value={
                "model_type": "LGBModel",
                "stacker_info": {
                    "base_model_names": ["stale_base", "base_b_FULL", "base_a"]
                },
            }
        ),
        _trainer=SimpleNamespace(
            get_base_model_names=Mock(return_value=["base_a", "base_b_FULL"])
        ),
        refit_full=Mock(return_value=FULL_MODELS),
        predict_proba_multi=Mock(side_effect=selection_probabilities),
        set_model_best=Mock(),
        model_failures=Mock(return_value=pd.DataFrame()),
    )


def selection_rows() -> pd.DataFrame:
    """Return two held-out rows without the background class."""
    return pd.DataFrame(
        {"A00": [0.6, 0.8], "label": ["a", "b"]}, index=[21, 22]
    )


def selection_probabilities(
    *, data: pd.DataFrame, models: list[str], as_multiclass: bool
) -> dict[str, pd.DataFrame]:
    """Give LightGBM the best predictions and a lower fit score."""
    CHECK.assertTrue(as_multiclass)
    return {
        name: pd.DataFrame(
            [[1, 0, 0], [0, 1, 0]]
            if name == FULL_MODELS[LGBM_STACK]
            else [[0, 1, 0], [1, 0, 0]],
            index=data.index,
            columns=CLASSES,
        )
        for name in models
    }


def test_stacking_refits_before_selection(
    workflow_models: tuple[ModuleType, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refit together and score only FULL L2s on holdout."""
    module, _ = workflow_models
    predictor = teacher_predictor()
    train_data = pd.DataFrame(
        {"A00": [0.1, 0.2], "label": ["a", "b"], "group": [0, 1]},
        index=[11, 12],
    )
    selection_data = selection_rows()
    options = {"num_cpus": 2, "num_gpus": 1, "num_bag_folds": 2}
    calls = Mock()
    fit = Mock(return_value=predictor)
    info = predictor.model_info.return_value
    predictor.model_info.side_effect = lambda model: (
        {
            "bagged_info": {
                "child_model_type": "TabMModel",
                "num_child_models": 8,
            }
        }
        if model == "base_a"
        else info
    )
    monkeypatch.setattr(module, "run_autogluon", fit)
    calls.attach_mock(fit, "fit")
    calls.attach_mock(predictor.refit_full, "refit")
    calls.attach_mock(predictor.predict_proba_multi, "score")
    calls.attach_mock(predictor.set_model_best, "save")

    result = module.train_teachers(
        train_data,
        {"groups": "group"},
        options,
        42,
        selection_data=selection_data,
    )

    fit.assert_called_once_with(train_data, {"groups": "group"}, options, 42)
    predictor.refit_full.assert_called_once_with(
        model=["base_a", *L2_NAMES],
        set_best_to_refit_full=False,
        num_cpus=2,
        num_gpus=1,
        fit_strategy="sequential",
    )
    CHECK.assertEqual(
        [item[0] for item in calls.mock_calls],
        ["fit", "refit", "score", "save"],
    )
    score_call = predictor.predict_proba_multi.call_args.kwargs
    pd.testing.assert_frame_equal(score_call["data"], selection_data[["A00"]])
    CHECK.assertEqual(score_call["models"], [FULL_MODELS[n] for n in L2_NAMES])
    CHECK.assertEqual(result["winner_original"], LGBM_STACK)
    CHECK.assertEqual(result["teacher_model"], FULL_MODELS[LGBM_STACK])
    CHECK.assertIs(result["predictor"], predictor)
    CHECK.assertEqual(result["refit_map"], FULL_MODELS)
    CHECK.assertEqual(
        [(row["role"], row["model"]) for row in result["records"]],
        [
            ("teacher_l1", "base_a_FULL"),
            ("teacher_l2", FULL_MODELS[LGBM_STACK]),
        ],
    )
    CHECK.assertEqual(
        [
            (row["original_model"], row["selected"])
            for row in result["teacher_candidates"]
        ],
        [(WEIGHTED, False), (LGBM_STACK, True), (NN_STACK, False)],
    )
    winning_record = result["teacher_candidates"][1]
    CHECK.assertEqual(winning_record["base_models"], ["base_b_FULL", "base_a"])
    CHECK.assertEqual(winning_record["validation_accuracy"], 1.0)
    best_l1 = result["records"][0]
    CHECK.assertEqual(best_l1["original_score_val"], 0.97)
    CHECK.assertEqual(best_l1["original_model_type"], "TabMModel")
    CHECK.assertEqual(best_l1["original_child_count"], 8)
    CHECK.assertEqual(best_l1["refit_action"], "copy_first_fold")
    predictor.set_model_best.assert_called_once_with(
        FULL_MODELS[LGBM_STACK], save_trainer=True
    )


def _scored_candidate(macro_f1: float, accuracy: float) -> dict[str, Any]:
    """Build the shared validation score fields."""
    return {
        "macro_f1": macro_f1,
        "accuracy": accuracy,
        "sample_count": 2,
        "status": "success",
        "error": "",
    }


@pytest.mark.parametrize(
    ("scores", "winner"),
    [
        ([(0.80001, 0.75), (0.80002, 0.50), (0.70, 1.0)], LGBM_STACK),
        ([(0.80, 0.75), (0.80, 0.50), (0.80, 1.0)], NN_STACK),
        ([(0.80, 0.75), (0.80, 0.75), (0.80, 0.75)], WEIGHTED),
    ],
)
def test_stacking_ranks_full_teachers(
    workflow_models: tuple[ModuleType, Mock],
    monkeypatch: pytest.MonkeyPatch,
    scores: list[tuple[float, float]],
    winner: str,
) -> None:
    """Break full-precision F1 ties by accuracy and candidate order."""
    module, _ = workflow_models
    predictor = teacher_predictor()
    records = [
        {
            "teacher_kind": kind,
            "original_model": name,
            "model": FULL_MODELS[name],
            "fit_status": "success",
            "refit_status": "success",
            "error": "",
        }
        for kind, name in module.TEACHER_L2_MODELS
    ]
    scoring = Mock(
        return_value={
            FULL_MODELS[name]: _scored_candidate(*metrics)
            for name, metrics in zip(L2_NAMES, scores, strict=True)
        }
    )
    monkeypatch.setattr(module, "score_teacher_models", scoring)
    result = module.select_teachers(
        predictor,
        {"refit_map": FULL_MODELS, "records": records[::-1]},
        selection_rows(),
    )
    CHECK.assertEqual(result["teacher_model"], FULL_MODELS[winner])
    CHECK.assertEqual(
        sum(row["selected"] for row in result["teacher_candidates"]), 1
    )


@pytest.mark.parametrize("problem", ["none", "columns", "index", "nonfinite"])
def test_teacher_score_fixed_classes(
    workflow_models: tuple[ModuleType, Mock], problem: str
) -> None:
    """Count the absent class as zero and reject invalid values."""
    module, _ = workflow_models
    predictor = teacher_predictor()
    data = selection_rows()
    name = FULL_MODELS[LGBM_STACK]
    probabilities = selection_probabilities(
        data=data, models=[name], as_multiclass=True
    )[name]
    if problem == "columns":
        probabilities = probabilities[CLASSES[::-1]]
    elif problem == "index":
        probabilities = probabilities.iloc[::-1]
    elif problem == "nonfinite":
        probabilities.iloc[0, 0] = float("nan")
    predictor.predict_proba_multi.side_effect = None
    predictor.predict_proba_multi.return_value = {name: probabilities}

    score = module.score_teacher_models(predictor, data, [name])[name]

    if problem == "none":
        CHECK.assertEqual(score["status"], "success")
        CHECK.assertAlmostEqual(score["macro_f1"], 2 / 3)
        CHECK.assertEqual(score["accuracy"], 1.0)
        CHECK.assertEqual(score["sample_count"], 2)
    else:
        CHECK.assertEqual(score["status"], "failed")
        CHECK.assertIsNone(score["macro_f1"])
        CHECK.assertIsNone(score["accuracy"])
        CHECK.assertIn(problem, score["error"])


def test_stacking_recovers_candidate_failure(
    workflow_models: tuple[ModuleType, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the usable FULL model despite two independent failures."""
    module, _ = workflow_models
    predictor = teacher_predictor()
    predictor.refit_full.return_value = {
        n: m for n, m in FULL_MODELS.items() if n != WEIGHTED
    }
    monkeypatch.setattr(module, "run_autogluon", Mock(return_value=predictor))

    def score(
        *, data: pd.DataFrame, models: list[str], as_multiclass: bool
    ) -> dict[str, pd.DataFrame]:
        """Fail jointly, then make only one candidate unavailable."""
        if len(models) > 1 or models == [FULL_MODELS[NN_STACK]]:
            message = "inference failure"
            raise OSError(message)
        return selection_probabilities(
            data=data, models=models, as_multiclass=as_multiclass
        )

    predictor.predict_proba_multi.side_effect = score
    result = module.train_teachers(
        object(),
        {},
        {"num_cpus": 2, "num_gpus": 1},
        42,
        selection_data=selection_rows(),
    )
    weighted, lgbm, nn = result["teacher_candidates"]
    CHECK.assertEqual(result["teacher_model"], FULL_MODELS[LGBM_STACK])
    CHECK.assertEqual(weighted["refit_status"], "failed")
    CHECK.assertIsNone(weighted["model"])
    CHECK.assertEqual(weighted["validation_status"], "skipped")
    CHECK.assertEqual(lgbm["validation_status"], "success")
    CHECK.assertEqual(nn["validation_status"], "failed")
    CHECK.assertEqual(nn["error"], "OSError: inference failure")
    CHECK.assertEqual(
        [
            item.kwargs["models"]
            for item in predictor.predict_proba_multi.call_args_list
        ],
        [
            [FULL_MODELS[LGBM_STACK], FULL_MODELS[NN_STACK]],
            [FULL_MODELS[LGBM_STACK]],
            [FULL_MODELS[NN_STACK]],
        ],
    )


@pytest.mark.parametrize("stage", ["refit", "metadata", "score"])
def test_stacking_recovers_candidate_failure_only_for_expected_errors(
    workflow_models: tuple[ModuleType, Mock],
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    """Propagate unlisted errors with their original identity."""
    module, _ = workflow_models
    predictor = teacher_predictor()
    failure = KeyError("unlisted candidate error")
    calls = {
        "refit": predictor.refit_full,
        "metadata": predictor.model_info,
        "score": predictor.predict_proba_multi,
    }
    calls[stage].side_effect = failure
    monkeypatch.setattr(module, "run_autogluon", Mock(return_value=predictor))
    with pytest.raises(KeyError) as raised:
        module.train_teachers(
            object(),
            {},
            {"num_cpus": 2, "num_gpus": 1},
            42,
            selection_data=selection_rows(),
        )
    CHECK.assertIs(raised.value, failure)
    predictor.set_model_best.assert_not_called()


def test_stacking_recovers_candidate_failure_in_fit_and_refit(
    workflow_models: tuple[ModuleType, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep unavailable fit and refit records with their reasons."""
    module, _ = workflow_models
    predictor = teacher_predictor()
    leaderboard = predictor.leaderboard.return_value
    predictor.leaderboard.return_value = leaderboard.loc[
        leaderboard["model"] != NN_STACK
    ]
    predictor.model_failures.return_value = pd.DataFrame(
        {
            "model": [NN_STACK],
            "exc_type": ["NoGPUError"],
            "exc_str": ["no GPU available for stacker"],
        }
    )
    predictor.model_names.return_value.remove(FULL_MODELS[WEIGHTED])
    monkeypatch.setattr(module, "run_autogluon", Mock(return_value=predictor))
    result = module.train_teachers(
        object(),
        {},
        {"num_cpus": 2, "num_gpus": 1},
        42,
        selection_data=selection_rows(),
    )
    weighted, lgbm, nn = result["teacher_candidates"]
    CHECK.assertEqual(weighted["model"], FULL_MODELS[WEIGHTED])
    CHECK.assertEqual(weighted["refit_status"], "failed")
    CHECK.assertIn("cannot infer", weighted["error"])
    CHECK.assertTrue(lgbm["selected"])
    CHECK.assertEqual(nn["fit_status"], "failed")
    CHECK.assertEqual(nn["refit_status"], "skipped")
    CHECK.assertEqual(nn["error"], "NoGPUError: no GPU available for stacker")
    CHECK.assertEqual(
        predictor.refit_full.call_args.kwargs["model"],
        ["base_a", WEIGHTED, LGBM_STACK],
    )


def test_stacking_recovers_candidate_failure_in_refit_metadata(
    workflow_models: tuple[ModuleType, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep scoring other teachers when one metadata read fails."""
    module, _ = workflow_models
    predictor = teacher_predictor()
    metadata = predictor.model_info.return_value
    broken_model = FULL_MODELS[LGBM_STACK]

    def model_info(name: str) -> dict[str, Any]:
        """Simulate one unreadable refitted stacker."""
        if name == broken_model:
            message = "refit metadata file disappeared"
            raise OSError(message)
        return metadata

    predictor.model_info.side_effect = model_info
    monkeypatch.setattr(module, "run_autogluon", Mock(return_value=predictor))
    result = module.train_teachers(
        object(),
        {},
        {"num_cpus": 2, "num_gpus": 1},
        42,
        selection_data=selection_rows(),
    )
    weighted, lgbm, nn = result["teacher_candidates"]
    CHECK.assertEqual(lgbm["model"], broken_model)
    CHECK.assertEqual(lgbm["refit_status"], "failed")
    CHECK.assertEqual(lgbm["validation_status"], "skipped")
    CHECK.assertEqual(
        lgbm["error"], "OSError: refit metadata file disappeared"
    )
    CHECK.assertTrue(weighted["selected"])
    CHECK.assertEqual(nn["validation_status"], "success")
    CHECK.assertEqual(
        predictor.predict_proba_multi.call_args.kwargs["models"],
        [FULL_MODELS[WEIGHTED], FULL_MODELS[NN_STACK]],
    )
    predictor.set_model_best.assert_called_once_with(
        FULL_MODELS[WEIGHTED], save_trainer=True
    )


def test_stacking_all_l2_unavailable(
    workflow_models: tuple[ModuleType, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Report all three failures and leave the default untouched."""
    module, _ = workflow_models
    predictor = teacher_predictor()
    predictor.refit_full.return_value = {
        n: FULL_MODELS[n] for n in ("base_a", LGBM_STACK)
    }
    predictor.predict_proba_multi.side_effect = RuntimeError("holdout failed")
    monkeypatch.setattr(module, "run_autogluon", Mock(return_value=predictor))
    with pytest.raises(RuntimeError) as raised:
        module.train_teachers(
            object(),
            {},
            {"num_cpus": 2, "num_gpus": 1},
            42,
            selection_data=selection_rows(),
        )
    for detail in (*L2_NAMES, "RuntimeError: holdout failed"):
        CHECK.assertIn(detail, str(raised.value))
    predictor.set_model_best.assert_not_called()


def test_refit_marks_a_failed_comparison_without_losing_teacher(
    workflow_models: tuple[ModuleType, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep a valid teacher when the L1 comparison loses its refit."""
    module, _ = workflow_models
    predictor = teacher_predictor()
    predictor.refit_full.return_value = {n: FULL_MODELS[n] for n in L2_NAMES}
    monkeypatch.setattr(module, "run_autogluon", Mock(return_value=predictor))
    result = module.train_teachers(
        object(),
        {},
        {"num_cpus": 2, "num_gpus": 1},
        42,
        selection_data=selection_rows(),
    )
    CHECK.assertEqual(result["teacher_model"], FULL_MODELS[LGBM_STACK])
    CHECK.assertEqual(result["records"][0]["status"], "failed")
    CHECK.assertTrue(result["records"][0]["error"])


def test_teacher_entry_shares_resolved_resources(
    workflow_models: tuple[ModuleType, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolve automatic resources once for fit and refit."""
    module, _ = workflow_models
    predictor = teacher_predictor()
    fit = Mock(return_value=predictor)
    resolve = Mock(wraps=module.resolve_fit_resources)
    cpu_count = Mock(return_value=77)
    cuda = SimpleNamespace(
        is_available=lambda: True, device_count=Mock(return_value=4)
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(module, "_detect_num_cpus", cpu_count)
    monkeypatch.setattr(module, "_detect_memory_bytes", lambda: 699 * 1024**3)
    monkeypatch.setattr(module, "resolve_fit_resources", resolve)
    monkeypatch.setattr(module, "run_autogluon", fit)
    options = {
        "num_bag_folds": 10,
        "num_cpus": -1,
        "num_gpus": -1,
        "memory_limit": -1,
    }

    module.train_teachers(
        object(), {}, options, 42, selection_data=selection_rows()
    )

    resolve.assert_called_once_with(options)
    cpu_count.assert_called_once_with()
    cuda.device_count.assert_called_once_with()
    resources = fit.call_args.args[2]
    CHECK.assertEqual(
        resources,
        {
            "num_bag_folds": 10,
            "num_cpus": 77,
            "num_gpus": 4,
            "memory_limit": 454.35,
        },
    )
    predictor.refit_full.assert_called_once_with(
        model=["base_a", *L2_NAMES],
        set_best_to_refit_full=False,
        num_cpus=resources["num_cpus"],
        num_gpus=resources["num_gpus"],
        fit_strategy="sequential",
    )


@pytest.mark.parametrize(
    ("requested", "selected"),
    [("base_FULL", "base_FULL"), ("best", "original")],
)
def test_export_keeps_source_default_and_reloads_deployment(
    workflow_models: tuple[ModuleType, Mock],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    requested: str,
    selected: str,
) -> None:
    """Reload the pruned copy with the requested default model."""
    module, constructor = workflow_models
    predictor = SimpleNamespace(model_best="original", set_model_best=Mock())
    target = tmp_path / "deployment"
    copied = Mock(path=str(target), model_best="original")
    predictor.clone = Mock(return_value=copied)
    loaded = SimpleNamespace(model_best=selected)
    constructor.load.return_value = loaded
    clock = iter([10.0, 12.0])
    monkeypatch.setattr(module, "perf_counter", lambda: next(clock))
    result = module.export_model(predictor, requested, target)
    CHECK.assertIs(result["predictor"], loaded)
    CHECK.assertEqual(result["load_seconds"], pytest.approx(2.0))
    predictor.clone.assert_called_once_with(
        path=str(target), return_clone=True
    )
    CHECK.assertEqual(
        copied.method_calls,
        [
            call.set_model_best(selected, save_trainer=True),
            call.delete_models(models_to_keep=selected, dry_run=False),
            call.save_space(),
        ],
    )
    CHECK.assertEqual(predictor.model_best, "original")
    predictor.set_model_best.assert_not_called()
    constructor.load.assert_called_once_with(str(target))
