from __future__ import annotations

import logging
from copy import deepcopy
from typing import Any

from autogluon.tabular import TabularPredictor
from autogluon.tabular.models.catboost.catboost_model import CatBoostModel


logger = logging.getLogger(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler()],
    )


DEFAULT_PREDICTOR_KWARGS: dict[str, Any] = {"verbosity": 1}

DEFAULT_FIT_KWARGS: dict[str, Any] = {
    "excluded_model_types": ["AG_AUTOMM"],
    "fit_strategy": "sequential",
    "keep_only_best": False,
    "refit_full": "best",
    "set_best_to_refit_full": True,
}

REALTABPFN_MAX_CLASSES = 10
REALTABPFN_MAX_ROWS = 100_000
REALTABPFN_MAX_FEATURES = 2_000

FEATURE_PRUNE_KWARGS: dict[str, Any] = {
    "proxy_model_class": CatBoostModel,
    "n_fi_subsample": 10_000,
    "prune_ratio": 0.05,
    "stopping_round": 5,
    "max_fits": 8,
    "force_prune": False,
    "raise_exception": True,
}
FEATURE_PRUNE_TIME_LIMIT = 3_600 * 2


def _configure_mode_fit_kwargs(fit_kwargs: dict[str, Any], mode: str) -> dict[str, Any]:
    """Apply mode-specific model exclusions and resource settings."""

    if mode not in {"cpu", "gpu"}:
        raise ValueError("mode must be either 'cpu' or 'gpu'.")

    if mode == "cpu":
        fit_kwargs["num_gpus"] = 0
        return fit_kwargs

    num_gpus = fit_kwargs.get("num_gpus", 0)
    if (
        not isinstance(num_gpus, (int, float))
        or isinstance(num_gpus, bool)
        or num_gpus <= 0
    ):
        raise ValueError("GPU mode requires num_gpus to be a positive number.")

    fit_kwargs["excluded_model_types"] = [
        *fit_kwargs.get("excluded_model_types", []),
        "GBM",
        "GBM_PREP",
    ]
    return fit_kwargs


def _is_realtabpfn_eligible(
    predictor: TabularPredictor,
    predictor_kwargs: dict[str, Any],
    fit_kwargs: dict[str, Any],
) -> bool:
    """Return whether the fitted data satisfies RealTabPFN-v2.5 limits."""

    if predictor.problem_type not in {"binary", "multiclass"}:
        logger.info(
            "Skipping RealTabPFN-v2.5 because problem type %r is not classification.",
            predictor.problem_type,
        )
        return False

    train_data = fit_kwargs.get("train_data")
    label = predictor_kwargs.get("label")
    if not hasattr(train_data, "columns") or label not in train_data.columns:
        logger.warning(
            "Skipping RealTabPFN-v2.5 because training data or label metadata is unavailable."
        )
        return False

    row_count = len(train_data)
    class_count = train_data[label].nunique(dropna=True)
    excluded_columns = {
        label,
        predictor_kwargs.get("groups"),
        predictor_kwargs.get("sample_weight"),
    }
    feature_count = sum(column not in excluded_columns for column in train_data.columns)
    if class_count > REALTABPFN_MAX_CLASSES:
        logger.info(
            "Skipping RealTabPFN-v2.5: %d classes exceeds limit of %d.",
            class_count,
            REALTABPFN_MAX_CLASSES,
        )
        return False
    if row_count > REALTABPFN_MAX_ROWS:
        logger.info(
            "Skipping RealTabPFN-v2.5: %d rows exceeds limit of %d.",
            row_count,
            REALTABPFN_MAX_ROWS,
        )
        return False
    if feature_count > REALTABPFN_MAX_FEATURES:
        logger.info(
            "Skipping RealTabPFN-v2.5: %d features exceeds limit of %d.",
            feature_count,
            REALTABPFN_MAX_FEATURES,
        )
        return False
    return True


def _fit_realtabpfn_extra(
    predictor: TabularPredictor, fit_kwargs: dict[str, Any]
) -> None:
    """Append RealTabPFN-v2.5 and report if AutoGluon skipped the model."""

    model_names_before = set(predictor.model_names())
    extra_fit_kwargs: dict[str, Any] = {}
    if "ag_args_ensemble" in fit_kwargs:
        extra_fit_kwargs["ag_args_ensemble"] = fit_kwargs["ag_args_ensemble"]
    try:
        predictor.fit_extra(
            hyperparameters={"REALTABPFN-V2.5": [{}]},
            time_limit=fit_kwargs.get("time_limit"),
            num_cpus=fit_kwargs.get("num_cpus", "auto"),
            num_gpus=fit_kwargs["num_gpus"],
            memory_limit=fit_kwargs.get("memory_limit", "auto"),
            fit_strategy=fit_kwargs.get("fit_strategy", "auto"),
            fit_weighted_ensemble=True,
            fit_full_last_level_weighted_ensemble=True,
            **extra_fit_kwargs,
        )
    except Exception as exc:
        logger.warning(
            "RealTabPFN-v2.5 extra fit failed; continuing with baseline models: %s: %s",
            type(exc).__name__,
            exc,
        )
        return

    new_model_names = set(predictor.model_names()) - model_names_before
    if not any("RealTabPFN-v2.5" in model_name for model_name in new_model_names):
        logger.warning(
            "RealTabPFN-v2.5 was not trained; continuing with baseline models."
        )


def run_autogluon(
    predictor_kwargs: dict[str, Any],
    fit_kwargs: dict[str, Any],
    mode: str,
    random_state: int,
    prue: bool = False,
) -> TabularPredictor:
    """Fit an AutoGluon predictor from constructor and fit argument dictionaries."""

    if not isinstance(predictor_kwargs, dict):
        raise TypeError("predictor_kwargs must be a dict.")
    if not isinstance(fit_kwargs, dict):
        raise TypeError("fit_kwargs must be a dict.")
    if not isinstance(random_state, int) or isinstance(random_state, bool):
        raise TypeError("random_state must be an int.")
    if not isinstance(prue, bool):
        raise TypeError("prue must be a bool.")

    try:
        resolved_predictor_kwargs = deepcopy(DEFAULT_PREDICTOR_KWARGS)
        resolved_predictor_kwargs.update(predictor_kwargs)
        resolved_predictor_kwargs["learner_kwargs"] = {
            "random_state": random_state,
        }
        resolved_fit_kwargs = deepcopy(DEFAULT_FIT_KWARGS)
        resolved_fit_kwargs.update(fit_kwargs)
        resolved_fit_kwargs["ag_args_ensemble"] = {
            "fold_fitting_strategy": "sequential_local",
            "model_random_seed": random_state,
            "vary_seed_across_folds": True,
        }
        resolved_fit_kwargs = _configure_mode_fit_kwargs(resolved_fit_kwargs, mode)
        if prue:
            feature_prune_kwargs = deepcopy(FEATURE_PRUNE_KWARGS)
            if resolved_fit_kwargs.get("time_limit") is not None:
                feature_prune_kwargs["feature_prune_time_limit"] = (
                    FEATURE_PRUNE_TIME_LIMIT
                )
            resolved_fit_kwargs["feature_prune_kwargs"] = feature_prune_kwargs
        else:
            resolved_fit_kwargs["feature_prune_kwargs"] = None
        if mode == "gpu":
            resolved_fit_kwargs["refit_full"] = False
            resolved_fit_kwargs["set_best_to_refit_full"] = False

        predictor = TabularPredictor(**resolved_predictor_kwargs)
        predictor = predictor.fit(**resolved_fit_kwargs)
        if mode == "gpu":
            if _is_realtabpfn_eligible(
                predictor, predictor_kwargs, resolved_fit_kwargs
            ):
                _fit_realtabpfn_extra(predictor, resolved_fit_kwargs)
            predictor.refit_full(
                model="best",
                set_best_to_refit_full=True,
                num_cpus=resolved_fit_kwargs.get("num_cpus", "auto"),
                num_gpus=resolved_fit_kwargs["num_gpus"],
                fit_strategy=resolved_fit_kwargs.get("fit_strategy", "auto"),
            )
        logger.info(
            "AutoGluon inferred problem type: %s; class labels: %s",
            predictor.problem_type,
            predictor.class_labels,
        )
        if predictor.problem_type == "binary":
            logger.info("AutoGluon positive class: %s", predictor.positive_class)
        logger.info("\n%s", predictor.leaderboard())
        return predictor
    except Exception as exc:
        logger.exception("run_autogluon failed: %s: %s", type(exc).__name__, exc)
        raise
