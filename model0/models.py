from __future__ import annotations

import logging
from copy import deepcopy
from typing import Any

from autogluon.tabular import TabularPredictor


logger = logging.getLogger(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler()],
    )


DEFAULT_FIT_KWARGS: dict[str, Any] = {
    "excluded_model_types": [
        "AG_AUTOMM",
        "REALTABPFN-V2",
        "MITRA",
        "GBM",
        "GBM_PREP",
    ],
    "keep_only_best": False,
    "refit_full": "best",
    "set_best_to_refit_full": True,
}


def run_autogluon(
    predictor_kwargs: dict[str, Any],
    fit_kwargs: dict[str, Any],
) -> TabularPredictor:
    """Fit an AutoGluon predictor from constructor and fit argument dictionaries."""

    if not isinstance(predictor_kwargs, dict):
        raise TypeError("predictor_kwargs must be a dict.")
    if not isinstance(fit_kwargs, dict):
        raise TypeError("fit_kwargs must be a dict.")

    try:
        resolved_fit_kwargs = deepcopy(DEFAULT_FIT_KWARGS)
        resolved_fit_kwargs.update(fit_kwargs)
        predictor = TabularPredictor(**predictor_kwargs)
        predictor = predictor.fit(**resolved_fit_kwargs)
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
