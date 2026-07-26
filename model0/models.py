from __future__ import annotations

import logging
from typing import Any

from autogluon.tabular import TabularPredictor


logger = logging.getLogger(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler()],
    )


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
        predictor = TabularPredictor(**predictor_kwargs)
        predictor = predictor.fit(**fit_kwargs)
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
