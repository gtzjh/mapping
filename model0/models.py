from __future__ import annotations

import logging
import random
from collections.abc import Hashable
from pathlib import Path

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor


logger = logging.getLogger(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler()],
    )


def run_autogluon(
    *,
    train_data: pd.DataFrame,
    results_dir: Path,
    y_name: str = "label",
    group: str | None = None,
    positive_class: Hashable | None = None,
    problem_type: str = "binary",
    eval_metric: str = "average_precision",
    presets: str = "medium_quality",
    time_limit: int = 3600,
    num_cpus: int = 10,
    num_bag_folds: int = 5,
    random_state: int = 42,
) -> TabularPredictor:
    """Train an AutoGluon classification model and return the fitted predictor.

    Args:
        train_data: Training data with features, label column, and optional group column.
        results_dir: Directory where AutoGluon outputs and figures are written.
        y_name: Label column name.
        group: Optional column passed to AutoGluon as grouped bagging folds.
        positive_class: Label value AutoGluon should treat as the positive class for
            binary classification. Must be ``None`` for multiclass classification.
        problem_type: AutoGluon problem type used by the predictor.
        eval_metric: AutoGluon metric used for validation and model selection.
        presets: AutoGluon preset controlling the training quality/speed trade-off.
        time_limit: Maximum AutoGluon fit time in seconds.
        num_cpus: Number of CPUs AutoGluon can use during fitting.
        num_bag_folds: Number of bagging folds AutoGluon should derive from groups.
        random_state: Seed used for Python, NumPy, and AutoGluon training
            randomness that is exposed through the lightweight training API.

    Returns:
        The fitted AutoGluon predictor.
    """

    if problem_type == "multiclass" and positive_class is not None:
        raise ValueError(
            "positive_class must be None when problem_type is 'multiclass'."
        )

    random.seed(random_state)
    np.random.seed(random_state)

    if group is not None and group not in train_data.columns:
        raise ValueError(f"Training data must contain group column {group!r}.")

    x_list = [column for column in train_data.columns if column not in {y_name, group}]

    try:
        train_columns = [*x_list, y_name] if group is None else [*x_list, group, y_name]
        data_train = train_data[train_columns].copy()

        group_message = (
            f" and group column {group!r}"
            if group is not None
            else " without group column"
        )
        logger.info(
            f"Training AutoGluon model with {len(data_train)} train samples, "
            f"{len(x_list)} predictive features,{group_message}"
        )
        predictor = TabularPredictor(
            label=y_name,
            problem_type=problem_type,
            eval_metric=eval_metric,
            sample_weight="balance_weight",
            weight_evaluation=False,
            path=results_dir / "autogluon",
            verbosity=1,
            positive_class=positive_class,
            groups=group,
            learner_kwargs={"random_state": random_state},
        ).fit(
            data_train,
            presets=presets,
            num_cpus=num_cpus,
            time_limit=time_limit,
            keep_only_best=False,
            num_bag_folds=num_bag_folds,
            # tuning_data=None,       # 用tuning_data就需要配合 use_bag_holdout=True
            # use_bag_holdout=False,
            ag_args_ensemble={
                "fold_fitting_strategy": "sequential_local",
                "model_random_seed": random_state,
                "vary_seed_across_folds": True,
            },
            excluded_model_types=["AG_AUTOMM"],
            feature_prune_kwargs={},
            refit_full="best",
            set_best_to_refit_full=True,
        )
        logger.info(f"AutoGluon {problem_type} class labels: {predictor.class_labels}")
        if problem_type == "binary":
            logger.info(f"AutoGluon positive class: {predictor.positive_class}")
        logger.info(f"\n{predictor.leaderboard()}")
        return predictor

    except Exception as exc:
        logger.exception(f"run_autogluon failed: {type(exc).__name__}: {exc}")
        raise
