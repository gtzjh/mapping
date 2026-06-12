from __future__ import annotations

import logging
from collections.abc import Hashable
from pathlib import Path

import pandas as pd
from autogluon.tabular import TabularPredictor  # type: ignore[import-untyped]


logger = logging.getLogger(__name__)
BACKGROUND_LABEL = "background"
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler()],
    )


def run_autogluon(
    *,
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    results_dir: Path,
    y_name: str = "label",
    positive_class: Hashable | None = None,
    problem_type: str = "binary",
    eval_metric: str = "average_precision",
    presets: str = "high_quality_v150",
    time_limit: int = 3600 * 10,
    num_cpus: int = 100,
    random_state: int = 42,
) -> TabularPredictor:
    """Train a binary AutoGluon model and return the fitted predictor.

    Args:
        train_data: Training data with features and the label column.
        val_data: Validation data passed to AutoGluon as tuning data.
        results_dir: Directory where AutoGluon outputs and figures are written.
        y_name: Label column name.
        positive_class: Label value AutoGluon should treat as the positive class.
            When ``None``, AutoGluon uses its default binary positive class.
        problem_type: AutoGluon problem type used by the predictor.
        eval_metric: AutoGluon metric used for validation and model selection.
        presets: AutoGluon preset controlling the training quality/speed trade-off.
        time_limit: Maximum AutoGluon fit time in seconds.
        num_cpus: Number of CPUs AutoGluon can use during fitting.
        random_state: Random seed forwarded to AutoGluon learner/model seed hooks
            exposed without expanding presets.

    Returns:
        The fitted AutoGluon predictor.
    """
    if y_name not in train_data.columns:
        raise ValueError(f"Train is missing label column: {y_name}")

    x_list = [column for column in train_data.columns if column != y_name]

    results_dir = results_dir / "autogluon"
    results_dir.mkdir(parents=True, exist_ok=True)

    try:
        data_train = train_data[[*x_list, y_name]].copy()
        data_val = val_data[[*x_list, y_name]].copy()
        if data_val.empty:
            raise ValueError(
                "Validation data is empty and cannot be used as tuning data."
            )

        logger.info(
            f"Training AutoGluon model with {len(data_train)} train samples, "
            f"{len(data_val)} validation samples, "
            f"and {len(x_list)} features"
        )
        predictor = TabularPredictor(
            label=y_name,
            problem_type=problem_type,
            eval_metric=eval_metric,  # 将会按照 positive_class 或 AutoGluon 默认正类计算 eval_metric
            sample_weight="balance_weight",
            weight_evaluation=False,
            path=str(results_dir),
            verbosity=1,
            positive_class=positive_class,
            learner_kwargs={"random_state": random_state},
        ).fit(
            data_train,
            tuning_data=data_val,
            presets=presets,
            # presets="good_quality",
            num_cpus=num_cpus,
            time_limit=time_limit,
            keep_only_best=False,
            # save_bag_folds=True,
            # num_bag_folds=10,
            # refit_full=True,
            # dynamic_stacking=True,
            use_bag_holdout=True,
            ag_args_ensemble={
                "fold_fitting_strategy": "sequential_local",
                "model_random_seed": random_state,
                "vary_seed_across_folds": True,
            },
            excluded_model_types=[
                "AG_AUTOMM",
            ],
            feature_prune_kwargs={},
            hyperparameter_tune_kwargs="auto",
        )
        logger.info(f"AutoGluon class labels: {predictor.class_labels}")
        logger.info(f"AutoGluon positive class: {predictor.positive_class}")
        logger.info(f"\n{predictor.leaderboard()}")
        return predictor

    except Exception as exc:
        logger.exception(f"run_autogluon failed: {type(exc).__name__}: {exc}")
        raise
