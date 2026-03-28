import logging
from pathlib import Path

import pandas as pd
from autogluon.tabular import TabularPredictor
from sklearn.metrics import classification_report

logger = logging.getLogger(__name__)


if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler()],
    )


def run_autogluon(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    results_dir: Path,
    y_name: str = "species",
) -> dict:
    """Train a multiclass model using AutoGluon."""
    x_list = [column for column in train_data.columns if column != y_name]

    results_dir = Path(results_dir) / "autogluon"
    results_dir.mkdir(parents=True, exist_ok=True)

    try:
        data_train = train_data[[*x_list, y_name]].copy()
        data_test = test_data[[*x_list, y_name]].copy()
        data_train.to_csv(results_dir / "train.csv", encoding="utf-8")
        data_test.to_csv(results_dir / "test.csv", encoding="utf-8")

        logger.info(
            "Training AutoGluon model with %d train samples, %d test samples, %d features",
            len(data_train),
            len(data_test),
            len(x_list),
        )
        predictor = TabularPredictor(
            label=y_name,
            # problem_type="multiclass",
            eval_metric="f1_macro",
            path=str(results_dir),
            verbosity=1,
        ).fit(
            data_train,
            presets="best_v150",
            time_limit=3600 * 12,
            keep_only_best=True,
            save_bag_folds=True,
            num_bag_folds=10,
            refit_full=True,  # 不记得是否会导致没有得到集成模型
            dynamic_stacking=True,
            ag_args_ensemble={"fold_fitting_strategy": "sequential_local"},
            excluded_model_types=['FASTAI', 'AG_AUTOMM'],
            hyperparameter_tune_kwargs="auto",
        )

        y_pred_train = predictor.predict(data_train)
        y_true_train = data_train[y_name]
        y_pred_test = predictor.predict(data_test)
        y_true_test = data_test[y_name]

        logger.info("=== Test Classification Report ===")
        logger.info(f"\n{classification_report(y_true_test, y_pred_test, zero_division=0)}")
        logger.info("=== Train Classification Report ===")
        logger.info(f"\n{classification_report(y_true_train, y_pred_train, zero_division=0)}")

        predictor.delete_models(models_to_keep="best", dry_run=False)
        predictor.save_space()

        logger.info("\n==================AutoGluon training completed successfully==================\n\n\n")
        return {}

    except Exception as exc:
        logger.exception("run_autogluon failed: %s: %s", type(exc).__name__, exc)
        raise
