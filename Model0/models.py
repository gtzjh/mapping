import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
from autogluon.tabular import TabularPredictor
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

# from mymodels import MyDataLoader, MyEstimator, MyEvaluator, MyOptimizer, Output

logger = logging.getLogger(__name__)
LOGGER_FORMATTER = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")


if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler()],
    )


'''
def run_mymodels(
    input_data: pd.DataFrame,
    results_dir: Path,
    model_name: str,
    y_name: str = "species",
    x_list: Optional[list[str]] = None,
    random_state: int = 42,
    model_configs_path: str = "Model0/configs.yml",
    strategy: str = "tpe",
    cv: int = 10,
    trials: int = 200,
    n_jobs: int = 10,
    direction: str = "maximize",
) -> dict:
    """Train and evaluate a model using MyModels pipeline."""
    if x_list is None:
        x_list = ["latitude", "longitude"] + [f"A{i:02d}" for i in range(64)]

    model_results_dir = Path(results_dir) / model_name
    model_results_dir.mkdir(parents=True, exist_ok=True)

    log_path = model_results_dir / "log"
    for handler in list(logger.handlers):
        if isinstance(handler, logging.FileHandler):
            logger.removeHandler(handler)
            handler.close()
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(LOGGER_FORMATTER)
    logger.addHandler(file_handler)

    try:
        logger.info("Training %s with %d samples", model_name, len(input_data))

        estimator = MyEstimator(
            cat_features=None, model_configs_path=model_configs_path
        ).load(model_name=model_name)

        dataset = MyDataLoader(
            input_data=input_data,
            y=y_name,
            x_list=x_list,
            test_ratio=0.3,
            random_state=random_state,
            stratify=True,
        ).load()

        output = Output(results_dir=str(model_results_dir), save_optimal_model=False)
        optimizer = MyOptimizer(
            dataset=dataset,
            estimator=estimator,
            data_engineer_pipeline=None,
            output=output,
        )
        optimized_dataset, optimized_estimator, optimized_pipeline = optimizer.fit(
            stratify=True,
            strategy=strategy,
            cv=cv,
            trials=trials,
            n_jobs=n_jobs,
            direction=direction,
            eval_function=None,
            random_state=random_state,
        )

        evaluator = MyEvaluator(
            optimized_estimator=optimized_estimator,
            optimized_dataset=optimized_dataset,
            optimized_data_engineer_pipeline=optimized_pipeline,
            output=output,
        )
        accuracy_dict = evaluator.evaluate(show_train=True, eval_metric=None)

        logger.info("%s", json.dumps(accuracy_dict, indent=4))
        logger.info("Training %s completed successfully", model_name)
        return accuracy_dict
    except Exception as exc:
        logger.exception(
            "run_mymodels failed for %s: %s: %s", model_name, type(exc).__name__, exc
        )
        return {}
'''


def run_autogluon(
    input_data: pd.DataFrame,
    results_dir: Path,
    y_name: str = "species",
    x_list: Optional[list[str]] = None,
    random_state: int = 42,
) -> dict:
    """Train a multiclass model using AutoGluon."""
    if x_list is None:
        x_list = ["latitude", "longitude"] + [f"A{i:02d}" for i in range(64)] + ["ECO_NAME", "BIOME_NAME"]

    results_dir = Path(results_dir) / "autogluon"
    results_dir.mkdir(parents=True, exist_ok=True)

    try:
        X = input_data[x_list]
        y = input_data[y_name]
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=random_state,
            shuffle=True,
            stratify=y,
        )

        data_train = pd.concat([X_train, y_train], axis=1)
        data_test = pd.concat([X_test, y_test], axis=1)
        data_train.to_csv(results_dir / "train.csv", encoding="utf-8")
        data_test.to_csv(results_dir / "test.csv", encoding="utf-8")

        logger.info(
            "Training AutoGluon model with %d train samples, %d test samples",
            len(data_train),
            len(data_test),
        )

        label = y_train.name
        predictor = TabularPredictor(
            label=label,
            problem_type="multiclass",
            eval_metric="f1_macro",
            path=str(results_dir),
            verbosity=1,
        ).fit(
            data_train,
            presets="best_v150",
            time_limit=3600 * 24,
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
        y_true_train = data_train[label]
        y_pred_test = predictor.predict(data_test)
        y_true_test = data_test[label]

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
        return {}
