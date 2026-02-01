import json
import logging
import yaml
from pathlib import Path
from typing import Optional

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report
from autogluon.tabular import TabularPredictor

from data_loader import (
    filter_by_coordinate_uncertainty,
    filter_by_year,
    remove_empty_records,
    filter_species_by_threshold,
    filter_species_by_list,
    describe_data,
)

from mymodels import MyDataLoader, MyEstimator, MyOptimizer, MyEvaluator, Output

# Configure logging
logger = logging.getLogger("model_runs")
logger.setLevel(logging.INFO)
logger.propagate = False
LOGGER_FORMATTER = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")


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
    """Train and evaluate a model using MyModels pipeline.

    Args:
        input_data: Input DataFrame with features and target.
        results_dir: Base results directory (will append model name).
        model_name: Name of the model to train.
        y_name: Name of the target column.
        x_list: List of feature column names. If None, inferred from data.
        random_state: Random seed for reproducibility.
        model_configs_path: Path to model configuration file.
        strategy: Optimization strategy (e.g., 'tpe').
        cv: Number of cross-validation folds.
        trials: Number of optimization trials.
        n_jobs: Number of parallel jobs.
        direction: Optimization direction ('maximize' or 'minimize').

    Returns:
        Dictionary of evaluation metrics.
    """
    if x_list is None:
        x_list = ["latitude", "longitude"] + [f"A{i:02d}" for i in range(64)]

    model_results_dir = Path(results_dir) / model_name
    model_results_dir.mkdir(parents=True, exist_ok=True)

    log_path = model_results_dir / "log"
    # Remove old file handlers to prevent accumulation
    for handler in list(logger.handlers):
        if isinstance(handler, logging.FileHandler):
            logger.removeHandler(handler)
            handler.close()
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(LOGGER_FORMATTER)
    logger.addHandler(file_handler)

    try:
        logger.info("Training %s with %d samples", model_name, len(input_data))

        # Load estimator
        estimator = MyEstimator(
            cat_features=None, model_configs_path=model_configs_path
        ).load(model_name=model_name)

        # Load dataset
        dataset = MyDataLoader(
            input_data=input_data,
            y=y_name,
            x_list=x_list,
            test_ratio=0.3,
            random_state=random_state,
            stratify=True,
        ).load()

        # Create output handler
        output = Output(results_dir=str(model_results_dir), save_optimal_model=False)

        # Optimize model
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

        # Evaluate model
        evaluator = MyEvaluator(
            optimized_estimator=optimized_estimator,
            optimized_dataset=optimized_dataset,
            optimized_data_engineer_pipeline=optimized_pipeline,
            output=output,
        )
        accuracy_dict = evaluator.evaluate(show_train=True, eval_metric=None)
        
        print(json.dumps(accuracy_dict, indent=4))
        logger.info("Training %s completed successfully", model_name)
        return accuracy_dict

    except Exception as exc:
        logger.exception("run_mymodels failed for %s: %s: %s", model_name, type(exc).__name__, exc)
        return {}


def run_autogluon(
    input_data: pd.DataFrame,
    results_dir: Path,
    y_name: str = "species",
    x_list: Optional[list[str]] = None,
    random_state: int = 42,
) -> dict:
    """Train a multiclass model using AutoGluon.

    Args:
        input_data: Input DataFrame with features and target.
        results_dir: Directory to save AutoGluon results.
        y_name: Name of the target column.
        x_list: List of feature column names. If None, inferred from data.
        random_state: Random seed for reproducibility.

    Raises:
        Exception: Logs any exceptions during training.
    """
    # Set default feature list if not provided
    if x_list is None:
        x_list = ["latitude", "longitude"] + [f"A{i:02d}" for i in range(64)]

    # Prepare results directory
    results_dir = Path(results_dir) / "autogluon"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Setup logging for this run
    log_path = results_dir / "log"
    # Remove old file handlers to prevent accumulation
    for handler in list(logger.handlers):
        if isinstance(handler, logging.FileHandler):
            logger.removeHandler(handler)
            handler.close()
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(LOGGER_FORMATTER)
    logger.addHandler(file_handler)

    try:
        # Split data
        X = input_data[x_list]
        y = input_data[y_name]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.3,
            random_state=random_state,
            shuffle=True,
            stratify=y,
        )

        # Merge train/test sets
        data_train = pd.concat([X_train, y_train], axis=1)
        data_test = pd.concat([X_test, y_test], axis=1)

        # Save train/test sets
        data_train.to_csv(results_dir / "train.csv", encoding="utf-8")
        data_test.to_csv(results_dir / "test.csv", encoding="utf-8")

        logger.info(
            "Training AutoGluon model with %d train samples, %d test samples",
            len(data_train),
            len(data_test),
        )

        # Train AutoGluon
        label = y_train.name
        predictor = TabularPredictor(
            label=label,
            problem_type="multiclass",
            eval_metric="f1_macro",
            path=str(results_dir),
            verbosity=1,
        ).fit(
            data_train,
            presets="best_quality",
            # presets="medium_quality",
            time_limit=3600 * 24,
            # time_limit=600,
            keep_only_best=True,
            save_bag_folds=True,
            num_bag_folds=10,
            dynamic_stacking=True,
            ag_args_ensemble={"fold_fitting_strategy": "sequential_local"},
            excluded_model_types=["FASTAI", "AG_AUTOMM"],
            # hyperparameter_tune_kwargs="auto",
        )

        # Evaluate model
        evaluate_dict = predictor.evaluate(data_test)
        evaluate_dict = {k: float(v) for k, v in evaluate_dict.items()}

        # Calculate per-class F1 scores
        y_pred = predictor.predict(data_test)
        y_true = data_test[label]

        per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
        classes = sorted(y_true.unique())

        for cls, f1_val in zip(classes, per_class_f1):
            evaluate_dict[f"F1_class_{cls}"] = float(f1_val)

        logger.info("AutoGluon evaluation: %s", evaluate_dict)
        print("\n=== Classification Report ===")
        print(classification_report(y_true, y_pred, zero_division=0))
        print("\n=== Evaluation Metrics ===")
        print(evaluate_dict)

        # Save accuracy
        with open(results_dir / "accuracy.yml", "w", encoding="utf-8") as file:
            yaml.dump(evaluate_dict, file, allow_unicode=True)

        # Clean up
        predictor.delete_models(models_to_keep="best", dry_run=False)
        predictor.save_space()

        logger.info("AutoGluon training completed successfully")
        return evaluate_dict

    except Exception as exc:
        logger.exception(
            "run_autogluon failed: %s: %s", type(exc).__name__, exc
        )
        return {}


def main(
    years: list[int | tuple[int, ...]],
    run_autogluon_flag: bool = True,
    run_mymodels_flag: bool = True,
    model_names: Optional[list[str]] = None,
    random_state: int = 42,
) -> None:
    """Run complete experiment pipeline for specified years.

    Args:
        years: List of years to process. Can mix integers (single years)
               and tuples (year ranges).
        run_autogluon_flag: Whether to run AutoGluon training.
        run_mymodels_flag: Whether to run MyModels training.
        model_names: List of model names for MyModels (if None, uses defaults).
        random_state: Random seed for reproducibility.
    """
    if model_names is None:
        model_names = ["lgbc"]

    # =============================================================================================
    # Load and preprocess data
    logger.info("Loading data...")
    data = pd.read_csv("data/GSE/data.csv", encoding="utf-8")

    data = filter_by_coordinate_uncertainty(data, max_uncertainty=15.0)
    data = filter_by_year(data, year_range=(2017, 2024))
    data = remove_empty_records(data)
    data = filter_species_by_threshold(data, min_records_per_year=200)
    data = filter_species_by_list(data)

    stats = describe_data(data, show_crosstab=False)
    print(stats)
    print(data)
    # =============================================================================================

    # =============================================================================================
    # Process each year
    for year in years:
        # Determine year name for directory
        if isinstance(year, int):
            input_data = data[data["year"] == year]
            year_name = str(year)
        elif isinstance(year, tuple):
            input_data = data[data["year"].isin(year)]
            year_name = f"{year[0]}-{year[-1]}"
        else:
            logger.warning("Invalid year format: %s", year)
            continue

        # Remove duplicate geographic records
        input_data = input_data.drop_duplicates(
            subset=["species", "latitude", "longitude"]
        )

        logger.info("Processing year %s with %d records", year_name, len(input_data))

        # Create base results directory
        base_results_dir = Path(f"Results/{year_name}/")

        # Sample input_data for debugging
        # input_data = input_data.sample(200)

        # Run AutoGluon if flag is set
        if run_autogluon_flag:
            logger.info("Starting AutoGluon training for year %s", year_name)
            run_autogluon(
                input_data=input_data,
                results_dir=base_results_dir,
                y_name="species",
                random_state=random_state,
            )

        # Run MyModels if flag is set
        if run_mymodels_flag:
            for model_name in model_names:
                logger.info(
                    "Starting MyModels training for %s (year %s)",
                    model_name,
                    year_name,
                )
                run_mymodels(
                    input_data=input_data,
                    results_dir=base_results_dir,
                    model_name=model_name,
                    y_name="species",
                    random_state=random_state,
                    # trials=50
                )
    # =============================================================================================



if __name__ == "__main__":
    YEARS: list[int | tuple[int, ...]] = [
        2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024,
        # (2022, 2023, 2024),
        # (2020, 2021, 2022, 2023, 2024),
    ]

    main(
        years=YEARS,
        run_autogluon_flag=True,
        run_mymodels_flag=True,
        model_names=["lgbc", ],
        random_state=42,
    )
