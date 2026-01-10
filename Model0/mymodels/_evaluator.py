"""Evaluator module for machine learning models.

This module provides functionality for evaluating machine learning models,
computing various metrics, and visualizing results.
"""
import logging
import numpy as np
import pandas as pd
from sklearn.base import is_classifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import cohen_kappa_score

from ._utils import validate_pipeline


def _get_accuracy_for_classification_task(y, y_pred, eval_metric=None):
    """Calculate classification accuracy metrics.
    
    Computes accuracy, precision, recall, F1, and other metrics for classification predictions.
    
    Args:
        y: Actual target values.
        y_pred: Predicted target values.vcvc
        eval_metric: Optional dictionary of additional evaluation metrics to apply.
            Each key should be a metric name and value a callable that accepts y and y_pred.
            
    Returns:
        dict: Dictionary of classification metrics.
    """
    # Determine if it's binary or multi-class based on unique classes in y
    unique_classes = np.unique(y)
    n_classes = len(unique_classes)

    # The major metrics for classification
    accuracy_dict = {
        "Overall Accuracy": float(accuracy_score(y, y_pred)),
        "Kappa": float(cohen_kappa_score(y, y_pred)),
        "Precision (Macro)": float(precision_score(y, y_pred, average="macro", zero_division=0)),
        "Recall (Macro)": float(recall_score(y, y_pred, average="macro", zero_division=0)),
        "F1 (Macro)": float(f1_score(y, y_pred, average="macro", zero_division=0)),
    }
    
    # Add per-class F1 scores for multi-class classification
    if n_classes > 2:
        per_class_f1 = f1_score(y, y_pred, average=None, zero_division=0)
        for cls, f1_val in zip(unique_classes, per_class_f1):
            accuracy_dict[f"F1 (Class {cls})"] = float(f1_val)

    # The user-defined evaluation metrics
    if eval_metric is not None:
        for _key, _metric in eval_metric.items():
            try:
                result = _metric(y, y_pred)
                # Ensure result is numeric and can be serialized to JSON
                accuracy_dict[_key] = float(result)
            except Exception as e:
                logging.warning("Error computing metric '%s': %s", _key, str(e))
                accuracy_dict[_key] = None

    return accuracy_dict



class MyEvaluator:
    """Class for evaluating machine learning models.

    This class handles the evaluation of machine learning models, computing various 
    accuracy metrics (R², RMSE, MAE, F1, Kappa, etc.), visualizing actual vs predicted values, 
    and saving/printing results.
    """

    def __init__(
            self,
            optimized_estimator,
            optimized_dataset,
            optimized_data_engineer_pipeline: Pipeline | None = None,
            output = None
        ):
        """Initialize the evaluator.

        Args:
            optimized_dataset: Dataset containing the train and test data.
            optimized_estimator: Trained estimator to evaluate.
            optimized_data_engineer_pipeline: Optional data engineering pipeline to transform data.
            output: The output object.

        Attributes:
            optimized_dataset (MyDataLoader): Dataset containing train and test splits.
            optimized_estimator (MyEstimator): Trained estimator to evaluate.
            optimized_data_engineer_pipeline (Pipeline | None): Data engineering pipeline.
            optimal_model_object: The actual model object from optimized_estimator.
            show_train (bool): Whether to show training set evaluation. Set in evaluate().
            eval_metric (dict | None): Custom evaluation metrics. Set in evaluate().
            _x_train: Training features.
            _x_test: Test features.
            _y_train: Training target values.
            _y_test: Test target values.
            _y_train_pred: Predicted training target values.
            _y_test_pred: Predicted test target values.
            accuracy_dict (dict): Stores evaluation results after calling evaluate().
        """

        # Validate and initialize
        self.optimized_data_engineer_pipeline = validate_pipeline(
            optimized_data_engineer_pipeline, allow_none=True
        )
        if self.optimized_data_engineer_pipeline is None:
            logging.warning("No data engineering will be implemented, the raw data will be used.")
        
        self.optimized_dataset = optimized_dataset
        self.optimized_estimator = optimized_estimator
        self.optimal_model_object = self.optimized_estimator.optimal_model_object
        self.output = output

        # Initialize attributes to be set in evaluate()
        self.show_train = False
        self.eval_metric = None
        self.accuracy_dict = {}

        # Private attributes for data
        self._x_train = None
        self._x_test = None
        self._y_train = None
        self._y_test = None
        self._y_test_pred = None
        self._y_train_pred = None


    def evaluate(
            self,
            show_train: bool,
            eval_metric: dict | None = None,
        ):
        """Evaluate the model on test and training data.
        
        Performs model evaluation by computing accuracy metrics for the optimized model.
        
        Args:
            show_train (bool): Whether to show the training set evaluation results.
            eval_metric (dict | None): Custom evaluation metrics to use.
                It must be None or a dictionary where each key is a metric name and
                each value is a callable function that takes y_true and y_pred as arguments.
                
        Returns:
            dict: Dictionary containing evaluation results.
        """

        # Assert show_train is boolean
        assert isinstance(show_train, bool), "show_train must be a boolean"

        # Assert eval_metric is a dictionary and every item inside is callable
        if eval_metric is not None:
            assert isinstance(eval_metric, dict), "eval_metric must be a dictionary"
            for key, metric in eval_metric.items():
                assert callable(metric), f"Metric '{key}' in eval_metric must be callable"

        # Initialize the variables
        self.show_train = show_train
        self.eval_metric = eval_metric
        self.accuracy_dict = {}

        # Get the test and train data (use copy for y data to preserve originals for mapping)
        self._x_train = self.optimized_dataset.x_train
        self._x_test = self.optimized_dataset.x_test
        self._y_train = self.optimized_dataset.y_train.copy()
        self._y_test = self.optimized_dataset.y_test.copy()

        # Transform X data
        if self.optimized_data_engineer_pipeline is not None:
            self._x_test = self.optimized_data_engineer_pipeline.transform(self._x_test)
            self._x_train = self.optimized_data_engineer_pipeline.transform(self._x_train)

        # Get the optimal model object
        self.optimal_model_object = self.optimized_estimator.optimal_model_object

        # Predict
        # For CatBoost, we need to flatten the data if the dimension is 2
        self._y_test_pred = pd.Series(
            np.array(self.optimal_model_object.predict(self._x_test)).flatten()
        )
        self._y_train_pred = pd.Series(
            np.array(self.optimal_model_object.predict(self._x_train)).flatten()
        )

        # Trans the y data to the original label, for classification tasks
        _y_mapping_dict = self.optimized_dataset.y_mapping_dict
        if _y_mapping_dict is not None:
            # Inverse the mapping dict (value → key)
            _inverse_mapping = {v: k for k, v in _y_mapping_dict.items()}
            self._y_test = self._y_test.map(lambda x: _inverse_mapping.get(x, x))
            self._y_test_pred = self._y_test_pred.map(lambda x: _inverse_mapping.get(x, x))
            self._y_train = self._y_train.map(lambda x: _inverse_mapping.get(x, x))
            self._y_train_pred = self._y_train_pred.map(lambda x: _inverse_mapping.get(x, x))

        # Evaluate the model
        self._evaluate_model()

        # Output results
        if self.output:
            self.output.output_evaluation(accuracy_dict=self.accuracy_dict)

        return self.accuracy_dict



    def _evaluate_model(self):
        """Evaluate the optimized model on test and optionally training data.
        
        Predicts on test and training data (if show_train is True) and calculates accuracy metrics.
        Results are stored in self.accuracy_dict['model'] and also printed to console.
        """

        # Initialize model accuracy dictionary
        self.accuracy_dict["model"] = {}

        # Evaluate on the test data
        if is_classifier(self.optimal_model_object):
            self.accuracy_dict["model"]["test"] = _get_accuracy_for_classification_task(
                self._y_test, self._y_test_pred, self.eval_metric
            )

        # Evaluate on the training data
        if self.show_train:
            if is_classifier(self.optimal_model_object):
                self.accuracy_dict["model"]["train"] = _get_accuracy_for_classification_task(
                    self._y_train, self._y_train_pred, self.eval_metric
                )
