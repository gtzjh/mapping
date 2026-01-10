"""Output module for saving and managing model results and artifacts.

This module provides functionality for:
- Saving model evaluation metrics
- Saving optimal parameters
- Saving trained models
"""
from pathlib import Path
import yaml
import pickle
from joblib import dump


def _output_optimal_params(results_dir,
                         optimal_params):
    """Save the optimal parameters to a YAML file.
    """

    assert isinstance(optimal_params, dict), \
        "optimal_params must be a dictionary"

    if not isinstance(results_dir, Path):
        results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    
    with open(results_dir.joinpath("params.yml"), 'w', encoding="utf-8") as file:
        yaml.dump(optimal_params, file)


def _output_optimal_model(results_dir, optimal_model, save_type: str | None = None):
    """Save the optimal model using the recommended export method based on model type.
    
    Different models have different recommended export methods:
    - CatBoost: save_model() method to save in binary format
    - XGBoost: save_model() method to save in binary format  
    - LightGBM: booster_.save_model() method to save in text format
    - Other scikit-learn models: joblib is recommended over pickle
    
    Args:
        optimal_model: The trained model to save
        save_type: String identifier of the model type (e.g., "txt", "cbm")
    """

    # Check if the results_dir is a valid directory
    if not isinstance(results_dir, Path):
        results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    model_path = results_dir.joinpath("optimal_model")
    
    # XGBoost models
    if save_type == "json":
        optimal_model.save_model(f"{model_path}.json")
        
    # LightGBM models
    elif save_type == "txt":
        optimal_model.booster_.save_model(f"{model_path}.txt")
        
    # CatBoost models
    elif save_type == "cbm":
        optimal_model.save_model(f"{model_path}.cbm")
    
    # For scikit-learn based models, use joblib which is more efficient for numpy arrays
    else:
        dump(optimal_model, f"{model_path}.joblib")
        
    # Also save a pickle version for backward compatibility
    with open(results_dir.joinpath("optimal_model.pkl"), 'wb') as file:
        pickle.dump(optimal_model, file)


def _output_evaluation(
        results_dir: str | Path,
        accuracy_dict: dict, 
    ):
    """
    Output the evaluation results to files.

    Args:
        results_dir: The directory to save the evaluation results
        accuracy_dict: The evaluation results
    """

    # Check if the results_dir is a valid directory
    if not isinstance(results_dir, Path):
        results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    assert isinstance(accuracy_dict, dict), \
        "accuracy_dict must be a dictionary"
    
    # Save results to files
    with open(results_dir.joinpath("accuracy.yml"), 'w', encoding = "utf-8") as file:
        yaml.dump(accuracy_dict, file)


class Output:
    """Class for managing model output, saving results, and generating artifacts.
    
    This class provides methods to save evaluation metrics, optimal parameters,
    and trained models to specified directories.
    """
    def __init__(
        self,
        results_dir: str | Path,
        save_optimal_model: bool = False,
    ):
        """Initialize the Output object.
        
        Args:
            results_dir (str or Path, optional): Directory to save results. Defaults to None.
            save_optimal_model (bool, optional): Whether to save the optimal model. Defaults to False.
        """

        assert isinstance(results_dir, (Path, str)), \
            "results_dir must be a valid directory path"
        if isinstance(results_dir, str):
            results_dir = Path(results_dir)
        results_dir.mkdir(parents = True, exist_ok = True)

        self.results_dir = results_dir

        assert isinstance(save_optimal_model, bool), \
            "save_optimal_model must be a boolean"
        
        self.save_optimal_model = save_optimal_model
    

    def output_evaluation(
        self,
        accuracy_dict: dict
    ):
        """Output evaluation metrics to the specified results directory.
        
        Args:
            accuracy_dict (dict): Dictionary containing model evaluation metrics.
        """
        _results_dir = self.results_dir.joinpath("evaluation/")
        _output_evaluation(_results_dir, accuracy_dict)


    def output_optimal_params(
        self,
        optimal_params: dict
    ):
        """Save optimal model parameters to the specified results directory.
        
        Args:
            optimal_params (dict): Dictionary containing the optimal model parameters.
        """
        _results_dir = self.results_dir.joinpath("optimization/")
        _output_optimal_params(_results_dir, optimal_params)

    
    def output_optimal_model(
        self,
        optimal_model: object,
        save_type: str
    ):
        """Save the optimal model to the specified results directory if enabled.
        
        Args:
            optimal_model (object): The optimal model to be saved.
            save_type (str): Format to save the model, e.g., 'joblib' or 'pickle'.
        """
        _results_dir = self.results_dir.joinpath("optimization/")
        if self.save_optimal_model:
            _output_optimal_model(_results_dir, optimal_model, save_type)


__all__ = ['Output']

