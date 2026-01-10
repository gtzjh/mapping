"""Data loading utilities for machine learning models.

This module provides functionality for loading, preprocessing, and splitting datasets
for machine learning tasks, with support for categorical target encoding.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from ._utils import label_y


class MyDataLoader:
    """Load and split data for model training and testing.
    
    Args:
        input_data (pd.DataFrame):
            The input dataset as a pandas DataFrame.
        y (str or int):
            The column name or index of the target/dependent variable.
        x_list (list or tuple):
            List of column names or indices of the feature/independent variables.
        test_ratio (float, optional):
            Proportion of data to use for testing. Defaults to 0.3.
        random_state (int, optional):
            Seed for random number generation in train_test_split. Defaults to 0.
        stratify (bool, optional):
            Whether to maintain class distribution in train/test splits.
            Strongly recommended for imbalanced datasets. Defaults to False.
    
    Attributes:
        x_train (pd.DataFrame): Training features DataFrame.
        x_test (pd.DataFrame): Testing features DataFrame.
        y_train (pd.Series): Training target Series.
        y_test (pd.Series): Testing target Series.
        y_mapping_dict (dict):
            Dictionary mapping original categories to encoded integers (if applicable).
    """

    def __init__(
            self,
            input_data: pd.DataFrame,
            y: str | int,
            x_list: list[str | int] | tuple[str | int],
            test_ratio: float = 0.3,
            random_state: int = 0,
            stratify: bool = False
        ):
        # Check input types first
        if not isinstance(input_data, pd.DataFrame):
            raise TypeError("input_data must be a pandas DataFrame")

        self.input_data = input_data.copy(deep=True)
        self.y = y
        self.x_list = x_list
        self.test_ratio = test_ratio
        self.random_state = random_state
        self.stratify = stratify

        # Initialize attributes
        self.x_train = None
        self.x_test = None
        self.y_train = None
        self.y_test = None
        self.y_mapping_dict = None

        # Validate input parameters
        self._check_input()

    def _check_input(self):
        """Validate all input parameters.
        
        Ensures that all provided parameters meet the required specifications.
        
        Raises:
            TypeError: If parameters have incorrect types.
            ValueError: If parameter values are out of valid range.
            KeyError: If specified columns don't exist in input_data.
        """
        # Validate y parameter
        if not isinstance(self.y, (str, int)):
            raise TypeError("y must be either a string or int")
        
        if isinstance(self.y, str) and self.y not in self.input_data.columns:
            raise KeyError(f"Column '{self.y}' not found in input_data")
        elif isinstance(self.y, int) and self.y >= len(self.input_data.columns):
            raise ValueError("y index out of range")

        # Validate x_list parameter
        if not isinstance(self.x_list, (list, tuple)) or len(self.x_list) == 0:
            raise ValueError("x_list must be a non-empty list or tuple")

        # Check x_list column/index validity
        if isinstance(self.x_list[0], str):
            missing = [col for col in self.x_list if col not in self.input_data.columns]
            if missing:
                raise KeyError(f"Columns {missing} not found in input_data")
        elif isinstance(self.x_list[0], int):
            max_idx = len(self.input_data.columns)
            if any(i < 0 or i >= max_idx for i in self.x_list):
                raise ValueError("x_list indices out of range")

        # Validate other parameters
        if not (isinstance(self.test_ratio, float) and 0 < self.test_ratio <= 1):
            raise ValueError("test_ratio must be a float in (0, 1]")
        
        if not isinstance(self.random_state, int):
            raise TypeError("random_state must be an integer")
        
        if not isinstance(self.stratify, bool):
            raise TypeError("stratify must be a boolean")

    def load(self):
        """Process data and split into training and testing sets.
        
        Returns:
            MyDataLoader: The current instance with populated training and testing data attributes.
            
        Raises:
            ValueError: If missing values are found in target or feature variables.
        """
        # Extract the target variable
        _y_data = None
        if isinstance(self.y, str):
            _y_data = self.input_data.loc[:, self.y]
        elif isinstance(self.y, int):
            _y_data = self.input_data.iloc[:, self.y]

        # Check for missing values in target
        if _y_data.isna().any():
            raise ValueError("Missing values are not allowed in the target variable")

        # Extract the feature variables
        _x_data = None
        if all(isinstance(i, str) for i in self.x_list):
            _x_data = self.input_data.loc[:, list(self.x_list)]
        elif all(isinstance(i, int) for i in self.x_list):
            _x_data = self.input_data.iloc[:, list(self.x_list)]

        # Encode non-numeric target variables and get mapping dictionary
        encoded_y_data, self.y_mapping_dict = label_y(_y_data, verbose=False)

        # Split data into training and testing sets
        self.x_train, self.x_test, self.y_train, self.y_test = train_test_split(
            _x_data,
            encoded_y_data,
            test_size=self.test_ratio,
            random_state=self.random_state,
            shuffle=True,
            stratify=encoded_y_data if self.stratify else None
        )

        return self
