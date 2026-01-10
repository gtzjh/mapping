"""Utility functions for the mymodels package.

This module provides common utility functions used across different modules,
including pipeline validation and label encoding.
"""
import pandas as pd
from sklearn.pipeline import Pipeline


def validate_pipeline(pipeline, allow_none=True):
    """Validate that the pipeline is a valid sklearn Pipeline object.
    
    Args:
        pipeline: The pipeline object to validate.
        allow_none (bool): Whether to allow None as a valid value. Defaults to True.
        
    Raises:
        TypeError: If pipeline is not a Pipeline object and not None (when allow_none=True).
        ValueError: If pipeline is None and allow_none=False.
        
    Returns:
        The validated pipeline object.
    """
    if pipeline is not None:
        if not isinstance(pipeline, Pipeline):
            raise TypeError("pipeline must be a sklearn.pipeline.Pipeline object")
    elif not allow_none:
        raise ValueError("pipeline cannot be None")
    return pipeline


def label_y(y_data, verbose=False):
    """Encode non-numeric target variable to integers.
    
    Args:
        y_data (pd.Series): The target variable series to encode.
        verbose (bool, optional): Whether to print encoding mapping information. Defaults to False.
        
    Returns:
        tuple: A tuple containing (encoded_data, mapping_dict),
               where mapping_dict maps original categories to encoded integers.
        
    Raises:
        AssertionError: If y_data is not a pandas Series.
        
    Examples:
        >>> import pandas as pd
        >>> series = pd.Series(['cat', 'dog', 'bird', 'cat'])
        >>> encoded_data, mapping = label_y(series)
        >>> sorted(mapping.items())
        [('bird', 0), ('cat', 1), ('dog', 2)]
    """
    assert isinstance(y_data, pd.Series), "y_data must be a pandas Series"

    # Import inside function as recommended by pylint
    from sklearn.preprocessing import LabelEncoder

    # For regression tasks, y_data is already float
    # Do not encode when y_data is of boolean type or contains 0 and 1
    if (pd.api.types.is_float_dtype(y_data) or
            pd.api.types.is_bool_dtype(y_data) or
            set(y_data) <= {0, 1}):
        return y_data, None

    # Handle categorical/string y_data
    label_encoder = LabelEncoder()
    encoded_y_data = pd.Series(label_encoder.fit_transform(y_data), index=y_data.index)

    # Create mapping dictionary from original categories to encoded values
    y_mapping_dict = dict(zip(label_encoder.classes_, range(len(label_encoder.classes_))))

    if verbose:
        print("Label Encoding Mapping:\n")
        for _original, _encoded in y_mapping_dict.items():
            print(f"  {_original} -> {_encoded}")

    return encoded_y_data, y_mapping_dict


__all__ = ['validate_pipeline', 'label_y']

