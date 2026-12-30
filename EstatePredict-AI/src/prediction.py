"""Inference and prediction module for EstatePredict AI.

Provides input validation and house price prediction using a trained model.
This module is consumed by the Streamlit UI (`app.py`) and CLI (`main.py`)
to keep ML inference cleanly decoupled from presentation logic.
"""

from typing import Any, Dict, List
import logging

import pandas as pd

logger = logging.getLogger(__name__)


def validate_input_features(
    input_data: Dict[str, Any],
    expected_features: List[str],
) -> pd.DataFrame:
    """Validate raw user input features and convert them to a single-row DataFrame.

    Args:
        input_data: Dictionary of feature names and user-supplied values.
        expected_features: Ordered list of feature names expected by the model.

    Returns:
        A single-row pandas DataFrame aligned with `expected_features`.

    Raises:
        TypeError: If `input_data` is not a dictionary.
        ValueError: If any required feature is missing.
    """
    if not isinstance(input_data, dict):
        raise TypeError("`input_data` must be a dictionary of feature-value pairs.")

    missing = [feat for feat in expected_features if feat not in input_data]
    if missing:
        raise ValueError(f"Missing required input features: {', '.join(missing)}")

    return pd.DataFrame([{feat: input_data[feat] for feat in expected_features}])


def predict_house_price(
    model: Any,
    input_data: Dict[str, Any],
    expected_features: List[str],
) -> float:
    """Predict house price using a trained model and validated input features.

    Args:
        model: Trained regression model or Scikit-learn pipeline.
        input_data: Dictionary of property attributes.
        expected_features: Feature names expected by the model.

    Returns:
        Predicted house price as a float.

    Raises:
        ValueError: If `model` is None or input features are invalid.
        NotImplementedError: Implementation pending trained model integration.
    """
    if model is None:
        raise ValueError("A trained model must be provided for prediction.")

    validate_input_features(input_data, expected_features)
    raise NotImplementedError("predict_house_price() is not implemented yet.")
