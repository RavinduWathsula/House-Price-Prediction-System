"""Model training and serialization module for EstatePredict AI.

Manages training regression models with Scikit-learn and saving/loading
trained model artifacts using Joblib.
"""

from pathlib import Path
from typing import Any, Union
import logging

import joblib

logger = logging.getLogger(__name__)


def train_model(
    X_train: Any,
    y_train: Any,
    model_type: str = "random_forest",
) -> Any:
    """Train a regression model on the preprocessed training data.

    Args:
        X_train: Training feature matrix.
        y_train: Training target values.
        model_type: Identifier for the regression algorithm to train.

    Returns:
        A fitted Scikit-learn estimator or pipeline.

    Raises:
        ValueError: If `X_train` or `y_train` is None.
        NotImplementedError: Implementation pending model training phase.
    """
    if X_train is None or y_train is None:
        raise ValueError("Training features and target cannot be None.")
    logger.info("Requested model training for model_type='%s'.", model_type)
    raise NotImplementedError("train_model() is not implemented yet.")


def save_model(model: Any, file_path: Union[str, Path]) -> None:
    """Persist a trained model artifact to disk using Joblib.

    Args:
        model: Trained model or Scikit-learn pipeline.
        file_path: Destination file path (e.g., `models/house_price_model.joblib`).

    Raises:
        ValueError: If `model` is None.
        RuntimeError: If saving the model fails.
    """
    if model is None:
        raise ValueError("Cannot save a None model.")

    path = Path(file_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path)
        logger.info("Model saved successfully to %s", path)
    except Exception as exc:
        logger.error("Failed to save model to '%s': %s", path, exc)
        raise RuntimeError(f"Failed to save model to '{path}': {exc}") from exc


def load_model(file_path: Union[str, Path]) -> Any:
    """Load a previously saved model artifact from disk using Joblib.

    Args:
        file_path: Path to the saved model file.

    Returns:
        The loaded model object.

    Raises:
        FileNotFoundError: If the model file does not exist.
        RuntimeError: If loading the model fails.
    """
    path = Path(file_path)
    if not path.exists():
        logger.error("Model file not found: %s", path)
        raise FileNotFoundError(f"Model file not found: {path}")

    try:
        model = joblib.load(path)
        logger.info("Model loaded successfully from %s", path)
        return model
    except Exception as exc:
        logger.error("Failed to load model from '%s': %s", path, exc)
        raise RuntimeError(f"Failed to load model from '{path}': {exc}") from exc
