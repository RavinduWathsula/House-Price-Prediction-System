"""Model loading, persistence verification, and inference module for EstatePredict AI.

Provides safe Joblib loading for the complete fitted preprocessing +
LinearRegression `Pipeline`, graceful handling of missing or corrupted model
artifacts, metadata loading, strict input validation, and leak-free inference
without ever refitting the model.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import json
import logging
import pickle

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


class ModelNotFoundError(FileNotFoundError):
    """Raised when a required serialized model or metadata file does not exist."""


class CorruptedModelError(RuntimeError):
    """Raised when a saved model or metadata file is unreadable, corrupted, or invalid."""


def _validate_fitted_pipeline(model: Any) -> Pipeline:
    """Verify that the loaded artifact is a fitted Scikit-learn Pipeline."""
    if not isinstance(model, Pipeline):
        raise CorruptedModelError(
            f"Expected a Scikit-learn Pipeline artifact, but loaded '{type(model).__name__}'."
        )
    if not hasattr(model, "predict"):
        raise CorruptedModelError("Loaded Pipeline does not expose a `predict()` method.")
    if "preprocessor" not in model.named_steps or "regressor" not in model.named_steps:
        raise CorruptedModelError(
            "Loaded Pipeline is missing required 'preprocessor' or 'regressor' steps."
        )
    regressor = model.named_steps["regressor"]
    if not hasattr(regressor, "coef_") or not hasattr(regressor, "intercept_"):
        raise CorruptedModelError(
            "Loaded Pipeline's LinearRegression estimator is not fitted."
        )
    return model


def load_trained_pipeline(model_path: Union[str, Path]) -> Pipeline:
    """Safely load a fitted preprocessing + LinearRegression Pipeline from disk.

    Checks that the file exists, is non-empty, deserializes cleanly with Joblib,
    and contains a valid fitted Scikit-learn Pipeline.

    Args:
        model_path: Path to the saved `.joblib` model file (typically in `models/`).

    Returns:
        Fitted Scikit-learn `Pipeline`.

    Raises:
        ModelNotFoundError: If the model file does not exist.
        CorruptedModelError: If the file is empty, unreadable, corrupted, or not a
            valid fitted Pipeline.
    """
    path = Path(model_path)

    if not path.exists():
        logger.error("Model artifact not found: %s", path)
        raise ModelNotFoundError(
            f"Trained model file not found at '{path}'. "
            "Run `python main.py` to train and save the model first."
        )

    if not path.is_file():
        logger.error("Model path is not a file: %s", path)
        raise CorruptedModelError(f"Expected a model file, but '{path}' is not a regular file.")

    if path.stat().st_size == 0:
        logger.error("Model file is empty (0 bytes): %s", path)
        raise CorruptedModelError(
            f"Model file '{path}' is empty (0 bytes) and appears corrupted."
        )

    try:
        loaded_obj = joblib.load(path)
    except (EOFError, KeyError, ValueError, OSError, pickle.UnpicklingError) as exc:
        logger.error("Corrupted or unreadable model file '%s': %s", path, exc)
        raise CorruptedModelError(
            f"Model file '{path}' is corrupted or incompatible: {exc}"
        ) from exc
    except Exception as exc:
        logger.error("Unexpected error loading model '%s': %s", path, exc)
        raise CorruptedModelError(
            f"Failed to load model from '{path}': {exc}"
        ) from exc

    pipeline = _validate_fitted_pipeline(loaded_obj)
    logger.info("Successfully loaded and verified fitted Pipeline from %s", path)
    return pipeline


def load_model_metadata(metadata_path: Union[str, Path]) -> Dict[str, Any]:
    """Load and validate the saved JSON model metadata sidecar.

    Args:
        metadata_path: Path to `models/linear_regression_metadata.json`.

    Returns:
        Parsed metadata dictionary.

    Raises:
        ModelNotFoundError: If the metadata file does not exist.
        CorruptedModelError: If the JSON file is empty or malformed.
    """
    path = Path(metadata_path)
    if not path.exists():
        logger.error("Model metadata file not found: %s", path)
        raise ModelNotFoundError(f"Model metadata file not found at '{path}'.")

    if not path.is_file() or path.stat().st_size == 0:
        raise CorruptedModelError(f"Model metadata file '{path}' is empty or invalid.")

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        logger.error("Corrupted JSON metadata at '%s': %s", path, exc)
        raise CorruptedModelError(f"Model metadata JSON at '{path}' is corrupted: {exc}") from exc
    except Exception as exc:
        raise CorruptedModelError(f"Failed to read metadata from '{path}': {exc}") from exc

    if not isinstance(data, dict):
        raise CorruptedModelError(f"Model metadata at '{path}' must be a JSON object.")

    return data


def load_prediction_bundle(
    model_path: Union[str, Path],
    metadata_path: Union[str, Path],
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Load both the fitted Pipeline and its accompanying metadata JSON."""
    pipeline = load_trained_pipeline(model_path)
    metadata = load_model_metadata(metadata_path)
    return pipeline, metadata


def validate_input_features(
    input_data: Union[Dict[str, Any], pd.DataFrame],
    expected_features: List[str],
    numeric_features: Optional[List[str]] = None,
    categorical_features: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Validate new property inputs and align them with the training feature schema.

    Ensures new property inputs pass through the exact same column order and
    data types expected by the saved `ColumnTransformer` inside the Pipeline.

    Args:
        input_data: Single-property dictionary or multi-row DataFrame.
        expected_features: Ordered list of input feature names used during training.
        numeric_features: Optional list of numerical feature names to coerce safely.
        categorical_features: Optional list of categorical feature names to cast to object.

    Returns:
        Validated pandas DataFrame aligned to `expected_features`.

    Raises:
        TypeError: If `input_data` is neither a dict nor a DataFrame.
        ValueError: If `expected_features` is empty, input is empty, or required
            features are missing.
    """
    if not expected_features:
        raise ValueError("`expected_features` cannot be empty.")

    if isinstance(input_data, dict):
        df = pd.DataFrame([input_data])
    elif isinstance(input_data, pd.DataFrame):
        if input_data.empty:
            raise ValueError("Input DataFrame for prediction cannot be empty.")
        df = input_data.copy()
    else:
        raise TypeError("`input_data` must be a dictionary or a pandas DataFrame.")

    missing = [feat for feat in expected_features if feat not in df.columns]
    if missing:
        raise ValueError(f"Missing required input features: {', '.join(missing)}")

    aligned = df[expected_features].copy()

    for col in numeric_features or []:
        if col in aligned.columns:
            aligned[col] = pd.to_numeric(aligned[col], errors="coerce")

    for col in categorical_features or []:
        if col in aligned.columns:
            aligned[col] = aligned[col].where(
                aligned[col].isna(), aligned[col].astype(str)
            ).astype("object")

    return aligned


def predict_house_price(
    model: Pipeline,
    input_data: Dict[str, Any],
    expected_features: List[str],
    numeric_features: Optional[List[str]] = None,
    categorical_features: Optional[List[str]] = None,
) -> float:
    """Predict a single house price using the loaded fitted Pipeline without refitting.

    Args:
        model: Loaded fitted Scikit-learn `Pipeline`.
        input_data: Dictionary of property attributes for one property.
        expected_features: Ordered feature names expected by the pipeline.
        numeric_features: Optional list of numeric feature names.
        categorical_features: Optional list of categorical feature names.

    Returns:
        Predicted house price as a finite Python `float`.

    Raises:
        CorruptedModelError: If `model` is not a valid fitted Pipeline.
        ValueError: If inputs are invalid or prediction is non-finite.
        RuntimeError: If inference fails unexpectedly.
    """
    pipeline = _validate_fitted_pipeline(model)
    input_df = validate_input_features(
        input_data,
        expected_features=expected_features,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )

    try:
        # Inference ONLY: never call fit() or fit_transform() during user predictions
        prediction = float(pipeline.predict(input_df)[0])
    except Exception as exc:
        logger.error("Prediction failed: %s", exc)
        raise RuntimeError(f"House price prediction failed: {exc}") from exc

    if not np.isfinite(prediction):
        raise ValueError(f"Model produced a non-finite prediction: {prediction}")

    return prediction


def predict_batch(
    model: Pipeline,
    input_df: pd.DataFrame,
    expected_features: List[str],
    numeric_features: Optional[List[str]] = None,
    categorical_features: Optional[List[str]] = None,
) -> np.ndarray:
    """Predict house prices for multiple properties without refitting the pipeline."""
    pipeline = _validate_fitted_pipeline(model)
    aligned_df = validate_input_features(
        input_df,
        expected_features=expected_features,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )

    try:
        preds = np.asarray(pipeline.predict(aligned_df), dtype=float)
    except Exception as exc:
        logger.error("Batch prediction failed: %s", exc)
        raise RuntimeError(f"Batch prediction failed: {exc}") from exc

    if not np.all(np.isfinite(preds)):
        raise ValueError("Model produced non-finite predictions during batch inference.")

    return preds


def verify_model_persistence(
    fitted_pipeline: Pipeline,
    sample_X: pd.DataFrame,
    model_path: Union[str, Path],
    rtol: float = 1e-9,
    atol: float = 1e-9,
) -> Dict[str, Any]:
    """Verify that a saved and reloaded Pipeline produces identical predictions.

    Args:
        fitted_pipeline: In-memory fitted Pipeline before saving.
        sample_X: Sample feature DataFrame (e.g., first rows of `X_test`).
        model_path: Path where the Pipeline was saved with Joblib.
        rtol: Relative tolerance for `np.allclose`.
        atol: Absolute tolerance for `np.allclose`.

    Returns:
        Dictionary with `consistent` (bool), `sample_size`, and `max_abs_diff`.

    Raises:
        RuntimeError: If predictions before saving and after loading diverge.
    """
    if sample_X is None or sample_X.empty:
        raise ValueError("`sample_X` must be a non-empty DataFrame for persistence verification.")

    preds_before = np.asarray(fitted_pipeline.predict(sample_X), dtype=float)
    reloaded_pipeline = load_trained_pipeline(model_path)
    preds_after = np.asarray(reloaded_pipeline.predict(sample_X), dtype=float)

    max_abs_diff = float(np.max(np.abs(preds_before - preds_after)))
    is_consistent = bool(np.allclose(preds_before, preds_after, rtol=rtol, atol=atol))

    if not is_consistent:
        raise RuntimeError(
            f"Persistence verification failed: predictions before saving and after loading "
            f"differed (max_abs_diff={max_abs_diff})."
        )

    logger.info(
        "Model persistence verified across %d sample(s): predictions match (max_abs_diff=%.3e).",
        len(sample_X),
        max_abs_diff,
    )
    return {
        "consistent": is_consistent,
        "sample_size": int(len(sample_X)),
        "max_abs_diff": max_abs_diff,
    }
