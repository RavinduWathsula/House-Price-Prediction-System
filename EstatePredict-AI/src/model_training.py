"""Model training and serialization module for EstatePredict AI.

Builds, trains, and persists the main Scikit-learn `LinearRegression` model
bundled together with the unfitted `ColumnTransformer` preprocessing pipeline
so that training and inference always apply identical transformations with
zero data leakage.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import json
import logging
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


def build_linear_regression_pipeline(preprocessor: ColumnTransformer) -> Pipeline:
    """Combine the preprocessing ColumnTransformer and LinearRegression in one Pipeline.

    Keeping preprocessing and the estimator inside a single Scikit-learn
    `Pipeline` ensures that:
        1. All imputation, scaling, and encoding parameters are learned strictly
           from `X_train` during `pipeline.fit(X_train, y_train)`.
        2. New property inputs passed to `pipeline.predict(...)` automatically
           receive the exact same transformations.

    Args:
        preprocessor: Unfitted `ColumnTransformer` created by `src/preprocessing.py`.

    Returns:
        Unfitted Scikit-learn `Pipeline`.

    Raises:
        TypeError: If `preprocessor` is not a `ColumnTransformer`.
    """
    if not isinstance(preprocessor, ColumnTransformer):
        raise TypeError("Expected `preprocessor` to be a Scikit-learn ColumnTransformer.")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )
    logger.info("Constructed Scikit-learn Pipeline: ColumnTransformer -> LinearRegression.")
    return pipeline


def extract_model_coefficients(
    fitted_pipeline: Pipeline,
    top_n: int = 15,
) -> Dict[str, Any]:
    """Extract the learned intercept and feature coefficients from a fitted pipeline.

    Args:
        fitted_pipeline: Fitted Pipeline containing `'preprocessor'` and `'regressor'`.
        top_n: Number of largest-magnitude coefficients to highlight.

    Returns:
        Dictionary with `intercept`, `total_transformed_features`, and
        `top_coefficients` (list of `{feature, coefficient}` dicts).
    """
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    regressor = fitted_pipeline.named_steps["regressor"]

    if not hasattr(regressor, "coef_") or not hasattr(regressor, "intercept_"):
        raise ValueError("The LinearRegression pipeline has not been fitted yet.")

    try:
        feature_names = preprocessor.get_feature_names_out().tolist()
    except Exception:
        feature_names = [f"feature_{i}" for i in range(len(regressor.coef_))]

    coefs = np.asarray(regressor.coef_, dtype=float).ravel()
    coef_pairs = [
        {"feature": str(name), "coefficient": round(float(val), 4)}
        for name, val in zip(feature_names, coefs)
    ]
    coef_pairs_sorted = sorted(
        coef_pairs, key=lambda item: abs(item["coefficient"]), reverse=True
    )

    return {
        "intercept": round(float(regressor.intercept_), 4),
        "total_transformed_features": len(feature_names),
        "top_coefficients": coef_pairs_sorted[:top_n],
    }


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    preprocessor: ColumnTransformer,
    X_test: Optional[pd.DataFrame] = None,
    y_test: Optional[pd.Series] = None,
    feature_selection: Optional[Dict[str, Any]] = None,
    split_info: Optional[Dict[str, Any]] = None,
    target_column: Optional[str] = None,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Train the Linear Regression Pipeline on training data and evaluate on test data.

    Fits strictly on `(X_train, y_train)`. If `(X_test, y_test)` are provided,
    computes real held-out test metrics without ever fitting on test data.

    Args:
        X_train: Training feature DataFrame.
        y_train: Training target Series.
        preprocessor: Unfitted `ColumnTransformer`.
        X_test: Optional held-out testing feature DataFrame.
        y_test: Optional held-out testing target Series.
        feature_selection: Optional feature-selection summary dict from `src/preprocessing.py`.
        split_info: Optional split metadata dict from `src/preprocessing.py`.
        target_column: Optional target column name for metadata logging.

    Returns:
        Tuple `(fitted_pipeline, training_info)`.

    Raises:
        ValueError: If training inputs are empty or mismatched.
        RuntimeError: If model fitting or test evaluation fails.
    """
    print("=" * 72)
    print("MODEL TRAINING – SCIKIT-LEARN LINEAR REGRESSION PIPELINE")
    print("=" * 72)

    # Step 1: Validate inputs
    print("[1/4] Validating training dataset and preprocessing pipeline...")
    if not isinstance(X_train, pd.DataFrame) or X_train.empty:
        raise ValueError("`X_train` must be a non-empty pandas DataFrame.")
    if y_train is None or len(y_train) == 0:
        raise ValueError("`y_train` must be non-empty.")
    if len(X_train) != len(y_train):
        raise ValueError("`X_train` and `y_train` must have the same number of rows.")

    # Step 2: Build integrated Pipeline
    print("[2/4] Building integrated Pipeline (ColumnTransformer + LinearRegression)...")
    pipeline = build_linear_regression_pipeline(preprocessor)

    # Step 3: Fit strictly on training data
    print(f"[3/4] Fitting Linear Regression on {len(X_train):,} training records...")
    start_time = time.perf_counter()
    try:
        pipeline.fit(X_train, y_train)
    except Exception as exc:
        logger.error("Model training failed: %s", exc)
        raise RuntimeError(f"Linear Regression training failed: {exc}") from exc
    elapsed_seconds = round(time.perf_counter() - start_time, 4)
    logger.info("Linear Regression Pipeline fitted in %.4f seconds.", elapsed_seconds)

    # Step 4: Extract learned parameters & real train/test metrics
    print(f"[4/4] Training completed in {elapsed_seconds:.4f}s. Recording training info...")
    coef_summary = extract_model_coefficients(pipeline)

    try:
        y_train_pred = pipeline.predict(X_train)
        train_metrics = {
            "mae": round(float(mean_absolute_error(y_train, y_train_pred)), 4),
            "mse": round(float(mean_squared_error(y_train, y_train_pred)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_train, y_train_pred))), 4),
            "r2": round(float(r2_score(y_train, y_train_pred)), 4),
        }
    except Exception as exc:
        logger.error("Failed to compute training metrics: %s", exc)
        raise RuntimeError(f"Failed to compute training metrics: {exc}") from exc

    test_metrics: Optional[Dict[str, float]] = None
    if X_test is not None and y_test is not None:
        if len(X_test) != len(y_test):
            raise ValueError("`X_test` and `y_test` must have the same number of rows.")
        try:
            y_test_pred = pipeline.predict(X_test)
            test_metrics = {
                "mae": round(float(mean_absolute_error(y_test, y_test_pred)), 4),
                "mse": round(float(mean_squared_error(y_test, y_test_pred)), 4),
                "rmse": round(float(np.sqrt(mean_squared_error(y_test, y_test_pred))), 4),
                "r2": round(float(r2_score(y_test, y_test_pred)), 4),
            }
            print(
                f"      Test Set Evaluation ({len(X_test):,} rows): "
                f"R2={test_metrics['r2']:.4f} | RMSE={test_metrics['rmse']:,.2f} | "
                f"MAE={test_metrics['mae']:,.2f}"
            )
        except Exception as exc:
            logger.error("Failed to evaluate model on test set: %s", exc)
            raise RuntimeError(f"Failed to evaluate model on test set: {exc}") from exc

    training_info: Dict[str, Any] = {
        "model_name": "LinearRegression",
        "sklearn_version": sklearn.__version__,
        "training_date": datetime.now(timezone.utc).isoformat(),
        "training_duration_seconds": elapsed_seconds,
        "dataset_info": {
            "target_column": target_column,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)) if X_test is not None else 0,
            "test_size": split_info.get("test_size") if split_info else None,
            "random_state": split_info.get("random_state") if split_info else None,
        },
        "currency": "Dataset Currency (specify in pipeline config)",
        "target_price_unit": "Original dataset price units",
        "feature_names": {
            "input_features": X_train.columns.tolist(),
            "numeric_features": (
                feature_selection.get("numeric_features", []) if feature_selection else []
            ),
            "categorical_features": (
                feature_selection.get("categorical_features", []) if feature_selection else []
            ),
        },
        "learned_parameters": coef_summary,
        "evaluation_metrics": {
            "train": train_metrics,
            "test": test_metrics,
        },
    }

    print("=" * 72)
    return pipeline, training_info


def save_model(model: Any, file_path: Union[str, Path]) -> Path:
    """Persist a trained Scikit-learn Pipeline to disk using Joblib.

    Args:
        model: Trained Pipeline or estimator.
        file_path: Destination file path (e.g., `models/linear_regression_pipeline.joblib`).

    Returns:
        Path to the saved model artifact.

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
        logger.info("Saved trained pipeline to %s", path)
        return path
    except Exception as exc:
        logger.error("Failed to save model to '%s': %s", path, exc)
        raise RuntimeError(f"Failed to save model to '{path}': {exc}") from exc


def load_model(file_path: Union[str, Path]) -> Any:
    """Load a previously saved Scikit-learn Pipeline from disk using Joblib.

    Args:
        file_path: Path to the saved `.joblib` artifact.

    Returns:
        Loaded Pipeline object.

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
        logger.info("Loaded trained pipeline from %s", path)
        return model
    except Exception as exc:
        logger.error("Failed to load model from '%s': %s", path, exc)
        raise RuntimeError(f"Failed to load model from '{path}': {exc}") from exc


def save_training_metadata(
    training_info: Dict[str, Any],
    file_path: Union[str, Path],
) -> Path:
    """Save training metadata (features, split config, coefficients, metrics) as JSON.

    Args:
        training_info: Dictionary returned by `train_model()`.
        file_path: Destination JSON path (e.g., `models/linear_regression_metadata.json`).

    Returns:
        Path to the saved JSON metadata file.

    Raises:
        ValueError: If `training_info` is empty.
        RuntimeError: If writing the JSON file fails.
    """
    if not training_info:
        raise ValueError("`training_info` cannot be empty.")

    path = Path(file_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(training_info, indent=2), encoding="utf-8")
        logger.info("Saved training metadata to %s", path)
        return path
    except Exception as exc:
        logger.error("Failed to save training metadata to '%s': %s", path, exc)
        raise RuntimeError(f"Failed to save training metadata to '{path}': {exc}") from exc
