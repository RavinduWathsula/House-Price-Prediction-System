"""Feature engineering and preprocessing pipeline for EstatePredict AI.

Handles feature/target separation, train-test splitting, scaling, encoding,
and Scikit-learn ColumnTransformer pipeline construction.
"""

from typing import Any, List, Tuple
import logging

import pandas as pd

logger = logging.getLogger(__name__)


def split_features_and_target(
    df: pd.DataFrame,
    target_column: str,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate predictor features (X) from the target variable (y).

    Args:
        df: Cleaned dataset.
        target_column: Name of the target column to predict.

    Returns:
        A tuple `(X, y)` of features DataFrame and target Series.

    Raises:
        TypeError: If `df` is not a pandas DataFrame.
        KeyError: If `target_column` is missing from `df`.
        NotImplementedError: Implementation pending preprocessing phase.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected `df` to be a pandas DataFrame.")
    if target_column not in df.columns:
        raise KeyError(f"Target column '{target_column}' not found in DataFrame.")
    raise NotImplementedError("split_features_and_target() is not implemented yet.")


def split_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and target into training and testing subsets.

    Args:
        X: Feature matrix.
        y: Target vector.
        test_size: Proportion of the dataset to reserve for testing (0 < test_size < 1).
        random_state: Seed for reproducible splits.

    Returns:
        Tuple `(X_train, X_test, y_train, y_test)`.

    Raises:
        ValueError: If `test_size` is outside the valid range (0, 1).
        NotImplementedError: Implementation pending preprocessing phase.
    """
    if not (0.0 < test_size < 1.0):
        raise ValueError("`test_size` must be strictly between 0 and 1.")
    raise NotImplementedError("split_train_test() is not implemented yet.")


def build_preprocessing_pipeline(
    numeric_features: List[str],
    categorical_features: List[str],
) -> Any:
    """Build a Scikit-learn preprocessing pipeline for numeric and categorical features.

    Args:
        numeric_features: List of numerical column names.
        categorical_features: List of categorical column names.

    Returns:
        An unfitted Scikit-learn ColumnTransformer or Pipeline object.

    Raises:
        ValueError: If both feature lists are empty.
        NotImplementedError: Implementation pending preprocessing phase.
    """
    if not numeric_features and not categorical_features:
        raise ValueError("At least one numeric or categorical feature must be provided.")
    raise NotImplementedError("build_preprocessing_pipeline() is not implemented yet.")
