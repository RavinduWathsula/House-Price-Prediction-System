"""Feature selection and preprocessing pipeline for EstatePredict AI.

Prepares the cleaned housing dataset for Linear Regression (and other
Scikit-learn regressors) while strictly preventing data and target leakage:
- Dynamically selects useful numerical and categorical features from whatever
  columns actually exist in the dataset (no hardcoded schema assumptions).
- Splits data into train/test subsets BEFORE fitting any transformer.
- Builds an unfitted Scikit-learn `ColumnTransformer` combining numerical
  imputation + scaling and categorical imputation + `OneHotEncoder(handle_unknown="ignore")`.
- Documents every selected and excluded feature with clear reasoning.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import logging

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import detect_target_price_column

logger = logging.getLogger(__name__)

# Keywords that indicate identifier or potential target-leakage columns
IDENTIFIER_KEYWORDS = ("id", "uuid", "parcel", "listing_no", "record_num")
LEAKAGE_KEYWORDS = ("price", "sale_price", "saleprice", "ppsf", "price_per", "sold_amount")
CATEGORICAL_CODE_KEYWORDS = ("zip", "zipcode", "postal", "postcode", "region_code", "zone")
ARTIFACT_COLUMNS = {"has_extreme_outlier"}


def _validate_dataframe(df: pd.DataFrame) -> None:
    """Validate that the input is a non-empty pandas DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected `df` to be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Input DataFrame is empty.")


def validate_target_series(y: pd.Series, target_column: str = "target") -> Dict[str, Any]:
    """Validate that target house price values are numeric, finite, positive, and usable.

    Args:
        y: Target Series.
        target_column: Name of the target column (for clear error messages).

    Returns:
        Dictionary of validated target diagnostics.

    Raises:
        TypeError: If `y` is not a pandas Series.
        ValueError: If `y` is empty, non-numeric, contains NaN/inf, has values <= 0,
            or has zero variance.
    """
    if not isinstance(y, pd.Series):
        raise TypeError("Expected target `y` to be a pandas Series.")
    if y.empty:
        raise ValueError(f"Target '{target_column}' is empty.")
    if not pd.api.types.is_numeric_dtype(y):
        raise ValueError(f"Target '{target_column}' must be numeric, got dtype '{y.dtype}'.")

    na_count = int(y.isna().sum())
    if na_count > 0:
        raise ValueError(f"Target '{target_column}' contains {na_count} missing (NaN) value(s).")

    arr = y.to_numpy(dtype=float)
    inf_count = int((~np.isfinite(arr)).sum())
    if inf_count > 0:
        raise ValueError(f"Target '{target_column}' contains {inf_count} infinite value(s).")

    non_positive_count = int((arr <= 0).sum())
    if non_positive_count > 0:
        raise ValueError(
            f"Target '{target_column}' contains {non_positive_count} non-positive value(s) (<= 0)."
        )

    if int(y.nunique()) <= 1:
        raise ValueError(f"Target '{target_column}' has zero variance (all values identical).")

    return {
        "valid": True,
        "count": int(len(y)),
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
    }


def split_features_and_target(
    df: pd.DataFrame,
    target_column: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.Series, str]:
    """Identify the target price column and separate features (X) from target (y).

    Drops any rows where the target value is missing, non-finite, or non-positive,
    then validates the resulting target Series. Does not mutate the input DataFrame.

    Args:
        df: Cleaned housing DataFrame.
        target_column: Optional explicit target column name. Auto-detected if None.

    Returns:
        Tuple `(X, y, resolved_target_column)`.

    Raises:
        TypeError: If `df` is not a pandas DataFrame.
        KeyError: If `target_column` is missing from `df`.
        ValueError: If target column cannot be identified or has invalid values.
    """
    _validate_dataframe(df)
    resolved_target = target_column or detect_target_price_column(df)
    if not resolved_target:
        raise ValueError(
            "Target price column could not be auto-detected. "
            "Pass `target_column` explicitly."
        )
    if resolved_target not in df.columns:
        raise KeyError(f"Target column '{resolved_target}' not found in DataFrame.")

    working = df.copy()
    working[resolved_target] = pd.to_numeric(working[resolved_target], errors="coerce")
    valid_mask = (
        working[resolved_target].notna()
        & np.isfinite(working[resolved_target])
        & (working[resolved_target] > 0)
    )
    dropped = int((~valid_mask).sum())
    if dropped > 0:
        logger.warning(
            "Dropped %d row(s) with missing, non-finite, or non-positive target '%s'.",
            dropped,
            resolved_target,
        )
        working = working.loc[valid_mask].reset_index(drop=True)

    y = working[resolved_target].copy()
    X = working.drop(columns=[resolved_target]).copy()
    validate_target_series(y, target_column=resolved_target)

    logger.info(
        "Separated features X %s and validated target y '%s' (%d rows).",
        X.shape,
        resolved_target,
        len(y),
    )
    return X, y, resolved_target


def select_model_features(
    X: pd.DataFrame,
    max_missing_ratio: float = 0.40,
    max_categorical_cardinality: int = 50,
    explicit_drop_columns: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Select useful numerical and categorical features from available columns.

    Applies data-quality and domain rules without assuming fixed column names:
        - Excludes identifier columns (e.g., `id`, `listing_id`).
        - Excludes potential target-leakage columns (e.g., `price_per_sqft`).
        - Excludes cleaning-artifact flags (e.g., `has_extreme_outlier`).
        - Excludes raw datetime columns (must be explicitly engineered first).
        - Excludes constant (zero-variance) columns.
        - Excludes columns exceeding `max_missing_ratio`.
        - Excludes very high-cardinality categorical columns (`> max_categorical_cardinality`)
          to avoid sparse explosion and overfitting in Linear Regression.
        - Treats coded geographic columns (e.g., `zipcode`, `postal_code`) as
          categorical rather than continuous numeric so Linear Regression does
          not assume an artificial numeric ordering.

    Args:
        X: Feature DataFrame (target column already removed).
        max_missing_ratio: Maximum allowable fraction of missing values in [0, 1].
        max_categorical_cardinality: Maximum distinct categories for OneHotEncoder.
        explicit_drop_columns: Optional list of column names to exclude manually.

    Returns:
        Dictionary containing:
            - `numeric_features`: Selected numerical feature column names.
            - `categorical_features`: Selected categorical feature column names.
            - `selected_features`: Combined ordered list of selected columns.
            - `excluded_features`: Mapping of excluded column -> reason string.
            - `feature_notes`: Mapping of selected column -> selection rationale.
    """
    _validate_dataframe(X)
    manual_drops = set(explicit_drop_columns or [])

    numeric_features: List[str] = []
    categorical_features: List[str] = []
    excluded_features: Dict[str, str] = {}
    feature_notes: Dict[str, str] = {}

    for col in X.columns:
        lower = col.strip().lower()
        series = X[col]

        # 1. Explicit exclusions and cleaning artifacts
        if col in manual_drops:
            excluded_features[col] = "Excluded explicitly by configuration."
            continue
        if col in ARTIFACT_COLUMNS:
            excluded_features[col] = "Internal cleaning/diagnostic flag, not an input property attribute."
            continue

        # 2. Prevent target leakage
        if any(kw in lower for kw in LEAKAGE_KEYWORDS):
            excluded_features[col] = (
                "Excluded to prevent target leakage (column name references price/sale amount)."
            )
            continue

        # 3. Exclude pure identifier columns
        if lower in IDENTIFIER_KEYWORDS or lower.endswith("_id"):
            excluded_features[col] = "Excluded as a record identifier with no predictive generalization."
            continue

        # 4. Exclude raw datetime columns
        if pd.api.types.is_datetime64_any_dtype(series) or "date" in lower:
            excluded_features[col] = (
                "Raw date/timestamp column excluded from direct Linear Regression "
                "(extract numeric year/month features if temporal modeling is needed)."
            )
            continue

        # 5. Exclude high-missingness columns
        missing_ratio = float(series.isna().mean())
        if missing_ratio > max_missing_ratio:
            excluded_features[col] = (
                f"Excluded due to excessive missingness ({missing_ratio * 100:.1f}% > "
                f"{max_missing_ratio * 100:.0f}% threshold)."
            )
            continue

        # 6. Exclude constant (zero-variance) columns
        n_unique = int(series.nunique(dropna=True))
        if n_unique <= 1:
            excluded_features[col] = "Excluded due to zero variance (constant value across dataset)."
            continue

        # 7. Treat ZIP/postal codes as categorical even if stored as integers
        is_coded_category = any(kw in lower for kw in CATEGORICAL_CODE_KEYWORDS)
        if is_coded_category or not pd.api.types.is_numeric_dtype(series):
            if n_unique > max_categorical_cardinality:
                excluded_features[col] = (
                    f"High-cardinality categorical feature ({n_unique} unique values > "
                    f"{max_categorical_cardinality} limit for Linear Regression one-hot encoding)."
                )
                continue
            categorical_features.append(col)
            if is_coded_category:
                feature_notes[col] = (
                    f"Selected as categorical ({n_unique} unique codes) so Linear Regression "
                    "models location categories without assuming linear numeric ordering."
                )
            else:
                feature_notes[col] = (
                    f"Selected as categorical ({n_unique} unique categories; "
                    f"{missing_ratio * 100:.1f}% missing)."
                )
        else:
            numeric_features.append(col)
            feature_notes[col] = (
                f"Selected as numerical ({n_unique:,} unique values; "
                f"{missing_ratio * 100:.1f}% missing)."
            )

    selected_features = numeric_features + categorical_features
    if not selected_features:
        raise ValueError(
            "No usable features remained after feature selection. "
            "Review dataset columns and selection thresholds."
        )

    logger.info(
        "Selected %d numerical and %d categorical feature(s); excluded %d column(s).",
        len(numeric_features),
        len(categorical_features),
        len(excluded_features),
    )

    return {
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "selected_features": selected_features,
        "excluded_features": excluded_features,
        "feature_notes": feature_notes,
    }


def split_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
    target_column: str = "target",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and target into non-overlapping train and test subsets BEFORE fitting.

    Verifies:
        - Target values are valid (`validate_target_series`).
        - Training and testing indices have zero overlap.
        - All input features are preserved identically in both splits.
        - Row counts sum exactly to the original dataset size.

    Args:
        X: Feature DataFrame.
        y: Target price Series.
        test_size: Fraction of rows reserved for testing (default 0.20 = 20%).
        random_state: Seed for reproducible splits (default 42).
        target_column: Name of target column for validation messages.

    Returns:
        Tuple `(X_train, X_test, y_train, y_test)`.

    Raises:
        ValueError: If `test_size` is invalid, dataset is too small, or `X`/`y` mismatch.
        RuntimeError: If overlap or feature-preservation verification fails.
    """
    _validate_dataframe(X)
    validate_target_series(y, target_column=target_column)

    if len(X) != len(y):
        raise ValueError("`X` and `y` must have the same number of rows.")
    if len(X) < 5:
        raise ValueError("Dataset must have at least 5 rows to perform a train-test split.")
    if not (0.0 < test_size < 1.0):
        raise ValueError("`test_size` must be strictly between 0 and 1.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )

    # Verify zero record overlap and full feature/index integrity
    overlap_x = X_train.index.intersection(X_test.index)
    overlap_y = y_train.index.intersection(y_test.index)
    if len(overlap_x) > 0 or len(overlap_y) > 0:
        raise RuntimeError("Train-test split integrity error: overlapping records detected.")
    if not X_train.index.equals(y_train.index) or not X_test.index.equals(y_test.index):
        raise RuntimeError("Train-test split integrity error: X and y indices are misaligned.")
    if list(X_train.columns) != list(X.columns) or list(X_test.columns) != list(X.columns):
        raise RuntimeError("Train-test split integrity error: feature columns were not preserved.")
    if len(X_train) + len(X_test) != len(X):
        raise RuntimeError("Train-test split integrity error: row counts do not sum to total.")

    logger.info(
        "Split data into train (%d rows, %.1f%%) and test (%d rows, %.1f%%) "
        "[test_size=%.2f, random_state=%d, overlap=0].",
        len(X_train),
        len(X_train) / len(X) * 100.0,
        len(X_test),
        len(X_test) / len(X) * 100.0,
        test_size,
        random_state,
    )
    return X_train, X_test, y_train, y_test


def display_split_summary(prepared_data: Dict[str, Any]) -> None:
    """Display training and testing dataset sizes and split integrity checks."""
    split = prepared_data["split_info"]
    target = prepared_data["target_column"]
    print("=" * 72)
    print("TRAIN-TEST SPLIT SUMMARY")
    print("=" * 72)
    print(f"Target Column: {target} (valid={split['target_valid']})")
    print(f"Total Records: {split['total_rows']:,}")
    print(f"Training Set:  {split['train_rows']:,} rows ({split['train_percentage']:.1f}%) x {split['feature_count']} features")
    print(f"Testing Set:   {split['test_rows']:,} rows ({split['test_percentage']:.1f}%) x {split['feature_count']} features")
    print(f"Parameters:    test_size={split['test_size']}, random_state={split['random_state']}")
    print(f"Overlap Check: {split['overlap_count']} overlapping records (PASS)")
    print(
        f"Train Target:  min={split['train_target_stats']['min']:,.2f}, "
        f"median={split['train_target_stats']['median']:,.2f}, "
        f"max={split['train_target_stats']['max']:,.2f}"
    )
    print(
        f"Test Target:   min={split['test_target_stats']['min']:,.2f}, "
        f"median={split['test_target_stats']['median']:,.2f}, "
        f"max={split['test_target_stats']['max']:,.2f}"
    )
    print("=" * 72)


def build_preprocessing_pipeline(
    numeric_features: List[str],
    categorical_features: List[str],
    numeric_impute_strategy: str = "median",
    categorical_impute_strategy: str = "most_frequent",
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build an unfitted Scikit-learn `ColumnTransformer` for Linear Regression.

    Components:
        - Numerical pipeline: `SimpleImputer(strategy=numeric_impute_strategy)`
          followed by `StandardScaler()` (when `scale_numeric=True`).
        - Categorical pipeline: `SimpleImputer(strategy=categorical_impute_strategy)`
          followed by `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.

    This transformer is intentionally returned UNFITTED so it can be embedded
    directly inside a Scikit-learn `Pipeline` and fitted strictly on `X_train`
    to prevent data leakage.

    Args:
        numeric_features: List of numerical feature column names.
        categorical_features: List of categorical feature column names.
        numeric_impute_strategy: Imputation strategy for numeric columns (`'median'` or `'mean'`).
        categorical_impute_strategy: Imputation strategy for categorical columns
            (`'most_frequent'` or `'constant'`).
        scale_numeric: Whether to apply `StandardScaler` to numerical features.

    Returns:
        Unfitted `sklearn.compose.ColumnTransformer`.

    Raises:
        ValueError: If both feature lists are empty or an invalid strategy is given.
    """
    if not numeric_features and not categorical_features:
        raise ValueError("At least one numeric or categorical feature must be provided.")
    if numeric_impute_strategy not in {"median", "mean"}:
        raise ValueError("`numeric_impute_strategy` must be 'median' or 'mean'.")
    if categorical_impute_strategy not in {"most_frequent", "constant"}:
        raise ValueError("`categorical_impute_strategy` must be 'most_frequent' or 'constant'.")

    transformers = []

    if numeric_features:
        num_steps: List[Tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy=numeric_impute_strategy)),
        ]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        numeric_pipeline = Pipeline(steps=num_steps)
        transformers.append(("num", numeric_pipeline, numeric_features))

    if categorical_features:
        cat_imputer = (
            SimpleImputer(strategy="constant", fill_value="Missing")
            if categorical_impute_strategy == "constant"
            else SimpleImputer(strategy="most_frequent")
        )
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", cat_imputer),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", categorical_pipeline, categorical_features))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    logger.info(
        "Built unfitted ColumnTransformer (%d numeric, %d categorical features).",
        len(numeric_features),
        len(categorical_features),
    )
    return preprocessor


def prepare_data_for_modeling(
    df: pd.DataFrame,
    target_column: Optional[str] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    max_missing_ratio: float = 0.40,
    max_categorical_cardinality: int = 50,
    explicit_drop_columns: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Prepare train/test splits and an unfitted preprocessing pipeline without leakage.

    Note:
        `X_train` and `X_test` are returned in raw selected-column DataFrame form,
        and `preprocessor` is returned UNFITTED. Fit the preprocessor ONLY inside
        a training `Pipeline` on `(X_train, y_train)` to guarantee zero data leakage.

    Args:
        df: Cleaned housing DataFrame.
        target_column: Optional target price column name.
        test_size: Test split proportion.
        random_state: Random seed for train/test split.
        max_missing_ratio: Missingness threshold for feature selection.
        max_categorical_cardinality: Max distinct categories for one-hot encoding.
        explicit_drop_columns: Optional columns to exclude manually.

    Returns:
        Dictionary with `X_train`, `X_test`, `y_train`, `y_test`, `target_column`,
        `feature_selection`, and unfitted `preprocessor`.
    """
    X_full, y_full, resolved_target = split_features_and_target(df, target_column=target_column)

    # Split BEFORE feature inspection/fitting stats if needed, and keep selection
    # strictly schema- and quality-based on X_train to avoid test-set leakage.
    X_train_all, X_test_all, y_train, y_test = split_train_test(
        X_full,
        y_full,
        test_size=test_size,
        random_state=random_state,
        target_column=resolved_target,
    )

    feature_selection = select_model_features(
        X_train_all,
        max_missing_ratio=max_missing_ratio,
        max_categorical_cardinality=max_categorical_cardinality,
        explicit_drop_columns=explicit_drop_columns,
    )

    selected_cols = feature_selection["selected_features"]
    X_train = X_train_all[selected_cols].copy()
    X_test = X_test_all[selected_cols].copy()

    # Cast coded categorical columns (e.g., integer ZIP codes) to string consistently
    for col in feature_selection["categorical_features"]:
        X_train[col] = X_train[col].astype("object")
        X_test[col] = X_test[col].astype("object")

    preprocessor = build_preprocessing_pipeline(
        numeric_features=feature_selection["numeric_features"],
        categorical_features=feature_selection["categorical_features"],
    )

    total_rows = int(len(X_train) + len(X_test))
    overlap_count = int(len(X_train.index.intersection(X_test.index)))
    train_target_stats = validate_target_series(y_train, target_column=resolved_target)
    test_target_stats = validate_target_series(y_test, target_column=resolved_target)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "target_column": resolved_target,
        "feature_selection": feature_selection,
        "preprocessor": preprocessor,
        "split_info": {
            "total_rows": total_rows,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_percentage": round(len(X_train) / total_rows * 100.0, 2),
            "test_percentage": round(len(X_test) / total_rows * 100.0, 2),
            "feature_count": int(len(selected_cols)),
            "test_size": test_size,
            "random_state": random_state,
            "overlap_count": overlap_count,
            "target_valid": True,
            "train_target_stats": train_target_stats,
            "test_target_stats": test_target_stats,
        },
    }


def generate_preprocessing_report(
    prepared_data: Dict[str, Any],
    output_path: Union[str, Path],
) -> Path:
    """Write a Markdown report documenting selected features and preprocessing design.

    Args:
        prepared_data: Output dictionary from `prepare_data_for_modeling()`.
        output_path: Destination Markdown file path (e.g., `outputs/reports/preprocessing_report.md`).

    Returns:
        Path to the saved Markdown report.
    """
    fs = prepared_data["feature_selection"]
    split = prepared_data["split_info"]
    target = prepared_data["target_column"]

    lines = [
        "# EstatePredict AI – Train-Test Split & Feature Preprocessing Report",
        "",
        "## 1. Train-Test Split Documentation & Integrity Checks",
        "",
        "| Split Property | Value |",
        "| --- | --- |",
        f"| Target Column (`y`) | `{target}` (validated: finite, positive, non-constant) |",
        f"| Total Records | {split['total_rows']:,} |",
        f"| Training Set Size | {split['train_rows']:,} rows ({split['train_percentage']:.1f}%) × {split['feature_count']} features |",
        f"| Testing Set Size | {split['test_rows']:,} rows ({split['test_percentage']:.1f}%) × {split['feature_count']} features |",
        f"| `test_size` | {split['test_size']} |",
        f"| `random_state` | {split['random_state']} |",
        f"| Overlapping Records | {split['overlap_count']} (verified disjoint) |",
        f"| Train Target Range (Min / Median / Max) | {split['train_target_stats']['min']:,.2f} / {split['train_target_stats']['median']:,.2f} / {split['train_target_stats']['max']:,.2f} |",
        f"| Test Target Range (Min / Median / Max) | {split['test_target_stats']['min']:,.2f} / {split['test_target_stats']['median']:,.2f} / {split['test_target_stats']['max']:,.2f} |",
        "",
        "## 2. Pipeline Configuration & Leakage Prevention",
        "- **Data Leakage Prevention:** Train/test split is performed **before** feature selection statistics "
        "and before fitting any imputer, scaler, or encoder. The `ColumnTransformer` is returned unfitted "
        "for integration into a Scikit-learn `Pipeline` fitted solely on `X_train`.",
        "- **Numerical Preprocessing:** `SimpleImputer(strategy='median')` → `StandardScaler()`",
        "- **Categorical Preprocessing:** `SimpleImputer(strategy='most_frequent')` → `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`",
        "",
        f"## 3. Selected Numerical Features ({len(fs['numeric_features'])})",
        "",
    ]

    if fs["numeric_features"]:
        lines.append("| Feature | Selection Rationale |")
        lines.append("| --- | --- |")
        for col in fs["numeric_features"]:
            lines.append(f"| `{col}` | {fs['feature_notes'][col]} |")
    else:
        lines.append("No numerical features selected.")

    lines.extend(["", f"## 4. Selected Categorical Features ({len(fs['categorical_features'])})", ""])
    if fs["categorical_features"]:
        lines.append("| Feature | Selection Rationale |")
        lines.append("| --- | --- |")
        for col in fs["categorical_features"]:
            lines.append(f"| `{col}` | {fs['feature_notes'][col]} |")
    else:
        lines.append("No categorical features selected.")

    lines.extend(["", f"## 5. Excluded Columns ({len(fs['excluded_features'])})", ""])
    if fs["excluded_features"]:
        lines.append("| Column | Reason for Exclusion |")
        lines.append("| --- | --- |")
        for col, reason in fs["excluded_features"].items():
            lines.append(f"| `{col}` | {reason} |")
    else:
        lines.append("No columns were excluded.")

    path = Path(output_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        logger.info("Preprocessing report saved to %s", path)
        return path
    except Exception as exc:
        logger.error("Failed to write preprocessing report to '%s': %s", path, exc)
        raise RuntimeError(f"Failed to write preprocessing report to '{path}': {exc}") from exc
