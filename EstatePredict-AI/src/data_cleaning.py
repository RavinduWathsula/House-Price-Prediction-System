"""Data cleaning module for EstatePredict AI.

Implements a reproducible, schema-agnostic data cleaning pipeline using Pandas
and NumPy. Designed to preserve the original raw dataset, never fabricate or
arbitrarily impute missing target house prices, and produce a transparent
before-and-after cleaning summary report.
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import logging

import numpy as np
import pandas as pd

from src.data_loader import (
    detect_target_price_column,
    load_csv_data,
    save_csv_data,
    validate_dataframe,
)

logger = logging.getLogger(__name__)

# Common string tokens that represent missing values in real-world CSV exports.
PLACEHOLDER_NULL_TOKENS = {
    "",
    "na",
    "n/a",
    "nan",
    "null",
    "none",
    "nil",
    "unknown",
    "missing",
    "-",
    "--",
    "?",
}


_validate_dataframe = validate_dataframe


def capture_dataset_snapshot(
    df: pd.DataFrame,
    target_column: Optional[str] = None,
) -> Dict[str, Any]:
    """Capture summary statistics of a DataFrame for before/after comparison.

    Args:
        df: Input DataFrame.
        target_column: Optional target price column name.

    Returns:
        Dictionary of key structural and quality metrics.
    """
    _validate_dataframe(df)
    snapshot: Dict[str, Any] = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "total_missing_cells": int(df.isna().sum().sum()),
        "columns_with_missing": int((df.isna().sum() > 0).sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_columns": int(len(df.select_dtypes(include=[np.number]).columns)),
        "categorical_columns": int(len(df.select_dtypes(exclude=[np.number]).columns)),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }

    if target_column and target_column in df.columns:
        target_series = pd.to_numeric(df[target_column], errors="coerce")
        snapshot["target_stats"] = {
            "column": target_column,
            "non_null_count": int(target_series.notna().sum()),
            "missing_count": int(target_series.isna().sum()),
            "min": float(target_series.min()) if target_series.notna().any() else None,
            "median": float(target_series.median()) if target_series.notna().any() else None,
            "max": float(target_series.max()) if target_series.notna().any() else None,
        }

    return snapshot


def inspect_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize missing value counts, percentages, and data types per column.

    Args:
        df: Input DataFrame.

    Returns:
        Summary DataFrame sorted by missing count descending.
    """
    _validate_dataframe(df)
    missing_count = df.isna().sum()
    missing_pct = (missing_count / len(df) * 100.0).round(2)

    summary = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing_count": missing_count,
            "missing_percentage": missing_pct,
        }
    ).sort_values(by="missing_count", ascending=False)

    return summary


def standardize_categorical_values(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    case: str = "title",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Inspect and normalize categorical/string columns and placeholder nulls.

    Operations:
        - Strips leading/trailing whitespace and collapses repeated internal spaces.
        - Converts common placeholder strings (e.g., 'N/A', 'null', '-', '?') to `np.nan`.
        - Normalizes letter casing when requested (`'title'`, `'lower'`, `'upper'`, or `'none'`).

    Args:
        df: Input DataFrame (not mutated in place).
        columns: Specific columns to inspect. Defaults to all object/string/category columns.
        case: Casing normalization rule ('title', 'lower', 'upper', 'none').

    Returns:
        Tuple `(cleaned_df, report_dict)`.

    Raises:
        ValueError: If `case` is invalid or a requested column is missing.
    """
    _validate_dataframe(df)
    if case not in {"title", "lower", "upper", "none"}:
        raise ValueError("`case` must be one of: 'title', 'lower', 'upper', 'none'.")

    cleaned = df.copy()
    target_cols = (
        columns
        if columns is not None
        else cleaned.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    )

    missing_cols = [c for c in target_cols if c not in cleaned.columns]
    if missing_cols:
        raise ValueError(f"Categorical columns not found in DataFrame: {missing_cols}")

    report: Dict[str, Any] = {
        "inspected_columns": target_cols,
        "placeholders_converted_to_nan": {},
        "label_consolidations": {},
    }

    for col in target_cols:
        # Skip columns that look like raw dates so date strings are not altered before parsing
        if "date" in col.lower():
            continue

        original_unique = int(cleaned[col].nunique(dropna=True))
        series = cleaned[col].astype("string")
        stripped = series.str.strip().str.replace(r"\s+", " ", regex=True)

        placeholder_mask = stripped.str.lower().isin(PLACEHOLDER_NULL_TOKENS)
        placeholder_count = int(placeholder_mask.fillna(False).sum())
        if placeholder_count > 0:
            stripped = stripped.mask(placeholder_mask, pd.NA)
            report["placeholders_converted_to_nan"][col] = placeholder_count

        if case == "title":
            normalized = stripped.str.title()
        elif case == "lower":
            normalized = stripped.str.lower()
        elif case == "upper":
            normalized = stripped.str.upper()
        else:
            normalized = stripped

        # Convert pd.NA back to np.nan in object dtype for broad Scikit-learn compatibility
        cleaned[col] = normalized.astype("object").where(normalized.notna(), np.nan)
        new_unique = int(cleaned[col].nunique(dropna=True))

        if new_unique != original_unique:
            report["label_consolidations"][col] = {
                "unique_before": original_unique,
                "unique_after": new_unique,
            }

    logger.info(
        "Standardized %d categorical column(s); placeholders replaced in %d column(s).",
        len(target_cols),
        len(report["placeholders_converted_to_nan"]),
    )
    return cleaned, report


def convert_data_types(
    df: pd.DataFrame,
    date_columns: Optional[List[str]] = None,
    numeric_columns: Optional[List[str]] = None,
    categorical_columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Convert columns to appropriate Pandas/NumPy data types safely.

    Automatically parses object columns whose names contain `'date'` into
    `datetime64[ns]` (unless overridden) and cleans currency/comma formatting
    for explicitly specified numeric columns.

    Args:
        df: Input DataFrame (not mutated in place).
        date_columns: Columns to convert to datetime.
        numeric_columns: Columns to coerce to numeric.
        categorical_columns: Columns to cast to pandas `category` dtype.

    Returns:
        Tuple `(converted_df, conversion_log)`.
    """
    _validate_dataframe(df)
    converted = df.copy()
    log: Dict[str, Any] = {
        "date_conversions": {},
        "numeric_conversions": {},
        "categorical_conversions": [],
    }

    inferred_date_cols = (
        date_columns
        if date_columns is not None
        else [
            col
            for col in converted.columns
            if "date" in col.lower()
            and not pd.api.types.is_numeric_dtype(converted[col])
            and not pd.api.types.is_datetime64_any_dtype(converted[col])
        ]
    )

    for col in inferred_date_cols:
        if col not in converted.columns:
            raise ValueError(f"Date column '{col}' not found in DataFrame.")
        before_na = int(converted[col].isna().sum())
        parsed = pd.to_datetime(converted[col], errors="coerce")
        # Only apply if at least half of non-null values parsed cleanly
        non_null_before = int(converted[col].notna().sum())
        non_null_after = int(parsed.notna().sum())
        if non_null_before == 0 or (non_null_after / non_null_before) >= 0.5:
            converted[col] = parsed
            log["date_conversions"][col] = {
                "dtype_after": str(converted[col].dtype),
                "coerced_to_nat": int(converted[col].isna().sum()) - before_na,
            }

    for col in numeric_columns or []:
        if col not in converted.columns:
            raise ValueError(f"Numeric column '{col}' not found in DataFrame.")
        before_na = int(converted[col].isna().sum())
        if converted[col].dtype == "object" or pd.api.types.is_string_dtype(converted[col]):
            cleaned_str = (
                converted[col]
                .astype(str)
                .str.replace(r"[,$£€\s]", "", regex=True)
            )
            converted[col] = pd.to_numeric(cleaned_str, errors="coerce")
        else:
            converted[col] = pd.to_numeric(converted[col], errors="coerce")
        log["numeric_conversions"][col] = {
            "dtype_after": str(converted[col].dtype),
            "coerced_to_nan": int(converted[col].isna().sum()) - before_na,
        }

    for col in categorical_columns or []:
        if col not in converted.columns:
            raise ValueError(f"Categorical column '{col}' not found in DataFrame.")
        converted[col] = converted[col].astype("category")
        log["categorical_conversions"].append(col)

    logger.info(
        "Type conversions applied: %d date, %d numeric, %d categorical.",
        len(log["date_conversions"]),
        len(log["numeric_conversions"]),
        len(log["categorical_conversions"]),
    )
    return converted, log


def remove_duplicates(
    df: pd.DataFrame,
    subset: Optional[List[str]] = None,
    keep: str = "first",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Remove duplicate records from the dataset.

    Args:
        df: Input DataFrame (not mutated in place).
        subset: Optional column subset for identifying duplicates. If None,
            checks exact duplicates across all columns.
        keep: Which duplicate occurrence to retain ('first', 'last', or False).

    Returns:
        Tuple `(deduplicated_df, dedup_log)`.
    """
    _validate_dataframe(df)
    if subset is not None:
        missing = [c for c in subset if c not in df.columns]
        if missing:
            raise ValueError(f"Duplicate check subset columns not found: {missing}")

    before_rows = len(df)
    deduplicated = df.drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)
    removed_count = before_rows - len(deduplicated)

    log = {
        "subset": subset or "all_columns",
        "rows_before": before_rows,
        "rows_after": len(deduplicated),
        "duplicates_removed": removed_count,
    }
    logger.info("Removed %d duplicate row(s).", removed_count)
    return deduplicated, log


def check_and_handle_impossible_values(
    df: pd.DataFrame,
    target_column: Optional[str] = None,
    year_bounds: Tuple[int, int] = (1800, datetime.now().year),
    non_negative_columns: Optional[List[str]] = None,
    strictly_positive_columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Inspect numerical columns for domain-impossible values and handle them safely.

    Rules applied:
        - Target price column: values `<= 0` are impossible for real sales and
          those rows are dropped (never replaced with an arbitrary average).
        - Strictly positive features (e.g., living area / lot size): values `<= 0`
          are converted to `np.nan` so they are handled transparently during imputation.
        - Non-negative count/age features (e.g., bedrooms, bathrooms, floors,
          garages, property age): negative values (`< 0`) are converted to `np.nan`.
        - Year columns (`yr_`, `year`): values outside `year_bounds` are set to `np.nan`
          (except `0` in renovation year columns, which commonly encodes 'never renovated').

    Args:
        df: Input DataFrame (not mutated in place).
        target_column: Target house price column name.
        year_bounds: Inclusive `(min_year, max_year)` range for valid construction years.
        non_negative_columns: Explicit list of columns that must be `>= 0`.
        strictly_positive_columns: Explicit list of columns that must be `> 0`.

    Returns:
        Tuple `(cleaned_df, impossible_values_log)`.
    """
    _validate_dataframe(df)
    cleaned = df.copy()
    numeric_cols = cleaned.select_dtypes(include=[np.number]).columns.tolist()

    log: Dict[str, Any] = {
        "invalid_target_rows_dropped": 0,
        "feature_values_set_to_nan": {},
        "year_bounds_used": year_bounds,
    }

    # 1. Target price must be strictly positive
    if target_column and target_column in cleaned.columns:
        invalid_target_mask = cleaned[target_column].notna() & (cleaned[target_column] <= 0)
        invalid_target_count = int(invalid_target_mask.sum())
        if invalid_target_count > 0:
            cleaned = cleaned.loc[~invalid_target_mask].reset_index(drop=True)
            log["invalid_target_rows_dropped"] = invalid_target_count
            logger.warning(
                "Dropped %d row(s) with non-positive target '%s' (<= 0).",
                invalid_target_count,
                target_column,
            )

    # 2. Identify strictly positive vs. non-negative feature columns dynamically
    strictly_pos = set(strictly_positive_columns or [])
    non_neg = set(non_negative_columns or [])

    if not strictly_pos and not non_neg:
        positive_keywords = ("sqft_living", "sqft_lot", "sqft_above", "living", "lot_size", "floor_area")
        non_neg_keywords = ("bed", "bath", "room", "floor", "garage", "parking", "age", "view", "waterfront", "basement", "porch", "deck")

        for col in numeric_cols:
            if col == target_column:
                continue
            lower = col.lower()
            # Skip geographic coordinates which can legitimately be negative (e.g., West longitude)
            if any(geo in lower for geo in ("lat", "long", "lon", "coord")):
                continue
            if any(kw in lower for kw in positive_keywords):
                strictly_pos.add(col)
            elif any(kw in lower for kw in non_neg_keywords):
                non_neg.add(col)

    for col in sorted(strictly_pos):
        if col in cleaned.columns and pd.api.types.is_numeric_dtype(cleaned[col]):
            mask = cleaned[col].notna() & (cleaned[col] <= 0)
            count = int(mask.sum())
            if count > 0:
                cleaned.loc[mask, col] = np.nan
                log["feature_values_set_to_nan"][col] = {
                    "rule": "must_be_strictly_positive (> 0)",
                    "count": count,
                }

    for col in sorted(non_neg):
        if col in cleaned.columns and pd.api.types.is_numeric_dtype(cleaned[col]):
            mask = cleaned[col].notna() & (cleaned[col] < 0)
            count = int(mask.sum())
            if count > 0:
                cleaned.loc[mask, col] = np.nan
                log["feature_values_set_to_nan"][col] = {
                    "rule": "must_be_non_negative (>= 0)",
                    "count": count,
                }

    # 3. Validate year columns
    min_year, max_year = year_bounds
    for col in numeric_cols:
        lower = col.lower()
        if "year" in lower or lower.startswith("yr_") or lower.endswith("_yr"):
            if "renov" in lower or "remod" in lower:
                # 0 commonly represents "never renovated"
                mask = cleaned[col].notna() & (cleaned[col] != 0) & (
                    (cleaned[col] < min_year) | (cleaned[col] > max_year)
                )
            else:
                mask = cleaned[col].notna() & (
                    (cleaned[col] < min_year) | (cleaned[col] > max_year)
                )
            count = int(mask.sum())
            if count > 0:
                cleaned.loc[mask, col] = np.nan
                log["feature_values_set_to_nan"][col] = {
                    "rule": f"year_within_[{min_year}, {max_year}]",
                    "count": count,
                }

    logger.info(
        "Impossible-value check completed: %d target row(s) dropped, %d feature column(s) flagged.",
        log["invalid_target_rows_dropped"],
        len(log["feature_values_set_to_nan"]),
    )
    return cleaned, log


def handle_missing_values(
    df: pd.DataFrame,
    target_column: Optional[str] = None,
    numeric_strategy: str = "median",
    categorical_strategy: str = "mode",
    drop_column_threshold: float = 0.60,
    add_missing_indicators: bool = False,
    impute_features: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Handle missing values reproducibly without fabricating target house prices.

    Rules:
        - Rows missing `target_column` are ALWAYS dropped—never imputed with averages.
        - Feature columns with missing ratio > `drop_column_threshold` are dropped.
        - Remaining numeric features are imputed using median (default, robust to
          skew) or mean.
        - Remaining categorical features are imputed using mode or `'Unknown'`.

    Args:
        df: Input DataFrame (not mutated in place).
        target_column: Target house price column name.
        numeric_strategy: `'median'` or `'mean'`.
        categorical_strategy: `'mode'` or `'unknown'`.
        drop_column_threshold: Fraction in (0, 1] above which a feature column is dropped.
        add_missing_indicators: If True, adds `<col>_was_missing` indicator flags for
            imputed columns.

    Returns:
        Tuple `(cleaned_df, missing_log)`.
    """
    _validate_dataframe(df)
    if numeric_strategy not in {"median", "mean"}:
        raise ValueError("`numeric_strategy` must be 'median' or 'mean'.")
    if categorical_strategy not in {"mode", "unknown"}:
        raise ValueError("`categorical_strategy` must be 'mode' or 'unknown'.")
    if not (0.0 < drop_column_threshold <= 1.0):
        raise ValueError("`drop_column_threshold` must be in (0, 1].")

    cleaned = df.copy()
    log: Dict[str, Any] = {
        "missing_target_rows_dropped": 0,
        "dropped_columns": {},
        "imputed_numeric_columns": {},
        "imputed_categorical_columns": {},
        "numeric_strategy": numeric_strategy,
        "categorical_strategy": categorical_strategy,
        "drop_column_threshold": drop_column_threshold,
    }

    # 1. Never impute missing target house prices—drop those rows
    if target_column and target_column in cleaned.columns:
        missing_target_mask = cleaned[target_column].isna()
        missing_target_count = int(missing_target_mask.sum())
        if missing_target_count > 0:
            cleaned = cleaned.loc[~missing_target_mask].reset_index(drop=True)
            log["missing_target_rows_dropped"] = missing_target_count
            logger.warning(
                "Dropped %d row(s) with missing target '%s' (target prices are never imputed).",
                missing_target_count,
                target_column,
            )

    # 2. Drop feature columns with excessive missingness
    feature_cols = [c for c in cleaned.columns if c != target_column]
    for col in feature_cols:
        missing_ratio = float(cleaned[col].isna().mean())
        if missing_ratio > drop_column_threshold:
            log["dropped_columns"][col] = round(missing_ratio * 100.0, 2)
    if log["dropped_columns"]:
        cleaned = cleaned.drop(columns=list(log["dropped_columns"].keys()))
        logger.info("Dropped %d high-missingness column(s).", len(log["dropped_columns"]))

    if not impute_features:
        logger.info(
            "Skipped pre-split feature imputation (impute_features=False) so "
            "Scikit-learn Pipeline imputers learn strictly from X_train."
        )
        return cleaned, log

    # 3. Impute remaining numerical features
    numeric_cols = [
        c for c in cleaned.select_dtypes(include=[np.number]).columns if c != target_column
    ]
    for col in numeric_cols:
        missing_count = int(cleaned[col].isna().sum())
        if missing_count == 0:
            continue
        if add_missing_indicators:
            cleaned[f"{col}_was_missing"] = cleaned[col].isna().astype(int)

        fill_value = (
            float(np.nanmedian(cleaned[col].to_numpy(dtype=float)))
            if numeric_strategy == "median"
            else float(np.nanmean(cleaned[col].to_numpy(dtype=float)))
        )
        cleaned[col] = cleaned[col].fillna(fill_value)
        log["imputed_numeric_columns"][col] = {
            "missing_filled": missing_count,
            "strategy": numeric_strategy,
            "fill_value": round(fill_value, 4),
        }

    # 4. Impute remaining categorical/object features (skip datetime columns)
    categorical_cols = [
        c
        for c in cleaned.select_dtypes(include=["object", "string", "category"]).columns
        if c != target_column
    ]
    for col in categorical_cols:
        missing_count = int(cleaned[col].isna().sum())
        if missing_count == 0:
            continue
        if add_missing_indicators:
            cleaned[f"{col}_was_missing"] = cleaned[col].isna().astype(int)

        if categorical_strategy == "mode" and not cleaned[col].mode(dropna=True).empty:
            fill_value = cleaned[col].mode(dropna=True).iloc[0]
        else:
            fill_value = "Unknown"

        if isinstance(cleaned[col].dtype, pd.CategoricalDtype) and fill_value not in cleaned[col].cat.categories:
            cleaned[col] = cleaned[col].cat.add_categories([fill_value])

        cleaned[col] = cleaned[col].fillna(fill_value)
        log["imputed_categorical_columns"][col] = {
            "missing_filled": missing_count,
            "strategy": categorical_strategy,
            "fill_value": str(fill_value),
        }

    logger.info(
        "Missing-value handling complete: %d numeric and %d categorical column(s) imputed.",
        len(log["imputed_numeric_columns"]),
        len(log["imputed_categorical_columns"]),
    )
    return cleaned, log


def handle_outliers(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    target_column: Optional[str] = None,
    method: str = "flag_iqr",
    iqr_multiplier: float = 3.0,
    quantile_bounds: Tuple[float, float] = (0.01, 0.99),
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Inspect and carefully handle numerical outliers without blindly deleting homes.

    Supported methods:
        - `'flag_iqr'` (default, recommended): Uses conservative `3.0 * IQR` fences
          to inspect and log extreme outliers and adds a boolean `has_extreme_outlier`
          flag column—preserving all genuine luxury or unique property records.
        - `'winsorize'`: Caps extreme numerical *feature* values at `quantile_bounds`
          (never alters the target price column or coordinate/ID columns).

    Args:
        df: Input DataFrame (not mutated in place).
        columns: Specific numeric columns to check. Defaults to continuous numeric features.
        target_column: Target column name (inspected for reporting, never blindly clipped).
        method: `'flag_iqr'` or `'winsorize'`.
        iqr_multiplier: IQR multiplier for extreme outlier bounds (default `3.0`).
        quantile_bounds: `(low_q, high_q)` bounds used only when `method='winsorize'`.

    Returns:
        Tuple `(result_df, outlier_report)`.
    """
    _validate_dataframe(df)
    if method not in {"flag_iqr", "winsorize"}:
        raise ValueError("`method` must be 'flag_iqr' or 'winsorize'.")

    result = df.copy()
    numeric_cols = result.select_dtypes(include=[np.number]).columns.tolist()

    if columns is not None:
        missing = [c for c in columns if c not in result.columns]
        if missing:
            raise ValueError(f"Outlier check columns not found: {missing}")
        inspect_cols = columns
    else:
        # Exclude IDs, ZIP codes, binary indicators, and coordinates from outlier modification
        exclude_keywords = ("id", "zip", "postal", "lat", "long", "lon", "was_missing")
        inspect_cols = [
            c
            for c in numeric_cols
            if result[c].nunique(dropna=True) > 2
            and not any(kw in c.lower() for kw in exclude_keywords)
        ]

    report: Dict[str, Any] = {
        "method": method,
        "iqr_multiplier": iqr_multiplier,
        "quantile_bounds": quantile_bounds,
        "rows_deleted": 0,
        "columns_summary": {},
    }

    any_outlier_mask = pd.Series(False, index=result.index)

    for col in inspect_cols:
        series = result[col].dropna()
        if series.empty:
            continue

        q1 = float(np.percentile(series, 25))
        q3 = float(np.percentile(series, 75))
        iqr = q3 - q1
        lower_fence = q1 - iqr_multiplier * iqr
        upper_fence = q3 + iqr_multiplier * iqr

        outlier_mask = (result[col] < lower_fence) | (result[col] > upper_fence)
        outlier_count = int(outlier_mask.sum())

        col_info: Dict[str, Any] = {
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "lower_fence": round(lower_fence, 4),
            "upper_fence": round(upper_fence, 4),
            "extreme_outlier_count": outlier_count,
            "action_taken": "flagged_only",
        }

        if outlier_count > 0:
            any_outlier_mask = any_outlier_mask | outlier_mask

        if method == "winsorize" and col != target_column and outlier_count > 0:
            low_val = float(np.percentile(series, quantile_bounds[0] * 100.0))
            high_val = float(np.percentile(series, quantile_bounds[1] * 100.0))
            result[col] = result[col].clip(lower=low_val, upper=high_val)
            col_info["action_taken"] = f"winsorized_to_[{round(low_val, 4)}, {round(high_val, 4)}]"

        report["columns_summary"][col] = col_info

    if method == "flag_iqr":
        result["has_extreme_outlier"] = any_outlier_mask
        report["flagged_rows_total"] = int(any_outlier_mask.sum())

    logger.info(
        "Outlier handling (%s) completed across %d column(s); 0 property rows deleted.",
        method,
        len(inspect_cols),
    )
    return result, report


def clean_dataset(
    df: pd.DataFrame,
    target_column: Optional[str] = None,
    duplicate_subset: Optional[List[str]] = None,
    date_columns: Optional[List[str]] = None,
    numeric_columns: Optional[List[str]] = None,
    categorical_columns: Optional[List[str]] = None,
    numeric_impute_strategy: str = "median",
    categorical_impute_strategy: str = "mode",
    drop_column_threshold: float = 0.60,
    outlier_method: str = "flag_iqr",
    impute_features: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run the complete, reproducible data-cleaning pipeline on a raw dataset.

    The input DataFrame is never modified in place.

    Args:
        df: Raw input DataFrame.
        target_column: Name of the target house price column (auto-detected if None).
        duplicate_subset: Optional columns used to detect duplicates.
        date_columns: Optional explicit date columns to parse.
        numeric_columns: Optional explicit numeric columns to coerce.
        categorical_columns: Optional explicit categorical columns to cast.
        numeric_impute_strategy: `'median'` or `'mean'`.
        categorical_impute_strategy: `'mode'` or `'unknown'`.
        drop_column_threshold: Missingness ratio above which feature columns are dropped.
        outlier_method: `'flag_iqr'` (non-destructive, default) or `'winsorize'`.

    Returns:
        Tuple `(cleaned_df, cleaning_summary)`.
    """
    _validate_dataframe(df)
    resolved_target = target_column or detect_target_price_column(df)
    logger.info("Starting data cleaning workflow (target_column=%s)...", resolved_target)

    before_snapshot = capture_dataset_snapshot(df, target_column=resolved_target)

    working_df, cat_log = standardize_categorical_values(df)
    working_df, dtype_log = convert_data_types(
        working_df,
        date_columns=date_columns,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )
    working_df, dedup_log = remove_duplicates(working_df, subset=duplicate_subset)
    working_df, impossible_log = check_and_handle_impossible_values(
        working_df,
        target_column=resolved_target,
    )
    working_df, missing_log = handle_missing_values(
        working_df,
        target_column=resolved_target,
        numeric_strategy=numeric_impute_strategy,
        categorical_strategy=categorical_impute_strategy,
        drop_column_threshold=drop_column_threshold,
        impute_features=impute_features,
    )
    working_df, outlier_log = handle_outliers(
        working_df,
        target_column=resolved_target,
        method=outlier_method,
    )

    after_snapshot = capture_dataset_snapshot(working_df, target_column=resolved_target)

    cleaning_summary: Dict[str, Any] = {
        "target_column": resolved_target,
        "before": before_snapshot,
        "after": after_snapshot,
        "steps": {
            "categorical_standardization": cat_log,
            "dtype_conversion": dtype_log,
            "deduplication": dedup_log,
            "impossible_values": impossible_log,
            "missing_values": missing_log,
            "outliers": outlier_log,
        },
    }

    logger.info(
        "Cleaning complete: rows %d -> %d, missing cells %d -> %d.",
        before_snapshot["rows"],
        after_snapshot["rows"],
        before_snapshot["total_missing_cells"],
        after_snapshot["total_missing_cells"],
    )
    return working_df, cleaning_summary


def generate_cleaning_report(
    cleaning_summary: Dict[str, Any],
    output_path: Union[str, Path],
) -> Path:
    """Write a structured Markdown data-cleaning summary report.

    Args:
        cleaning_summary: Summary dictionary returned by `clean_dataset()`.
        output_path: Destination Markdown file path (e.g., `outputs/reports/data_cleaning_report.md`).

    Returns:
        Path to the saved Markdown report.

    Raises:
        RuntimeError: If writing the report fails.
    """
    before = cleaning_summary["before"]
    after = cleaning_summary["after"]
    steps = cleaning_summary["steps"]

    lines = [
        "# EstatePredict AI – Data Cleaning Summary Report",
        "",
        f"- **Target Price Column:** `{cleaning_summary.get('target_column') or 'Not specified'}`",
        "",
        "## 1. Before vs. After Cleaning Statistics",
        "",
        "| Metric | Before Cleaning | After Cleaning | Change |",
        "| --- | ---: | ---: | ---: |",
        f"| Rows | {before['rows']:,} | {after['rows']:,} | {after['rows'] - before['rows']:+,} |",
        f"| Columns | {before['columns']} | {after['columns']} | {after['columns'] - before['columns']:+} |",
        f"| Total Missing Cells | {before['total_missing_cells']:,} | {after['total_missing_cells']:,} | {after['total_missing_cells'] - before['total_missing_cells']:+,} |",
        f"| Columns with Missing Values | {before['columns_with_missing']} | {after['columns_with_missing']} | {after['columns_with_missing'] - before['columns_with_missing']:+} |",
        f"| Exact Duplicate Rows | {before['duplicate_rows']:,} | {after['duplicate_rows']:,} | {after['duplicate_rows'] - before['duplicate_rows']:+,} |",
        "",
        "## 2. Key Cleaning Decisions & Rationale",
        "",
        f"- **Raw Data Preservation:** Original dataset in `data/raw/` was kept untouched; cleaned output saved to `data/processed/`.",
        f"- **Target Price Integrity:** Rows with missing or non-positive target prices (`<= 0`) are dropped rather than imputed with arbitrary averages. "
        f"(Dropped missing target rows: **{steps['missing_values']['missing_target_rows_dropped']}**; dropped non-positive target rows: **{steps['impossible_values']['invalid_target_rows_dropped']}**.)",
        f"- **Deduplication:** Removed **{steps['deduplication']['duplicates_removed']}** duplicate row(s).",
        f"- **Missing Value Strategy:** Dropped feature columns exceeding **{int(steps['missing_values']['drop_column_threshold'] * 100)}%** missingness "
        f"({len(steps['missing_values']['dropped_columns'])} column(s)); imputed remaining numeric features with **{steps['missing_values']['numeric_strategy']}** "
        f"and categorical features with **{steps['missing_values']['categorical_strategy']}**.",
        f"- **Outlier Policy:** Used `{steps['outliers']['method']}` with `0` property records blindly deleted so genuine luxury and high-value homes remain represented.",
        "",
        "## 3. Step-by-Step Details",
        "",
        "### 3.1 Categorical Normalization",
        f"- Inspected columns: {', '.join(f'`{c}`' for c in steps['categorical_standardization']['inspected_columns']) or 'None'}",
        f"- Placeholder null tokens converted to `NaN`: `{steps['categorical_standardization']['placeholders_converted_to_nan'] or 'None'}`",
        f"- Label consolidations: `{steps['categorical_standardization']['label_consolidations'] or 'None'}`",
        "",
        "### 3.2 Data Type Conversions",
        f"- Date conversions: `{steps['dtype_conversion']['date_conversions'] or 'None'}`",
        f"- Numeric conversions: `{steps['dtype_conversion']['numeric_conversions'] or 'None'}`",
        f"- Categorical conversions: `{steps['dtype_conversion']['categorical_conversions'] or 'None'}`",
        "",
        "### 3.3 Impossible Numerical Values Flagged",
        f"- Feature values converted to `NaN`: `{steps['impossible_values']['feature_values_set_to_nan'] or 'None'}`",
        "",
        "### 3.4 Missing Value Imputations",
        f"- Dropped columns: `{steps['missing_values']['dropped_columns'] or 'None'}`",
        f"- Numeric imputations: `{steps['missing_values']['imputed_numeric_columns'] or 'None'}`",
        f"- Categorical imputations: `{steps['missing_values']['imputed_categorical_columns'] or 'None'}`",
        "",
        "### 3.5 Outlier Inspection Summary",
        "",
        "| Column | Q1 | Q3 | Lower Fence | Upper Fence | Extreme Outliers | Action Taken |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    for col, info in steps["outliers"]["columns_summary"].items():
        lines.append(
            f"| `{col}` | {info['q1']:,} | {info['q3']:,} | {info['lower_fence']:,} | "
            f"{info['upper_fence']:,} | {info['extreme_outlier_count']:,} | {info['action_taken']} |"
        )

    path = Path(output_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        logger.info("Data cleaning report saved to %s", path)
        return path
    except Exception as exc:
        logger.error("Failed to write cleaning report to '%s': %s", path, exc)
        raise RuntimeError(f"Failed to write cleaning report to '{path}': {exc}") from exc


def run_cleaning_pipeline(
    raw_file_path: Union[str, Path],
    processed_file_path: Union[str, Path],
    report_output_path: Union[str, Path],
    target_column: Optional[str] = None,
    outlier_method: str = "flag_iqr",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load raw CSV, clean it, save processed CSV, and generate cleaning report.

    Preserves the original file at `raw_file_path` untouched.

    Args:
        raw_file_path: Path to raw CSV in `data/raw/`.
        processed_file_path: Destination path for cleaned CSV in `data/processed/`.
        report_output_path: Destination path for Markdown report in `outputs/reports/`.
        target_column: Optional target price column name.
        outlier_method: `'flag_iqr'` (default) or `'winsorize'`.

    Returns:
        Tuple `(cleaned_df, cleaning_summary)`.
    """
    raw_df = load_csv_data(raw_file_path)
    cleaned_df, summary = clean_dataset(
        raw_df,
        target_column=target_column,
        outlier_method=outlier_method,
    )
    save_csv_data(cleaned_df, processed_file_path)
    generate_cleaning_report(summary, report_output_path)
    return cleaned_df, summary
