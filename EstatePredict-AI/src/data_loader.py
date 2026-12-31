"""Data loading, discovery, and dataset inspection utilities for EstatePredict AI.

All inspection functions dynamically adapt to the actual columns present in
whatever CSV dataset is loaded—no column names are hardcoded or assumed.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import logging

import pandas as pd

logger = logging.getLogger(__name__)


def validate_dataframe(df: pd.DataFrame) -> None:
    """Validate that the input is a non-empty pandas DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected input to be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Input DataFrame is empty.")


def find_raw_datasets(raw_dir: Union[str, Path]) -> List[Path]:
    """Return a sorted list of CSV files found in the raw data directory.

    Args:
        raw_dir: Directory to search (typically `data/raw/`).

    Returns:
        Sorted list of Paths to `.csv` files.
    """
    directory = Path(raw_dir)
    if not directory.exists() or not directory.is_dir():
        logger.warning("Raw data directory does not exist: %s", directory)
        return []

    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".csv")


def load_csv_data(file_path: Union[str, Path]) -> pd.DataFrame:
    """Load a dataset from a CSV file into a pandas DataFrame.

    Args:
        file_path: Path to the input CSV file.

    Returns:
        Loaded pandas DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist at the given path.
        ValueError: If the file is empty or cannot be parsed as CSV.
        RuntimeError: If an unexpected error occurs while reading the file.
    """
    path = Path(file_path)

    if not path.exists():
        logger.error("Dataset file not found: %s", path)
        raise FileNotFoundError(f"Dataset file not found: {path}")

    if not path.is_file():
        logger.error("Provided path is not a file: %s", path)
        raise ValueError(f"Provided path is not a file: {path}")

    try:
        df = pd.read_csv(path)
        logger.info("Successfully loaded dataset from %s with shape %s", path, df.shape)
        return df
    except pd.errors.EmptyDataError as exc:
        logger.error("CSV file is empty: %s", path)
        raise ValueError(f"The CSV file at '{path}' is empty.") from exc
    except pd.errors.ParserError as exc:
        logger.error("Failed to parse CSV file: %s", path)
        raise ValueError(f"Failed to parse CSV file at '{path}': {exc}") from exc
    except Exception as exc:
        logger.error("Unexpected error while loading '%s': %s", path, exc)
        raise RuntimeError(f"Unexpected error while loading '{path}': {exc}") from exc


def save_csv_data(df: pd.DataFrame, file_path: Union[str, Path]) -> None:
    """Save a pandas DataFrame to a CSV file.

    Args:
        df: DataFrame to save.
        file_path: Destination CSV path.

    Raises:
        TypeError: If `df` is not a pandas DataFrame.
        RuntimeError: If saving to disk fails.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected `df` to be a pandas DataFrame.")

    path = Path(file_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        logger.info("Saved DataFrame with shape %s to %s", df.shape, path)
    except Exception as exc:
        logger.error("Failed to save DataFrame to '%s': %s", path, exc)
        raise RuntimeError(f"Failed to save DataFrame to '{path}': {exc}") from exc


def detect_target_price_column(df: pd.DataFrame) -> Optional[str]:
    """Heuristically identify the target house price column from actual column names.

    Does not assume a fixed column name. Returns the best matching numerical
    column whose name references price/saleprice/median_house_value, or None
    if no clear candidate is found.

    Args:
        df: Loaded pandas DataFrame.

    Returns:
        Detected target column name, or None if not unambiguously found.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected `df` to be a pandas DataFrame.")

    numeric_cols = set(df.select_dtypes(include=["number"]).columns)
    exact_candidates = ("price", "saleprice", "sale_price", "house_price", "median_house_value")

    for col in df.columns:
        if col in numeric_cols and col.strip().lower() in exact_candidates:
            return col

    for col in df.columns:
        lower = col.strip().lower()
        if col in numeric_cols and ("price" in lower or "value" in lower):
            return col

    return None


def inspect_dataset(
    df: pd.DataFrame,
    target_column: Optional[str] = None,
) -> Dict[str, Any]:
    """Perform a comprehensive, schema-agnostic inspection of a housing dataset.

    Args:
        df: Loaded pandas DataFrame.
        target_column: Optional explicit target column name. If omitted,
            `detect_target_price_column` is used.

    Returns:
        Dictionary containing:
            - head: First 5 rows DataFrame
            - shape: Tuple (num_rows, num_columns)
            - columns: List of all column names
            - target_column: Identified or specified target price column
            - numerical_columns: List of numeric column names
            - categorical_columns: List of non-numeric column names
            - dtypes: Series of column data types
            - missing_values: DataFrame with missing counts and percentages
            - duplicate_count: Integer count of exact duplicate rows
            - descriptive_statistics_numeric: Descriptive stats for numeric columns
            - descriptive_statistics_categorical: Descriptive stats for non-numeric columns

    Raises:
        TypeError: If `df` is not a pandas DataFrame.
        ValueError: If `df` is empty or specified `target_column` is missing.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected `df` to be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Cannot inspect an empty DataFrame.")

    if target_column is not None and target_column not in df.columns:
        raise ValueError(f"Specified target column '{target_column}' not found in dataset.")

    resolved_target = target_column or detect_target_price_column(df)
    numerical_cols = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=["number"]).columns.tolist()

    missing_counts = df.isna().sum()
    missing_pct = (missing_counts / len(df) * 100).round(2)
    missing_df = pd.DataFrame(
        {
            "missing_count": missing_counts,
            "missing_percentage": missing_pct,
        }
    )

    numeric_stats = df[numerical_cols].describe().T if numerical_cols else pd.DataFrame()
    categorical_stats = (
        df[categorical_cols].describe(include="all").T if categorical_cols else pd.DataFrame()
    )

    return {
        "head": df.head(5),
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "target_column": resolved_target,
        "numerical_columns": numerical_cols,
        "categorical_columns": categorical_cols,
        "dtypes": df.dtypes,
        "missing_values": missing_df,
        "duplicate_count": int(df.duplicated().sum()),
        "descriptive_statistics_numeric": numeric_stats,
        "descriptive_statistics_categorical": categorical_stats,
    }


def display_inspection_summary(inspection: Dict[str, Any]) -> None:
    """Print a structured dataset inspection summary to stdout.

    Args:
        inspection: Output dictionary produced by `inspect_dataset()`.
    """
    rows, cols = inspection["shape"]
    print("=" * 72)
    print("DATASET INSPECTION SUMMARY")
    print("=" * 72)
    print(f"Shape: {rows:,} rows x {cols} columns")
    print(f"Target Price Column: {inspection['target_column'] or 'Not auto-detected'}")
    print(f"Duplicate Rows: {inspection['duplicate_count']:,}")
    print(f"\nAll Columns ({cols}): {inspection['columns']}")
    print(f"\nNumerical Columns ({len(inspection['numerical_columns'])}): {inspection['numerical_columns']}")
    print(f"Categorical Columns ({len(inspection['categorical_columns'])}): {inspection['categorical_columns']}")
    print("\n--- First 5 Rows ---")
    print(inspection["head"].to_string())
    print("\n--- Data Types ---")
    print(inspection["dtypes"].to_string())
    print("\n--- Missing Values ---")
    print(inspection["missing_values"].to_string())
    if not inspection["descriptive_statistics_numeric"].empty:
        print("\n--- Numerical Descriptive Statistics ---")
        print(inspection["descriptive_statistics_numeric"].to_string())
    if not inspection["descriptive_statistics_categorical"].empty:
        print("\n--- Categorical Descriptive Statistics ---")
        print(inspection["descriptive_statistics_categorical"].to_string())
    print("=" * 72)


def _df_to_markdown_table(df: pd.DataFrame, include_index: bool = False) -> str:
    """Convert a DataFrame to a GitHub-flavored Markdown table without extra dependencies."""
    table_df = df.reset_index() if include_index else df.copy()
    headers = [str(col) for col in table_df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in table_df.iterrows():
        values = []
        for val in row:
            if pd.isna(val):
                values.append("NaN")
            elif isinstance(val, float):
                values.append(f"{val:,.4f}".rstrip("0").rstrip("."))
            else:
                values.append(str(val).replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def generate_inspection_report(
    inspection: Dict[str, Any],
    output_path: Union[str, Path],
    dataset_metadata: Optional[Dict[str, str]] = None,
) -> Path:
    """Write a formatted Markdown dataset inspection report to `outputs/reports/`.

    Args:
        inspection: Output dictionary produced by `inspect_dataset()`.
        output_path: Destination Markdown file path.
        dataset_metadata: Optional metadata dictionary (e.g., name, source,
            geographic_market, currency, license, file_name).

    Returns:
        Path to the saved Markdown report.

    Raises:
        RuntimeError: If writing the report fails.
    """
    meta = dataset_metadata or {}
    rows, cols = inspection["shape"]
    dtypes_df = pd.DataFrame(
        {
            "column": inspection["dtypes"].index.astype(str),
            "dtype": inspection["dtypes"].astype(str).values,
            "missing_count": inspection["missing_values"]["missing_count"].values,
            "missing_percentage": inspection["missing_values"]["missing_percentage"].values,
        }
    )

    sections = [
        "# EstatePredict AI – Dataset Inspection Report",
        "",
        "## 1. Dataset Metadata & Market Context",
        f"- **Dataset Name:** {meta.get('name', 'Not specified')}",
        f"- **File Name:** `{meta.get('file_name', 'Not specified')}`",
        f"- **Source:** {meta.get('source', 'Not specified')}",
        f"- **Geographic Market:** {meta.get('geographic_market', 'Not specified')}",
        f"- **Original Currency:** {meta.get('currency', 'Not specified')}",
        f"- **License:** {meta.get('license', 'Not specified')}",
        "",
        "> **Market Note:** All prices in this dataset reflect its original geographic market and currency listed above. Do not interpret or label foreign housing prices as Sri Lankan market prices.",
        "",
        "## 2. Dataset Overview",
        f"- **Shape:** {rows:,} rows × {cols} columns",
        f"- **Identified Target Price Column:** `{inspection['target_column'] or 'Not auto-detected'}`",
        f"- **Duplicate Rows:** {inspection['duplicate_count']:,}",
        f"- **Numerical Columns ({len(inspection['numerical_columns'])}):** {', '.join(f'`{c}`' for c in inspection['numerical_columns']) or 'None'}",
        f"- **Categorical Columns ({len(inspection['categorical_columns'])}):** {', '.join(f'`{c}`' for c in inspection['categorical_columns']) or 'None'}",
        "",
        "## 3. First Five Rows",
        _df_to_markdown_table(inspection["head"], include_index=False),
        "",
        "## 4. Schema, Data Types & Missing Values",
        _df_to_markdown_table(dtypes_df, include_index=False),
        "",
    ]

    if not inspection["descriptive_statistics_numeric"].empty:
        sections.extend(
            [
                "## 5. Descriptive Statistics (Numerical Columns)",
                _df_to_markdown_table(
                    inspection["descriptive_statistics_numeric"], include_index=True
                ),
                "",
            ]
        )

    if not inspection["descriptive_statistics_categorical"].empty:
        sections.extend(
            [
                "## 6. Descriptive Statistics (Categorical Columns)",
                _df_to_markdown_table(
                    inspection["descriptive_statistics_categorical"], include_index=True
                ),
                "",
            ]
        )

    path = Path(output_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(sections), encoding="utf-8")
        logger.info("Dataset inspection report written to %s", path)
        return path
    except Exception as exc:
        logger.error("Failed to write inspection report to '%s': %s", path, exc)
        raise RuntimeError(f"Failed to write inspection report to '{path}': {exc}") from exc
