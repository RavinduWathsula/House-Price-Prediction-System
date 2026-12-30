"""Main entry point for running the EstatePredict AI machine learning pipeline.

Orchestrates the end-to-end workflow across modular components in `src/`:
1. Data loading & dataset inspection (`src/data_loader.py`)
2. Data cleaning & cleaning report (`src/data_cleaning.py`)
3. Exploratory Data Analysis (EDA) (`src/eda.py`)
4. Feature preprocessing (`src/preprocessing.py`)
5. Model training & serialization (`src/model_training.py`)
6. Model evaluation & reporting (`src/evaluation.py`)
"""

from pathlib import Path
from typing import Optional
import logging
import sys

from src.data_cleaning import (
    clean_dataset,
    generate_cleaning_report,
)
from src.data_loader import (
    display_inspection_summary,
    find_raw_datasets,
    generate_inspection_report,
    inspect_dataset,
    load_csv_data,
    save_csv_data,
)
from src.eda import (
    generate_eda_report,
    run_eda_analysis,
)
from src.preprocessing import (
    display_split_summary,
    generate_preprocessing_report,
    prepare_data_for_modeling,
)

# Configure root logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("EstatePredict-AI")

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"


def run_pipeline(raw_data_filename: Optional[str] = None) -> None:
    """Execute the implemented EstatePredict AI pipeline stages.

    Args:
        raw_data_filename: Optional CSV filename inside `data/raw/`. If omitted,
            automatically selects the first `.csv` file found in `data/raw/`.
    """
    if raw_data_filename:
        raw_data_path = RAW_DATA_DIR / raw_data_filename
    else:
        available = find_raw_datasets(RAW_DATA_DIR)
        if not available:
            raise FileNotFoundError(
                f"No CSV dataset found in '{RAW_DATA_DIR}'. "
                "Place a real housing CSV dataset there before running."
            )
        raw_data_path = available[0]

    logger.info("Starting EstatePredict AI pipeline using: %s", raw_data_path)

    # Step 1: Load and inspect raw dataset (never modified on disk)
    raw_df = load_csv_data(raw_data_path)
    inspection = inspect_dataset(raw_df)
    display_inspection_summary(inspection)
    generate_inspection_report(
        inspection,
        output_path=REPORTS_DIR / "dataset_inspection_report.md",
        dataset_metadata={"file_name": raw_data_path.name},
    )

    # Step 2: Clean dataset, save to data/processed/, and generate cleaning report
    cleaned_df, cleaning_summary = clean_dataset(
        raw_df,
        target_column=inspection["target_column"],
    )
    processed_path = PROCESSED_DATA_DIR / f"cleaned_{raw_data_path.name}"
    save_csv_data(cleaned_df, processed_path)
    generate_cleaning_report(
        cleaning_summary,
        output_path=REPORTS_DIR / "data_cleaning_report.md",
    )

    # Step 3: Run EDA, export charts to outputs/charts/, and write EDA report
    eda_findings = run_eda_analysis(
        cleaned_df,
        charts_dir=CHARTS_DIR,
        target_column=inspection["target_column"],
    )
    generate_eda_report(
        eda_findings,
        output_path=REPORTS_DIR / "eda_report.md",
    )

    # Step 4: Prepare leak-free train/test split and unfitted ColumnTransformer
    prepared_data = prepare_data_for_modeling(
        cleaned_df,
        target_column=inspection["target_column"],
    )
    display_split_summary(prepared_data)
    generate_preprocessing_report(
        prepared_data,
        output_path=REPORTS_DIR / "preprocessing_report.md",
    )

    logger.info(
        "Completed Stages 1–4 (Inspection, Cleaning, EDA, and Preprocessing)."
    )
    logger.info("Cleaned dataset saved to: %s", processed_path)


if __name__ == "__main__":
    try:
        run_pipeline()
    except FileNotFoundError as exc:
        logger.error("Dataset not found: %s", exc)
        sys.exit(1)
    except NotImplementedError as exc:
        logger.warning("Pipeline stage not yet implemented: %s", exc)
        sys.exit(0)
    except Exception as exc:
        logger.exception("Unhandled error in pipeline: %s", exc)
        sys.exit(1)
