"""Minimal session state management and safe, cached data/model loaders for the UI."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from src.data_loader import load_csv_data
from src.prediction import (
    CorruptedModelError,
    ModelNotFoundError,
    load_prediction_bundle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"

DEFAULT_MODEL_PATH = MODELS_DIR / "linear_regression_pipeline.joblib"
DEFAULT_METADATA_PATH = MODELS_DIR / "linear_regression_metadata.json"

NAVIGATION_PAGES = [
    "Dashboard Overview",
    "House Price Predictor",
    "Property Explorer",
    "Dataset Analytics",
    "Model Performance",
]


def init_session_state() -> None:
    """Initialize only the minimal session state keys needed by the application."""
    if (
        "active_page" not in st.session_state
        or st.session_state["active_page"] not in NAVIGATION_PAGES
    ):
        st.session_state["active_page"] = NAVIGATION_PAGES[0]


def get_processed_dataset_path() -> Optional[Path]:
    """Return the first cleaned CSV file found in `data/processed/`, or None."""
    if not PROCESSED_DATA_DIR.exists():
        return None
    csv_files = sorted(
        p for p in PROCESSED_DATA_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".csv"
    )
    return csv_files[0] if csv_files else None


@st.cache_data(show_spinner=False)
def _cached_read_csv(path_str: str) -> pd.DataFrame:
    """Read CSV safely with Streamlit data caching."""
    return load_csv_data(path_str)


def load_cleaned_dataset() -> Tuple[Optional[pd.DataFrame], Optional[Path], Optional[str]]:
    """Safely load the cleaned housing dataset if present in `data/processed/`.

    Returns:
        Tuple `(df, file_path, error_message)`.
    """
    path = get_processed_dataset_path()
    if path is None:
        return None, None, None
    try:
        df = _cached_read_csv(str(path))
        return df, path, None
    except Exception as exc:
        return None, path, f"Could not load cleaned dataset `{path.name}`: {exc}"


def get_model_status() -> Dict[str, Any]:
    """Safely inspect model availability without crashing the UI.

    Returns:
        Dictionary with keys: `available` (bool), `status` ('ready' | 'missing' | 'corrupted'),
        `message` (str), `pipeline` (Pipeline | None), and `metadata` (dict | None).
    """
    try:
        pipeline, metadata = load_prediction_bundle(
            DEFAULT_MODEL_PATH,
            DEFAULT_METADATA_PATH,
        )
        return {
            "available": True,
            "status": "ready",
            "message": "Trained Linear Regression pipeline is loaded and ready.",
            "pipeline": pipeline,
            "metadata": metadata,
        }
    except ModelNotFoundError:
        return {
            "available": False,
            "status": "missing",
            "message": (
                "No trained model is available yet. Add a real housing dataset to "
                "`data/raw/` and run `python main.py` to train and save the model."
            ),
            "pipeline": None,
            "metadata": None,
        }
    except CorruptedModelError as exc:
        return {
            "available": False,
            "status": "corrupted",
            "message": f"Saved model or metadata file could not be loaded: {exc}",
            "pipeline": None,
            "metadata": None,
        }
    except Exception as exc:
        return {
            "available": False,
            "status": "corrupted",
            "message": f"Unexpected error while checking model status: {exc}",
            "pipeline": None,
            "metadata": None,
        }


def get_saved_charts() -> List[Path]:
    """Return sorted list of generated chart files in `outputs/charts/`."""
    if not CHARTS_DIR.exists():
        return []
    return sorted(
        p for p in CHARTS_DIR.iterdir()
        if p.is_file() and p.name != ".gitkeep" and p.suffix.lower() in {".png", ".html"}
    )


def get_saved_reports() -> List[Path]:
    """Return sorted list of generated Markdown report files in `outputs/reports/`."""
    if not REPORTS_DIR.exists():
        return []
    return sorted(
        p for p in REPORTS_DIR.iterdir()
        if p.is_file() and p.name != ".gitkeep" and p.suffix.lower() == ".md"
    )


def get_workspace_artifact_counts() -> Tuple[int, int]:
    """Return counts of generated chart files and report files."""
    return len(get_saved_charts()), len(get_saved_reports())
