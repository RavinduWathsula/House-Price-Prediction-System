"""Streamlit web application entry point for EstatePredict AI.

Keep this file focused strictly on user interface and presentation logic.
All machine learning, preprocessing, and prediction logic belongs in `src/`.
"""

from pathlib import Path
import streamlit as st

from src.model_training import load_model

MODELS_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "house_price_model.joblib"


def configure_page() -> None:
    """Configure Streamlit page metadata and layout."""
    st.set_page_config(
        page_title="EstatePredict AI",
        page_icon="🏠",
        layout="wide",
    )


def render_sidebar() -> str:
    """Render sidebar navigation and return the selected view."""
    st.sidebar.title("EstatePredict AI")
    st.sidebar.caption("Smart House Price Prediction System")
    return st.sidebar.radio(
        "Navigation",
        options=["Overview", "Price Prediction", "EDA & Insights"],
    )


def render_overview() -> None:
    """Render the project overview page."""
    st.title("EstatePredict AI – Smart House Price Prediction System")
    st.markdown(
        """
        Welcome to **EstatePredict AI**. This application separates the
        Streamlit user interface (`app.py`) from the modular Machine Learning
        pipeline (`src/`).

        ### Current Project Status
        - Project structure and modular architecture are initialized.
        - Data cleaning, EDA, preprocessing, model training, evaluation, and
          prediction modules are ready for incremental implementation.
        """
    )


def render_prediction_placeholder() -> None:
    """Render the prediction view without generating any fake predictions."""
    st.header("House Price Prediction")

    try:
        load_model(DEFAULT_MODEL_PATH)
        st.info(
            "A model file was found, but the prediction workflow in "
            "`src/prediction.py` is not implemented yet."
        )
    except FileNotFoundError:
        st.warning(
            "No trained model is available yet. Train and save a model via "
            "`main.py` before running predictions."
        )
    except RuntimeError as exc:
        st.error(f"Could not load model artifact: {exc}")


def render_eda_placeholder() -> None:
    """Render the EDA and insights placeholder page."""
    st.header("Exploratory Data Analysis & Insights")
    st.info(
        "EDA charts and evaluation reports will appear here once generated "
        "by `src/eda.py` and `src/evaluation.py`."
    )


def main() -> None:
    """Run the Streamlit application."""
    configure_page()
    selected_page = render_sidebar()

    if selected_page == "Overview":
        render_overview()
    elif selected_page == "Price Prediction":
        render_prediction_placeholder()
    elif selected_page == "EDA & Insights":
        render_eda_placeholder()


if __name__ == "__main__":
    main()
