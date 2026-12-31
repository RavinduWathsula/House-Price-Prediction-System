"""Main Streamlit application entry point for EstatePredict AI.

Keeps `app.py` clean and focused strictly on application configuration,
branding, sidebar navigation, and routing to modular page views in `ui/pages/`.
All Machine Learning logic remains decoupled inside `src/`.
"""

from typing import Callable, Dict, Any
import streamlit as st

from ui.layout import (
    apply_custom_branding,
    render_brand_header,
    render_page_safely,
    render_sidebar,
)
from ui.pages import (
    about,
    analytics,
    dashboard,
    explorer,
    performance,
    predictor,
)
from ui.state import get_model_status, init_session_state

PAGE_ROUTES: Dict[str, Callable[[Dict[str, Any]], None]] = {
    "Dashboard Overview": dashboard.render,
    "House Price Predictor": predictor.render,
    "Property Explorer": explorer.render,
    "Dataset Analytics": analytics.render,
    "Model Performance": performance.render,
    "About Project": about.render,
}


def configure_page() -> None:
    """Configure Streamlit page metadata and wide layout."""
    st.set_page_config(
        page_title="EstatePredict AI – Smart House Price Prediction System",
        page_icon="🏠",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def main() -> None:
    """Launch the EstatePredict AI Streamlit application."""
    configure_page()
    apply_custom_branding()
    init_session_state()

    model_status = get_model_status()
    selected_page = render_sidebar(model_status)

    render_brand_header()
    page_renderer = PAGE_ROUTES.get(selected_page, dashboard.render)
    render_page_safely(page_renderer, model_status)


if __name__ == "__main__":
    main()
