"""Premium dark SaaS design system, branding, KPI cards, and layout components."""

from typing import Any, Callable, Dict, List, Optional
import html

import plotly.graph_objects as go
import streamlit as st

from ui.state import NAVIGATION_PAGES, get_processed_dataset_path

# Design palette tokens
COLORS = {
    "bg_main": "#0B1020",
    "bg_secondary": "#111827",
    "bg_card": "#172033",
    "purple": "#8B5CF6",
    "indigo": "#6366F1",
    "cyan": "#22D3EE",
    "green": "#22C55E",
    "red": "#EF4444",
    "text_main": "#F8FAFC",
    "text_secondary": "#94A3B8",
}

PAGE_ICONS = {
    "Dashboard Overview": "📊",
    "House Price Predictor": "🏷️",
    "Property Explorer": "🏡",
    "Dataset Analytics": "📈",
    "Model Performance": "🎯",
    "About Project": "ℹ️",
}


def apply_custom_branding() -> None:
    """Inject carefully scoped CSS for a polished dark fintech/SaaS dashboard."""
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

            html, body, [class*="css"] {
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            }

            /* Main app and sidebar surfaces */
            .stApp {
                background: radial-gradient(circle at 12% 0%, rgba(139, 92, 246, 0.10), transparent 36%),
                            radial-gradient(circle at 90% 8%, rgba(34, 211, 238, 0.08), transparent 32%),
                            #0B1020;
                color: #F8FAFC;
            }

            section[data-testid="stSidebar"] {
                background-color: #111827;
                border-right: 1px solid rgba(148, 163, 184, 0.14);
            }

            section[data-testid="stSidebar"] .stRadio > div {
                gap: 0.35rem;
            }

            section[data-testid="stSidebar"] .stRadio label {
                background-color: transparent;
                border: 1px solid transparent;
                border-radius: 10px;
                padding: 0.55rem 0.75rem;
                transition: background-color 0.18s ease, border-color 0.18s ease, transform 0.18s ease;
            }

            section[data-testid="stSidebar"] .stRadio label:hover {
                background-color: rgba(139, 92, 246, 0.12);
                border-color: rgba(139, 92, 246, 0.35);
            }

            /* Sidebar brand block */
            .sidebar-brand {
                padding: 0.9rem 1rem;
                border-radius: 14px;
                background: linear-gradient(135deg, rgba(139, 92, 246, 0.18) 0%, rgba(99, 102, 241, 0.12) 100%);
                border: 1px solid rgba(139, 92, 246, 0.30);
                margin-bottom: 1rem;
            }
            .sidebar-brand-title {
                font-size: 1.15rem;
                font-weight: 800;
                color: #F8FAFC;
                letter-spacing: -0.02em;
                margin: 0;
            }
            .sidebar-brand-sub {
                font-size: 0.78rem;
                color: #94A3B8;
                margin: 0.25rem 0 0 0;
            }
            .sidebar-pill {
                display: inline-block;
                margin-top: 0.55rem;
                padding: 0.16rem 0.55rem;
                border-radius: 999px;
                font-size: 0.70rem;
                font-weight: 600;
                color: #22D3EE;
                background: rgba(34, 211, 238, 0.12);
                border: 1px solid rgba(34, 211, 238, 0.28);
            }

            /* Status badges in sidebar */
            .status-pill {
                display: flex;
                align-items: center;
                justify-content: space-between;
                padding: 0.55rem 0.75rem;
                border-radius: 10px;
                background-color: #172033;
                border: 1px solid rgba(148, 163, 184, 0.14);
                margin-bottom: 0.5rem;
                font-size: 0.82rem;
            }
            .status-label {
                color: #94A3B8;
                font-weight: 500;
            }
            .status-value-ready {
                color: #22C55E;
                font-weight: 700;
            }
            .status-value-warn {
                color: #F59E0B;
                font-weight: 700;
            }
            .status-value-error {
                color: #EF4444;
                font-weight: 700;
            }

            /* Hero header */
            .hero-header {
                padding: 1.5rem 1.75rem;
                border-radius: 16px;
                background: linear-gradient(135deg, #172033 0%, #111827 65%, rgba(99, 102, 241, 0.16) 100%);
                border: 1px solid rgba(139, 92, 246, 0.28);
                box-shadow: 0 10px 30px rgba(0, 0, 0, 0.28);
                margin-bottom: 1.5rem;
            }
            .hero-eyebrow {
                display: inline-block;
                font-size: 0.72rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                color: #22D3EE;
                background: rgba(34, 211, 238, 0.10);
                border: 1px solid rgba(34, 211, 238, 0.25);
                padding: 0.22rem 0.65rem;
                border-radius: 999px;
                margin-bottom: 0.65rem;
            }
            .hero-title {
                margin: 0;
                font-size: 1.9rem;
                font-weight: 800;
                color: #F8FAFC;
                letter-spacing: -0.025em;
                line-height: 1.2;
            }
            .hero-desc {
                margin: 0.45rem 0 0 0;
                font-size: 0.96rem;
                color: #94A3B8;
                max-width: 52rem;
                line-height: 1.55;
            }

            /* KPI Cards */
            .kpi-card {
                background-color: #172033;
                border: 1px solid rgba(148, 163, 184, 0.16);
                border-radius: 14px;
                padding: 1.15rem 1.25rem;
                height: 100%;
                transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
                box-shadow: 0 4px 16px rgba(0, 0, 0, 0.18);
            }
            .kpi-card:hover {
                transform: translateY(-2px);
                border-color: rgba(139, 92, 246, 0.55);
                box-shadow: 0 10px 24px rgba(139, 92, 246, 0.14);
            }
            .kpi-top {
                display: flex;
                align-items: center;
                justify-content: space-between;
                margin-bottom: 0.65rem;
            }
            .kpi-label {
                font-size: 0.80rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                color: #94A3B8;
            }
            .kpi-icon {
                width: 34px;
                height: 34px;
                border-radius: 10px;
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 1rem;
            }
            .kpi-value {
                font-size: 1.65rem;
                font-weight: 800;
                color: #F8FAFC;
                letter-spacing: -0.02em;
                line-height: 1.2;
                margin-bottom: 0.35rem;
            }
            .kpi-sub {
                font-size: 0.80rem;
                color: #94A3B8;
            }

            /* Content & Info Cards */
            .surface-card {
                background-color: #172033;
                border: 1px solid rgba(148, 163, 184, 0.16);
                border-radius: 14px;
                padding: 1.25rem 1.4rem;
                margin-bottom: 1rem;
                box-shadow: 0 4px 16px rgba(0, 0, 0, 0.16);
            }
            .surface-card h4 {
                margin: 0 0 0.45rem 0;
                color: #F8FAFC;
                font-weight: 700;
                font-size: 1.05rem;
            }
            .surface-card p {
                margin: 0;
                color: #94A3B8;
                font-size: 0.90rem;
                line-height: 1.55;
            }

            /* Empty State Card */
            .empty-state {
                background: linear-gradient(180deg, #172033 0%, #111827 100%);
                border: 1px dashed rgba(139, 92, 246, 0.42);
                border-radius: 16px;
                padding: 1.75rem 1.6rem;
                margin: 0.75rem 0 1.25rem 0;
            }
            .empty-state-error {
                border-color: rgba(239, 68, 68, 0.55);
            }
            .empty-state-title {
                font-size: 1.15rem;
                font-weight: 700;
                color: #F8FAFC;
                margin: 0 0 0.45rem 0;
            }
            .empty-state-desc {
                font-size: 0.92rem;
                color: #94A3B8;
                margin: 0 0 0.9rem 0;
                line-height: 1.55;
            }
            .empty-state-steps {
                margin: 0;
                padding-left: 1.2rem;
                color: #CBD5E1;
                font-size: 0.88rem;
                line-height: 1.7;
            }

            /* Section headers */
            .section-header {
                margin: 0.35rem 0 1rem 0;
            }
            .section-title {
                font-size: 1.32rem;
                font-weight: 700;
                color: #F8FAFC;
                margin: 0;
                letter-spacing: -0.015em;
            }
            .section-subtitle {
                font-size: 0.88rem;
                color: #94A3B8;
                margin: 0.25rem 0 0 0;
            }

            /* Prediction Result Highlight Card */
            .prediction-result-card {
                background: linear-gradient(135deg, rgba(139, 92, 246, 0.22) 0%, rgba(99, 102, 241, 0.16) 55%, rgba(34, 211, 238, 0.12) 100%);
                border: 1px solid rgba(139, 92, 246, 0.50);
                border-radius: 16px;
                padding: 1.5rem 1.75rem;
                margin-top: 1rem;
            }
            .prediction-result-label {
                font-size: 0.82rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                color: #22D3EE;
                margin-bottom: 0.35rem;
            }
            .prediction-result-value {
                font-size: 2.25rem;
                font-weight: 800;
                color: #F8FAFC;
                letter-spacing: -0.03em;
                margin: 0;
            }
            .prediction-result-meta {
                font-size: 0.85rem;
                color: #CBD5E1;
                margin-top: 0.45rem;
            }

            /* Polish Streamlit buttons */
            .stButton > button, .stFormSubmitButton > button {
                border-radius: 10px;
                font-weight: 600;
                transition: transform 0.15s ease, box-shadow 0.15s ease;
            }
            .stButton > button:hover, .stFormSubmitButton > button:hover {
                transform: translateY(-1px);
                box-shadow: 0 6px 18px rgba(139, 92, 246, 0.30);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_feature_label(column_name: str) -> str:
    """Convert a snake_case column name into a clean, readable UI label."""
    return column_name.replace("_", " ").strip().title()


def render_brand_header() -> None:
    """Render the clean, executive hero header banner."""
    st.markdown(
        """
        <div class="hero-header">
            <div class="hero-eyebrow">Real Estate Analytics &amp; ML Platform</div>
            <h1 class="hero-title">🏠 EstatePredict AI</h1>
            <p class="hero-desc">
                Smart House Price Prediction System powered by a leak-free Scikit-learn
                Linear Regression pipeline, transparent model evaluation, and interactive
                real estate analytics.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, subtitle: str) -> None:
    """Render a consistent section heading and subtitle."""
    st.markdown(
        f"""
        <div class="section-header">
            <h2 class="section-title">{html.escape(title)}</h2>
            <p class="section-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str,
    icon: str,
    accent: str = "#8B5CF6",
) -> None:
    """Render an elevated dark KPI card with hover transition and icon badge."""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-label">{html.escape(label)}</span>
                <span class="kpi-icon" style="background: {accent}22; border: 1px solid {accent}55;">{icon}</span>
            </div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-sub">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(
    title: str,
    description: str,
    steps: Optional[List[str]] = None,
    icon: str = "⚡",
    is_error: bool = False,
) -> None:
    """Render a polished dark empty state or error notice card."""
    extra_cls = " empty-state-error" if is_error else ""
    steps_html = ""
    if steps:
        items = "".join(f"<li>{html.escape(step)}</li>" for step in steps)
        steps_html = f"<ol class='empty-state-steps'>{items}</ol>"

    st.markdown(
        f"""
        <div class="empty-state{extra_cls}">
            <div class="empty-state-title">{icon} {html.escape(title)}</div>
            <p class="empty-state-desc">{html.escape(description)}</p>
            {steps_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_model_unavailable_notice(model_status: Dict[str, Any]) -> None:
    """Display a polished, honest empty state when the trained model is unavailable."""
    if model_status["status"] == "missing":
        render_empty_state(
            title="Trained Model Pipeline Unavailable",
            description=(
                "No serialized Linear Regression pipeline was found in models/. "
                "To guarantee complete accuracy and honesty, EstatePredict AI never "
                "displays simulated predictions or placeholder metrics."
            ),
            steps=[
                "Place a real housing CSV dataset inside EstatePredict-AI/data/raw/.",
                "Run `python main.py` from your Python environment to clean, analyze, train, and save the pipeline.",
                "Refresh this page to unlock live house price predictions and real evaluation diagnostics.",
            ],
            icon="🔒",
            is_error=False,
        )
    else:
        render_empty_state(
            title="Model Artifact Could Not Be Loaded",
            description=model_status["message"],
            steps=[
                "Verify `models/linear_regression_pipeline.joblib` and `models/linear_regression_metadata.json`.",
                "Re-run `python main.py` to regenerate fresh, verified model artifacts.",
            ],
            icon="⚠️",
            is_error=True,
        )


def render_sidebar(model_status: Dict[str, Any]) -> str:
    """Render the branded dark sidebar with navigation and live system status."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <p class="sidebar-brand-title">🏠 EstatePredict AI</p>
                <p class="sidebar-brand-sub">Real Estate Intelligence Suite</p>
                <span class="sidebar-pill">Linear Regression • v0.1</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("##### Navigation")
        selected_page = st.radio(
            "Navigation",
            options=NAVIGATION_PAGES,
            index=NAVIGATION_PAGES.index(st.session_state["active_page"]),
            format_func=lambda name: f"{PAGE_ICONS.get(name, '•')}  {name}",
            key="sidebar_nav_radio",
            label_visibility="collapsed",
        )
        st.session_state["active_page"] = selected_page

        st.divider()
        st.markdown("##### System Status")

        if model_status["available"]:
            model_pill = '<span class="status-value-ready">● Ready</span>'
        elif model_status["status"] == "missing":
            model_pill = '<span class="status-value-warn">● Not Trained</span>'
        else:
            model_pill = '<span class="status-value-error">● Error</span>'

        dataset_path = get_processed_dataset_path()
        data_pill = (
            '<span class="status-value-ready">● Ready</span>'
            if dataset_path is not None
            else '<span class="status-value-warn">● Missing</span>'
        )

        st.markdown(
            f"""
            <div class="status-pill">
                <span class="status-label">ML Pipeline</span>
                {model_pill}
            </div>
            <div class="status-pill">
                <span class="status-label">Cleaned Data</span>
                {data_pill}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()
        st.caption("Modular ML Architecture • Scikit-learn + Plotly + Streamlit")

    return selected_page


def apply_dark_plotly_theme(fig: go.Figure) -> go.Figure:
    """Style a Plotly figure to blend seamlessly with the dark SaaS palette."""
    fig.update_layout(
        paper_bgcolor="rgba(23, 32, 51, 0.0)",
        plot_bgcolor="rgba(17, 24, 39, 0.65)",
        font={"color": COLORS["text_main"], "family": "Inter, sans-serif"},
        title_font={"color": COLORS["text_main"], "size": 16},
        xaxis={
            "gridcolor": "rgba(148, 163, 184, 0.12)",
            "zerolinecolor": "rgba(148, 163, 184, 0.20)",
            "color": COLORS["text_secondary"],
        },
        yaxis={
            "gridcolor": "rgba(148, 163, 184, 0.12)",
            "zerolinecolor": "rgba(148, 163, 184, 0.20)",
            "color": COLORS["text_secondary"],
        },
        margin={"l": 20, "r": 20, "t": 48, "b": 20},
    )
    return fig


def render_page_safely(
    page_renderer: Callable[[Dict[str, Any]], None],
    model_status: Dict[str, Any],
) -> None:
    """Execute a page renderer with top-level UI exception handling."""
    try:
        page_renderer(model_status)
    except Exception as exc:
        render_empty_state(
            title="Page Rendering Error",
            description=f"An unexpected error occurred while rendering this view: {exc}",
            icon="⚠️",
            is_error=True,
        )
