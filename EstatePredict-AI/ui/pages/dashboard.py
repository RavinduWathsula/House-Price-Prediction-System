"""Page 1: Dashboard Overview – executive summary of real dataset and model state."""

from typing import Any, Dict

import plotly.express as px
import streamlit as st

from src.data_loader import detect_target_price_column
from ui.layout import (
    COLORS,
    apply_dark_plotly_theme,
    render_empty_state,
    render_kpi_card,
    render_section_header,
)
from ui.state import get_workspace_artifact_counts, load_cleaned_dataset


def render(model_status: Dict[str, Any]) -> None:
    """Render the executive Dashboard Overview using real workspace artifacts only."""
    render_section_header(
        "Dashboard Overview",
        "Live status of your housing dataset, trained Linear Regression pipeline, and saved analytics artifacts.",
    )

    df, dataset_path, data_err = load_cleaned_dataset()
    chart_count, report_count = get_workspace_artifact_counts()
    meta = model_status.get("metadata") or {}
    test_metrics = meta.get("evaluation_metrics", {}).get("test") or {}
    currency = meta.get("currency", "Dataset Units")

    # Top KPI Strip (strictly real values; never fabricated)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi_card(
            label="ML Pipeline",
            value="Ready" if model_status["available"] else "Not Trained",
            subtitle=meta.get("model_name", "Scikit-learn LinearRegression"),
            icon="🤖",
            accent=COLORS["green"] if model_status["available"] else COLORS["purple"],
        )
    with col2:
        render_kpi_card(
            label="Cleaned Properties",
            value=f"{len(df):,}" if df is not None else "0",
            subtitle=(
                f"{df.shape[1]} features • {dataset_path.name}"
                if df is not None and dataset_path is not None
                else "Awaiting real CSV in data/raw/"
            ),
            icon="🏘️",
            accent=COLORS["cyan"],
        )
    with col3:
        r2_val = test_metrics.get("r2")
        render_kpi_card(
            label="Test R² Score",
            value=f"{r2_val:.4f}" if isinstance(r2_val, (int, float)) else "—",
            subtitle=(
                "Variance explained (not accuracy)"
                if isinstance(r2_val, (int, float))
                else "Train model to compute"
            ),
            icon="🎯",
            accent=COLORS["indigo"],
        )
    with col4:
        rmse_val = test_metrics.get("rmse")
        render_kpi_card(
            label="Test RMSE",
            value=f"{rmse_val:,.0f}" if isinstance(rmse_val, (int, float)) else "—",
            subtitle=(
                f"Unit: {currency}"
                if isinstance(rmse_val, (int, float))
                else f"Artifacts: {chart_count} charts • {report_count} reports"
            ),
            icon="📐",
            accent=COLORS["purple"],
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    if data_err:
        render_empty_state(
            title="Cleaned Dataset Load Error",
            description=data_err,
            icon="⚠️",
            is_error=True,
        )

    left_col, right_col = st.columns([1.15, 1.35], gap="large")

    with left_col:
        st.markdown("#### Active System Snapshot")
        if model_status["available"]:
            ds_info = meta.get("dataset_info", {})
            feats = meta.get("feature_names", {})
            st.markdown(
                f"""
                <div class="surface-card">
                    <h4>Trained Model Specification</h4>
                    <p>
                        <strong>Algorithm:</strong> {meta.get('model_name', 'LinearRegression')}<br/>
                        <strong>Target Column:</strong> <code>{ds_info.get('target_column', 'N/A')}</code><br/>
                        <strong>Currency / Unit:</strong> {currency}<br/>
                        <strong>Train / Test Rows:</strong> {ds_info.get('train_rows', 0):,} / {ds_info.get('test_rows', 0):,}<br/>
                        <strong>Selected Features:</strong> {len(feats.get('input_features', []))}
                        ({len(feats.get('numeric_features', []))} numeric, {len(feats.get('categorical_features', []))} categorical)<br/>
                        <strong>Trained (UTC):</strong> <code>{meta.get('training_date', 'Unknown')}</code>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            render_empty_state(
                title="Ready for Your Housing Dataset",
                description=(
                    "Your modular ML pipeline is built and waiting for real housing data. "
                    "No fake KPIs or sample predictions are shown."
                ),
                steps=[
                    "Add a real housing CSV dataset into EstatePredict-AI/data/raw/.",
                    "Run `python main.py` to execute inspection, cleaning, EDA, training, evaluation, and Joblib persistence.",
                    "Explore live predictions, interactive charts, and real test metrics across all 6 dashboard views.",
                ],
                icon="🚀",
            )

    with right_col:
        st.markdown("#### Price Distribution Preview")
        if df is not None:
            target_col = meta.get("dataset_info", {}).get("target_column") or detect_target_price_column(df)
            if target_col and target_col in df.columns:
                fig = px.histogram(
                    df,
                    x=target_col,
                    nbins=36,
                    title=f"Cleaned Dataset Price Distribution ({target_col})",
                    color_discrete_sequence=[COLORS["purple"]],
                )
                apply_dark_plotly_theme(fig)
                st.plotly_chart(fig, use_container_width=True)
            else:
                render_empty_state(
                    title="Target Price Column Not Identified",
                    description="Cleaned dataset is loaded, but no numeric price column was auto-detected.",
                    icon="📊",
                )
        else:
            render_empty_state(
                title="No Market Chart Yet",
                description=(
                    "Once a cleaned housing dataset is saved inside data/processed/, "
                    "an interactive distribution preview will render here automatically."
                ),
                icon="📉",
            )
