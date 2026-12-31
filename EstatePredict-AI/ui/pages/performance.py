"""Page 5: Model Performance – real held-out test metrics and diagnostics."""

from typing import Any, Dict

import pandas as pd
import plotly.express as px
import streamlit as st

from ui.layout import (
    COLORS,
    apply_dark_plotly_theme,
    render_kpi_card,
    render_model_unavailable_notice,
    render_section_header,
)
from ui.state import CHARTS_DIR, REPORTS_DIR


def render(model_status: Dict[str, Any]) -> None:
    """Render the Model Performance page using real saved evaluation metrics only."""
    render_section_header(
        "Model Performance",
        "Held-out test evaluation metrics, learned Linear Regression weights, and residual diagnostics.",
    )

    if not model_status["available"]:
        render_model_unavailable_notice(model_status)
        return

    meta = model_status["metadata"] or {}
    eval_metrics = meta.get("evaluation_metrics", {})
    test_m = eval_metrics.get("test") or {}
    train_m = eval_metrics.get("train") or {}
    currency = meta.get("currency", "Dataset Currency")

    # 4 Evaluation KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        val = test_m.get("mae")
        render_kpi_card(
            label="Test MAE",
            value=f"{val:,.2f}" if isinstance(val, (int, float)) else "—",
            subtitle=f"Average absolute error ({currency})",
            icon="📏",
            accent=COLORS["purple"],
        )
    with c2:
        val = test_m.get("rmse")
        render_kpi_card(
            label="Test RMSE",
            value=f"{val:,.2f}" if isinstance(val, (int, float)) else "—",
            subtitle=f"Penalizes larger errors ({currency})",
            icon="📐",
            accent=COLORS["cyan"],
        )
    with c3:
        val = test_m.get("mse")
        render_kpi_card(
            label="Test MSE",
            value=f"{val:,.0f}" if isinstance(val, (int, float)) else "—",
            subtitle=f"Squared error ({currency})²",
            icon="🧮",
            accent=COLORS["indigo"],
        )
    with c4:
        val = test_m.get("r2")
        render_kpi_card(
            label="Test R²",
            value=f"{val:.4f}" if isinstance(val, (int, float)) else "—",
            subtitle="Variance explained (NOT accuracy)",
            icon="🎯",
            accent=COLORS["green"],
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="surface-card">
            <h4>Understanding Regression Metrics ({currency})</h4>
            <p>
                <strong>MAE</strong> and <strong>RMSE</strong> measure typical prediction error in
                actual price units (<strong>{currency}</strong>). <strong>R²</strong> measures the
                proportion of house price variance explained by the model—it is <strong>not</strong>
                classification accuracy.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([1.0, 1.35], gap="large")

    with left_col:
        st.markdown("#### Train vs. Test Generalization")
        if train_m and test_m:
            comp_df = pd.DataFrame(
                {
                    "Metric": ["MAE", "RMSE", "R²"],
                    "Training Set": [
                        f"{train_m.get('mae', 0):,.2f}",
                        f"{train_m.get('rmse', 0):,.2f}",
                        f"{train_m.get('r2', 0):.4f}",
                    ],
                    "Testing Set": [
                        f"{test_m.get('mae', 0):,.2f}",
                        f"{test_m.get('rmse', 0):,.2f}",
                        f"{test_m.get('r2', 0):.4f}",
                    ],
                }
            )
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

    with right_col:
        st.markdown("#### Top Learned Linear Regression Coefficients")
        top_coefs = meta.get("learned_parameters", {}).get("top_coefficients", [])
        if top_coefs:
            coef_df = pd.DataFrame(top_coefs)
            fig = px.bar(
                coef_df,
                x="coefficient",
                y="feature",
                orientation="h",
                title="Largest-Magnitude Feature Weights",
                color="coefficient",
                color_continuous_scale=[COLORS["red"], COLORS["indigo"], COLORS["green"]],
            )
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            apply_dark_plotly_theme(fig)
            st.plotly_chart(fig, use_container_width=True)

    # Display exported diagnostic plots if generated
    diag_charts = [
        ("Actual vs. Predicted", CHARTS_DIR / "actual_vs_predicted.png"),
        ("Residual Distribution", CHARTS_DIR / "residual_distribution.png"),
        ("Residuals vs. Predicted", CHARTS_DIR / "residuals_vs_predicted.png"),
    ]
    existing_diags = [(title, p) for title, p in diag_charts if p.exists()]
    if existing_diags:
        st.markdown("#### Evaluation Diagnostic Plots")
        cols = st.columns(len(existing_diags))
        for col, (title, img_path) in zip(cols, existing_diags):
            with col:
                st.image(str(img_path), caption=title, use_container_width=True)

    eval_report = REPORTS_DIR / "model_evaluation_report.md"
    if eval_report.exists():
        with st.expander("📄 View Full Evaluation Report"):
            st.markdown(eval_report.read_text(encoding="utf-8"))
