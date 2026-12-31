"""Page 5: Model Performance – real test metrics, residual diagnostics & training metadata."""

from pathlib import Path
from typing import Any, Dict
import html

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from ui.layout import (
    COLORS,
    apply_dark_plotly_theme,
    render_empty_state,
    render_kpi_card,
    render_model_unavailable_notice,
    render_section_header,
)
from ui.state import CHARTS_DIR, REPORTS_DIR


def _render_diagnostic_chart(chart_stem: str, caption: str) -> None:
    """Render an interactive Plotly HTML chart if saved, else fallback to PNG."""
    html_path = CHARTS_DIR / f"{chart_stem}.html"
    png_path = CHARTS_DIR / f"{chart_stem}.png"

    if html_path.exists():
        components.html(html_path.read_text(encoding="utf-8"), height=520, scrolling=True)
    elif png_path.exists():
        st.image(str(png_path), caption=caption, use_container_width=True)
    else:
        render_empty_state(
            title=f"{caption} Not Generated Yet",
            description=f"Run `python main.py` to generate `{chart_stem}.html` / `.png` in outputs/charts/.",
            icon="📊",
        )


def render(model_status: Dict[str, Any]) -> None:
    """Render the complete Model Performance page using real saved evaluation data only."""
    render_section_header(
        "Model Performance",
        "Held-out test evaluation metrics, residual analysis, learned feature weights, and training details.",
    )

    if not model_status.get("available"):
        render_model_unavailable_notice(model_status)
        return

    meta = model_status.get("metadata") or {}
    eval_metrics = meta.get("evaluation_metrics") or {}
    test_m = eval_metrics.get("test") or {}
    train_m = eval_metrics.get("train") or {}
    ds_info = meta.get("dataset_info") or {}
    feats = meta.get("feature_names") or {}
    currency = meta.get("currency", "Dataset Currency")
    price_unit = meta.get("target_price_unit", "Original dataset price units")
    model_name = meta.get("model_name", "LinearRegression")

    # 1. Held-Out Test Metric KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        val = test_m.get("mae")
        render_kpi_card(
            label="Test MAE",
            value=f"{val:,.2f}" if isinstance(val, (int, float)) else "—",
            subtitle=f"Avg absolute error ({currency})",
            icon="📏",
            accent=COLORS["purple"],
        )
    with c2:
        val = test_m.get("mse")
        render_kpi_card(
            label="Test MSE",
            value=f"{val:,.0f}" if isinstance(val, (int, float)) else "—",
            subtitle=f"Squared error ({currency})²",
            icon="🧮",
            accent=COLORS["indigo"],
        )
    with c3:
        val = test_m.get("rmse")
        render_kpi_card(
            label="Test RMSE",
            value=f"{val:,.2f}" if isinstance(val, (int, float)) else "—",
            subtitle=f"Penalizes large errors ({currency})",
            icon="📐",
            accent=COLORS["cyan"],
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

    # 2. Model Type & Training Information + Train vs Test Generalization
    info_col, comp_col = st.columns([1.25, 1.0], gap="large")
    with info_col:
        st.markdown("#### Model & Training Specification")
        st.markdown(
            f"""
            <div class="surface-card">
                <h4>{html.escape(model_name)} Pipeline Metadata</h4>
                <p>
                    <strong>Algorithm:</strong> Scikit-learn <code>{html.escape(model_name)}</code>
                    (v{html.escape(str(meta.get('sklearn_version', 'N/A')))})<br/>
                    <strong>Trained On (UTC):</strong> <code>{html.escape(str(meta.get('training_date', 'Unknown')))}</code><br/>
                    <strong>Fit Duration:</strong> {meta.get('training_duration_seconds', 0):.4f}s<br/>
                    <strong>Dataset Split:</strong> {ds_info.get('train_rows', 0):,} train /
                    {ds_info.get('test_rows', 0):,} test
                    (<code>test_size={ds_info.get('test_size', 0.2)}</code>,
                    <code>random_state={ds_info.get('random_state', 42)}</code>)<br/>
                    <strong>Target &amp; Currency:</strong> <code>{html.escape(str(ds_info.get('target_column', 'N/A')))}</code>
                    &bull; {html.escape(currency)} ({html.escape(price_unit)})<br/>
                    <strong>Input Features:</strong> {len(feats.get('input_features', []))}
                    ({len(feats.get('numeric_features', []))} numeric, {len(feats.get('categorical_features', []))} categorical)
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with comp_col:
        st.markdown("#### Train vs. Test Comparison")
        if train_m and test_m:
            comp_df = pd.DataFrame(
                {
                    "Metric": [f"MAE ({currency})", f"RMSE ({currency})", "R² (Unitless)"],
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
        else:
            render_empty_state(
                title="Comparison Table Unavailable",
                description="Both train and test metrics are required to display generalization comparison.",
                icon="ℹ️",
            )

    # 3. Actual vs. Predicted & Residual Analysis Tabs
    st.markdown("#### Diagnostic Visualizations")
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🎯 Actual vs. Predicted",
            "📊 Residual Distribution",
            "📈 Residuals vs. Predicted",
            "⚖️ Learned Coefficients",
        ]
    )
    with tab1:
        _render_diagnostic_chart("actual_vs_predicted", "Actual vs. Predicted House Prices")
    with tab2:
        _render_diagnostic_chart("residual_distribution", "Prediction Residual Distribution")
    with tab3:
        _render_diagnostic_chart("residuals_vs_predicted", "Residuals vs. Predicted Values")
    with tab4:
        top_coefs = meta.get("learned_parameters", {}).get("top_coefficients", [])
        if top_coefs:
            coef_df = pd.DataFrame(top_coefs)
            fig = px.bar(
                coef_df,
                x="coefficient",
                y="feature",
                orientation="h",
                title="Top Learned Linear Regression Feature Weights",
                color="coefficient",
                color_continuous_scale=[COLORS["red"], COLORS["indigo"], COLORS["green"]],
            )
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            apply_dark_plotly_theme(fig)
            st.plotly_chart(fig, use_container_width=True)
        else:
            render_empty_state(
                title="Coefficients Not Available",
                description="Re-run `python main.py` to export learned Linear Regression coefficients.",
                icon="⚖️",
            )

    # 4. Plain-Language Metric Explanations
    st.markdown("#### Plain-Language Metric Guide")
    m_c1, m_c2 = st.columns(2, gap="medium")
    with m_c1:
        st.markdown(
            f"""
            <div class="surface-card">
                <h4>📏 MAE (Mean Absolute Error)</h4>
                <p>
                    The average dollar/unit gap between predicted and actual prices.
                    Lower is better. Reported directly in <strong>{html.escape(currency)}</strong>.
                </p>
            </div>
            <div class="surface-card">
                <h4>🧮 MSE (Mean Squared Error)</h4>
                <p>
                    The average of squared prediction errors. Squaring penalizes large
                    pricing mistakes much more heavily than small ones.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m_c2:
        st.markdown(
            f"""
            <div class="surface-card">
                <h4>📐 RMSE (Root Mean Squared Error)</h4>
                <p>
                    The square root of MSE, bringing error back into original price units
                    (<strong>{html.escape(currency)}</strong>) while still penalizing large outliers.
                </p>
            </div>
            <div class="surface-card">
                <h4>🎯 R² (Coefficient of Determination)</h4>
                <p>
                    Measures how much price variation the model explains compared to simply
                    guessing the average price. <strong>Important:</strong> R² is <em>not</em>
                    classification accuracy—it is a regression goodness-of-fit score.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    eval_report = REPORTS_DIR / "model_evaluation_report.md"
    if eval_report.exists():
        with st.expander("📄 View Full Saved Evaluation Report"):
            st.markdown(eval_report.read_text(encoding="utf-8"))
