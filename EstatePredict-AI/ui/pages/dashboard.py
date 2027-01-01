"""Page 1: Creative Dashboard Overview – Executive Real Estate Intelligence Command Center.

Displays 100% real dataset and model artifacts in a modern dark fintech/SaaS
bento layout: quick-navigation actions, KPI cards with visual meters, zoomed
price distribution, market tier donut chart, interactive dark geospatial map
(when lat/long exist), and Model DNA + top learned price drivers.
"""

from datetime import datetime
from typing import Any, Dict, Optional
import html

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.eda import detect_eda_columns
from ui.layout import (
    COLORS,
    apply_dark_plotly_theme,
    render_empty_state,
    render_kpi_card,
)
from ui.state import get_workspace_artifact_counts, load_cleaned_dataset


def _navigate_to(page_name: str) -> None:
    """Callback to smoothly switch sidebar navigation to another page."""
    st.session_state["active_page"] = page_name
    st.session_state["sidebar_nav_radio"] = page_name


def _format_utc_date(iso_str: Optional[str]) -> str:
    """Format an ISO timestamp cleanly for executive cards."""
    if not iso_str:
        return "Not trained yet"
    try:
        dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        return dt.strftime("%b %d, %Y • %H:%M UTC")
    except ValueError:
        return str(iso_str)


def _find_lat_lon_columns(df: pd.DataFrame) -> tuple[Optional[str], Optional[str]]:
    """Detect latitude and longitude columns if present in the dataset."""
    lat_col = next((c for c in df.columns if c.lower() in {"lat", "latitude"}), None)
    lon_col = next((c for c in df.columns if c.lower() in {"long", "lon", "lng", "longitude"}), None)
    return lat_col, lon_col


def render(model_status: Dict[str, Any]) -> None:
    """Render the creative Dashboard Overview using real data and model results only."""
    df, dataset_path, data_err = load_cleaned_dataset()
    chart_count, report_count = get_workspace_artifact_counts()
    meta = model_status.get("metadata") or {}
    ds_info = meta.get("dataset_info") or {}
    test_metrics = meta.get("evaluation_metrics", {}).get("test") or {}
    feats = meta.get("feature_names") or {}
    currency = meta.get("currency", "Dataset Units")
    market = ds_info.get("geographic_market", "Real Estate Analytics Workspace")

    # 1. Creative Executive Pulse Bar + Quick Action Navigation
    pulse_pills = [
        f"🌍 {market}",
        f"💱 {currency}",
        f"🤖 {meta.get('model_name', 'LinearRegression')}" if model_status["available"] else "⏳ Model Not Trained",
        f"📊 {chart_count} Charts • {report_count} Reports",
    ]
    pills_html = "".join(
        f'<span style="display:inline-block; margin:0 0.45rem 0.4rem 0; padding:0.28rem 0.72rem; '
        f'border-radius:999px; font-size:0.78rem; font-weight:600; color:#E2E8F0; '
        f'background:rgba(139,92,246,0.14); border:1px solid rgba(139,92,246,0.34);">{html.escape(p)}</span>'
        for p in pulse_pills
    )

    st.markdown(
        f"""
        <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between;
                    margin-bottom:1rem; padding:0.85rem 1.15rem; border-radius:14px;
                    background:linear-gradient(90deg, rgba(23,32,51,0.95) 0%, rgba(17,24,39,0.92) 100%);
                    border:1px solid rgba(148,163,184,0.16);">
            <div>
                <div style="font-size:1.2rem; font-weight:800; color:#F8FAFC; margin-bottom:0.35rem;">
                    ✨ Market Intelligence Overview
                </div>
                <div>{pills_html}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Quick-Action Buttons
    qa1, qa2, qa3, qa4 = st.columns(4, gap="small")
    with qa1:
        st.button(
            "🏷️ Predict a Property",
            type="primary",
            width="stretch",
            on_click=_navigate_to,
            args=("House Price Predictor",),
        )
    with qa2:
        st.button(
            "🏡 Explore Properties",
            width="stretch",
            on_click=_navigate_to,
            args=("Property Explorer",),
        )
    with qa3:
        st.button(
            "📈 Dataset Analytics",
            width="stretch",
            on_click=_navigate_to,
            args=("Dataset Analytics",),
        )
    with qa4:
        st.button(
            "🎯 Model Performance",
            width="stretch",
            on_click=_navigate_to,
            args=("Model Performance",),
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    if data_err:
        render_empty_state(
            title="Cleaned Dataset Load Error",
            description=data_err,
            icon="⚠️",
            is_error=True,
        )

    target_hint = ds_info.get("target_column")
    roles = detect_eda_columns(df, target_column=target_hint) if df is not None and not df.empty else {}
    target_col = roles.get("target")
    prices = (
        pd.to_numeric(df[target_col], errors="coerce").dropna()
        if df is not None and target_col and target_col in df.columns
        else pd.Series(dtype=float)
    )

    # 2. Four Elevated Fintech KPI Cards (100% Real Data)
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            label="Market Listings",
            value=f"{len(df):,}" if df is not None else "0",
            subtitle=(
                f"{df.shape[1]} attributes • {dataset_path.name}"
                if df is not None and dataset_path is not None
                else "Add CSV to data/raw/"
            ),
            icon="🏘️",
            accent=COLORS["cyan"],
        )
    with k2:
        render_kpi_card(
            label="Median Market Price",
            value=f"{prices.median():,.0f}" if not prices.empty else "—",
            subtitle=(
                f"Mean: {prices.mean():,.0f} • {currency}"
                if not prices.empty
                else "Awaiting real dataset"
            ),
            icon="💎",
            accent=COLORS["purple"],
        )
    with k3:
        r2_val = test_metrics.get("r2")
        render_kpi_card(
            label="Model Test R²",
            value=f"{r2_val:.4f}" if isinstance(r2_val, (int, float)) else "—",
            subtitle=(
                f"{r2_val * 100:.1f}% variance explained (not accuracy)"
                if isinstance(r2_val, (int, float))
                else "Train model to compute"
            ),
            icon="🎯",
            accent=COLORS["green"],
        )
    with k4:
        mae_val = test_metrics.get("mae")
        rmse_val = test_metrics.get("rmse")
        render_kpi_card(
            label="Test MAE / RMSE",
            value=f"{mae_val:,.0f}" if isinstance(mae_val, (int, float)) else "—",
            subtitle=(
                f"RMSE: {rmse_val:,.0f} • {currency}"
                if isinstance(rmse_val, (int, float))
                else "No simulated scores shown"
            ),
            icon="📐",
            accent=COLORS["indigo"],
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Empty state when neither dataset nor model exists yet
    if df is None and not model_status["available"]:
        render_empty_state(
            title="Ready for Your Real Housing Dataset",
            description=(
                "Your modular ML pipeline and creative dark SaaS dashboard are ready. "
                "No fake KPIs or placeholder predictions are displayed."
            ),
            steps=[
                "Add a real housing CSV dataset into EstatePredict-AI/data/raw/.",
                "Run `python main.py` to clean, analyze, train, evaluate, and save the pipeline.",
                "Refresh this page to unlock live geospatial maps, tier charts, and instant predictions.",
            ],
            icon="🚀",
        )
        return

    # 3. Row 3 Bento: Zoomed Price Distribution (99th Pct) + Market Price Tiers Donut
    if not prices.empty:
        b1, b2 = st.columns([1.45, 1.0], gap="large")

        with b1:
            p99 = float(np.percentile(prices, 99))
            zoomed_prices = prices[prices <= p99]
            mean_p = float(prices.mean())
            med_p = float(prices.median())

            fig_dist = px.histogram(
                x=zoomed_prices,
                nbins=42,
                title=f"Market Price Distribution (Up to 99th Percentile • {currency})",
                labels={"x": f"Property Price ({currency})", "y": "Properties"},
                color_discrete_sequence=[COLORS["purple"]],
            )
            fig_dist.update_traces(
                marker_line_color="rgba(11, 16, 32, 0.65)",
                marker_line_width=1,
                opacity=0.92,
            )
            fig_dist.add_vline(
                x=med_p,
                line_dash="solid",
                line_color=COLORS["cyan"],
                line_width=2.2,
                annotation_text=f"Median: {med_p:,.0f}",
                annotation_position="top right",
            )
            fig_dist.add_vline(
                x=mean_p,
                line_dash="dash",
                line_color=COLORS["green"],
                line_width=2,
                annotation_text=f"Mean: {mean_p:,.0f}",
                annotation_position="top left",
            )
            fig_dist.update_layout(height=390, showlegend=False)
            apply_dark_plotly_theme(fig_dist)
            st.plotly_chart(fig_dist, width="stretch")

        with b2:
            q1, q2, q3 = np.percentile(prices, [25, 50, 75])
            tier_labels = [
                f"Entry (≤ {q1:,.0f})",
                f"Core ({q1:,.0f}–{q2:,.0f})",
                f"Premium ({q2:,.0f}–{q3:,.0f})",
                f"Luxury (> {q3:,.0f})",
            ]
            tier_counts = [
                int((prices <= q1).sum()),
                int(((prices > q1) & (prices <= q2)).sum()),
                int(((prices > q2) & (prices <= q3)).sum()),
                int((prices > q3).sum()),
            ]

            fig_donut = go.Figure(
                data=[
                    go.Pie(
                        labels=tier_labels,
                        values=tier_counts,
                        hole=0.60,
                        marker={
                            "colors": [
                                COLORS["cyan"],
                                COLORS["indigo"],
                                COLORS["purple"],
                                COLORS["green"],
                            ],
                            "line": {"color": COLORS["bg_main"], "width": 2},
                        },
                        textinfo="percent",
                        hovertemplate="<b>%{label}</b><br>Properties: %{value:,} (%{percent})<extra></extra>",
                    )
                ]
            )
            fig_donut.update_layout(
                title="Market Price Quartile Tiers",
                height=390,
                annotations=[
                    {
                        "text": f"<b>{len(prices):,}</b><br><span style='font-size:11px;color:#94A3B8'>Homes</span>",
                        "x": 0.5,
                        "y": 0.5,
                        "font_size": 17,
                        "showarrow": False,
                        "font_color": COLORS["text_main"],
                    }
                ],
                legend={"orientation": "h", "yanchor": "bottom", "y": -0.22, "xanchor": "center", "x": 0.5},
            )
            apply_dark_plotly_theme(fig_donut)
            st.plotly_chart(fig_donut, width="stretch")

    st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)

    # 4. Row 4 Bento: Interactive Geospatial Price Map (or Top Locations) + Model DNA & Top Price Drivers
    r4_left, r4_right = st.columns([1.40, 1.0], gap="large")

    with r4_left:
        if df is not None and target_col and target_col in df.columns:
            lat_col, lon_col = _find_lat_lon_columns(df)
            if lat_col and lon_col:
                hover_cols = [c for c in (roles.get("location"), roles.get("bedrooms"), roles.get("living_area")) if c and c in df.columns]
                map_cols = list(dict.fromkeys([lat_col, lon_col, target_col] + hover_cols))
                map_df = df[map_cols].dropna(subset=[lat_col, lon_col, target_col])
                if len(map_df) > 3000:
                    map_df = map_df.sample(n=3000, random_state=42)
                # Cap color scale at 95th percentile so luxury outliers don't wash out gradients
                cmax = float(np.percentile(map_df[target_col], 95))

                fig_map = px.scatter(
                    map_df,
                    x=lon_col,
                    y=lat_col,
                    color=target_col,
                    hover_data=hover_cols,
                    color_continuous_scale=["#22D3EE", "#6366F1", "#8B5CF6", "#EC4899"],
                    range_color=[float(map_df[target_col].min()), cmax],
                    opacity=0.78,
                    title=f"Geospatial Price Heatmap (Sample of {len(map_df):,} Homes • {currency})",
                    labels={lon_col: "Longitude", lat_col: "Latitude", target_col: f"Price ({currency})"},
                )
                fig_map.update_traces(marker={"size": 5})
                fig_map.update_layout(
                    height=430,
                    yaxis={"scaleanchor": "x", "scaleratio": 1.45},
                )
                apply_dark_plotly_theme(fig_map)
                st.plotly_chart(fig_map, width="stretch")
            elif roles.get("location"):
                loc_col = roles["location"]
                loc_df = (
                    df.groupby(df[loc_col].astype(str))[target_col]
                    .mean()
                    .sort_values(ascending=False)
                    .head(10)
                    .reset_index()
                    .rename(columns={loc_col: "Location", target_col: "Average Price"})
                )
                fig_loc = px.bar(
                    loc_df,
                    x="Average Price",
                    y="Location",
                    orientation="h",
                    title=f"Top 10 Locations by Average Price ({currency})",
                    color_discrete_sequence=[COLORS["cyan"]],
                )
                fig_loc.update_layout(height=430, yaxis={"categoryorder": "total ascending"})
                apply_dark_plotly_theme(fig_loc)
                st.plotly_chart(fig_loc, width="stretch")

    with r4_right:
        if model_status["available"]:
            st.markdown(
                f"""
                <div class="surface-card">
                    <h4>🧬 Active Model DNA</h4>
                    <p>
                        <strong>Algorithm:</strong> {html.escape(str(meta.get('model_name', 'LinearRegression')))}<br/>
                        <strong>Split:</strong> {ds_info.get('train_rows', 0):,} train / {ds_info.get('test_rows', 0):,} test (80/20)<br/>
                        <strong>Features:</strong> {len(feats.get('input_features', []))}
                        ({len(feats.get('numeric_features', []))} numeric, {len(feats.get('categorical_features', []))} categorical)<br/>
                        <strong>Trained:</strong> {html.escape(_format_utc_date(meta.get('training_date')))}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            top_coefs = meta.get("learned_parameters", {}).get("top_coefficients", [])[:6]
            if top_coefs:
                coef_df = pd.DataFrame(top_coefs)
                fig_coef = px.bar(
                    coef_df,
                    x="coefficient",
                    y="feature",
                    orientation="h",
                    title="Top 6 Learned Price Drivers",
                    color="coefficient",
                    color_continuous_scale=[COLORS["red"], COLORS["indigo"], COLORS["green"]],
                )
                fig_coef.update_layout(
                    height=265,
                    yaxis={"categoryorder": "total ascending"},
                    coloraxis_showscale=False,
                )
                apply_dark_plotly_theme(fig_coef)
                st.plotly_chart(fig_coef, width="stretch")
        else:
            render_empty_state(
                title="Model Not Trained Yet",
                description="Run `python main.py` to train Linear Regression and populate Model DNA and price drivers.",
                icon="🤖",
            )
