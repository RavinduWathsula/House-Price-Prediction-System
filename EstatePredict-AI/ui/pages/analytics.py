"""Page 4: Dataset Analytics – interactive dark-themed EDA charts and reports."""

from typing import Any, Dict

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.eda import detect_eda_columns
from ui.layout import (
    COLORS,
    apply_dark_plotly_theme,
    render_empty_state,
    render_section_header,
)
from ui.state import REPORTS_DIR, get_saved_charts, load_cleaned_dataset


def render(model_status: Dict[str, Any]) -> None:
    """Render Dataset Analytics with interactive Plotly charts from real data."""
    render_section_header(
        "Dataset Analytics",
        "Interactive Exploratory Data Analysis (EDA) powered by actual cleaned housing data.",
    )

    df, _path, data_err = load_cleaned_dataset()
    if data_err:
        render_empty_state(
            title="Dataset Analytics Unavailable",
            description=data_err,
            icon="⚠️",
            is_error=True,
        )
        return

    if df is None:
        render_empty_state(
            title="No Cleaned Dataset or EDA Charts Found",
            description=(
                "Analytics charts are generated strictly from real housing data—never fabricated. "
                "Run the ML pipeline once a dataset is added to data/raw/."
            ),
            steps=[
                "Add a real housing CSV file to EstatePredict-AI/data/raw/.",
                "Run `python main.py` to generate cleaned data, EDA charts, and reports.",
                "Return here to explore interactive price distributions, scatter plots, and correlations.",
            ],
            icon="📈",
        )
        return

    meta = model_status.get("metadata") or {}
    target_hint = meta.get("dataset_info", {}).get("target_column")
    roles = detect_eda_columns(df, target_column=target_hint)
    target = roles["target"]

    if not target or target not in df.columns:
        render_empty_state(
            title="Target Price Column Not Found",
            description="Could not auto-detect a numerical house price column in the cleaned dataset.",
            icon="⚠️",
            is_error=True,
        )
        return

    # Row 1: Price Distribution & Living Area vs Price
    col1, col2 = st.columns(2, gap="large")
    with col1:
        fig_hist = px.histogram(
            df,
            x=target,
            nbins=40,
            title=f"House Price Distribution ({target})",
            color_discrete_sequence=[COLORS["purple"]],
        )
        apply_dark_plotly_theme(fig_hist)
        st.plotly_chart(fig_hist, use_container_width=True)

    with col2:
        if roles["living_area"]:
            fig_scatter = px.scatter(
                df,
                x=roles["living_area"],
                y=target,
                opacity=0.5,
                title=f"{roles['living_area']} vs. {target}",
                color_discrete_sequence=[COLORS["cyan"]],
            )
            apply_dark_plotly_theme(fig_scatter)
            st.plotly_chart(fig_scatter, use_container_width=True)
        else:
            render_empty_state(
                title="Living Area Feature Not Available",
                description="Skipped Living Area vs. Price scatter plot because no living-area column exists in this dataset.",
                icon="ℹ️",
            )

    # Row 2: Bedrooms & Location Breakdown
    col3, col4 = st.columns(2, gap="large")
    with col3:
        if roles["bedrooms"]:
            bed_df = (
                df.groupby(roles["bedrooms"])[target]
                .mean()
                .reset_index()
                .rename(columns={target: "Average Price"})
            )
            fig_bed = px.bar(
                bed_df,
                x=bed_df[roles["bedrooms"]].astype(str),
                y="Average Price",
                title=f"Average {target} by {roles['bedrooms']}",
                labels={"x": roles["bedrooms"]},
                color_discrete_sequence=[COLORS["indigo"]],
            )
            apply_dark_plotly_theme(fig_bed)
            st.plotly_chart(fig_bed, use_container_width=True)
        else:
            render_empty_state(
                title="Bedrooms Feature Not Available",
                description="Skipped Bedrooms vs. Average Price chart because no bedrooms column exists in this dataset.",
                icon="ℹ️",
            )

    with col4:
        if roles["location"]:
            loc_df = (
                df.groupby(df[roles["location"]].astype(str))[target]
                .mean()
                .sort_values(ascending=False)
                .head(12)
                .reset_index()
                .rename(columns={roles["location"]: "Location", target: "Average Price"})
            )
            fig_loc = px.bar(
                loc_df,
                x="Average Price",
                y="Location",
                orientation="h",
                title=f"Top Locations by Average {target} ({roles['location']})",
                color_discrete_sequence=[COLORS["green"]],
            )
            fig_loc.update_layout(yaxis={"categoryorder": "total ascending"})
            apply_dark_plotly_theme(fig_loc)
            st.plotly_chart(fig_loc, use_container_width=True)
        else:
            render_empty_state(
                title="Location Feature Not Available",
                description="Skipped Average Price by Location because no location/ZIP column exists in this dataset.",
                icon="ℹ️",
            )

    # Row 3: Correlation Heatmap
    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c.lower() != "id"]
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr()
        fig_corr = go.Figure(
            data=go.Heatmap(
                z=corr.values,
                x=numeric_cols,
                y=numeric_cols,
                colorscale="RdBu",
                zmin=-1,
                zmax=1,
                text=np.round(corr.values, 2),
                texttemplate="%{text}",
            )
        )
        fig_corr.update_layout(title="Numerical Feature Correlation Heatmap", height=540)
        apply_dark_plotly_theme(fig_corr)
        st.plotly_chart(fig_corr, use_container_width=True)

    # Optional saved EDA report viewer
    eda_report_path = REPORTS_DIR / "eda_report.md"
    saved_charts = get_saved_charts()
    if eda_report_path.exists():
        with st.expander(f"📄 View Saved EDA Report ({len(saved_charts)} chart files exported)"):
            st.markdown(eda_report_path.read_text(encoding="utf-8"))
