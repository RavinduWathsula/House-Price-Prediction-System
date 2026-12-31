"""Page 4: Dataset Analytics – schema summary, distributions, category comparisons & correlations."""

from typing import Any, Dict, List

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
    render_section_header,
)
from ui.state import REPORTS_DIR, get_saved_charts, load_cleaned_dataset


def _get_comparable_category_columns(df: pd.DataFrame, target_col: str) -> List[str]:
    """Identify categorical or low-cardinality discrete columns suitable for price comparisons."""
    cols: List[str] = []
    for col in df.columns:
        if col == target_col or col.lower() == "id":
            continue
        nunique = int(df[col].nunique(dropna=True))
        if nunique < 2:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]) and nunique <= 40:
            cols.append(col)
        elif pd.api.types.is_numeric_dtype(df[col]) and nunique <= 20:
            cols.append(col)
    return cols


def render(model_status: Dict[str, Any]) -> None:
    """Render the complete Dataset Analytics page using real cleaned data only."""
    render_section_header(
        "Dataset Analytics",
        "Dataset structure, house price distributions, category comparisons, and interactive feature correlations.",
    )

    df, dataset_path, data_err = load_cleaned_dataset()
    if data_err:
        render_empty_state(
            title="Dataset Analytics Unavailable",
            description=data_err,
            icon="⚠️",
            is_error=True,
        )
        return

    if df is None or df.empty:
        render_empty_state(
            title="No Cleaned Dataset Available",
            description=(
                "Dataset Analytics visualizes real statistics from data/processed/. "
                "No simulated charts or synthetic distributions are displayed."
            ),
            steps=[
                "Add a real housing CSV file to EstatePredict-AI/data/raw/.",
                "Run `python main.py` to execute cleaning and Exploratory Data Analysis.",
                "Return here to inspect distributions, category comparisons, and correlation heatmaps.",
            ],
            icon="📈",
        )
        return

    meta = model_status.get("metadata") or {}
    currency = meta.get("currency", "Original Dataset Units")
    target_hint = meta.get("dataset_info", {}).get("target_column")
    roles = detect_eda_columns(df, target_column=target_hint)
    target = roles["target"]

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    # 1. Dataset Size & Feature KPI Strip
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            label="Total Records",
            value=f"{len(df):,}",
            subtitle=dataset_path.name if dataset_path else "Cleaned dataset",
            icon="🗃️",
            accent=COLORS["purple"],
        )
    with k2:
        render_kpi_card(
            label="Total Features",
            value=str(df.shape[1]),
            subtitle=f"Target: {target or 'Unidentified'}",
            icon="🧩",
            accent=COLORS["cyan"],
        )
    with k3:
        render_kpi_card(
            label="Numerical Columns",
            value=str(len(num_cols)),
            subtitle="Continuous & discrete counts",
            icon="🔢",
            accent=COLORS["indigo"],
        )
    with k4:
        render_kpi_card(
            label="Categorical / Other",
            value=str(len(cat_cols)),
            subtitle="Locations, dates & labels",
            icon="🏷️",
            accent=COLORS["green"],
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    with st.expander("📋 Dataset Schema & Feature Summary", expanded=False):
        schema_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Data Type": df.dtypes.astype(str).values,
                "Missing Values": df.isna().sum().values,
                "Unique Values": [int(df[c].nunique(dropna=True)) for c in df.columns],
            }
        )
        st.dataframe(schema_df, use_container_width=True, hide_index=True)

    if not target or target not in df.columns:
        render_empty_state(
            title="Target Price Column Not Found",
            description="Could not auto-detect a numerical price column for distribution and correlation analysis.",
            icon="⚠️",
            is_error=True,
        )
        return

    # 2. Price Distributions (Histogram + Box Plot)
    st.markdown("#### House Price Distribution")
    prices = pd.to_numeric(df[target], errors="coerce").dropna()
    mean_price = float(prices.mean())
    median_price = float(prices.median())

    d_col1, d_col2 = st.columns([1.45, 1.0], gap="large")
    with d_col1:
        fig_hist = px.histogram(
            df,
            x=target,
            nbins=40,
            title=f"Price Distribution ({target} • {currency})",
            color_discrete_sequence=[COLORS["purple"]],
        )
        fig_hist.add_vline(
            x=mean_price,
            line_dash="dash",
            line_color=COLORS["red"],
            annotation_text=f"Mean: {mean_price:,.0f}",
        )
        fig_hist.add_vline(
            x=median_price,
            line_dash="solid",
            line_color=COLORS["cyan"],
            annotation_text=f"Median: {median_price:,.0f}",
        )
        apply_dark_plotly_theme(fig_hist)
        st.plotly_chart(fig_hist, use_container_width=True)

    with d_col2:
        fig_box = px.box(
            df,
            y=target,
            title=f"Price Spread & Extremes ({currency})",
            color_discrete_sequence=[COLORS["indigo"]],
        )
        apply_dark_plotly_theme(fig_box)
        st.plotly_chart(fig_box, use_container_width=True)

    # 3. Price Comparisons Across Available Categories & Living Area
    st.markdown("#### Category & Attribute Comparisons")
    comp_cols = _get_comparable_category_columns(df, target)
    c_col1, c_col2 = st.columns(2, gap="large")

    with c_col1:
        if comp_cols:
            default_idx = comp_cols.index(roles["location"]) if roles["location"] in comp_cols else 0
            chosen_cat = st.selectbox(
                "Compare Average Price Across:",
                options=comp_cols,
                index=default_idx,
                key="analytics_category_select",
            )
            grouped = (
                df.groupby(df[chosen_cat].astype(str))[target]
                .agg(Count="count", Mean="mean", Median="median")
                .sort_values(by="Mean", ascending=False)
                .head(15)
                .reset_index()
                .rename(columns={chosen_cat: "Category"})
            )
            fig_cat = px.bar(
                grouped,
                x="Mean",
                y="Category",
                orientation="h",
                hover_data=["Count", "Median"],
                title=f"Average {target} by {chosen_cat} (Top {len(grouped)})",
                labels={"Mean": f"Average {target} ({currency})"},
                color_discrete_sequence=[COLORS["green"]],
            )
            fig_cat.update_layout(yaxis={"categoryorder": "total ascending"})
            apply_dark_plotly_theme(fig_cat)
            st.plotly_chart(fig_cat, use_container_width=True)
        else:
            render_empty_state(
                title="No Comparable Categories Available",
                description="No low-cardinality categorical or discrete columns were found for category comparison.",
                icon="ℹ️",
            )

    with c_col2:
        if roles["living_area"]:
            fig_scatter = px.scatter(
                df,
                x=roles["living_area"],
                y=target,
                opacity=0.48,
                title=f"{roles['living_area']} vs. {target} ({currency})",
                color_discrete_sequence=[COLORS["cyan"]],
            )
            apply_dark_plotly_theme(fig_scatter)
            st.plotly_chart(fig_scatter, use_container_width=True)
        else:
            render_empty_state(
                title="Living Area Column Not Found",
                description="Skipped Living Area vs. Price scatter plot because this dataset has no living-area column.",
                icon="ℹ️",
            )

    # 4. Feature Correlations (Heatmap + Ranked Target Correlations)
    st.markdown("#### Numerical Feature Correlations")
    corr_cols = [c for c in num_cols if c.lower() != "id"]
    if len(corr_cols) >= 2:
        corr_matrix = df[corr_cols].corr()
        corr_c1, corr_c2 = st.columns([1.35, 1.0], gap="large")

        with corr_c1:
            fig_heat = go.Figure(
                data=go.Heatmap(
                    z=corr_matrix.values,
                    x=corr_cols,
                    y=corr_cols,
                    colorscale="RdBu",
                    zmin=-1,
                    zmax=1,
                    text=np.round(corr_matrix.values, 2),
                    texttemplate="%{text}",
                )
            )
            fig_heat.update_layout(title="Correlation Heatmap", height=500)
            apply_dark_plotly_theme(fig_heat)
            st.plotly_chart(fig_heat, use_container_width=True)

        with corr_c2:
            if target in corr_matrix.columns:
                target_corrs = (
                    corr_matrix[target]
                    .drop(labels=[target], errors="ignore")
                    .dropna()
                    .sort_values(ascending=True)
                )
                corr_rank_df = pd.DataFrame(
                    {"Feature": target_corrs.index, "Correlation": target_corrs.values}
                )
                fig_rank = px.bar(
                    corr_rank_df,
                    x="Correlation",
                    y="Feature",
                    orientation="h",
                    title=f"Correlation with {target}",
                    color="Correlation",
                    color_continuous_scale=[COLORS["red"], COLORS["indigo"], COLORS["cyan"]],
                )
                fig_rank.update_layout(height=500)
                apply_dark_plotly_theme(fig_rank)
                st.plotly_chart(fig_rank, use_container_width=True)

    # 5. Saved EDA Report Viewer
    eda_report_path = REPORTS_DIR / "eda_report.md"
    saved_charts = get_saved_charts()
    if eda_report_path.exists():
        with st.expander(f"📄 Saved EDA Report ({len(saved_charts)} exported chart files)"):
            st.markdown(eda_report_path.read_text(encoding="utf-8"))
