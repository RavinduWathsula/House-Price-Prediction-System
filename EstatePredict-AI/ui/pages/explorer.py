"""Page 3: Property Explorer – filter and inspect real cleaned property records."""

from typing import Any, Dict

import pandas as pd
import streamlit as st

from src.data_loader import detect_target_price_column
from ui.layout import (
    COLORS,
    render_empty_state,
    render_kpi_card,
    render_section_header,
)
from ui.state import load_cleaned_dataset


def render(model_status: Dict[str, Any]) -> None:
    """Render the interactive Property Explorer page using the cleaned dataset."""
    render_section_header(
        "Property Explorer",
        "Filter, sort, and inspect real residential listings from the cleaned housing dataset.",
    )

    df, dataset_path, data_err = load_cleaned_dataset()
    if data_err:
        render_empty_state(
            title="Could Not Load Cleaned Dataset",
            description=data_err,
            icon="⚠️",
            is_error=True,
        )
        return

    if df is None:
        render_empty_state(
            title="No Cleaned Dataset Available",
            description="No cleaned CSV dataset was found in data/processed/.",
            steps=[
                "Place a real housing CSV file inside EstatePredict-AI/data/raw/.",
                "Run `python main.py` to clean and save the processed dataset.",
                "Return here to filter and browse real property records.",
            ],
            icon="🏡",
        )
        return

    meta = model_status.get("metadata") or {}
    target_col = meta.get("dataset_info", {}).get("target_column") or detect_target_price_column(df)
    filtered_df = df.copy()

    # Interactive filter bar
    filter_col1, filter_col2 = st.columns(2, gap="medium")

    if target_col and target_col in df.columns:
        prices = pd.to_numeric(df[target_col], errors="coerce").dropna()
        if not prices.empty and prices.min() < prices.max():
            with filter_col1:
                min_p, max_p = float(prices.min()), float(prices.max())
                selected_range = st.slider(
                    f"Filter by {target_col}",
                    min_value=min_p,
                    max_value=max_p,
                    value=(min_p, max_p),
                    help="Narrow property records to a specific price range.",
                )
                filtered_df = filtered_df[
                    (filtered_df[target_col] >= selected_range[0])
                    & (filtered_df[target_col] <= selected_range[1])
                ]

    cat_cols = df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    if cat_cols:
        with filter_col2:
            filter_col_name = st.selectbox(
                "Filter by Category Column",
                options=["None"] + cat_cols,
                help="Select a categorical column to filter records.",
            )
            if filter_col_name != "None":
                unique_vals = sorted(filtered_df[filter_col_name].dropna().astype(str).unique().tolist())
                chosen_vals = st.multiselect(
                    f"Select {filter_col_name} values",
                    options=unique_vals,
                )
                if chosen_vals:
                    filtered_df = filtered_df[filtered_df[filter_col_name].astype(str).isin(chosen_vals)]

    # Summary KPI cards for current filtered view
    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card(
            label="Matching Properties",
            value=f"{len(filtered_df):,}",
            subtitle=f"Out of {len(df):,} total cleaned records",
            icon="🔎",
            accent=COLORS["purple"],
        )
    with c2:
        med_price = (
            f"{filtered_df[target_col].median():,.0f}"
            if target_col and target_col in filtered_df.columns and not filtered_df.empty
            else "—"
        )
        render_kpi_card(
            label="Median Filtered Price",
            value=med_price,
            subtitle=meta.get("currency", "Original dataset units"),
            icon="💰",
            accent=COLORS["cyan"],
        )
    with c3:
        render_kpi_card(
            label="Dataset Columns",
            value=str(df.shape[1]),
            subtitle=dataset_path.name if dataset_path else "Cleaned CSV",
            icon="📋",
            accent=COLORS["indigo"],
        )

    st.markdown("<div style='height: 0.8rem;'></div>", unsafe_allow_html=True)
    st.dataframe(filtered_df.head(500), use_container_width=True, height=440)
    if len(filtered_df) > 500:
        st.caption(f"Showing first 500 of {len(filtered_df):,} matching records for smooth browser performance.")
