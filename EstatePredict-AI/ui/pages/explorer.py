"""Page 3: Property Explorer – search, multi-attribute filtering, and pagination."""

from typing import Any, Dict, List
import math

import pandas as pd
import streamlit as st

from src.eda import detect_eda_columns
from ui.layout import (
    COLORS,
    render_empty_state,
    render_kpi_card,
    render_section_header,
)
from ui.state import load_cleaned_dataset


def _format_label(col_name: str) -> str:
    return col_name.replace("_", " ").strip().title()


def render(model_status: Dict[str, Any]) -> None:
    """Render the complete Property Explorer page using real cleaned records only."""
    render_section_header(
        "Property Explorer",
        "Search, filter, sort, and browse real residential records from the cleaned housing dataset.",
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

    if df is None or df.empty:
        render_empty_state(
            title="No Cleaned Housing Records Available",
            description=(
                "Property Explorer displays real records from data/processed/. "
                "No fabricated or sample properties are shown."
            ),
            steps=[
                "Place a real housing CSV file inside EstatePredict-AI/data/raw/.",
                "Run `python main.py` to clean and save the processed dataset.",
                "Return here to search, filter, and paginate real property listings.",
            ],
            icon="🏡",
        )
        return

    meta = model_status.get("metadata") or {}
    currency = meta.get("currency", "Original Dataset Units")
    target_hint = meta.get("dataset_info", {}).get("target_column")
    roles = detect_eda_columns(df, target_column=target_hint)
    target_col = roles["target"]

    if "explorer_reset_nonce" not in st.session_state:
        st.session_state["explorer_reset_nonce"] = 0
    nonce = st.session_state["explorer_reset_nonce"]

    filtered_df = df.copy()

    # Search & Filter Controls
    with st.expander("🔍 Search & Filter Properties", expanded=True):
        top_c1, top_c2, top_c3 = st.columns([2.2, 1.4, 0.8], gap="medium")
        with top_c1:
            search_query = st.text_input(
                "Quick Search",
                placeholder="Search across text, location, or ZIP/category columns...",
                key=f"explorer_search_{nonce}",
            )
        with top_c2:
            sort_col = st.selectbox(
                "Sort By",
                options=df.columns.tolist(),
                index=df.columns.tolist().index(target_col) if target_col in df.columns else 0,
                key=f"explorer_sort_col_{nonce}",
            )
        with top_c3:
            sort_dir = st.selectbox(
                "Order",
                options=["Descending", "Ascending"],
                key=f"explorer_sort_dir_{nonce}",
            )

        # Row 2: Price Range & Location Filter (if available)
        f_col1, f_col2 = st.columns(2, gap="medium")
        if target_col and target_col in df.columns:
            prices = pd.to_numeric(df[target_col], errors="coerce").dropna()
            if not prices.empty and prices.min() < prices.max():
                min_p, max_p = float(prices.min()), float(prices.max())
                with f_col1:
                    price_range = st.slider(
                        f"Price Range ({target_col} • {currency})",
                        min_value=min_p,
                        max_value=max_p,
                        value=(min_p, max_p),
                        key=f"explorer_price_{nonce}",
                    )
                    filtered_df = filtered_df[
                        (pd.to_numeric(filtered_df[target_col], errors="coerce") >= price_range[0])
                        & (pd.to_numeric(filtered_df[target_col], errors="coerce") <= price_range[1])
                    ]

        loc_col = roles["location"]
        if loc_col and loc_col in df.columns:
            loc_options = sorted(df[loc_col].dropna().astype(str).unique().tolist())
            with f_col2:
                selected_locs = st.multiselect(
                    f"Location ({_format_label(loc_col)})",
                    options=loc_options,
                    placeholder="All locations",
                    key=f"explorer_loc_{nonce}",
                )
                if selected_locs:
                    filtered_df = filtered_df[filtered_df[loc_col].astype(str).isin(selected_locs)]

        # Row 3: Dynamic Property Attribute Filters (bedrooms, bathrooms, living area)
        attr_candidates: List[str] = [
            c for c in (roles["bedrooms"], roles["bathrooms"], roles["living_area"])
            if c and c in df.columns and c != target_col
        ]
        if attr_candidates:
            attr_cols = st.columns(len(attr_candidates), gap="medium")
            for ui_col, feat_col in zip(attr_cols, attr_candidates):
                series = pd.to_numeric(df[feat_col], errors="coerce").dropna()
                if series.empty or series.min() >= series.max():
                    continue
                f_min, f_max = float(series.min()), float(series.max())
                with ui_col:
                    chosen = st.slider(
                        _format_label(feat_col),
                        min_value=f_min,
                        max_value=f_max,
                        value=(f_min, f_max),
                        key=f"explorer_attr_{feat_col}_{nonce}",
                    )
                    filtered_df = filtered_df[
                        (pd.to_numeric(filtered_df[feat_col], errors="coerce") >= chosen[0])
                        & (pd.to_numeric(filtered_df[feat_col], errors="coerce") <= chosen[1])
                    ]

        if st.button("↺ Reset All Filters", key=f"explorer_reset_btn_{nonce}"):
            st.session_state["explorer_reset_nonce"] += 1
            st.rerun()

    # Apply text search safely
    if search_query and search_query.strip():
        q = search_query.strip().lower()
        searchable_cols = filtered_df.select_dtypes(
            include=["object", "string", "category"]
        ).columns.tolist()
        if not searchable_cols:
            searchable_cols = filtered_df.columns.tolist()
        mask = pd.Series(False, index=filtered_df.index)
        for col in searchable_cols:
            mask = mask | filtered_df[col].astype(str).str.lower().str.contains(q, regex=False, na=False)
        filtered_df = filtered_df.loc[mask]

    # Sort filtered records
    if sort_col in filtered_df.columns:
        filtered_df = filtered_df.sort_values(
            by=sort_col,
            ascending=(sort_dir == "Ascending"),
            na_position="last",
        )

    # KPI Summary Row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            label="Matching Properties",
            value=f"{len(filtered_df):,}",
            subtitle=f"Of {len(df):,} total cleaned records",
            icon="🔎",
            accent=COLORS["purple"],
        )
    with k2:
        med_str = (
            f"{filtered_df[target_col].median():,.0f}"
            if target_col and target_col in filtered_df.columns and not filtered_df.empty
            else "—"
        )
        render_kpi_card(
            label="Median Price",
            value=med_str,
            subtitle=currency,
            icon="💰",
            accent=COLORS["cyan"],
        )
    with k3:
        mean_str = (
            f"{filtered_df[target_col].mean():,.0f}"
            if target_col and target_col in filtered_df.columns and not filtered_df.empty
            else "—"
        )
        render_kpi_card(
            label="Average Price",
            value=mean_str,
            subtitle=currency,
            icon="📊",
            accent=COLORS["indigo"],
        )
    with k4:
        render_kpi_card(
            label="Available Attributes",
            value=str(df.shape[1]),
            subtitle=dataset_path.name if dataset_path else "Cleaned CSV",
            icon="📋",
            accent=COLORS["green"],
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    if filtered_df.empty:
        render_empty_state(
            title="No Properties Match Your Filters",
            description="Try widening the price range, clearing the search query, or resetting filters.",
            icon="🔍",
        )
        return

    # Pagination controls
    p_col1, p_col2, p_col3 = st.columns([1.2, 1.2, 1.6], gap="medium")
    with p_col1:
        page_size = st.selectbox(
            "Rows per Page",
            options=[25, 50, 100, 200],
            index=1,
            key="explorer_page_size",
        )
    total_rows = len(filtered_df)
    total_pages = max(1, math.ceil(total_rows / page_size))

    with p_col2:
        current_page = st.number_input(
            f"Page (1 – {total_pages})",
            min_value=1,
            max_value=total_pages,
            value=1,
            step=1,
            key="explorer_page_num",
        )

    start_idx = (int(current_page) - 1) * page_size
    end_idx = min(start_idx + page_size, total_rows)
    page_df = filtered_df.iloc[start_idx:end_idx]

    with p_col3:
        st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
        st.download_button(
            label=f"⬇️ Download Filtered ({total_rows:,} rows)",
            data=filtered_df.to_csv(index=False),
            file_name="filtered_housing_properties.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.caption(
        f"Displaying rows **{start_idx + 1:,}–{end_idx:,}** of **{total_rows:,}** matching properties "
        f"(Page {int(current_page)} of {total_pages})."
    )
    st.dataframe(page_df, use_container_width=True, height=460)
