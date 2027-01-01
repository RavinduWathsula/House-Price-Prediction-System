"""Page 3: Property Explorer – Creative Card, Map, and Table Real Estate Browser.

Displays real cleaned housing records with search, multi-attribute filtering,
luxury listing cards, an interactive dark geospatial map (when lat/long exist),
a formatted data table, pagination, and filtered CSV export.
"""

from typing import Any, Dict, List, Optional
import html
import math

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.eda import detect_eda_columns
from ui.layout import (
    COLORS,
    apply_dark_plotly_theme,
    format_feature_label,
    render_empty_state,
    render_kpi_card,
)
from ui.state import load_cleaned_dataset

_format_label = format_feature_label


def _find_lat_lon_columns(df: pd.DataFrame) -> tuple[Optional[str], Optional[str]]:
    lat_col = next((c for c in df.columns if c.lower() in {"lat", "latitude"}), None)
    lon_col = next((c for c in df.columns if c.lower() in {"long", "lon", "lng", "longitude"}), None)
    return lat_col, lon_col


def _compute_tier_badge(price: float, q1: float, q2: float, q3: float) -> tuple[str, str]:
    """Return (tier_name, accent_hex) for a property price."""
    if price > q3:
        return "Luxury", "#22C55E"
    if price > q2:
        return "Premium", "#8B5CF6"
    if price > q1:
        return "Core", "#6366F1"
    return "Entry", "#22D3EE"


def _render_property_card(
    row: pd.Series,
    roles: Dict[str, Optional[str]],
    currency: str,
    quartiles: tuple[float, float, float],
) -> None:
    """Render a sleek dark real-estate listing card from an actual dataset row."""
    target_col = roles.get("target")
    living_col = roles.get("living_area")
    bed_col = roles.get("bedrooms")
    bath_col = roles.get("bathrooms")
    loc_col = roles.get("location")
    yr_col = roles.get("year_built")

    price_val = float(row[target_col]) if target_col and pd.notna(row.get(target_col)) else None
    prefix = "$" if "USD" in currency else ""
    price_str = f"{prefix}{price_val:,.0f}" if price_val is not None else "N/A"

    tier_name, tier_color = (
        _compute_tier_badge(price_val, *quartiles) if price_val is not None else ("Listing", COLORS["indigo"])
    )

    # Price per sq ft if living area exists
    ppsf_str = ""
    if price_val is not None and living_col and pd.notna(row.get(living_col)):
        area_val = float(row[living_col])
        if area_val > 0:
            ppsf_str = f"{prefix}{price_val / area_val:,.0f}/sqft"

    # Location & year subtitle
    loc_parts: List[str] = []
    if loc_col and pd.notna(row.get(loc_col)):
        raw_loc = str(row[loc_col])
        if raw_loc.endswith(".0"):
            raw_loc = raw_loc[:-2]
        loc_parts.append(f"📍 {html.escape(_format_label(loc_col))} {html.escape(raw_loc)}")
    if yr_col and pd.notna(row.get(yr_col)):
        try:
            loc_parts.append(f"🏗️ Built {int(float(row[yr_col]))}")
        except (TypeError, ValueError):
            pass
    subtitle = " &bull; ".join(loc_parts) if loc_parts else "Verified Cleaned Listing"

    # Optional waterfront badge (inline, no blank lines)
    waterfront_html = ""
    wf_col = next((c for c in row.index if "waterfront" in c.lower()), None)
    if wf_col and pd.notna(row.get(wf_col)) and float(row[wf_col]) == 1.0:
        waterfront_html = (
            '<span style="margin-left:6px;padding:2px 8px;border-radius:999px;'
            'font-size:11px;font-weight:700;color:#22D3EE;background:rgba(34,211,238,0.14);'
            'border:1px solid rgba(34,211,238,0.35);">🌊 Waterfront</span>'
        )

    # Compact attribute chips
    chips: List[str] = []
    if bed_col and pd.notna(row.get(bed_col)):
        chips.append(f"🛏️ {int(float(row[bed_col]))} Beds")
    if bath_col and pd.notna(row.get(bath_col)):
        chips.append(f"🛁 {float(row[bath_col]):g} Baths")
    if living_col and pd.notna(row.get(living_col)):
        chips.append(f"📐 {int(float(row[living_col])):,} sqft")
    grade_col = next((c for c in row.index if c.lower() == "grade"), None)
    grade_bar_html = ""
    if grade_col and pd.notna(row.get(grade_col)):
        g_val = int(float(row[grade_col]))
        chips.append(f"⭐ Grade {g_val}")
        g_pct = max(8, min(100, int(round(g_val / 13.0 * 100))))
        grade_bar_html = (
            f'<div style="margin-top:10px;">'
            f'<div style="display:flex;justify-content:space-between;font-size:11px;color:#94A3B8;margin-bottom:4px;">'
            f'<span>Build Quality</span><span style="color:#E2E8F0;font-weight:600;">{g_val}/13</span></div>'
            f'<div style="height:5px;border-radius:999px;background:#0B1020;overflow:hidden;">'
            f'<div style="width:{g_pct}%;height:100%;border-radius:999px;'
            f'background:linear-gradient(90deg,{tier_color},#22D3EE);"></div></div></div>'
        )

    chips_html = "".join(
        f'<span style="display:inline-block;margin:3px 5px 3px 0;padding:4px 9px;'
        f'border-radius:8px;font-size:12px;color:#E2E8F0;background:#111827;'
        f'border:1px solid rgba(148,163,184,0.16);">{html.escape(c)}</span>'
        for c in chips
    )

    card_html = (
        f'<div class="kpi-card" style="margin-bottom:14px;padding:16px 18px;'
        f'border-top:3px solid {tier_color};">'
        f'<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;">'
        f'<div><span style="padding:2px 9px;border-radius:999px;font-size:11px;font-weight:700;'
        f'color:{tier_color};background:{tier_color}22;border:1px solid {tier_color}55;">{tier_name}</span>'
        f'{waterfront_html}</div>'
        f'<span style="font-size:12px;color:#94A3B8;font-weight:600;">{html.escape(ppsf_str)}</span>'
        f'</div>'
        f'<div style="font-size:25px;font-weight:800;color:#F8FAFC;letter-spacing:-0.02em;margin-bottom:4px;">'
        f'{html.escape(price_str)}</div>'
        f'<div style="font-size:12.5px;color:#94A3B8;margin-bottom:10px;">{subtitle}</div>'
        f'<div>{chips_html}</div>'
        f'{grade_bar_html}'
        f'</div>'
    )
    st.html(card_html)


def render(model_status: Dict[str, Any]) -> None:
    """Render the creative Property Explorer page using real cleaned records only."""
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
                "Return here to search, filter, and browse real property listings.",
            ],
            icon="🏡",
        )
        return

    meta = model_status.get("metadata") or {}
    currency = meta.get("currency", "Original Dataset Units")
    target_hint = meta.get("dataset_info", {}).get("target_column")
    roles = detect_eda_columns(df, target_column=target_hint)
    target_col = roles["target"]
    living_col = roles["living_area"]
    lat_col, lon_col = _find_lat_lon_columns(df)

    # Studio Header Banner
    st.markdown(
        f"""
        <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between;
                    margin-bottom:0.9rem; padding:0.95rem 1.25rem; border-radius:14px;
                    background:linear-gradient(90deg, rgba(23,32,51,0.95) 0%, rgba(17,24,39,0.92) 100%);
                    border:1px solid rgba(34,211,238,0.28);">
            <div>
                <div style="font-size:1.25rem; font-weight:800; color:#F8FAFC;">
                    🏡 Property Explorer Studio
                </div>
                <div style="font-size:0.86rem; color:#94A3B8; margin-top:0.2rem;">
                    Browse, filter, map, and export verified listings from <code>{html.escape(dataset_path.name if dataset_path else 'cleaned dataset')}</code>.
                </div>
            </div>
            <div>
                <span style="padding:0.26rem 0.72rem; border-radius:999px; font-size:0.76rem; font-weight:700;
                             color:#22D3EE; background:rgba(34,211,238,0.12); border:1px solid rgba(34,211,238,0.3);">
                    {len(df):,} Real Properties &bull; {html.escape(currency)}
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "explorer_reset_nonce" not in st.session_state:
        st.session_state["explorer_reset_nonce"] = 0
    nonce = st.session_state["explorer_reset_nonce"]

    filtered_df = df.copy()
    all_prices = (
        pd.to_numeric(df[target_col], errors="coerce").dropna()
        if target_col and target_col in df.columns
        else pd.Series(dtype=float)
    )
    quartiles = (
        tuple(float(v) for v in np.percentile(all_prices, [25, 50, 75]))
        if not all_prices.empty
        else (0.0, 0.0, 0.0)
    )

    # Interactive Filter Studio
    with st.expander("🔍 Filter & Sort Listings", expanded=True):
        top_c1, top_c2, top_c3, top_c4 = st.columns([2.0, 1.3, 0.9, 0.8], gap="small")
        with top_c1:
            search_query = st.text_input(
                "Quick Search",
                placeholder="Search ZIP code, location, or attribute...",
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
        with top_c4:
            st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
            if st.button("↺ Reset", width="stretch", key=f"explorer_reset_btn_{nonce}"):
                st.session_state["explorer_reset_nonce"] += 1
                st.rerun()

        f_col1, f_col2 = st.columns(2, gap="medium")
        if target_col and not all_prices.empty and all_prices.min() < all_prices.max():
            min_p = int(math.floor(float(all_prices.min())))
            max_p = int(math.ceil(float(all_prices.max())))
            price_span = max_p - min_p
            price_step = 10000 if price_span >= 200000 else (1000 if price_span >= 10000 else 1)
            with f_col1:
                price_range = st.slider(
                    f"Price Range ({currency})",
                    min_value=min_p,
                    max_value=max_p,
                    value=(min_p, max_p),
                    step=price_step,
                    format="$%d" if "USD" in currency else "%d",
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

        attr_candidates = [
            c for c in (roles["bedrooms"], roles["bathrooms"], roles["living_area"])
            if c and c in df.columns and c != target_col
        ]
        wf_col = next((c for c in df.columns if "waterfront" in c.lower()), None)
        if attr_candidates or wf_col:
            n_cols = len(attr_candidates) + (1 if wf_col else 0)
            attr_cols = st.columns(n_cols, gap="medium")
            for idx, feat_col in enumerate(attr_candidates):
                series = pd.to_numeric(df[feat_col], errors="coerce").dropna()
                if series.empty or series.min() >= series.max():
                    continue
                arr = series.to_numpy(dtype=float)
                is_int_col = bool(
                    np.all(np.isclose(arr, np.round(arr)))
                    or "bath" in feat_col.lower()
                    or "bed" in feat_col.lower()
                )
                with attr_cols[idx]:
                    if is_int_col:
                        i_min = int(math.floor(float(np.min(arr))))
                        i_max = int(math.ceil(float(np.max(arr))))
                        span = i_max - i_min
                        i_step = 50 if span >= 2000 else (10 if span >= 200 else 1)
                        chosen = st.slider(
                            _format_label(feat_col),
                            min_value=i_min,
                            max_value=i_max,
                            value=(i_min, i_max),
                            step=i_step,
                            format="%d",
                            key=f"explorer_attr_{feat_col}_{nonce}",
                        )
                    else:
                        f_min, f_max = float(np.min(arr)), float(np.max(arr))
                        f_step = 0.5
                        chosen = st.slider(
                            _format_label(feat_col),
                            min_value=f_min,
                            max_value=f_max,
                            value=(f_min, f_max),
                            step=f_step,
                            format="%.1f",
                            key=f"explorer_attr_{feat_col}_{nonce}",
                        )
                    filtered_df = filtered_df[
                        (pd.to_numeric(filtered_df[feat_col], errors="coerce") >= chosen[0])
                        & (pd.to_numeric(filtered_df[feat_col], errors="coerce") <= chosen[1])
                    ]
            if wf_col:
                with attr_cols[-1]:
                    st.markdown("<div style='height: 1.55rem;'></div>", unsafe_allow_html=True)
                    wf_only = st.toggle(
                        "🌊 Waterfront Only",
                        value=False,
                        key=f"explorer_wf_{nonce}",
                    )
                    if wf_only:
                        filtered_df = filtered_df[pd.to_numeric(filtered_df[wf_col], errors="coerce") == 1]

    # Apply text search safely
    if search_query and search_query.strip():
        q = search_query.strip().lower()
        mask = pd.Series(False, index=filtered_df.index)
        for col in filtered_df.columns:
            mask = mask | filtered_df[col].astype(str).str.lower().str.contains(q, regex=False, na=False)
        filtered_df = filtered_df.loc[mask]

    if sort_col in filtered_df.columns:
        filtered_df = filtered_df.sort_values(
            by=sort_col,
            ascending=(sort_dir == "Ascending"),
            na_position="last",
        )

    # Live KPI Strip
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    filt_prices = (
        pd.to_numeric(filtered_df[target_col], errors="coerce").dropna()
        if target_col and target_col in filtered_df.columns
        else pd.Series(dtype=float)
    )
    with k1:
        render_kpi_card(
            label="Matching Homes",
            value=f"{len(filtered_df):,}",
            subtitle=f"{len(filtered_df) / len(df) * 100:.1f}% of dataset",
            icon="🔎",
            accent=COLORS["purple"],
        )
    with k2:
        render_kpi_card(
            label="Median Price",
            value=f"{filt_prices.median():,.0f}" if not filt_prices.empty else "—",
            subtitle=currency,
            icon="💰",
            accent=COLORS["cyan"],
        )
    with k3:
        ppsf_val = "—"
        if not filt_prices.empty and living_col and living_col in filtered_df.columns:
            areas = pd.to_numeric(filtered_df[living_col], errors="coerce")
            valid_ratio = (pd.to_numeric(filtered_df[target_col], errors="coerce") / areas.replace(0, np.nan)).dropna()
            if not valid_ratio.empty:
                ppsf_val = f"{valid_ratio.median():,.0f}"
        render_kpi_card(
            label="Median Price / Sqft",
            value=ppsf_val,
            subtitle=currency,
            icon="📐",
            accent=COLORS["indigo"],
        )
    with k4:
        range_val = (
            f"{filt_prices.min():,.0f} – {filt_prices.max():,.0f}"
            if not filt_prices.empty
            else "—"
        )
        render_kpi_card(
            label="Filtered Min – Max",
            value=f"{filt_prices.max():,.0f}" if not filt_prices.empty else "—",
            subtitle=f"Min: {filt_prices.min():,.0f} ({currency})" if not filt_prices.empty else currency,
            icon="🏆",
            accent=COLORS["green"],
        )

    st.markdown("<div style='height: 0.85rem;'></div>", unsafe_allow_html=True)

    if filtered_df.empty:
        render_empty_state(
            title="No Properties Match Your Filters",
            description="Try widening the price range, clearing the search text, or clicking Reset.",
            icon="🔍",
        )
        return

    # View Mode Tabs: Listing Cards | Interactive Map | Full Data Table
    view_tabs = ["🃏 Listing Cards", "📋 Data Table"]
    if lat_col and lon_col:
        view_tabs.insert(1, "🗺️ Map View")

    tabs = st.tabs(view_tabs)
    tab_map = {name: tab for name, tab in zip(view_tabs, tabs)}

    # Tab 1: Luxury Listing Cards with Pagination
    with tab_map["🃏 Listing Cards"]:
        c_p1, c_p2, c_p3 = st.columns([1.1, 1.1, 1.5], gap="medium")
        with c_p1:
            cards_per_page = st.selectbox("Cards per Page", options=[9, 12, 18, 24], index=0, key="cards_pp")
        total_card_pages = max(1, math.ceil(len(filtered_df) / cards_per_page))
        with c_p2:
            card_page = st.number_input(
                f"Page (1 – {total_card_pages})",
                min_value=1,
                max_value=total_card_pages,
                value=1,
                step=1,
                key="cards_page_num",
            )
        with c_p3:
            st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
            st.download_button(
                label=f"⬇️ Export Filtered CSV ({len(filtered_df):,} rows)",
                data=filtered_df.to_csv(index=False),
                file_name="filtered_housing_properties.csv",
                mime="text/csv",
                width="stretch",
                key="dl_cards_csv",
            )

        c_start = (int(card_page) - 1) * cards_per_page
        c_end = min(c_start + cards_per_page, len(filtered_df))
        st.caption(f"Showing properties **{c_start + 1:,}–{c_end:,}** of **{len(filtered_df):,}** matching listings.")

        page_rows = filtered_df.iloc[c_start:c_end]
        grid_cols = st.columns(3, gap="medium")
        for idx, (_row_idx, row) in enumerate(page_rows.iterrows()):
            with grid_cols[idx % 3]:
                _render_property_card(row, roles, currency, quartiles)

    # Tab 2: Interactive Dark Geospatial Map (when lat/long exist)
    if "🗺️ Map View" in tab_map:
        with tab_map["🗺️ Map View"]:
            hover_cols = [c for c in (roles["bedrooms"], roles["bathrooms"], roles["living_area"], roles["location"]) if c and c in filtered_df.columns]
            map_cols = list(dict.fromkeys([lat_col, lon_col, target_col] + hover_cols))
            map_df = filtered_df[map_cols].dropna(subset=[lat_col, lon_col, target_col])
            if len(map_df) > 2500:
                map_df = map_df.sample(n=2500, random_state=42)
                st.caption("Showing a representative sample of 2,500 filtered homes for smooth interactive map performance.")

            cmax = float(np.percentile(map_df[target_col], 95)) if not map_df.empty else 1.0
            fig_map = px.scatter(
                map_df,
                x=lon_col,
                y=lat_col,
                color=target_col,
                hover_data=hover_cols,
                color_continuous_scale=["#22D3EE", "#6366F1", "#8B5CF6", "#EC4899"],
                range_color=[float(map_df[target_col].min()), cmax],
                opacity=0.78,
                title=f"Filtered Listings Geospatial Map ({len(map_df):,} homes • {currency})",
                labels={lon_col: "Longitude", lat_col: "Latitude", target_col: f"Price ({currency})"},
            )
            fig_map.update_traces(marker={"size": 6})
            fig_map.update_layout(
                height=540,
                yaxis={"scaleanchor": "x", "scaleratio": 1.45},
            )
            apply_dark_plotly_theme(fig_map)
            st.plotly_chart(fig_map, width="stretch")

    # Tab 3: Clean Formatted Data Table with Pagination
    with tab_map["📋 Data Table"]:
        t_p1, t_p2, t_p3 = st.columns([1.1, 1.1, 1.5], gap="medium")
        with t_p1:
            page_size = st.selectbox("Rows per Page", options=[25, 50, 100, 200], index=1, key="table_pp")
        total_pages = max(1, math.ceil(len(filtered_df) / page_size))
        with t_p2:
            current_page = st.number_input(
                f"Page (1 – {total_pages})",
                min_value=1,
                max_value=total_pages,
                value=1,
                step=1,
                key="table_page_num",
            )
        with t_p3:
            st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
            st.download_button(
                label=f"⬇️ Download Filtered ({len(filtered_df):,} rows)",
                data=filtered_df.to_csv(index=False),
                file_name="filtered_housing_properties.csv",
                mime="text/csv",
                width="stretch",
                key="dl_table_csv",
            )

        t_start = (int(current_page) - 1) * page_size
        t_end = min(t_start + page_size, len(filtered_df))
        display_cols = [c for c in filtered_df.columns if c != "has_extreme_outlier"]
        page_df = filtered_df.iloc[t_start:t_end][display_cols]

        col_cfg: Dict[str, Any] = {}
        if target_col and target_col in display_cols:
            col_cfg[target_col] = st.column_config.NumberColumn(
                f"Price ({currency})",
                format="$%,.0f" if "USD" in currency else "%,.0f",
            )
        if living_col and living_col in display_cols:
            col_cfg[living_col] = st.column_config.NumberColumn("Living Area (sqft)", format="%,.0f")

        st.caption(f"Displaying rows **{t_start + 1:,}–{t_end:,}** of **{len(filtered_df):,}** matching properties.")
        st.dataframe(page_df, width="stretch", height=480, column_config=col_cfg)
