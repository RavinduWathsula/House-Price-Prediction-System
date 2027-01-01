"""Page 2: House Price Predictor – Split-Screen Real Estate Valuation Studio.

Dynamically organizes the saved model's actual training features into clean,
intelligent input groups (sliders for bounded ratings, toggles for binary flags,
selectboxes for categories, compact number inputs for continuous dimensions),
validates inputs strictly, runs `src.prediction.predict_house_price()` without
refitting, and displays a rich valuation card with a real market-position gauge
and downloadable reports.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.eda import detect_eda_columns
from src.prediction import predict_house_price, validate_input_features
from ui.layout import (
    COLORS,
    apply_dark_plotly_theme,
    format_feature_label,
    render_empty_state,
    render_model_unavailable_notice,
)
from ui.state import load_cleaned_dataset

SELECT_PLACEHOLDER = "— Select an option —"
_format_label = format_feature_label


def _extract_encoder_categories(
    pipeline: Any,
    categorical_features: List[str],
) -> Dict[str, List[str]]:
    """Extract known training categories from the saved Pipeline's OneHotEncoder."""
    categories_map: Dict[str, List[str]] = {}
    try:
        preprocessor = pipeline.named_steps.get("preprocessor")
        if preprocessor is None or "cat" not in preprocessor.named_transformers_:
            return categories_map
        cat_pipe = preprocessor.named_transformers_["cat"]
        encoder = cat_pipe.named_steps.get("encoder")
        if encoder is None or not hasattr(encoder, "categories_"):
            return categories_map
        for col, cats in zip(categorical_features, encoder.categories_):
            categories_map[col] = sorted(str(v) for v in cats if pd.notna(v))
    except Exception:
        return {}
    return categories_map


def _build_numeric_profile(
    cleaned_df: Optional[pd.DataFrame],
    col_name: str,
) -> Dict[str, Any]:
    """Compute real min, max, median, integer-flag, and UI control type from cleaned data."""
    profile: Dict[str, Any] = {
        "has_stats": False,
        "min": None,
        "max": None,
        "default": 0.0,
        "is_integer": False,
        "is_binary": False,
        "is_rating_slider": False,
    }
    if cleaned_df is None or col_name not in cleaned_df.columns:
        return profile

    series = pd.to_numeric(cleaned_df[col_name], errors="coerce").dropna()
    if series.empty:
        return profile

    arr = series.to_numpy(dtype=float)
    unique_vals = np.unique(arr)
    is_int = bool(np.all(np.isclose(arr, np.round(arr))))
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    med_val = float(np.median(arr))

    is_binary = bool(is_int and set(unique_vals.tolist()).issubset({0.0, 1.0}) and len(unique_vals) == 2)
    is_rating_slider = bool(
        is_int
        and not is_binary
        and min_val >= 0
        and (max_val - min_val) <= 15
        and len(unique_vals) >= 3
        and not any(kw in col_name.lower() for kw in ("bed", "bath", "yr", "year", "sqft", "area", "lot"))
    )

    profile.update(
        {
            "has_stats": True,
            "min": min_val,
            "max": max_val,
            "default": float(int(round(med_val))) if is_int else round(med_val, 2),
            "is_integer": is_int,
            "is_binary": is_binary,
            "is_rating_slider": is_rating_slider,
        }
    )
    return profile


def _categorize_features_for_ui(
    numeric_features: List[str],
    categorical_features: List[str],
) -> Dict[str, List[str]]:
    """Dynamically group actual model features into intuitive studio sections."""
    groups: Dict[str, List[str]] = {
        "core": [],
        "quality": [],
        "location_age": [],
        "other": [],
    }

    core_kw = ("bed", "bath", "sqft_living", "sqft_lot", "sqft_above", "sqft_basement", "floor", "area", "room", "lot")
    quality_kw = ("waterfront", "view", "condition", "grade", "quality", "garage", "pool", "fire")
    loc_age_kw = ("zip", "postal", "lat", "long", "lon", "yr_", "year", "age", "renov", "remod", "neigh", "city", "loc", "15")

    for col in numeric_features:
        lower = col.lower()
        if any(kw in lower for kw in loc_age_kw):
            groups["location_age"].append(col)
        elif any(kw in lower for kw in quality_kw):
            groups["quality"].append(col)
        elif any(kw in lower for kw in core_kw):
            groups["core"].append(col)
        else:
            groups["other"].append(col)

    for col in categorical_features:
        groups["location_age"].append(col)

    return groups


def _extract_real_preset_row(
    cleaned_df: Optional[pd.DataFrame],
    target_col: Optional[str],
    input_features: List[str],
    quantile: float,
) -> Optional[Dict[str, Any]]:
    """Pick an actual representative property near the requested price quantile."""
    if cleaned_df is None or not target_col or target_col not in cleaned_df.columns:
        return None
    valid = cleaned_df.dropna(subset=[target_col])
    if valid.empty:
        return None
    target_val = float(np.percentile(pd.to_numeric(valid[target_col], errors="coerce").dropna(), quantile * 100.0))
    idx = (pd.to_numeric(valid[target_col], errors="coerce") - target_val).abs().idxmin()
    row = valid.loc[idx]
    return {col: row[col] for col in input_features if col in row.index}


def _validate_user_inputs(
    raw_inputs: Dict[str, Any],
    input_features: List[str],
    numeric_features: List[str],
    categorical_features: List[str],
    numeric_profiles: Dict[str, Dict[str, Any]],
) -> Tuple[List[str], List[str]]:
    """Validate required fields, numeric finiteness, and observed dataset ranges."""
    errors: List[str] = []
    warnings: List[str] = []

    for col in input_features:
        label = _format_label(col)
        val = raw_inputs.get(col)

        if col in categorical_features:
            if val is None or str(val).strip() == "" or val == SELECT_PLACEHOLDER:
                errors.append(f"{label} (`{col}`): Please select or enter a valid category.")
        elif col in numeric_features:
            if val is None:
                errors.append(f"{label} (`{col}`): A numerical value is required.")
                continue
            try:
                num_val = float(val)
            except (TypeError, ValueError):
                errors.append(f"{label} (`{col}`): Must be a valid number.")
                continue

            if not np.isfinite(num_val):
                errors.append(f"{label} (`{col}`): Must be a finite number.")
                continue

            prof = numeric_profiles.get(col, {})
            if prof.get("has_stats"):
                obs_min = prof["min"]
                obs_max = prof["max"]
                if obs_min >= 0 and num_val < 0:
                    errors.append(
                        f"{label} (`{col}`): Cannot be negative (dataset minimum is {obs_min:,.2f})."
                    )
                elif obs_min > 0 and num_val <= 0:
                    errors.append(
                        f"{label} (`{col}`): Must be strictly greater than 0 "
                        f"(dataset range: {obs_min:,.2f} to {obs_max:,.2f})."
                    )
                elif num_val < obs_min or num_val > obs_max:
                    warnings.append(
                        f"**{label}** (`{col}` = {num_val:,.2f}) is outside the observed "
                        f"training range ({obs_min:,.2f} – {obs_max:,.2f}); Linear Regression "
                        "extrapolation may be less reliable."
                    )

    return errors, warnings


def _build_text_summary(result: Dict[str, Any]) -> str:
    """Format a clean downloadable plain-text prediction summary."""
    lines = [
        "================================================================",
        "EstatePredict AI – House Price Prediction Summary",
        "================================================================",
        f"Generated (UTC):   {result['timestamp_utc']}",
        f"Model Used:        {result['model_name']} (Scikit-learn Pipeline)",
        f"Currency / Unit:   {result['currency']} ({result['price_unit']})",
        f"Predicted Price:   {result['predicted_price']:,.2f} {result['currency']}",
        "",
        "Entered Property Details:",
        "----------------------------------------------------------------",
    ]
    for feat, val in result["entered_inputs"].items():
        lines.append(f"  - {_format_label(feat)} ({feat}): {val}")

    lines.extend(
        [
            "",
            "Disclaimer:",
            "----------------------------------------------------------------",
            "This figure is a Machine Learning estimate generated from historical",
            "training data by a Linear Regression model. It is NOT a guaranteed",
            "market valuation, official appraisal, or financial advice.",
            "================================================================",
        ]
    )
    return "\n".join(lines) + "\n"


def _build_csv_summary(result: Dict[str, Any]) -> str:
    """Format a single-row downloadable CSV prediction record."""
    row = {
        "timestamp_utc": result["timestamp_utc"],
        "model_name": result["model_name"],
        "currency": result["currency"],
        "target_price_unit": result["price_unit"],
        "predicted_price": round(result["predicted_price"], 2),
    }
    for feat, val in result["entered_inputs"].items():
        row[feat] = val
    return pd.DataFrame([row]).to_csv(index=False)


def _render_feature_widget(
    col_name: str,
    categorical_features: List[str],
    numeric_profiles: Dict[str, Dict[str, Any]],
    encoder_categories: Dict[str, List[str]],
    cleaned_df: Optional[pd.DataFrame],
    preset_values: Dict[str, Any],
    nonce: int,
) -> Any:
    """Render the most intuitive Streamlit control for a single feature."""
    label = _format_label(col_name)

    if col_name in categorical_features:
        options: List[str] = []
        if col_name in encoder_categories and encoder_categories[col_name]:
            options = encoder_categories[col_name]
        elif cleaned_df is not None and col_name in cleaned_df.columns:
            options = sorted(cleaned_df[col_name].dropna().astype(str).unique().tolist())

        if options:
            all_opts = [SELECT_PLACEHOLDER] + options
            default_idx = 1
            if col_name in preset_values and pd.notna(preset_values[col_name]):
                preset_str = str(preset_values[col_name])
                if preset_str in options:
                    default_idx = all_opts.index(preset_str)
            return st.selectbox(
                label=label,
                options=all_opts,
                index=default_idx,
                help=f"Select category for `{col_name}`.",
                key=f"cat_{col_name}_{nonce}",
            )
        return st.text_input(
            label=label,
            value=str(preset_values.get(col_name, "")),
            help=f"Enter category for `{col_name}`.",
            key=f"cat_{col_name}_{nonce}",
        )

    prof = numeric_profiles[col_name]
    raw_default = preset_values.get(col_name, prof["default"])
    try:
        default_num = float(raw_default) if pd.notna(raw_default) else float(prof["default"])
    except (TypeError, ValueError):
        default_num = float(prof["default"])

    if prof["has_stats"]:
        help_text = (
            f"Column `{col_name}` • Range: {prof['min']:,.2f} to {prof['max']:,.2f} "
            f"(median: {prof['default']:,.2f})"
        )
    else:
        help_text = f"Numeric input for `{col_name}`."

    if prof["is_binary"]:
        checked = st.toggle(
            label=f"{label} (Yes / No)",
            value=bool(round(default_num) == 1),
            help=help_text,
            key=f"bin_{col_name}_{nonce}",
        )
        return 1 if checked else 0

    if prof["is_rating_slider"]:
        min_i = int(prof["min"])
        max_i = int(prof["max"])
        clamped = max(min_i, min(max_i, int(round(default_num))))
        return st.slider(
            label=label,
            min_value=min_i,
            max_value=max_i,
            value=clamped,
            step=1,
            help=help_text,
            key=f"sld_{col_name}_{nonce}",
        )

    if prof["is_integer"] or "bath" in col_name.lower():
        return st.number_input(
            label=label,
            value=int(round(default_num)),
            step=1,
            help=help_text,
            key=f"num_{col_name}_{nonce}",
        )

    return st.number_input(
        label=label,
        value=round(default_num, 2),
        step=0.25 if "bath" in col_name.lower() or "floor" in col_name.lower() else 1.0,
        format="%.2f",
        help=help_text,
        key=f"num_{col_name}_{nonce}",
    )


def _render_valuation_gauge(
    predicted_price: float,
    prices: pd.Series,
    currency: str,
) -> None:
    """Render an interactive dark gauge positioning the estimate against real market quartiles."""
    q1, q2, q3, p95 = np.percentile(prices, [25, 50, 75, 95])
    axis_max = max(float(p95), predicted_price * 1.15)

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=predicted_price,
            number={"prefix": "$ " if "USD" in currency else "", "valueformat": ",.0f", "font": {"size": 28, "color": "#F8FAFC"}},
            delta={
                "reference": float(q2),
                "relative": True,
                "valueformat": ".1%",
                "increasing": {"color": COLORS["cyan"]},
                "decreasing": {"color": COLORS["purple"]},
            },
            title={"text": f"Estimate vs. Market Median ({q2:,.0f})", "font": {"size": 14, "color": "#94A3B8"}},
            gauge={
                "axis": {"range": [0, axis_max], "tickcolor": "#94A3B8", "tickfont": {"size": 10}},
                "bar": {"color": COLORS["purple"], "thickness": 0.28},
                "bgcolor": "#111827",
                "borderwidth": 1,
                "bordercolor": "rgba(148,163,184,0.22)",
                "steps": [
                    {"range": [0, q1], "color": "rgba(34, 211, 238, 0.16)"},
                    {"range": [q1, q2], "color": "rgba(99, 102, 241, 0.18)"},
                    {"range": [q2, q3], "color": "rgba(139, 92, 246, 0.20)"},
                    {"range": [q3, axis_max], "color": "rgba(34, 197, 94, 0.16)"},
                ],
                "threshold": {
                    "line": {"color": COLORS["cyan"], "width": 3},
                    "thickness": 0.80,
                    "value": float(q2),
                },
            },
        )
    )
    fig.update_layout(height=255, margin={"l": 18, "r": 18, "t": 44, "b": 8})
    apply_dark_plotly_theme(fig)
    st.plotly_chart(fig, width="stretch")


def render(model_status: Dict[str, Any]) -> None:
    """Render the creative, split-screen House Price Predictor Studio."""
    if not model_status.get("available") or model_status.get("pipeline") is None:
        render_model_unavailable_notice(model_status)
        return

    pipeline = model_status["pipeline"]
    meta = model_status.get("metadata") or {}
    ds_info = meta.get("dataset_info") or {}
    feature_names = meta.get("feature_names") or {}
    test_m = meta.get("evaluation_metrics", {}).get("test") or {}

    input_features: List[str] = list(feature_names.get("input_features") or [])
    if not input_features and hasattr(pipeline, "feature_names_in_"):
        input_features = [str(c) for c in pipeline.feature_names_in_]

    numeric_features: List[str] = list(feature_names.get("numeric_features") or [])
    categorical_features: List[str] = list(feature_names.get("categorical_features") or [])
    if not numeric_features and not categorical_features:
        numeric_features = list(input_features)

    if not input_features:
        render_empty_state(
            title="Model Feature Schema Unavailable",
            description="Saved model metadata does not list expected input features. Re-run `python main.py`.",
            icon="⚠️",
            is_error=True,
        )
        return

    currency = meta.get("currency", "Dataset Currency")
    price_unit = meta.get("target_price_unit", "Original dataset price units")
    model_name = meta.get("model_name", "LinearRegression")

    if "predictor_form_nonce" not in st.session_state:
        st.session_state["predictor_form_nonce"] = 0
    if "predictor_preset_values" not in st.session_state:
        st.session_state["predictor_preset_values"] = {}
    if "last_prediction_result" not in st.session_state:
        st.session_state["last_prediction_result"] = None

    cleaned_df, _path, _err = load_cleaned_dataset()
    roles = detect_eda_columns(cleaned_df, target_column=ds_info.get("target_column")) if cleaned_df is not None else {}
    target_col = roles.get("target")
    prices = (
        pd.to_numeric(cleaned_df[target_col], errors="coerce").dropna()
        if cleaned_df is not None and target_col and target_col in cleaned_df.columns
        else pd.Series(dtype=float)
    )

    encoder_categories = _extract_encoder_categories(pipeline, categorical_features)
    numeric_profiles = {col: _build_numeric_profile(cleaned_df, col) for col in numeric_features}
    groups = _categorize_features_for_ui(numeric_features, categorical_features)

    # Studio Header Strip
    r2_badge = f"R² {test_m['r2']:.4f}" if isinstance(test_m.get("r2"), (int, float)) else "Model Ready"
    st.markdown(
        f"""
        <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between;
                    margin-bottom:0.9rem; padding:0.95rem 1.25rem; border-radius:14px;
                    background:linear-gradient(90deg, rgba(23,32,51,0.95) 0%, rgba(17,24,39,0.92) 100%);
                    border:1px solid rgba(139,92,246,0.28);">
            <div>
                <div style="font-size:1.25rem; font-weight:800; color:#F8FAFC;">
                    🏷️ AI Property Valuation Studio
                </div>
                <div style="font-size:0.86rem; color:#94A3B8; margin-top:0.2rem;">
                    Configure property attributes on the left to compute an instant {html.escape(currency)} estimate using the saved {html.escape(model_name)} pipeline.
                </div>
            </div>
            <div style="margin-top:0.35rem;">
                <span style="padding:0.26rem 0.7rem; border-radius:999px; font-size:0.76rem; font-weight:700;
                             color:#22D3EE; background:rgba(34,211,238,0.12); border:1px solid rgba(34,211,238,0.3); margin-right:0.4rem;">
                    {html.escape(currency)}
                </span>
                <span style="padding:0.26rem 0.7rem; border-radius:999px; font-size:0.76rem; font-weight:700;
                             color:#22C55E; background:rgba(34,197,94,0.12); border:1px solid rgba(34,197,94,0.3);">
                    {html.escape(r2_badge)} &bull; {len(input_features)} Features
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Real-Data Quick Preset Bar (derived from actual dataset quartiles, never fake)
    if cleaned_df is not None and not prices.empty:
        p_c1, p_c2, p_c3, p_c4 = st.columns([1.2, 1, 1, 1], gap="small")
        with p_c1:
            st.markdown(
                "<div style='padding-top:0.42rem; font-size:0.82rem; color:#94A3B8; font-weight:600;'>⚡ Load Real Dataset Profile:</div>",
                unsafe_allow_html=True,
            )
        with p_c2:
            if st.button("Entry Home (Q1)", width="stretch", key="preset_q1"):
                st.session_state["predictor_preset_values"] = _extract_real_preset_row(cleaned_df, target_col, input_features, 0.25) or {}
                st.session_state["predictor_form_nonce"] += 1
                st.rerun()
        with p_c3:
            if st.button("Median Home (Q2)", width="stretch", key="preset_q2"):
                st.session_state["predictor_preset_values"] = _extract_real_preset_row(cleaned_df, target_col, input_features, 0.50) or {}
                st.session_state["predictor_form_nonce"] += 1
                st.rerun()
        with p_c4:
            if st.button("Premium Home (Q3)", width="stretch", key="preset_q3"):
                st.session_state["predictor_preset_values"] = _extract_real_preset_row(cleaned_df, target_col, input_features, 0.75) or {}
                st.session_state["predictor_form_nonce"] += 1
                st.rerun()

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    # Split-Screen Studio: Left Form (1.42fr) | Right Valuation Panel (1.0fr)
    form_col, result_col = st.columns([1.42, 1.0], gap="large")
    nonce = st.session_state["predictor_form_nonce"]
    preset_values = st.session_state["predictor_preset_values"]
    raw_inputs: Dict[str, Any] = {}

    with form_col:
        with st.form(key=f"predictor_form_{nonce}", clear_on_submit=False):
            tab_specs = []
            if groups["core"]:
                tab_specs.append(("🏡 Size & Layout", groups["core"]))
            if groups["quality"]:
                tab_specs.append(("⭐ Quality & Features", groups["quality"]))
            if groups["location_age"]:
                tab_specs.append(("📍 Location & Age", groups["location_age"]))
            if groups["other"]:
                tab_specs.append(("🔧 Additional", groups["other"]))

            tabs = st.tabs([title for title, _ in tab_specs])
            for tab, (_title, cols_in_group) in zip(tabs, tab_specs):
                with tab:
                    grid_cols = st.columns(2, gap="medium")
                    for idx, col_name in enumerate(cols_in_group):
                        with grid_cols[idx % 2]:
                            raw_inputs[col_name] = _render_feature_widget(
                                col_name=col_name,
                                categorical_features=categorical_features,
                                numeric_profiles=numeric_profiles,
                                encoder_categories=encoder_categories,
                                cleaned_df=cleaned_df,
                                preset_values=preset_values,
                                nonce=nonce,
                            )

            st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
            b1, b2 = st.columns([2.6, 1.0], gap="small")
            with b1:
                submitted = st.form_submit_button(
                    "✨ Estimate Property Price",
                    type="primary",
                    width="stretch",
                )
            with b2:
                reset_clicked = st.form_submit_button(
                    "↺ Reset",
                    width="stretch",
                )

    if reset_clicked:
        st.session_state["predictor_form_nonce"] += 1
        st.session_state["predictor_preset_values"] = {}
        st.session_state["last_prediction_result"] = None
        st.rerun()

    if submitted:
        errors, range_warnings = _validate_user_inputs(
            raw_inputs=raw_inputs,
            input_features=input_features,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            numeric_profiles=numeric_profiles,
        )
        if errors:
            st.session_state["last_prediction_result"] = None
            with result_col:
                render_empty_state(
                    title="Input Validation Required",
                    description="Please fix the highlighted fields before estimating:",
                    steps=errors,
                    icon="⚠️",
                    is_error=True,
                )
            return

        try:
            validate_input_features(
                raw_inputs,
                expected_features=input_features,
                numeric_features=numeric_features,
                categorical_features=categorical_features,
            )
            predicted_price = predict_house_price(
                model=pipeline,
                input_data=raw_inputs,
                expected_features=input_features,
                numeric_features=numeric_features,
                categorical_features=categorical_features,
            )
            st.session_state["last_prediction_result"] = {
                "predicted_price": predicted_price,
                "currency": currency,
                "price_unit": price_unit,
                "model_name": model_name,
                "timestamp_utc": datetime.now(timezone.utc).strftime("%b %d, %Y • %H:%M UTC"),
                "entered_inputs": {feat: raw_inputs[feat] for feat in input_features},
                "range_warnings": range_warnings,
            }
        except Exception as exc:
            st.session_state["last_prediction_result"] = None
            with result_col:
                render_empty_state(
                    title="Prediction Failed",
                    description=f"The saved pipeline could not compute an estimate: {exc}",
                    icon="⚠️",
                    is_error=True,
                )
            return

    # Right Column: Live Valuation Output Panel
    with result_col:
        result = st.session_state.get("last_prediction_result")
        if result is None:
            st.markdown(
                f"""
                <div class="surface-card" style="padding:1.6rem 1.45rem; border:1px dashed rgba(139,92,246,0.45);">
                    <div style="font-size:0.76rem; font-weight:700; text-transform:uppercase;
                                letter-spacing:0.08em; color:#22D3EE; margin-bottom:0.4rem;">
                        Live Valuation Panel
                    </div>
                    <h4 style="font-size:1.2rem; margin-bottom:0.55rem;">Ready to Estimate</h4>
                    <p style="margin-bottom:0.9rem;">
                        Adjust the property attributes across the <strong>Size &amp; Layout</strong>,
                        <strong>Quality &amp; Features</strong>, and <strong>Location &amp; Age</strong> tabs,
                        or load a real dataset preset above, then click <strong>Estimate Property Price</strong>.
                    </p>
                    <p style="font-size:0.82rem; color:#CBD5E1;">
                        &bull; Model: <strong>{html.escape(model_name)}</strong> (no refitting)<br/>
                        &bull; Currency: <strong>{html.escape(currency)}</strong> ({html.escape(price_unit)})<br/>
                        &bull; Honest ML output: no placeholder prices shown before prediction.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        # Compute Market Tier & Price per Sqft (if living area exists)
        est_price = result["predicted_price"]
        tier_label = "Market Estimate"
        if not prices.empty:
            q1, q2, q3 = np.percentile(prices, [25, 50, 75])
            if est_price <= q1:
                tier_label = "Entry Tier (≤ 25th Pct)"
            elif est_price <= q2:
                tier_label = "Core Market (25th–50th Pct)"
            elif est_price <= q3:
                tier_label = "Premium Tier (50th–75th Pct)"
            else:
                tier_label = "Luxury Tier (> 75th Pct)"

        living_col = roles.get("living_area")
        ppsf_html = ""
        if living_col and living_col in result["entered_inputs"]:
            try:
                area_val = float(result["entered_inputs"][living_col])
                if area_val > 0:
                    ppsf_html = f" &bull; <strong>{est_price / area_val:,.2f}</strong> / unit area"
            except (TypeError, ValueError):
                pass

        st.markdown(
            f"""
            <div class="prediction-result-card" style="margin-top:0;">
                <div class="prediction-result-label">
                    Estimated Value ({html.escape(result['currency'])}) &bull; {html.escape(tier_label)}
                </div>
                <p class="prediction-result-value">{est_price:,.2f}</p>
                <div class="prediction-result-meta">
                    {html.escape(result['price_unit'])}{ppsf_html}<br/>
                    {html.escape(result['model_name'])} &bull; {html.escape(result['timestamp_utc'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not prices.empty:
            _render_valuation_gauge(est_price, prices, result["currency"])

        if result["range_warnings"]:
            st.warning(
                "**Extrapolation Notice:**\n\n"
                + "\n".join(f"- {w}" for w in result["range_warnings"])
            )

        st.markdown(
            f"""
            <div class="surface-card" style="padding:0.9rem 1.1rem; margin-top:0.25rem;">
                <p style="font-size:0.82rem;">
                    <strong>Disclaimer:</strong> Machine Learning estimate in
                    <strong>{html.escape(result['currency'])}</strong> based on historical
                    records—not a guaranteed market valuation or formal appraisal.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        dl1, dl2 = st.columns(2, gap="small")
        with dl1:
            st.download_button(
                label="⬇️ Summary (.txt)",
                data=_build_text_summary(result),
                file_name="estatepredict_estimate.txt",
                mime="text/plain",
                width="stretch",
            )
        with dl2:
            st.download_button(
                label="⬇️ Record (.csv)",
                data=_build_csv_summary(result),
                file_name="estatepredict_estimate.csv",
                mime="text/csv",
                width="stretch",
            )

        with st.expander("📋 View Entered Property Details", expanded=False):
            details_df = pd.DataFrame(
                [
                    {"Feature": _format_label(k), "Column": k, "Value": str(v)}
                    for k, v in result["entered_inputs"].items()
                ]
            )
            st.dataframe(details_df, width="stretch", hide_index=True)
