"""Page 2: House Price Predictor – dynamic, schema-driven ML inference UI.

Dynamically constructs input fields from the saved model's actual training
features, validates required fields and ranges, invokes the loaded Scikit-learn
Pipeline via `src.prediction.predict_house_price()` without refitting, and
displays a premium result summary with downloadable report export.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
import html

import numpy as np
import pandas as pd
import streamlit as st

from src.prediction import predict_house_price, validate_input_features
from ui.layout import (
    render_empty_state,
    render_model_unavailable_notice,
    render_section_header,
)
from ui.state import load_cleaned_dataset

SELECT_PLACEHOLDER = "— Select an option —"


def _format_label(column_name: str) -> str:
    """Convert a raw column name into a clean, human-readable field label."""
    return column_name.replace("_", " ").strip().title()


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
    """Compute real min, max, median, and integer-flag hints from cleaned data."""
    profile: Dict[str, Any] = {
        "has_stats": False,
        "min": None,
        "max": None,
        "default": 0.0,
        "is_integer": False,
    }
    if cleaned_df is None or col_name not in cleaned_df.columns:
        return profile

    series = pd.to_numeric(cleaned_df[col_name], errors="coerce").dropna()
    if series.empty:
        return profile

    arr = series.to_numpy(dtype=float)
    is_int = bool(np.all(np.isclose(arr, np.round(arr))))
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    med_val = float(np.median(arr))

    profile.update(
        {
            "has_stats": True,
            "min": min_val,
            "max": max_val,
            "default": float(int(round(med_val))) if is_int else round(med_val, 2),
            "is_integer": is_int,
        }
    )
    return profile


def _validate_user_inputs(
    raw_inputs: Dict[str, Any],
    input_features: List[str],
    numeric_features: List[str],
    categorical_features: List[str],
    numeric_profiles: Dict[str, Dict[str, Any]],
) -> Tuple[List[str], List[str]]:
    """Validate required fields, numeric finiteness, and observed dataset ranges.

    Returns:
        Tuple `(errors, range_warnings)`.
    """
    errors: List[str] = []
    warnings: List[str] = []

    for col in input_features:
        label = _format_label(col)
        val = raw_inputs.get(col)

        if col in categorical_features:
            if val is None or str(val).strip() == "" or val == SELECT_PLACEHOLDER:
                errors.append(f"**{label}** (`{col}`): Please select or enter a valid category.")
        elif col in numeric_features:
            if val is None:
                errors.append(f"**{label}** (`{col}`): A numerical value is required.")
                continue
            try:
                num_val = float(val)
            except (TypeError, ValueError):
                errors.append(f"**{label}** (`{col}`): Must be a valid number.")
                continue

            if not np.isfinite(num_val):
                errors.append(f"**{label}** (`{col}`): Must be a finite number.")
                continue

            prof = numeric_profiles.get(col, {})
            if prof.get("has_stats"):
                obs_min = prof["min"]
                obs_max = prof["max"]
                if obs_min >= 0 and num_val < 0:
                    errors.append(
                        f"**{label}** (`{col}`): Cannot be negative (dataset minimum is {obs_min:,.2f})."
                    )
                elif obs_min > 0 and num_val <= 0:
                    errors.append(
                        f"**{label}** (`{col}`): Must be strictly greater than 0 "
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


def render(model_status: Dict[str, Any]) -> None:
    """Render the complete House Price Predictor page."""
    render_section_header(
        "House Price Predictor",
        "Enter property details below to generate a real-time price estimate using the saved Linear Regression pipeline.",
    )

    # Strict guard: never show predictions if model is not trained or loaded correctly
    if not model_status.get("available") or model_status.get("pipeline") is None:
        render_model_unavailable_notice(model_status)
        return

    pipeline = model_status["pipeline"]
    meta = model_status.get("metadata") or {}
    feature_names = meta.get("feature_names") or {}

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
            description=(
                "The saved model metadata does not contain expected input feature names. "
                "Please re-run `python main.py` to regenerate the pipeline and metadata."
            ),
            icon="⚠️",
            is_error=True,
        )
        return

    currency = meta.get("currency", "Dataset Currency")
    price_unit = meta.get("target_price_unit", "Original dataset price units")
    model_name = meta.get("model_name", "LinearRegression")

    # Initialize minimal page-local state for clean form reset and latest result
    if "predictor_form_nonce" not in st.session_state:
        st.session_state["predictor_form_nonce"] = 0
    if "last_prediction_result" not in st.session_state:
        st.session_state["last_prediction_result"] = None

    cleaned_df, _path, _err = load_cleaned_dataset()
    encoder_categories = _extract_encoder_categories(pipeline, categorical_features)

    numeric_profiles: Dict[str, Dict[str, Any]] = {
        col: _build_numeric_profile(cleaned_df, col) for col in numeric_features
    }

    # Model & Currency Context Card
    st.markdown(
        f"""
        <div class="surface-card">
            <h4>Active Prediction Pipeline</h4>
            <p>
                <strong>Model:</strong> {html.escape(model_name)} (Saved Joblib Pipeline &bull; No refitting during inference)<br/>
                <strong>Expected Inputs:</strong> {len(input_features)} features
                ({len(numeric_features)} numerical, {len(categorical_features)} categorical)<br/>
                <strong>Currency &amp; Price Unit:</strong> {html.escape(currency)} ({html.escape(price_unit)})
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nonce = st.session_state["predictor_form_nonce"]
    raw_inputs: Dict[str, Any] = {}

    with st.form(key=f"predictor_form_{nonce}", clear_on_submit=False):
        if numeric_features:
            st.markdown("##### 📐 Numerical Property Features")
            num_cols = st.columns(2, gap="medium")
            for idx, col_name in enumerate(numeric_features):
                prof = numeric_profiles[col_name]
                label = _format_label(col_name)
                if prof["has_stats"]:
                    help_text = (
                        f"Column `{col_name}` — observed range: "
                        f"{prof['min']:,.2f} to {prof['max']:,.2f} "
                        f"(median: {prof['default']:,.2f})."
                    )
                else:
                    help_text = f"Enter a numeric value for `{col_name}`."

                with num_cols[idx % 2]:
                    if prof["is_integer"]:
                        raw_inputs[col_name] = st.number_input(
                            label=label,
                            value=int(prof["default"]),
                            step=1,
                            help=help_text,
                            key=f"num_{col_name}_{nonce}",
                        )
                    else:
                        raw_inputs[col_name] = st.number_input(
                            label=label,
                            value=float(prof["default"]),
                            step=1.0,
                            format="%.2f",
                            help=help_text,
                            key=f"num_{col_name}_{nonce}",
                        )

        if categorical_features:
            st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
            st.markdown("##### 🏷️ Categorical & Location Features")
            cat_cols = st.columns(2, gap="medium")
            for idx, col_name in enumerate(categorical_features):
                label = _format_label(col_name)
                options: List[str] = []
                if col_name in encoder_categories and encoder_categories[col_name]:
                    options = encoder_categories[col_name]
                elif cleaned_df is not None and col_name in cleaned_df.columns:
                    options = sorted(cleaned_df[col_name].dropna().astype(str).unique().tolist())

                with cat_cols[idx % 2]:
                    if options:
                        raw_inputs[col_name] = st.selectbox(
                            label=label,
                            options=[SELECT_PLACEHOLDER] + options,
                            index=1,  # Default to first real category while keeping validation
                            help=f"Select a known category for `{col_name}`.",
                            key=f"cat_{col_name}_{nonce}",
                        )
                    else:
                        raw_inputs[col_name] = st.text_input(
                            label=label,
                            value="",
                            help=f"Enter category value for `{col_name}`.",
                            key=f"cat_{col_name}_{nonce}",
                        )

        st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
        btn_col1, btn_col2 = st.columns([3, 1], gap="medium")
        with btn_col1:
            submitted = st.form_submit_button(
                "✨ Predict House Price",
                type="primary",
                use_container_width=True,
            )
        with btn_col2:
            reset_clicked = st.form_submit_button(
                "↺ Reset Form",
                use_container_width=True,
            )

    if reset_clicked:
        st.session_state["predictor_form_nonce"] += 1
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
            render_empty_state(
                title="Please Review Your Inputs",
                description="Some property attributes failed validation before prediction:",
                steps=[err.replace("**", "") for err in errors],
                icon="⚠️",
                is_error=True,
            )
            return

        try:
            # Verify DataFrame alignment & run actual Pipeline.predict() (no refitting)
            _aligned_df = validate_input_features(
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
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                "entered_inputs": {feat: raw_inputs[feat] for feat in input_features},
                "range_warnings": range_warnings,
            }
        except Exception as exc:
            st.session_state["last_prediction_result"] = None
            render_empty_state(
                title="Prediction Error",
                description=f"The saved model could not generate a prediction: {exc}",
                icon="⚠️",
                is_error=True,
            )
            return

    # Attractive Prediction Result Display
    result = st.session_state.get("last_prediction_result")
    if result is not None:
        st.markdown(
            f"""
            <div class="prediction-result-card">
                <div class="prediction-result-label">Estimated Property Price &bull; {html.escape(result['currency'])}</div>
                <p class="prediction-result-value">{result['predicted_price']:,.2f}</p>
                <div class="prediction-result-meta">
                    Target Unit: {html.escape(result['price_unit'])} &bull;
                    Model: {html.escape(result['model_name'])} &bull;
                    Generated: {html.escape(result['timestamp_utc'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if result["range_warnings"]:
            st.warning(
                "**Out-of-Range Input Notice:**\n\n"
                + "\n".join(f"- {w}" for w in result["range_warnings"])
            )

        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

        detail_col, note_col = st.columns([1.35, 1.0], gap="large")
        with detail_col:
            st.markdown("##### 📋 Entered Property Details")
            details_df = pd.DataFrame(
                [
                    {
                        "Feature": _format_label(k),
                        "Column": k,
                        "Entered Value": str(v),
                    }
                    for k, v in result["entered_inputs"].items()
                ]
            )
            st.dataframe(details_df, use_container_width=True, hide_index=True)

        with note_col:
            st.markdown("##### ℹ️ Valuation Disclaimer")
            st.markdown(
                f"""
                <div class="surface-card">
                    <h4>Machine Learning Estimate Only</h4>
                    <p>
                        This price estimate is produced by a Scikit-learn
                        <strong>{html.escape(result['model_name'])}</strong> model trained on
                        historical records in <strong>{html.escape(result['currency'])}</strong>.
                        It is an analytical ML estimate—<strong>not</strong> a guaranteed
                        market valuation, licensed appraisal, or real estate offer.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                st.download_button(
                    label="⬇️ Summary (.txt)",
                    data=_build_text_summary(result),
                    file_name="estatepredict_estimate.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
            with dl_col2:
                st.download_button(
                    label="⬇️ Record (.csv)",
                    data=_build_csv_summary(result),
                    file_name="estatepredict_estimate.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
