"""Page 2: House Price Predictor – dynamic form wired to saved Pipeline inference."""

from typing import Any, Dict

import pandas as pd
import streamlit as st

from src.prediction import predict_house_price
from ui.layout import (
    render_empty_state,
    render_model_unavailable_notice,
    render_section_header,
)
from ui.state import load_cleaned_dataset


def _format_label(column_name: str) -> str:
    """Convert raw snake_case column names into readable UI labels."""
    return column_name.replace("_", " ").strip().title()


def render(model_status: Dict[str, Any]) -> None:
    """Render the House Price Predictor page with strict no-fake-prediction policy."""
    render_section_header(
        "House Price Predictor",
        "Enter property attributes to generate a real-time estimate using the saved preprocessing and Linear Regression pipeline.",
    )

    if not model_status["available"]:
        render_model_unavailable_notice(model_status)
        return

    pipeline = model_status["pipeline"]
    meta = model_status["metadata"] or {}
    feature_names = meta.get("feature_names", {})
    input_features = feature_names.get("input_features", [])
    numeric_features = feature_names.get("numeric_features", [])
    categorical_features = feature_names.get("categorical_features", [])
    currency = meta.get("currency", "Dataset Currency")
    price_unit = meta.get("target_price_unit", "Original dataset price units")

    if not input_features:
        render_empty_state(
            title="Model Feature Metadata Missing",
            description="The saved metadata does not list expected input features. Re-run `python main.py`.",
            icon="⚠️",
            is_error=True,
        )
        return

    cleaned_df, _path, _err = load_cleaned_dataset()

    st.markdown(
        f"""
        <div class="surface-card">
            <h4>Inference Pipeline Active</h4>
            <p>
                Predictions run directly through the saved <strong>{meta.get('model_name', 'LinearRegression')}</strong>
                pipeline without refitting. All estimates are reported in <strong>{currency}</strong>
                ({price_unit}).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    user_inputs: Dict[str, Any] = {}
    with st.form("house_price_prediction_form", clear_on_submit=False):
        st.markdown("##### Property Attributes")
        left_col, right_col = st.columns(2, gap="medium")

        for idx, col_name in enumerate(input_features):
            target_col = left_col if idx % 2 == 0 else right_col
            label = _format_label(col_name)

            with target_col:
                if col_name in categorical_features:
                    options = []
                    if cleaned_df is not None and col_name in cleaned_df.columns:
                        options = sorted(cleaned_df[col_name].dropna().astype(str).unique().tolist())

                    if options:
                        user_inputs[col_name] = st.selectbox(
                            label,
                            options=options,
                            help=f"Observed categories from dataset column `{col_name}`.",
                        )
                    else:
                        user_inputs[col_name] = st.text_input(
                            label,
                            value="",
                            help=f"Enter category value for `{col_name}`.",
                        )
                else:
                    default_val = 0.0
                    help_text = f"Numerical input for `{col_name}`."
                    if cleaned_df is not None and col_name in cleaned_df.columns:
                        series = pd.to_numeric(cleaned_df[col_name], errors="coerce").dropna()
                        if not series.empty:
                            default_val = float(series.median())
                            help_text = (
                                f"Dataset range for `{col_name}`: "
                                f"{float(series.min()):,.2f} to {float(series.max()):,.2f} "
                                f"(median: {default_val:,.2f})."
                            )

                    user_inputs[col_name] = st.number_input(
                        label,
                        value=default_val,
                        help=help_text,
                    )

        submitted = st.form_submit_button(
            "✨ Estimate Property Price",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        try:
            predicted_price = predict_house_price(
                model=pipeline,
                input_data=user_inputs,
                expected_features=input_features,
                numeric_features=numeric_features,
                categorical_features=categorical_features,
            )
            st.markdown(
                f"""
                <div class="prediction-result-card">
                    <div class="prediction-result-label">Estimated Property Price ({currency})</div>
                    <p class="prediction-result-value">{predicted_price:,.2f}</p>
                    <div class="prediction-result-meta">
                        Unit: {price_unit} &bull; Model: {meta.get('model_name', 'LinearRegression')}
                        &bull; Transformed via saved ColumnTransformer (no refitting)
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        except Exception as exc:
            render_empty_state(
                title="Prediction Failed",
                description=f"Could not compute property estimate: {exc}",
                icon="⚠️",
                is_error=True,
            )
