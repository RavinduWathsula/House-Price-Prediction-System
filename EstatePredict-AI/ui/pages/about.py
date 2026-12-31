"""Page 6: About Project – objectives, Linear Regression workflow, stack, limitations & stages."""

from typing import Any, Dict

import pandas as pd
import streamlit as st

from ui.layout import render_section_header


def render(model_status: Dict[str, Any]) -> None:
    """Render the complete About Project page."""
    render_section_header(
        "About EstatePredict AI",
        "Project objective, Linear Regression ML workflow, technology stack, dataset limitations, and development stages.",
    )

    # 1. Project Objective & Linear Regression Workflow
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown(
            """
            <div class="surface-card">
                <h4>🎯 Project Objective</h4>
                <p>
                    <strong>EstatePredict AI – Smart House Price Prediction System</strong> is a
                    modular Week 4 internship Machine Learning platform built to estimate
                    residential property prices transparently from real housing attributes
                    while providing interactive exploratory analytics and honest model diagnostics.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="surface-card">
                <h4>🧰 Technologies Used</h4>
                <p>
                    <strong>Python:</strong> Core modular software architecture (<code>src/</code> &amp; <code>ui/</code>)<br/>
                    <strong>Pandas &amp; NumPy:</strong> Data loading, cleaning, validation &amp; numerical ops<br/>
                    <strong>Scikit-learn:</strong> <code>ColumnTransformer</code>, <code>SimpleImputer</code>,
                    <code>StandardScaler</code>, <code>OneHotEncoder</code>, <code>Pipeline</code> &amp; <code>LinearRegression</code><br/>
                    <strong>Joblib:</strong> Persisting &amp; safely reloading the complete fitted pipeline<br/>
                    <strong>Plotly &amp; Matplotlib:</strong> Interactive &amp; static EDA and residual diagnostics<br/>
                    <strong>Streamlit:</strong> Responsive dark-mode real estate analytics web application
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="surface-card">
                <h4>⚙️ Linear Regression Workflow</h4>
                <p>
                    1. <strong>Inspect &amp; Clean:</strong> Audit schema, drop missing/non-positive prices,
                    remove duplicates, standardize labels, and flag extreme outliers without blind deletion.<br/>
                    2. <strong>Leak-Free Split:</strong> Split into 80% training / 20% unseen test records
                    (<code>random_state=42</code>) <em>before</em> fitting any transformer.<br/>
                    3. <strong>Integrated Pipeline:</strong> Bundle <code>ColumnTransformer</code>
                    (median imputation + scaling for numerics; mode imputation + one-hot encoding
                    with <code>handle_unknown="ignore"</code> for categories) with <code>LinearRegression</code>.<br/>
                    4. <strong>Evaluate &amp; Persist:</strong> Measure real test MAE, MSE, RMSE, and R²,
                    save the complete pipeline with Joblib, and run inference without ever refitting.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="surface-card">
                <h4>⚠️ Dataset &amp; Model Limitations</h4>
                <p>
                    <strong>Market &amp; Currency Scope:</strong> Predictions strictly reflect the
                    dataset's original geographic market, time period, and currency—foreign
                    housing prices must never be interpreted as Sri Lankan market prices.<br/>
                    <strong>Linearity Assumption:</strong> Linear Regression models additive linear
                    effects and may underfit complex non-linear pricing interactions or extrapolate
                    poorly outside observed training ranges.<br/>
                    <strong>Unobserved Factors:</strong> Qualitative details (renovation finish,
                    street appeal, legal title, or sudden macroeconomic shifts) are not captured
                    unless present in the dataset.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 2. Project Development Stages Table
    st.markdown("#### 🗺️ Project Development Stages")
    stages_df = pd.DataFrame(
        [
            {
                "Stage": "Stage 1 – Architecture",
                "Module(s)": "Project scaffold, main.py, app.py, requirements.txt",
                "Purpose": "Modular separation of ML logic (`src/`) and presentation (`ui/`).",
            },
            {
                "Stage": "Stage 2 – Data Loading & Inspection",
                "Module(s)": "src/data_loader.py",
                "Purpose": "Schema-agnostic CSV loading, target detection, and inspection reporting.",
            },
            {
                "Stage": "Stage 3 – Data Cleaning",
                "Module(s)": "src/data_cleaning.py",
                "Purpose": "Missing values, duplicates, impossible values, non-destructive outlier checks.",
            },
            {
                "Stage": "Stage 4 – Exploratory Data Analysis",
                "Module(s)": "src/eda.py",
                "Purpose": "Price distributions, relationships, correlations, and Matplotlib/Plotly charts.",
            },
            {
                "Stage": "Stage 5 – Preprocessing & Split",
                "Module(s)": "src/preprocessing.py",
                "Purpose": "Leak-free 80/20 split, feature selection, and unfitted ColumnTransformer.",
            },
            {
                "Stage": "Stage 6 – Model Training & Evaluation",
                "Module(s)": "src/model_training.py, src/evaluation.py",
                "Purpose": "Linear Regression Pipeline fitting, MAE/MSE/RMSE/R², and residual diagnostics.",
            },
            {
                "Stage": "Stage 7 – Persistence & Streamlit UI",
                "Module(s)": "src/prediction.py, ui/pages/*",
                "Purpose": "Joblib save/load verification, metadata tracking, and interactive SaaS dashboard.",
            },
        ]
    )
    st.dataframe(stages_df, use_container_width=True, hide_index=True)
