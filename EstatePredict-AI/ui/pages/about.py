"""Page 6: About Project – architecture, tech stack, and engineering standards."""

from typing import Any, Dict
import streamlit as st

from ui.layout import render_section_header


def render(model_status: Dict[str, Any]) -> None:
    """Render the About Project page with cohesive dark SaaS cards."""
    render_section_header(
        "About EstatePredict AI",
        "Architecture, machine learning design principles, and data integrity standards.",
    )

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown(
            """
            <div class="surface-card">
                <h4>🏗️ Modular Architecture</h4>
                <p>
                    EstatePredict AI cleanly separates Machine Learning pipelines
                    (<code>src/</code>) from the Streamlit presentation layer
                    (<code>app.py</code> and <code>ui/</code>). Each stage—data loading,
                    cleaning, EDA, preprocessing, Linear Regression training, evaluation,
                    and Joblib inference—lives in its own testable module.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="surface-card">
                <h4>🔒 Zero Data Leakage</h4>
                <p>
                    Train-test splitting (80/20 with fixed <code>random_state=42</code>)
                    always runs before feature statistics, imputation, scaling, or
                    one-hot encoding. The complete <code>ColumnTransformer</code> +
                    <code>LinearRegression</code> pipeline is serialized together via
                    Joblib and never refitted during user predictions.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="surface-card">
                <h4>🧰 Technology Stack</h4>
                <p>
                    <strong>Core Language:</strong> Python<br/>
                    <strong>Data Engineering:</strong> Pandas, NumPy<br/>
                    <strong>Machine Learning:</strong> Scikit-learn, Joblib<br/>
                    <strong>Visual Analytics:</strong> Plotly, Matplotlib<br/>
                    <strong>Web Platform:</strong> Streamlit
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="surface-card">
                <h4>🌍 Honest Metrics &amp; Market Integrity</h4>
                <p>
                    EstatePredict AI never generates simulated predictions, fake KPIs,
                    or placeholder model scores. All monetary values and error metrics
                    strictly reflect the dataset's original geographic market and
                    currency—foreign housing prices are never mislabeled as local
                    Sri Lankan market prices.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
