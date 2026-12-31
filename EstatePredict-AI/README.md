# 🏠 EstatePredict AI – Smart House Price Prediction System

A modular, production-structured Machine Learning and Real Estate Analytics platform built with **Python**, **Scikit-learn**, **Plotly**, **Matplotlib**, **Joblib**, and **Streamlit**.

EstatePredict AI combines an end-to-end, leak-free **Linear Regression** pipeline with an interactive dark-mode SaaS dashboard for exploring housing records, inspecting dataset analytics, evaluating real test metrics, and estimating property prices.

---

## 1. Project Objective

Build a transparent, reproducible, beginner-friendly house price prediction system that:
- Separates core Machine Learning engineering (`src/`) cleanly from the web user interface (`app.py`, `ui/`).
- Adapts dynamically to whatever real housing CSV dataset is supplied—without hardcoding column names or fabricating data.
- Prevents data and target leakage through strict train-test splitting prior to fitting any preprocessing transformer.
- Reports honest evaluation metrics and currency/market context without ever displaying fake predictions or simulated scores.

---

## 2. Main Features

- **Schema-Agnostic Data Ingestion & Inspection (`src/data_loader.py`):** Automatic CSV discovery, target price column detection, missing/duplicate summaries, and Markdown inspection reports.
- **Reproducible Data Cleaning (`src/data_cleaning.py`):** Drops missing/non-positive target prices (never imputes target prices with arbitrary averages), removes duplicates, normalizes categorical labels, flags impossible values, and preserves genuine luxury properties with non-destructive outlier flagging.
- **Exploratory Data Analysis (`src/eda.py`):** Generates both static Matplotlib (`.png`) and interactive Plotly (`.html`) charts alongside a data-driven Markdown report.
- **Leak-Free Preprocessing & Split (`src/preprocessing.py`):** Enforces an 80/20 non-overlapping `train_test_split` (`random_state=42`) before feature selection or fitting `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for numerics; `SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")` for categories).
- **Integrated Linear Regression Pipeline (`src/model_training.py`):** Bundles preprocessing and `LinearRegression` into a single Scikit-learn `Pipeline`.
- **Comprehensive Evaluation (`src/evaluation.py`):** Computes real held-out test **MAE**, **MSE**, **RMSE**, and **R²** with Actual vs. Predicted and residual diagnostic plots.
- **Safe Model Persistence (`src/prediction.py`):** Serializes the complete fitted pipeline via Joblib + JSON metadata, verifies before/after save consistency (`max_abs_diff <= 1e-9`), and gracefully handles missing or corrupted artifacts.
- **6-Page Dark SaaS Streamlit App (`app.py`, `ui/`):**
  1. **Dashboard Overview** – Live workspace status, real KPIs, and price distribution preview.
  2. **House Price Predictor** – Dynamic schema-driven form, input validation, reset button, live inference without refitting, and downloadable `.txt`/`.csv` summaries.
  3. **Property Explorer** – Search, multi-attribute filtering, sorting, pagination, and filtered CSV export.
  4. **Dataset Analytics** – Interactive Plotly distributions, category comparisons, and correlation heatmaps.
  5. **Model Performance** – Real test metrics, Train vs. Test generalization, diagnostic tabs, and learned coefficients.
  6. **About Project** – Objective, Linear Regression workflow, tech stack, limitations, and development stages.

---

## 3. Technology Stack

| Layer | Technologies |
| --- | --- |
| **Language** | Python 3.10+ (verified on Python 3.13.14) |
| **Data Engineering** | Pandas, NumPy |
| **Machine Learning** | Scikit-learn (`Pipeline`, `ColumnTransformer`, `LinearRegression`), Joblib |
| **Visualization** | Plotly, Matplotlib |
| **Web Application** | Streamlit |
| **Testing** | Python `unittest`, Streamlit `AppTest` |

---

## 4. Project Architecture

```text
EstatePredict-AI/
├── .streamlit/
│   └── config.toml                 # Native dark SaaS theme configuration
├── data/
│   ├── raw/                        # Original, immutable housing CSV datasets
│   └── processed/                  # Cleaned datasets saved by the pipeline
├── models/                         # Saved Joblib Pipeline & JSON metadata
├── outputs/
│   ├── charts/                     # Exported EDA & evaluation charts (.png, .html)
│   └── reports/                    # Markdown inspection, cleaning, EDA, evaluation & QA reports
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # CSV I/O, schema inspection & report generation
│   ├── data_cleaning.py            # Reproducible cleaning & before/after statistics
│   ├── eda.py                      # Statistical analysis & Matplotlib/Plotly visualizations
│   ├── preprocessing.py            # Feature selection, 80/20 split & ColumnTransformer
│   ├── model_training.py           # LinearRegression Pipeline training & serialization
│   ├── evaluation.py               # MAE, MSE, RMSE, R², residual plots & report
│   └── prediction.py               # Safe model loading, consistency checks & inference
├── ui/
│   ├── __init__.py
│   ├── state.py                    # Minimal session state & cached safe loaders
│   ├── layout.py                   # Dark SaaS styling, sidebar, KPI & empty-state components
│   └── pages/
│       ├── dashboard.py            # 1. Dashboard Overview
│       ├── predictor.py            # 2. House Price Predictor
│       ├── explorer.py             # 3. Property Explorer
│       ├── analytics.py            # 4. Dataset Analytics
│       ├── performance.py          # 5. Model Performance
│       └── about.py                # 6. About Project
├── tests/
│   ├── test_model_persistence.py   # Save/load consistency & error-handling unit tests
│   └── test_qa_end_to_end.py       # End-to-end pipeline & Streamlit AppTest QA suite
├── app.py                          # Streamlit application entry point
├── main.py                         # CLI entry point for end-to-end ML pipeline
├── requirements.txt                # Compatible production dependencies
├── README.md                       # Project documentation
└── .gitignore                      # Git exclusion rules
```

---

## 5. Dataset Source & Licensing Information

EstatePredict AI does **not** ship with fabricated housing data. Place a real, publicly licensed housing CSV inside `data/raw/` before training. Recommended public datasets:

- **King County House Sales (`kc_house_data.csv` / OpenML ID `42731`):**
  - **Geographic Market & Currency:** King County, Washington, USA (Seattle metro area, May 2014 – May 2015), priced in **USD ($)**.
  - **License:** **CC0: Public Domain** (via OpenML / Kaggle, derived from King County Department of Assessments public records).
- **Ames Housing Dataset (Dean De Cock, 2011 / OpenML `house_prices`):**
  - **Geographic Market & Currency:** Ames, Iowa, USA (2006 – 2010), priced in **USD ($)**.
  - **License:** Open educational/research benchmark dataset (cite Dean De Cock, *Journal of Statistics Education*, 2011).

> **Market & Currency Integrity:** Always document the dataset's true geographic market and original currency. Never present foreign housing prices as Sri Lankan market prices.

---

## 6. Machine Learning Workflow

1. **Load & Inspect (`src/data_loader.py`):** Verify schema, target column, types, missing values, and duplicates.
2. **Clean (`src/data_cleaning.py`):** Remove duplicates, drop missing/non-positive prices, standardize labels, flag impossible values, and save cleaned data to `data/processed/`.
3. **Analyze (`src/eda.py`):** Compute distributions, correlations, and category comparisons; export charts to `outputs/charts/`.
4. **Split & Preprocess (`src/preprocessing.py`):** Split 80/20 (`random_state=42`, zero overlap) **before** fitting `SimpleImputer`, `StandardScaler`, and `OneHotEncoder(handle_unknown="ignore")`.
5. **Train (`src/model_training.py`):** Fit the integrated `ColumnTransformer` + `LinearRegression` Pipeline strictly on `X_train`.
6. **Evaluate (`src/evaluation.py`):** Measure held-out test MAE, MSE, RMSE, and R²; export diagnostic plots and report.
7. **Persist & Serve (`src/prediction.py`, `app.py`):** Save Pipeline with Joblib + metadata JSON, verify save/load consistency, and serve predictions without refitting.

---

## 7. Linear Regression Explanation

Linear Regression estimates house price as a weighted linear sum of standardized numerical attributes and one-hot encoded categories plus a baseline intercept:

$$\hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_n x_n$$

During training, Ordinary Least Squares (OLS) learns the exact coefficients ($\beta_i$) that minimize squared prediction errors on the training set. It is fast, deterministic, fully interpretable, and provides an ideal baseline for real estate modeling.

---

## 8. Model Evaluation Metrics

All monetary metrics are reported in the dataset's original currency:
- **MAE (Mean Absolute Error):** Average absolute gap between predicted and actual house prices.
- **MSE (Mean Squared Error):** Average of squared prediction errors (penalizes large errors heavily).
- **RMSE (Root Mean Squared Error):** Square root of MSE, returning error to original price units.
- **R² (Coefficient of Determination):** Proportion of price variance explained by the model relative to predicting the mean. **Note:** R² is *not* classification accuracy.

> **Current Status:** Real test metrics are automatically populated in `models/linear_regression_metadata.json` and `outputs/reports/model_evaluation_report.md` when `python main.py` is run on a real dataset in `data/raw/`.

---

## 9. Installation Instructions

```bash
# 1. Clone the repository
git clone <your-repository-url>
cd EstatePredict-AI

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 10. How to Train the Model

1. Place your real housing dataset CSV inside `data/raw/`.
2. Run the end-to-end training and evaluation pipeline:
   ```bash
   python main.py
   ```
3. Verify generated artifacts:
   - Cleaned dataset: `data/processed/cleaned_<dataset>.csv`
   - Fitted pipeline: `models/linear_regression_pipeline.joblib`
   - Model metadata: `models/linear_regression_metadata.json`
   - Charts & reports: `outputs/charts/` and `outputs/reports/`

4. Run automated QA & persistence tests:
   ```bash
   python -m unittest discover -s tests -v
   ```

---

## 11. How to Run the Streamlit Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal (typically `http://localhost:8501`).

---

## 12. Screenshots

> Add real screenshots of your running application here after training on your dataset (e.g., save images inside a `docs/screenshots/` folder and link them below).

- **Dashboard Overview:** `<!-- ![Dashboard Overview](docs/screenshots/dashboard.png) -->`
- **House Price Predictor:** `<!-- ![House Price Predictor](docs/screenshots/predictor.png) -->`
- **Dataset Analytics:** `<!-- ![Dataset Analytics](docs/screenshots/analytics.png) -->`
- **Model Performance:** `<!-- ![Model Performance](docs/screenshots/performance.png) -->`

---

## 13. Known Limitations

- **Market & Currency Scope:** Predictions apply strictly to the geographic region, currency, and time period of the training dataset.
- **Linearity & Extrapolation:** Linear Regression assumes additive linear relationships and can lose accuracy when extrapolating far outside observed training feature ranges.
- **Unobserved Property Factors:** Qualitative features not present in tabular records (e.g., interior renovation quality, street appeal, legal encumbrances, or macro interest-rate shifts) are not modeled.
- **Streamlit Cloud Ephemeral Storage:** Streamlit Community Cloud containers reset local files on reboot; trained model artifacts must be committed or loaded from external storage to serve live predictions in the cloud.

---

## 14. Future Improvements

- Optional model benchmarking (e.g., Ridge/Lasso, Random Forest, Gradient Boosting) compared against the Linear Regression baseline.
- Cross-validation and log-transformed target evaluation for strongly right-skewed price distributions.
- Feature engineering for derived property age, renovation indicators, and spatial/neighborhood aggregations.
- Automated dataset download helper with explicit license & market metadata configuration.

---

## 15. Author

- **Name:** `[Your Name]`
- **Role:** Machine Learning / Data Science Intern
- **GitHub:** `[Your GitHub Profile URL]`
- **LinkedIn:** `[Your LinkedIn Profile URL]`
- **Project:** Week 4 Internship Project – EstatePredict AI
