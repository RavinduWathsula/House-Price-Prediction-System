# 🏠 EstatePredict AI – Smart House Price Prediction System

A modular, end-to-end Machine Learning and Real Estate Analytics platform built with **Python**, **Pandas**, **NumPy**, **Scikit-learn**, **Joblib**, **Plotly**, **Matplotlib**, and **Streamlit**.

EstatePredict AI pairs a leak-free **Scikit-learn Linear Regression** pipeline with a modern dark-mode SaaS web application for predicting residential property prices, browsing listings, exploring dataset analytics, and inspecting real model evaluation diagnostics.

---

## 1. Project Objective

Build a clean, maintainable, beginner-friendly house price prediction system that:
- Separates core Machine Learning engineering (`src/`) cleanly from the Streamlit presentation layer (`app.py`, `ui/`).
- Adapts dynamically to the actual dataset schema without hardcoding column assumptions.
- Prevents data and target leakage by splitting into train/test sets **before** fitting any preprocessing transformer.
- Reports honest regression metrics and clearly discloses the dataset's original geographic market and currency.

---

## 2. Main Features

### Machine Learning Pipeline (`main.py` + `src/`)
- **Data Loading & Inspection (`src/data_loader.py`):** Automatic CSV discovery, target price detection, schema/missing/duplicate audits, and Markdown inspection reports.
- **Reproducible Data Cleaning (`src/data_cleaning.py`):** Preserves raw data untouched, drops missing/non-positive target prices (never imputes target prices), removes duplicates, standardizes labels, flags impossible values, and preserves genuine luxury homes with non-destructive outlier flagging.
- **Exploratory Data Analysis (`src/eda.py`):** Exports both static Matplotlib (`.png`) and interactive Plotly (`.html`) charts plus a Markdown EDA report.
- **Leak-Free Preprocessing & Split (`src/preprocessing.py`):** Enforces a reproducible 80/20 non-overlapping `train_test_split` (`random_state=42`) before fitting `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for numerics; `SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")` for categories).
- **Linear Regression Training (`src/model_training.py`):** Bundles `ColumnTransformer` and `LinearRegression` inside a single Scikit-learn `Pipeline`.
- **Model Evaluation (`src/evaluation.py`):** Computes held-out test **MAE**, **MSE**, **RMSE**, and **R²** with Actual vs. Predicted and residual diagnostic plots.
- **Safe Persistence & Inference (`src/prediction.py`):** Saves the complete fitted pipeline with Joblib + JSON metadata, verifies save/load prediction consistency (`max_abs_diff = 0.0`), and handles missing or corrupted artifacts gracefully without refitting during user predictions.

### Interactive Dark SaaS Dashboard (`app.py` + `ui/`)
1. **📊 Dashboard Overview:** Executive KPIs, zoomed 99th-percentile market price distribution, price quartile donut chart, interactive geospatial coordinate heatmap, active Model DNA, and top learned price drivers.
2. **🏷️ House Price Predictor:** Split-screen AI Property Valuation Studio with categorized input tabs, smart toggles/sliders/selectboxes, real dataset presets (Q1/Q2/Q3), validation, reset button, Market Position Gauge, ML estimate disclaimer, and `.txt`/`.csv` summary downloads.
3. **🏡 Property Explorer:** Luxury listing card grid (with tier badges & build-quality bars), interactive geospatial map, formatted data table, quick search, multi-attribute filters, pagination, and filtered CSV export.
4. **📈 Dataset Analytics:** Dataset schema summary, interactive price histogram & box plot, category price comparisons, living area scatter plot, and correlation heatmap.
5. **🎯 Model Performance:** Real held-out test MAE, MSE, RMSE, and R², Train vs. Test generalization table, diagnostic plot tabs, learned coefficients, and plain-language metric explanations.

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
│   ├── raw/                        # Original, immutable datasets (e.g., kc_house_data.csv)
│   └── processed/                  # Cleaned datasets saved by the pipeline
├── models/                         # Saved Joblib Pipeline & JSON metadata
├── outputs/
│   ├── charts/                     # Exported EDA & evaluation charts (.png, .html)
│   └── reports/                    # Inspection, cleaning, EDA, evaluation & QA reports
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # CSV I/O, schema inspection & report generation
│   ├── data_cleaning.py            # Reproducible cleaning & before/after statistics
│   ├── eda.py                      # Statistical analysis & Matplotlib/Plotly charts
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
│       └── performance.py          # 5. Model Performance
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

## 5. Dataset Source & Licensing

- **Dataset:** King County House Sales (`kc_house_data.csv`, OpenML ID `42731`)
- **Size:** `21,613` residential sales × `22` columns (`0` missing values, `0` duplicates)
- **Geographic Market:** King County, Washington, USA (Seattle metro area, May 2014 – May 2015)
- **Original Currency:** **US Dollars (USD / `$`)**
- **License:** **CC0: Public Domain** (derived from King County Department of Assessments public records)

> **Market Note:** All prices and error metrics reflect King County, Washington (USA) in **USD ($)**. They must not be interpreted as Sri Lankan housing market prices.

---

## 6. Machine Learning Workflow & Linear Regression

Linear Regression predicts house price as a weighted linear combination of standardized numerical attributes and one-hot encoded categories plus an intercept:

$$\hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_n x_n$$

1. **Inspect & Clean:** Verify schema, preserve raw data, and save cleaned output to `data/processed/`.
2. **Split (80/20):** `17,290` training homes / `4,323` unseen test homes (`random_state=42`, `0` overlapping records).
3. **Preprocess & Train:** Fit `ColumnTransformer` (`17` numerical + `zipcode` encoded across 70 categorical levels) + `LinearRegression` strictly on `X_train` (`0.11s` fit time).
4. **Evaluate & Persist:** Score on the 4,323 held-out test records, save `models/linear_regression_pipeline.joblib` + `models/linear_regression_metadata.json`, and verify `max_abs_diff = 0.0` before vs. after reload.

---

## 7. Actual Model Evaluation Results (Held-Out Test Set)

Evaluated on **4,323 unseen King County homes** in **USD ($)**:

| Metric | Test Set Value | Unit | Meaning |
| --- | ---: | --- | --- |
| **MAE** | **98,749.45** | USD ($) | Average absolute gap between predicted and actual price |
| **MSE** | **29,210,912,211.31** | (USD ($))² | Average squared prediction error (heavily penalizes large errors) |
| **RMSE** | **170,912.00** | USD ($) | Square root of MSE in original USD price units |
| **R²** | **0.8068** | Unitless | Proportion of price variance explained *(not classification accuracy)* |

---

## 8. Installation & Usage

### Install Dependencies
```bash
git clone <your-repository-url>
cd EstatePredict-AI

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Train & Evaluate the Model
Place your housing CSV inside `data/raw/` (e.g., `kc_house_data.csv`), then run:
```bash
python main.py
```

### Run Automated QA & Persistence Tests
```bash
python -m unittest discover -s tests -v
```

### Launch the Streamlit Application
```bash
python -m streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## 9. Known Limitations & Future Improvements

### Known Limitations
- **Market & Time Scope:** Trained on 2014–2015 King County, WA (USA) USD sales—estimates do not generalize directly to other countries, currencies, or post-2015 market inflation.
- **Linearity & Extrapolation:** Linear Regression assumes additive linear relationships and can lose accuracy when extrapolating outside observed training ranges.
- **Unobserved Factors:** Interior renovation finish, micro-location appeal, and macroeconomic interest-rate shifts are not captured unless present in tabular features.

### Future Improvements
- Optional benchmark comparisons (Ridge/Lasso, Random Forest, Gradient Boosting) alongside the Linear Regression baseline.
- Log-target transformation experiments for strongly right-skewed luxury home prices.
- Cross-validation and spatial neighborhood feature engineering.

---

## 10. Author

- **Name:** `[Your Name]`
- **Role:** Machine Learning / Data Science Intern
- **GitHub:** `[Your GitHub Profile URL]`
- **LinkedIn:** `[Your LinkedIn Profile URL]`
- **Project:** Week 4 Internship Project – EstatePredict AI
