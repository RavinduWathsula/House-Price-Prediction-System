# EstatePredict AI – Smart House Price Prediction System

A modular, maintainable Machine Learning project for predicting residential property prices, built as a Week 4 internship project.

## Technology Stack

- **Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, Joblib
- **Visualization:** Plotly, Matplotlib
- **Web Interface:** Streamlit

## Project Structure

```text
EstatePredict-AI/
├── data/
│   ├── raw/                 # Original, immutable datasets
│   └── processed/           # Cleaned and feature-engineered datasets
├── models/                  # Serialized trained ML models (.joblib)
├── outputs/
│   ├── charts/              # Saved EDA and evaluation visualizations
│   └── reports/             # Model evaluation metrics and summaries
├── src/
│   ├── __init__.py          # Package initialization
│   ├── data_loader.py       # CSV loading and saving with error handling
│   ├── data_cleaning.py     # Missing values, duplicates, and data cleaning
│   ├── eda.py               # Descriptive statistics and visual analysis
│   ├── preprocessing.py     # Splitting, scaling, and encoding pipelines
│   ├── model_training.py    # Model training and Joblib persistence
│   ├── evaluation.py        # Regression metrics and report generation
│   └── prediction.py        # Input validation and inference logic
├── app.py                   # Streamlit web UI (decoupled from ML logic)
├── main.py                  # CLI entry point for the ML pipeline
├── requirements.txt         # Python dependencies
├── README.md                # Project documentation
└── .gitignore               # Git ignore rules
```

## Setup

1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

- **Run the ML pipeline:**
  ```bash
  python main.py
  ```
- **Run model persistence unit tests:**
  ```bash
  python -m unittest discover -s tests -v
  ```
- **Launch the Streamlit UI:**
  ```bash
  streamlit run app.py
  ```

## Model Persistence & Inference

EstatePredict AI persists the **entire fitted Scikit-learn `Pipeline`** (both the `ColumnTransformer` preprocessor and the `LinearRegression` model) as a single artifact so new property inputs always undergo the exact same transformations learned during training—without ever refitting the model during user predictions:

- **Serialized Pipeline:** `models/linear_regression_pipeline.joblib` (saved with `joblib.dump`, loaded safely via `src.prediction.load_trained_pipeline()`).
- **Model Metadata Sidecar:** `models/linear_regression_metadata.json` storing `model_name`, `training_date`, `dataset_info`, `feature_names` (`input_features`, `numeric_features`, `categorical_features`), `evaluation_metrics` (train & test MAE, MSE, RMSE, R²), `currency`, and `target_price_unit`.
- **Graceful Error Handling:** `load_trained_pipeline()` and `load_model_metadata()` check file existence, file size, deserialization integrity, and fitted estimator attributes, raising `ModelNotFoundError` for missing files and `CorruptedModelError` for empty, truncated, or corrupted artifacts.
- **Save/Load Consistency Verification:** `verify_model_persistence()` compares predictions made before saving against predictions made after reloading with `np.allclose(..., rtol=1e-9, atol=1e-9)`, and `tests/test_model_persistence.py` verifies save/load consistency, unseen category handling, and missing/corrupted artifact handling.
