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
- **Launch the Streamlit UI:**
  ```bash
  streamlit run app.py
  ```

> **Note:** This repository currently contains the initialized modular project structure. Core ML stages will be implemented incrementally without generating placeholder or fake predictions.
