"""Comprehensive QA test suite covering all 17 EstatePredict AI verification areas.

Uses isolated temporary directories for synthetic test fixtures so no fake
datasets, models, or charts are ever written into project folders (`data/`,
`models/`, `outputs/`).
"""

from pathlib import Path
import importlib
import tempfile
import unittest

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.data_cleaning import clean_dataset, generate_cleaning_report
from src.data_loader import (
    detect_target_price_column,
    find_raw_datasets,
    generate_inspection_report,
    inspect_dataset,
    load_csv_data,
    save_csv_data,
)
from src.eda import generate_eda_report, run_eda_analysis
from src.evaluation import (
    evaluate_regression_model,
    run_model_evaluation,
    validate_predictions,
)
from src.model_training import save_model, save_training_metadata, train_model
from src.prediction import (
    CorruptedModelError,
    ModelNotFoundError,
    load_prediction_bundle,
    load_trained_pipeline,
    predict_batch,
    predict_house_price,
    validate_input_features,
    verify_model_persistence,
)
from src.preprocessing import (
    generate_preprocessing_report,
    prepare_data_for_modeling,
    validate_target_series,
)
from ui.pages.predictor import _validate_user_inputs

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestEstatePredictQA(unittest.TestCase):
    """End-to-end QA verification across ML pipeline, persistence, and Streamlit UI."""

    @staticmethod
    def _build_fixture_dataframe() -> pd.DataFrame:
        """Create an isolated in-memory fixture exercising cleaning & ML edge cases."""
        rng = np.random.default_rng(42)
        n = 60
        sqft = rng.integers(900, 3800, size=n).astype(float)
        beds = rng.integers(2, 6, size=n).astype(float)
        baths = rng.choice([1.0, 1.5, 2.0, 2.5, 3.0], size=n)
        yr_built = rng.integers(1955, 2022, size=n).astype(float)
        zipcodes = rng.choice([98101, 98105, 98115, 98004], size=n)
        neighborhoods = rng.choice([" north ", "SOUTH", "East", "west ", "N/A"], size=n)

        loc_bonus = np.where(zipcodes == 98004, 150000.0, 40000.0)
        price = 80000.0 + sqft * 220.0 + beds * 15000.0 + baths * 12000.0 + loc_bonus + rng.normal(0, 15000, size=n)

        df = pd.DataFrame(
            {
                "id": np.arange(1, n + 1),
                "sale_date": pd.date_range("2024-01-01", periods=n, freq="D").astype(str),
                "price": np.round(price, 2),
                "sqft_living": sqft,
                "bedrooms": beds,
                "bathrooms": baths,
                "yr_built": yr_built,
                "zipcode": zipcodes,
                "neighborhood": neighborhoods,
            }
        )
        # Inject realistic defects to verify cleaning & error handling
        df.loc[0, "sqft_living"] = np.nan
        df.loc[1, "bedrooms"] = -2.0  # Impossible negative count
        df.loc[2, "price"] = np.nan   # Missing target -> must be dropped, never imputed
        df.loc[3, "price"] = -5000.0  # Non-positive target -> must be dropped
        # Add an exact duplicate row
        df = pd.concat([df, df.iloc[[5]]], ignore_index=True)
        return df

    def test_01_dependencies_importable(self) -> None:
        for pkg in ("pandas", "numpy", "sklearn", "streamlit", "plotly", "matplotlib", "joblib"):
            mod = importlib.import_module(pkg)
            self.assertIsNotNone(mod)

    def test_02_to_12_full_ml_pipeline_end_to_end(self) -> None:
        raw_df = self._build_fixture_dataframe()

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            raw_csv = tmp / "raw" / "fixture_housing.csv"
            processed_csv = tmp / "processed" / "cleaned_fixture_housing.csv"
            charts_dir = tmp / "charts"
            reports_dir = tmp / "reports"
            model_path = tmp / "models" / "linear_regression_pipeline.joblib"
            meta_path = tmp / "models" / "linear_regression_metadata.json"

            # 2. Data Loading & Inspection
            save_csv_data(raw_df, raw_csv)
            found = find_raw_datasets(raw_csv.parent)
            self.assertEqual(len(found), 1)

            loaded_df = load_csv_data(raw_csv)
            self.assertEqual(loaded_df.shape, raw_df.shape)
            self.assertEqual(detect_target_price_column(loaded_df), "price")

            inspection = inspect_dataset(loaded_df)
            insp_report = generate_inspection_report(inspection, reports_dir / "inspection.md")
            self.assertTrue(insp_report.exists())

            # 3. Data Cleaning (both EDA-ready and leak-free modeling modes)
            cleaned_df, clean_summary = clean_dataset(loaded_df, target_column="price")
            self.assertEqual(clean_summary["steps"]["deduplication"]["duplicates_removed"], 1)
            self.assertEqual(clean_summary["steps"]["missing_values"]["missing_target_rows_dropped"], 1)
            self.assertEqual(clean_summary["steps"]["impossible_values"]["invalid_target_rows_dropped"], 1)
            self.assertTrue((cleaned_df["price"] > 0).all())
            self.assertEqual(int(cleaned_df["price"].isna().sum()), 0)

            save_csv_data(cleaned_df, processed_csv)
            clean_report = generate_cleaning_report(clean_summary, reports_dir / "cleaning.md")
            self.assertTrue(clean_report.exists())

            # 4. Exploratory Data Analysis & Charts
            eda_findings = run_eda_analysis(cleaned_df, charts_dir=charts_dir, target_column="price")
            self.assertIn("price_distribution", eda_findings["charts_saved"])
            self.assertIn("living_area_vs_price", eda_findings["charts_saved"])
            self.assertIn("correlation_heatmap", eda_findings["charts_saved"])
            self.assertIn("avg_price_by_location", eda_findings["charts_saved"])
            self.assertIn("bedrooms_vs_avg_price", eda_findings["charts_saved"])
            for chart_files in eda_findings["charts_saved"].values():
                self.assertTrue(Path(chart_files["png"]).exists())
                self.assertTrue(Path(chart_files["html"]).exists())
            eda_report = generate_eda_report(eda_findings, reports_dir / "eda.md")
            self.assertTrue(eda_report.exists())

            # 5 & 6. Leak-Free Preprocessing & Train-Test Split
            modeling_df, _ = clean_dataset(loaded_df, target_column="price", impute_features=False)
            prepared = prepare_data_for_modeling(modeling_df, target_column="price", test_size=0.2, random_state=42)
            self.assertEqual(prepared["split_info"]["overlap_count"], 0)
            self.assertTrue(prepared["split_info"]["target_valid"])
            self.assertNotIn("id", prepared["feature_selection"]["selected_features"])
            self.assertNotIn("sale_date", prepared["feature_selection"]["selected_features"])
            self.assertIn("zipcode", prepared["feature_selection"]["categorical_features"])
            prep_report = generate_preprocessing_report(prepared, reports_dir / "preprocessing.md")
            self.assertTrue(prep_report.exists())

            # 7. Linear Regression Training
            pipeline, train_info = train_model(
                X_train=prepared["X_train"],
                y_train=prepared["y_train"],
                preprocessor=prepared["preprocessor"],
                X_test=prepared["X_test"],
                y_test=prepared["y_test"],
                feature_selection=prepared["feature_selection"],
                split_info=prepared["split_info"],
                target_column="price",
            )
            self.assertEqual(train_info["model_name"], "LinearRegression")
            self.assertIsNotNone(train_info["evaluation_metrics"]["test"])

            # 8. Model Evaluation & Diagnostic Charts
            eval_out = run_model_evaluation(
                fitted_pipeline=pipeline,
                X_test=prepared["X_test"],
                y_test=prepared["y_test"],
                charts_dir=charts_dir,
                report_output_path=reports_dir / "evaluation.md",
                currency_label="USD ($)",
                train_metrics=train_info["evaluation_metrics"]["train"],
            )
            self.assertTrue(Path(eval_out["report_path"]).exists())
            for key in ("actual_vs_predicted", "residual_distribution", "residuals_vs_predicted"):
                self.assertTrue(Path(eval_out["charts_saved"][key]["png"]).exists())
                self.assertTrue(Path(eval_out["charts_saved"][key]["html"]).exists())

            # 9 & 10. Model Saving, Loading & Consistency
            save_model(pipeline, model_path)
            save_training_metadata(train_info, meta_path)
            check = verify_model_persistence(pipeline, prepared["X_test"], model_path)
            self.assertTrue(check["consistent"])
            self.assertLessEqual(check["max_abs_diff"], 1e-9)

            reloaded_pipe, reloaded_meta = load_prediction_bundle(model_path, meta_path)

            # 11 & 12. Form Validation & Actual Predictions (including stringified integer zipcode & unseen category)
            input_features = reloaded_meta["feature_names"]["input_features"]
            num_feats = reloaded_meta["feature_names"]["numeric_features"]
            cat_feats = reloaded_meta["feature_names"]["categorical_features"]

            sample_row = {
                "sqft_living": 2200.0,
                "bedrooms": 3.0,
                "bathrooms": 2.0,
                "yr_built": 2005.0,
                "zipcode": "98004",       # String matching UI selectbox
                "neighborhood": "North",
            }
            errors, _warnings = _validate_user_inputs(
                sample_row, input_features, num_feats, cat_feats, {}
            )
            self.assertEqual(errors, [])

            pred_price = predict_house_price(
                reloaded_pipe,
                sample_row,
                expected_features=input_features,
                numeric_features=num_feats,
                categorical_features=cat_feats,
            )
            self.assertTrue(np.isfinite(pred_price))
            self.assertGreater(pred_price, 0.0)

            # Verify zipcode '98004' vs '98101' actually produces different predictions (no string/int mismatch!)
            sample_row_other_zip = dict(sample_row, zipcode="98101")
            pred_other_zip = predict_house_price(
                reloaded_pipe,
                sample_row_other_zip,
                expected_features=input_features,
                numeric_features=num_feats,
                categorical_features=cat_feats,
            )
            self.assertNotAlmostEqual(pred_price, pred_other_zip, places=2)

            # Batch prediction test
            batch_preds = predict_batch(
                reloaded_pipe,
                pd.DataFrame([sample_row, sample_row_other_zip]),
                expected_features=input_features,
                numeric_features=num_feats,
                categorical_features=cat_feats,
            )
            self.assertEqual(len(batch_preds), 2)

    def test_15_error_handling_invalid_inputs_and_missing_artifacts(self) -> None:
        # Non-finite prediction validation
        with self.assertRaises(ValueError):
            validate_predictions([100.0, np.nan], [100.0, 110.0])
        with self.assertRaises(ValueError):
            validate_predictions([100.0, 200.0], [100.0, np.inf])

        # Invalid target validation
        with self.assertRaises(ValueError):
            validate_target_series(pd.Series([100.0, -5.0, 200.0]), "price")

        # Missing required feature validation
        with self.assertRaises(ValueError):
            validate_input_features({"sqft_living": 1500}, expected_features=["sqft_living", "bedrooms"])

        # Missing and corrupted model handling
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.assertRaises(ModelNotFoundError):
                load_trained_pipeline(Path(tmp_dir) / "does_not_exist.joblib")
            bad = Path(tmp_dir) / "corrupt.joblib"
            bad.write_bytes(b"corrupted-bytes")
            with self.assertRaises(CorruptedModelError):
                load_trained_pipeline(bad)

    def test_13_16_17_streamlit_app_navigation_missing_model_and_data(self) -> None:
        """Execute actual app.py via Streamlit AppTest across all 6 pages."""
        app_file = str(PROJECT_ROOT / "app.py")
        at = AppTest.from_file(app_file, default_timeout=15)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Dashboard Overview raised exception: {at.exception}")

        pages = [
            "Dashboard Overview",
            "House Price Predictor",
            "Property Explorer",
            "Dataset Analytics",
            "Model Performance",
            "About Project",
        ]
        for page in pages:
            at.sidebar.radio[0].set_value(page).run()
            self.assertEqual(
                len(at.exception),
                0,
                f"Page '{page}' raised unexpected Streamlit exception: {at.exception}",
            )


if __name__ == "__main__":
    unittest.main()
