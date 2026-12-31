"""Unit tests verifying model persistence, error handling, and prediction consistency.

Uses isolated temporary directories (`tempfile.TemporaryDirectory`) so no test
artifacts are written into the project's `models/` folder.
"""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.model_training import save_model, save_training_metadata, train_model
from src.prediction import (
    CorruptedModelError,
    ModelNotFoundError,
    load_model_metadata,
    load_prediction_bundle,
    load_trained_pipeline,
    predict_house_price,
    verify_model_persistence,
)
from src.preprocessing import build_preprocessing_pipeline


class TestModelPersistence(unittest.TestCase):
    """Verify saving, loading, metadata integrity, and prediction consistency."""

    def setUp(self) -> None:
        # Small deterministic in-memory unit-test fixture (never saved as a dataset)
        self.X_train = pd.DataFrame(
            {
                "living_area": [1200.0, 1500.0, 1800.0, 2200.0, 2600.0, 3000.0],
                "bedrooms": [2, 3, 3, 4, 4, 5],
                "location": ["North", "North", "East", "East", "West", "West"],
            }
        )
        self.y_train = pd.Series([220000.0, 275000.0, 320000.0, 410000.0, 485000.0, 560000.0])
        self.X_test = pd.DataFrame(
            {
                "living_area": [1400.0, 2400.0],
                "bedrooms": [3, 4],
                "location": ["North", "South"],  # 'South' tests handle_unknown='ignore'
            }
        )
        self.y_test = pd.Series([255000.0, 445000.0])

        self.preprocessor = build_preprocessing_pipeline(
            numeric_features=["living_area", "bedrooms"],
            categorical_features=["location"],
        )
        self.pipeline, self.training_info = train_model(
            X_train=self.X_train,
            y_train=self.y_train,
            preprocessor=self.preprocessor,
            X_test=self.X_test,
            y_test=self.y_test,
            feature_selection={
                "numeric_features": ["living_area", "bedrooms"],
                "categorical_features": ["location"],
            },
            split_info={"test_size": 0.2, "random_state": 42},
            target_column="price",
        )

    def test_save_load_and_prediction_consistency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = Path(tmp_dir) / "linear_regression_pipeline.joblib"
            meta_path = Path(tmp_dir) / "linear_regression_metadata.json"

            save_model(self.pipeline, model_path)
            save_training_metadata(self.training_info, meta_path)

            # Verify batch prediction consistency before saving vs. after loading
            check = verify_model_persistence(self.pipeline, self.X_test, model_path)
            self.assertTrue(check["consistent"])
            self.assertLessEqual(check["max_abs_diff"], 1e-9)

            # Verify single-property inference without refitting (including unseen category)
            reloaded_pipeline, metadata = load_prediction_bundle(model_path, meta_path)
            sample_input = {"living_area": 2400.0, "bedrooms": 4, "location": "South"}
            expected_feats = metadata["feature_names"]["input_features"]

            pred_before = float(self.pipeline.predict(pd.DataFrame([sample_input]))[0])
            pred_after = predict_house_price(
                reloaded_pipeline,
                sample_input,
                expected_features=expected_feats,
                numeric_features=metadata["feature_names"]["numeric_features"],
                categorical_features=metadata["feature_names"]["categorical_features"],
            )
            self.assertTrue(np.isclose(pred_before, pred_after, rtol=1e-9, atol=1e-9))

            # Verify required metadata keys are preserved
            for key in (
                "model_name",
                "training_date",
                "dataset_info",
                "feature_names",
                "evaluation_metrics",
                "currency",
                "target_price_unit",
            ):
                self.assertIn(key, metadata)

    def test_missing_model_file_raises_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing_path = Path(tmp_dir) / "nonexistent_model.joblib"
            with self.assertRaises(ModelNotFoundError):
                load_trained_pipeline(missing_path)

    def test_corrupted_model_file_raises_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            corrupted_path = Path(tmp_dir) / "corrupted_model.joblib"
            corrupted_path.write_bytes(b"not a valid joblib pickle payload")
            with self.assertRaises(CorruptedModelError):
                load_trained_pipeline(corrupted_path)

            empty_path = Path(tmp_dir) / "empty_model.joblib"
            empty_path.write_bytes(b"")
            with self.assertRaises(CorruptedModelError):
                load_trained_pipeline(empty_path)

    def test_corrupted_metadata_file_raises_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            bad_meta = Path(tmp_dir) / "bad_meta.json"
            bad_meta.write_text("{invalid json", encoding="utf-8")
            with self.assertRaises(CorruptedModelError):
                load_model_metadata(bad_meta)


if __name__ == "__main__":
    unittest.main()
