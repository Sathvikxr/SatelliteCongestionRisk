"""Stage 4 XGBoost split, leakage, mapping, and determinism checks."""

from __future__ import annotations

import json
import pickle
import unittest

import joblib
import numpy as np
import pandas as pd

from src.config import (
    ELIGIBILITY_CUTOFF_DAYS,
    EVENT_ID_COLUMN,
    FINAL_RISK_COLUMN,
    HIGH_RISK_COLUMN,
    PROCESSED_DATA_DIR,
    TIME_TO_TCA_COLUMN,
    TRAIN_DATA_PATH,
)
from src.train_random_forest import build_event_feature_table
from src.train_xgboost import (
    XGBOOST_MODEL_PATH,
    create_xgb_classifier,
)


class XGBoostDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.training = pd.read_csv(PROCESSED_DATA_DIR / "train_events.csv")
        cls.validation = pd.read_csv(PROCESSED_DATA_DIR / "validation_events.csv")
        cls.feature_columns = json.loads(
            (PROCESSED_DATA_DIR / "feature_columns.json").read_text(encoding="utf-8")
        )
        with (PROCESSED_DATA_DIR / "train_sequences.pkl").open("rb") as file:
            cls.train_sequences = pickle.load(file)
        with (PROCESSED_DATA_DIR / "validation_sequences.pkl").open("rb") as file:
            cls.validation_sequences = pickle.load(file)

    def test_existing_event_split_is_reused_and_disjoint(self) -> None:
        self.assertTrue(
            set(self.training[EVENT_ID_COLUMN]).isdisjoint(
                self.validation[EVENT_ID_COLUMN]
            )
        )
        self.assertEqual(set(self.training[EVENT_ID_COLUMN]), set(self.train_sequences))
        self.assertEqual(
            set(self.validation[EVENT_ID_COLUMN]), set(self.validation_sequences)
        )

    def test_feature_schema_matches_random_forest_engineering(self) -> None:
        features = build_event_feature_table(
            self.train_sequences, self.feature_columns
        )
        self.assertEqual(len(features), len(self.training))
        self.assertEqual(features[EVENT_ID_COLUMN].nunique(), len(features))
        rf_importances = pd.read_csv(
            PROCESSED_DATA_DIR.parent.parent
            / "results"
            / "metrics"
            / "random_forest_feature_importances.csv"
        )
        fitted_rf = joblib.load(
            PROCESSED_DATA_DIR.parent.parent
            / "models"
            / "random_forest_pipeline.joblib"
        )
        rf_transformed_names = fitted_rf["pipeline"].named_steps[
            "preprocessor"
        ].get_feature_names_out().tolist()
        self.assertEqual(
            set(rf_importances["feature"]), set(rf_transformed_names)
        )
        xgb_package = joblib.load(XGBOOST_MODEL_PATH)
        self.assertEqual(
            xgb_package["transformed_feature_names"], rf_transformed_names
        )
        self.assertEqual(
            xgb_package["event_feature_columns"],
            [column for column in features.columns if column != EVENT_ID_COLUMN],
        )
        self.assertTrue(features.shape[1] > 800)

    def test_inputs_exclude_targets_and_final_cdm(self) -> None:
        forbidden = {EVENT_ID_COLUMN, FINAL_RISK_COLUMN, HIGH_RISK_COLUMN}
        self.assertTrue(forbidden.isdisjoint(self.feature_columns))
        source = pd.read_csv(TRAIN_DATA_PATH, low_memory=False)
        final_indices = set(
            source.groupby(EVENT_ID_COLUMN)[TIME_TO_TCA_COLUMN].idxmin().tolist()
        )
        for sequences in (self.train_sequences, self.validation_sequences):
            for sequence in sequences.values():
                self.assertTrue(
                    sequence[TIME_TO_TCA_COLUMN]
                    .ge(ELIGIBILITY_CUTOFF_DAYS)
                    .all()
                )
                self.assertTrue(final_indices.isdisjoint(sequence.index))
                self.assertIn("risk", sequence.columns)

    def test_saved_pipeline_predicts_validation_events_in_order(self) -> None:
        package = joblib.load(XGBOOST_MODEL_PATH)
        predictions_path = (
            PROCESSED_DATA_DIR.parent.parent
            / "results"
            / "predictions"
            / "xgboost_validation_predictions.csv"
        )
        predictions = pd.read_csv(predictions_path)
        validation_ids = list(self.validation[EVENT_ID_COLUMN])
        self.assertEqual(set(predictions[EVENT_ID_COLUMN]), set(validation_ids))
        self.assertEqual(predictions[EVENT_ID_COLUMN].nunique(), len(predictions))
        self.assertTrue(predictions["predicted_probability_high_risk"].between(0, 1).all())
        actual_labels = self.validation.set_index(EVENT_ID_COLUMN)[HIGH_RISK_COLUMN]
        mapped = predictions.set_index(EVENT_ID_COLUMN)[HIGH_RISK_COLUMN].reindex(
            actual_labels.index
        )
        pd.testing.assert_series_equal(mapped, actual_labels, check_names=False)
        self.assertEqual(
            package["event_feature_columns"],
            [
                column
                for column in build_event_feature_table(
                    self.validation_sequences, self.feature_columns
                ).columns
                if column != EVENT_ID_COLUMN
            ],
        )

    def test_training_is_reproducible_on_fixed_data(self) -> None:
        X = np.array(
            [
                [0.0, 1.0],
                [1.0, 0.0],
                [0.2, 0.8],
                [0.8, 0.2],
                [0.1, 0.9],
                [0.9, 0.1],
            ],
            dtype=np.float32,
        )
        y = np.array([0, 1, 0, 1, 0, 1])
        first = create_xgb_classifier(1.0, n_estimators=12, n_jobs=1)
        second = create_xgb_classifier(1.0, n_estimators=12, n_jobs=1)
        first.fit(X, y, verbose=False)
        second.fit(X, y, verbose=False)
        np.testing.assert_array_equal(
            first.predict_proba(X), second.predict_proba(X)
        )


if __name__ == "__main__":
    unittest.main()
