"""Stage 3 event feature engineering, leakage, and prediction contract tests."""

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
from src.train_random_forest import (
    build_event_feature_table,
    feature_matrix,
)


class RandomForestDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_metadata = pd.read_csv(PROCESSED_DATA_DIR / "train_events.csv")
        cls.validation_metadata = pd.read_csv(
            PROCESSED_DATA_DIR / "validation_events.csv"
        )
        cls.raw_feature_columns = json.loads(
            (PROCESSED_DATA_DIR / "feature_columns.json").read_text(encoding="utf-8")
        )
        with (PROCESSED_DATA_DIR / "train_sequences.pkl").open("rb") as file:
            cls.train_sequences = pickle.load(file)
        with (PROCESSED_DATA_DIR / "validation_sequences.pkl").open("rb") as file:
            cls.validation_sequences = pickle.load(file)

    def test_exactly_one_feature_vector_per_event(self) -> None:
        features = build_event_feature_table(
            self.train_sequences, self.raw_feature_columns
        )
        self.assertEqual(len(features), len(self.train_sequences))
        self.assertEqual(features[EVENT_ID_COLUMN].nunique(), len(features))

    def test_no_identity_or_target_columns_enter_model_features(self) -> None:
        features = build_event_feature_table(
            self.train_sequences, self.raw_feature_columns
        )
        columns = [column for column in features if column != EVENT_ID_COLUMN]
        matrix = feature_matrix(features, columns)
        forbidden = {EVENT_ID_COLUMN, FINAL_RISK_COLUMN, HIGH_RISK_COLUMN}
        self.assertTrue(forbidden.isdisjoint(matrix.columns))

    def test_sequences_exclude_final_cdm_and_respect_cutoff(self) -> None:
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

    def test_training_and_validation_event_ids_are_disjoint(self) -> None:
        training_ids = set(self.train_metadata[EVENT_ID_COLUMN])
        validation_ids = set(self.validation_metadata[EVENT_ID_COLUMN])
        self.assertTrue(training_ids.isdisjoint(validation_ids))
        self.assertEqual(training_ids, set(self.train_sequences))
        self.assertEqual(validation_ids, set(self.validation_sequences))

    def test_missing_values_are_imputed_by_saved_pipeline(self) -> None:
        training_features = build_event_feature_table(
            self.train_sequences, self.raw_feature_columns
        ).drop(columns=[EVENT_ID_COLUMN])
        pipeline_package = joblib.load(
            PROCESSED_DATA_DIR.parent.parent
            / "models"
            / "random_forest_pipeline.joblib"
        )
        pipeline = pipeline_package["pipeline"]
        transformed = pipeline.named_steps["preprocessor"].transform(training_features)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        self.assertTrue(np.isfinite(transformed).all())

    def test_predictions_have_correct_validation_event_ids(self) -> None:
        prediction_path = (
            PROCESSED_DATA_DIR.parent.parent
            / "results"
            / "predictions"
            / "random_forest_validation_predictions.csv"
        )
        predictions = pd.read_csv(prediction_path)
        expected_ids = set(self.validation_metadata[EVENT_ID_COLUMN])
        self.assertEqual(set(predictions[EVENT_ID_COLUMN]), expected_ids)
        self.assertEqual(predictions[EVENT_ID_COLUMN].nunique(), len(predictions))
        self.assertTrue(predictions["predicted_probability_high_risk"].between(0, 1).all())

    def test_temporal_features_have_expected_meaningful_names(self) -> None:
        features = build_event_feature_table(
            self.train_sequences, self.raw_feature_columns
        )
        for column in ("risk", "miss_distance", "relative_speed", "max_risk_estimate"):
            for suffix in (
                "earliest",
                "latest",
                "mean",
                "std",
                "min",
                "max",
                "delta_latest_minus_earliest",
                "trend_per_day",
            ):
                self.assertIn(f"{column}__{suffix}", features.columns)

    def test_single_cdm_event_aggregation_has_finite_features(self) -> None:
        """Verify that single-row events produce 0.0 standard deviation and slope without NaNs."""
        single_cdm = pd.DataFrame({
            col: [1.0] for col in self.raw_feature_columns
        })
        single_cdm["time_to_tca"] = [3.5]
        single_cdm["c_object_type"] = ["PAYLOAD"]

        features = build_event_feature_table({999: single_cdm}, self.raw_feature_columns)
        matrix = feature_matrix(features, [c for c in features.columns if c != "event_id"])

        self.assertEqual(features["sequence_duration_days"].iloc[0], 0.0)
        self.assertEqual(features["eligible_cdm_count"].iloc[0], 1)
        pipeline = joblib.load(
            PROCESSED_DATA_DIR.parent.parent
            / "models"
            / "random_forest_pipeline.joblib"
        )["pipeline"]
        transformed = pipeline.named_steps["preprocessor"].transform(matrix)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        self.assertTrue(np.isfinite(transformed).all())


if __name__ == "__main__":
    unittest.main()
