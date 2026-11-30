"""Leakage and data-contract checks for the Stage 2 processed outputs."""

from __future__ import annotations

import json
import pickle
import unittest

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer

from src.config import (
    CDM_RISK_COLUMN,
    ELIGIBILITY_CUTOFF_DAYS,
    EVENT_ID_COLUMN,
    FINAL_RISK_COLUMN,
    HIGH_RISK_COLUMN,
    PROCESSED_DATA_DIR,
    TIME_TO_TCA_COLUMN,
    TRAIN_DATA_PATH,
)
from src.preprocessing import build_preprocessor


class DataLeakageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.targets = pd.read_csv(PROCESSED_DATA_DIR / "event_targets.csv")
        cls.training = pd.read_csv(PROCESSED_DATA_DIR / "train_events.csv")
        cls.validation = pd.read_csv(PROCESSED_DATA_DIR / "validation_events.csv")
        cls.feature_columns = json.loads(
            (PROCESSED_DATA_DIR / "feature_columns.json").read_text(encoding="utf-8")
        )
        with (PROCESSED_DATA_DIR / "train_sequences.pkl").open("rb") as file:
            cls.training_sequences = pickle.load(file)
        with (PROCESSED_DATA_DIR / "validation_sequences.pkl").open("rb") as file:
            cls.validation_sequences = pickle.load(file)

    def test_no_eligible_input_cdm_is_inside_cutoff(self) -> None:
        for sequences in (self.training_sequences, self.validation_sequences):
            for sequence in sequences.values():
                self.assertTrue(
                    sequence[TIME_TO_TCA_COLUMN].ge(ELIGIBILITY_CUTOFF_DAYS).all()
                )

    def test_final_risk_is_from_actual_minimum_tca_cdm(self) -> None:
        source = pd.read_csv(TRAIN_DATA_PATH, low_memory=False)
        final_rows = source.loc[
            source.groupby(EVENT_ID_COLUMN)[TIME_TO_TCA_COLUMN].idxmin(),
            [EVENT_ID_COLUMN, "risk"],
        ].rename(columns={"risk": FINAL_RISK_COLUMN})
        actual = self.targets.merge(
            final_rows, on=EVENT_ID_COLUMN, suffixes=("_saved", "_actual"), validate="one_to_one"
        )
        np.testing.assert_allclose(
            actual[f"{FINAL_RISK_COLUMN}_saved"],
            actual[f"{FINAL_RISK_COLUMN}_actual"],
            rtol=0,
            atol=1e-12,
        )

    def test_binary_target_uses_configured_threshold(self) -> None:
        expected = (
            self.targets[FINAL_RISK_COLUMN] >= -6.0
        ).astype("Int64")
        pd.testing.assert_series_equal(
            self.targets[HIGH_RISK_COLUMN].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False,
            check_dtype=False,
        )

    def test_target_identity_columns_are_not_model_features(self) -> None:
        forbidden = {EVENT_ID_COLUMN, FINAL_RISK_COLUMN, HIGH_RISK_COLUMN}
        self.assertTrue(forbidden.isdisjoint(self.feature_columns))
        self.assertIn(CDM_RISK_COLUMN, self.feature_columns)
        for sequences in (self.training_sequences, self.validation_sequences):
            for sequence in sequences.values():
                self.assertTrue(forbidden.isdisjoint(sequence.columns))
                self.assertIn(CDM_RISK_COLUMN, sequence.columns)

    def test_input_risk_is_from_eligible_nonfinal_cdms_only(self) -> None:
        source = pd.read_csv(TRAIN_DATA_PATH, low_memory=False)
        final_indices = set(
            source.groupby(EVENT_ID_COLUMN)[TIME_TO_TCA_COLUMN].idxmin().tolist()
        )
        for sequences in (self.training_sequences, self.validation_sequences):
            for sequence in sequences.values():
                self.assertTrue(
                    sequence[TIME_TO_TCA_COLUMN].ge(ELIGIBILITY_CUTOFF_DAYS).all()
                )
                self.assertTrue(final_indices.isdisjoint(sequence.index))
                expected_risk = source.loc[sequence.index, CDM_RISK_COLUMN].to_numpy()
                np.testing.assert_array_equal(
                    sequence[CDM_RISK_COLUMN].to_numpy(), expected_risk
                )

    def test_train_and_validation_have_no_event_overlap(self) -> None:
        training_ids = set(self.training[EVENT_ID_COLUMN])
        validation_ids = set(self.validation[EVENT_ID_COLUMN])
        self.assertTrue(training_ids)
        self.assertTrue(validation_ids)
        self.assertTrue(training_ids.isdisjoint(validation_ids))

    def test_every_retained_event_has_eligible_sequence_and_final_target(self) -> None:
        retained = pd.concat([self.training, self.validation], ignore_index=True)
        retained_ids = set(retained[EVENT_ID_COLUMN])
        self.assertTrue(retained_ids)
        self.assertEqual(retained_ids, set(self.training_sequences).union(self.validation_sequences))
        self.assertTrue(all(len(sequence) > 0 for sequence in self.training_sequences.values()))
        self.assertTrue(all(len(sequence) > 0 for sequence in self.validation_sequences.values()))
        saved_targets = self.targets.set_index(EVENT_ID_COLUMN).loc[list(retained_ids)]
        self.assertTrue(saved_targets[FINAL_RISK_COLUMN].notna().all())
        self.assertTrue(saved_targets[HIGH_RISK_COLUMN].notna().all())

    def test_sequences_are_chronologically_ordered(self) -> None:
        for sequences in (self.training_sequences, self.validation_sequences):
            for sequence in sequences.values():
                time_to_tca = sequence[TIME_TO_TCA_COLUMN].to_numpy()
                self.assertTrue(np.all(time_to_tca[:-1] >= time_to_tca[1:]))

    def test_preprocessing_is_fit_on_training_values_only(self) -> None:
        training_features = pd.DataFrame(
            {"numeric": [1.0, 3.0, np.nan], "category": ["A", "B", "A"]}
        )
        validation_features = pd.DataFrame(
            {"numeric": [1000.0], "category": ["unseen"]}
        )
        preprocessor = build_preprocessor(training_features)
        preprocessor.fit(training_features)
        numeric_transformer = preprocessor.named_transformers_["numeric"]
        self.assertEqual(numeric_transformer.named_steps["imputer"].statistics_[0], 2.0)
        self.assertNotIn(
            "unseen",
            preprocessor.named_transformers_["categorical"]
            .named_steps["encoder"]
            .categories_[0],
        )
        transformed = preprocessor.transform(validation_features)
        self.assertEqual(transformed.shape[0], 1)
        self.assertIsInstance(preprocessor, ColumnTransformer)

    def test_saved_preprocessor_uses_training_sequence_medians(self) -> None:
        import joblib

        training_rows = pd.concat(
            list(self.training_sequences.values()), ignore_index=True
        )
        preprocessor = joblib.load(PROCESSED_DATA_DIR / "preprocessor.joblib")
        numeric_columns = training_rows.select_dtypes(include=["number"]).columns
        fitted_imputer = preprocessor.named_transformers_["numeric"].named_steps[
            "imputer"
        ]
        expected_medians = training_rows[numeric_columns].median().to_numpy()
        np.testing.assert_allclose(
            fitted_imputer.statistics_, expected_medians, rtol=0, atol=1e-12
        )

    def test_pipeline_operates_when_historical_risk_column_ablated(self) -> None:
        """Ensure feature schemas cleanly adapt if 'risk' is omitted to test pure physics."""
        ablated_features = [col for col in self.feature_columns if col != "risk"]
        self.assertNotIn("risk", ablated_features)
        sample_data = pd.DataFrame({
            col: [1.0, 2.0] if col != "c_object_type" else ["PAYLOAD", "DEBRIS"]
            for col in ablated_features
        })
        preprocessor = build_preprocessor(sample_data)
        preprocessor.fit(sample_data)
        self.assertNotIn("numeric__risk", preprocessor.get_feature_names_out())


if __name__ == "__main__":
    unittest.main()
