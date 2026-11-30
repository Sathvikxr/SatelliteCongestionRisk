"""Stage 5 sequence preparation, masking, split, and leakage tests."""

from __future__ import annotations

import json
import pickle
import unittest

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
from src.lstm_data_pipeline import (
    _clean_feature_frame,
    fit_sequence_preprocessor,
    prepare_lstm_data,
)


class LSTMDataPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.training_metadata = pd.read_csv(PROCESSED_DATA_DIR / "train_events.csv")
        cls.validation_metadata = pd.read_csv(
            PROCESSED_DATA_DIR / "validation_events.csv"
        )
        cls.targets = pd.read_csv(PROCESSED_DATA_DIR / "event_targets.csv")
        cls.feature_columns = json.loads(
            (PROCESSED_DATA_DIR / "feature_columns.json").read_text(encoding="utf-8")
        )
        with (PROCESSED_DATA_DIR / "train_sequences.pkl").open("rb") as file:
            cls.training_sequences = pickle.load(file)
        with (PROCESSED_DATA_DIR / "validation_sequences.pkl").open("rb") as file:
            cls.validation_sequences = pickle.load(file)
        cls.bundle = prepare_lstm_data(
            cls.training_sequences,
            cls.validation_sequences,
            cls.training_metadata,
            cls.validation_metadata,
            cls.feature_columns,
        )

    def test_existing_event_split_is_reused_and_disjoint(self) -> None:
        training_ids = set(self.training_metadata[EVENT_ID_COLUMN])
        validation_ids = set(self.validation_metadata[EVENT_ID_COLUMN])
        self.assertEqual(training_ids, set(self.training_sequences))
        self.assertEqual(validation_ids, set(self.validation_sequences))
        self.assertTrue(training_ids.isdisjoint(validation_ids))
        self.assertTrue(
            set(self.bundle.training.event_ids).isdisjoint(
                self.bundle.validation.event_ids
            )
        )

    def test_sequences_are_chronological_and_respect_cutoff(self) -> None:
        for sequences in (self.training_sequences, self.validation_sequences):
            for sequence in sequences.values():
                tca = sequence[TIME_TO_TCA_COLUMN].to_numpy(dtype=float)
                self.assertTrue(np.isfinite(tca).all())
                self.assertTrue(np.all(tca >= ELIGIBILITY_CUTOFF_DAYS))
                self.assertTrue(np.all(tca[:-1] >= tca[1:]))

    def test_actual_final_cdm_is_not_in_any_input_sequence(self) -> None:
        source = pd.read_csv(TRAIN_DATA_PATH, low_memory=False)
        final_indices = set(
            source.groupby(EVENT_ID_COLUMN)[TIME_TO_TCA_COLUMN].idxmin().tolist()
        )
        for sequences in (self.training_sequences, self.validation_sequences):
            for sequence in sequences.values():
                self.assertTrue(final_indices.isdisjoint(sequence.index))

    def test_targets_and_event_ids_are_not_input_features(self) -> None:
        forbidden = {EVENT_ID_COLUMN, FINAL_RISK_COLUMN, HIGH_RISK_COLUMN}
        self.assertTrue(forbidden.isdisjoint(self.feature_columns))
        self.assertTrue(
            all(
                not any(
                    name.split("__")[-1] == item for item in forbidden
                )
                for name in (
                    self.bundle.training.feature_names
                    + self.bundle.validation.feature_names
                )
            )
        )
        for sequences in (self.training_sequences, self.validation_sequences):
            for sequence in sequences.values():
                self.assertTrue(forbidden.isdisjoint(sequence.columns))
                self.assertIn("risk", sequence.columns)

    def test_every_event_has_a_sequence_and_final_target(self) -> None:
        for sequences in (self.training_sequences, self.validation_sequences):
            self.assertTrue(all(len(sequence) > 0 for sequence in sequences.values()))
        retained_ids = set(self.training_sequences) | set(self.validation_sequences)
        target_index = self.targets.set_index(EVENT_ID_COLUMN)
        self.assertTrue(target_index.loc[list(retained_ids), FINAL_RISK_COLUMN].notna().all())
        self.assertTrue(target_index.loc[list(retained_ids), HIGH_RISK_COLUMN].notna().all())

    def test_labels_align_to_event_ids(self) -> None:
        for split, metadata in (
            (self.bundle.training, self.training_metadata),
            (self.bundle.validation, self.validation_metadata),
        ):
            expected = metadata.set_index(EVENT_ID_COLUMN)[HIGH_RISK_COLUMN]
            actual = pd.Series(split.labels, index=list(split.event_ids))
            pd.testing.assert_series_equal(
                actual.loc[expected.index],
                expected,
                check_names=False,
                check_dtype=False,
            )

    def test_post_padding_and_explicit_mask_are_correct(self) -> None:
        for split, source_sequences in (
            (self.bundle.training, self.training_sequences),
            (self.bundle.validation, self.validation_sequences),
        ):
            self.assertEqual(
                split.features.shape[:2],
                (len(source_sequences), self.bundle.max_sequence_length),
            )
            self.assertEqual(split.mask.shape, split.features.shape[:2])
            self.assertTrue(split.mask.dtype == np.bool_)
            for row, event_id in enumerate(split.event_ids):
                length = len(source_sequences[event_id])
                self.assertEqual(int(split.mask[row].sum()), length)
                self.assertTrue(split.mask[row, :length].all())
                self.assertFalse(split.mask[row, length:].any())
                np.testing.assert_array_equal(
                    split.features[row, length:],
                    np.zeros_like(split.features[row, length:]),
                )
        self.assertEqual(
            self.bundle.max_sequence_length,
            max(map(len, self.training_sequences.values())),
        )

    def test_preprocessor_is_fit_from_training_sequences_only(self) -> None:
        self.assertEqual(
            self.bundle.preprocessor.n_features_in_, len(self.feature_columns)
        )
        training = {
            "a": pd.DataFrame(
                {
                    "time_to_tca": [5.0, 4.0],
                    "risk": [-10.0, np.nan],
                    "mission_id": [1, 2],
                    "c_object_type": ["DEBRIS", "PAYLOAD"],
                }
            )
        }
        validation = {
            "b": pd.DataFrame(
                {
                    "time_to_tca": [3.0],
                    "risk": [np.nan],
                    "mission_id": [99],
                    "c_object_type": ["UNSEEN"],
                }
            )
        }
        feature_columns = list(training["a"].columns)
        preprocessor = fit_sequence_preprocessor(training, feature_columns)
        numeric = preprocessor.named_transformers_["numeric"]
        self.assertEqual(
            numeric.named_steps["imputer"].statistics_[0],
            4.5,
        )
        self.assertEqual(numeric.named_steps["scaler"].center_[0], 4.5)
        categories = preprocessor.named_transformers_["categorical"].named_steps[
            "encoder"
        ].categories_
        self.assertEqual(categories[0].tolist(), ["1", "2"])
        self.assertEqual(categories[1].tolist(), ["DEBRIS", "PAYLOAD"])

        validation_metadata = pd.DataFrame(
            {"event_id": ["b"], "high_risk": [0]}
        )
        bundle = prepare_lstm_data(
            training,
            validation,
            pd.DataFrame({"event_id": ["a"], "high_risk": [1]}),
            validation_metadata,
            feature_columns,
        )
        self.assertTrue(np.isfinite(bundle.validation.features).all())
        self.assertEqual(bundle.validation.labels.tolist(), [0])

    def test_unseen_category_and_missing_values_are_safe(self) -> None:
        training = {
            "a": pd.DataFrame(
                {
                    "time_to_tca": [5.0, 4.0],
                    "risk": [-10.0, np.nan],
                    "mission_id": [1, 2],
                    "c_object_type": ["DEBRIS", "PAYLOAD"],
                }
            )
        }
        feature_columns = list(training["a"].columns)
        preprocessor = fit_sequence_preprocessor(training, feature_columns)
        self.assertEqual(
            preprocessor.named_transformers_["categorical"]
            .named_steps["encoder"]
            .categories_[0]
            .tolist(),
            ["1", "2"],
        )
        validation = {
            "b": pd.DataFrame(
                {
                    "time_to_tca": [3.0],
                    "risk": [np.nan],
                    "mission_id": [99],
                    "c_object_type": ["UNSEEN"],
                }
            )
        }
        output = prepare_lstm_data(
            training,
            validation,
            pd.DataFrame({"event_id": ["a"], "high_risk": [1]}),
            pd.DataFrame({"event_id": ["b"], "high_risk": [0]}),
            feature_columns,
        )
        self.assertTrue(np.isfinite(output.validation.features).all())

    def test_preparation_is_reproducible(self) -> None:
        training = {
            "a": pd.DataFrame(
                {
                    "time_to_tca": [5.0, 4.0],
                    "risk": [-10.0, np.nan],
                    "mission_id": [1, 2],
                    "c_object_type": ["DEBRIS", "PAYLOAD"],
                }
            )
        }
        validation = {
            "b": pd.DataFrame(
                {
                    "time_to_tca": [3.0],
                    "risk": [np.nan],
                    "mission_id": [99],
                    "c_object_type": ["UNSEEN"],
                }
            )
        }
        columns = list(training["a"].columns)
        metadata_train = pd.DataFrame({"event_id": ["a"], "high_risk": [1]})
        metadata_valid = pd.DataFrame({"event_id": ["b"], "high_risk": [0]})
        first = prepare_lstm_data(
            training, validation, metadata_train, metadata_valid, columns
        )
        second = prepare_lstm_data(
            training, validation, metadata_train, metadata_valid, columns
        )
        np.testing.assert_array_equal(first.training.features, second.training.features)
        np.testing.assert_array_equal(first.training.mask, second.training.mask)
        np.testing.assert_array_equal(
            first.validation.features, second.validation.features
        )
        np.testing.assert_array_equal(first.validation.labels, second.validation.labels)

    def test_sequence_exceeding_max_length_is_safely_truncated(self) -> None:
        """Ensure sequences longer than max_sequence_length (17) do not crash inference."""
        train_seq = pd.DataFrame({
            col: np.ones(17) for col in self.feature_columns
        })
        train_seq["time_to_tca"] = np.linspace(10.0, 2.1, 17)
        train_seq["mission_id"] = 1
        train_seq["c_object_type"] = "PAYLOAD"

        val_long_seq = pd.DataFrame({
            col: np.ones(25) for col in self.feature_columns
        })
        val_long_seq["time_to_tca"] = np.linspace(12.0, 2.1, 25)
        val_long_seq["mission_id"] = 1
        val_long_seq["c_object_type"] = "PAYLOAD"

        bundle = prepare_lstm_data(
            training_sequences={1: train_seq},
            validation_sequences={2: val_long_seq},
            training_metadata=pd.DataFrame({"event_id": [1], "high_risk": [0]}),
            validation_metadata=pd.DataFrame({"event_id": [2], "high_risk": [1]}),
            feature_columns=self.feature_columns,
        )
        self.assertEqual(bundle.max_sequence_length, 17)
        self.assertEqual(bundle.training.features.shape[1], 17)
        self.assertEqual(bundle.validation.features.shape[1], 17)
        self.assertEqual(bundle.validation.mask.shape[1], 17)
        self.assertTrue(bundle.validation.mask[0].all())

    def test_truncation_preserves_latest_cdms_closest_to_tca(self) -> None:
        """Verify right-truncation keeps the CDMs closest to TCA and discards earlier ones."""
        train_seq = pd.DataFrame({
            col: np.ones(3) for col in self.feature_columns
        })
        train_seq["time_to_tca"] = [6.0, 4.0, 2.0]
        train_seq["mission_id"] = 1
        train_seq["c_object_type"] = "PAYLOAD"

        val_seq = pd.DataFrame({
            col: np.ones(5) for col in self.feature_columns
        })
        val_seq["time_to_tca"] = [10.0, 8.0, 6.0, 4.0, 2.2]
        val_seq["mission_id"] = 1
        val_seq["c_object_type"] = "PAYLOAD"
        val_seq["miss_distance"] = [100.0, 200.0, 300.0, 400.0, 500.0]
        train_seq["miss_distance"] = [10.0, 20.0, 30.0]

        bundle = prepare_lstm_data(
            training_sequences={"train_1": train_seq},
            validation_sequences={"val_1": val_seq},
            training_metadata=pd.DataFrame({"event_id": ["train_1"], "high_risk": [0]}),
            validation_metadata=pd.DataFrame({"event_id": ["val_1"], "high_risk": [1]}),
            feature_columns=self.feature_columns,
        )
        self.assertEqual(bundle.max_sequence_length, 3)
        self.assertEqual(bundle.validation.features.shape, (1, 3, len(bundle.training.feature_names)))
        self.assertTrue(bundle.validation.mask[0].all())

        tail_seq = val_seq.iloc[-3:]
        numeric_cols = [c for c in self.feature_columns if c not in ("mission_id", "c_object_type")]
        cleaned_tail = _clean_feature_frame(
            tail_seq.loc[:, self.feature_columns],
            numeric_cols,
            ["mission_id", "c_object_type"],
        )
        expected_transformed = bundle.preprocessor.transform(cleaned_tail).astype(np.float32)
        np.testing.assert_allclose(bundle.validation.features[0], expected_transformed, atol=1e-5)

    def test_single_cdm_event_padding_and_mask(self) -> None:
        """Verify that single-CDM events (length 1) have valid mask and post-padding zeroes."""
        train_seq = pd.DataFrame({
            col: np.ones(5) for col in self.feature_columns
        })
        train_seq["time_to_tca"] = [10.0, 8.0, 6.0, 4.0, 2.0]
        train_seq["mission_id"] = 1
        train_seq["c_object_type"] = "PAYLOAD"

        val_single_seq = pd.DataFrame({
            col: [1.0] for col in self.feature_columns
        })
        val_single_seq["time_to_tca"] = [3.5]
        val_single_seq["mission_id"] = 1
        val_single_seq["c_object_type"] = "PAYLOAD"

        bundle = prepare_lstm_data(
            training_sequences={"train_1": train_seq},
            validation_sequences={"val_single": val_single_seq},
            training_metadata=pd.DataFrame({"event_id": ["train_1"], "high_risk": [0]}),
            validation_metadata=pd.DataFrame({"event_id": ["val_single"], "high_risk": [0]}),
            feature_columns=self.feature_columns,
        )
        self.assertEqual(bundle.max_sequence_length, 5)
        self.assertTrue(bundle.validation.mask[0, 0])
        self.assertFalse(bundle.validation.mask[0, 1:].any())
        self.assertEqual(int(bundle.validation.mask[0].sum()), 1)
        np.testing.assert_array_equal(
            bundle.validation.features[0, 1:],
            np.zeros_like(bundle.validation.features[0, 1:]),
        )
        self.assertTrue(np.isfinite(bundle.validation.features[0, 0]).all())


if __name__ == "__main__":
    unittest.main()
