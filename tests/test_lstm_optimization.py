"""Tests for controlled LSTM and sequence-ablation experiments."""

from __future__ import annotations

import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import (
    EVENT_ID_COLUMN,
    HIGH_RISK_COLUMN,
    PROCESSED_DATA_DIR,
    TIME_TO_TCA_COLUMN,
    TRAIN_DATA_PATH,
)
from src.lstm_data_pipeline import PreparedSequences, prepare_lstm_data
from src.optimize_lstm import (
    EventMLPClassifier,
    _event_vectors,
    _train_regularized_lstm,
    load_optimization_checkpoint,
    train_mlp_experiment,
)
from src.train_lstm import TrainingConfig, predict_probabilities


def _prepared_split(
    event_ids: tuple[int, ...],
    labels: list[int],
    lengths: list[int],
    *,
    time_steps: int = 4,
    feature_count: int = 3,
) -> PreparedSequences:
    features = np.full(
        (len(event_ids), time_steps, feature_count), -999.0, dtype=np.float32
    )
    mask = np.zeros((len(event_ids), time_steps), dtype=bool)
    for row, length in enumerate(lengths):
        features[row, :length] = np.arange(
            1, length * feature_count + 1, dtype=np.float32
        ).reshape(length, feature_count) + row * 100
        mask[row, :length] = True
    return PreparedSequences(
        event_ids=event_ids,
        features=features,
        mask=mask,
        labels=np.asarray(labels, dtype=np.int64),
        feature_names=("numeric__time_to_tca", "numeric__risk", "numeric__x"),
    )


class LSTMOptimizationTests(unittest.TestCase):
    def test_latest_cdm_selection_uses_last_valid_mask_position(self) -> None:
        split = _prepared_split(
            (12, 4), [1, 0], [3, 1], time_steps=4, feature_count=3
        )
        vectors = _event_vectors(split, "latest")
        np.testing.assert_array_equal(vectors.features[0], split.features[0, 2])
        np.testing.assert_array_equal(vectors.features[1], split.features[1, 0])
        self.assertEqual(vectors.event_ids, split.event_ids)
        np.testing.assert_array_equal(vectors.labels, split.labels)
        self.assertEqual(vectors.features.shape, (2, 3))

    def test_first_and_latest_vectors_are_concatenated_in_order(self) -> None:
        split = _prepared_split(
            (12, 4), [1, 0], [3, 1], time_steps=4, feature_count=3
        )
        vectors = _event_vectors(split, "first_latest")
        expected = np.concatenate(
            (split.features[:, 0], split.features[[0, 1], [2, 0]]), axis=1
        )
        np.testing.assert_array_equal(vectors.features, expected)
        self.assertEqual(vectors.features.shape, (2, 6))
        self.assertEqual(len(vectors.feature_names), 6)

    def test_event_vectors_and_mlp_dimensions_are_aligned(self) -> None:
        split = _prepared_split((12, 4), [1, 0], [3, 1])
        for mode, expected_width in (("latest", 3), ("first_latest", 6)):
            vectors = _event_vectors(split, mode)
            model = EventMLPClassifier(input_size=expected_width)
            logits = model(torch.from_numpy(vectors.features))
            self.assertEqual(logits.shape, (2,))
            self.assertEqual(vectors.event_ids, split.event_ids)
            np.testing.assert_array_equal(vectors.labels, split.labels)

    def test_padding_does_not_change_variable_length_lstm_predictions(self) -> None:
        split = _prepared_split((1, 2), [0, 1], [1, 3])
        from src.train_lstm import SequenceLSTMClassifier

        model = SequenceLSTMClassifier(input_size=3, hidden_size=4)
        model.eval()
        original = predict_probabilities(model, split)
        changed_features = split.features.copy()
        changed_features[~split.mask] = 100_000
        changed = PreparedSequences(
            event_ids=split.event_ids,
            features=changed_features,
            mask=split.mask,
            labels=split.labels,
            feature_names=split.feature_names,
        )
        changed_probabilities = predict_probabilities(model, changed)
        np.testing.assert_allclose(original, changed_probabilities)

    def test_preprocessing_is_fitted_without_validation_values(self) -> None:
        training_sequences = {
            "train-a": pd.DataFrame(
                {
                    TIME_TO_TCA_COLUMN: [5.0, 4.0],
                    "risk": [-10.0, -8.0],
                    "mission_id": [1, 2],
                }
            )
        }
        training_metadata = pd.DataFrame(
            {EVENT_ID_COLUMN: ["train-a"], HIGH_RISK_COLUMN: [1]}
        )
        feature_columns = list(training_sequences["train-a"].columns)

        def prepare(validation_risk: float) -> object:
            validation = {
                "validation-a": pd.DataFrame(
                    {
                        TIME_TO_TCA_COLUMN: [3.0],
                        "risk": [validation_risk],
                        "mission_id": [99],
                    }
                )
            }
            return prepare_lstm_data(
                training_sequences,
                validation,
                training_metadata,
                pd.DataFrame(
                    {EVENT_ID_COLUMN: ["validation-a"], HIGH_RISK_COLUMN: [0]}
                ),
                feature_columns,
            )

        first = prepare(100.0)
        second = prepare(1_000_000.0)
        first_numeric = first.preprocessor.named_transformers_["numeric"]
        second_numeric = second.preprocessor.named_transformers_["numeric"]
        np.testing.assert_array_equal(
            first_numeric.named_steps["imputer"].statistics_,
            second_numeric.named_steps["imputer"].statistics_,
        )
        np.testing.assert_array_equal(
            first_numeric.named_steps["scaler"].center_,
            second_numeric.named_steps["scaler"].center_,
        )
        self.assertEqual(first.training.event_ids, ("train-a",))
        self.assertEqual(first.validation.event_ids, ("validation-a",))

    def test_actual_final_cdm_is_not_in_processed_sequences(self) -> None:
        with (PROCESSED_DATA_DIR / "train_sequences.pkl").open("rb") as file:
            training_sequences = pickle.load(file)
        with (PROCESSED_DATA_DIR / "validation_sequences.pkl").open("rb") as file:
            validation_sequences = pickle.load(file)
        source = pd.read_csv(
            TRAIN_DATA_PATH, usecols=[EVENT_ID_COLUMN, TIME_TO_TCA_COLUMN], low_memory=False
        )
        final_indices = set(
            source.groupby(EVENT_ID_COLUMN)[TIME_TO_TCA_COLUMN].idxmin().tolist()
        )
        for sequences in (training_sequences, validation_sequences):
            for sequence in sequences.values():
                self.assertTrue(final_indices.isdisjoint(sequence.index))
                tca = pd.to_numeric(
                    sequence[TIME_TO_TCA_COLUMN], errors="coerce"
                ).to_numpy(dtype=np.float64)
                self.assertTrue(np.all(tca >= 2.0))
                self.assertTrue(np.all(tca[:-1] >= tca[1:]))
                self.assertNotIn(EVENT_ID_COLUMN, sequence.columns)
                self.assertNotIn("final_risk", sequence.columns)
                self.assertNotIn(HIGH_RISK_COLUMN, sequence.columns)

    def test_mlp_training_is_reproducible_and_checkpoint_round_trips(self) -> None:
        training = _event_vectors(
            _prepared_split((1, 2, 3, 4, 5, 6), [0, 1, 0, 1, 0, 1], [1, 2, 3, 4, 2, 1]),
            "latest",
        )
        validation = _event_vectors(
            _prepared_split((7, 8, 9, 10), [0, 1, 0, 1], [1, 3, 2, 4]),
            "latest",
        )
        config = TrainingConfig(
            batch_size=3, max_epochs=2, patience=2, num_threads=1
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            first = train_mlp_experiment(
                training,
                validation,
                config=config,
                checkpoint_path=root / "first.pt",
                feature_names=training.feature_names,
                preprocessor=None,
            )
            second = train_mlp_experiment(
                training,
                validation,
                config=config,
                checkpoint_path=root / "second.pt",
                feature_names=training.feature_names,
                preprocessor=None,
            )
            pd.testing.assert_frame_equal(first.history, second.history)
            for name, value in first.model.state_dict().items():
                torch.testing.assert_close(value, second.model.state_dict()[name])
            loaded, checkpoint = load_optimization_checkpoint(root / "first.pt")
            self.assertEqual(checkpoint["architecture"]["input_size"], 3)
            with torch.no_grad():
                expected = first.model(torch.from_numpy(validation.features))
                actual = loaded(torch.from_numpy(validation.features))
            torch.testing.assert_close(expected, actual)

    def test_adamw_configuration_and_sequence_training_checkpoint(self) -> None:
        training = _prepared_split(
            tuple(range(1, 9)), [0, 1] * 4, [1, 2, 3, 4, 2, 1, 3, 2]
        )
        validation = _prepared_split((20, 21, 22, 23), [0, 1, 0, 1], [1, 2, 3, 1])
        config = TrainingConfig(
            hidden_size=4,
            head_dropout=0.5,
            batch_size=4,
            max_epochs=2,
            patience=2,
            num_threads=1,
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "regularized.pt"
            result = _train_regularized_lstm(
                training,
                validation,
                config=config,
                checkpoint_path=path,
                preprocessor=None,
                max_sequence_length=4,
            )
            loaded, checkpoint = load_optimization_checkpoint(path)
            self.assertEqual(checkpoint["training_config"]["optimizer"], "AdamW")
            self.assertEqual(checkpoint["training_config"]["weight_decay"], 0.01)
            self.assertEqual(len(result.history), 2)
            self.assertEqual(loaded.input_size, 3)

    def test_leaked_feature_names_are_rejected(self) -> None:
        split = _prepared_split((1, 2), [0, 1], [1, 2])
        for forbidden in ("event_id", "final_risk", "high_risk"):
            with self.subTest(feature=forbidden):
                bad = PreparedSequences(
                    event_ids=split.event_ids,
                    features=split.features,
                    mask=split.mask,
                    labels=split.labels,
                    feature_names=(forbidden, "numeric__risk", "numeric__x"),
                )
                with self.assertRaisesRegex(ValueError, "leaked input"):
                    _event_vectors(bad, "latest")


if __name__ == "__main__":
    unittest.main()
