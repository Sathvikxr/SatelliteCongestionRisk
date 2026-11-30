"""Model, masking, training, metrics, and event-mapping tests for Stage 5."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.lstm_data_pipeline import PreparedSequences
from src.train_lstm import (
    MODELS_DIR,
    SequenceLSTMClassifier,
    TrainingConfig,
    calculate_metrics,
    calculate_positive_class_weight,
    create_prediction_frame,
    evaluate_epoch,
    load_model_checkpoint,
    predict_probabilities,
    train_experiment,
)


def _prepared_split(
    event_ids: tuple[int, ...],
    labels: list[int],
    lengths: list[int],
    *,
    time_steps: int = 4,
    feature_count: int = 3,
) -> PreparedSequences:
    features = np.zeros(
        (len(event_ids), time_steps, feature_count), dtype=np.float32
    )
    mask = np.zeros((len(event_ids), time_steps), dtype=bool)
    for row, length in enumerate(lengths):
        features[row, :length] = (row + 1) / 10
        mask[row, :length] = True
    return PreparedSequences(
        event_ids=event_ids,
        features=features,
        mask=mask,
        labels=np.asarray(labels, dtype=np.int64),
        feature_names=("numeric__x", "numeric__risk", "categorical__kind_a"),
    )


class LSTMModelTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.model = SequenceLSTMClassifier(
            input_size=3, hidden_size=5, head_dropout=0.2
        )

    def test_correct_input_and_output_dimensions(self) -> None:
        features = torch.randn(4, 6, 3)
        mask = torch.tensor(
            [
                [True, True, True, False, False, False],
                [True, True, False, False, False, False],
                [True, True, True, True, True, False],
                [True, False, False, False, False, False],
            ],
            dtype=torch.bool,
        )
        logits = self.model(features, mask)
        self.assertEqual(logits.shape, (4,))

    def test_variable_length_sequences_are_supported(self) -> None:
        features = torch.randn(3, 5, 3)
        mask = torch.tensor(
            [[True, True, True, False, False], [True] * 5, [True, False, False, False, False]]
        )
        logits = self.model(features, mask)
        self.assertTrue(torch.isfinite(logits).all())

    def test_padding_values_do_not_affect_lstm_output(self) -> None:
        self.model.eval()
        features = torch.randn(2, 5, 3)
        mask = torch.tensor(
            [[True, True, False, False, False], [True, True, True, False, False]]
        )
        changed_padding = features.clone()
        changed_padding[~mask] = 100_000
        with torch.no_grad():
            original_logits = self.model(features, mask)
            changed_logits = self.model(changed_padding, mask)
        torch.testing.assert_close(original_logits, changed_logits)

    def test_invalid_non_prefix_mask_is_rejected(self) -> None:
        features = torch.randn(1, 4, 3)
        mask = torch.tensor([[True, False, True, False]])
        with self.assertRaisesRegex(ValueError, "contiguous prefix"):
            self.model(features, mask)

    def test_positive_class_weight_uses_training_labels(self) -> None:
        self.assertEqual(calculate_positive_class_weight(np.array([0] * 6 + [1] * 2)), 3.0)
        with self.assertRaisesRegex(ValueError, "without positive"):
            calculate_positive_class_weight(np.zeros(4, dtype=np.int64))

    def test_evaluation_does_not_update_parameters(self) -> None:
        features = torch.randn(4, 4, 3)
        mask = torch.tensor(
            [[True, True, False, False]] * 4, dtype=torch.bool
        )
        labels = torch.tensor([0.0, 1.0, 0.0, 1.0])
        loader = DataLoader(
            TensorDataset(features, mask, labels), batch_size=2, shuffle=False
        )
        criterion = nn.BCEWithLogitsLoss()
        before = {
            name: value.detach().clone()
            for name, value in self.model.state_dict().items()
        }
        loss, pr_auc, actual_labels, probabilities = evaluate_epoch(
            self.model, loader, criterion
        )
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(np.isfinite(pr_auc))
        self.assertEqual(actual_labels.shape, (4,))
        self.assertEqual(probabilities.shape, (4,))
        self.assertFalse(self.model.training)
        for name, value in self.model.state_dict().items():
            torch.testing.assert_close(value, before[name])

    def test_prediction_to_event_id_mapping_is_preserved(self) -> None:
        split = _prepared_split((30, 10, 20), [0, 1, 0], [1, 2, 4])
        probabilities = predict_probabilities(self.model, split, batch_size=2)
        final_risks = pd.Series([-30.0, -4.0, -25.0], index=[30, 10, 20])
        predictions = create_prediction_frame(
            split.event_ids, split.labels, probabilities, final_risks
        )
        self.assertEqual(predictions["event_id"].tolist(), [30, 10, 20])
        np.testing.assert_array_equal(predictions["high_risk"], split.labels)
        self.assertEqual(predictions["final_risk"].tolist(), [-30.0, -4.0, -25.0])

    def test_saved_experiment_checkpoints_can_be_loaded(self) -> None:
        for experiment in ("unweighted", "weighted"):
            with self.subTest(experiment=experiment):
                model, checkpoint = load_model_checkpoint(
                    MODELS_DIR / f"lstm_{experiment}.pt"
                )
                self.assertEqual(model.input_size, 124)
                self.assertEqual(checkpoint["max_sequence_length"], 17)
                self.assertEqual(
                    checkpoint["weighted"], experiment == "weighted"
                )
                self.assertFalse(model.training)

    def test_metrics_and_confusion_counts_are_correct(self) -> None:
        labels = np.array([0, 0, 1, 1])
        probabilities = np.array([0.1, 0.6, 0.4, 0.9])
        metrics, matrix = calculate_metrics(labels, probabilities, threshold=0.5)
        np.testing.assert_array_equal(matrix, [[1, 1], [1, 1]])
        self.assertEqual(metrics["true_positives"], 1)
        self.assertEqual(metrics["false_positives"], 1)
        self.assertEqual(metrics["true_negatives"], 1)
        self.assertEqual(metrics["false_negatives"], 1)
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["precision_high_risk"], 0.5)
        self.assertEqual(metrics["recall_high_risk"], 0.5)
        self.assertEqual(metrics["f1_high_risk"], 0.5)
        self.assertAlmostEqual(metrics["roc_auc"], 0.75)
        self.assertAlmostEqual(metrics["pr_auc_average_precision"], 5 / 6)

    def test_training_is_reproducible_on_fixed_sequences(self) -> None:
        training = _prepared_split(
            (1, 2, 3, 4, 5, 6), [0, 1, 0, 1, 0, 1], [1, 2, 3, 4, 2, 1]
        )
        validation = _prepared_split(
            (7, 8, 9, 10), [0, 1, 0, 1], [1, 3, 2, 4]
        )
        config = TrainingConfig(
            hidden_size=4,
            batch_size=3,
            max_epochs=3,
            patience=3,
            num_threads=1,
        )
        first = train_experiment(training, validation, weighted=False, config=config)
        second = train_experiment(training, validation, weighted=False, config=config)
        self.assertEqual(first.best_epoch, second.best_epoch)
        pd.testing.assert_frame_equal(first.history, second.history)
        for name, value in first.model.state_dict().items():
            torch.testing.assert_close(value, second.model.state_dict()[name])

    def test_training_rejects_target_or_event_id_feature_names(self) -> None:
        split = _prepared_split((1, 2), [0, 1], [2, 1])
        for forbidden_feature in ("event_id", "final_risk", "high_risk"):
            with self.subTest(feature=forbidden_feature):
                leaked = PreparedSequences(
                    event_ids=split.event_ids,
                    features=split.features,
                    mask=split.mask,
                    labels=split.labels,
                    feature_names=(
                        f"numeric__{forbidden_feature}",
                        "numeric__risk",
                        "categorical__kind_a",
                    ),
                )
                with self.assertRaises(ValueError):
                    train_experiment(
                        leaked,
                        _prepared_split((3, 4), [0, 1], [2, 1]),
                        weighted=False,
                        config=TrainingConfig(
                            max_epochs=1, patience=1, num_threads=1
                        ),
                    )


if __name__ == "__main__":
    unittest.main()
