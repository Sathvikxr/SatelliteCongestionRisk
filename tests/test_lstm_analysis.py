"""Tests for event-level LSTM and tree-model diagnostics."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.config import EVENT_ID_COLUMN, FINAL_RISK_COLUMN, HIGH_RISK_COLUMN
from src.analyze_lstm import (
    build_event_error_table,
    build_event_sequence_features,
    build_threshold_comparison,
    calculate_probability_summaries,
    calculate_threshold_metrics,
    load_aligned_predictions,
)


class LSTMAnalysisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.metadata = pd.DataFrame(
            {
                EVENT_ID_COLUMN: [11, 12, 13, 14],
                HIGH_RISK_COLUMN: [0, 0, 1, 1],
                FINAL_RISK_COLUMN: [-20.0, -25.0, -5.0, -4.0],
            }
        )
        self.sequences = {
            11: pd.DataFrame(
                {"time_to_tca": [5.0, 3.0], "risk": [-30.0, -20.0], "x": [1.0, np.nan]}
            ),
            12: pd.DataFrame(
                {"time_to_tca": [4.0], "risk": [-25.0], "x": [2.0]}
            ),
            13: pd.DataFrame(
                {"time_to_tca": [7.0, 4.0, 2.5], "risk": [-15.0, -8.0, -6.0], "x": [3.0, 4.0, 5.0]}
            ),
            14: pd.DataFrame(
                {"time_to_tca": [6.0, 2.0], "risk": [-12.0, -3.0], "x": [np.nan, 7.0]}
            ),
        }
        self.predictions = pd.DataFrame(
            {
                EVENT_ID_COLUMN: [11, 12, 13, 14],
                HIGH_RISK_COLUMN: [0, 0, 1, 1],
                "predicted_probability_high_risk": [0.1, 0.8, 0.4, 0.9],
            }
        )

    def test_prediction_alignment_rejects_mismatched_event_ids(self) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            self.predictions.assign(event_id=[11, 12, 13, 99]).to_csv(
                path, index=False
            )
            with self.assertRaisesRegex(ValueError, "IDs differ"):
                load_aligned_predictions(
                    {"test": path},
                    self.metadata,
                )

    def test_prediction_alignment_reorders_rows_to_validation_ids(self) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            self.predictions.iloc[::-1].to_csv(path, index=False)
            aligned = load_aligned_predictions({"test": path}, self.metadata)["test"]
        self.assertEqual(aligned[EVENT_ID_COLUMN].tolist(), [11, 12, 13, 14])
        np.testing.assert_array_equal(
            aligned[HIGH_RISK_COLUMN].to_numpy(),
            self.metadata[HIGH_RISK_COLUMN].to_numpy(),
        )

    def test_threshold_confusion_counts_and_metrics(self) -> None:
        result = calculate_threshold_metrics(
            np.array([0, 0, 1, 1]),
            np.array([0.1, 0.6, 0.4, 0.9]),
            0.5,
        )
        self.assertEqual(
            (
                result["true_positives"],
                result["false_positives"],
                result["true_negatives"],
                result["false_negatives"],
            ),
            (1, 1, 1, 1),
        )
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["f1"], 0.5)

    def test_threshold_comparison_includes_requested_range(self) -> None:
        frames = {"LSTM": self.predictions}
        table = build_threshold_comparison(frames)
        self.assertEqual(len(table), 19)
        self.assertEqual(table["threshold"].iloc[0], 0.05)
        self.assertEqual(table["threshold"].iloc[-1], 0.95)
        row = table.loc[table["threshold"].eq(0.5)].iloc[0]
        self.assertEqual(row["true_positives"], 1)
        self.assertEqual(row["false_positives"], 1)

    def test_positive_and_negative_probabilities_are_grouped_correctly(self) -> None:
        summary = calculate_probability_summaries({"LSTM": self.predictions})
        positive = summary.loc[summary["actual_class"].eq("high_risk")].iloc[0]
        negative = summary.loc[summary["actual_class"].eq("non_high_risk")].iloc[0]
        self.assertEqual(positive["event_count"], 2)
        self.assertEqual(positive["mean"], 0.65)
        self.assertEqual(negative["event_count"], 2)
        self.assertEqual(negative["mean"], 0.45)

    def test_sequence_aggregation_is_exactly_one_row_per_event(self) -> None:
        features = build_event_sequence_features(self.sequences, self.metadata)
        self.assertEqual(len(features), len(self.metadata))
        self.assertEqual(features[EVENT_ID_COLUMN].nunique(), len(self.metadata))
        event_13 = features.set_index(EVENT_ID_COLUMN).loc[13]
        self.assertEqual(event_13["sequence_length"], 3)
        self.assertEqual(event_13["latest_time_to_tca"], 2.5)
        self.assertEqual(event_13["latest_historical_risk"], -6.0)
        self.assertEqual(event_13["minimum_historical_risk"], -15.0)
        self.assertEqual(event_13["maximum_historical_risk"], -6.0)
        self.assertEqual(event_13["median_cdm_gap_days"], 2.25)

    def test_sequence_aggregation_rejects_ineligible_tca(self) -> None:
        sequences = dict(self.sequences)
        sequences[11] = pd.DataFrame(
            {"time_to_tca": [5.0, 1.99], "risk": [-30.0, -20.0], "x": [1.0, 2.0]}
        )
        with self.assertRaisesRegex(ValueError, "prediction cutoff"):
            build_event_sequence_features(sequences, self.metadata)

    def test_error_table_labels_events_correctly(self) -> None:
        sequence_features = build_event_sequence_features(
            self.sequences, self.metadata
        )
        errors = build_event_error_table(
            {"LSTM": self.predictions}, sequence_features
        )
        categories = errors.set_index(EVENT_ID_COLUMN)["diagnostic_group"].to_dict()
        self.assertEqual(categories, {
            11: "true_negative",
            12: "false_positive",
            13: "false_negative",
            14: "true_positive",
        })

    def test_diagnostic_calculations_are_reproducible(self) -> None:
        first = calculate_probability_summaries({"LSTM": self.predictions})
        second = calculate_probability_summaries({"LSTM": self.predictions.copy()})
        pd.testing.assert_frame_equal(first, second)
        metrics_a = calculate_threshold_metrics(
            self.predictions[HIGH_RISK_COLUMN].to_numpy(),
            self.predictions["predicted_probability_high_risk"].to_numpy(),
            0.5,
        )
        metrics_b = calculate_threshold_metrics(
            self.predictions[HIGH_RISK_COLUMN].to_numpy(),
            self.predictions["predicted_probability_high_risk"].to_numpy(),
            0.5,
        )
        self.assertEqual(metrics_a, metrics_b)


if __name__ == "__main__":
    unittest.main()
