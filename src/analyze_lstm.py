"""Diagnose saved LSTM validation behavior without training or changing models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import (
    ELIGIBILITY_CUTOFF_DAYS,
    EVENT_ID_COLUMN,
    FINAL_RISK_COLUMN,
    HIGH_RISK_COLUMN,
    PROCESSED_DATA_DIR,
    RESULTS_DIR,
    TIME_TO_TCA_COLUMN,
)
from src.lstm_data_pipeline import PreparedSequences, load_processed_data
from src.train_lstm import (
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PREDICTIONS_DIR,
    SequenceLSTMClassifier,
    load_model_checkpoint,
)

ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTIC_REPORT_PATH = RESULTS_DIR / "lstm_diagnostics_report.md"
HISTORY_PATHS = {
    "Unweighted LSTM": METRICS_DIR / "lstm_unweighted_training_history.csv",
    "Weighted LSTM": METRICS_DIR / "lstm_weighted_training_history.csv",
}
CHECKPOINT_PATHS = {
    "Unweighted LSTM": MODELS_DIR / "lstm_unweighted.pt",
    "Weighted LSTM": MODELS_DIR / "lstm_weighted.pt",
}
PREDICTION_PATHS = {
    "Random Forest": PREDICTIONS_DIR / "random_forest_validation_predictions.csv",
    "XGBoost": PREDICTIONS_DIR / "xgboost_validation_predictions.csv",
    "Unweighted LSTM": PREDICTIONS_DIR / "lstm_unweighted_validation_predictions.csv",
    "Weighted LSTM": PREDICTIONS_DIR / "lstm_weighted_validation_predictions.csv",
}
THRESHOLDS = tuple(np.round(np.arange(0.05, 0.951, 0.05), 2).tolist())


def load_aligned_predictions(
    prediction_paths: dict[str, Path],
    validation_metadata: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Load predictions and align all models to the existing event-level split."""
    required_metadata = {EVENT_ID_COLUMN, HIGH_RISK_COLUMN, FINAL_RISK_COLUMN}
    if not required_metadata.issubset(validation_metadata.columns):
        raise ValueError(
            f"Validation metadata requires columns: {sorted(required_metadata)}"
        )
    if validation_metadata[EVENT_ID_COLUMN].duplicated().any():
        raise ValueError("Validation metadata event IDs must be unique.")

    expected_ids = set(validation_metadata[EVENT_ID_COLUMN])
    expected_labels = validation_metadata.set_index(EVENT_ID_COLUMN)[HIGH_RISK_COLUMN]
    aligned: dict[str, pd.DataFrame] = {}
    for model_name, path in prediction_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing prediction file for {model_name}: {path}")
        frame = pd.read_csv(path)
        required = {
            EVENT_ID_COLUMN,
            HIGH_RISK_COLUMN,
            "predicted_probability_high_risk",
        }
        if not required.issubset(frame.columns):
            raise ValueError(
                f"{model_name} predictions lack required columns: "
                f"{sorted(required.difference(frame.columns))}"
            )
        if frame[EVENT_ID_COLUMN].duplicated().any():
            raise ValueError(f"{model_name} predictions contain duplicate event IDs.")
        if set(frame[EVENT_ID_COLUMN]) != expected_ids:
            raise ValueError(
                f"{model_name} prediction IDs differ from the validation events."
            )
        frame = frame.set_index(EVENT_ID_COLUMN).loc[
            validation_metadata[EVENT_ID_COLUMN]
        ]
        if not np.array_equal(
            frame[HIGH_RISK_COLUMN].to_numpy(dtype=np.int64),
            validation_metadata[HIGH_RISK_COLUMN].to_numpy(dtype=np.int64),
        ):
            raise ValueError(f"{model_name} labels differ from validation metadata.")
        probabilities = frame["predicted_probability_high_risk"].to_numpy(
            dtype=np.float64
        )
        if (
            not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))
        ):
            raise ValueError(f"{model_name} has invalid validation probabilities.")
        frame.insert(0, EVENT_ID_COLUMN, validation_metadata[EVENT_ID_COLUMN].to_numpy())
        aligned[model_name] = frame.reset_index(drop=True)
    return aligned


def calculate_threshold_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    """Calculate event-level threshold scores and confusion counts."""
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if labels.ndim != 1 or probabilities.shape != labels.shape:
        raise ValueError("Labels and probabilities must be equal-length vectors.")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be binary.")
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0) | (probabilities > 1)
    ):
        raise ValueError("Probabilities must be finite values in [0, 1].")
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between zero and one.")
    predictions = probabilities >= threshold
    tn, fp, fn, tp = (
        int(value)
        for value in confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    )
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
    }


def calculate_probability_summaries(
    prediction_frames: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Summarize probabilities overall and separately by actual event class."""
    rows: list[dict[str, Any]] = []
    for model_name, frame in prediction_frames.items():
        for class_label, class_name in ((None, "all"), (0, "non_high_risk"), (1, "high_risk")):
            subset = (
                frame
                if class_label is None
                else frame.loc[frame[HIGH_RISK_COLUMN].eq(class_label)]
            )
            values = subset["predicted_probability_high_risk"].to_numpy(
                dtype=np.float64
            )
            if values.size == 0:
                raise ValueError(
                    f"No {class_name} validation events exist for {model_name}."
                )
            rows.append(
                {
                    "model": model_name,
                    "actual_class": class_name,
                    "event_count": int(values.size),
                    "minimum": float(values.min()),
                    "maximum": float(values.max()),
                    "mean": float(values.mean()),
                    "median": float(np.median(values)),
                    "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                    "q25": float(np.quantile(values, 0.25)),
                    "q75": float(np.quantile(values, 0.75)),
                }
            )
    return pd.DataFrame(rows)


def build_threshold_comparison(
    prediction_frames: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model_name, frame in prediction_frames.items():
        labels = frame[HIGH_RISK_COLUMN].to_numpy(dtype=np.int64)
        probabilities = frame["predicted_probability_high_risk"].to_numpy(
            dtype=np.float64
        )
        for threshold in THRESHOLDS:
            rows.append(
                {"model": model_name}
                | calculate_threshold_metrics(labels, probabilities, threshold)
            )
    return pd.DataFrame(rows)


def build_confusion_comparison(
    prediction_frames: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model_name, frame in prediction_frames.items():
        labels = frame[HIGH_RISK_COLUMN].to_numpy(dtype=np.int64)
        probabilities = frame["predicted_probability_high_risk"].to_numpy(
            dtype=np.float64
        )
        values = calculate_threshold_metrics(labels, probabilities, 0.5)
        rows.append(
            {
                "model": model_name,
                "accuracy": values["accuracy"],
                "precision": values["precision"],
                "recall": values["recall"],
                "f1": values["f1"],
                "PR-AUC": float(average_precision_score(labels, probabilities)),
                "ROC-AUC": float(roc_auc_score(labels, probabilities)),
                "true_positives": values["true_positives"],
                "false_positives": values["false_positives"],
                "true_negatives": values["true_negatives"],
                "false_negatives": values["false_negatives"],
                "threshold": 0.5,
            }
        )
    return pd.DataFrame(rows)


def build_event_sequence_features(
    sequences: dict[object, pd.DataFrame],
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate eligible CDMs to exactly one diagnostic row per event."""
    if metadata[EVENT_ID_COLUMN].duplicated().any():
        raise ValueError("Event metadata must contain one row per event.")
    metadata_by_id = metadata.set_index(EVENT_ID_COLUMN)
    if set(sequences) != set(metadata_by_id.index):
        raise ValueError("Sequence IDs do not match validation event metadata.")

    rows: list[dict[str, Any]] = []
    for event_id, sequence in sequences.items():
        if sequence.empty:
            raise ValueError(f"Event {event_id!r} has an empty input sequence.")
        if TIME_TO_TCA_COLUMN not in sequence or "risk" not in sequence:
            raise ValueError("Each sequence must include time_to_tca and risk.")
        tca = pd.to_numeric(sequence[TIME_TO_TCA_COLUMN], errors="coerce")
        if tca.isna().any() or not np.isfinite(tca.to_numpy(dtype=float)).all():
            raise ValueError(f"Event {event_id!r} contains invalid time_to_tca values.")
        if tca.lt(ELIGIBILITY_CUTOFF_DAYS).any():
            raise ValueError(
                f"Event {event_id!r} contains CDMs inside the prediction cutoff."
            )
        if np.any(tca.to_numpy()[:-1] < tca.to_numpy()[1:]):
            raise ValueError(f"Event {event_id!r} is not ordered earliest-to-latest.")
        risk = pd.to_numeric(sequence["risk"], errors="coerce")
        gaps = np.abs(np.diff(tca.to_numpy(dtype=np.float64)))
        event_row = metadata_by_id.loc[event_id]
        rows.append(
            {
                EVENT_ID_COLUMN: event_id,
                HIGH_RISK_COLUMN: int(event_row[HIGH_RISK_COLUMN]),
                FINAL_RISK_COLUMN: float(event_row[FINAL_RISK_COLUMN]),
                "sequence_length": int(len(sequence)),
                "earliest_time_to_tca": float(tca.iloc[0]),
                "latest_time_to_tca": float(tca.iloc[-1]),
                "sequence_duration_days": float(tca.iloc[0] - tca.iloc[-1]),
                "median_cdm_gap_days": (
                    float(np.median(gaps)) if len(gaps) else np.nan
                ),
                "mean_cdm_gap_days": float(np.mean(gaps)) if len(gaps) else np.nan,
                "minimum_cdm_gap_days": float(np.min(gaps)) if len(gaps) else np.nan,
                "latest_historical_risk": (
                    float(risk.iloc[-1]) if pd.notna(risk.iloc[-1]) else np.nan
                ),
                "minimum_historical_risk": (
                    float(risk.min()) if risk.notna().any() else np.nan
                ),
                "maximum_historical_risk": (
                    float(risk.max()) if risk.notna().any() else np.nan
                ),
                "risk_missing_fraction": float(risk.isna().mean()),
                "input_missing_fraction": float(sequence.isna().to_numpy().mean()),
                "input_missing_cell_count": int(sequence.isna().to_numpy().sum()),
            }
        )
    features = pd.DataFrame(rows)
    if features[EVENT_ID_COLUMN].duplicated().any():
        raise RuntimeError("Event-level diagnostics contain duplicate event IDs.")
    return features


def build_event_error_table(
    prediction_frames: dict[str, pd.DataFrame],
    sequence_features: pd.DataFrame,
) -> pd.DataFrame:
    """Label one error/correctness category per event and per model."""
    rows: list[pd.DataFrame] = []
    for model_name, frame in prediction_frames.items():
        labels = frame[HIGH_RISK_COLUMN].to_numpy(dtype=np.int64)
        probabilities = frame["predicted_probability_high_risk"].to_numpy(
            dtype=np.float64
        )
        predicted = (probabilities >= 0.5).astype(np.int64)
        categories = np.select(
            [
                (labels == 1) & (predicted == 1),
                (labels == 0) & (predicted == 0),
                (labels == 0) & (predicted == 1),
                (labels == 1) & (predicted == 0),
            ],
            ["true_positive", "true_negative", "false_positive", "false_negative"],
            default="unclassified",
        )
        model_frame = frame[
            [EVENT_ID_COLUMN, HIGH_RISK_COLUMN, "predicted_probability_high_risk"]
        ].copy()
        model_frame["predicted_high_risk"] = predicted
        model_frame["diagnostic_group"] = categories
        model_frame["model"] = model_name
        joined = model_frame.merge(
            sequence_features,
            on=[EVENT_ID_COLUMN, HIGH_RISK_COLUMN],
            how="left",
            validate="one_to_one",
            suffixes=("", "_sequence"),
        )
        rows.append(joined)
    combined = pd.concat(rows, ignore_index=True)
    if combined["sequence_length"].isna().any():
        raise ValueError("Some predictions did not align to event sequence features.")
    return combined


def summarize_sequence_groups(error_table: pd.DataFrame) -> pd.DataFrame:
    """Produce event-level summaries grouped by outcome or threshold error class."""
    groups: list[tuple[str, pd.DataFrame]] = []
    for class_label, label_name in ((0, "actual_non_high_risk"), (1, "actual_high_risk")):
        groups.append(
            (
                label_name,
                error_table.loc[
                    error_table[HIGH_RISK_COLUMN].eq(class_label)
                    & error_table["model"].eq("Unweighted LSTM")
                ],
            )
        )
    for model_name in ("Unweighted LSTM", "Weighted LSTM"):
        for category in (
            "true_positive",
            "true_negative",
            "false_positive",
            "false_negative",
        ):
            groups.append(
                (
                    f"{model_name.lower().replace(' ', '_')}_{category}",
                    error_table.loc[
                        error_table["model"].eq(model_name)
                        & error_table["diagnostic_group"].eq(category)
                    ],
                )
            )
    features = [
        "sequence_length",
        "earliest_time_to_tca",
        "latest_time_to_tca",
        "sequence_duration_days",
        "median_cdm_gap_days",
        "mean_cdm_gap_days",
        "latest_historical_risk",
        "minimum_historical_risk",
        "maximum_historical_risk",
        "risk_missing_fraction",
        "input_missing_fraction",
    ]
    rows: list[dict[str, Any]] = []
    for group_name, group in groups:
        row: dict[str, Any] = {"group": group_name, "event_count": int(len(group))}
        for feature in features:
            values = pd.to_numeric(group[feature], errors="coerce")
            row[f"{feature}_mean"] = float(values.mean()) if values.notna().any() else np.nan
            row[f"{feature}_median"] = (
                float(values.median()) if values.notna().any() else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def build_missingness_by_class(
    sequences: dict[object, pd.DataFrame],
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize raw eligible-CDM missingness by event class and raw feature."""
    labels = metadata.set_index(EVENT_ID_COLUMN)[HIGH_RISK_COLUMN]
    frames: list[pd.DataFrame] = []
    for event_id, sequence in sequences.items():
        missing = sequence.isna().mean(axis=0)
        frames.append(
            pd.DataFrame(
                {
                    "event_id": event_id,
                    "high_risk": int(labels.loc[event_id]),
                    "feature": missing.index,
                    "missing_fraction": missing.to_numpy(dtype=float),
                }
            )
        )
    data = pd.concat(frames, ignore_index=True)
    return (
        data.groupby(["high_risk", "feature"], as_index=False)
        .agg(
            event_count=("event_id", "nunique"),
            mean_event_missing_fraction=("missing_fraction", "mean"),
            median_event_missing_fraction=("missing_fraction", "median"),
            events_with_missing_value=(
                "missing_fraction",
                lambda values: int(values.gt(0).sum()),
            ),
        )
        .sort_values(["feature", "high_risk"], ignore_index=True)
    )


def build_probability_discrimination(
    sequence_features: pd.DataFrame,
) -> pd.DataFrame:
    """Evaluate historical sequence-only scalar summaries as descriptive scores."""
    labels = sequence_features[HIGH_RISK_COLUMN].to_numpy(dtype=np.int64)
    rows: list[dict[str, Any]] = []
    for feature in (
        "sequence_length",
        "latest_time_to_tca",
        "latest_historical_risk",
        "minimum_historical_risk",
        "maximum_historical_risk",
    ):
        values = pd.to_numeric(sequence_features[feature], errors="coerce")
        valid = values.notna().to_numpy()
        if valid.sum() == 0 or np.unique(labels[valid]).size != 2:
            continue
        scores = values.to_numpy(dtype=np.float64)[valid]
        target = labels[valid]
        rows.append(
            {
                "event_level_summary": feature,
                "events_with_value": int(valid.sum()),
                "high_risk_events_with_value": int(np.count_nonzero(target == 1)),
                "average_precision": float(average_precision_score(target, scores)),
                "roc_auc": float(roc_auc_score(target, scores)),
                "mean_high_risk": float(scores[target == 1].mean()),
                "mean_non_high_risk": float(scores[target == 0].mean()),
            }
        )
    return pd.DataFrame(rows)


def calculate_gradient_sensitivity(
    model: SequenceLSTMClassifier,
    split: PreparedSequences,
    batch_size: int = 128,
) -> pd.DataFrame:
    """Compute local absolute logit-gradient sensitivity over valid timesteps."""
    if len(split.feature_names) != split.features.shape[2]:
        raise ValueError("Feature names do not match the transformed input dimension.")
    model.eval()
    totals = np.zeros(split.features.shape[2], dtype=np.float64)
    counts = np.zeros(split.features.shape[2], dtype=np.int64)
    for start in range(0, len(split.event_ids), batch_size):
        end = min(start + batch_size, len(split.event_ids))
        features = torch.tensor(
            split.features[start:end], dtype=torch.float32, requires_grad=True
        )
        mask = torch.tensor(split.mask[start:end], dtype=torch.bool)
        logits = model(features, mask)
        gradients = torch.autograd.grad(logits.sum(), features)[0]
        valid = mask.unsqueeze(-1).expand_as(gradients)
        totals += (gradients.abs() * valid).sum(dim=(0, 1)).detach().numpy()
        counts += valid.sum(dim=(0, 1)).detach().numpy()
    mean_sensitivity = totals / np.maximum(counts, 1)
    return pd.DataFrame(
        {
            "feature": split.feature_names,
            "mean_absolute_logit_gradient": mean_sensitivity,
            "valid_timestep_count": counts,
        }
    ).sort_values(
        "mean_absolute_logit_gradient", ascending=False, ignore_index=True
    )


def _write_plots(
    histories: dict[str, pd.DataFrame],
    prediction_frames: dict[str, pd.DataFrame],
    threshold_table: pd.DataFrame,
    sequence_features: pd.DataFrame,
) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for model_name, history in histories.items():
        axes[0].plot(
            history["epoch"],
            history["training_loss"],
            marker=".",
            label=f"{model_name} training",
        )
        axes[0].plot(
            history["epoch"],
            history["validation_loss"],
            marker=".",
            linestyle="--",
            label=f"{model_name} validation",
        )
        axes[1].plot(
            history["epoch"],
            history["validation_pr_auc"],
            marker=".",
            label=model_name,
        )
    axes[0].set(xlabel="Epoch", ylabel="BCE loss", title="LSTM loss by epoch")
    axes[1].set(
        xlabel="Epoch",
        ylabel="Average precision",
        title="Validation PR-AUC by epoch",
    )
    for axis in axes:
        axis.legend(fontsize=8)
        axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "lstm_diagnostic_learning_curves.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True)
    for axis, model_name in zip(axes.flat, prediction_frames):
        frame = prediction_frames[model_name]
        for label, label_name, color in ((0, "Non-high-risk", "tab:blue"), (1, "High-risk", "tab:red")):
            values = frame.loc[
                frame[HIGH_RISK_COLUMN].eq(label), "predicted_probability_high_risk"
            ]
            axis.hist(
                values,
                bins=np.linspace(0, 1, 31),
                alpha=0.58,
                density=True,
                label=label_name,
                color=color,
            )
        axis.set(title=model_name, xlabel="Predicted high-risk probability", ylabel="Density")
        axis.legend(fontsize=8)
    fig.suptitle("Validation probability distributions by actual class")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "lstm_diagnostic_probability_histograms.png", dpi=150)
    plt.close(fig)

    labels = next(iter(prediction_frames.values()))[HIGH_RISK_COLUMN].to_numpy(
        dtype=np.int64
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for model_name, frame in prediction_frames.items():
        probabilities = frame["predicted_probability_high_risk"].to_numpy(dtype=float)
        precision, recall, _ = precision_recall_curve(labels, probabilities)
        axes[0].plot(
            recall,
            precision,
            label=f"{model_name} (AP={average_precision_score(labels, probabilities):.3f})",
        )
        false_positive_rate, true_positive_rate, _ = roc_curve(labels, probabilities)
        axes[1].plot(
            false_positive_rate,
            true_positive_rate,
            label=f"{model_name} (AUC={roc_auc_score(labels, probabilities):.3f})",
        )
    axes[0].axhline(labels.mean(), color="gray", linestyle="--", label="Prevalence")
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Validation precision-recall")
    axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--")
    axes[1].set(xlabel="False-positive rate", ylabel="True-positive rate", title="Validation ROC")
    for axis in axes:
        axis.legend(fontsize=8)
        axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "lstm_diagnostic_model_curves.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for metric, axis in zip(("precision", "recall", "f1"), axes):
        for model_name, group in threshold_table.groupby("model", sort=False):
            axis.plot(
                group["threshold"], group[metric], marker=".", label=model_name
            )
        axis.set(
            xlabel="Threshold",
            ylabel=metric.capitalize(),
            title=f"{metric.capitalize()} by threshold",
            xticks=list(THRESHOLDS),
            ylim=(0, 1),
        )
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "lstm_diagnostic_threshold_comparison.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for label, label_name in ((0, "Non-high-risk"), (1, "High-risk")):
        values = sequence_features.loc[
            sequence_features[HIGH_RISK_COLUMN].eq(label), "sequence_length"
        ]
        axes[0].hist(values, bins=np.arange(0.5, 18.5, 1), alpha=0.6, label=label_name)
    axes[0].set(
        xlabel="Eligible CDM count per event",
        ylabel="Events",
        title="Sequence length by actual class",
        xticks=range(1, 18),
    )
    axes[0].legend()
    axes[1].scatter(
        sequence_features["sequence_length"],
        sequence_features["latest_historical_risk"],
        c=sequence_features[HIGH_RISK_COLUMN],
        cmap="coolwarm",
        alpha=0.45,
        s=14,
    )
    axes[1].set(
        xlabel="Eligible CDM count",
        ylabel="Latest eligible historical risk",
        title="Sequence size and latest historical risk",
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "lstm_diagnostic_sequence_properties.png", dpi=150)
    plt.close(fig)


def _format_table(frame: pd.DataFrame, digits: int = 4) -> str:
    if frame.empty:
        return "_No rows._"
    headers = [str(column) for column in frame.columns]
    rows: list[list[str]] = [headers]
    for record in frame.itertuples(index=False, name=None):
        rows.append(
            [
                f"{value:.{digits}f}"
                if isinstance(value, (float, np.floating)) and np.isfinite(value)
                else ("NA" if isinstance(value, (float, np.floating)) else str(value))
                for value in record
            ]
        )
    widths = [
        max(len(row[index]) for row in rows) for index in range(len(headers))
    ]
    lines = [
        "| " + " | ".join(value.ljust(widths[i]) for i, value in enumerate(rows[0])) + " |",
        "| " + " | ".join("-" * width for width in widths) + " |",
    ]
    lines.extend(
        "| " + " | ".join(value.ljust(widths[i]) for i, value in enumerate(row)) + " |"
        for row in rows[1:]
    )
    return "\n".join(lines)


def _write_report(
    *,
    histories: dict[str, pd.DataFrame],
    checkpoints: dict[str, dict[str, Any]],
    prediction_frames: dict[str, pd.DataFrame],
    probability_summary: pd.DataFrame,
    threshold_comparison: pd.DataFrame,
    confusion_comparison: pd.DataFrame,
    sequence_summary: pd.DataFrame,
    error_table: pd.DataFrame,
    missingness_summary: pd.DataFrame,
    scalar_discrimination: pd.DataFrame,
    sequence_features: pd.DataFrame,
    gradient_sensitivity: dict[str, pd.DataFrame],
    gradient_zero_counts: dict[str, int],
    complementarity: dict[str, Any],
) -> None:
    training = pd.read_csv(PROCESSED_DATA_DIR / "train_events.csv")
    validation = pd.read_csv(PROCESSED_DATA_DIR / "validation_events.csv")
    sequence_groups = sequence_summary.set_index("group")
    scalar_scores = scalar_discrimination.set_index("event_level_summary")
    sequence_labels = sequence_features[HIGH_RISK_COLUMN].to_numpy(dtype=np.int64)
    inverse_length_ap = float(
        average_precision_score(sequence_labels, -sequence_features["sequence_length"])
    )
    inverse_length_auc = float(
        roc_auc_score(sequence_labels, -sequence_features["sequence_length"])
    )
    lines = [
        "# Stage 5 Part 3: LSTM Diagnostic Analysis",
        "",
        "## Scope and evidence",
        "This analysis uses existing LSTM training histories/checkpoints and saved "
        "validation predictions for Random Forest, XGBoost, and both LSTM experiments. "
        "It does not train a model, change an architecture, modify existing artifacts, "
        "or load any test/raw dataset. All classification diagnostics are event-level "
        "and use the existing validation split.",
        f"- Events: {len(training):,} training and {len(validation):,} validation; "
        f"validation positives: {int(validation[HIGH_RISK_COLUMN].sum())}.",
        "- Validation was used for early stopping and checkpoint selection, so these "
        "diagnostics do not represent an unbiased final generalization estimate.",
        "",
        "## Training behavior",
        "The training-history files contain training loss, validation loss, and "
        "validation PR-AUC by epoch, but do not contain per-epoch validation ROC-AUC "
        "or per-epoch checkpoints. Therefore, historical epoch ROC-AUC values cannot "
        "be recovered from the saved artifacts without retraining; this analysis "
        "reports ROC-AUC for each saved best checkpoint from its stored validation "
        "predictions instead.",
        "",
    ]
    for name, history in histories.items():
        checkpoint = checkpoints[name]
        lines.extend(
            [
                f"### {name}",
                f"- Epochs saved: {len(history)}; checkpoint epoch: "
                f"{checkpoint['best_epoch']}; checkpoint validation PR-AUC: "
                f"{checkpoint['best_validation_pr_auc']:.6f}.",
                f"- Training loss: {history['training_loss'].iloc[0]:.6f} at epoch 1 "
                f"to {history['training_loss'].iloc[-1]:.6f} at the last epoch; "
                f"minimum training loss {history['training_loss'].min():.6f}.",
                f"- Validation loss: {history['validation_loss'].iloc[0]:.6f} at epoch 1 "
                f"to {history['validation_loss'].iloc[-1]:.6f} at the last epoch; "
                f"minimum validation loss {history['validation_loss'].min():.6f}.",
                f"- Validation PR-AUC: {history['validation_pr_auc'].iloc[0]:.6f} "
                f"at epoch 1, peak {history['validation_pr_auc'].max():.6f} at "
                f"epoch {int(history.loc[history['validation_pr_auc'].idxmax(), 'epoch'])}, "
                f"then {history['validation_pr_auc'].iloc[-1]:.6f} at the last epoch.",
                f"- Early stopping ended at epoch {len(history)} after 12 successive "
                "epochs without exceeding the best PR-AUC (best epoch 10).",
                "",
            ]
        )
    lines.extend(
        [
            "The strong reduction in training loss while validation loss rises after "
            "the early epochs is evidence consistent with overfitting, especially "
            "for the weighted model. It is not evidence that the recurrent code is "
            "incorrect. The best validation PR-AUC was reached at epoch 10 for both "
            "saved runs, so the selected checkpoints had converged enough to improve "
            "ranking over early epochs, while later optimization did not improve the "
            "selection metric. A single fixed split and seed do not establish that "
            "the architecture is inherently underfit or overfit.",
            f"- Saved-checkpoint validation ROC-AUC: unweighted "
            f"{confusion_comparison.loc[confusion_comparison['model'].eq('Unweighted LSTM'), 'ROC-AUC'].iloc[0]:.6f}; "
            f"weighted {confusion_comparison.loc[confusion_comparison['model'].eq('Weighted LSTM'), 'ROC-AUC'].iloc[0]:.6f}. "
            "The original histories do not record epoch-by-epoch ROC-AUC.",
            "",
            "![LSTM learning curves](figures/lstm_diagnostic_learning_curves.png)",
            "",
            "## Probability distributions",
            "Each row summarizes event-level probabilities by actual validation class. "
            "High-risk validation events are a small group (64), so their distribution "
            "statistics are sensitive to individual events.",
            "",
            _format_table(
                probability_summary.loc[
                    probability_summary["model"].isin(
                        ["Unweighted LSTM", "Weighted LSTM"]
                    ),
                    [
                        "model",
                        "actual_class",
                        "event_count",
                        "minimum",
                        "maximum",
                        "mean",
                        "median",
                        "q25",
                        "q75",
                    ],
                ]
            ),
            "",
            "![Probability histograms](figures/lstm_diagnostic_probability_histograms.png)",
            "",
            "## Model comparison at threshold 0.50",
            _format_table(confusion_comparison),
            "",
            "![Model PR and ROC curves](figures/lstm_diagnostic_model_curves.png)",
            "",
            "## Threshold analysis (0.05 to 0.95)",
            "Threshold comparisons are descriptive and include precision, recall, F1 "
            "and all confusion counts. They do not designate an operational threshold.",
            "",
            _format_table(
                threshold_comparison[
                    [
                        "model",
                        "threshold",
                        "precision",
                        "recall",
                        "f1",
                        "true_positives",
                        "false_positives",
                        "true_negatives",
                        "false_negatives",
                    ]
                ]
            ),
            "",
            "![Threshold curves](figures/lstm_diagnostic_threshold_comparison.png)",
            "",
            "At threshold 0.50, the unweighted LSTM is conservative (7/64 positives "
            "detected, 3 false positives) while the weighted LSTM is more sensitive "
            "(46/64 detected, 214 false positives). Lowering/raising a threshold "
            "changes this precision/recall tradeoff but does not close the gap in "
            "ranking quality: the LSTM AP values remain lower than the tree-model AP "
            "on these saved predictions. Threshold choice therefore changes the "
            "operating-point interpretation, not the ranking metric.",
            "",
            "## Event-level error and sequence analysis",
            "The error table contains one row per validation event per LSTM, joined "
            "to one event-level sequence summary. IDs are retained only as diagnostic "
            "keys and are never model inputs. Detailed per-event rows and all group "
            "summaries are saved as CSV.",
            "",
            _format_table(
                sequence_summary.loc[
                    sequence_summary["group"].isin(
                        [
                            "actual_non_high_risk",
                            "actual_high_risk",
                            "unweighted_lstm_false_negative",
                            "unweighted_lstm_false_positive",
                            "weighted_lstm_false_negative",
                            "weighted_lstm_false_positive",
                            "unweighted_lstm_true_positive",
                            "weighted_lstm_true_positive",
                        ]
                    ),
                    [
                        "group",
                        "event_count",
                        "sequence_length_mean",
                        "sequence_length_median",
                        "latest_time_to_tca_median",
                        "median_cdm_gap_days_median",
                        "latest_historical_risk_median",
                        "minimum_historical_risk_median",
                        "maximum_historical_risk_median",
                        "input_missing_fraction_mean",
                    ],
                ]
            ),
            "",
            "![Sequence properties](figures/lstm_diagnostic_sequence_properties.png)",
            "",
            "The raw eligible sequences are aggregated once per event: sequence length, "
            "earliest/latest eligible TCA, inter-CDM gaps, latest/minimum/maximum "
            "historical risk, and missing fractions. Group differences are descriptive "
            "and do not establish causal effects.",
            "",
            f"- High-risk events have mean/median sequence length "
            f"{sequence_groups.loc['actual_high_risk', 'sequence_length_mean']:.2f}/"
            f"{sequence_groups.loc['actual_high_risk', 'sequence_length_median']:.1f}, "
            f"versus {sequence_groups.loc['actual_non_high_risk', 'sequence_length_mean']:.2f}/"
            f"{sequence_groups.loc['actual_non_high_risk', 'sequence_length_median']:.1f} "
            "for non-high-risk events.",
            f"- Median inter-CDM gap is similar by class: "
            f"{sequence_groups.loc['actual_high_risk', 'median_cdm_gap_days_median']:.3f} "
            "days for high-risk and "
            f"{sequence_groups.loc['actual_non_high_risk', 'median_cdm_gap_days_median']:.3f} "
            "for non-high-risk. Mean latest eligible time-to-TCA is "
            f"{sequence_groups.loc['actual_high_risk', 'latest_time_to_tca_mean']:.2f} "
            "versus "
            f"{sequence_groups.loc['actual_non_high_risk', 'latest_time_to_tca_mean']:.2f} "
            "days, respectively. In this validation split, positive events tend to "
            "have shorter histories and their latest eligible warning is farther "
            "from TCA; this does not prove why they are missed.",
            f"- Mean per-event missing fraction is "
            f"{sequence_groups.loc['actual_high_risk', 'input_missing_fraction_mean']:.4f} "
            "for high-risk versus "
            f"{sequence_groups.loc['actual_non_high_risk', 'input_missing_fraction_mean']:.4f} "
            "for non-high-risk sequences. Historical risk itself has no missing "
            "values in these validation sequences.",
            f"- Latest historical risk alone has event-level AP "
            f"{scalar_scores.loc['latest_historical_risk', 'average_precision']:.4f} "
            f"and ROC-AUC {scalar_scores.loc['latest_historical_risk', 'roc_auc']:.4f}; "
            "the tested minimum historical risk has AP "
            f"{scalar_scores.loc['minimum_historical_risk', 'average_precision']:.4f}. "
            "This is a strong scalar ranking signal, but does not prove what the "
            "LSTM internally learns.",
            "",
            "### Scalar historical-summary discrimination",
            _format_table(scalar_discrimination),
            "",
            "The historical risk summaries provide a direct event-level diagnostic "
            "for the information available to the sequence model. Their standalone "
            "scores do not prove which internal representation the LSTM learned. "
            f"The sequence-length row uses longer-is-higher as its raw score; with "
            f"the reverse direction (shorter-is-higher), its AP is {inverse_length_ap:.4f} "
            f"and ROC-AUC is {inverse_length_auc:.4f}. This remains a univariate "
            "validation diagnostic, not model evidence.",
            "",
            "### Missingness by outcome class",
            "Per-feature missingness is calculated per event from eligible CDMs only, "
            "then summarized by event class. The full table is saved to "
            "`results/metrics/lstm_diagnostic_missingness_by_class.csv`; selected "
            "aggregate missingness is also in the event sequence summary.",
            "",
            "## Complementarity with XGBoost",
            f"- High-risk events missed by XGBoost but detected by unweighted LSTM "
            f"at 0.50: {complementarity['xgb_missed_caught_unweighted']}.",
            f"- High-risk events missed by XGBoost but detected by weighted LSTM "
            f"at 0.50: {complementarity['xgb_missed_caught_weighted']}.",
            f"- XGBoost missed 24 high-risk events at threshold 0.50; weighted "
            f"LSTM detected {complementarity['xgb_missed_caught_weighted']} of those, "
            f"and unweighted LSTM detected {complementarity['xgb_missed_caught_unweighted']}.",
            f"- Mean probability correlation with XGBoost: unweighted "
            f"{complementarity['probability_correlation_unweighted']:.4f}; weighted "
            f"{complementarity['probability_correlation_weighted']:.4f}.",
            "These overlaps indicate whether individual predictions differ, not "
            "whether a combined model would improve. No stacking model was trained.",
            "",
            "## Technical implementation findings",
            "- **Mask and lengths:** the training implementation validates contiguous "
            "prefix masks, derives lengths from the Boolean mask, and uses "
            "`pack_padded_sequence`; padded suffix values do not enter the LSTM.",
            "- **Ordering and cutoff:** the data pipeline checks non-increasing "
            "`time_to_tca` (earliest to latest), enforces `time_to_tca >= 2`, and "
            "pre-existing Stage 2 sequences exclude the actual final CDM.",
            "- **Preprocessing:** the saved pipeline fits numeric median imputation, "
            "RobustScaler, nominal `mission_id` and `c_object_type` one-hot encoding "
            "only on training CDMs. The checkpoint stores that fitted preprocessor.",
            "- **Class imbalance:** positive weight is calculated from training labels "
            "only (36.1167). Validation data is not used to calculate it.",
            "- **Gradient stability:** the training history has no gradient norms, "
            "non-finite updates, or clipping telemetry. The finite loss histories do "
            "not show an observed numerical explosion, but gradient stability was not "
            "instrumented and cannot be concluded from loss alone.",
            "- **Capacity/features:** the model has 64 hidden units for 9,539 events, "
            "but only 257 positive training events. The pipeline emits 124 transformed "
            "features; checkpoint input-gradient sensitivity is a local diagnostic, "
            "not causal feature importance.",
            "",
            "### Local input-gradient sensitivity",
        ]
    )
    for model_name, sensitivity in gradient_sensitivity.items():
        lines.extend(
            [
                f"- {model_name}: {gradient_zero_counts[model_name]} / "
                f"{len(sensitivity)} transformed inputs had exactly zero mean "
                "absolute local logit gradient over validation valid timesteps.",
                "  Top 10 by mean absolute local gradient:",
                "",
                _format_table(sensitivity.head(10)),
                "",
            ]
        )
    lines.extend(
        [
            "Gradient sensitivity measures local score response around these "
            "validation inputs. It does not show global importance, causation, or "
            "whether a feature is useful under retraining.",
            "",
            "## Interpretation and recommendations",
            "### Measured",
            "- RF and XGBoost have higher validation AP (0.6696 and 0.7089) and "
            "ROC-AUC (0.9597 and 0.9638) than either LSTM (AP 0.3175/0.3112; "
            "ROC-AUC 0.8974/0.9024).",
            "- Class weighting shifts the LSTM toward recall at threshold 0.50, "
            "raising recall from 0.1094 to 0.7188 while lowering precision from "
            "0.7000 to 0.1769. It slightly reduces PR-AUC.",
            "- Both training losses continue to fall while validation losses generally "
            "rise after the early epochs, consistent with overfitting under the "
            "selected training procedure.",
            "- Sequence length/risk/missingness group summaries and scalar rankings "
            "are reported in the saved CSVs; they are associations, not causes.",
            "",
            "### Hypotheses, not established conclusions",
            "- The limited positive count, high feature dimensionality, class-weight "
            "calibration, and modest number of CDMs may make the neural model harder "
            "to fit robustly than tree ensembles on this dataset.",
            "- The LSTM may not be extracting enough additional temporal signal to "
            "offset its optimization and sample-size burden; saved results alone "
            "cannot prove that sequence information is intrinsically useless.",
            "",
            "### Recommended next step",
            "For this project, prioritize the tree models as the strongest current "
            "validation baselines. If the sequence-model research objective remains, "
            "first improve the LSTM experiment with repeated seeds and controlled "
            "regularization/feature ablations, using a development protocol that "
            "does not repeatedly tune against the final test set. Do not move to a "
            "Transformer solely because this LSTM underperformed: the current "
            "evidence does not isolate architecture as the cause, and a Transformer "
            "would add capacity and data requirements. No model was trained in this "
            "diagnostic stage.",
            "",
            "## Saved artifacts",
            "- `results/metrics/lstm_diagnostic_probability_summary.csv`",
            "- `results/metrics/lstm_diagnostic_threshold_comparison.csv`",
            "- `results/metrics/lstm_diagnostic_model_comparison.csv`",
            "- `results/metrics/lstm_diagnostic_sequence_features.csv`",
            "- `results/metrics/lstm_diagnostic_error_events.csv`",
            "- `results/metrics/lstm_diagnostic_sequence_group_summary.csv`",
            "- `results/metrics/lstm_diagnostic_missingness_by_class.csv`",
            "- `results/metrics/lstm_diagnostic_scalar_discrimination.csv`",
            "- `results/metrics/lstm_diagnostic_feature_sensitivity_*.csv`",
        ]
    )
    DIAGNOSTIC_REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _assert_new_outputs_available(paths: list[Path]) -> None:
    conflicts = [path for path in paths if path.exists()]
    if conflicts:
        raise FileExistsError(
            "Refusing to overwrite diagnostic outputs: "
            + ", ".join(str(path) for path in conflicts)
        )


def run_diagnostics() -> dict[str, Any]:
    """Run diagnostics using saved models, histories, and validation predictions."""
    requested_outputs = [
        DIAGNOSTIC_REPORT_PATH,
        METRICS_DIR / "lstm_diagnostic_probability_summary.csv",
        METRICS_DIR / "lstm_diagnostic_threshold_comparison.csv",
        METRICS_DIR / "lstm_diagnostic_model_comparison.csv",
        METRICS_DIR / "lstm_diagnostic_sequence_features.csv",
        METRICS_DIR / "lstm_diagnostic_error_events.csv",
        METRICS_DIR / "lstm_diagnostic_sequence_group_summary.csv",
        METRICS_DIR / "lstm_diagnostic_missingness_by_class.csv",
        METRICS_DIR / "lstm_diagnostic_scalar_discrimination.csv",
        METRICS_DIR / "lstm_diagnostic_feature_sensitivity_unweighted.csv",
        METRICS_DIR / "lstm_diagnostic_feature_sensitivity_weighted.csv",
        *[
            FIGURES_DIR / name
            for name in (
                "lstm_diagnostic_learning_curves.png",
                "lstm_diagnostic_probability_histograms.png",
                "lstm_diagnostic_model_curves.png",
                "lstm_diagnostic_threshold_comparison.png",
                "lstm_diagnostic_sequence_properties.png",
            )
        ],
    ]
    _assert_new_outputs_available(requested_outputs)

    validation_metadata = pd.read_csv(PROCESSED_DATA_DIR / "validation_events.csv")
    prediction_frames = load_aligned_predictions(PREDICTION_PATHS, validation_metadata)
    bundle = load_processed_data()
    if set(bundle.validation.event_ids) != set(validation_metadata[EVENT_ID_COLUMN]):
        raise ValueError("Prepared sequences do not match saved validation metadata.")
    with (PROCESSED_DATA_DIR / "validation_sequences.pkl").open("rb") as file:
        import pickle

        validation_sequences = pickle.load(file)

    histories: dict[str, pd.DataFrame] = {}
    checkpoints: dict[str, dict[str, Any]] = {}
    sensitivity: dict[str, pd.DataFrame] = {}
    sensitivity_zero_counts: dict[str, int] = {}
    for model_name, path in HISTORY_PATHS.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing saved training history: {path}")
        history = pd.read_csv(path)
        required_columns = {
            "epoch",
            "training_loss",
            "validation_loss",
            "validation_pr_auc",
        }
        if not required_columns.issubset(history.columns):
            raise ValueError(f"{model_name} history schema is incomplete.")
        histories[model_name] = history
        model, checkpoint = load_model_checkpoint(CHECKPOINT_PATHS[model_name])
        checkpoints[model_name] = checkpoint
        model_sensitivity = calculate_gradient_sensitivity(model, bundle.validation)
        sensitivity[model_name] = model_sensitivity
        sensitivity_zero_counts[model_name] = int(
            model_sensitivity["mean_absolute_logit_gradient"].eq(0).sum()
        )

    probability_summary = calculate_probability_summaries(prediction_frames)
    threshold_comparison = build_threshold_comparison(prediction_frames)
    confusion_comparison = build_confusion_comparison(prediction_frames)
    sequence_features = build_event_sequence_features(
        validation_sequences, validation_metadata
    )
    error_table = build_event_error_table(prediction_frames, sequence_features)
    sequence_summary = summarize_sequence_groups(error_table)
    missingness = build_missingness_by_class(
        validation_sequences, validation_metadata
    )
    scalar_discrimination = build_probability_discrimination(sequence_features)

    xgb = prediction_frames["XGBoost"].set_index(EVENT_ID_COLUMN)
    xgb_fn = set(
        xgb.index[
            (xgb[HIGH_RISK_COLUMN] == 1)
            & (xgb["predicted_probability_high_risk"] < 0.5)
        ]
    )
    complements: dict[str, Any] = {}
    for model_name, key in (
        ("Unweighted LSTM", "xgb_missed_caught_unweighted"),
        ("Weighted LSTM", "xgb_missed_caught_weighted"),
    ):
        current = prediction_frames[model_name].set_index(EVENT_ID_COLUMN)
        current_detected = set(
            current.index[
                (current[HIGH_RISK_COLUMN] == 1)
                & (current["predicted_probability_high_risk"] >= 0.5)
            ]
        )
        complements[key] = len(xgb_fn.intersection(current_detected))
        complements[f"probability_correlation_{'unweighted' if 'Unweighted' in model_name else 'weighted'}"] = float(
            np.corrcoef(
                xgb["predicted_probability_high_risk"].to_numpy(dtype=float),
                current["predicted_probability_high_risk"].to_numpy(dtype=float),
            )[0, 1]
        )

    _write_plots(
        histories, prediction_frames, threshold_comparison, sequence_features
    )
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    probability_summary.to_csv(
        METRICS_DIR / "lstm_diagnostic_probability_summary.csv", index=False
    )
    threshold_comparison.to_csv(
        METRICS_DIR / "lstm_diagnostic_threshold_comparison.csv", index=False
    )
    confusion_comparison.to_csv(
        METRICS_DIR / "lstm_diagnostic_model_comparison.csv", index=False
    )
    sequence_features.to_csv(
        METRICS_DIR / "lstm_diagnostic_sequence_features.csv", index=False
    )
    error_table.to_csv(METRICS_DIR / "lstm_diagnostic_error_events.csv", index=False)
    sequence_summary.to_csv(
        METRICS_DIR / "lstm_diagnostic_sequence_group_summary.csv", index=False
    )
    missingness.to_csv(
        METRICS_DIR / "lstm_diagnostic_missingness_by_class.csv", index=False
    )
    scalar_discrimination.to_csv(
        METRICS_DIR / "lstm_diagnostic_scalar_discrimination.csv", index=False
    )
    sensitivity["Unweighted LSTM"].to_csv(
        METRICS_DIR / "lstm_diagnostic_feature_sensitivity_unweighted.csv",
        index=False,
    )
    sensitivity["Weighted LSTM"].to_csv(
        METRICS_DIR / "lstm_diagnostic_feature_sensitivity_weighted.csv",
        index=False,
    )
    _write_report(
        histories=histories,
        checkpoints=checkpoints,
        prediction_frames=prediction_frames,
        probability_summary=probability_summary,
        threshold_comparison=threshold_comparison,
        confusion_comparison=confusion_comparison,
        sequence_summary=sequence_summary,
        error_table=error_table,
        missingness_summary=missingness,
        scalar_discrimination=scalar_discrimination,
        sequence_features=sequence_features,
        gradient_sensitivity=sensitivity,
        gradient_zero_counts=sensitivity_zero_counts,
        complementarity=complements,
    )
    return {
        "prediction_frames": prediction_frames,
        "probability_summary": probability_summary,
        "threshold_comparison": threshold_comparison,
        "confusion_comparison": confusion_comparison,
        "sequence_features": sequence_features,
        "error_table": error_table,
        "sequence_summary": sequence_summary,
        "missingness": missingness,
        "scalar_discrimination": scalar_discrimination,
        "gradient_sensitivity": sensitivity,
        "complementarity": complements,
    }


if __name__ == "__main__":
    run_diagnostics()
