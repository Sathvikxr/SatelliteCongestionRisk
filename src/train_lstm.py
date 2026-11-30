"""Train and evaluate weighted and unweighted Stage 5 LSTM classifiers."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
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
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, TensorDataset

from src.config import EVENT_ID_COLUMN, FINAL_RISK_COLUMN, HIGH_RISK_COLUMN, RESULTS_DIR
from src.lstm_data_pipeline import (
    LSTMDataBundle,
    PreparedSequences,
    load_processed_data,
)

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
METRICS_DIR = RESULTS_DIR / "metrics"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
FIGURES_DIR = RESULTS_DIR / "figures"
REPORT_PATH = RESULTS_DIR / "lstm_report.md"
THRESHOLDS = (0.10, 0.20, 0.30, 0.40, 0.50)


@dataclass(frozen=True)
class TrainingConfig:
    hidden_size: int = 64
    num_layers: int = 1
    head_dropout: float = 0.2
    learning_rate: float = 0.001
    batch_size: int = 64
    max_epochs: int = 100
    patience: int = 12
    seed: int = 42
    num_threads: int = 4


@dataclass
class TrainingResult:
    model: "SequenceLSTMClassifier"
    history: pd.DataFrame
    best_epoch: int
    best_validation_pr_auc: float
    best_validation_loss: float


class SequenceLSTMClassifier(nn.Module):
    """Single-layer LSTM that excludes padded timesteps with packed sequences."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        head_dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if input_size < 1 or hidden_size < 1 or num_layers != 1:
            raise ValueError("A positive input/hidden size and one LSTM layer are required.")
        if not 0 <= head_dropout < 1:
            raise ValueError("head_dropout must be in [0, 1).")
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.dropout = nn.Dropout(head_dropout)
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3:
            raise ValueError("features must have shape (batch, sequence, features).")
        if features.shape[-1] != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} input features, got {features.shape[-1]}."
            )
        if mask.shape != features.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("mask must be a Boolean tensor matching batch and time.")
        lengths = mask.sum(dim=1)
        if torch.any(lengths == 0):
            raise ValueError("Every event must contain at least one valid timestep.")
        prefix_mask = (
            torch.arange(mask.shape[1], device=mask.device).unsqueeze(0)
            < lengths.unsqueeze(1)
        )
        if not torch.equal(mask, prefix_mask):
            raise ValueError("Mask must mark valid timesteps as a contiguous prefix.")

        packed = pack_padded_sequence(
            features,
            lengths.to(device="cpu"),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden, _) = self.lstm(packed)
        return self.classifier(self.dropout(hidden[-1])).squeeze(-1)


def set_reproducible_seed(seed: int, num_threads: int = 4) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(max(1, num_threads))


def calculate_positive_class_weight(labels: np.ndarray) -> float:
    labels = np.asarray(labels)
    if labels.ndim != 1 or not np.isin(labels, [0, 1]).all():
        raise ValueError("Training labels must be a one-dimensional binary array.")
    positives = int(np.count_nonzero(labels == 1))
    negatives = int(np.count_nonzero(labels == 0))
    if positives == 0:
        raise ValueError("Cannot calculate pos_weight without positive training events.")
    if negatives == 0:
        raise ValueError("Cannot calculate pos_weight without negative training events.")
    return negatives / positives


def _validate_prepared_split(split: PreparedSequences, name: str) -> None:
    if split.features.ndim != 3:
        raise ValueError(f"{name} features must have three dimensions.")
    if split.mask.shape != split.features.shape[:2]:
        raise ValueError(f"{name} mask shape does not match features.")
    if split.mask.dtype != np.bool_:
        raise ValueError(f"{name} mask must be Boolean.")
    if split.labels.shape != (split.features.shape[0],):
        raise ValueError(f"{name} labels do not match event count.")
    if len(split.event_ids) != split.features.shape[0]:
        raise ValueError(f"{name} IDs do not match event count.")
    forbidden_names = {EVENT_ID_COLUMN, FINAL_RISK_COLUMN, HIGH_RISK_COLUMN}
    leaked_names = [
        feature_name
        for feature_name in split.feature_names
        if feature_name.split("__")[-1] in forbidden_names
    ]
    if leaked_names:
        raise ValueError(
            f"{name} feature schema contains identity or target fields: {leaked_names}"
        )
    if not np.isin(split.labels, [0, 1]).all():
        raise ValueError(f"{name} labels must be binary.")
    if not np.isfinite(split.features).all():
        raise ValueError(f"{name} features contain non-finite values.")
    lengths = split.mask.sum(axis=1)
    if np.any(lengths == 0):
        raise ValueError(f"{name} contains an event with no valid CDM.")
    expected_mask = np.arange(split.mask.shape[1])[None, :] < lengths[:, None]
    if not np.array_equal(split.mask, expected_mask):
        raise ValueError(f"{name} mask must mark right-padded valid prefixes.")


def _as_tensor_dataset(split: PreparedSequences) -> TensorDataset:
    _validate_prepared_split(split, "Prepared")
    return TensorDataset(
        torch.from_numpy(np.ascontiguousarray(split.features, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(split.mask, dtype=np.bool_)),
        torch.from_numpy(np.ascontiguousarray(split.labels, dtype=np.float32)),
    )


def evaluate_epoch(
    model: SequenceLSTMClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device | str = "cpu",
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Evaluate without gradients and return loss, AP, labels, and probabilities."""
    model.eval()
    all_labels: list[np.ndarray] = []
    all_probabilities: list[np.ndarray] = []
    total_loss = 0.0
    total_events = 0
    with torch.no_grad():
        for features, mask, labels in loader:
            features = features.to(device)
            mask = mask.to(device)
            labels = labels.to(device)
            logits = model(features, mask)
            loss = criterion(logits, labels)
            batch_size = labels.shape[0]
            total_loss += float(loss.item()) * batch_size
            total_events += batch_size
            all_labels.append(labels.cpu().numpy().astype(np.int64))
            all_probabilities.append(torch.sigmoid(logits).cpu().numpy())

    if total_events == 0:
        raise ValueError("Cannot evaluate an empty dataset.")
    labels_array = np.concatenate(all_labels)
    probabilities = np.concatenate(all_probabilities)
    if np.unique(labels_array).size != 2:
        raise ValueError(
            "Validation PR-AUC requires both classes; validation metrics cannot "
            "be calculated for a one-class validation set."
        )
    pr_auc = float(average_precision_score(labels_array, probabilities))
    if not np.isfinite(pr_auc):
        raise ValueError("Validation PR-AUC was non-finite; early stopping is undefined.")
    return total_loss / total_events, pr_auc, labels_array, probabilities


def train_experiment(
    training: PreparedSequences,
    validation: PreparedSequences,
    *,
    weighted: bool,
    config: TrainingConfig = TrainingConfig(),
    checkpoint_path: Path | None = None,
    preprocessor: Any | None = None,
    max_sequence_length: int | None = None,
) -> TrainingResult:
    """Train one experiment, selecting and stopping by validation average precision."""
    _validate_prepared_split(training, "Training")
    _validate_prepared_split(validation, "Validation")
    if training.features.shape[2] != validation.features.shape[2]:
        raise ValueError("Training and validation input feature dimensions differ.")
    if set(training.event_ids).intersection(validation.event_ids):
        raise ValueError("Training and validation event IDs overlap.")
    if config.max_epochs < 1 or config.patience < 1 or config.batch_size < 1:
        raise ValueError("Epoch, patience, and batch-size settings must be positive.")
    if np.unique(validation.labels).size != 2:
        raise ValueError(
            "Validation PR-AUC requires both classes; training cannot select a checkpoint."
        )

    set_reproducible_seed(config.seed, config.num_threads)
    model = SequenceLSTMClassifier(
        input_size=training.features.shape[2],
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        head_dropout=config.head_dropout,
    )
    device = torch.device("cpu")
    model.to(device)
    train_dataset = _as_tensor_dataset(training)
    validation_dataset = _as_tensor_dataset(validation)
    loader_generator = torch.Generator(device="cpu")
    loader_generator.manual_seed(config.seed)
    training_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=loader_generator,
        num_workers=0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
    )

    pos_weight_value = (
        calculate_positive_class_weight(training.labels) if weighted else None
    )
    pos_weight_tensor = (
        torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
        if pos_weight_value is not None
        else None
    )
    criterion: nn.Module = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    best_score = -np.inf
    best_epoch = 0
    best_validation_loss = float("nan")
    epochs_without_improvement = 0
    best_state: dict[str, torch.Tensor] | None = None
    records: list[dict[str, float | int]] = []

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        train_loss_total = 0.0
        train_event_count = 0
        for features, mask, labels in training_loader:
            features = features.to(device)
            mask = mask.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features, mask)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            batch_size = labels.shape[0]
            train_loss_total += float(loss.item()) * batch_size
            train_event_count += batch_size

        if train_event_count == 0:
            raise ValueError("Cannot train on an empty training split.")
        validation_loss, validation_pr_auc, _, _ = evaluate_epoch(
            model, validation_loader, criterion, device
        )
        training_loss = train_loss_total / train_event_count
        records.append(
            {
                "epoch": epoch,
                "training_loss": training_loss,
                "validation_loss": validation_loss,
                "validation_pr_auc": validation_pr_auc,
            }
        )

        if validation_pr_auc > best_score:
            best_score = validation_pr_auc
            best_epoch = epoch
            best_validation_loss = validation_loss
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= config.patience:
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a validation checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": best_state,
                "architecture": {
                    "input_size": training.features.shape[2],
                    "hidden_size": config.hidden_size,
                    "num_layers": config.num_layers,
                    "head_dropout": config.head_dropout,
                },
                "training_config": asdict(config),
                "weighted": weighted,
                "pos_weight": pos_weight_value,
                "best_epoch": best_epoch,
                "best_validation_pr_auc": best_score,
                "best_validation_loss": best_validation_loss,
                "event_feature_names": list(training.feature_names),
                "max_sequence_length": (
                    max_sequence_length or training.features.shape[1]
                ),
                "preprocessor": preprocessor,
            },
            checkpoint_path,
        )

    return TrainingResult(
        model=model,
        history=pd.DataFrame.from_records(records),
        best_epoch=best_epoch,
        best_validation_pr_auc=float(best_score),
        best_validation_loss=float(best_validation_loss),
    )


def predict_probabilities(
    model: SequenceLSTMClassifier,
    split: PreparedSequences,
    batch_size: int = 256,
) -> np.ndarray:
    _validate_prepared_split(split, "Prediction")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    loader = DataLoader(_as_tensor_dataset(split), batch_size=batch_size, shuffle=False)
    model.eval()
    probabilities: list[np.ndarray] = []
    with torch.no_grad():
        for features, mask, _ in loader:
            probabilities.append(torch.sigmoid(model(features, mask)).cpu().numpy())
    return np.concatenate(probabilities)


def load_model_checkpoint(
    checkpoint_path: Path, device: torch.device | str = "cpu"
) -> tuple[SequenceLSTMClassifier, dict[str, Any]]:
    """Reconstruct a saved model checkpoint and return its preprocessing metadata."""
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    architecture = checkpoint["architecture"]
    model = SequenceLSTMClassifier(**architecture)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


def calculate_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.50,
) -> tuple[dict[str, float | int], np.ndarray]:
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
        raise ValueError("Classification threshold must be in [0, 1].")
    if np.unique(labels).size != 2:
        raise ValueError("PR-AUC and ROC-AUC require both label classes.")
    predictions = probabilities >= threshold
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    metrics: dict[str, float | int] = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_high_risk": float(
            precision_score(labels, predictions, zero_division=0)
        ),
        "recall_high_risk": float(recall_score(labels, predictions, zero_division=0)),
        "f1_high_risk": float(f1_score(labels, predictions, zero_division=0)),
        "pr_auc_average_precision": float(
            average_precision_score(labels, probabilities)
        ),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "validation_events": int(len(labels)),
        "validation_positive_events": int(np.count_nonzero(labels == 1)),
        "classification_threshold": float(threshold),
    }
    return metrics, matrix


def build_threshold_table(
    labels: np.ndarray, probabilities: np.ndarray
) -> pd.DataFrame:
    rows = []
    for threshold in THRESHOLDS:
        metrics, _ = calculate_metrics(labels, probabilities, threshold)
        rows.append(
            {
                "threshold": threshold,
                "true_positives": metrics["true_positives"],
                "false_positives": metrics["false_positives"],
                "true_negatives": metrics["true_negatives"],
                "false_negatives": metrics["false_negatives"],
                "precision": metrics["precision_high_risk"],
                "recall": metrics["recall_high_risk"],
                "f1": metrics["f1_high_risk"],
            }
        )
    return pd.DataFrame(rows)


def create_prediction_frame(
    event_ids: tuple[Any, ...],
    labels: np.ndarray,
    probabilities: np.ndarray,
    final_risks: pd.Series | None = None,
    threshold: float = 0.50,
) -> pd.DataFrame:
    if len(event_ids) != len(labels) or len(event_ids) != len(probabilities):
        raise ValueError("Prediction arrays do not align with event IDs.")
    if len(set(event_ids)) != len(event_ids):
        raise ValueError("Prediction event IDs must be unique.")
    predictions = pd.DataFrame(
        {
            EVENT_ID_COLUMN: event_ids,
            HIGH_RISK_COLUMN: np.asarray(labels, dtype=np.int64),
            "predicted_probability_high_risk": np.asarray(
                probabilities, dtype=np.float64
            ),
            "predicted_high_risk_at_0_50": (
                np.asarray(probabilities, dtype=np.float64) >= threshold
            ).astype(np.int64),
        }
    )
    if final_risks is not None:
        risk_by_id = final_risks.rename(FINAL_RISK_COLUMN)
        predictions[FINAL_RISK_COLUMN] = predictions[EVENT_ID_COLUMN].map(risk_by_id)
        if predictions[FINAL_RISK_COLUMN].isna().any():
            raise ValueError("Final-risk metadata does not align with predicted IDs.")
        predictions = predictions[
            [
                EVENT_ID_COLUMN,
                FINAL_RISK_COLUMN,
                HIGH_RISK_COLUMN,
                "predicted_probability_high_risk",
                "predicted_high_risk_at_0_50",
            ]
        ]
    return predictions


def _save_plots(
    name: str,
    history: pd.DataFrame,
    labels: np.ndarray,
    probabilities: np.ndarray,
    confusion: np.ndarray,
    threshold_table: pd.DataFrame,
) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, axis = plt.subplots(figsize=(7, 5))
    axis.plot(history["epoch"], history["training_loss"], label="Training loss")
    axis.plot(history["epoch"], history["validation_loss"], label="Validation loss")
    axis.set(xlabel="Epoch", ylabel="BCE loss", title=f"{name} LSTM loss")
    axis.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name}_training_curves.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 5))
    axis.plot(history["epoch"], history["validation_pr_auc"], label="Validation PR-AUC")
    axis.set(xlabel="Epoch", ylabel="Average precision", title=f"{name} LSTM checkpoint metric")
    axis.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name}_validation_pr_auc.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(confusion, cmap="Blues")
    fig.colorbar(image, ax=axis)
    axis.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Non-high-risk", "High-risk"],
        yticklabels=["Non-high-risk", "High-risk"],
        xlabel="Predicted label (threshold = 0.50)",
        ylabel="Actual label",
        title=f"{name} LSTM validation confusion matrix",
    )
    for (row, column), value in np.ndenumerate(confusion):
        axis.text(column, row, f"{value:,}", ha="center", va="center")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name}_confusion_matrix.png", dpi=150)
    plt.close(fig)

    precision, recall, _ = precision_recall_curve(labels, probabilities)
    fig, axis = plt.subplots(figsize=(7, 5))
    axis.plot(recall, precision, label="LSTM")
    axis.axhline(labels.mean(), linestyle="--", color="gray", label="Positive prevalence")
    axis.set(xlabel="Recall", ylabel="Precision", title=f"{name} validation PR curve")
    axis.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name}_precision_recall.png", dpi=150)
    plt.close(fig)

    false_positive_rate, true_positive_rate, _ = roc_curve(labels, probabilities)
    fig, axis = plt.subplots(figsize=(7, 5))
    axis.plot(false_positive_rate, true_positive_rate, label="LSTM")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    axis.set(
        xlabel="False-positive rate",
        ylabel="True-positive rate",
        title=f"{name} validation ROC curve",
    )
    axis.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name}_roc.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 5))
    for metric in ("precision", "recall", "f1"):
        axis.plot(
            threshold_table["threshold"],
            threshold_table[metric],
            marker="o",
            label=metric.capitalize(),
        )
    axis.set(
        xlabel="Classification threshold",
        ylabel="High-risk score",
        title=f"{name} validation threshold analysis",
        xticks=list(THRESHOLDS),
        ylim=(0, 1),
    )
    axis.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name}_threshold_metrics.png", dpi=150)
    plt.close(fig)


def _format_table(frame: pd.DataFrame, digits: int = 4) -> str:
    rows = [frame.columns.tolist()]
    for values in frame.itertuples(index=False, name=None):
        rows.append(
            [
                f"{value:.{digits}f}"
                if isinstance(value, (float, np.floating))
                else str(value)
                for value in values
            ]
        )
    widths = [
        max(len(str(row[column])) for row in rows)
        for column in range(len(rows[0]))
    ]
    header = "| " + " | ".join(
        str(value).ljust(widths[index]) for index, value in enumerate(rows[0])
    ) + " |"
    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    body = [
        "| " + " | ".join(str(value).ljust(widths[index]) for index, value in enumerate(row)) + " |"
        for row in rows[1:]
    ]
    return "\n".join([header, separator, *body])


def _load_baseline_comparison(
    validation: PreparedSequences,
    lstm_metrics: dict[str, dict[str, float | int]],
    lstm_probabilities: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    expected_ids = set(validation.event_ids)
    rows = []
    threshold_rows: list[pd.DataFrame] = []
    for model_name, filename in (
        ("Random Forest", "random_forest_validation_predictions.csv"),
        ("XGBoost", "xgboost_validation_predictions.csv"),
    ):
        predictions_path = PREDICTIONS_DIR / filename
        if not predictions_path.is_file():
            raise FileNotFoundError(f"Required baseline predictions not found: {predictions_path}")
        frame = pd.read_csv(predictions_path)
        if frame[EVENT_ID_COLUMN].duplicated().any() or set(frame[EVENT_ID_COLUMN]) != expected_ids:
            raise ValueError(f"{model_name} validation IDs do not match the LSTM split.")
        mapped = frame.set_index(EVENT_ID_COLUMN).loc[list(validation.event_ids)]
        if not np.array_equal(
            mapped[HIGH_RISK_COLUMN].to_numpy(dtype=np.int64), validation.labels
        ):
            raise ValueError(f"{model_name} validation labels do not match LSTM labels.")
        metric_path = METRICS_DIR / (
            "random_forest_metrics.json"
            if model_name == "Random Forest"
            else "xgboost_metrics.json"
        )
        metrics = json.loads(metric_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "model": model_name,
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision_high_risk"],
                "recall": metrics["recall_high_risk"],
                "f1": metrics["f1_high_risk"],
                "PR-AUC": metrics["pr_auc_average_precision"],
                "ROC-AUC": metrics["roc_auc"],
                "threshold": metrics["classification_threshold"],
            }
        )
        baseline_thresholds = build_threshold_table(
            validation.labels,
            mapped["predicted_probability_high_risk"].to_numpy(dtype=float),
        )
        baseline_thresholds.insert(0, "model", model_name)
        threshold_rows.append(baseline_thresholds)
    for model_name, metrics in lstm_metrics.items():
        rows.append(
            {
                "model": model_name.replace("lstm_", "").capitalize() + " LSTM",
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision_high_risk"],
                "recall": metrics["recall_high_risk"],
                "f1": metrics["f1_high_risk"],
                "PR-AUC": metrics["pr_auc_average_precision"],
                "ROC-AUC": metrics["roc_auc"],
                "threshold": metrics["classification_threshold"],
            }
        )
        current_thresholds = build_threshold_table(
            validation.labels, lstm_probabilities[model_name]
        )
        current_thresholds.insert(
            0, "model", model_name.replace("lstm_", "").capitalize() + " LSTM"
        )
        threshold_rows.append(current_thresholds)
    return pd.DataFrame(rows), pd.concat(threshold_rows, ignore_index=True)


def _write_report(
    bundle: LSTMDataBundle,
    config: TrainingConfig,
    results: dict[str, TrainingResult],
    metrics: dict[str, dict[str, float | int]],
    threshold_tables: dict[str, pd.DataFrame],
    comparison: pd.DataFrame,
    threshold_comparison: pd.DataFrame,
) -> None:
    train_counts = pd.Series(bundle.training.labels).value_counts().sort_index()
    validation_counts = pd.Series(bundle.validation.labels).value_counts().sort_index()
    lines = [
        "# Stage 5 Part 2: LSTM Classification Report",
        "",
        "## Objective and data",
        "Predict event-level `high_risk` (1 when actual final-CDM `final_risk >= -6`, "
        "otherwise 0). Both experiments use the existing Stage 2 event split and "
        "the Stage 5 sequence pipeline; no test or raw dataset files were loaded.",
        f"- Training events: {len(bundle.training.event_ids):,} "
        f"(class 0: {int(train_counts.get(0, 0)):,}; class 1: {int(train_counts.get(1, 0)):,}).",
        f"- Validation events: {len(bundle.validation.event_ids):,} "
        f"(class 0: {int(validation_counts.get(0, 0)):,}; class 1: {int(validation_counts.get(1, 0)):,}).",
        f"- Prepared input shapes: training {bundle.training.features.shape}; "
        f"validation {bundle.validation.features.shape}; masks "
        f"{bundle.training.mask.shape} and {bundle.validation.mask.shape}.",
        "- Historical eligible CDM `risk` is retained. Event IDs and target columns "
        "are not model inputs. The pipeline enforces the two-day cutoff and excludes "
        "the actual final CDM.",
        "",
        "## Architecture and training configuration",
        f"- PyTorch {torch.__version__}, CPU execution; hidden dimension {config.hidden_size}; "
        f"{config.num_layers} LSTM layer; classifier-head dropout {config.head_dropout}.",
        f"- Adam learning rate {config.learning_rate}; batch size {config.batch_size}; "
        f"maximum {config.max_epochs} epochs; early-stopping patience {config.patience}.",
        "- The Boolean prefix mask provides true sequence lengths to "
        "`pack_padded_sequence`; post-padding is excluded from recurrent computation.",
        "- Both experiments start from the same deterministic seed and architecture. "
        "The validation set is used for epoch metrics, checkpoint selection, and "
        "early stopping, but never for gradient updates or preprocessing fitting.",
        f"- Class-weighted experiment uses training-only pos_weight "
        f"{calculate_positive_class_weight(bundle.training.labels):.6f}.",
        "",
        "## Validation metrics at threshold 0.50",
        "Training performance is recorded as per-epoch training BCE loss; "
        "classification metrics below are validation-only, not training scores or "
        "an unbiased estimate of final generalization.",
    ]
    for key, result in results.items():
        metric = metrics[key]
        lines.extend(
            [
                "",
                f"### {key.replace('lstm_', '').capitalize()} LSTM",
                f"- Epochs executed: {len(result.history)}; best checkpoint epoch: "
                f"{result.best_epoch}; best validation PR-AUC: "
                f"{result.best_validation_pr_auc:.6f}.",
                f"- Best checkpoint validation loss: {result.best_validation_loss:.6f}.",
                f"- Accuracy: {metric['accuracy']:.6f}; precision: "
                f"{metric['precision_high_risk']:.6f}; recall: "
                f"{metric['recall_high_risk']:.6f}; F1: "
                f"{metric['f1_high_risk']:.6f}; PR-AUC/AP: "
                f"{metric['pr_auc_average_precision']:.6f}; ROC-AUC: "
                f"{metric['roc_auc']:.6f}.",
                f"- Confusion matrix `[[TN, FP], [FN, TP]]`: "
                f"[[{metric['true_negatives']}, {metric['false_positives']}], "
                f"[{metric['false_negatives']}, {metric['true_positives']}]].",
                "- Threshold table:",
                "",
                _format_table(threshold_tables[key]),
                "",
                f"Training/validation loss: "
                f"`results/figures/{key}_training_curves.png`; validation PR-AUC by "
                f"epoch: `results/figures/{key}_validation_pr_auc.png`.",
                f"Confusion, PR, ROC, and threshold plots are saved with the "
                f"`{key}_` prefix under `results/figures/`.",
            ]
        )
    lines.extend(
        [
            "",
            "## Comparison with Random Forest and XGBoost",
            "All models are compared on the same 2,385 Stage 2 validation events at "
            "threshold 0.50. RF/XGBoost values are loaded from their existing "
            "validation metrics; their event IDs and labels are checked against the "
            "LSTM validation split.",
            "",
            _format_table(comparison),
            "",
            "The two LSTM experiments are shown separately; performance differences "
            "are validation observations and do not establish which model will "
            "generalize better.",
            "",
            "### Threshold-dependent comparison",
            "Counts and high-risk precision/recall/F1 for all models on the same "
            "validation events, shown at each listed threshold:",
            "",
            _format_table(threshold_comparison),
            "",
            "## Limitations and next decisions",
            "- There are only 64 high-risk events in validation, so threshold metrics "
            "can vary substantially with a small number of predictions.",
            "- Validation was used repeatedly for early stopping and checkpoint "
            "selection; it is not an unbiased final test estimate.",
            "- The current sequence pipeline rejects sequences longer than the "
            "training-derived maximum of 17 rather than truncating them.",
            "- Decide whether the operational objective should emphasize high-risk "
            "recall, precision, or a constraint on false alarms before choosing an "
            "operating threshold. No threshold was selected using test data.",
            "- The unweighted and weighted runs are single-seed baselines; repeated "
            "seeds, calibration, and broader architecture experiments remain future work.",
        ]
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _check_artifact_paths() -> None:
    required_new = [
        MODELS_DIR / "lstm_unweighted.pt",
        MODELS_DIR / "lstm_weighted.pt",
        METRICS_DIR / "lstm_unweighted_metrics.json",
        METRICS_DIR / "lstm_weighted_metrics.json",
        METRICS_DIR / "lstm_unweighted_threshold_metrics.csv",
        METRICS_DIR / "lstm_weighted_threshold_metrics.csv",
        METRICS_DIR / "lstm_unweighted_training_history.csv",
        METRICS_DIR / "lstm_weighted_training_history.csv",
        METRICS_DIR / "lstm_model_comparison.csv",
        METRICS_DIR / "lstm_model_threshold_comparison.csv",
        PREDICTIONS_DIR / "lstm_unweighted_validation_predictions.csv",
        PREDICTIONS_DIR / "lstm_weighted_validation_predictions.csv",
        REPORT_PATH,
    ]
    existing_models = [
        path for path in required_new[:2] if path.exists()
    ]
    if existing_models:
        raise FileExistsError(
            "Refusing to overwrite existing LSTM model artifacts: "
            + ", ".join(str(path) for path in existing_models)
        )


def run_training() -> dict[str, Any]:
    _check_artifact_paths()
    bundle = load_processed_data()
    config = TrainingConfig()
    training_ids = set(bundle.training.event_ids)
    validation_ids = set(bundle.validation.event_ids)
    if training_ids.intersection(validation_ids):
        raise ValueError("Existing training and validation event IDs overlap.")

    results: dict[str, TrainingResult] = {}
    metrics: dict[str, dict[str, float | int]] = {}
    thresholds: dict[str, pd.DataFrame] = {}
    probabilities_by_model: dict[str, np.ndarray] = {}
    final_risks = pd.read_csv(
        ROOT / "data" / "processed" / "validation_events.csv"
    ).set_index(EVENT_ID_COLUMN)[FINAL_RISK_COLUMN]
    validation_risks = final_risks.loc[list(bundle.validation.event_ids)]

    for key, weighted, checkpoint_name in (
        ("lstm_unweighted", False, "lstm_unweighted.pt"),
        ("lstm_weighted", True, "lstm_weighted.pt"),
    ):
        result = train_experiment(
            bundle.training,
            bundle.validation,
            weighted=weighted,
            config=config,
            checkpoint_path=MODELS_DIR / checkpoint_name,
            preprocessor=bundle.preprocessor,
            max_sequence_length=bundle.max_sequence_length,
        )
        probabilities = predict_probabilities(result.model, bundle.validation)
        metric, confusion = calculate_metrics(
            bundle.validation.labels, probabilities, threshold=0.50
        )
        threshold_table = build_threshold_table(
            bundle.validation.labels, probabilities
        )
        predictions = create_prediction_frame(
            bundle.validation.event_ids,
            bundle.validation.labels,
            probabilities,
            validation_risks,
        )
        results[key] = result
        metrics[key] = metric
        thresholds[key] = threshold_table
        probabilities_by_model[key] = probabilities

        METRICS_DIR.mkdir(parents=True, exist_ok=True)
        PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        result.history.to_csv(
            METRICS_DIR / f"{key}_training_history.csv", index=False
        )
        threshold_table.to_csv(
            METRICS_DIR / f"{key}_threshold_metrics.csv", index=False
        )
        pd.DataFrame(
            confusion,
            index=["actual_non_high_risk", "actual_high_risk"],
            columns=["predicted_non_high_risk", "predicted_high_risk"],
        ).to_csv(METRICS_DIR / f"{key}_confusion_matrix.csv")
        metric.update(
            {
                "best_epoch": result.best_epoch,
                "epochs_trained": len(result.history),
                "best_validation_pr_auc": result.best_validation_pr_auc,
                "best_validation_loss": result.best_validation_loss,
                "weighted": weighted,
                "pos_weight": (
                    calculate_positive_class_weight(bundle.training.labels)
                    if weighted
                    else None
                ),
                "pytorch_version": torch.__version__,
                "device": "cpu",
            }
        )
        (METRICS_DIR / f"{key}_metrics.json").write_text(
            json.dumps(metric, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        predictions.to_csv(
            PREDICTIONS_DIR / f"{key}_validation_predictions.csv", index=False
        )
        _save_plots(
            key,
            result.history,
            bundle.validation.labels,
            probabilities,
            confusion,
            threshold_table,
        )
        print(
            f"{key}: epochs={len(result.history)}, best_epoch={result.best_epoch}, "
            f"best_PR_AUC={result.best_validation_pr_auc:.6f}, "
            f"validation_metrics={metric}"
        )

    comparison, threshold_comparison = _load_baseline_comparison(
        bundle.validation, metrics, probabilities_by_model
    )
    comparison.to_csv(METRICS_DIR / "lstm_model_comparison.csv", index=False)
    threshold_comparison.to_csv(
        METRICS_DIR / "lstm_model_threshold_comparison.csv", index=False
    )
    _write_report(
        bundle, config, results, metrics, thresholds, comparison, threshold_comparison
    )
    return {
        "bundle": bundle,
        "config": config,
        "results": results,
        "metrics": metrics,
        "threshold_tables": thresholds,
        "comparison": comparison,
        "threshold_comparison": threshold_comparison,
    }


if __name__ == "__main__":
    run_training()
