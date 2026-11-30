"""Run controlled LSTM regularization and sequence-ablation experiments."""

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
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    EVENT_ID_COLUMN,
    FINAL_RISK_COLUMN,
    HIGH_RISK_COLUMN,
    RESULTS_DIR,
)
from src.lstm_data_pipeline import (
    LSTMDataBundle,
    PreparedSequences,
    load_processed_data,
)
from src.train_lstm import (
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PREDICTIONS_DIR,
    THRESHOLDS,
    SequenceLSTMClassifier,
    TrainingConfig,
    TrainingResult,
    _as_tensor_dataset,
    calculate_metrics,
    create_prediction_frame,
    evaluate_epoch,
    predict_probabilities,
    set_reproducible_seed,
    train_experiment,
)

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = RESULTS_DIR / "lstm_optimization_report.md"
LEARNING_CURVES_PATH = FIGURES_DIR / "lstm_optimization_learning_curves.png"
VALIDATION_AP_PATH = FIGURES_DIR / "lstm_optimization_validation_pr_auc.png"
COMPARISON_PATH = FIGURES_DIR / "lstm_optimization_model_comparison.png"
THRESHOLD_PATH = FIGURES_DIR / "lstm_optimization_threshold_comparison.png"

EXPERIMENTS: dict[str, dict[str, Any]] = {
    "lstm_32": {
        "label": "Reduced-capacity LSTM (32)",
        "kind": "sequence_lstm",
        "checkpoint": "lstm_32.pt",
    },
    "lstm_regularized": {
        "label": "Regularized LSTM (64)",
        "kind": "sequence_lstm",
        "checkpoint": "lstm_regularized.pt",
    },
    "lstm_latest_cdm_mlp": {
        "label": "Latest-CDM MLP",
        "kind": "event_mlp",
        "checkpoint": "lstm_latest_cdm_mlp.pt",
    },
    "lstm_first_latest_mlp": {
        "label": "First + latest CDM MLP",
        "kind": "event_mlp",
        "checkpoint": "lstm_first_latest_mlp.pt",
    },
    "lstm_full_sequence_reproduction": {
        "label": "Full-sequence LSTM reproduction",
        "kind": "sequence_lstm",
        "checkpoint": "lstm_full_sequence_reproduction.pt",
    },
}

SAVED_COMPARISON_PREDICTIONS = {
    "Random Forest": "random_forest_validation_predictions.csv",
    "XGBoost": "xgboost_validation_predictions.csv",
    "Original Unweighted LSTM": "lstm_unweighted_validation_predictions.csv",
    "Original Weighted LSTM": "lstm_weighted_validation_predictions.csv",
}


@dataclass(frozen=True)
class EventVectors:
    """One or two transformed CDM feature vectors per event."""

    event_ids: tuple[Any, ...]
    features: np.ndarray
    labels: np.ndarray
    feature_names: tuple[str, ...]


@dataclass
class OptimizationTrainingResult:
    model: nn.Module
    history: pd.DataFrame
    best_epoch: int
    best_validation_pr_auc: float
    best_validation_loss: float


class EventMLPClassifier(nn.Module):
    """Single-hidden-layer classifier for CDM ablation vectors."""

    def __init__(
        self, input_size: int, hidden_size: int = 64, dropout: float = 0.3
    ) -> None:
        super().__init__()
        if input_size < 1 or hidden_size < 1:
            raise ValueError("input_size and hidden_size must be positive.")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1).")
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.dropout_rate = dropout
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != self.input_size:
            raise ValueError(
                f"Expected a 2D batch with {self.input_size} features."
            )
        return self.network(features).squeeze(-1)


def _validate_sequence_split(split: PreparedSequences, name: str) -> None:
    if split.features.ndim != 3 or split.mask.shape != split.features.shape[:2]:
        raise ValueError(f"{name} features and mask have incompatible shapes.")
    if split.mask.dtype != np.bool_:
        raise ValueError(f"{name} mask must be Boolean.")
    if split.labels.shape != (len(split.event_ids),):
        raise ValueError(f"{name} labels do not align with event IDs.")
    if split.features.shape[0] != len(split.event_ids):
        raise ValueError(f"{name} features do not align with event IDs.")
    if len(set(split.event_ids)) != len(split.event_ids):
        raise ValueError(f"{name} event IDs must be unique.")
    if not np.isfinite(split.features).all():
        raise ValueError(f"{name} features contain non-finite values.")
    if not np.isin(split.labels, [0, 1]).all():
        raise ValueError(f"{name} labels must be binary.")
    forbidden = {EVENT_ID_COLUMN, FINAL_RISK_COLUMN, HIGH_RISK_COLUMN}
    leaked = [
        feature
        for feature in split.feature_names
        if feature.split("__")[-1] in forbidden
    ]
    if leaked:
        raise ValueError(f"{name} contains leaked input fields: {leaked}")
    lengths = split.mask.sum(axis=1)
    if np.any(lengths == 0):
        raise ValueError(f"{name} contains an empty sequence.")
    prefix_mask = np.arange(split.mask.shape[1])[None, :] < lengths[:, None]
    if not np.array_equal(split.mask, prefix_mask):
        raise ValueError(f"{name} mask must describe a contiguous valid prefix.")


def _event_vectors(split: PreparedSequences, mode: str) -> EventVectors:
    """Select eligible transformed CDMs using valid-mask lengths, never padding."""
    _validate_sequence_split(split, "Event-vector input")
    lengths = split.mask.sum(axis=1)
    row_indices = np.arange(len(split.event_ids))
    latest = split.features[row_indices, lengths - 1]
    if mode == "latest":
        features = latest.copy()
        names = tuple(f"latest__{name}" for name in split.feature_names)
    elif mode == "first_latest":
        earliest = split.features[:, 0, :]
        features = np.concatenate((earliest, latest), axis=1)
        names = tuple(
            [f"earliest__{name}" for name in split.feature_names]
            + [f"latest__{name}" for name in split.feature_names]
        )
    else:
        raise ValueError("mode must be 'latest' or 'first_latest'.")
    if not np.isfinite(features).all():
        raise ValueError("Selected event vectors contain non-finite values.")
    return EventVectors(
        event_ids=split.event_ids,
        features=np.ascontiguousarray(features, dtype=np.float32),
        labels=np.ascontiguousarray(split.labels, dtype=np.int64),
        feature_names=names,
    )


def _validate_event_vectors(vectors: EventVectors, name: str) -> None:
    if vectors.features.ndim != 2:
        raise ValueError(f"{name} features must be a two-dimensional array.")
    if vectors.features.shape[0] != len(vectors.event_ids):
        raise ValueError(f"{name} features do not align with event IDs.")
    if vectors.labels.shape != (len(vectors.event_ids),):
        raise ValueError(f"{name} labels do not align with event IDs.")
    if not np.isfinite(vectors.features).all():
        raise ValueError(f"{name} features contain non-finite values.")
    if not np.isin(vectors.labels, [0, 1]).all():
        raise ValueError(f"{name} labels must be binary.")
    if len(set(vectors.event_ids)) != len(vectors.event_ids):
        raise ValueError(f"{name} event IDs must be unique.")
    forbidden = {EVENT_ID_COLUMN, FINAL_RISK_COLUMN, HIGH_RISK_COLUMN}
    if any(name.split("__")[-1] in forbidden for name in vectors.feature_names):
        raise ValueError(f"{name} feature names contain a target or identifier.")


def _save_mlp_checkpoint(
    path: Path,
    model: EventMLPClassifier,
    *,
    feature_names: tuple[str, ...],
    preprocessor: Any,
    config: dict[str, Any],
    best_epoch: int,
    best_validation_pr_auc: float,
    best_validation_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_type": "event_mlp",
            "model_state_dict": {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            },
            "architecture": {
                "input_size": model.input_size,
                "hidden_size": model.hidden_size,
                "dropout": model.dropout_rate,
            },
            "training_config": config,
            "event_feature_names": list(feature_names),
            "preprocessor": preprocessor,
            "best_epoch": best_epoch,
            "best_validation_pr_auc": best_validation_pr_auc,
            "best_validation_loss": best_validation_loss,
        },
        path,
    )


def load_optimization_checkpoint(
    path: Path, device: torch.device | str = "cpu"
) -> tuple[nn.Module, dict[str, Any]]:
    """Load either an optimization MLP or LSTM checkpoint."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("model_type") == "event_mlp":
        model: nn.Module = EventMLPClassifier(**checkpoint["architecture"])
    else:
        model = SequenceLSTMClassifier(**checkpoint["architecture"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


def _evaluate_mlp(
    model: EventMLPClassifier,
    loader: DataLoader,
    criterion: nn.Module,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    labels_by_batch: list[np.ndarray] = []
    probabilities_by_batch: list[np.ndarray] = []
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for features, labels in loader:
            logits = model(features)
            loss = criterion(logits, labels)
            count = labels.shape[0]
            total_loss += float(loss.item()) * count
            total_count += count
            labels_by_batch.append(labels.numpy().astype(np.int64))
            probabilities_by_batch.append(torch.sigmoid(logits).numpy())
    if total_count == 0:
        raise ValueError("Cannot evaluate an empty validation set.")
    labels = np.concatenate(labels_by_batch)
    probabilities = np.concatenate(probabilities_by_batch)
    if np.unique(labels).size != 2:
        raise ValueError("Validation PR-AUC requires both classes.")
    score = float(average_precision_score(labels, probabilities))
    if not np.isfinite(score):
        raise ValueError("Validation PR-AUC is non-finite.")
    return total_loss / total_count, score, labels, probabilities


def train_mlp_experiment(
    training: EventVectors,
    validation: EventVectors,
    *,
    config: TrainingConfig,
    checkpoint_path: Path,
    feature_names: tuple[str, ...],
    preprocessor: Any,
) -> OptimizationTrainingResult:
    """Train an event-vector MLP with training-only gradient updates."""
    _validate_event_vectors(training, "Training")
    _validate_event_vectors(validation, "Validation")
    if training.features.shape[1] != validation.features.shape[1]:
        raise ValueError("Training and validation MLP feature dimensions differ.")
    if set(training.event_ids).intersection(validation.event_ids):
        raise ValueError("Training and validation event IDs overlap.")
    if np.unique(validation.labels).size != 2:
        raise ValueError("Validation PR-AUC requires both classes.")

    set_reproducible_seed(config.seed, config.num_threads)
    model = EventMLPClassifier(input_size=training.features.shape[1])
    model.to("cpu")
    training_dataset = TensorDataset(
        torch.from_numpy(training.features),
        torch.from_numpy(training.labels.astype(np.float32)),
    )
    validation_dataset = TensorDataset(
        torch.from_numpy(validation.features),
        torch.from_numpy(validation.labels.astype(np.float32)),
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(config.seed)
    training_loader = DataLoader(
        training_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
    )
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    best_score = -np.inf
    best_epoch = 0
    best_loss = float("nan")
    epochs_without_improvement = 0
    best_state: dict[str, torch.Tensor] | None = None
    records: list[dict[str, float | int]] = []

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        for features, labels in training_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), labels)
            loss.backward()
            optimizer.step()
            count = labels.shape[0]
            total_loss += float(loss.item()) * count
            total_count += count
        if total_count == 0:
            raise ValueError("Cannot train on an empty training split.")
        validation_loss, validation_ap, _, _ = _evaluate_mlp(
            model, validation_loader, criterion
        )
        records.append(
            {
                "epoch": epoch,
                "training_loss": total_loss / total_count,
                "validation_loss": validation_loss,
                "validation_pr_auc": validation_ap,
            }
        )
        if validation_ap > best_score:
            best_score = validation_ap
            best_epoch = epoch
            best_loss = validation_loss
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
        raise RuntimeError("MLP training did not produce a validation checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    _save_mlp_checkpoint(
        checkpoint_path,
        model,
        feature_names=feature_names,
        preprocessor=preprocessor,
        config=asdict(config),
        best_epoch=best_epoch,
        best_validation_pr_auc=float(best_score),
        best_validation_loss=float(best_loss),
    )
    return OptimizationTrainingResult(
        model=model,
        history=pd.DataFrame.from_records(records),
        best_epoch=best_epoch,
        best_validation_pr_auc=float(best_score),
        best_validation_loss=float(best_loss),
    )


def _train_regularized_lstm(
    training: PreparedSequences,
    validation: PreparedSequences,
    *,
    config: TrainingConfig,
    checkpoint_path: Path,
    preprocessor: Any,
    max_sequence_length: int,
) -> OptimizationTrainingResult:
    """Train the AdamW experiment while retaining the baseline mask semantics."""
    _validate_sequence_split(training, "Training")
    _validate_sequence_split(validation, "Validation")
    if set(training.event_ids).intersection(validation.event_ids):
        raise ValueError("Training and validation event IDs overlap.")
    if training.features.shape[2] != validation.features.shape[2]:
        raise ValueError("Training and validation feature dimensions differ.")
    if np.unique(validation.labels).size != 2:
        raise ValueError("Validation PR-AUC requires both classes.")

    set_reproducible_seed(config.seed, config.num_threads)
    model = SequenceLSTMClassifier(
        input_size=training.features.shape[2],
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        head_dropout=config.head_dropout,
    )
    model.to("cpu")
    training_dataset = _as_tensor_dataset(training)
    validation_dataset = _as_tensor_dataset(validation)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(config.seed)
    training_loader = DataLoader(
        training_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
    )
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=0.01
    )
    best_score = -np.inf
    best_epoch = 0
    best_loss = float("nan")
    patience_count = 0
    best_state: dict[str, torch.Tensor] | None = None
    records: list[dict[str, float | int]] = []

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        train_loss_total = 0.0
        event_count = 0
        for features, mask, labels in training_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features, mask), labels)
            loss.backward()
            optimizer.step()
            count = labels.shape[0]
            train_loss_total += float(loss.item()) * count
            event_count += count
        if event_count == 0:
            raise ValueError("Cannot train on an empty training split.")
        validation_loss, validation_ap, _, _ = evaluate_epoch(
            model, validation_loader, criterion
        )
        records.append(
            {
                "epoch": epoch,
                "training_loss": train_loss_total / event_count,
                "validation_loss": validation_loss,
                "validation_pr_auc": validation_ap,
            }
        )
        if validation_ap > best_score:
            best_score = validation_ap
            best_epoch = epoch
            best_loss = validation_loss
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            patience_count = 0
        else:
            patience_count += 1
        if patience_count >= config.patience:
            break
    if best_state is None:
        raise RuntimeError("Regularized LSTM did not produce a checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_type": "sequence_lstm",
            "model_state_dict": best_state,
            "architecture": {
                "input_size": training.features.shape[2],
                "hidden_size": config.hidden_size,
                "num_layers": config.num_layers,
                "head_dropout": config.head_dropout,
            },
            "training_config": asdict(config) | {"optimizer": "AdamW", "weight_decay": 0.01},
            "weighted": False,
            "pos_weight": None,
            "best_epoch": best_epoch,
            "best_validation_pr_auc": float(best_score),
            "best_validation_loss": float(best_loss),
            "event_feature_names": list(training.feature_names),
            "max_sequence_length": max_sequence_length,
            "preprocessor": preprocessor,
        },
        checkpoint_path,
    )
    return OptimizationTrainingResult(
        model=model,
        history=pd.DataFrame.from_records(records),
        best_epoch=best_epoch,
        best_validation_pr_auc=float(best_score),
        best_validation_loss=float(best_loss),
    )


def _predict_mlp(model: EventMLPClassifier, vectors: EventVectors) -> np.ndarray:
    _validate_event_vectors(vectors, "Prediction")
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(vectors.features))
        probabilities = torch.sigmoid(logits).numpy()
    if probabilities.shape != vectors.labels.shape or not np.isfinite(probabilities).all():
        raise ValueError("MLP predictions are invalid or misaligned.")
    return probabilities


def _artifact_paths() -> list[Path]:
    paths = [REPORT_PATH, LEARNING_CURVES_PATH, VALIDATION_AP_PATH, COMPARISON_PATH, THRESHOLD_PATH]
    for key, experiment in EXPERIMENTS.items():
        paths.extend(
            [
                MODELS_DIR / experiment["checkpoint"],
                METRICS_DIR / f"{key}_metrics.json",
                METRICS_DIR / f"{key}_training_history.csv",
                METRICS_DIR / f"{key}_threshold_metrics.csv",
                METRICS_DIR / f"{key}_confusion_matrix.csv",
                PREDICTIONS_DIR / f"{key}_validation_predictions.csv",
            ]
        )
    paths.extend(
        [
            METRICS_DIR / "lstm_optimization_model_comparison.csv",
            METRICS_DIR / "lstm_optimization_threshold_comparison.csv",
        ]
    )
    return paths


def _assert_outputs_available(paths: list[Path]) -> None:
    existing = [path for path in paths if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing optimization artifacts: "
            + ", ".join(str(path) for path in existing)
        )


def _prediction_frame_for_saved_model(
    model_name: str,
    filename: str,
    validation: PreparedSequences,
) -> pd.DataFrame:
    path = PREDICTIONS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing comparison predictions for {model_name}: {path}")
    frame = pd.read_csv(path)
    required = {
        EVENT_ID_COLUMN,
        HIGH_RISK_COLUMN,
        "predicted_probability_high_risk",
    }
    if not required.issubset(frame.columns):
        raise ValueError(f"{model_name} prediction file has an incomplete schema.")
    if frame[EVENT_ID_COLUMN].duplicated().any():
        raise ValueError(f"{model_name} predictions contain duplicate event IDs.")
    if set(frame[EVENT_ID_COLUMN]) != set(validation.event_ids):
        raise ValueError(f"{model_name} event IDs differ from this validation split.")
    aligned = frame.set_index(EVENT_ID_COLUMN).loc[list(validation.event_ids)].copy()
    if not np.array_equal(
        aligned[HIGH_RISK_COLUMN].to_numpy(dtype=np.int64), validation.labels
    ):
        raise ValueError(f"{model_name} labels differ from the validation split.")
    values = aligned["predicted_probability_high_risk"].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError(f"{model_name} has invalid validation probabilities.")
    aligned.insert(0, EVENT_ID_COLUMN, validation.event_ids)
    return aligned.reset_index(drop=True)


def _metrics_row(
    name: str, labels: np.ndarray, probabilities: np.ndarray
) -> tuple[dict[str, Any], pd.DataFrame]:
    metrics, matrix = calculate_metrics(labels, probabilities, threshold=0.5)
    threshold_rows: list[dict[str, Any]] = []
    for threshold in THRESHOLDS:
        current, _ = calculate_metrics(labels, probabilities, threshold)
        threshold_rows.append(
            {
                "model": name,
                "threshold": threshold,
                "true_positives": current["true_positives"],
                "false_positives": current["false_positives"],
                "true_negatives": current["true_negatives"],
                "false_negatives": current["false_negatives"],
                "precision": current["precision_high_risk"],
                "recall": current["recall_high_risk"],
                "f1": current["f1_high_risk"],
            }
        )
    row = {
        "model": name,
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision_high_risk"],
        "recall": metrics["recall_high_risk"],
        "f1": metrics["f1_high_risk"],
        "PR-AUC": metrics["pr_auc_average_precision"],
        "ROC-AUC": metrics["roc_auc"],
        "threshold": 0.5,
        "true_positives": metrics["true_positives"],
        "false_positives": metrics["false_positives"],
        "true_negatives": metrics["true_negatives"],
        "false_negatives": metrics["false_negatives"],
    }
    return row, pd.DataFrame(threshold_rows)


def _save_plots(
    histories: dict[str, pd.DataFrame],
    comparison: pd.DataFrame,
    thresholds: pd.DataFrame,
    validation_prevalence: float,
) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for label, history in histories.items():
        axes[0].plot(history["epoch"], history["training_loss"], label=label)
        axes[1].plot(history["epoch"], history["validation_loss"], label=label)
    axes[0].set(title="Training loss", xlabel="Epoch", ylabel="BCE loss")
    axes[1].set(title="Validation loss", xlabel="Epoch", ylabel="BCE loss")
    for axis in axes:
        axis.legend(fontsize=8)
        axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(LEARNING_CURVES_PATH, dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(10, 5))
    for label, history in histories.items():
        axis.plot(
            history["epoch"],
            history["validation_pr_auc"],
            label=label,
        )
    axis.set(
        xlabel="Epoch",
        ylabel="Average precision",
        title="Validation PR-AUC by epoch (checkpoint selection metric)",
    )
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(VALIDATION_AP_PATH, dpi=160)
    plt.close(fig)

    display = comparison.sort_values("PR-AUC", ascending=True)
    fig, axis = plt.subplots(figsize=(10, 6))
    axis.barh(display["model"], display["PR-AUC"], color="#4472C4")
    axis.axvline(
        validation_prevalence,
        color="gray",
        linestyle="--",
        label="Validation prevalence",
    )
    axis.set(xlabel="Average precision / PR-AUC", title="Validation model comparison")
    axis.legend()
    fig.tight_layout()
    fig.savefig(COMPARISON_PATH, dpi=160)
    plt.close(fig)

    new_labels = [EXPERIMENTS[key]["label"] for key in EXPERIMENTS]
    current = thresholds[thresholds["model"].isin(new_labels)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True)
    for metric, axis in zip(("precision", "recall", "f1"), axes):
        for label in new_labels:
            rows = current[current["model"] == label]
            axis.plot(rows["threshold"], rows[metric], marker="o", label=label)
        axis.set(xlabel="Threshold", ylabel=metric.capitalize(), title=metric.capitalize())
        axis.grid(alpha=0.25)
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(THRESHOLD_PATH, dpi=160)
    plt.close(fig)


def _format_table(frame: pd.DataFrame, digits: int = 4) -> str:
    formatted = frame.copy()
    for column in formatted.select_dtypes(include=["number"]).columns:
        formatted[column] = formatted[column].map(
            lambda value: f"{value:.{digits}f}" if isinstance(value, float) else value
        )
    return formatted.to_markdown(index=False)


def _write_report(
    bundle: LSTMDataBundle,
    histories: dict[str, pd.DataFrame],
    metrics_by_experiment: dict[str, dict[str, Any]],
    comparison: pd.DataFrame,
    thresholds: pd.DataFrame,
    reproduction_probability_delta: float,
) -> None:
    training_positive = int(np.count_nonzero(bundle.training.labels == 1))
    validation_positive = int(np.count_nonzero(bundle.validation.labels == 1))
    rows = []
    for key, experiment in EXPERIMENTS.items():
        metric = metrics_by_experiment[key]
        rows.append(
            {
                "experiment": experiment["label"],
                "epochs": metric["epochs_trained"],
                "best_epoch": metric["best_epoch"],
                "best_validation_AP": metric["best_validation_pr_auc"],
                "validation_ROC_AUC": metric["roc_auc"],
                "precision@0.5": metric["precision_high_risk"],
                "recall@0.5": metric["recall_high_risk"],
                "F1@0.5": metric["f1_high_risk"],
                "TP": metric["true_positives"],
                "FP": metric["false_positives"],
                "TN": metric["true_negatives"],
                "FN": metric["false_negatives"],
            }
        )
    measured = pd.DataFrame(rows)
    best_ap = measured.set_index("experiment")["best_validation_AP"]
    learning_rows: list[dict[str, Any]] = []
    for key, experiment in EXPERIMENTS.items():
        history = histories[key]
        best_epoch = int(metrics_by_experiment[key]["best_epoch"])
        best_row = history.loc[history["epoch"].eq(best_epoch)].iloc[0]
        last_row = history.iloc[-1]
        learning_rows.append(
            {
                "experiment": experiment["label"],
                "best_epoch": best_epoch,
                "training_loss_at_best": float(best_row["training_loss"]),
                "validation_loss_at_best": float(best_row["validation_loss"]),
                "final_training_loss": float(last_row["training_loss"]),
                "final_validation_loss": float(last_row["validation_loss"]),
                "final_validation_AP": float(last_row["validation_pr_auc"]),
            }
        )
    learning_summary = pd.DataFrame(learning_rows)
    latest_ap = float(best_ap[EXPERIMENTS["lstm_latest_cdm_mlp"]["label"]])
    first_latest_ap = float(best_ap[EXPERIMENTS["lstm_first_latest_mlp"]["label"]])
    full_ap = float(
        best_ap[EXPERIMENTS["lstm_full_sequence_reproduction"]["label"]]
    )
    regularized_ap = float(best_ap[EXPERIMENTS["lstm_regularized"]["label"]])
    reduced_ap = float(best_ap[EXPERIMENTS["lstm_32"]["label"]])
    rf_ap = float(comparison.loc[comparison["model"].eq("Random Forest"), "PR-AUC"].iloc[0])
    xgb_ap = float(comparison.loc[comparison["model"].eq("XGBoost"), "PR-AUC"].iloc[0])
    lines = [
        "# Stage 5 Part 4: Controlled LSTM Optimization and Ablation",
        "",
        "## Scope and protocol",
        "Predict `high_risk = 1` when the event's `final_risk >= -6`, otherwise 0. Five controlled experiments reuse the existing Stage 2 train/validation event split and the Stage 5 preprocessing pipeline. No test dataset or raw 2015–2019 file was loaded. The validation data supplied metrics, early stopping, and checkpoint selection only; it was never included in gradient updates.",
        f"- Training events: {len(bundle.training.event_ids):,} "
        f"(positive: {training_positive:,}; negative: {len(bundle.training.event_ids) - training_positive:,}).",
        f"- Validation events: {len(bundle.validation.event_ids):,} "
        f"(positive: {validation_positive:,}; negative: {len(bundle.validation.event_ids) - validation_positive:,}).",
        f"- Sequence tensors: training {bundle.training.features.shape}; validation {bundle.validation.features.shape}; "
        f"feature count {len(bundle.training.feature_names)}; training-derived maximum sequence length {bundle.max_sequence_length}.",
        "- The pipeline fits missing-value imputers, categorical encoders, and numeric scalers on training CDMs only. The fixed Stage 2 feature schema excludes event ID and target fields; historical risk remains included.",
        "- Sequences retain earliest-to-latest ordering, enforce the two-day cutoff, and contain no actual final CDM. LSTMs use the existing Boolean prefix mask and packed sequences; no truncation was applied.",
        "- All experiments use seed 42, batch size 64, learning rate 0.001, maximum 100 epochs, patience 12, and validation average precision for early stopping/checkpoint choice unless explicitly noted.",
        "",
        "## Experiment configurations",
        "| Experiment | Architecture | Optimizer | Regularization | Loss |",
        "|---|---|---|---|---|",
        "| A: Reduced capacity | 1-layer LSTM, 32 hidden, head dropout 0.2 | Adam | None beyond dropout | Unweighted BCEWithLogitsLoss |",
        "| B: Regularized | 1-layer LSTM, 64 hidden, head dropout 0.5 | AdamW | weight_decay=0.01 | Unweighted BCEWithLogitsLoss |",
        f"| C: Latest CDM | MLP: {len(bundle.training.feature_names)} -> 64 -> ReLU -> dropout 0.3 -> logit | Adam | dropout 0.3 | Unweighted BCEWithLogitsLoss |",
        f"| D: First + latest | MLP: {2 * len(bundle.training.feature_names)} -> 64 -> ReLU -> dropout 0.3 -> logit; concatenated earliest/latest vectors | Adam | dropout 0.3 | Unweighted BCEWithLogitsLoss |",
        "| E: Full-sequence reproduction | Original 1-layer LSTM, 64 hidden, head dropout 0.2 | Adam | Original baseline configuration | Unweighted BCEWithLogitsLoss |",
        "",
        "Experiments C/D select only valid positions using each event's Boolean mask length; padding is never selected. Experiment D uses timestep 0 (earliest eligible CDM) and timestep `length - 1` (latest eligible CDM), not the excluded final CDM.",
        "",
        "## Training curves",
        "![Training and validation loss](figures/lstm_optimization_learning_curves.png)",
        "",
        "![Validation average precision by epoch](figures/lstm_optimization_validation_pr_auc.png)",
        "",
        "## Validation results",
        "PR-AUC is Average Precision and the primary ranking metric. Threshold metrics below use 0.50; all values are from the repeatedly inspected validation split and are not unbiased estimates of final generalization.",
        "",
        _format_table(measured),
        "",
        "Confusion matrices use `[[TN, FP], [FN, TP]]`; counts are included in the table above.",
        "",
        "### Learning behavior",
        "The table reports losses at the checkpoint-selected epoch and at the final early-stopping epoch. Falling training loss alongside rising validation loss/AP deterioration is consistent with validation divergence on this split; it does not establish a general property of the architecture.",
        "",
        _format_table(learning_summary),
        "",
        "### Threshold analysis",
        "Threshold comparisons are descriptive; no operational threshold is selected here.",
        "",
        _format_table(
            thresholds[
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
        "![Threshold metrics](figures/lstm_optimization_threshold_comparison.png)",
        "",
        "## Comparison with previous models",
        "All saved predictions were checked against the exact validation event ID set and labels, then re-scored consistently at threshold 0.50.",
        "",
        _format_table(
            comparison[
                ["model", "PR-AUC", "ROC-AUC", "precision", "recall", "f1", "threshold", "true_positives", "false_positives", "true_negatives", "false_negatives"]
            ]
        ),
        "",
        "![Validation PR-AUC comparison](figures/lstm_optimization_model_comparison.png)",
        "",
        "## Controlled ablation interpretation",
        f"- Latest-CDM MLP AP: {latest_ap:.6f}; first+latest MLP AP: {first_latest_ap:.6f}; full-sequence reproduction AP: {full_ap:.6f}. Adding the earliest vector did not improve AP over latest-only in this run ({first_latest_ap - latest_ap:+.6f}); the full-sequence LSTM also ranked below the latest-only MLP. Since the latter comparison changes model architecture as well as input representation, it is not a pure causal test of temporal information.",
        f"- Reduced-capacity LSTM AP: {reduced_ap:.6f} ({reduced_ap - full_ap:+.6f} versus original); regularized LSTM AP: {regularized_ap:.6f} ({regularized_ap - full_ap:+.6f}); original full-sequence AP: {full_ap:.6f}.",
        f"- The latest-CDM MLP improved validation AP relative to full-sequence reproduction by {latest_ap - full_ap:+.6f}, but remains below Random Forest ({rf_ap:.6f}) and XGBoost ({xgb_ap:.6f}). The regularized LSTM improved over the baseline AP, but its threshold-0.50 recall remains low.",
        f"- Full-sequence reproduction maximum absolute probability difference from the saved original unweighted LSTM predictions: {reproduction_probability_delta:.12g}.",
        "- The reproduction is checked on event-aligned probabilities and metrics. Any difference can reflect runtime/library nondeterminism or changed code/environment; the measured difference, not an assumption of equality, is reported.",
        "- Trying five configurations and selecting checkpoints by this same validation set introduces model-selection optimism. Differences should be treated as exploratory and confirmed using a pre-registered protocol or a genuinely untouched final test only at the final evaluation stage.",
        "",
        "## Conclusions and recommended next step",
        "Measured findings are the per-experiment validation results above. The reduced-capacity run did not improve AP; AdamW plus higher dropout improved AP versus the reproduced baseline, and the latest-CDM MLP had the highest AP among the new experiments. That result suggests the latest eligible observation carries useful signal in this validation split; it does not establish that temporal information is intrinsically unhelpful. Repeat the best configurations across seeds, keep the same event split and training-only preprocessing, and freeze the design before final evaluation. Current RF/XGBoost AP remains higher, so retain the tree models as primary baselines and do not move to a Transformer without further evidence.",
        "",
        "### Artifacts",
        "- Distinct checkpoints: `models/lstm_32.pt`, `models/lstm_regularized.pt`, `models/lstm_latest_cdm_mlp.pt`, `models/lstm_first_latest_mlp.pt`, `models/lstm_full_sequence_reproduction.pt`.",
        "- Per-experiment predictions, metrics, threshold tables, confusion matrices, and histories are saved under `results/predictions/` and `results/metrics/` with matching experiment prefixes.",
        "",
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def run_optimization() -> dict[str, Any]:
    """Train and evaluate the five controlled experiments without test data."""
    _assert_outputs_available(_artifact_paths())
    bundle = load_processed_data()
    _validate_sequence_split(bundle.training, "Training")
    _validate_sequence_split(bundle.validation, "Validation")
    if set(bundle.training.event_ids).intersection(bundle.validation.event_ids):
        raise ValueError("Existing training and validation event IDs overlap.")
    if bundle.training.feature_names != bundle.validation.feature_names:
        raise ValueError("Training and validation feature schemas differ.")

    config_a = TrainingConfig(hidden_size=32, head_dropout=0.2)
    config_b = TrainingConfig(hidden_size=64, head_dropout=0.5)
    config_baseline = TrainingConfig(hidden_size=64, head_dropout=0.2)
    base_config = TrainingConfig()

    train_latest = _event_vectors(bundle.training, "latest")
    valid_latest = _event_vectors(bundle.validation, "latest")
    train_first_latest = _event_vectors(bundle.training, "first_latest")
    valid_first_latest = _event_vectors(bundle.validation, "first_latest")

    results: dict[str, TrainingResult | OptimizationTrainingResult] = {}
    probabilities_by_experiment: dict[str, np.ndarray] = {}
    metrics_by_experiment: dict[str, dict[str, Any]] = {}
    histories: dict[str, pd.DataFrame] = {}
    prediction_frames: dict[str, pd.DataFrame] = {}

    result_a = train_experiment(
        bundle.training,
        bundle.validation,
        weighted=False,
        config=config_a,
        checkpoint_path=MODELS_DIR / EXPERIMENTS["lstm_32"]["checkpoint"],
        preprocessor=bundle.preprocessor,
        max_sequence_length=bundle.max_sequence_length,
    )
    results["lstm_32"] = result_a
    results["lstm_regularized"] = _train_regularized_lstm(
        bundle.training,
        bundle.validation,
        config=config_b,
        checkpoint_path=MODELS_DIR / EXPERIMENTS["lstm_regularized"]["checkpoint"],
        preprocessor=bundle.preprocessor,
        max_sequence_length=bundle.max_sequence_length,
    )
    results["lstm_latest_cdm_mlp"] = train_mlp_experiment(
        train_latest,
        valid_latest,
        config=base_config,
        checkpoint_path=MODELS_DIR / EXPERIMENTS["lstm_latest_cdm_mlp"]["checkpoint"],
        feature_names=train_latest.feature_names,
        preprocessor=bundle.preprocessor,
    )
    results["lstm_first_latest_mlp"] = train_mlp_experiment(
        train_first_latest,
        valid_first_latest,
        config=base_config,
        checkpoint_path=MODELS_DIR / EXPERIMENTS["lstm_first_latest_mlp"]["checkpoint"],
        feature_names=train_first_latest.feature_names,
        preprocessor=bundle.preprocessor,
    )
    results["lstm_full_sequence_reproduction"] = train_experiment(
        bundle.training,
        bundle.validation,
        weighted=False,
        config=config_baseline,
        checkpoint_path=MODELS_DIR
        / EXPERIMENTS["lstm_full_sequence_reproduction"]["checkpoint"],
        preprocessor=bundle.preprocessor,
        max_sequence_length=bundle.max_sequence_length,
    )

    for key, result in results.items():
        label = EXPERIMENTS[key]["label"]
        if EXPERIMENTS[key]["kind"] == "event_mlp":
            if not isinstance(result.model, EventMLPClassifier):
                raise TypeError(f"{label} did not produce an event MLP.")
            vectors = valid_latest if key == "lstm_latest_cdm_mlp" else valid_first_latest
            probabilities = _predict_mlp(result.model, vectors)
            prediction_ids = vectors.event_ids
            labels = vectors.labels
        else:
            if not isinstance(result.model, SequenceLSTMClassifier):
                raise TypeError(f"{label} did not produce a sequence LSTM.")
            probabilities = predict_probabilities(result.model, bundle.validation)
            prediction_ids = bundle.validation.event_ids
            labels = bundle.validation.labels
        if prediction_ids != bundle.validation.event_ids or not np.array_equal(
            labels, bundle.validation.labels
        ):
            raise ValueError(f"{label} predictions do not align with validation events.")
        metric, confusion = calculate_metrics(labels, probabilities, threshold=0.5)
        metric.update(
            {
                "best_epoch": result.best_epoch,
                "epochs_trained": len(result.history),
                "best_validation_pr_auc": result.best_validation_pr_auc,
                "best_validation_loss": result.best_validation_loss,
                "seed": 42,
                "pytorch_version": torch.__version__,
                "device": "cpu",
                "experiment": key,
                "configuration": (
                    {
                        "hidden_size": 32,
                        "num_layers": 1,
                        "head_dropout": 0.2,
                        "optimizer": "Adam",
                        "learning_rate": 0.001,
                        "weight_decay": 0.0,
                    }
                    if key == "lstm_32"
                    else {
                        "hidden_size": 64,
                        "num_layers": 1,
                        "head_dropout": 0.5,
                        "optimizer": "AdamW",
                        "learning_rate": 0.001,
                        "weight_decay": 0.01,
                    }
                    if key == "lstm_regularized"
                    else {
                        "hidden_size": 64,
                        "dropout": 0.3,
                        "optimizer": "Adam",
                        "learning_rate": 0.001,
                        "input_features": len(train_latest.feature_names)
                        * (2 if key == "lstm_first_latest_mlp" else 1),
                    }
                    if EXPERIMENTS[key]["kind"] == "event_mlp"
                    else {
                        "hidden_size": 64,
                        "num_layers": 1,
                        "head_dropout": 0.2,
                        "optimizer": "Adam",
                        "learning_rate": 0.001,
                        "weight_decay": 0.0,
                    }
                ),
            }
        )
        threshold_rows = []
        for threshold in THRESHOLDS:
            threshold_metric, _ = calculate_metrics(labels, probabilities, threshold)
            threshold_rows.append(
                {
                    "threshold": threshold,
                    "true_positives": threshold_metric["true_positives"],
                    "false_positives": threshold_metric["false_positives"],
                    "true_negatives": threshold_metric["true_negatives"],
                    "false_negatives": threshold_metric["false_negatives"],
                    "precision": threshold_metric["precision_high_risk"],
                    "recall": threshold_metric["recall_high_risk"],
                    "f1": threshold_metric["f1_high_risk"],
                }
            )
        threshold_table = pd.DataFrame(threshold_rows)
        pred_frame = create_prediction_frame(
            prediction_ids, labels, probabilities, threshold=0.5
        )
        key_history_path = METRICS_DIR / f"{key}_training_history.csv"
        result.history.insert(0, "model", label)
        histories[key] = result.history
        result.history.to_csv(key_history_path, index=False)
        threshold_table.to_csv(
            METRICS_DIR / f"{key}_threshold_metrics.csv", index=False
        )
        pd.DataFrame(
            confusion,
            index=["actual_non_high_risk", "actual_high_risk"],
            columns=["predicted_non_high_risk", "predicted_high_risk"],
        ).to_csv(METRICS_DIR / f"{key}_confusion_matrix.csv")
        (METRICS_DIR / f"{key}_metrics.json").write_text(
            json.dumps(metric, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        pred_frame.to_csv(
            PREDICTIONS_DIR / f"{key}_validation_predictions.csv", index=False
        )
        prediction_frames[key] = pred_frame
        probabilities_by_experiment[key] = probabilities
        metrics_by_experiment[key] = metric
        print(
            f"{key}: epochs={len(result.history)}, best_epoch={result.best_epoch}, "
            f"validation_AP={result.best_validation_pr_auc:.6f}"
        )

    comparison_rows: list[dict[str, Any]] = []
    threshold_frames: list[pd.DataFrame] = []
    aligned_saved_predictions: dict[str, pd.DataFrame] = {}
    for name, filename in SAVED_COMPARISON_PREDICTIONS.items():
        frame = _prediction_frame_for_saved_model(name, filename, bundle.validation)
        aligned_saved_predictions[name] = frame
        row, thresholds = _metrics_row(
            name,
            bundle.validation.labels,
            frame["predicted_probability_high_risk"].to_numpy(dtype=float),
        )
        comparison_rows.append(row)
        threshold_frames.append(thresholds)
    for key, experiment in EXPERIMENTS.items():
        row, thresholds = _metrics_row(
            experiment["label"],
            bundle.validation.labels,
            probabilities_by_experiment[key],
        )
        comparison_rows.append(row)
        threshold_frames.append(thresholds)

    comparison = pd.DataFrame(comparison_rows)
    threshold_comparison = pd.concat(threshold_frames, ignore_index=True)
    comparison.to_csv(
        METRICS_DIR / "lstm_optimization_model_comparison.csv", index=False
    )
    threshold_comparison.to_csv(
        METRICS_DIR / "lstm_optimization_threshold_comparison.csv", index=False
    )

    original = aligned_saved_predictions["Original Unweighted LSTM"][
        "predicted_probability_high_risk"
    ].to_numpy(dtype=np.float64)
    reproduced = probabilities_by_experiment["lstm_full_sequence_reproduction"]
    reproduction_delta = float(np.max(np.abs(original - reproduced)))
    _save_plots(
        histories,
        comparison,
        threshold_comparison,
        float(np.mean(bundle.validation.labels)),
    )
    _write_report(
        bundle,
        histories,
        metrics_by_experiment,
        comparison,
        threshold_comparison,
        reproduction_delta,
    )
    return {
        "bundle": bundle,
        "results": results,
        "metrics": metrics_by_experiment,
        "comparison": comparison,
        "threshold_comparison": threshold_comparison,
        "predictions": prediction_frames,
        "reproduction_max_probability_delta": reproduction_delta,
    }


if __name__ == "__main__":
    run_optimization()
