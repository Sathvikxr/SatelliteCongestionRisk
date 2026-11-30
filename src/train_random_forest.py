"""Train and evaluate the Stage 3 Random Forest event classifier."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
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
from sklearn.pipeline import Pipeline

from src.config import (
    ELIGIBILITY_CUTOFF_DAYS,
    EVENT_ID_COLUMN,
    FINAL_RISK_COLUMN,
    HIGH_RISK_COLUMN,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RESULTS_DIR,
    TIME_TO_TCA_COLUMN,
)
from src.preprocessing import build_preprocessor

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
MODEL_PATH = MODELS_DIR / "random_forest_pipeline.joblib"
THRESHOLDS = (0.10, 0.20, 0.30, 0.40, 0.50)

SEQUENCE_SUMMARY_SUFFIXES = (
    "earliest",
    "latest",
    "mean",
    "std",
    "min",
    "max",
    "delta_latest_minus_earliest",
    "trend_per_day",
)
LOG10_FEATURES = {
    "t_position_covariance_det",
    "c_position_covariance_det",
}


def _numeric_feature_names(numeric_columns: list[str]) -> list[str]:
    return [
        (
            f"{column}__log10__{suffix}"
            if column in LOG10_FEATURES
            else f"{column}__{suffix}"
        )
        for column in numeric_columns
        for suffix in SEQUENCE_SUMMARY_SUFFIXES
    ]


def _prepare_numeric_values(
    numeric_values: np.ndarray, numeric_columns: list[str]
) -> np.ndarray:
    values = np.array(numeric_values, dtype=np.float64, copy=True)
    for column_index, column in enumerate(numeric_columns):
        if column in LOG10_FEATURES:
            column_values = values[:, column_index]
            positive = np.isfinite(column_values) & (column_values > 0)
            transformed = np.full(column_values.shape, np.nan, dtype=np.float64)
            transformed[positive] = np.log10(column_values[positive])
            values[:, column_index] = transformed
    return values


def _numeric_sequence_summaries(
    values: np.ndarray, time_to_tca: np.ndarray
) -> np.ndarray:
    """Vectorized summaries in SEQUENCE_SUMMARY_SUFFIXES order per feature."""
    values = np.array(values, dtype=np.float64, copy=True)
    values[~np.isfinite(values)] = np.nan
    valid = ~np.isnan(values)
    counts = valid.sum(axis=0)
    safe_counts = np.maximum(counts, 1)

    totals = np.where(valid, values, 0.0).sum(axis=0)
    means = totals / safe_counts
    centered = np.where(valid, values - means, 0.0)
    stds = np.full(values.shape[1], np.nan)
    has_multiple = counts > 1
    stds[has_multiple] = np.sqrt(
        (centered[:, has_multiple] ** 2).sum(axis=0)
        / (counts[has_multiple] - 1)
    )
    stds[counts == 1] = 0.0

    minima = np.min(np.where(valid, values, np.inf), axis=0)
    maxima = np.max(np.where(valid, values, -np.inf), axis=0)
    minima[counts == 0] = np.nan
    maxima[counts == 0] = np.nan

    earliest_indices = np.argmax(valid, axis=0)
    latest_indices = len(values) - 1 - np.argmax(valid[::-1], axis=0)
    earliest = values[earliest_indices, np.arange(values.shape[1])]
    latest = values[latest_indices, np.arange(values.shape[1])]
    earliest[counts == 0] = np.nan
    latest[counts == 0] = np.nan
    delta = latest - earliest

    elapsed_days = time_to_tca[0] - time_to_tca
    elapsed_matrix = np.broadcast_to(elapsed_days[:, None], values.shape)
    x_means = np.where(valid, elapsed_matrix, 0.0).sum(axis=0) / safe_counts
    y_means = means
    x_centered = np.where(valid, elapsed_matrix - x_means, 0.0)
    y_centered = np.where(valid, values - y_means, 0.0)
    denominator = (x_centered**2).sum(axis=0)
    slopes = np.full(values.shape[1], np.nan)
    has_trend = (counts > 1) & (denominator > 0)
    slopes[has_trend] = (
        (x_centered[:, has_trend] * y_centered[:, has_trend]).sum(axis=0)
        / denominator[has_trend]
    )

    summary_matrix = np.column_stack(
        (earliest, latest, means, stds, minima, maxima, delta, slopes)
    )
    return summary_matrix.reshape(-1)


def aggregate_event_sequence(
    event_id: object,
    sequence: pd.DataFrame,
    feature_columns: list[str],
) -> dict[str, Any]:
    """Aggregate a time-ordered eligible, non-final sequence into one event row."""
    if sequence.empty:
        raise ValueError(f"Event {event_id!r} has no eligible CDM rows.")
    if EVENT_ID_COLUMN in feature_columns or FINAL_RISK_COLUMN in feature_columns:
        raise ValueError("Event identifiers and final targets cannot be input features.")
    if HIGH_RISK_COLUMN in feature_columns:
        raise ValueError("high_risk cannot be an input feature.")
    if not set(feature_columns).issubset(sequence.columns):
        absent = sorted(set(feature_columns).difference(sequence.columns))
        raise ValueError(f"Sequence is missing configured input columns: {absent}")
    if TIME_TO_TCA_COLUMN not in sequence:
        raise ValueError(f"Sequence must include {TIME_TO_TCA_COLUMN!r}.")

    ordered = sequence.loc[:, feature_columns]
    time_to_tca = pd.to_numeric(ordered[TIME_TO_TCA_COLUMN], errors="coerce")
    if (
        time_to_tca.isna().any()
        or not np.isfinite(time_to_tca.to_numpy()).all()
        or not time_to_tca.ge(ELIGIBILITY_CUTOFF_DAYS).all()
    ):
        raise ValueError(
            f"Event {event_id!r} has a missing, non-finite, or ineligible CDM time."
        )
    if not time_to_tca.is_monotonic_decreasing:
        raise ValueError(
            f"Event {event_id!r} sequence is not ordered earliest-to-latest."
        )

    earliest_tca = float(time_to_tca.iloc[0])
    latest_tca = float(time_to_tca.iloc[-1])
    features: dict[str, Any] = {
        EVENT_ID_COLUMN: event_id,
        "eligible_cdm_count": int(len(ordered)),
        "sequence_duration_days": earliest_tca - latest_tca,
        "earliest_time_to_tca_days": earliest_tca,
        "latest_time_to_tca_days": latest_tca,
    }

    numeric_columns = ordered.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = [
        column for column in feature_columns if column not in numeric_columns
    ]

    numeric_values = _prepare_numeric_values(
        ordered[numeric_columns].to_numpy(dtype=np.float64), numeric_columns
    )
    summaries = _numeric_sequence_summaries(
        numeric_values, time_to_tca.to_numpy(dtype=np.float64)
    )
    summary_names = _numeric_feature_names(numeric_columns)
    features.update(zip(summary_names, summaries))

    for column in categorical_columns:
        values = ordered[column]
        nonmissing = values.dropna()
        mode = nonmissing.mode()
        features[f"{column}__earliest"] = (
            values.iloc[0] if pd.notna(values.iloc[0]) else np.nan
        )
        features[f"{column}__latest"] = (
            values.iloc[-1] if pd.notna(values.iloc[-1]) else np.nan
        )
        features[f"{column}__mode"] = mode.iloc[0] if not mode.empty else np.nan

    return features


def build_event_feature_table(
    sequences: dict[object, pd.DataFrame],
    feature_columns: list[str],
) -> pd.DataFrame:
    """Create exactly one feature row per event, preserving sequence dictionary order."""
    if not sequences:
        raise ValueError("Cannot build event features from an empty sequence mapping.")
    first_sequence = next(iter(sequences.values()))
    numeric_columns = first_sequence.loc[:, feature_columns].select_dtypes(
        include=["number"]
    ).columns.tolist()
    categorical_columns = [
        column for column in feature_columns if column not in numeric_columns
    ]
    event_ids = list(sequences)
    numeric_names = _numeric_feature_names(numeric_columns)
    numeric_names = [
        "eligible_cdm_count",
        "sequence_duration_days",
        "earliest_time_to_tca_days",
        "latest_time_to_tca_days",
        *numeric_names,
    ]
    numeric_matrix = np.empty((len(event_ids), len(numeric_names)), dtype=np.float64)
    categorical_values: dict[str, list[object]] = {
        f"{column}__{summary}": []
        for column in categorical_columns
        for summary in ("earliest", "latest", "mode")
    }

    for row_index, event_id in enumerate(event_ids):
        sequence = sequences[event_id]
        if sequence.empty:
            raise ValueError(f"Event {event_id!r} has no eligible CDM rows.")
        if EVENT_ID_COLUMN in feature_columns or FINAL_RISK_COLUMN in feature_columns:
            raise ValueError("Event identifiers and final targets cannot be input features.")
        if HIGH_RISK_COLUMN in feature_columns:
            raise ValueError("high_risk cannot be an input feature.")
        if not set(feature_columns).issubset(sequence.columns):
            absent = sorted(set(feature_columns).difference(sequence.columns))
            raise ValueError(f"Sequence is missing configured input columns: {absent}")

        ordered = sequence.loc[:, feature_columns]
        times = pd.to_numeric(
            ordered[TIME_TO_TCA_COLUMN], errors="coerce"
        ).to_numpy(dtype=np.float64)
        if (
            not np.isfinite(times).all()
            or np.any(times < ELIGIBILITY_CUTOFF_DAYS)
            or np.any(times[:-1] < times[1:])
        ):
            raise ValueError(
                f"Event {event_id!r} has invalid cutoff values or chronological order."
            )
        numeric_values = _prepare_numeric_values(
            ordered[numeric_columns].to_numpy(dtype=np.float64), numeric_columns
        )
        summaries = _numeric_sequence_summaries(numeric_values, times)
        numeric_matrix[row_index] = np.concatenate(
            (
                np.array(
                    [
                        len(ordered),
                        times[0] - times[-1],
                        times[0],
                        times[-1],
                    ],
                    dtype=np.float64,
                ),
                summaries,
            )
        )

        for column in categorical_columns:
            values = ordered[column]
            nonmissing = values.dropna()
            mode = nonmissing.mode()
            categorical_values[f"{column}__earliest"].append(
                values.iloc[0] if pd.notna(values.iloc[0]) else np.nan
            )
            categorical_values[f"{column}__latest"].append(
                values.iloc[-1] if pd.notna(values.iloc[-1]) else np.nan
            )
            categorical_values[f"{column}__mode"].append(
                mode.iloc[0] if not mode.empty else np.nan
            )

    features = pd.DataFrame(numeric_matrix, columns=numeric_names)
    features.insert(0, EVENT_ID_COLUMN, event_ids)
    for name, values in categorical_values.items():
        features[name] = values
    if features[EVENT_ID_COLUMN].duplicated().any():
        raise ValueError("Feature aggregation produced duplicate event IDs.")
    return features.loc[
        :,
        [
            EVENT_ID_COLUMN,
            *numeric_names[4:],
            *numeric_names[:4],
            *categorical_values,
        ],
    ]


def feature_matrix(
    event_features: pd.DataFrame, expected_feature_columns: list[str]
) -> pd.DataFrame:
    """Separate the event key and enforce the approved model feature schema."""
    forbidden = {EVENT_ID_COLUMN, FINAL_RISK_COLUMN, HIGH_RISK_COLUMN}
    if forbidden.intersection(expected_feature_columns):
        raise ValueError("Event ID or target columns are included in model feature schema.")
    missing_columns = set(expected_feature_columns).difference(event_features.columns)
    if missing_columns:
        raise ValueError(f"Engineered event features are missing: {sorted(missing_columns)}")
    return event_features.loc[:, expected_feature_columns]


def threshold_metrics(
    labels: np.ndarray, probabilities: np.ndarray
) -> pd.DataFrame:
    rows = []
    for threshold in THRESHOLDS:
        predictions = probabilities >= threshold
        rows.append(
            {
                "threshold": threshold,
                "precision": precision_score(
                    labels, predictions, zero_division=0
                ),
                "recall": recall_score(labels, predictions, zero_division=0),
                "f1": f1_score(labels, predictions, zero_division=0),
            }
        )
    return pd.DataFrame(rows)


def save_plots(
    labels: np.ndarray,
    probabilities: np.ndarray,
    confusion: np.ndarray,
    importances: pd.DataFrame,
    thresholds: pd.DataFrame,
) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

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
        title="Random Forest validation confusion matrix",
    )
    for (row, column), value in np.ndenumerate(confusion):
        axis.text(column, row, f"{value:,}", ha="center", va="center")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "random_forest_confusion_matrix.png", dpi=150)
    plt.close(fig)

    precision, recall, _ = precision_recall_curve(labels, probabilities)
    fig, axis = plt.subplots(figsize=(7, 5))
    axis.plot(recall, precision, label="Random Forest")
    axis.axhline(labels.mean(), linestyle="--", color="gray", label="Positive prevalence")
    axis.set(
        xlabel="Recall",
        ylabel="Precision",
        title="Validation precision-recall curve",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "random_forest_precision_recall.png", dpi=150)
    plt.close(fig)

    false_positive_rate, true_positive_rate, _ = roc_curve(labels, probabilities)
    fig, axis = plt.subplots(figsize=(7, 5))
    axis.plot(false_positive_rate, true_positive_rate, label="Random Forest")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    axis.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="Validation ROC curve",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "random_forest_roc.png", dpi=150)
    plt.close(fig)

    top = importances.head(20).sort_values("importance")
    fig_height = max(7, 0.35 * len(top))
    fig, axis = plt.subplots(figsize=(11, fig_height))
    axis.barh(top["feature"], top["importance"])
    axis.set(
        xlabel="Mean decrease in impurity importance",
        title="Top 20 Random Forest feature importances",
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "random_forest_feature_importance.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 5))
    for metric in ("precision", "recall", "f1"):
        axis.plot(
            thresholds["threshold"],
            thresholds[metric],
            marker="o",
            label=metric.capitalize(),
        )
    axis.set(
        xlabel="Classification threshold",
        ylabel="Score",
        title="Validation metrics versus classification threshold",
        xticks=list(THRESHOLDS),
        ylim=(0, 1),
    )
    axis.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "random_forest_threshold_metrics.png", dpi=150)
    plt.close(fig)


def _format_metric(value: float) -> str:
    return f"{value:.4f}"


def write_report(
    *,
    train_metadata: pd.DataFrame,
    validation_metadata: pd.DataFrame,
    train_features: pd.DataFrame,
    validation_features: pd.DataFrame,
    metrics: dict[str, float],
    confusion: np.ndarray,
    thresholds: pd.DataFrame,
    importances: pd.DataFrame,
    event_feature_columns: list[str],
    transformed_feature_names: list[str],
) -> None:
    top_importances = importances.head(20).copy()
    top_importances["importance"] = top_importances["importance"].map(
        lambda value: f"{value:.6f}"
    )
    threshold_table = thresholds.copy()
    for column in ("precision", "recall", "f1"):
        threshold_table[column] = threshold_table[column].map(
            lambda value: f"{value:.4f}"
        )
    model_metrics = "\n".join(
        f"- **{name}:** {_format_metric(value)}."
        for name, value in metrics.items()
    )
    report_lines = [
        "# Stage 3: Random Forest Validation Report",
        "",
        "## Problem definition",
        "Binary event-level classification: predict `high_risk = 1` when the actual "
        "final CDM `final_risk >= -6`; otherwise predict `0`. Validation predictions "
        "use a probability threshold of 0.50 unless a different threshold is stated. "
        "No threshold was selected using test data.",
        "",
        "## Dataset summary",
        "Only the processed Stage 2 event sequences and event metadata were used. "
        "The original CSV and `test_data.csv` were not loaded.",
        f"- Training events: **{len(train_metadata):,}** "
        f"({int(train_metadata[HIGH_RISK_COLUMN].sum()):,} high-risk).",
        f"- Validation events: **{len(validation_metadata):,}** "
        f"({int(validation_metadata[HIGH_RISK_COLUMN].sum()):,} high-risk).",
        f"- Event feature rows: {len(train_features):,} training and "
        f"{len(validation_features):,} validation; IDs are disjoint.",
        "- Class prevalence: "
        f"{train_metadata[HIGH_RISK_COLUMN].mean():.2%} in training and "
        f"{validation_metadata[HIGH_RISK_COLUMN].mean():.2%} in validation.",
        "",
        "## Event-level feature engineering",
        "Each Stage 2 sequence contributes exactly one event vector. The sequence "
        "is already ordered earliest warning to latest eligible non-final warning. "
        "For numeric CDM fields the vector contains earliest/latest values, mean, "
        "sample standard deviation (zero for a singleton), min/max, latest-minus-earliest "
        "change, and a linear slope per elapsed day when at least two valid time points "
        "exist. Slopes with insufficient observations remain missing for imputation.",
        "Additional features are eligible CDM count, sequence duration, earliest and "
        "latest `time_to_tca`. `risk`, `miss_distance`, `relative_speed`, and "
        "`max_risk_estimate` receive the same explicitly named temporal summaries. "
        "The two documented covariance-determinant inputs are converted to log10 "
        "before summary statistics: their observed magnitude exceeds the float32 "
        "range accepted by scikit-learn trees. Non-positive values are treated as "
        "missing and imputed from training data.",
        "",
        "Categorical `c_object_type` is summarized as earliest, latest, and mode, then "
        "one-hot encoded.",
        "The actual final CDM is excluded from all input sequences, including cases "
        "where its own `time_to_tca` is at least two days. Thus the event's target risk "
        "cannot be included as an event feature. `event_id`, `final_risk`, and `high_risk` "
        "are not part of the estimator feature matrix.",
        "",
        "## Preprocessing",
        "A scikit-learn pipeline fits numerical median imputation, categorical "
        "most-frequent imputation, and one-hot encoding with `handle_unknown='ignore'` "
        "on training event rows only. Validation features are only transformed. "
        "Feature names are preserved with `get_feature_names_out`; no scaling is used.",
        "",
        "## Random Forest configuration",
        "- `n_estimators=300`, `random_state=42`, `class_weight='balanced'`, "
        "`n_jobs=-1`.",
        "- Validation uses the pre-existing event-level split; no resplitting and no "
        "test-set use.",
        "- The principal objective is high-risk retrieval and precision-recall behavior, "
        "not raw accuracy alone.",
        "",
        "## Validation metrics at threshold 0.50",
        model_metrics,
        "",
        "Confusion matrix, rows = actual class `[0, 1]`, columns = predicted class `[0, 1]`:",
        "",
        f"| | Predicted 0 | Predicted 1 |",
        "| --- | ---: | ---: |",
        f"| Actual 0 | {confusion[0, 0]:,} | {confusion[0, 1]:,} |",
        f"| Actual 1 | {confusion[1, 0]:,} | {confusion[1, 1]:,} |",
        "",
        f"The model found {confusion[1, 1]:,} of "
        f"{confusion[1, 0] + confusion[1, 1]:,} actual high-risk events at threshold "
        "0.50, while marking "
        f"{confusion[0, 1]:,} non-high-risk events as high-risk. This threshold trades "
        "missed high-risk cases against false alarms; do not interpret accuracy alone "
        "as operational suitability.",
        "",
        "## Threshold comparison",
        "These validation-only operating points are reported for comparison; no "
        "test-set threshold tuning was performed.",
        "",
        "| Threshold | Precision | Recall | F1 |",
        "| ---: | ---: | ---: | ---: |",
        *[
            f"| {row.threshold:.2f} | {row.precision} | {row.recall} | {row.f1} |"
            for row in threshold_table.itertuples(index=False)
        ],
        "",
        "## Top 20 feature importances",
        "Importance is Random Forest mean decrease in impurity. These values describe "
        "how the fitted trees used features; they do not establish causal effects. "
        "Strong importance for early/late risk or its trend may indicate that historical "
        "risk estimates track later event risk; distance, speed, and uncertainty "
        "summaries may capture changing conjunction geometry or estimate confidence. "
        "These are possible interpretations, not causal findings.",
        "",
        "| Rank | Feature | Importance |",
        "| ---: | --- | ---: |",
        *[
            f"| {index} | `{row.feature}` | {row.importance} |"
            for index, row in enumerate(top_importances.itertuples(index=False), start=1)
        ],
        "",
        f"The event-level feature matrix contains {len(event_feature_columns)} engineered "
        f"columns before categorical one-hot expansion; the fitted estimator received "
        f"{len(transformed_feature_names)} transformed columns.",
        "",
        "## Limitations and observations",
        "- Validation results estimate performance only for this held-out event split; "
        "generalization to future operational data is not established.",
        "- High-risk events are a minority, so threshold choice and false-negative "
        "consequences need domain review.",
        "- Impurity importance can favor features with many possible split points and "
        "should be complemented by other explainability analyses before scientific claims.",
        "- Random Forest probabilities and thresholds are not necessarily calibrated "
        "for deployment.",
        "- No XGBoost, LSTM, Transformer, or test-data evaluation was performed.",
        "",
        "## Artifacts",
        "- `models/random_forest_pipeline.joblib` — fitted preprocessing and classifier "
        "pipeline plus feature schema and metadata.",
        "- `results/predictions/random_forest_validation_predictions.csv`.",
        "- Metrics CSV/JSON and plots are saved under `results/metrics/` and "
        "`results/figures/`.",
        "",
    ]
    (RESULTS_DIR / "random_forest_report.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )


def main() -> None:
    with (PROCESSED_DATA_DIR / "train_sequences.pkl").open("rb") as file:
        training_sequences: dict[object, pd.DataFrame] = pickle.load(file)
    with (PROCESSED_DATA_DIR / "validation_sequences.pkl").open("rb") as file:
        validation_sequences: dict[object, pd.DataFrame] = pickle.load(file)

    train_metadata = pd.read_csv(PROCESSED_DATA_DIR / "train_events.csv")
    validation_metadata = pd.read_csv(PROCESSED_DATA_DIR / "validation_events.csv")
    raw_feature_columns: list[str] = json.loads(
        (PROCESSED_DATA_DIR / "feature_columns.json").read_text(encoding="utf-8")
    )
    forbidden = {EVENT_ID_COLUMN, FINAL_RISK_COLUMN, HIGH_RISK_COLUMN}
    if forbidden.intersection(raw_feature_columns):
        raise ValueError("Stage 2 feature schema contains event identifiers or targets.")
    if set(training_sequences) != set(train_metadata[EVENT_ID_COLUMN]):
        raise ValueError("Training sequence IDs do not match training event metadata.")
    if set(validation_sequences) != set(validation_metadata[EVENT_ID_COLUMN]):
        raise ValueError("Validation sequence IDs do not match validation event metadata.")
    if set(training_sequences).intersection(validation_sequences):
        raise ValueError("Training and validation event IDs overlap.")

    print("Aggregating training event sequences...", flush=True)
    training_event_features = build_event_feature_table(
        training_sequences, raw_feature_columns
    )
    print("Aggregating validation event sequences...", flush=True)
    validation_event_features = build_event_feature_table(
        validation_sequences, raw_feature_columns
    )
    event_feature_columns = [
        column for column in training_event_features.columns
        if column != EVENT_ID_COLUMN
    ]
    if event_feature_columns != [
        column for column in validation_event_features.columns
        if column != EVENT_ID_COLUMN
    ]:
        raise ValueError("Training and validation engineered feature schemas differ.")
    X_train = feature_matrix(training_event_features, event_feature_columns)
    X_validation = feature_matrix(validation_event_features, event_feature_columns)

    train_labeled = train_metadata.set_index(EVENT_ID_COLUMN)
    validation_labeled = validation_metadata.set_index(EVENT_ID_COLUMN)
    y_train = train_labeled.loc[training_event_features[EVENT_ID_COLUMN], HIGH_RISK_COLUMN]
    y_validation = validation_labeled.loc[
        validation_event_features[EVENT_ID_COLUMN], HIGH_RISK_COLUMN
    ].to_numpy(dtype=int)
    if y_train.isna().any() or not set(y_train.unique()).issubset({0, 1}):
        raise ValueError("Training target must contain only known binary labels.")

    classifier = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1,
    )
    model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X_train)),
            ("classifier", classifier),
        ]
    )
    print("Fitting Random Forest pipeline...", flush=True)
    model.fit(X_train, y_train.to_numpy(dtype=int))
    print("Scoring validation events...", flush=True)
    positive_class_index = int(
        np.flatnonzero(model.named_steps["classifier"].classes_ == 1)[0]
    )
    probabilities = model.predict_proba(X_validation)[:, positive_class_index]
    validation_predictions = probabilities >= 0.50

    metrics = {
        "accuracy": float(accuracy_score(y_validation, validation_predictions)),
        "precision_high_risk": float(
            precision_score(y_validation, validation_predictions, zero_division=0)
        ),
        "recall_high_risk": float(
            recall_score(y_validation, validation_predictions, zero_division=0)
        ),
        "f1_high_risk": float(
            f1_score(y_validation, validation_predictions, zero_division=0)
        ),
        "pr_auc_average_precision": float(
            average_precision_score(y_validation, probabilities)
        ),
        "roc_auc": float(roc_auc_score(y_validation, probabilities)),
    }
    confusion = confusion_matrix(y_validation, validation_predictions, labels=[0, 1])
    threshold_table = threshold_metrics(y_validation, probabilities)
    preprocessor = model.named_steps["preprocessor"]
    transformed_feature_names = preprocessor.get_feature_names_out().tolist()
    estimator = model.named_steps["classifier"]
    importances = pd.DataFrame(
        {
            "feature": transformed_feature_names,
            "importance": estimator.feature_importances_,
        }
    ).sort_values("importance", ascending=False, ignore_index=True)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": model,
            "event_feature_columns": event_feature_columns,
            "raw_cdm_feature_columns": raw_feature_columns,
            "positive_class": 1,
            "classification_threshold": 0.50,
        },
        MODEL_PATH,
    )

    predictions = validation_event_features[[EVENT_ID_COLUMN]].copy()
    predictions["final_risk"] = validation_labeled.loc[
        predictions[EVENT_ID_COLUMN], FINAL_RISK_COLUMN
    ].to_numpy()
    predictions[HIGH_RISK_COLUMN] = y_validation
    predictions["predicted_probability_high_risk"] = probabilities
    predictions["predicted_high_risk_at_0_50"] = validation_predictions.astype(int)
    predictions.to_csv(
        PREDICTIONS_DIR / "random_forest_validation_predictions.csv", index=False
    )

    threshold_table.to_csv(
        METRICS_DIR / "random_forest_threshold_metrics.csv", index=False
    )
    importances.to_csv(
        METRICS_DIR / "random_forest_feature_importances.csv", index=False
    )
    pd.DataFrame(
        confusion,
        index=["actual_0", "actual_1"],
        columns=["predicted_0", "predicted_1"],
    ).to_csv(METRICS_DIR / "random_forest_confusion_matrix.csv")
    (METRICS_DIR / "random_forest_metrics.json").write_text(
        json.dumps(
            {
                **metrics,
                "validation_events": len(validation_metadata),
                "validation_positive_events": int(y_validation.sum()),
                "classification_threshold": 0.50,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    save_plots(y_validation, probabilities, confusion, importances, threshold_table)
    write_report(
        train_metadata=train_metadata,
        validation_metadata=validation_metadata,
        train_features=training_event_features,
        validation_features=validation_event_features,
        metrics=metrics,
        confusion=confusion,
        thresholds=threshold_table,
        importances=importances,
        event_feature_columns=event_feature_columns,
        transformed_feature_names=transformed_feature_names,
    )

    print(f"Training events: {len(train_metadata):,}")
    print(f"Validation events: {len(validation_metadata):,}")
    print(f"Engineered features: {len(event_feature_columns):,}")
    print(f"Transformed model features: {len(transformed_feature_names):,}")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    print("Confusion matrix [actual rows 0,1; predicted columns 0,1]:")
    print(confusion)
    print(f"Model: {MODEL_PATH}")
    print(f"Report: {RESULTS_DIR / 'random_forest_report.md'}")


if __name__ == "__main__":
    main()
