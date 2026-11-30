"""Train, evaluate, and report Stage 4 XGBoost classification."""

from __future__ import annotations

import importlib.util
import json
import pickle
from typing import Any

import joblib
import matplotlib
import xgboost as xgb

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
from xgboost import XGBClassifier

from src.config import (
    EVENT_ID_COLUMN,
    FINAL_RISK_COLUMN,
    HIGH_RISK_COLUMN,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    RESULTS_DIR,
)
from src.preprocessing import build_preprocessor
from src.train_random_forest import (
    build_event_feature_table,
    feature_matrix,
)

MODELS_DIR = PROJECT_ROOT / "models"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"

XGBOOST_MODEL_PATH = MODELS_DIR / "xgboost_pipeline.joblib"
XGBOOST_PREPROCESSOR_PATH = MODELS_DIR / "xgboost_preprocessor.joblib"
XGBOOST_BOOSTER_PATH = MODELS_DIR / "xgboost_model.json"
THRESHOLDS = (0.10, 0.20, 0.30, 0.40, 0.50)


def create_xgb_classifier(
    scale_pos_weight: float, n_estimators: int = 300, n_jobs: int = 4
) -> XGBClassifier:
    """Create the common deterministic XGBoost configuration."""
    return XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        eval_metric="aucpr",
        tree_method="hist",
        scale_pos_weight=scale_pos_weight,
        n_jobs=n_jobs,
        verbosity=0,
    )


def calculate_metrics(
    labels: np.ndarray, probabilities: np.ndarray, threshold: float = 0.50
) -> tuple[dict[str, float], np.ndarray]:
    predictions = probabilities >= threshold
    metrics = {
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
    }
    return metrics, confusion_matrix(labels, predictions, labels=[0, 1])


def build_threshold_table(
    labels: np.ndarray, probabilities: np.ndarray
) -> pd.DataFrame:
    rows = []
    for threshold in THRESHOLDS:
        predicted = probabilities >= threshold
        matrix = confusion_matrix(labels, predicted, labels=[0, 1])
        tn, fp, fn, tp = matrix.ravel()
        rows.append(
            {
                "threshold": threshold,
                "true_positives": int(tp),
                "false_positives": int(fp),
                "true_negatives": int(tn),
                "false_negatives": int(fn),
                "precision": float(precision_score(labels, predicted, zero_division=0)),
                "recall": float(recall_score(labels, predicted, zero_division=0)),
                "f1": float(f1_score(labels, predicted, zero_division=0)),
            }
        )
    return pd.DataFrame(rows)


def extract_importance(
    model: XGBClassifier, feature_names: list[str]
) -> pd.DataFrame:
    """Return all model feature importance types with explicit engineered names."""
    scores = {
        importance_type: model.get_booster().get_score(importance_type=importance_type)
        for importance_type in ("gain", "weight", "cover")
    }
    rows = []
    for index, name in enumerate(feature_names):
        booster_key = f"f{index}"
        rows.append(
            {
                "feature": name,
                "gain": float(scores["gain"].get(booster_key, 0.0)),
                "weight": float(scores["weight"].get(booster_key, 0.0)),
                "cover": float(scores["cover"].get(booster_key, 0.0)),
            }
        )
    return pd.DataFrame(rows).sort_values(
        "gain", ascending=False, ignore_index=True
    )


def create_comparison_tables(
    labels: np.ndarray,
    validation_ids: pd.Series[Any],
    xgb_probabilities: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compare same validation events and thresholds against saved RF outputs."""
    rf_metrics_path = METRICS_DIR / "random_forest_metrics.json"
    rf_predictions_path = (
        PREDICTIONS_DIR / "random_forest_validation_predictions.csv"
    )
    rf_thresholds_path = METRICS_DIR / "random_forest_threshold_metrics.csv"
    required = (rf_metrics_path, rf_predictions_path, rf_thresholds_path)
    if not all(path.is_file() for path in required):
        raise FileNotFoundError(
            "Stage 3 Random Forest metrics, predictions, and threshold metrics "
            "must exist before comparison."
        )

    rf_metrics = json.loads(rf_metrics_path.read_text(encoding="utf-8"))
    rf_predictions = pd.read_csv(rf_predictions_path)
    expected_ids = list(validation_ids)
    if (
        rf_predictions[EVENT_ID_COLUMN].duplicated().any()
        or set(rf_predictions[EVENT_ID_COLUMN]) != set(expected_ids)
    ):
        raise ValueError(
            "Random Forest validation predictions do not match XGBoost validation IDs."
        )
    rf_predictions = rf_predictions.set_index(EVENT_ID_COLUMN).loc[expected_ids]
    if not np.array_equal(
        rf_predictions[HIGH_RISK_COLUMN].to_numpy(dtype=int), labels
    ):
        raise ValueError("Random Forest and XGBoost validation labels differ.")
    rf_probabilities = rf_predictions[
        "predicted_probability_high_risk"
    ].to_numpy(dtype=float)

    xgb_metrics, _ = calculate_metrics(labels, xgb_probabilities)
    comparison = pd.DataFrame(
        [
            {
                "model": "Random Forest",
                "precision": rf_metrics["precision_high_risk"],
                "recall": rf_metrics["recall_high_risk"],
                "f1": rf_metrics["f1_high_risk"],
                "pr_auc": rf_metrics["pr_auc_average_precision"],
                "roc_auc": rf_metrics["roc_auc"],
            },
            {
                "model": "XGBoost",
                "precision": xgb_metrics["precision_high_risk"],
                "recall": xgb_metrics["recall_high_risk"],
                "f1": xgb_metrics["f1_high_risk"],
                "pr_auc": xgb_metrics["pr_auc_average_precision"],
                "roc_auc": xgb_metrics["roc_auc"],
            },
        ]
    )
    xgb_thresholds = build_threshold_table(labels, xgb_probabilities)
    rf_thresholds = build_threshold_table(labels, rf_probabilities)
    threshold_comparison = rf_thresholds.merge(
        xgb_thresholds,
        on="threshold",
        suffixes=("_random_forest", "_xgboost"),
        validate="one_to_one",
    )
    comparison_info = {
        "random_forest_metrics": rf_metrics,
        "random_forest_thresholds": rf_thresholds,
        "random_forest_probabilities": rf_probabilities,
    }
    return comparison, threshold_comparison, comparison_info


def save_shap_plot(
    model: XGBClassifier,
    validation_matrix: Any,
    feature_names: list[str],
) -> str:
    if importlib.util.find_spec("shap") is None:
        return "SHAP is not installed; SHAP summary was skipped."

    try:
        import shap

        sample_count = min(300, validation_matrix.shape[0])
        sample = validation_matrix[:sample_count]
        if hasattr(sample, "toarray"):
            sample = sample.toarray()
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[-1]
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        shap.summary_plot(
            shap_values,
            sample,
            feature_names=feature_names,
            show=False,
            max_display=20,
        )
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "xgboost_shap_summary.png", dpi=150, bbox_inches="tight")
        plt.close()
        return (
            f"SHAP summary generated for a deterministic sample of "
            f"{sample_count} validation events. The sample is used only for "
            "post-fit explanation, not for fitting."
        )
    except (ImportError, ValueError, RuntimeError, TypeError) as error:
        return f"SHAP summary was skipped because explanation failed: {error}"


def save_plots(
    labels: np.ndarray,
    probabilities: np.ndarray,
    confusion: np.ndarray,
    importance: pd.DataFrame,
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
        title="XGBoost validation confusion matrix",
    )
    for (row, column), value in np.ndenumerate(confusion):
        axis.text(column, row, f"{value:,}", ha="center", va="center")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "xgboost_confusion_matrix.png", dpi=150)
    plt.close(fig)

    precision, recall, _ = precision_recall_curve(labels, probabilities)
    fig, axis = plt.subplots(figsize=(7, 5))
    axis.plot(recall, precision, label="XGBoost")
    axis.axhline(labels.mean(), linestyle="--", color="gray", label="Positive prevalence")
    axis.set(
        xlabel="Recall",
        ylabel="Precision",
        title="XGBoost validation precision-recall curve",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "xgboost_precision_recall.png", dpi=150)
    plt.close(fig)

    false_positive_rate, true_positive_rate, _ = roc_curve(labels, probabilities)
    fig, axis = plt.subplots(figsize=(7, 5))
    axis.plot(false_positive_rate, true_positive_rate, label="XGBoost")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    axis.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="XGBoost validation ROC curve",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "xgboost_roc.png", dpi=150)
    plt.close(fig)

    top_gain = importance.head(20).sort_values("gain")
    fig, axis = plt.subplots(figsize=(11, max(7, 0.35 * len(top_gain))))
    axis.barh(top_gain["feature"], top_gain["gain"])
    axis.set(
        xlabel="Average gain",
        title="Top 20 XGBoost features by gain",
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "xgboost_feature_importance_gain.png", dpi=150)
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
        title="XGBoost validation metrics versus threshold",
        xticks=list(THRESHOLDS),
        ylim=(0, 1),
    )
    axis.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "xgboost_threshold_metrics.png", dpi=150)
    plt.close(fig)


def _markdown_table(frame: pd.DataFrame, digits: int = 4) -> str:
    if frame.empty:
        return "_No results._"
    headers = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        values = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                values.append(f"{value:.{digits}f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_report(
    *,
    training: pd.DataFrame,
    validation: pd.DataFrame,
    metrics: dict[str, float],
    confusion: np.ndarray,
    thresholds: pd.DataFrame,
    comparison: pd.DataFrame,
    threshold_comparison: pd.DataFrame,
    importance: pd.DataFrame,
    scale_pos_weight: float,
    alternative_scores: pd.DataFrame,
    shap_status: str,
    event_feature_count: int,
    transformed_feature_count: int,
) -> None:
    metrics_frame = pd.DataFrame(
        [{"metric": name, "value": value} for name, value in metrics.items()]
    )
    metrics_frame["value"] = metrics_frame["value"].map(lambda value: f"{value:.4f}")
    top_gain = importance.head(20).copy()
    top_gain["gain"] = top_gain["gain"].map(lambda value: f"{value:.6f}")
    report_lines = [
        "# Stage 4: XGBoost Classification Report",
        "",
        "## Objective",
        "Predict event-level `high_risk` (1) versus non-high-risk (0), where high-risk "
        "means actual `final_risk >= -6`. The default operating threshold is 0.50; "
        "validation thresholds are compared but no test set is used to choose one.",
        "",
        "## Dataset and class distribution",
        "Uses Stage 2 processed sequences and metadata, and the same event-level "
        "training/validation split used by Random Forest. No original or test CSV was read.",
        f"- Training events: {len(training):,}; positives {int(training[HIGH_RISK_COLUMN].sum()):,}; "
        f"negatives {int((training[HIGH_RISK_COLUMN] == 0).sum()):,}.",
        f"- Validation events: {len(validation):,}; positives "
        f"{int(validation[HIGH_RISK_COLUMN].sum()):,}; negatives "
        f"{int((validation[HIGH_RISK_COLUMN] == 0).sum()):,}.",
        "- Event IDs are disjoint between splits.",
        "",
        "## Feature engineering",
        "Reuses `build_event_feature_table` and the same Stage 2 sequence inputs, "
        "cutoff/exclusion rules, chronological ordering, categorical summaries, "
        "numeric temporal statistics, and covariance-determinant log10 transformation "
        "used for Random Forest. This gives one feature row per event. Historical "
        "eligible non-final CDM `risk` values are included; the actual final CDM and "
        "`event_id`, `final_risk`, and `high_risk` are excluded from model inputs.",
        "",
        "## XGBoost architecture and preprocessing",
        "Uses `XGBClassifier` with histogram-based tree construction, binary logistic "
        "probabilities, and `eval_metric='aucpr'`. Training-derived preprocessing "
        "uses median numerical imputation and maps missing categorical values to an "
        "explicit `__missing__` category before one-hot encoding "
        "(`handle_unknown='ignore'`). The fitted preprocessor "
        "is not refit on validation data. Log10-transformed covariance determinant "
        "summaries keep large raw determinant values in a tree-compatible range.",
        "",
        "Baseline configuration: `n_estimators=300`, `learning_rate=0.05`, "
        "`max_depth=5`, `subsample=0.8`, `colsample_bytree=0.8`, `random_state=42`, "
        "`tree_method='hist'`, `eval_metric='aucpr'`.",
        "",
        "## Class-imbalance handling",
        f"Training counts produce `scale_pos_weight = negatives / positives = "
        f"{scale_pos_weight:.6f}`. The baseline uses this ratio. Two controlled "
        "alternatives are also compared: no weighting (`1.0`) and the square root "
        "of the ratio. They use the same features, split, and tree configuration; "
        "the ratio-weighted baseline remains the saved primary model.",
        "",
        _markdown_table(alternative_scores),
        "",
        "## Validation metrics at threshold 0.50",
        _markdown_table(metrics_frame),
        "",
        "Confusion matrix; rows are actual `[0, 1]`, columns predicted `[0, 1]`:",
        "",
        "| | Predicted 0 | Predicted 1 |",
        "| --- | ---: | ---: |",
        f"| Actual 0 | {confusion[0, 0]:,} | {confusion[0, 1]:,} |",
        f"| Actual 1 | {confusion[1, 0]:,} | {confusion[1, 1]:,} |",
        "",
        f"At threshold 0.50, the model finds {confusion[1, 1]} of "
        f"{confusion[1, 0] + confusion[1, 1]} validation high-risk events and misses "
        f"{confusion[1, 0]}. False alarms among non-high-risk events: {confusion[0, 1]}.",
        "",
        "## Threshold analysis",
        "True-positive, false-positive, true-negative, false-negative counts and "
        "positive-class precision, recall, and F1:",
        "",
        _markdown_table(thresholds),
        "",
        "Random Forest and XGBoost default-threshold comparison on the same validation "
        "events:",
        "",
        _markdown_table(comparison),
        "",
        "Threshold-dependent comparison (both models use the same validation IDs):",
        "",
        _markdown_table(threshold_comparison),
        "",
        "The comparison describes this split only. No claim of model superiority is "
        "made beyond the reported metrics.",
        "",
        "## Feature importance and explainability",
        "Gain is average loss reduction for splits using a feature; weight counts "
        "splits and cover summarizes observations affected by splits. They "
        "are predictive-model diagnostics, not proof of causation.",
        "",
        "Top 20 features ranked by gain:",
        "",
        "| Rank | Feature | Gain |",
        "| ---: | --- | ---: |",
        *[
            f"| {index} | `{row.feature}` | {row.gain} |"
            for index, row in enumerate(top_gain.itertuples(index=False), start=1)
        ],
        "",
        f"The event-level feature matrix contains {event_feature_count} engineered "
        f"columns before categorical one-hot expansion; the fitted estimator received "
        f"{transformed_feature_count} transformed columns.",
        f"Full gain, weight, and cover values are saved in "
        f"`results/metrics/xgboost_feature_importances.csv`. {shap_status}",
        "",
        "## Limitations and observations",
        "- Rare positive events make precision and recall threshold-sensitive; "
        "operational costs of missed events and false alarms need domain review.",
        "- A single fixed validation split does not establish future operational "
        "generalization or probability calibration.",
        "- Alternative class weights are exploratory validation comparisons, not a "
        "replacement for a separate, predeclared model-selection protocol.",
        "- The validation set has been used for reporting and alternative weighting "
        "comparison; final threshold/model selection should be treated as model "
        "selection and not as an unbiased final estimate.",
        "- No Random Forest files were changed; no test data, LSTM, or Transformer "
        "was used.",
        "",
        "## Saved artifacts",
        "- `models/xgboost_pipeline.joblib` — fitted preprocessing and baseline model.",
        "- `models/xgboost_preprocessor.joblib` and `models/xgboost_model.json` — "
        "portable separate components.",
        "- Validation predictions: "
        "`results/predictions/xgboost_validation_predictions.csv`.",
        "- Metrics and plots are saved with `xgboost_`-prefixed names.",
        "",
    ]
    (RESULTS_DIR / "xgboost_report.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )


def main() -> None:
    with (PROCESSED_DATA_DIR / "train_sequences.pkl").open("rb") as file:
        train_sequences: dict[object, pd.DataFrame] = pickle.load(file)
    with (PROCESSED_DATA_DIR / "validation_sequences.pkl").open("rb") as file:
        validation_sequences: dict[object, pd.DataFrame] = pickle.load(file)
    train_metadata = pd.read_csv(PROCESSED_DATA_DIR / "train_events.csv")
    validation_metadata = pd.read_csv(PROCESSED_DATA_DIR / "validation_events.csv")
    raw_feature_columns: list[str] = json.loads(
        (PROCESSED_DATA_DIR / "feature_columns.json").read_text(encoding="utf-8")
    )

    forbidden = {EVENT_ID_COLUMN, FINAL_RISK_COLUMN, HIGH_RISK_COLUMN}
    if forbidden.intersection(raw_feature_columns):
        raise ValueError("Processed input schema includes an event key or target.")
    if set(train_sequences) != set(train_metadata[EVENT_ID_COLUMN]):
        raise ValueError("Training sequence IDs differ from Stage 2 training events.")
    if set(validation_sequences) != set(validation_metadata[EVENT_ID_COLUMN]):
        raise ValueError("Validation sequence IDs differ from Stage 2 validation events.")
    if set(train_sequences).intersection(validation_sequences):
        raise ValueError("Training and validation event IDs overlap.")

    print("Aggregating training event sequences...", flush=True)
    train_event_features = build_event_feature_table(train_sequences, raw_feature_columns)
    print("Aggregating validation event sequences...", flush=True)
    validation_event_features = build_event_feature_table(
        validation_sequences, raw_feature_columns
    )
    event_feature_columns = [
        column for column in train_event_features.columns
        if column != EVENT_ID_COLUMN
    ]
    validation_feature_columns = [
        column for column in validation_event_features.columns
        if column != EVENT_ID_COLUMN
    ]
    if event_feature_columns != validation_feature_columns:
        raise ValueError("Training and validation event feature schemas differ.")
    if len(train_event_features) != len(train_sequences):
        raise ValueError("Expected exactly one training feature row per event.")
    if len(validation_event_features) != len(validation_sequences):
        raise ValueError("Expected exactly one validation feature row per event.")

    X_train = feature_matrix(train_event_features, event_feature_columns)
    X_validation = feature_matrix(validation_event_features, event_feature_columns)
    train_labels = train_metadata.set_index(EVENT_ID_COLUMN)
    validation_labels = validation_metadata.set_index(EVENT_ID_COLUMN)
    y_train = train_labels.loc[
        train_event_features[EVENT_ID_COLUMN], HIGH_RISK_COLUMN
    ].to_numpy(dtype=np.int32)
    y_validation = validation_labels.loc[
        validation_event_features[EVENT_ID_COLUMN], HIGH_RISK_COLUMN
    ].to_numpy(dtype=np.int32)
    positive_count = int(np.count_nonzero(y_train == 1))
    negative_count = int(np.count_nonzero(y_train == 0))
    if not positive_count or not negative_count:
        raise ValueError("Training data must include both target classes.")
    scale_pos_weight = negative_count / positive_count

    preprocessor = build_preprocessor(X_train)
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_validation_transformed = preprocessor.transform(X_validation)
    if hasattr(X_train_transformed, "toarray"):
        X_train_transformed = X_train_transformed.tocsr()
        X_validation_transformed = X_validation_transformed.tocsr()
    feature_names = preprocessor.get_feature_names_out().tolist()
    if X_train_transformed.shape[1] != len(feature_names):
        raise ValueError("Preprocessor output does not match transformed feature names.")

    settings = {
        "unweighted": 1.0,
        "sqrt_ratio": float(np.sqrt(scale_pos_weight)),
        "ratio_weighted_baseline": float(scale_pos_weight),
    }
    candidate_rows: list[dict[str, Any]] = []
    baseline_model: XGBClassifier | None = None
    baseline_probabilities: np.ndarray | None = None
    for setting_name, weight in settings.items():
        print(
            f"Fitting {setting_name} XGBoost model "
            f"(scale_pos_weight={weight:.4f})...",
            flush=True,
        )
        candidate = create_xgb_classifier(scale_pos_weight=weight)
        candidate.fit(X_train_transformed, y_train)
        probabilities = candidate.predict_proba(X_validation_transformed)[:, 1]
        metrics, _ = calculate_metrics(y_validation, probabilities)
        candidate_rows.append(
            {
                "setting": setting_name,
                "scale_pos_weight": weight,
                **metrics,
            }
        )
        if setting_name == "ratio_weighted_baseline":
            baseline_model = candidate
            baseline_probabilities = probabilities

    if baseline_model is None or baseline_probabilities is None:
        raise RuntimeError("The ratio-weighted baseline model did not complete.")

    baseline_metrics, baseline_confusion = calculate_metrics(
        y_validation, baseline_probabilities
    )
    threshold_table = build_threshold_table(y_validation, baseline_probabilities)
    importance = extract_importance(baseline_model, feature_names)
    comparison, threshold_comparison, _ = create_comparison_tables(
        y_validation,
        validation_event_features[EVENT_ID_COLUMN],
        baseline_probabilities,
    )
    alternative_scores = pd.DataFrame(candidate_rows)
    shap_status = save_shap_plot(
        baseline_model, X_validation_transformed, feature_names
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "preprocessor": preprocessor,
            "model": baseline_model,
            "event_feature_columns": event_feature_columns,
            "transformed_feature_names": feature_names,
            "positive_class": 1,
            "classification_threshold": 0.50,
            "scale_pos_weight": scale_pos_weight,
            "configuration": baseline_model.get_params(),
        },
        XGBOOST_MODEL_PATH,
    )
    joblib.dump(preprocessor, XGBOOST_PREPROCESSOR_PATH)
    baseline_model.save_model(XGBOOST_BOOSTER_PATH)

    predictions = validation_event_features[[EVENT_ID_COLUMN]].copy()
    predictions["final_risk"] = validation_labels.loc[
        predictions[EVENT_ID_COLUMN], FINAL_RISK_COLUMN
    ].to_numpy()
    predictions[HIGH_RISK_COLUMN] = y_validation
    predictions["predicted_probability_high_risk"] = baseline_probabilities
    predictions["predicted_high_risk_at_0_50"] = (
        baseline_probabilities >= 0.50
    ).astype(int)
    predictions.to_csv(
        PREDICTIONS_DIR / "xgboost_validation_predictions.csv", index=False
    )
    threshold_table.to_csv(
        METRICS_DIR / "xgboost_threshold_metrics.csv", index=False
    )
    comparison.to_csv(
        METRICS_DIR / "xgboost_vs_random_forest.csv", index=False
    )
    threshold_comparison.to_csv(
        METRICS_DIR / "xgboost_vs_random_forest_thresholds.csv", index=False
    )
    importance.to_csv(
        METRICS_DIR / "xgboost_feature_importances.csv", index=False
    )
    alternative_scores.to_csv(
        METRICS_DIR / "xgboost_imbalance_comparison.csv", index=False
    )
    pd.DataFrame(
        baseline_confusion,
        index=["actual_0", "actual_1"],
        columns=["predicted_0", "predicted_1"],
    ).to_csv(METRICS_DIR / "xgboost_confusion_matrix.csv")
    (METRICS_DIR / "xgboost_metrics.json").write_text(
        json.dumps(
            {
                **baseline_metrics,
                "validation_events": len(validation_metadata),
                "validation_positive_events": int(y_validation.sum()),
                "classification_threshold": 0.50,
                "scale_pos_weight": scale_pos_weight,
                "training_positive_events": positive_count,
                "training_negative_events": negative_count,
                "xgboost_version": xgb.__version__,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    save_plots(
        y_validation,
        baseline_probabilities,
        baseline_confusion,
        importance,
        threshold_table,
    )
    write_report(
        training=train_metadata,
        validation=validation_metadata,
        metrics=baseline_metrics,
        confusion=baseline_confusion,
        thresholds=threshold_table,
        comparison=comparison,
        threshold_comparison=threshold_comparison,
        importance=importance,
        scale_pos_weight=scale_pos_weight,
        alternative_scores=alternative_scores,
        shap_status=shap_status,
        event_feature_count=len(event_feature_columns),
        transformed_feature_count=len(feature_names),
    )

    print("XGBoost ratio-weighted baseline metrics:", flush=True)
    for name, value in baseline_metrics.items():
        print(f"{name}: {value:.4f}", flush=True)
    print("Confusion matrix [actual rows 0,1; predicted columns 0,1]:")
    print(baseline_confusion)
    print(f"scale_pos_weight: {scale_pos_weight:.6f}")
    print(f"Model: {XGBOOST_MODEL_PATH}")
    print(f"Report: {RESULTS_DIR / 'xgboost_report.md'}")


if __name__ == "__main__":
    main()
