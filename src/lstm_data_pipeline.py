"""Prepare leakage-safe, padded event sequences for a future LSTM model."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.config import (
    ELIGIBILITY_CUTOFF_DAYS,
    EVENT_ID_COLUMN,
    FINAL_RISK_COLUMN,
    HIGH_RISK_COLUMN,
    PROCESSED_DATA_DIR,
    TIME_TO_TCA_COLUMN,
)

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SEQUENCES_PATH = PROCESSED_DATA_DIR / "train_sequences.pkl"
VALIDATION_SEQUENCES_PATH = PROCESSED_DATA_DIR / "validation_sequences.pkl"
TRAIN_EVENTS_PATH = PROCESSED_DATA_DIR / "train_events.csv"
VALIDATION_EVENTS_PATH = PROCESSED_DATA_DIR / "validation_events.csv"
FEATURE_COLUMNS_PATH = PROCESSED_DATA_DIR / "feature_columns.json"

FORBIDDEN_FEATURES = {EVENT_ID_COLUMN, FINAL_RISK_COLUMN, HIGH_RISK_COLUMN}
LOG10_FEATURES = {"t_position_covariance_det", "c_position_covariance_det"}
NOMINAL_FEATURES = {"mission_id"}


@dataclass(frozen=True)
class PreparedSequences:
    """Dense event batch and its explicit valid-timestep mask."""

    event_ids: tuple[Any, ...]
    features: np.ndarray
    mask: np.ndarray
    labels: np.ndarray
    feature_names: tuple[str, ...]


@dataclass(frozen=True)
class LSTMDataBundle:
    training: PreparedSequences
    validation: PreparedSequences
    preprocessor: ColumnTransformer
    max_sequence_length: int


def _validate_feature_schema(
    sequences: dict[object, pd.DataFrame], feature_columns: list[str]
) -> None:
    if not sequences:
        raise ValueError("Sequence collection cannot be empty.")
    if not feature_columns:
        raise ValueError("The approved feature column list cannot be empty.")
    forbidden = FORBIDDEN_FEATURES.intersection(feature_columns)
    if forbidden:
        raise ValueError(f"Target or identity columns cannot be features: {sorted(forbidden)}")
    if TIME_TO_TCA_COLUMN not in feature_columns:
        raise ValueError(f"Input features must include {TIME_TO_TCA_COLUMN!r}.")
    for event_id, sequence in sequences.items():
        missing = set(feature_columns).difference(sequence.columns)
        if missing:
            raise ValueError(
                f"Event {event_id!r} is missing approved columns: {sorted(missing)}"
            )
        if FORBIDDEN_FEATURES.intersection(sequence.columns):
            raise ValueError(f"Event {event_id!r} contains a target or event ID column.")


def _categorical_columns(
    training_sequences: dict[object, pd.DataFrame], feature_columns: list[str]
) -> tuple[list[str], list[str]]:
    sample = next(iter(training_sequences.values())).loc[:, feature_columns]
    categorical = [
        column
        for column in feature_columns
        if not pd.api.types.is_numeric_dtype(sample[column].dtype)
        or column in NOMINAL_FEATURES
    ]
    numeric = [column for column in feature_columns if column not in categorical]
    if not numeric and not categorical:
        raise ValueError("No numerical or categorical model inputs were identified.")
    return numeric, categorical


def _clean_feature_frame(
    frame: pd.DataFrame,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> pd.DataFrame:
    cleaned = frame.copy()
    for column in numeric_columns:
        values = pd.to_numeric(cleaned[column], errors="coerce").astype(np.float64)
        values = values.where(np.isfinite(values), np.nan)
        if column in LOG10_FEATURES:
            values = values.where(values > 0)
            values = np.log10(values)
        cleaned[column] = values
    for column in categorical_columns:
        values = cleaned[column].astype("string").astype(object)
        cleaned[column] = values.where(pd.notna(values), np.nan)
    return cleaned


def _validate_sequence_time(sequence: pd.DataFrame, event_id: object) -> None:
    if sequence.empty:
        raise ValueError(f"Event {event_id!r} has no eligible CDMs.")
    if TIME_TO_TCA_COLUMN not in sequence:
        raise ValueError(f"Event {event_id!r} is missing {TIME_TO_TCA_COLUMN!r}.")
    tca = pd.to_numeric(sequence[TIME_TO_TCA_COLUMN], errors="coerce").to_numpy(
        dtype=np.float64
    )
    if (
        not np.isfinite(tca).all()
        or np.any(tca < ELIGIBILITY_CUTOFF_DAYS)
        or np.any(tca[:-1] < tca[1:])
    ):
        raise ValueError(
            f"Event {event_id!r} has an invalid cutoff value or is not ordered "
            "earliest-to-latest."
        )


def fit_sequence_preprocessor(
    training_sequences: dict[object, pd.DataFrame],
    feature_columns: list[str],
) -> ColumnTransformer:
    """Fit imputers, categorical encoding, and scaling using training CDMs only."""
    _validate_feature_schema(training_sequences, feature_columns)
    numeric_columns, categorical_columns = _categorical_columns(
        training_sequences, feature_columns
    )
    for event_id, sequence in training_sequences.items():
        _validate_sequence_time(sequence, event_id)
    training_rows = pd.concat(
        [sequence.loc[:, feature_columns] for sequence in training_sequences.values()],
        ignore_index=True,
    )
    training_rows = _clean_feature_frame(
        training_rows, numeric_columns, categorical_columns
    )

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_columns:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    steps=[
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="median", keep_empty_features=True
                            ),
                        ),
                        ("scaler", RobustScaler()),
                    ]
                ),
                numeric_columns,
            )
        )
    if categorical_columns:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="constant",
                                fill_value="__missing__",
                                keep_empty_features=True,
                            ),
                        ),
                        (
                            "encoder",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                categorical_columns,
            )
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )
    preprocessor.fit(training_rows)
    return preprocessor


def _prepare_split(
    sequences: dict[object, pd.DataFrame],
    metadata: pd.DataFrame,
    feature_columns: list[str],
    numeric_columns: list[str],
    categorical_columns: list[str],
    preprocessor: ColumnTransformer,
    max_sequence_length: int,
) -> PreparedSequences:
    _validate_feature_schema(sequences, feature_columns)
    if EVENT_ID_COLUMN not in metadata or HIGH_RISK_COLUMN not in metadata:
        raise ValueError("Event metadata must contain event_id and high_risk.")
    if metadata[EVENT_ID_COLUMN].isna().any() or metadata[EVENT_ID_COLUMN].duplicated().any():
        raise ValueError("Event metadata IDs must be present and unique.")
    metadata_ids = set(metadata[EVENT_ID_COLUMN])
    sequence_ids = set(sequences)
    if metadata_ids != sequence_ids:
        raise ValueError("Event metadata IDs do not match sequence IDs.")
    if metadata[HIGH_RISK_COLUMN].isna().any():
        raise ValueError("Every sequence must have a valid high_risk label.")
    labels_by_id = metadata.set_index(EVENT_ID_COLUMN)[HIGH_RISK_COLUMN]

    event_ids = tuple(sequences)
    processed_sequences: dict[object, pd.DataFrame] = {}
    cleaned_lengths: list[int] = []
    for event_id, sequence in sequences.items():
        _validate_sequence_time(sequence, event_id)
        if len(sequence) > max_sequence_length:
            sequence = sequence.iloc[-max_sequence_length:]
        processed_sequences[event_id] = sequence
        cleaned_lengths.append(len(sequence))

    feature_count = len(preprocessor.get_feature_names_out())
    batch = np.zeros(
        (len(event_ids), max_sequence_length, feature_count), dtype=np.float32
    )
    mask = np.zeros((len(event_ids), max_sequence_length), dtype=bool)
    chunk_size = 256
    for chunk_start in range(0, len(event_ids), chunk_size):
        chunk_end = min(chunk_start + chunk_size, len(event_ids))
        chunk_ids = event_ids[chunk_start:chunk_end]
        cleaned_chunk = _clean_feature_frame(
            pd.concat(
                [
                    processed_sequences[event_id].loc[:, feature_columns]
                    for event_id in chunk_ids
                ],
                ignore_index=True,
            ),
            numeric_columns,
            categorical_columns,
        )
        transformed = np.asarray(
            preprocessor.transform(cleaned_chunk),
            dtype=np.float64,
        )
        if not np.isfinite(transformed).all():
            raise ValueError("Preprocessing produced non-finite sequence values.")
        if np.any(np.abs(transformed) > np.finfo(np.float32).max):
            raise ValueError("Preprocessed values exceed the float32 range.")
        transformed = transformed.astype(np.float32)
        offset = 0
        for local_index, length in enumerate(cleaned_lengths[chunk_start:chunk_end]):
            row_index = chunk_start + local_index
            batch[row_index, :length] = transformed[offset : offset + length]
            mask[row_index, :length] = True
            offset += length

    labels = labels_by_id.loc[list(event_ids)].to_numpy(dtype=np.int64)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("high_risk labels must be binary values 0 or 1.")
    return PreparedSequences(
        event_ids=event_ids,
        features=batch,
        mask=mask,
        labels=labels,
        feature_names=tuple(preprocessor.get_feature_names_out().tolist()),
    )


def prepare_lstm_data(
    training_sequences: dict[object, pd.DataFrame],
    validation_sequences: dict[object, pd.DataFrame],
    training_metadata: pd.DataFrame,
    validation_metadata: pd.DataFrame,
    feature_columns: list[str],
) -> LSTMDataBundle:
    """Fit on training sequences and transform both splits with one fitted pipeline."""
    _validate_feature_schema(training_sequences, feature_columns)
    _validate_feature_schema(validation_sequences, feature_columns)
    numeric_columns, categorical_columns = _categorical_columns(
        training_sequences, feature_columns
    )
    max_sequence_length = max(map(len, training_sequences.values()))
    preprocessor = fit_sequence_preprocessor(training_sequences, feature_columns)
    training = _prepare_split(
        training_sequences,
        training_metadata,
        feature_columns,
        numeric_columns,
        categorical_columns,
        preprocessor,
        max_sequence_length,
    )
    validation = _prepare_split(
        validation_sequences,
        validation_metadata,
        feature_columns,
        numeric_columns,
        categorical_columns,
        preprocessor,
        max_sequence_length,
    )
    if set(training.event_ids).intersection(validation.event_ids):
        raise ValueError("Training and validation event IDs overlap.")
    return LSTMDataBundle(
        training=training,
        validation=validation,
        preprocessor=preprocessor,
        max_sequence_length=max_sequence_length,
    )


def load_processed_data() -> LSTMDataBundle:
    """Load only the Stage 2 processed splits and prepare their sequences."""
    with TRAIN_SEQUENCES_PATH.open("rb") as file:
        training_sequences = pickle.load(file)
    with VALIDATION_SEQUENCES_PATH.open("rb") as file:
        validation_sequences = pickle.load(file)
    training_metadata = pd.read_csv(TRAIN_EVENTS_PATH)
    validation_metadata = pd.read_csv(VALIDATION_EVENTS_PATH)
    with FEATURE_COLUMNS_PATH.open(encoding="utf-8") as file:
        feature_columns = json.load(file)
    return prepare_lstm_data(
        training_sequences,
        validation_sequences,
        training_metadata,
        validation_metadata,
        feature_columns,
    )


def main() -> None:
    bundle = load_processed_data()
    for label, split in (
        ("training", bundle.training),
        ("validation", bundle.validation),
    ):
        print(
            f"{label}: events={len(split.event_ids)}, "
            f"features={split.features.shape}, mask={split.mask.shape}, "
            f"class_counts={dict(zip(*np.unique(split.labels, return_counts=True)))}"
        )
    print(f"training-derived maximum sequence length: {bundle.max_sequence_length}")
    print(f"transformed feature count: {len(bundle.training.feature_names)}")


if __name__ == "__main__":
    main()
