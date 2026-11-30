"""Event-level train/validation splitting and sequence metadata helpers."""

from __future__ import annotations

import math

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import HIGH_RISK_COLUMN, RANDOM_STATE, VALIDATION_SIZE


def split_event_metadata(
    event_metadata: pd.DataFrame,
    validation_size: float = VALIDATION_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    """Split unique event rows, stratifying when both classes fit in both splits."""
    if event_metadata["event_id"].duplicated().any():
        raise ValueError("Event metadata must contain exactly one row per event_id.")
    if not 0 < validation_size < 1:
        raise ValueError("validation_size must be between 0 and 1.")
    if len(event_metadata) < 2:
        raise ValueError("At least two eligible events are required for a split.")

    labels = event_metadata[HIGH_RISK_COLUMN]
    validation_count = math.ceil(len(event_metadata) * validation_size)
    training_count = len(event_metadata) - validation_count
    class_counts = labels.value_counts(dropna=False)
    can_stratify = (
        labels.notna().all()
        and len(class_counts) > 1
        and int(class_counts.min()) >= 2
        and validation_count >= len(class_counts)
        and training_count >= len(class_counts)
    )
    stratify = labels if can_stratify else None
    training, validation = train_test_split(
        event_metadata,
        test_size=validation_size,
        random_state=random_state,
        stratify=stratify,
    )
    training = training.reset_index(drop=True)
    validation = validation.reset_index(drop=True)
    overlap = set(training["event_id"]).intersection(validation["event_id"])
    if overlap:
        raise RuntimeError(f"Event-level split contains overlapping IDs: {len(overlap)}")
    return training, validation, can_stratify
