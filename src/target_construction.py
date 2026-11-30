"""Construct event-level targets from the final CDM of each event."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    EVENT_ID_COLUMN,
    FINAL_RISK_COLUMN,
    HIGH_RISK_COLUMN,
    HIGH_RISK_THRESHOLD,
    TIME_TO_TCA_COLUMN,
)


@dataclass
class TargetConstruction:
    event_targets: pd.DataFrame
    final_cdm_indices: dict[object, int]
    original_event_count: int
    missing_event_id_rows: int
    missing_final_risk_events: int
    tied_final_cdm_events: int


def construct_event_targets(dataframe: pd.DataFrame) -> TargetConstruction:
    """Return one target row per known event, choosing minimum valid time_to_tca."""
    required = {EVENT_ID_COLUMN, TIME_TO_TCA_COLUMN, "risk"}
    missing_columns = required.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Training data is missing required columns: {sorted(missing_columns)}")

    working = dataframe.reset_index(drop=True).copy()
    working[TIME_TO_TCA_COLUMN] = pd.to_numeric(
        working[TIME_TO_TCA_COLUMN], errors="coerce"
    )
    working["risk"] = pd.to_numeric(working["risk"], errors="coerce")

    known_events = working.loc[working[EVENT_ID_COLUMN].notna(), EVENT_ID_COLUMN].drop_duplicates()
    target_rows: list[dict[str, Any]] = []
    final_cdm_indices: dict[object, int] = {}
    missing_final_risk_events = 0
    tied_final_cdm_events = 0

    for event_id, event_rows in working.loc[
        working[EVENT_ID_COLUMN].notna()
    ].groupby(EVENT_ID_COLUMN, sort=False, dropna=True):
        valid_tca_mask = event_rows[TIME_TO_TCA_COLUMN].map(
            lambda value: pd.notna(value) and np.isfinite(value)
        )
        valid_tca_rows = event_rows.loc[valid_tca_mask]
        final_risk = np.nan
        if not valid_tca_rows.empty:
            minimum_tca = valid_tca_rows[TIME_TO_TCA_COLUMN].min()
            final_rows = valid_tca_rows.loc[
                valid_tca_rows[TIME_TO_TCA_COLUMN].eq(minimum_tca)
            ]
            final_cdm_indices[event_id] = int(final_rows.index[0])
            if len(final_rows) > 1:
                tied_final_cdm_events += 1
            # Stable source order resolves ties; the dataset is checked and currently has none.
            final_value = final_rows.iloc[0]["risk"]
            if pd.notna(final_value) and np.isfinite(final_value):
                final_risk = float(final_value)

        if pd.isna(final_risk):
            missing_final_risk_events += 1
            high_risk: Any = pd.NA
        else:
            high_risk = int(final_risk >= HIGH_RISK_THRESHOLD)

        target_rows.append(
            {
                EVENT_ID_COLUMN: event_id,
                FINAL_RISK_COLUMN: final_risk,
                HIGH_RISK_COLUMN: high_risk,
            }
        )

    targets = pd.DataFrame(
        target_rows,
        columns=[EVENT_ID_COLUMN, FINAL_RISK_COLUMN, HIGH_RISK_COLUMN],
    )
    targets[HIGH_RISK_COLUMN] = targets[HIGH_RISK_COLUMN].astype("Int64")
    return TargetConstruction(
        event_targets=targets,
        final_cdm_indices=final_cdm_indices,
        original_event_count=int(len(known_events)),
        missing_event_id_rows=int(working[EVENT_ID_COLUMN].isna().sum()),
        missing_final_risk_events=missing_final_risk_events,
        tied_final_cdm_events=tied_final_cdm_events,
    )
