"""Build Stage 2 event targets, eligible sequences, split, and preprocessing."""

from __future__ import annotations

import json
import pickle
from collections import Counter

import joblib
import numpy as np
import pandas as pd

from src.config import (
    CDM_RISK_COLUMN,
    ELIGIBILITY_CUTOFF_DAYS,
    EVENT_ID_COLUMN,
    FINAL_RISK_COLUMN,
    HIGH_RISK_COLUMN,
    HIGH_RISK_THRESHOLD,
    NON_FEATURE_COLUMNS,
    PREPROCESSING_REPORT_PATH,
    PROJECT_ROOT,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RESULTS_DIR,
    TARGET_COLUMNS,
    TIME_TO_TCA_COLUMN,
    TRAIN_DATA_PATH,
    VALIDATION_SIZE,
)
from src.data_splitting import split_event_metadata
from src.preprocessing import build_preprocessor, concatenate_sequences
from src.target_construction import construct_event_targets


def build_eligible_sequences(
    dataframe: pd.DataFrame,
    retained_event_ids: set[object],
    feature_columns: list[str],
    final_cdm_indices: set[int],
) -> tuple[dict[object, pd.DataFrame], pd.DataFrame]:
    """Keep eligible non-final CDMs and order each sequence earliest-to-latest."""
    working = dataframe.reset_index(drop=True)
    eligible = working.loc[
        working[EVENT_ID_COLUMN].notna()
        & working[EVENT_ID_COLUMN].isin(retained_event_ids)
    ].copy()
    eligible[TIME_TO_TCA_COLUMN] = pd.to_numeric(
        eligible[TIME_TO_TCA_COLUMN], errors="coerce"
    )
    finite_tca = eligible[TIME_TO_TCA_COLUMN].map(
        lambda value: pd.notna(value) and np.isfinite(value)
    )
    eligible = eligible.loc[
        finite_tca & eligible[TIME_TO_TCA_COLUMN].ge(ELIGIBILITY_CUTOFF_DAYS)
    ]
    eligible = eligible.loc[~eligible.index.isin(final_cdm_indices)]

    sequences: dict[object, pd.DataFrame] = {}
    metadata_rows: list[dict[str, object]] = []
    for event_id, group in eligible.groupby(EVENT_ID_COLUMN, sort=False, dropna=True):
        ordered = group.sort_values(
            TIME_TO_TCA_COLUMN, ascending=False, kind="stable"
        )
        sequences[event_id] = ordered.loc[:, feature_columns].copy()
        metadata_rows.append(
            {
                EVENT_ID_COLUMN: event_id,
                "eligible_cdm_count": len(ordered),
                "earliest_warning_days": float(ordered[TIME_TO_TCA_COLUMN].iloc[0]),
                "latest_eligible_warning_days": float(ordered[TIME_TO_TCA_COLUMN].iloc[-1]),
            }
        )
    return sequences, pd.DataFrame(
        metadata_rows,
        columns=[
            EVENT_ID_COLUMN,
            "eligible_cdm_count",
            "earliest_warning_days",
            "latest_eligible_warning_days",
        ],
    )


def sequence_subset(
    all_sequences: dict[object, pd.DataFrame], event_ids: pd.Series
) -> dict[object, pd.DataFrame]:
    return {event_id: all_sequences[event_id] for event_id in event_ids}


def missing_value_summary(features: pd.DataFrame) -> pd.DataFrame:
    missing_counts = features.isna().sum()
    return pd.DataFrame(
        {
            "feature": missing_counts.index,
            "missing_count": missing_counts.values,
            "missing_percentage": missing_counts.values / len(features) * 100,
        }
    )


def distribution_text(values: pd.Series) -> str:
    count_text = ", ".join(
        f"{label}: {count:,}"
        for label, count in values.value_counts(dropna=False).sort_index().items()
    )
    return count_text or "No events."


def markdown_table(dataframe: pd.DataFrame) -> str:
    if dataframe.empty:
        return "_No rows._"
    headers = [str(column) for column in dataframe.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in dataframe.itertuples(index=False, name=None):
        cells = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                cells.append(f"{value:.2f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(
    *,
    original_event_count: int,
    missing_event_id_rows: int,
    missing_eligible_events: int,
    missing_final_risk_events: int,
    tied_final_cdm_events: int,
    eligible_sequence_event_count: int,
    final_cdm_at_cutoff_count: int,
    events_without_nonfinal_input: int,
    retained_event_count: int,
    excluded_event_count: int,
    targets: pd.DataFrame,
    training: pd.DataFrame,
    validation: pd.DataFrame,
    stratified: bool,
    missing_summary: pd.DataFrame,
    feature_columns: list[str],
) -> None:
    class_counts = pd.DataFrame(
        [
            {
                "split": name,
                "events": len(split),
                "non_high_risk": int((split[HIGH_RISK_COLUMN] == 0).sum()),
                "high_risk": int((split[HIGH_RISK_COLUMN] == 1).sum()),
            }
            for name, split in (("Training", training), ("Validation", validation))
        ]
    )
    final_risk = targets.loc[
        targets[EVENT_ID_COLUMN].isin(
            set(training[EVENT_ID_COLUMN]).union(validation[EVENT_ID_COLUMN])
        ),
        FINAL_RISK_COLUMN,
    ]
    missing_features = missing_summary.loc[
        missing_summary["missing_count"] > 0
    ].sort_values("missing_percentage", ascending=False)
    if len(missing_features) > 20:
        missing_features = missing_features.head(20)

    report_lines = [
        "# Stage 2: Target Construction and Data Preparation",
        "",
        "## Dataset and event accounting",
        f"- Source: `{TRAIN_DATA_PATH.relative_to(PROJECT_ROOT).as_posix()}`.",
        "- Only the specified competition training CSV was used. `test_data.csv`, "
        "`test_data_private.csv`, and `raw_data_2015-2019.csv` were not loaded.",
        f"- Original events with a non-missing `event_id`: **{original_event_count:,}**.",
        f"- Rows with missing `event_id` (not groupable as events): "
        f"**{missing_event_id_rows:,}**.",
        f"- Events with at least one CDM at `time_to_tca >= "
        f"{ELIGIBILITY_CUTOFF_DAYS:.1f}`: **{eligible_sequence_event_count:,}**.",
        f"- Events missing eligible warnings: **{missing_eligible_events:,}**.",
        f"- Events whose actual final CDM itself meets the two-day cutoff and is "
        f"withheld from inputs: **{final_cdm_at_cutoff_count:,}**.",
        f"- Events with no eligible non-final CDM input after withholding the final "
        f"CDM: **{events_without_nonfinal_input:,}**.",
        f"- Events missing a valid final risk: **{missing_final_risk_events:,}**.",
        f"- Events with tied minimum valid `time_to_tca` CDMs: **{tied_final_cdm_events:,}**.",
        f"- Events retained for supervised training (eligible sequence and valid target): "
        f"**{retained_event_count:,}**.",
        f"- Unique events excluded from supervised data: **{excluded_event_count:,}**. "
        "An event is excluded if it has no eligible non-final input CDM or lacks a valid final target; "
        "reason counts may overlap.",
        f"- `event_targets.csv` contains one row per identifiable source event "
        f"({targets[EVENT_ID_COLUMN].nunique():,} rows); missing target values remain missing.",
        "",
        "The final CDM was selected independently for each event using the smallest "
        "finite `time_to_tca`; its `risk` became `final_risk`. When a tie occurs, the "
        "first tied record in source order is selected and ties are reported above. "
        "The binary target is `1` when `final_risk >= "
        f"{HIGH_RISK_THRESHOLD:g}` and `0` otherwise.",
        "",
        "## Historical CDM risk feature",
        "The row-level `risk` column is included as an input feature because the "
        "dataset documentation defines it as risk computed at that individual CDM's "
        "epoch. Earlier eligible CDMs therefore provide historical risk information "
        "available before the event outcome is finalized. In contrast, `final_risk` "
        "is taken from the event's actual final CDM and is the event-level outcome; "
        "that final CDM is excluded entirely from the input sequence, even if its "
        "`time_to_tca` happens to be at least two days. This prevents its risk from "
        "appearing as an input while retaining only non-final CDMs at or above the "
        "two-day cutoff.",
        "",
        "## Target distributions",
        f"- High-risk labels among retained events: "
        f"{distribution_text(targets.loc[targets[EVENT_ID_COLUMN].isin(set(training[EVENT_ID_COLUMN]).union(validation[EVENT_ID_COLUMN])), HIGH_RISK_COLUMN])}.",
        f"- `final_risk` summary among retained events: count={final_risk.count():,}, "
        f"missing={final_risk.isna().sum():,}, "
        f"min={final_risk.min():.6f}, max={final_risk.max():.6f}, "
        f"mean={final_risk.mean():.6f}, median={final_risk.median():.6f}.",
        "",
        "## Missing values after the eligibility filter",
        "The table summarizes eligible non-final CDMs belonging to events retained for "
        "supervised training, before imputation. Missingness is descriptive only; imputer statistics "
        "were fitted on training split sequences only.",
        "",
        markdown_table(missing_features),
        "",
        "The complete per-feature counts and percentages, including zero-missing "
        "features, are in `data/processed/eligible_missing_values.csv`.",
        "",
        "## Event-level train/validation split",
        f"- Split fraction: {1 - VALIDATION_SIZE:.0%} training / "
        f"{VALIDATION_SIZE:.0%} validation; random state: {RANDOM_STATE}.",
        f"- Stratification by `high_risk`: {'used' if stratified else 'not feasible; unstratified split used'}.",
        "- Event-level counts and classes:",
        "",
        markdown_table(class_counts),
        "",
        "No `event_id` occurs in both splits. The supplied test CSV was not used.",
        "",
        "## Preprocessing",
        "- Numeric features: median imputation fitted on eligible training-split CDMs.",
        "- Categorical features: explicit missing-category imputation followed by "
        "one-hot encoding with unknown categories ignored.",
        "- Feature names are available via the fitted transformer's "
        "`get_feature_names_out()` method.",
        "- No scaling or normalization was applied. The fitted transformer is saved as "
        "`data/processed/preprocessor.joblib` for reuse; validation data was not used to fit it.",
        "",
        "## Leakage checks and assumptions",
        f"- All retained input rows satisfy `time_to_tca >= {ELIGIBILITY_CUTOFF_DAYS:.1f}`.",
        "- Sequence order is descending `time_to_tca` (earliest warning to latest eligible "
        "non-final warning). The actual final CDM is withheld even when its `time_to_tca` "
        "is at least two days.",
        "- Row-level `risk` from eligible non-final CDMs is an approved historical input. "
        "`event_id`, `final_risk`, and `high_risk` are not model input features.",
        "- `time_to_tca` remains an input feature because it is known for each eligible CDM.",
        "- Rows with missing `event_id` cannot be assigned an event target; they are "
        "counted separately and not grouped. Non-finite `time_to_tca` values cannot "
        "establish a final CDM or pass the input cutoff. Non-finite final risks are "
        "treated as missing targets, not assigned a class.",
        "- No predictive model, scaling, or feature selection was performed.",
        "",
        "## Approved model input feature columns",
        *[f"- `{column}`" for column in feature_columns],
        "",
        "## Processed files",
        "- `data/processed/event_targets.csv`",
        "- `data/processed/train_events.csv`",
        "- `data/processed/validation_events.csv`",
        "- `data/processed/train_sequences.pkl`",
        "- `data/processed/validation_sequences.pkl`",
        "- `data/processed/feature_columns.json`",
        "- `data/processed/eligible_missing_values.csv`",
        "- `data/processed/preprocessor.joblib`",
        "",
    ]
    PREPROCESSING_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    PREPROCESSING_REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")


def main() -> None:
    if not TRAIN_DATA_PATH.is_file():
        raise FileNotFoundError(f"Primary training CSV not found: {TRAIN_DATA_PATH}")

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    source = pd.read_csv(TRAIN_DATA_PATH, low_memory=False)
    target_result = construct_event_targets(source)
    targets = target_result.event_targets

    feature_columns = [
        column for column in source.columns if column not in NON_FEATURE_COLUMNS
    ]
    if TARGET_COLUMNS.intersection(feature_columns) or EVENT_ID_COLUMN in feature_columns:
        raise RuntimeError("Target/identity columns leaked into the approved feature schema.")
    if CDM_RISK_COLUMN not in feature_columns:
        raise RuntimeError("Eligible row-level CDM risk must be an approved input feature.")

    valid_target_ids = set(
        targets.loc[targets[FINAL_RISK_COLUMN].notna(), EVENT_ID_COLUMN]
    )
    all_known_ids = set(targets[EVENT_ID_COLUMN])
    all_sequences, eligible_metadata = build_eligible_sequences(
        source,
        all_known_ids,
        feature_columns,
        set(target_result.final_cdm_indices.values()),
    )
    numeric_tca = pd.to_numeric(source[TIME_TO_TCA_COLUMN], errors="coerce")
    finite_tca = numeric_tca.map(
        lambda value: pd.notna(value) and np.isfinite(value)
    )
    raw_eligible_ids = set(
        source.loc[
            source[EVENT_ID_COLUMN].notna()
            & finite_tca
            & numeric_tca.ge(ELIGIBILITY_CUTOFF_DAYS),
            EVENT_ID_COLUMN,
        ]
    )
    events_missing_eligible = all_known_ids.difference(raw_eligible_ids)
    events_without_nonfinal_input = all_known_ids.difference(all_sequences)
    eligible_sequence_event_count = len(raw_eligible_ids)
    final_cdm_tca = numeric_tca.reindex(
        list(target_result.final_cdm_indices.values())
    )
    final_cdm_at_cutoff_count = int(
        (final_cdm_tca.map(lambda value: pd.notna(value) and np.isfinite(value))
         & final_cdm_tca.ge(ELIGIBILITY_CUTOFF_DAYS)).sum()
    )

    event_metadata = targets.loc[
        targets[EVENT_ID_COLUMN].isin(valid_target_ids)
    ].merge(eligible_metadata, on=EVENT_ID_COLUMN, how="inner", validate="one_to_one")
    retained_ids = set(event_metadata[EVENT_ID_COLUMN])
    excluded_event_count = len(all_known_ids.difference(retained_ids))

    training, validation, stratified = split_event_metadata(event_metadata)
    training_sequences = sequence_subset(all_sequences, training[EVENT_ID_COLUMN])
    validation_sequences = sequence_subset(all_sequences, validation[EVENT_ID_COLUMN])

    training_rows = concatenate_sequences(training_sequences)
    validation_rows = concatenate_sequences(validation_sequences)
    retained_sequences = sequence_subset(
        all_sequences, event_metadata[EVENT_ID_COLUMN]
    )
    missing_summary = missing_value_summary(
        concatenate_sequences(retained_sequences)
    )
    # Fit only on training rows. Validation rows are not passed to fit or fit_transform.
    preprocessor = build_preprocessor(training_rows)
    transformed_names = preprocessor.fit(training_rows).get_feature_names_out().tolist()

    targets.to_csv(PROCESSED_DATA_DIR / "event_targets.csv", index=False)
    training.to_csv(PROCESSED_DATA_DIR / "train_events.csv", index=False)
    validation.to_csv(PROCESSED_DATA_DIR / "validation_events.csv", index=False)
    missing_summary.to_csv(
        PROCESSED_DATA_DIR / "eligible_missing_values.csv", index=False
    )
    with (PROCESSED_DATA_DIR / "train_sequences.pkl").open("wb") as file:
        pickle.dump(training_sequences, file, protocol=pickle.HIGHEST_PROTOCOL)
    with (PROCESSED_DATA_DIR / "validation_sequences.pkl").open("wb") as file:
        pickle.dump(validation_sequences, file, protocol=pickle.HIGHEST_PROTOCOL)
    (PROCESSED_DATA_DIR / "feature_columns.json").write_text(
        json.dumps(feature_columns, indent=2) + "\n", encoding="utf-8"
    )
    joblib.dump(preprocessor, PROCESSED_DATA_DIR / "preprocessor.joblib")

    targets_for_retained = targets.loc[
        targets[EVENT_ID_COLUMN].isin(retained_ids)
    ]
    write_report(
        original_event_count=target_result.original_event_count,
        missing_event_id_rows=target_result.missing_event_id_rows,
        missing_eligible_events=len(events_missing_eligible),
        missing_final_risk_events=target_result.missing_final_risk_events,
        tied_final_cdm_events=target_result.tied_final_cdm_events,
        eligible_sequence_event_count=eligible_sequence_event_count,
        final_cdm_at_cutoff_count=final_cdm_at_cutoff_count,
        events_without_nonfinal_input=len(events_without_nonfinal_input),
        retained_event_count=len(retained_ids),
        excluded_event_count=excluded_event_count,
        targets=targets,
        training=training,
        validation=validation,
        stratified=stratified,
        missing_summary=missing_summary,
        feature_columns=feature_columns,
    )

    assert set(training_sequences) == set(training[EVENT_ID_COLUMN])
    assert set(validation_sequences) == set(validation[EVENT_ID_COLUMN])
    assert not set(training_sequences).intersection(validation_sequences)
    assert all(not sequence.empty for sequence in training_sequences.values())
    assert all(not sequence.empty for sequence in validation_sequences.values())
    assert all(
        sequence[TIME_TO_TCA_COLUMN].ge(ELIGIBILITY_CUTOFF_DAYS).all()
        for sequence in (*training_sequences.values(), *validation_sequences.values())
    )
    assert all(
        not set(sequence.index).intersection(target_result.final_cdm_indices.values())
        for sequence in (*training_sequences.values(), *validation_sequences.values())
    )

    class_distribution = Counter(targets_for_retained[HIGH_RISK_COLUMN].dropna())
    print(f"Source events: {target_result.original_event_count:,}")
    print(f"Eligible sequence events: {eligible_sequence_event_count:,}")
    print(f"Retained supervised events: {len(retained_ids):,}")
    print(f"Events without eligible warnings: {len(events_missing_eligible):,}")
    print(f"Events without eligible non-final inputs: {len(events_without_nonfinal_input):,}")
    print(f"Events missing final risk: {target_result.missing_final_risk_events:,}")
    print(f"Rows missing event_id: {target_result.missing_event_id_rows:,}")
    print(
        f"Split: {len(training):,} train / {len(validation):,} validation; "
        f"stratified={stratified}"
    )
    print(f"Retained class counts: {dict(class_distribution)}")
    print(f"Approved input features: {len(feature_columns)}")
    print(f"Transformed feature names: {len(transformed_names)}")
    print(f"Training eligible CDM rows: {len(training_rows):,}")
    print(f"Validation eligible CDM rows: {len(validation_rows):,}")
    print(f"Report: {PREPROCESSING_REPORT_PATH}")
    print(f"Processed data: {PROCESSED_DATA_DIR}")


if __name__ == "__main__":
    main()
