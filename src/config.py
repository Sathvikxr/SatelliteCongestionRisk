"""Shared configuration for Stage 2 event-level data preparation."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "extracted"
    / "Collision Avoidance Challenge - Dataset"
    / "kelvins_competition_data"
    / "train_data.csv"
)
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
PREPROCESSING_REPORT_PATH = RESULTS_DIR / "preprocessing_report.md"

EVENT_ID_COLUMN = "event_id"
TIME_TO_TCA_COLUMN = "time_to_tca"
CDM_RISK_COLUMN = "risk"
FINAL_RISK_COLUMN = "final_risk"
HIGH_RISK_COLUMN = "high_risk"
ELIGIBILITY_CUTOFF_DAYS = 2.0
HIGH_RISK_THRESHOLD = -6.0
VALIDATION_SIZE = 0.2
RANDOM_STATE = 42

TARGET_COLUMNS = {FINAL_RISK_COLUMN, HIGH_RISK_COLUMN}
NON_FEATURE_COLUMNS = {
    EVENT_ID_COLUMN,
    FINAL_RISK_COLUMN,
    HIGH_RISK_COLUMN,
}
