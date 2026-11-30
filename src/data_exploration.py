"""Explore the locally downloaded Satellite Collision Avoidance Challenge data."""

from __future__ import annotations

import gc
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "extracted"
RESULTS_ROOT = PROJECT_ROOT / "results"
FIGURES_ROOT = RESULTS_ROOT / "figures"
METRICS_ROOT = RESULTS_ROOT / "metrics"
REPORT_PATH = RESULTS_ROOT / "data_exploration_report.md"

# These names and meanings are taken from the dataset's included documentation.
DOCUMENTED_FIELDS = {
    "event_id": "Unique collision/close-approach event identifier.",
    "risk": "Self-computed risk at the epoch of each CDM (base-10 log).",
    "time_to_tca": "Time interval between CDM creation and closest approach, in days.",
    "max_risk_estimate": "Maximum collision probability obtained by scaling combined covariance.",
    "max_risk_scaling": "Scaling factor used to compute maximum collision probability.",
    "miss_distance": "Relative position between chaser and target at TCA, in metres.",
    "c_object_type": "Object type of the chaser at collision risk with the satellite.",
}


def describe_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".zip":
        return "ZIP archive"
    if suffix == ".gz":
        return "Gzip-compressed file"
    if suffix == ".csv":
        return "CSV data file"
    if suffix in {".txt", ".md"}:
        return "Text/documentation file"
    return f"{suffix or 'No extension'} file"


def dataset_role(path: Path) -> str:
    name = path.name.lower()
    if name == "train_data.csv":
        return "Training split (filename-based identification)"
    if name == "test_data.csv":
        return "Test split (filename-based identification)"
    if name == "test_data_private.csv":
        return "Private test split (filename-based identification)"
    if "raw_data" in name:
        return "Raw-data file (filename-based identification)"
    return "CSV dataset (role not established from filename)"


def save_event_plot(event_lengths: dict[str, pd.Series]) -> None:
    if not event_lengths:
        return

    fig, axis = plt.subplots(figsize=(10, 6))
    for label, lengths in event_lengths.items():
        if not lengths.empty:
            axis.hist(
                lengths,
                bins=40,
                alpha=0.45,
                label=label,
                histtype="stepfilled",
            )
    axis.set(title="CDM records per event", xlabel="CDM records per event", ylabel="Events")
    axis.set_yscale("log")
    axis.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_ROOT / "cdms_per_event.png", dpi=150)
    plt.close(fig)


def save_missingness_plot(missing_summary: pd.DataFrame) -> None:
    if missing_summary.empty:
        return
    nonzero = missing_summary[missing_summary["missing_count"] > 0]
    if nonzero.empty:
        return

    top = (
        nonzero.sort_values(["dataset", "missing_percentage"], ascending=[True, False])
        .groupby("dataset", sort=False)
        .head(10)
        .copy()
    )
    top["plot_label"] = top["dataset"] + " | " + top["column"]
    top = top.sort_values("missing_percentage")
    fig_height = max(5, min(14, 0.28 * len(top)))
    fig, axis = plt.subplots(figsize=(11, fig_height))
    axis.barh(top["plot_label"], top["missing_percentage"])
    axis.set(
        title="Columns with the highest missing-value percentages",
        xlabel="Missing values (%)",
    )
    fig.tight_layout()
    fig.savefig(FIGURES_ROOT / "missing_values_top_columns.png", dpi=150)
    plt.close(fig)


def save_risk_time_plot(samples: dict[str, pd.DataFrame]) -> None:
    eligible = [(label, points) for label, points in samples.items() if not points.empty]
    if not eligible:
        return

    fig, axis = plt.subplots(figsize=(10, 6))
    for label, points in eligible:
        if len(points) > 5000:
            points = points.sample(n=5000, random_state=42)
        axis.scatter(
            points["time_to_tca"],
            points["risk"],
            s=8,
            alpha=0.35,
            label=label,
        )
    axis.set(
        title="Documented risk versus time to closest approach",
        xlabel="time_to_tca (days)",
        ylabel="risk (base-10 log, per dataset documentation)",
    )
    axis.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_ROOT / "risk_vs_time_to_tca.png", dpi=150)
    plt.close(fig)


def format_sequence_stats(row: dict[str, object]) -> str:
    if not row.get("event_id_available"):
        return "Unavailable: no `event_id` column."
    if not row.get("event_count"):
        return "No non-missing event IDs to summarize."
    return (
        f"{row['event_count']:,} events; CDMs/event "
        f"min {row['cdms_per_event_min']:,}, "
        f"max {row['cdms_per_event_max']:,}, "
        f"mean {row['cdms_per_event_mean']:.2f}, "
        f"median {row['cdms_per_event_median']:.2f}."
    )


def main() -> None:
    if not DATA_ROOT.exists():
        raise FileNotFoundError(
            f"Extracted dataset directory not found: {DATA_ROOT}. "
            "Extract the supplied archives into data/extracted/ first."
        )

    FIGURES_ROOT.mkdir(parents=True, exist_ok=True)
    METRICS_ROOT.mkdir(parents=True, exist_ok=True)

    raw_root = PROJECT_ROOT / "data" / "raw"
    discovered_files = sorted(
        [path for root in (raw_root, DATA_ROOT) if root.exists()
         for path in root.rglob("*") if path.is_file()]
    )
    csv_files = [path for path in discovered_files if path.suffix.lower() == ".csv"]
    if not csv_files:
        raise FileNotFoundError(f"No extracted CSV files found under {DATA_ROOT}.")

    print("Dataset files discovered under data/raw and data/extracted:")
    for path in discovered_files:
        print(f"  {path.relative_to(PROJECT_ROOT)} — {describe_file(path)}")

    missing_rows: list[dict[str, object]] = []
    event_summary_rows: list[dict[str, object]] = []
    event_length_rows: list[dict[str, object]] = []
    event_lengths_for_plot: dict[str, pd.Series] = {}
    report_sections: list[str] = []
    risk_time_samples: dict[str, pd.DataFrame] = {}

    for path in csv_files:
        label = path.relative_to(DATA_ROOT).as_posix()
        role = dataset_role(path)
        dataframe = pd.read_csv(path, low_memory=False)
        row_count, column_count = dataframe.shape
        if {"risk", "time_to_tca"}.issubset(dataframe.columns):
            points = dataframe[["time_to_tca", "risk"]].dropna()
            if len(points) > 5000:
                points = points.sample(n=5000, random_state=42)
            risk_time_samples[label] = points
        print(f"\n{'=' * 88}\nDataset: {label}\nRole: {role}")
        print(f"Dimensions: {row_count:,} rows × {column_count:,} columns")
        print("\nColumn names:")
        print(dataframe.columns.tolist())
        print("\nData types:")
        print(dataframe.dtypes.to_string())
        print("\nFirst five rows:")
        print(dataframe.head().to_string(index=False))

        missing_counts = dataframe.isna().sum()
        missing_frame = pd.DataFrame(
            {
                "dataset": label,
                "column": missing_counts.index,
                "missing_count": missing_counts.values,
                "missing_percentage": (
                    missing_counts.values / row_count * 100 if row_count else 0
                ),
            }
        )
        missing_rows.extend(missing_frame.to_dict(orient="records"))
        print("\nMissing values (nonzero columns):")
        nonzero_missing = missing_frame[missing_frame["missing_count"] > 0]
        if nonzero_missing.empty:
            print("None")
        else:
            print(
                nonzero_missing.sort_values("missing_count", ascending=False)
                .to_string(index=False, formatters={"missing_percentage": "{:.2f}%".format})
            )

        duplicate_rows = int(dataframe.duplicated().sum())
        has_event_id = "event_id" in dataframe.columns
        sequence_lengths = pd.Series(dtype="int64")
        if has_event_id:
            sequence_lengths = dataframe.groupby("event_id", dropna=True).size()
            event_count = int(sequence_lengths.size)
            for event_id, cdm_count in sequence_lengths.items():
                event_length_rows.append(
                    {
                        "dataset": label,
                        "event_id": event_id,
                        "cdm_count": int(cdm_count),
                    }
                )
            sequence_stats: dict[str, object] = {
                "event_id_available": True,
                "event_count": event_count,
                "cdms_per_event_min": int(sequence_lengths.min()) if event_count else None,
                "cdms_per_event_max": int(sequence_lengths.max()) if event_count else None,
                "cdms_per_event_mean": float(sequence_lengths.mean()) if event_count else None,
                "cdms_per_event_median": float(sequence_lengths.median()) if event_count else None,
            }
            event_lengths_for_plot[label] = sequence_lengths
        else:
            sequence_stats = {
                "event_id_available": False,
                "event_count": None,
                "cdms_per_event_min": None,
                "cdms_per_event_max": None,
                "cdms_per_event_mean": None,
                "cdms_per_event_median": None,
            }

        summary_row = {
            "dataset": label,
            "role": role,
            "rows": row_count,
            "columns": column_count,
            "duplicate_rows": duplicate_rows,
            **sequence_stats,
        }
        event_summary_rows.append(summary_row)
        print(f"\nDuplicate rows: {duplicate_rows:,}")
        print(f"Unique non-missing event IDs: {sequence_stats['event_count']}")
        print(f"CDM sequence statistics: {format_sequence_stats(summary_row)}")

        present_documented_fields = [
            f"`{field}` — {description}"
            for field, description in DOCUMENTED_FIELDS.items()
            if field in dataframe.columns
        ]
        absent_documented_fields = [
            field for field in DOCUMENTED_FIELDS if field not in dataframe.columns
        ]
        risk_label_status = (
            "present (`risk` column)"
            if "risk" in dataframe.columns
            else "absent (no `risk` column)"
        )
        print("\nDocumented fields present:")
        print("\n".join(f"  {field}" for field in present_documented_fields) or "  None")
        print("Documented fields absent:")
        print(", ".join(absent_documented_fields) or "None")
        print(f"Existing documented risk field: {risk_label_status}")

        top_missing = nonzero_missing.sort_values(
            ["missing_count", "column"], ascending=[False, True]
        ).head(10)
        if top_missing.empty:
            missing_text = "No missing values were observed."
        else:
            missing_text = "; ".join(
                f"`{item.column}`: {int(item.missing_count):,} "
                f"({item.missing_percentage:.2f}%)"
                for item in top_missing.itertuples(index=False)
            )
        report_sections.append(
            "\n".join(
                [
                    f"### `{label}`",
                    f"- Apparent role: {role}.",
                    f"- Dimensions: {row_count:,} rows × {column_count:,} columns.",
                    f"- Duplicate rows: {duplicate_rows:,}.",
                    f"- Event summary: {format_sequence_stats(summary_row)}",
                    f"- Existing documented risk field: {risk_label_status}.",
                    f"- Documented fields present: "
                    f"{', '.join(f'`{field}`' for field in DOCUMENTED_FIELDS if field in dataframe.columns) or 'none'}.",
                    f"- Missing-value highlights: {missing_text}",
                ]
            )
        )

        del dataframe
        gc.collect()

    missing_summary = pd.concat(
        [pd.DataFrame(missing_rows)], ignore_index=True
    ) if missing_rows else pd.DataFrame(
        columns=["dataset", "column", "missing_count", "missing_percentage"]
    )
    event_summary = pd.DataFrame(event_summary_rows)
    event_lengths = pd.DataFrame(
        event_length_rows, columns=["dataset", "event_id", "cdm_count"]
    )
    missing_summary.to_csv(METRICS_ROOT / "missing_values_summary.csv", index=False)
    event_summary.to_csv(METRICS_ROOT / "event_count_summary.csv", index=False)
    event_lengths.to_csv(METRICS_ROOT / "event_sequence_lengths.csv", index=False)

    save_event_plot(event_lengths_for_plot)
    save_missingness_plot(missing_summary)
    save_risk_time_plot(risk_time_samples)

    documented_column_lines = [
        f"- `{field}` — {description}"
        for field, description in DOCUMENTED_FIELDS.items()
    ]
    report = "\n".join(
        [
            "# Data Exploration Report",
            "",
            "## Files discovered",
            *[
                f"- `{path.relative_to(PROJECT_ROOT).as_posix()}` — {describe_file(path)}."
                for path in discovered_files
            ],
            "",
            "The original archive files in `data/raw/` were not modified. Nested ZIP and "
            "gzip content was extracted under `data/extracted/` for inspection.",
            "",
            "## Dataset dimensions and event counts",
            *report_sections,
            "",
            "## Important documented columns",
            *documented_column_lines,
            "",
            "The `risk` field is present in some files and absent in others, as stated "
            "per dataset above. The documentation describes risk per CDM and says the "
            "event outcome of interest is the risk in the last CDM. Therefore, the "
            "event-level target is not a single field copied from every row; the "
            "prediction-time sequence cut-off still needs to be defined.",
            "",
            "The script reports documented fields only when those exact columns are "
            "present in a CSV. Other columns and their inferred pandas dtypes are "
            "printed during execution; consult the included text documentation for "
            "their definitions.",
            "",
            "## Sequence-length statistics",
            "Each CSV's event summary reports the number of unique non-missing "
            "`event_id` values and min/max/mean/median CDMs per event. Full per-event "
            "lengths are saved to `results/metrics/event_sequence_lengths.csv`.",
            "",
            "## Missing values and data-quality observations",
            "Missing-value counts and percentages for every column are saved to "
            "`results/metrics/missing_values_summary.csv`. Duplicate counts refer "
            "to exact duplicate rows within each individual CSV; they do not compare "
            "records across separate files. The reported summaries should be reviewed "
            "for split overlap, missing event identifiers, inconsistent dtypes, and "
            "whether raw and competition CSVs overlap before any modeling decisions.",
            "",
            "## Target-definition questions to resolve before modeling",
            "- Is the goal to predict the final `risk` value of an event, as described "
            "in the dataset documentation, or a different outcome?",
            "- If predicting final event risk, which CDM time horizon or sequence "
            "prefix is available at prediction time, and which rows must be excluded "
            "to avoid using the final CDM or future information?",
            "- Should the competition training/test split define evaluation, or should "
            "events be split independently to prevent event-level overlap?",
            "- Should the raw-data CSV be used, or should analysis be limited to the "
            "competition train/test files?",
            "- How should rows with missing `risk`, `time_to_tca`, or `event_id` be "
            "handled once the target and evaluation protocol are agreed?",
            "",
            "## Generated outputs",
            "- `results/metrics/missing_values_summary.csv`",
            "- `results/metrics/event_count_summary.csv`",
            "- `results/metrics/event_sequence_lengths.csv`",
            "- `results/figures/cdms_per_event.png`",
            "- `results/figures/missing_values_top_columns.png` (only when missing "
            "values are present)",
            "- `results/figures/risk_vs_time_to_tca.png` (only when both documented "
            "fields are present)",
            "",
            "No preprocessing, feature engineering, or predictive models are "
            "implemented in this stage.",
            "",
        ]
    )
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"\nSaved report: {REPORT_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Saved metrics under: {METRICS_ROOT.relative_to(PROJECT_ROOT)}")
    print(f"Saved plots under: {FIGURES_ROOT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
