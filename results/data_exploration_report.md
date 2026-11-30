# Data Exploration Report

## Files discovered
- `data/extracted/Collision Avoidance Challenge - Dataset/kelvins_competition_data/test_data.csv` — CSV data file.
- `data/extracted/Collision Avoidance Challenge - Dataset/kelvins_competition_data/test_data_private.csv` — CSV data file.
- `data/extracted/Collision Avoidance Challenge - Dataset/kelvins_competition_data/train_data.csv` — CSV data file.
- `data/extracted/Collision Avoidance Challenge - Dataset/kelvins_competition_data/train_data.zip` — ZIP archive.
- `data/extracted/Collision Avoidance Challenge - Dataset/raw_data/raw_data_2015-2019.csv` — CSV data file.
- `data/extracted/Collision Avoidance Challenge - Dataset/raw_data/raw_data_2015-2019.gz` — Gzip-compressed file.
- `data/extracted/Collision Avoidance Challenge - Dataset/raw_data/raw_data_2015-2019.txt` — Text/documentation file.
- `data/raw/Collision Avoidance Challenge - Dataset.zip` — ZIP archive.

The original archive files in `data/raw/` were not modified. Nested ZIP and gzip content was extracted under `data/extracted/` for inspection.

## Dataset dimensions and event counts
### `Collision Avoidance Challenge - Dataset/kelvins_competition_data/test_data.csv`
- Apparent role: Test split (filename-based identification).
- Dimensions: 24,484 rows × 103 columns.
- Duplicate rows: 0.
- Event summary: 2,167 events; CDMs/event min 1, max 17, mean 11.30, median 14.00.
- Existing documented risk field: present (`risk` column).
- Documented fields present: `event_id`, `risk`, `time_to_tca`, `max_risk_estimate`, `max_risk_scaling`, `miss_distance`, `c_object_type`.
- Missing-value highlights: `c_rcs_estimate`: 7,465 (30.49%); `AP`: 1,329 (5.43%); `F10`: 1,329 (5.43%); `F3M`: 1,329 (5.43%); `SSN`: 1,329 (5.43%); `c_cndot_n`: 1,223 (5.00%); `c_cndot_r`: 1,223 (5.00%); `c_cndot_rdot`: 1,223 (5.00%); `c_cndot_t`: 1,223 (5.00%); `c_cndot_tdot`: 1,223 (5.00%)
### `Collision Avoidance Challenge - Dataset/kelvins_competition_data/test_data_private.csv`
- Apparent role: Private test split (filename-based identification).
- Dimensions: 2,167 rows × 103 columns.
- Duplicate rows: 0.
- Event summary: 2,167 events; CDMs/event min 1, max 1, mean 1.00, median 1.00.
- Existing documented risk field: absent (no `risk` column).
- Documented fields present: `event_id`, `time_to_tca`, `max_risk_estimate`, `max_risk_scaling`, `miss_distance`, `c_object_type`.
- Missing-value highlights: `c_rcs_estimate`: 646 (29.81%); `c_cndot_n`: 238 (10.98%); `c_cndot_r`: 238 (10.98%); `c_cndot_rdot`: 238 (10.98%); `c_cndot_t`: 238 (10.98%); `c_cndot_tdot`: 238 (10.98%); `c_crdot_n`: 238 (10.98%); `c_crdot_r`: 238 (10.98%); `c_crdot_t`: 238 (10.98%); `c_ctdot_n`: 238 (10.98%)
### `Collision Avoidance Challenge - Dataset/kelvins_competition_data/train_data.csv`
- Apparent role: Training split (filename-based identification).
- Dimensions: 162,634 rows × 103 columns.
- Duplicate rows: 0.
- Event summary: 13,154 events; CDMs/event min 1, max 23, mean 12.36, median 13.00.
- Existing documented risk field: present (`risk` column).
- Documented fields present: `event_id`, `risk`, `time_to_tca`, `max_risk_estimate`, `max_risk_scaling`, `miss_distance`, `c_object_type`.
- Missing-value highlights: `c_rcs_estimate`: 52,841 (32.49%); `c_cndot_n`: 9,241 (5.68%); `c_cndot_r`: 9,241 (5.68%); `c_cndot_rdot`: 9,241 (5.68%); `c_cndot_t`: 9,241 (5.68%); `c_cndot_tdot`: 9,241 (5.68%); `c_crdot_n`: 9,241 (5.68%); `c_crdot_r`: 9,241 (5.68%); `c_crdot_t`: 9,241 (5.68%); `c_ctdot_n`: 9,241 (5.68%)
### `Collision Avoidance Challenge - Dataset/raw_data/raw_data_2015-2019.csv`
- Apparent role: Raw-data file (filename-based identification).
- Dimensions: 199,082 rows × 103 columns.
- Duplicate rows: 0.
- Event summary: 15,321 events; CDMs/event min 1, max 23, mean 12.99, median 14.00.
- Existing documented risk field: present (`risk` column).
- Documented fields present: `event_id`, `risk`, `time_to_tca`, `max_risk_estimate`, `max_risk_scaling`, `miss_distance`, `c_object_type`.
- Missing-value highlights: `c_rcs_estimate`: 63,958 (32.13%); `c_cndot_n`: 11,180 (5.62%); `c_cndot_r`: 11,180 (5.62%); `c_cndot_rdot`: 11,180 (5.62%); `c_cndot_t`: 11,180 (5.62%); `c_cndot_tdot`: 11,180 (5.62%); `c_crdot_n`: 11,180 (5.62%); `c_crdot_r`: 11,180 (5.62%); `c_crdot_t`: 11,180 (5.62%); `c_ctdot_n`: 11,180 (5.62%)

## Important documented columns
- `event_id` — Unique collision/close-approach event identifier.
- `risk` — Self-computed risk at the epoch of each CDM (base-10 log).
- `time_to_tca` — Time interval between CDM creation and closest approach, in days.
- `max_risk_estimate` — Maximum collision probability obtained by scaling combined covariance.
- `max_risk_scaling` — Scaling factor used to compute maximum collision probability.
- `miss_distance` — Relative position between chaser and target at TCA, in metres.
- `c_object_type` — Object type of the chaser at collision risk with the satellite.

The `risk` field is present in some files and absent in others, as stated per dataset above. The documentation describes risk per CDM and says the event outcome of interest is the risk in the last CDM. Therefore, the event-level target is not a single field copied from every row; the prediction-time sequence cut-off still needs to be defined.

The script reports documented fields only when those exact columns are present in a CSV. Other columns and their inferred pandas dtypes are printed during execution; consult the included text documentation for their definitions.

## Sequence-length statistics
Each CSV's event summary reports the number of unique non-missing `event_id` values and min/max/mean/median CDMs per event. Full per-event lengths are saved to `results/metrics/event_sequence_lengths.csv`.

## Missing values and data-quality observations
Missing-value counts and percentages for every column are saved to `results/metrics/missing_values_summary.csv`. Duplicate counts refer to exact duplicate rows within each individual CSV; they do not compare records across separate files. The reported summaries should be reviewed for split overlap, missing event identifiers, inconsistent dtypes, and whether raw and competition CSVs overlap before any modeling decisions.

## Target-definition questions to resolve before modeling
- Is the goal to predict the final `risk` value of an event, as described in the dataset documentation, or a different outcome?
- If predicting final event risk, which CDM time horizon or sequence prefix is available at prediction time, and which rows must be excluded to avoid using the final CDM or future information?
- Should the competition training/test split define evaluation, or should events be split independently to prevent event-level overlap?
- Should the raw-data CSV be used, or should analysis be limited to the competition train/test files?
- How should rows with missing `risk`, `time_to_tca`, or `event_id` be handled once the target and evaluation protocol are agreed?

## Generated outputs
- `results/metrics/missing_values_summary.csv`
- `results/metrics/event_count_summary.csv`
- `results/metrics/event_sequence_lengths.csv`
- `results/figures/cdms_per_event.png`
- `results/figures/missing_values_top_columns.png` (only when missing values are present)
- `results/figures/risk_vs_time_to_tca.png` (only when both documented fields are present)

No preprocessing, feature engineering, or predictive models are implemented in this stage.
