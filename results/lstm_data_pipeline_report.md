# Stage 5: LSTM Sequence Data Preparation

## Scope and runtime

This stage prepares sequences only. No LSTM architecture was implemented or
trained, and no Random Forest, XGBoost, Stage 2, or validation artifacts were
modified. The pipeline reads only the existing processed training and validation
files; it does not load either test CSV or the raw 2015–2019 file.

PyTorch **2.14.1+cpu** is installed in the active Python 3.10.4 environment;
CUDA is unavailable. TensorFlow and standalone Keras are not installed. No
framework was installed. The data pipeline returns NumPy arrays and a separate
boolean mask, so it remains usable with PyTorch without binding preprocessing
to a model framework.

## Existing sequence data inspected

The Stage 2 pickle files contain dictionaries keyed by `event_id`. Each value is
a Pandas DataFrame with one row per eligible, non-final CDM and the 102 approved
CDM feature columns in `data/processed/feature_columns.json`. Metadata IDs match
the sequence keys, and the saved `high_risk` labels match `event_targets.csv`.
There are no duplicate event IDs within either split or event IDs shared between
splits.

| Split | Events | Eligible CDM rows | Sequence length (min / median / mean / max) | Class 0 / class 1 |
|---|---:|---:|---:|---:|
| Training | 9,539 | 87,213 | 1 / 10 / 9.143 / 17 | 9,282 / 257 |
| Validation | 2,385 | 21,676 | 1 / 10 / 9.088 / 17 | 2,321 / 64 |

The pickle sequences are ordered earliest-to-latest: `time_to_tca` is
non-increasing within each event. All inspected rows have finite
`time_to_tca >= 2.0`. A check against the primary training CSV confirmed that
the actual final CDM row is absent from every retained sequence, including
events where that final row would otherwise satisfy the cutoff. Historical
row-level `risk` remains in the sequence; `event_id`, `final_risk`, and
`high_risk` are not model input columns.

The raw schema has 101 numeric dtypes and one object dtype. For preprocessing,
`mission_id` is treated as nominal categorical data despite its integer storage
type; `c_object_type` is also categorical. The remaining 100 input columns are
numerical. This explicit choice avoids treating mission IDs as ordered
measurements.

## Missing values and large numerical values

Before imputation, the training CDM rows contain 181,341 missing values
(2.0385% of 8,895,726 feature cells); 50 of the 102 raw columns have at least
one missing value. Validation contains 45,958 missing values (2.0787% of
2,210,952 cells), also across 50 columns. `c_rcs_estimate` has the most missing
training values: 28,388 (32.54%). The pipeline retains all input columns.

Non-finite numeric values are treated as missing. The existing Random Forest
feature engineering applies `log10` to positive
`t_position_covariance_det` and `c_position_covariance_det` values; the same
fixed transformation is applied here, and non-positive values become missing.
This is also important for float32 compatibility: the inspected raw covariance
determinants reached approximately `6.73e46`.

The preprocessing object is fitted only on flattened training CDMs:

- Numeric: training-derived median imputation, followed by `RobustScaler`.
- Categorical: constant missing-category imputation, followed by dense
  one-hot encoding with unknown categories ignored.
- `mission_id` values are converted to strings before encoding.
- Feature names are retained through the fitted transformer's
  `get_feature_names_out()` method.
- Validation values are only transformed; they are not used to fit imputers,
  category vocabularies, or scaler statistics.

## Padding and output contract

The common sequence length is derived from the training split maximum: **17**
CDMs. Sequences are post-padded (right-padded) with zeros, without truncation.
Validation currently also has a maximum length of 17. If a future sequence is
longer than the training-derived length, preparation raises an error rather
than silently dropping observations.

The `features` output is dense `float32`, with shapes:

- Training: `(9539, 17, 124)`.
- Validation: `(2385, 17, 124)`.

One-hot encoding expands the 102 raw columns to **124 transformed features**.
The accompanying `mask` is Boolean with shapes `(9539, 17)` and `(2385, 17)`;
`True` marks a real CDM and `False` marks padding. The mask is separate from the
feature values, so a valid observation whose transformed values happen to be
zero is not confused with padding. The pipeline does not create framework
tensors; the mask can be passed explicitly to a future PyTorch sequence model.

Each output batch also contains event IDs, aligned binary labels, and transformed
feature names. Class counts were checked against the existing split metadata;
the class imbalance is preserved and no resampling is performed here.

## Leakage and consistency checks

The implementation and tests verify:

- Existing event-level train/validation split is preserved and disjoint.
- Sequence IDs equal the corresponding metadata IDs and labels align by ID.
- Every retained sequence is non-empty and has a valid final target.
- Input CDMs obey the two-day cutoff and earliest-to-latest ordering.
- The final CDM row is excluded; historical eligible `risk` remains.
- Event IDs and both target columns are rejected from feature inputs.
- Preprocessing is fitted on training sequences only; validation-only
  categories are ignored safely.
- Missing values yield finite transformed values.
- Padding is on the right, with a matching explicit mask.
- Repeated preparation on identical inputs is deterministic.

## Assumptions and decisions before model training

1. **Confirm `mission_id` as nominal.** It is an integer in the CSV but is
   encoded categorically here; this is a semantic preprocessing assumption.
2. **Longer sequences at inference.** The current contract rejects sequences
   longer than 17 rather than truncating them. Decide whether future inference
   should use dynamic padding/bucketing or a documented maximum-length policy.
3. **Imbalance strategy.** The pipeline keeps the natural class distribution.
   The training stage must choose how to handle the approximately 2.69% positive
   class and which validation metric/operating threshold to prioritize.

## Files created

- `src/lstm_data_pipeline.py`
- `tests/test_lstm_data_pipeline.py`

The pipeline can be run with `python -m src.lstm_data_pipeline` from the project
root. No processed sequence files or fitted model artifacts are written or
overwritten by this stage.
