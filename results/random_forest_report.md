# Stage 3: Random Forest Validation Report

## Problem definition
Binary event-level classification: predict `high_risk = 1` when the actual final CDM `final_risk >= -6`; otherwise predict `0`. Validation predictions use a probability threshold of 0.50 unless a different threshold is stated. No threshold was selected using test data.

## Dataset summary
Only the processed Stage 2 event sequences and event metadata were used. The original CSV and `test_data.csv` were not loaded.
- Training events: **9,539** (257 high-risk).
- Validation events: **2,385** (64 high-risk).
- Event feature rows: 9,539 training and 2,385 validation; IDs are disjoint.
- Class prevalence: 2.69% in training and 2.68% in validation.

## Event-level feature engineering
Each Stage 2 sequence contributes exactly one event vector. The sequence is already ordered earliest warning to latest eligible non-final warning. For numeric CDM fields the vector contains earliest/latest values, mean, sample standard deviation (zero for a singleton), min/max, latest-minus-earliest change, and a linear slope per elapsed day when at least two valid time points exist. Slopes with insufficient observations remain missing for imputation.
Additional features are eligible CDM count, sequence duration, earliest and latest `time_to_tca`. `risk`, `miss_distance`, `relative_speed`, and `max_risk_estimate` receive the same explicitly named temporal summaries. The two documented covariance-determinant inputs are converted to log10 before summary statistics: their observed magnitude exceeds the float32 range accepted by scikit-learn trees. Non-positive values are treated as missing and imputed from training data.

Categorical `c_object_type` is summarized as earliest, latest, and mode, then one-hot encoded.
The actual final CDM is excluded from all input sequences, including cases where its own `time_to_tca` is at least two days. Thus the event's target risk cannot be included as an event feature. `event_id`, `final_risk`, and `high_risk` are not part of the estimator feature matrix.

## Preprocessing
A scikit-learn pipeline fits numerical median imputation, categorical most-frequent imputation, and one-hot encoding with `handle_unknown='ignore'` on training event rows only. Validation features are only transformed. Feature names are preserved with `get_feature_names_out`; no scaling is used.

## Random Forest configuration
- `n_estimators=300`, `random_state=42`, `class_weight='balanced'`, `n_jobs=-1`.
- Validation uses the pre-existing event-level split; no resplitting and no test-set use.
- The principal objective is high-risk retrieval and precision-recall behavior, not raw accuracy alone.

## Validation metrics at threshold 0.50
- **accuracy:** 0.9807.
- **precision_high_risk:** 0.8750.
- **recall_high_risk:** 0.3281.
- **f1_high_risk:** 0.4773.
- **pr_auc_average_precision:** 0.6696.
- **roc_auc:** 0.9597.

Confusion matrix, rows = actual class `[0, 1]`, columns = predicted class `[0, 1]`:

| | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| Actual 0 | 2,318 | 3 |
| Actual 1 | 43 | 21 |

The model found 21 of 64 actual high-risk events at threshold 0.50, while marking 3 non-high-risk events as high-risk. This threshold trades missed high-risk cases against false alarms; do not interpret accuracy alone as operational suitability.

## Threshold comparison
These validation-only operating points are reported for comparison; no test-set threshold tuning was performed.

| Threshold | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: |
| 0.10 | 0.3798 | 0.7656 | 0.5078 |
| 0.20 | 0.5385 | 0.6562 | 0.5915 |
| 0.30 | 0.7115 | 0.5781 | 0.6379 |
| 0.40 | 0.8056 | 0.4531 | 0.5800 |
| 0.50 | 0.8750 | 0.3281 | 0.4773 |

## Top 20 feature importances
Importance is Random Forest mean decrease in impurity. These values describe how the fitted trees used features; they do not establish causal effects. Strong importance for early/late risk or its trend may indicate that historical risk estimates track later event risk; distance, speed, and uncertainty summaries may capture changing conjunction geometry or estimate confidence. These are possible interpretations, not causal findings.

| Rank | Feature | Importance |
| ---: | --- | ---: |
| 1 | `numeric__risk__latest` | 0.058023 |
| 2 | `numeric__risk__mean` | 0.041028 |
| 3 | `numeric__risk__min` | 0.039386 |
| 4 | `numeric__risk__max` | 0.034518 |
| 5 | `numeric__max_risk_scaling__latest` | 0.033621 |
| 6 | `numeric__risk__earliest` | 0.032556 |
| 7 | `numeric__max_risk_scaling__max` | 0.032542 |
| 8 | `numeric__max_risk_scaling__mean` | 0.028063 |
| 9 | `numeric__risk__delta_latest_minus_earliest` | 0.026629 |
| 10 | `numeric__max_risk_estimate__latest` | 0.023401 |
| 11 | `numeric__max_risk_scaling__std` | 0.022419 |
| 12 | `numeric__max_risk_estimate__max` | 0.020135 |
| 13 | `numeric__max_risk_estimate__min` | 0.019295 |
| 14 | `numeric__max_risk_scaling__delta_latest_minus_earliest` | 0.018680 |
| 15 | `numeric__max_risk_estimate__mean` | 0.018060 |
| 16 | `numeric__max_risk_scaling__min` | 0.018040 |
| 17 | `numeric__risk__std` | 0.017317 |
| 18 | `numeric__max_risk_estimate__earliest` | 0.013729 |
| 19 | `numeric__max_risk_scaling__earliest` | 0.012573 |
| 20 | `numeric__max_risk_scaling__trend_per_day` | 0.011122 |

The event-level feature matrix contains 815 engineered columns before categorical one-hot expansion; the fitted estimator received 827 transformed columns.

## Limitations and observations
- Validation results estimate performance only for this held-out event split; generalization to future operational data is not established.
- High-risk events are a minority, so threshold choice and false-negative consequences need domain review.
- Impurity importance can favor features with many possible split points and should be complemented by other explainability analyses before scientific claims.
- Random Forest probabilities and thresholds are not necessarily calibrated for deployment.
- No XGBoost, LSTM, Transformer, or test-data evaluation was performed.

## Artifacts
- `models/random_forest_pipeline.joblib` — fitted preprocessing and classifier pipeline plus feature schema and metadata.
- `results/predictions/random_forest_validation_predictions.csv`.
- Metrics CSV/JSON and plots are saved under `results/metrics/` and `results/figures/`.
