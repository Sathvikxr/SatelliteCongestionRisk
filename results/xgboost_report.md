# Stage 4: XGBoost Classification Report

## Objective
Predict event-level `high_risk` (1) versus non-high-risk (0), where high-risk means actual `final_risk >= -6`. The default operating threshold is 0.50; validation thresholds are compared but no test set is used to choose one.

## Dataset and class distribution
Uses Stage 2 processed sequences and metadata, and the same event-level training/validation split used by Random Forest. No original or test CSV was read.
- Training events: 9,539; positives 257; negatives 9,282.
- Validation events: 2,385; positives 64; negatives 2,321.
- Event IDs are disjoint between splits.

## Feature engineering
Reuses `build_event_feature_table` and the same Stage 2 sequence inputs, cutoff/exclusion rules, chronological ordering, categorical summaries, numeric temporal statistics, and covariance-determinant log10 transformation used for Random Forest. This gives one feature row per event. Historical eligible non-final CDM `risk` values are included; the actual final CDM and `event_id`, `final_risk`, and `high_risk` are excluded from model inputs.

## XGBoost architecture and preprocessing
Uses `XGBClassifier` with histogram-based tree construction, binary logistic probabilities, and `eval_metric='aucpr'`. Training-derived preprocessing uses median numerical imputation and maps missing categorical values to an explicit `__missing__` category before one-hot encoding (`handle_unknown='ignore'`). The fitted preprocessor is not refit on validation data. Log10-transformed covariance determinant summaries keep large raw determinant values in a tree-compatible range.

Baseline configuration: `n_estimators=300`, `learning_rate=0.05`, `max_depth=5`, `subsample=0.8`, `colsample_bytree=0.8`, `random_state=42`, `tree_method='hist'`, `eval_metric='aucpr'`.

## Class-imbalance handling
Training counts produce `scale_pos_weight = negatives / positives = 36.116732`. The baseline uses this ratio. Two controlled alternatives are also compared: no weighting (`1.0`) and the square root of the ratio. They use the same features, split, and tree configuration; the ratio-weighted baseline remains the saved primary model.

| setting | scale_pos_weight | accuracy | precision_high_risk | recall_high_risk | f1_high_risk | pr_auc_average_precision | roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| unweighted | 1.0000 | 0.9841 | 0.7600 | 0.5938 | 0.6667 | 0.7227 | 0.9659 |
| sqrt_ratio | 6.0097 | 0.9836 | 0.7273 | 0.6250 | 0.6723 | 0.6962 | 0.9672 |
| ratio_weighted_baseline | 36.1167 | 0.9807 | 0.6452 | 0.6250 | 0.6349 | 0.7089 | 0.9638 |

## Validation metrics at threshold 0.50
| metric | value |
| --- | --- |
| accuracy | 0.9807 |
| precision_high_risk | 0.6452 |
| recall_high_risk | 0.6250 |
| f1_high_risk | 0.6349 |
| pr_auc_average_precision | 0.7089 |
| roc_auc | 0.9638 |

Confusion matrix; rows are actual `[0, 1]`, columns predicted `[0, 1]`:

| | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| Actual 0 | 2,299 | 22 |
| Actual 1 | 24 | 40 |

At threshold 0.50, the model finds 40 of 64 validation high-risk events and misses 24. False alarms among non-high-risk events: 22.

## Threshold analysis
True-positive, false-positive, true-negative, false-negative counts and positive-class precision, recall, and F1:

| threshold | true_positives | false_positives | true_negatives | false_negatives | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1000 | 50 | 58 | 2263 | 14 | 0.4630 | 0.7812 | 0.5814 |
| 0.2000 | 48 | 38 | 2283 | 16 | 0.5581 | 0.7500 | 0.6400 |
| 0.3000 | 45 | 30 | 2291 | 19 | 0.6000 | 0.7031 | 0.6475 |
| 0.4000 | 44 | 28 | 2293 | 20 | 0.6111 | 0.6875 | 0.6471 |
| 0.5000 | 40 | 22 | 2299 | 24 | 0.6452 | 0.6250 | 0.6349 |

Random Forest and XGBoost default-threshold comparison on the same validation events:

| model | precision | recall | f1 | pr_auc | roc_auc |
| --- | --- | --- | --- | --- | --- |
| Random Forest | 0.8750 | 0.3281 | 0.4773 | 0.6696 | 0.9597 |
| XGBoost | 0.6452 | 0.6250 | 0.6349 | 0.7089 | 0.9638 |

Threshold-dependent comparison (both models use the same validation IDs):

| threshold | true_positives_random_forest | false_positives_random_forest | true_negatives_random_forest | false_negatives_random_forest | precision_random_forest | recall_random_forest | f1_random_forest | true_positives_xgboost | false_positives_xgboost | true_negatives_xgboost | false_negatives_xgboost | precision_xgboost | recall_xgboost | f1_xgboost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1000 | 49 | 80 | 2241 | 15 | 0.3798 | 0.7656 | 0.5078 | 50 | 58 | 2263 | 14 | 0.4630 | 0.7812 | 0.5814 |
| 0.2000 | 42 | 36 | 2285 | 22 | 0.5385 | 0.6562 | 0.5915 | 48 | 38 | 2283 | 16 | 0.5581 | 0.7500 | 0.6400 |
| 0.3000 | 37 | 15 | 2306 | 27 | 0.7115 | 0.5781 | 0.6379 | 45 | 30 | 2291 | 19 | 0.6000 | 0.7031 | 0.6475 |
| 0.4000 | 29 | 7 | 2314 | 35 | 0.8056 | 0.4531 | 0.5800 | 44 | 28 | 2293 | 20 | 0.6111 | 0.6875 | 0.6471 |
| 0.5000 | 21 | 3 | 2318 | 43 | 0.8750 | 0.3281 | 0.4773 | 40 | 22 | 2299 | 24 | 0.6452 | 0.6250 | 0.6349 |

The comparison describes this split only. No claim of model superiority is made beyond the reported metrics.

## Feature importance and explainability
Gain is average loss reduction for splits using a feature; weight counts splits and cover summarizes observations affected by splits. They are predictive-model diagnostics, not proof of causation.

Top 20 features ranked by gain:

| Rank | Feature | Gain |
| ---: | --- | ---: |
| 1 | `numeric__risk__latest` | 488.870636 |
| 2 | `numeric__t_crdot_t__mean` | 416.501648 |
| 3 | `numeric__risk__mean` | 362.110748 |
| 4 | `numeric__c_sedr__latest` | 232.736420 |
| 5 | `numeric__t_ct_r__std` | 110.888512 |
| 6 | `numeric__t_ctdot_rdot__min` | 110.424149 |
| 7 | `numeric__c_obs_used__mean` | 106.347443 |
| 8 | `numeric__c_sigma_rdot__delta_latest_minus_earliest` | 106.302589 |
| 9 | `numeric__mahalanobis_distance__std` | 102.318748 |
| 10 | `numeric__c_time_lastob_end__mean` | 98.166191 |
| 11 | `numeric__c_sedr__min` | 97.685577 |
| 12 | `numeric__c_crdot_r__earliest` | 90.974915 |
| 13 | `numeric__c_sedr__mean` | 90.493279 |
| 14 | `categorical__c_object_type__latest_ROCKET BODY` | 89.037781 |
| 15 | `numeric__c_ct_r__max` | 85.580132 |
| 16 | `numeric__max_risk_scaling__delta_latest_minus_earliest` | 83.602821 |
| 17 | `numeric__eligible_cdm_count` | 78.069313 |
| 18 | `numeric__c_j2k_ecc__delta_latest_minus_earliest` | 74.582703 |
| 19 | `numeric__t_crdot_r__max` | 70.964691 |
| 20 | `numeric__c_rcs_estimate__trend_per_day` | 70.691246 |

Full gain, weight, and cover values are saved in `results/metrics/xgboost_feature_importances.csv`. SHAP is not installed; SHAP summary was skipped.

## Limitations and observations
- Rare positive events make precision and recall threshold-sensitive; operational costs of missed events and false alarms need domain review.
- A single fixed validation split does not establish future operational generalization or probability calibration.
- Alternative class weights are exploratory validation comparisons, not a replacement for a separate, predeclared model-selection protocol.
- The validation set has been used for reporting and alternative weighting comparison; final threshold/model selection should be treated as model selection and not as an unbiased final estimate.
- No Random Forest files were changed; no test data, LSTM, or Transformer was used.

## Saved artifacts
- `models/xgboost_pipeline.joblib` — fitted preprocessing and baseline model.
- `models/xgboost_preprocessor.joblib` and `models/xgboost_model.json` — portable separate components.
- Validation predictions: `results/predictions/xgboost_validation_predictions.csv`.
- Metrics and plots are saved with `xgboost_`-prefixed names.
