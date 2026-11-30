# Complete Project Audit â€” Satellite Collision Risk Prediction

**Audit date:** 5 November 2026  
**Scope:** Read-only review of the repository, source, data, saved processed files, model artifacts, metrics, reports, figures, predictions, and tests. This audit adds only this document and `results/project_status_summary.md`; no existing artifact was changed, no model was retrained, and no experiment was started.

## Executive conclusion

The repository implements event-level binary classification of whether an event's final CDM risk is at least `-6`, using only non-final CDMs with `time_to_tca >= 2` days as inputs. It has a full data-preparation pipeline, Random Forest and XGBoost baselines, a padded LSTM pipeline and several LSTM/MLP experiments, validation diagnostics, and leakage-focused tests. On the existing 2,385-event validation split, **unweighted XGBoost is best by Average Precision (AP = 0.7227)**. The saved ratio-weighted baseline has AP = 0.7089. Square-root weighted XGBoost has the strongest default-threshold F1 (0.6723); weighted LSTM has highest recall overall (0.7188) at the cost of 214 false positives. No final test evaluation is present.

The two-day rule is a minimum lead-time eligibility rule, not a guarantee that every event prediction is made exactly two days before TCA: sequences include all available non-final CDMs at or above the cutoff, and their latest eligible lead time varies. Historical `risk` is a powerful allowed input, making risk-only and feature-group ablations essential before claiming independent predictive value from orbital/covariance information. `test_data.csv` event IDs overlap the training file completely (2,167 events); it is not an independent event holdout. The raw CSV also overlaps both competition train and test IDs. Keep final testing on a genuinely separate, documented population and resolve the overlap before using a supplied test file.

## 1. Project structure and development history

### Repository map

| Path | Contents and role |
|---|---|
| `data/raw/` | Downloaded source archive(s); original archive retained. |
| `data/extracted/Collision Avoidance Challenge - Dataset/` | Extracted competition CSVs and raw 2015â€“2019 CSV/text documentation. |
| `data/processed/` | Event targets, fixed event split, raw non-final CDM sequences, approved feature list, missingness summary, fitted baseline and LSTM preprocessors. |
| `src/` | 13 Python files: package marker; `config.py`; `data_exploration.py`; `target_construction.py`; `preprocessing.py`; `data_splitting.py`; `prepare_data.py`; `train_random_forest.py`; `train_xgboost.py`; `lstm_data_pipeline.py`; `train_lstm.py`; `analyze_lstm.py`; `optimize_lstm.py`. |
| `tests/` | Seven `unittest` modules covering leakage/data contracts, RF, XGBoost, LSTM data pipeline, LSTM model/training, LSTM diagnostics, and LSTM optimization. |
| `models/` | 11 saved artifacts: RF pipeline; XGBoost pipeline, preprocessor, native JSON booster; baseline weighted/unweighted LSTM checkpoints; reduced, regularized, latest-CDM MLP, first+latest MLP, and full-sequence reproduction checkpoints. |
| `results/metrics/` | 56 CSV/JSON files at audit time, including model scores, threshold comparisons, confusion matrices, training histories, feature importances, diagnostics, and event sequence statistics. |
| `results/predictions/` | Nine validation prediction CSVs: RF, XGBoost, and seven LSTM/MLP variants. No final-test prediction file is present. |
| `results/figures/` | 34 PNGs covering EDA, model PR/ROC curves, training curves, thresholds, confusion matrices, feature importance, and sequence diagnostics. |
| `results/*.md` | Eight pre-existing reports: EDA, preprocessing, RF, XGBoost, LSTM data pipeline, LSTM baseline, LSTM diagnostics, LSTM optimization. |

There is no root README, dependency lock/requirements manifest, notebook tree, or repository-local VS Code interpreter setting in the inspected file inventory. No `AGENTS.md` was found. Dataset description is documented in the extracted `raw_data_2015-2019.txt`.

### Stage history from artifacts and reports

| Stage | Work evidenced | Main files/artifacts | Outcome |
|---|---|---|---|
| 1 â€” EDA | Inventory CSVs, dimensions, event lengths, missingness, selected plots and text report. | `src/data_exploration.py`; `results/data_exploration_report.md`; `results/metrics/event_count_summary.csv`, `event_sequence_lengths.csv`, `missing_values_summary.csv`; EDA figures. | Four CSVs described; EDA script reads all extracted CSVs. Some later Stage 2 report claims that raw/test CSVs were not loaded refer to modeling, not this EDA scan. |
| 2 â€” target/preprocessing | Final CDM selection, binary target, eligible non-final sequence, event split, imputation/encoding. | `src/target_construction.py`, `prepare_data.py`, `preprocessing.py`, `data_splitting.py`, `config.py`; eight processed artifacts; `preprocessing_report.md`. | 11,924 usable events split 9,539/2,385; stratified 257/64 positives. |
| 3 â€” Random Forest | Temporal event summaries, covariance determinant log transform, balanced RF and validation diagnostics. | `src/train_random_forest.py`, RF pipeline, prediction, metrics, importance CSV and figures/report. | Validation AP 0.6696. |
| 4 â€” XGBoost | Same engineered event table; three positive-weight settings. | `src/train_xgboost.py`, XGBoost pipeline/preprocessor/native booster, validation metrics, comparison and report. | Ratio-weighted saved baseline AP 0.7089; unweighted comparison AP 0.7227. |
| 5.1 â€” LSTM data pipeline | Training-only sequence preprocessing, scaling, one-hot encoding, padding and mask. | `src/lstm_data_pipeline.py`, `lstm_data_pipeline_report.md`. | `(9539,17,124)` / `(2385,17,124)` arrays. |
| 5.2 â€” baseline LSTM | Weighted and unweighted single-layer sequence classifiers. | `src/train_lstm.py`, two checkpoints, histories, metrics, predictions, figures/report. | AP 0.3175 unweighted; 0.3112 weighted. |
| 5.3 â€” diagnostics | Checkpoint/history/prediction analysis, errors, sequence summaries, gradients, scalar risk scores. | `src/analyze_lstm.py`, diagnostic CSVs/figures/report. | Validation-only descriptive analysis; no new training. |
| 5.4 â€” optimization/ablation | 32-hidden LSTM, regularized LSTM, latest MLP, first+latest MLP, full-sequence reproduction. | `src/optimize_lstm.py`, five checkpoints, comparisons, metrics, reports/figures. | Latest MLP AP 0.5361; regularized LSTM AP 0.3703; all remain below tree baselines. |
| Additional | Leakage suite, threshold sweeps, built-in importance, local LSTM gradient sensitivity, XGBoost imbalance comparison. | `tests/test_data_leakage.py`, test modules, metrics and reports. | 61 tests pass (see Part 11). |

The file counts above are the counts at audit time. Per-artifact names are captured in the repository inventory and cited by directory/prefix throughout this report; the key model, processed, metric, prediction, report, and figure artifacts are enumerated in their relevant sections.

## 2. Dataset audit and data modalities

### Actual CSVs and use

All four extracted CSVs have 103 columns, no exact duplicate rows, and no missing `event_id` values. Their dimensions and event counts agree with `results/metrics/event_count_summary.csv`; direct file inspection confirmed them.

| CSV | Rows Ã— columns | Unique events | `risk` present? | Development use verified from source |
|---|---:|---:|---|---|
| `kelvins_competition_data/train_data.csv` | 162,634 Ã— 103 | 13,154 | Yes | Used by EDA and Stage 2 target construction. Stage 3â€“5 use Stage 2 saved outputs. |
| `kelvins_competition_data/test_data.csv` | 24,484 Ã— 103 | 2,167 | Yes | EDA only; no model training/evaluation source path references it. |
| `kelvins_competition_data/test_data_private.csv` | 2,167 Ã— 103 | 2,167 | No | EDA only; no modeling references. Its one row per event cannot supply the same per-event final target protocol. |
| `raw_data/raw_data_2015-2019.csv` | 199,082 Ã— 103 | 15,321 | Yes | EDA only; no target/model source path references it. |

The included text says these are anonymized ESA Collision Avoidance Challenge CDMs, received over 2015â€“2019, with US Space Surveillance Network data supporting ESA operations. It describes competition data as associated with the ESA challenge; a Zenodo record/DOI or download provenance is **NOT VERIFIED** from repository metadata (no DOI/citation manifest found). The competition-test split is not actually independent by event ID: `train_data.csv` shares all 2,167 IDs with `test_data.csv`; train also shares 2,167 with private test. Raw data shares 10,978 IDs with train, 1,832 with competition test and 1,832 with private test. The matching ID counts are evidence of overlap, not proof of identical row content. This overlap makes raw and competition files unsuitable for naive event holdout without a deduplication/provenance study.

**Missing values and dtypes:** the training CSV contains 360,625 missing numeric cells; 98 columns are float64, four int64, and `c_object_type` is object. `mission_id` is stored integer but treated as nominal in the LSTM pipeline. Training top missing fields: `c_rcs_estimate` 52,841 (32.49%), all `c_*`/`t_*` covariance fields follow the counts in `results/metrics/missing_values_summary.csv`; exact per-column counts for every file are in that CSV. Test has 49,964 missing numeric cells, private test 8,246, raw 438,371. The CSV audit found no infinite numeric values. `risk`, `final_risk`, and `high_risk` are not source columns; `risk` is per-CDM and `final_risk`/`high_risk` are engineered labels.

### Meaning and use of dataset files

- `train_data.csv`: competition training events, used as the sole supervised source. `prepare_data.py` reads this exact configured path.
- `test_data.csv`: competition test-style sequences with `risk` present. EDA inspected it, but no model used it. Since its event IDs all occur in the train CSV, it is not event-independent.
- `test_data_private.csv`: one record per event and no `risk`; EDA only, no model use verified.
- `raw_data_2015-2019.csv`: broad raw collection, includes risk, EDA only according to code references. Its event IDs overlap competition splits, so it was held out of model development; its possible row overlap was not checked.

### CDM and sequence concept

A Conjunction Data Message is a record about a predicted close approach between an ESA target spacecraft and another object. Its attributes include encounter geometry, orbit/uncertainty information and a per-message self-reported risk. As tracking continues and uncertainty changes, multiple CDMs can describe the same event at successive lead times. The repository groups rows by `event_id` and orders them by descending `time_to_tca`, from earlier warnings to later warnings.

The dataset is one structured table of CDM parameters with several related categories, not multiple independent sensor modalities. Covariance, orbit state, geometry, object characteristics and environmental values are distinct parameter groups within CDM records. The unit meanings below come from the bundled text where specified; otherwise unit is **not stated in bundled documentation**. Missingness values refer to source training CSV unless stated. The LSTM and tree model use the listed raw input fields unless excluded by their target/identity role; Part 4 distinguishes raw fields from engineered representations.

### Verified 103-column modality inventory

The fields below are the 103 exact CSV columns (102 predictive CDM fields plus identity `event_id`). Training missingness counts per source column are in `results/metrics/missing_values_summary.csv`; â€œ0 reportedâ€ means zero nulls in the inspected training CSV. Group sums share columns only where meaning is cross-cutting; there is no extra field implied.

| Category | Actual columns and documented description | Units known from bundled text | Missingness / model use |
|---|---|---|---|
| Event, time and mission metadata | `event_id` unique event; `time_to_tca` CDM-to-TCA interval; `mission_id` affected mission identifier | days for `time_to_tca`; ID units N/A | `event_id` is grouping/key only and excluded from predictors. `time_to_tca` and `mission_id` are model inputs. Missingness per summary; no `event_id` nulls. |
| Risk / collision probability | `risk` self-computed log10 risk at CDM epoch; `max_risk_estimate` maximum collision probability after scaling combined covariance; `max_risk_scaling` scaling factor | `risk` base-10 log; other units/scaling definition not given | Included in models as historical non-final CDM inputs; `final_risk` is derived target, not a source field. |
| Conjunction geometry | `miss_distance`, `relative_speed`, `relative_position_r`, `relative_position_t`, `relative_position_n`, `relative_velocity_r`, `relative_velocity_t`, `relative_velocity_n`, `geocentric_latitude`, `azimuth`, `elevation`, `mahalanobis_distance` | metres for miss distance/relative position; m/s for relative speed/relative velocity; degrees for three angles. Mahalanobis distance dimensionless by conventional definition, exact source unit not stated. | Model inputs. Most have no or low missingness; exact counts in missingness CSV. |
| Orbit/trajectory and object properties | `t_j2k_sma`, `t_j2k_ecc`, `t_j2k_inc`, `c_j2k_sma`, `c_j2k_ecc`, `c_j2k_inc`, `t_h_apo`, `t_h_per`, `c_h_apo`, `c_h_per`, `t_span`, `c_span`, `t_rcs_estimate`, `c_rcs_estimate`, `t_cd_area_over_mass`, `c_cd_area_over_mass`, `t_cr_area_over_mass`, `c_cr_area_over_mass`, `t_sedr`, `c_sedr`, plus `c_object_type` (chaser object type) | Semi-major axis and apo/perigee fields km per text (apo/perigee are relative to Earth radius); inclination degrees; RCS mÂ²; area/mass mÂ²/kg; SEDR W/kg; span m; eccentricity dimensionless. No unit supplied for `c_object_type`. | Inputs. `c_rcs_estimate` has 52,841 missing training rows (32.49%), one of the most incomplete fields; `c_object_type` is the sole object dtype. |
| Orbit determination / observations | `t_time_lastob_start`, `t_time_lastob_end`, `t_recommended_od_span`, `t_actual_od_span`, `t_obs_available`, `t_obs_used`, `t_residuals_accepted`, `t_weighted_rms`; corresponding `c_time_lastob_start`, `c_time_lastob_end`, `c_recommended_od_span`, `c_actual_od_span`, `c_obs_available`, `c_obs_used`, `c_residuals_accepted`, `c_weighted_rms` | OD spans and observation offsets in days where stated; counts are counts; weighted RMS unit not stated here; residuals are orbit determination residuals, precise unit not stated | Inputs. Many c/t covariance-related fields are missing together in subsets; exact column counts are in EDA output. |
| Covariance and uncertainty | `t_sigma_r`, `t_sigma_t`, `t_sigma_n`, `t_sigma_rdot`, `t_sigma_tdot`, `t_sigma_ndot`; corresponding `c_sigma_r`, `c_sigma_t`, `c_sigma_n`, `c_sigma_rdot`, `c_sigma_tdot`, `c_sigma_ndot`; `t_position_covariance_det`, `c_position_covariance_det`; correlation terms `t_ct_r`, `t_cn_r`, `t_cn_t`, `t_crdot_r`, `t_crdot_t`, `t_crdot_n`, `t_ctdot_r`, `t_ctdot_t`, `t_ctdot_n`, `t_ctdot_rdot`, `t_cndot_r`, `t_cndot_t`, `t_cndot_n`, `t_cndot_rdot`, `t_cndot_tdot`; corresponding `c_ct_r`, `c_cn_r`, `c_cn_t`, `c_crdot_r`, `c_crdot_t`, `c_crdot_n`, `c_ctdot_r`, `c_ctdot_t`, `c_ctdot_n`, `c_ctdot_rdot`, `c_cndot_r`, `c_cndot_t`, `c_cndot_n`, `c_cndot_rdot`, `c_cndot_tdot` | Position sigma m; velocity sigma m/s; correlation terms dimensionless; determinant described as covariance determinant/~volume, compound units not stated | Inputs. Missingness is structured and documented in missing summary. The two determinant values can be ~`6.73e46`, and are log10 transformed before tree temporal summaries and LSTM preprocessing. |
| Space-weather measurements | `F10`, `F3M`, `SSN`, `AP` | F10/F3M: 10.7 cm flux, `10^-22 W/(mÂ² Hz)`; SSN Wolf sunspot number; AP daily planetary geomagnetic amplitude index | Model inputs. Each has 6,822 missing rows in training. |

**Column count check:** these categories span all 103 source fields: one identity field (`event_id`) and 102 feature fields, including 100 numeric fields plus `mission_id` and `c_object_type` treated as nominal categorical by the sequence pipeline. There is no separate sensor stream. Some abbreviations are expanded in the source text rather than their exact individual coefficient units; such units remain unspecified.

## 3. Research problem and target construction

The model predicts an event-level binary label from the available pre-TCA warning history. `event_id` groups CDMs for one close-approach event; it is not an input feature. `time_to_tca` is the remaining time in days when a CDM was created. Source row `risk` is the per-CDM self-computed base-10 log risk. In `target_construction.py`, each eventâ€™s final CDM is the row with minimum finite `time_to_tca`; its `risk` becomes `final_risk`. Ties use first source row; the saved preprocessing report records zero tied events.

`high_risk = 1` if `final_risk >= -6`, otherwise `0`. The `-6` threshold follows the repositoryâ€™s explicit config and experiment reports; it is **not** derived by an independent risk calibration or safety standard in code, and its scientific/operational justification is **NOT VERIFIED** beyond the bundled dataset/project documentation. Positive therefore means final log-risk at least `-6`; negative means below `-6`.

The code-level methodology checks out: `build_eligible_sequences` requires finite `time_to_tca >= 2.0`, excludes the actual minimum-TCA row using its source index, sorts earliest-to-latest, and retains historical `risk`. The target is produced from the actual final row independently before sequence selection. `event_id`, `final_risk`, and `high_risk` are explicitly forbidden in feature columns. Historical risk is available from earlier CDMs; final target risk is from the withheld outcome CDM. These are distinct values/roles, though historical risk is strongly associated with the label (latest historical risk alone AP 0.4166 on validation).

This implements a **minimum two-day lead-time eligibility constraint**, but not necessarily a fixed forecast exactly two days before TCA. Each event may use multiple non-final CDMs at `time_to_tca >= 2`; the latest included CDM can be much farther from TCA if later CDMs are absent. The actual final CDM is withheld even if it lies at least two days before TCA. A deployment-style fixed â€œas-ofâ€ prediction protocol would need to define a single common cutoff and available message sequence. Target leakage via final risk is not found; residual scientific risks include historical `risk` being mathematically derived from related CDM parameters and the unexplained choice of threshold `-6`.

## 4. Preprocessing and feature engineering

1. `prepare_data.py` loads only the configured training CSV, constructs one target per identified event and defines raw candidate inputs by dropping `event_id`, `final_risk`, and `high_risk` (the latter two are engineered names and absent from raw CSV).
2. It selects valid final targets and events with at least one eligible **non-final** CDM; events without an eligible input or target are dropped. `event_targets.csv` retains one target row per source event, including events later excluded from supervised training.
3. Eligible sequences require finite `time_to_tca >= 2`; final row index removed; order descending `time_to_tca` (earliest warning first). Row-level historical `risk` remains.
4. A random 80/20 event split uses seed 42 and stratifies when possible. The actual saved split is stratified. Event-level grouping prevents CDMs from one event crossing the two partitions.
5. The baseline preprocessor (`preprocessing.py`) infers numeric columns by pandas dtype, uses median numeric imputation and constant missing-category imputation plus one-hot encoding (`handle_unknown='ignore'`). RF/XGBoost fit it on engineered training-event rows only; RF uses most-frequent categorical imputation, while XGBoost uses constant category, as its report/source documents.
6. Tree event features (`train_random_forest.py`, reused by XGBoost) aggregate every numeric CDM field into earliest/latest/mean/sample standard deviation/min/max/latest-minus-earliest delta/linear slope per elapsed day. A slope needs at least two valid observations. It also adds eligible CDM count, sequence duration, earliest and latest `time_to_tca`. Categorical `c_object_type` uses earliest/latest/mode; for categorical ties the first mode is selected. There are 815 engineered event columns before encoding and 827 transformed RF columns.
7. Positive `t_position_covariance_det` and `c_position_covariance_det` values are transformed with `log10`; non-positive values become missing then are imputed. This keeps their huge magnitudes (~`6.73e46`) manageable and avoids float range problems. Tree preprocessing has no scaling.
8. The LSTM sequence pipeline categorizes `mission_id` as nominal despite integer dtype and `c_object_type` as categorical; other 100 CDM columns are numeric. Non-finite values become missing; determinant fields get log10; numeric missing values use training-only median then RobustScaler; categorical values use a missing sentinel then dense one-hot encoding with unseen validation levels ignored. The fitted sequence preprocessor is saved inside checkpoints (and a data preprocessor artifact exists).
9. Each event sequence is right/post-padded to the training maximum length 17; no truncation. An explicit Boolean prefix mask identifies actual CDMs. Arrays are float32 `(9539,17,124)` and `(2385,17,124)`. LSTMs use `pack_padded_sequence`, so suffix padding is excluded. Sequences longer than training-derived 17 raise an error.

Baseline and sequence preprocessors are fitted on training data only by implementation; tests verify this contract, including saved median statistics. The saved *original* Stage 2 `preprocessor.joblib` has no scaling; the LSTM pipeline has RobustScaler. Both facts are sometimes compressed in stage summaries, so the distinction matters.

## 5. Data split and imbalance

| Partition | Events | Negative | Positive | Positive share |
|---|---:|---:|---:|---:|
| Train | 9,539 | 9,282 | 257 | 2.694% |
| Validation | 2,385 | 2,321 | 64 | 2.683% |
| Total retained | 11,924 | 11,603 | 321 | 2.692% |

Split: 80/20, stratified on `high_risk`, random state 42; no event IDs overlap. Splitting by event is essential because multiple CDM rows for an event share outcome and highly related measurements. The random split is a useful internal benchmark but may overstate future performance if events are temporally/mission/population-correlated. No chronological split, mission holdout, temporal correlation analysis, or repeated-seed split stability is present. Do not change the saved split in this audit.

## 6. Model audit

### A. Random Forest

Input: one 827-column encoded event vector, from sequence summaries described above. Algorithm: scikit-learn `RandomForestClassifier`, 300 trees, seed 42, `class_weight='balanced'`, parallel jobs. Training uses the 9,539 event rows. Saved as `models/random_forest_pipeline.joblib` with fitted preprocessor/classifier/schema. Validation metrics and predictions are stored in `results/metrics/random_forest_metrics.json`, related CSVs, and `results/predictions/random_forest_validation_predictions.csv`. Threshold 0.5 gives high precision but misses 43/64 positives. Class weighting is balanced internally; no resampling.

### B. XGBoost

Input/feature engineering same as RF. `XGBClassifier`: 300 estimators, learning rate 0.05, max depth 5, row/column subsample 0.8, histogram trees, binary logistic output, `eval_metric='aucpr'`, seed 42. `scale_pos_weight` alternatives are 1.0, square-root ratio 6.0097, and full negative/positive ratio 36.1167. The comparison is validation-only:

| Variant | AP | Precision | Recall | F1 | ROC-AUC | Threshold |
|---|---:|---:|---:|---:|---:|---:|
| Unweighted (`1.0`) | 0.7227 | 0.7600 | 0.5938 | 0.6667 | 0.9659 | 0.50 |
| Square-root weighted (`6.0097`) | 0.6962 | 0.7273 | 0.6250 | 0.6723 | 0.9672 | 0.50 |
| Fully weighted (`36.1167`), saved primary | 0.7089 | 0.6452 | 0.6250 | 0.6349 | 0.9638 | 0.50 |

The unweighted variant has the highest AP and F1 among these, square-root variant highest ROC-AUC; ratio-weighted baseline is the saved primary and is used in cross-model comparison. Artifacts include pipeline/preprocessor joblib and native `models/xgboost_model.json`, plus validation metrics/predictions/importances. These are alternative class-weight settings, not independent seeds.

### C. Baseline LSTM

The LSTM was selected to model ordered CDMs per event; that is the stated design rationale, not proof that recurrent learning is optimal. Input tensors have 124 transformed features per timestep, 17 padded steps, Boolean mask; a single 64-hidden-unit, one-layer LSTM feeds dropout 0.2 and a linear logit. Packed sequences handle valid lengths. Training uses Adam, learning rate 0.001, batch 64, max 100 epochs, patience 12, seed 42, BCE-with-logits; weighted run uses train-only positive weight 36.1167. Validation AP drives early stopping/checkpoint choice; validation is not used for gradient updates. Saved checkpoints: `lstm_unweighted.pt`, `lstm_weighted.pt` and histories/metrics/predictions.

### D. LSTM diagnostics

`analyze_lstm.py` reports train/validation loss, validation AP by epoch, threshold comparisons, probability distributions, validation false positives/negatives, sequence lengths/gaps, missingness by class, historical risk summaries and latest eligible CDM risk. It compares scalar historical-risk summaries and computes local input-gradient sensitivity for checkpoint features. Histories do not store epoch ROC-AUC or gradient/clipping telemetry; these cannot be reconstructed without retraining and are **NOT VERIFIED**. Diagnostics are descriptive on the same validation data and do not establish causal explanations.

At baseline, train loss falls while validation loss rises later (especially weighted); both selected epoch 10. This is consistent with overfitting under this run. High-risk validation events have mean sequence length 5.25 (median 3.5) vs 9.19 (median 10) for non-high-risk. Shorter sequences show association, but reverse sequence-length AP is only 0.0498. Latest historical risk alone AP 0.4166, ROC-AUC 0.9393; minimum historical risk AP 0.4652, ROC-AUC 0.9109. These are validation single-variable diagnostics, not evidence of what internal LSTM representations cause.

### E. Optimization and ablation experiments

| Experiment | Setup / question | AP | 0.5 F1 | Interpretation limits |
|---|---|---:|---:|---|
| Reduced LSTM | One layer, 32 hidden: does less capacity help? | 0.3051 | 0.0563 | Did not improve over baseline 0.3175. |
| Regularized LSTM | 64 hidden, dropout 0.5, AdamW, weight decay 0.01 | 0.3703 | 0.1975 | AP improved over baseline, but recall remains low. |
| Latest-CDM MLP | 124â†’64â†’ReLU/dropoutâ†’logit on latest valid eligible CDM | 0.5361 | 0.1667 | Higher AP than recurrent runs; varies architecture and input representation. |
| First+latest MLP | 248 input values from first and latest eligible CDM | 0.5185 | 0.1690 | Did not improve AP over latest-only in this single run. |
| Full-sequence reproduction | Reproduces baseline LSTM predictions | 0.3175 | 0.1892 | Saved probabilities match baseline exactly; validates reproduction, not new evidence. |

All reuse the same split and seed 42, with validation AP used for checkpoint selection. Repeated comparisons create validation model-selection optimism. Latest-CDMâ€™s better AP suggests useful recent signal in this split; it does not prove sequence modeling is unnecessary or that the representation alone caused the gap. There is no explicit removal-of-history-risk experiment among these five.

## 7. Complete performance comparison (validation only)

All variants below use the same 2,385 validation events (64 positives) and threshold 0.5; AP is Average Precision / PR-AUC. None is a final test result.

| Model / variant | AP | Precision | Recall | F1 | Threshold | TP | FP | TN | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.6696 | 0.8750 | 0.3281 | 0.4773 | 0.50 | 21 | 3 | 2,318 | 43 |
| XGBoost ratio-weighted | 0.7089 | 0.6452 | 0.6250 | 0.6349 | 0.50 | 40 | 22 | 2,299 | 24 |
| XGBoost unweighted | **0.7227** | 0.7600 | 0.5938 | 0.6667 | 0.50 | 38 | 12 | 2,309 | 26 |
| XGBoost square-root weighted | 0.6962 | 0.7273 | 0.6250 | **0.6723** | 0.50 | 40 | 15 | 2,306 | 24 |
| Baseline LSTM unweighted | 0.3175 | 0.7000 | 0.1094 | 0.1892 | 0.50 | 7 | 3 | 2,318 | 57 |
| Baseline LSTM weighted | 0.3112 | 0.1769 | **0.7188** | 0.2840 | 0.50 | 46 | 214 | 2,107 | 18 |
| Reduced LSTM (32) | 0.3051 | 0.2857 | 0.0313 | 0.0563 | 0.50 | 2 | 5 | 2,316 | 62 |
| Regularized LSTM | 0.3703 | 0.4706 | 0.1250 | 0.1975 | 0.50 | 8 | 9 | 2,312 | 56 |
| Latest-CDM MLP | 0.5361 | 0.7500 | 0.0938 | 0.1667 | 0.50 | 6 | 2 | 2,319 | 58 |
| First+latest MLP | 0.5185 | **0.8571** | 0.0938 | 0.1690 | 0.50 | 6 | 1 | 2,320 | 58 |
| Full-sequence reproduction | 0.3175 | 0.7000 | 0.1094 | 0.1892 | 0.50 | 7 | 3 | 2,318 | 57 |

Across all model/weight variants, unweighted XGBoost has best AP; square-root XGBoost has best F1; weighted LSTM has best recall; RF has highest precision in the RF/XGBoost comparison, while first+latest MLP has highest point precision among listed variants based on only seven predicted positives. AP is useful because 97.3% of validation events are negative: precision-recall ranking exposes minority-class retrieval and is more informative than accuracy or ROC-AUC alone. Validation threshold sweeps show trade-offs. For the saved ratio-weighted XGBoost: threshold 0.1 gives recall .7812, precision .4630, 58 FP; 0.3 gives F1 .6475 (45 TP/30 FP); 0.5 gives precision .6452, recall .6250 (40 TP/22 FP). Thresholds were compared on validation; choosing one from these results compounds validation tuning.

Threshold-0.5 confusion counts for RF and saved weighted XGBoost/LSTM are in `results/metrics/*_confusion_matrix.csv`; complete model metric JSON and cross-variant CSVs are under `results/metrics/`. No final-test scores, calibration evaluation or confidence intervals are present.

## 8. Feature importance and interpretability

RF uses built-in mean decrease in impurity. Its top features are historical `risk` summaries (latest .0580, mean .0410, min .0394, max .0345), followed by `max_risk_scaling` / `max_risk_estimate` summaries. XGBoost uses built-in gain/weight/cover; top gain includes `risk__latest` 488.87, `t_crdot_t__mean` 416.50, `risk__mean` 362.11, `c_sedr__latest` 232.74, and covariance/correlation, observations, geometry, and object parameters. Historical risk is highly important, but there is not a grouped importance analysis sufficient to quantify â€œdominanceâ€ across feature families. Some orbital/covariance variables occur among XGBoost leaders; absence from top ranks does not demonstrate irrelevance. The saved reports contain full feature ranking CSVs.

SHAP is explicitly not reported as performed (no SHAP artifacts; XGBoost report records status). Permutation importance is not present. LSTM diagnostics include local input-gradient sensitivity, not global feature importance. The five optimization comparisons are input/architecture experiments, but not controlled raw feature-family ablations. Useful future interpretability includes held-out grouped permutation importance, SHAP with dependence/correlation caveats, and predeclared historical-risk/orbital/covariance/geometry group ablations; never treat importance as causal evidence.

## 9. Leakage and scientific-validity audit

| Check | Status | Evidence / qualification |
|---|---|---|
| Final CDMs excluded | PASS | Stage 2 removes exact minimum finite-TCA row; saved-data tests independently compare source indices. |
| Final risk excluded from features | PASS | Target construction stores final risk separately; feature schema and tests forbid it. |
| Event ID excluded from features | PASS | Explicit feature contract and tests; IDs retained as keys only. |
| Minimum 2-day input eligibility | PASS | Config and sequence validation enforce finite TCA â‰¥ 2; verified saved sequences. |
| Historical risk permitted from eligible non-final rows | PASS | Feature schema includes `risk`; tests compare sequence values to source rows. Scientifically it is a strong, related predictor. |
| Train/validation event isolation | PASS | Event-level split; saved IDs disjoint; tests verify. |
| Validation labels not used in gradient updates | PASS | Training code uses train loader for optimization; validation for loss/AP, early stopping and checkpoint selection. This is normal model selection, but causes selection optimism. |
| Preprocessing fit on train only | PASS | Source code plus tests and saved-median check. LSTM encoders/scaler also train-only. |
| Supplied competition test use | PASS for non-use | Model source paths do not load test CSV; EDA does. This is source-code evidence, not full process telemetry. |
| Raw CSV use | PASS for non-use in modeling | Only EDA scans all CSVs; Stage 2 config/model artifacts point to competition train data. |
| Target/temporal leakage from final CDM | PASS with caveat | Final row excluded. The cutoff is variable sequence availability with a minimum lead time, not fixed as-of forecasting. |
| Temporal leakage from random split | WARNING | Random event split has no chronology or mission grouping; future-like correlations may cross partitions. No temporal independence check. |
| Validation overfitting/model selection | WARNING | Multiple variants and epochs/checkpoints selected by same validation AP; optimization report acknowledges optimism. |
| Competition `test_data.csv` independent holdout | FAIL | All 2,167 test event IDs appear in train CSV. Do not treat as event-independent test. |
| Raw/competition event overlap | WARNING | ID overlap counts above; raw CSV row-level deduplication and exact provenance not assessed. |
| Feature availability at operational prediction time | WARNING | CDM fields are treated as available at each record time based on semantics; operational logging/latency audit is not available. Fixed as-of data contract is not defined. |
| Risk feature leakage by mathematical construction | WARNING | Historical risk is allowed and is not final target risk, but is computed from related CDM quantities and has strong validation discrimination; ablation is needed for contribution claims. |
| Class balance / enriched sampling | NOT VERIFIED | Training/validation prevalence is 2.69%, but project does not establish whether original competition data represents operational population or any sampling/enrichment process. |
| Threshold `-6` scientific justification | NOT VERIFIED | Implemented consistently, rationale beyond project/dataset choice not established. |

## 10. Experimental findings and interpretations

**Demonstrated on this validation split:** tree ensembles outperform baseline LSTM by AP; saved unweighted XGBoost AP 0.7227 and ratio-weighted 0.7089 versus LSTM 0.3175/0.3112. The weighted LSTM increases recall from 0.1094 to 0.7188 at threshold 0.5 but generates 214 false positives and AP is slightly lower. Regularization improves LSTM AP from 0.3175 to 0.3703. Latest-CDM MLP AP is 0.5361; adding first CDM reduces AP to 0.5185; full-sequence reproduction matches original prediction values. Positive events have shorter observed sequences on this split, and historical risk summaries rank labels strongly. Baseline validation losses show later deterioration relative to training loss.

**Plausible interpretation:** tree models may suit a small positive sample and strong engineered tabular signals. Weighted BCE shifts the score/decision boundary toward positive predictions. The latest eligible CDM may carry enough information that the tested small MLP ranks better than an LSTM in this setup. First+latest input may add noisy/redundant values. These are plausible explanations, not isolated causal results.

**Not established:** sequence data are inherently unhelpful; tree models will generalize better to future years; any individual feature causes risk; orbit/covariance features add value independently of historical risk; regularization will reproduce gains across seeds; or a reported validation threshold is operationally optimal.

## 11. Testing and reproducibility

Seven test files contain 61 test methods. They cover target/final-row/cutoff/feature leakage; split disjointness; preprocessing fit boundaries; RF feature aggregation and predictions; XGBoost artifacts, alignment and deterministic toy fitting; LSTM sequence preparation, masks, padding, checkpoint loading, metrics and seeded toy training; optimization MLP/LSTM contracts; and diagnostic calculations. Leakage checks exist in `test_data_leakage.py`, RF/XGBoost and sequence tests. **Result of audit execution: 61 passed, 0 failed**, using `C:\Users\sathv\AppData\Local\Programs\Python\Python310\python.exe -m unittest discover -s tests -v`. Tests include small synthetic in-memory training operations; no project checkpoints or reports were overwritten.

Saved LSTM checkpoints load successfully in tests. Existing test suite does not run inference across every checkpoint and compare it numerically with every saved prediction (optimization reproduction test does compare full-sequence reproduction); so universal checkpoint-to-prediction reproducibility is **NOT VERIFIED**. Random seed 42 is used throughout main stages; RF and XGBoost have fixed seeds; LSTM seeds Python/NumPy/PyTorch; no multi-seed robustness study. Artifacts record pandas 2.3.3, scikit-learn 1.7.2, PyTorch 2.14.1+cpu, XGBoost 3.2.0, CPU. Main artifact report identifies Python 3.10.4. The workspace `.venv` itself failed to import pandas; a separate Python 3.10 environment matching the artifact report was used for tests. No `.vscode/settings.json` or equivalent project interpreter selection was found, so a VS Code-vs-terminal interpreter difference is **NOT VERIFIED**. The current PowerShell default is Python 3.11.9; local `.venv` is Python 3.10.4 but lacks needed packages. There is no dependency lock/requirements file in the inspected repository.

## 12. Current project status

| Component | Status | Evidence | Remaining work |
|---|---|---|---|
| Data acquisition/provenance | Partial | Extracted competition/raw data and included dataset text. | Add authoritative Zenodo/competition citation and hash/version manifest; examine ID overlap. |
| EDA | Complete for initial audit | EDA report, metrics, figures. | Temporal/schema overlap investigation if needed. |
| Target construction | Implemented; rationale partial | Source/tests; 11,924 retained targets. | Justify threshold scientifically; define fixed deployment horizon. |
| Preprocessing | Complete for current experiments | Saved preprocessor, code, reports/tests. | Document inference-time handling for sequences >17. |
| Feature engineering | Complete for tree summaries | 815 event columns / 827 encoded; source/tests. | Group ablations and operational feature availability evidence. |
| Random Forest | Complete baseline | Saved pipeline, metrics, predictions. | Repeated-seed/temporal robustness. |
| XGBoost | Complete baseline/weight comparison | Saved pipeline, booster, metrics/importances. | Confirm primary weight setting; independent robustness. |
| LSTM pipeline | Complete | Saved sequence artifacts and tests. | Define inference policy for longer sequences. |
| Baseline LSTM | Complete | Two checkpoints/results. | Multi-seed comparison if sequence modeling remains a contribution. |
| LSTM diagnostics | Complete exploratory analysis | Report/CSVs/figures. | Confidence intervals and independent evaluation. |
| LSTM optimization | Complete exploratory set | Five checkpoints/comparison/report. | Avoid selecting further on same validation without nested protocol. |
| Interpretability | Partial | Built-in RF/XGB importance; local LSTM gradient sensitivity. | SHAP/permutation/group ablation if scientifically justified. |
| Robustness analysis | Pending | One fixed seed/random event split. | Multi-seed and temporal/grouped validation. |
| Final test evaluation | Pending; supplied test event split compromised | No test metrics; event overlap audit. | Obtain/define independent event- and preferably time-held-out cohort. |
| Research paper preparation | Pending | Stage reports exist, no full paper artifact. | Reconcile claims, protocol, limitations and citations. |

## 13. Recommended next steps (not started)

1. **Resolve evaluation provenance and holdout first (essential).** Establish a genuinely independent event/time-held-out evaluation population; audit row and event overlap across competition/raw files and document what data may legally/operationally be treated as final test. The supplied test IDs overlap train.
2. **Freeze the target and prediction-time contract (essential).** Cite/justify `-6`, define a fixed as-of lead time and which CDMs/features exist then. Current rule only guarantees eligible inputs at least two days from TCA.
3. **Run repeated-seed robustness on a development protocol (essential for a credible model comparison).** Report distribution/uncertainty of AP, F1, precision, recall and threshold behavior; do not repeatedly adapt choices using final test.
4. **Use controlled feature-group ablations (essential for scientific contribution).** Compare historical-risk-only, no-risk, orbit/geometry-only, covariance-only and full groups; predefine grouping and use same split/protocol. This tests whether the model learns more than CDM risk already encodes.
5. **Statistical comparison and uncertainty (important).** Add paired bootstrap intervals or appropriate paired comparison on independent held-out events, especially because only 64 validation positives exist.
6. **Threshold selection and calibration (important if making operational claims).** Select threshold from development data based on documented missed-event/false-alarm costs; assess calibration on independent data. Current threshold sweeps are exploratory.
7. **Interpretability (optional unless central thesis claim).** Prefer grouped permutation/SHAP summaries with correlated-feature caveats after protocol freeze; interpret as predictive associations.
8. **Paper/viva preparation (essential before final submission).** State current results as validation-only, disclose overlap and model-selection limits, include source provenance and uncertainty.

No listed experiment or recommendation was started during this audit.

## 14. Audit evidence and artifact index

Primary implementation: `src/config.py`, `target_construction.py`, `prepare_data.py`, `preprocessing.py`, `data_splitting.py`, `train_random_forest.py`, `train_xgboost.py`, `lstm_data_pipeline.py`, `train_lstm.py`, `analyze_lstm.py`, `optimize_lstm.py`, `data_exploration.py`. Core reports: `results/data_exploration_report.md`, `preprocessing_report.md`, `random_forest_report.md`, `xgboost_report.md`, `lstm_data_pipeline_report.md`, `lstm_report.md`, `lstm_diagnostics_report.md`, `lstm_optimization_report.md`. Processed data: `data/processed/event_targets.csv`, `train_events.csv`, `validation_events.csv`, `train_sequences.pkl`, `validation_sequences.pkl`, `feature_columns.json`, `eligible_missing_values.csv`, `preprocessor.joblib`. Models: `models/`. Metrics: `results/metrics/` (model JSON/CSV, feature importance, threshold tables, training histories, diagnostic summaries). Predictions: `results/predictions/`. Plots: `results/figures/`. Tests: seven modules in `tests/`.

**Important warnings:** no final test evaluation; competition test event IDs overlap training; raw event overlap; repeated validation checkpoint/experiment selection; historical risk is strongly predictive and needs ablation; fixed operational prediction horizon and threshold rationale are not established. These are audit findings, not corrections.

