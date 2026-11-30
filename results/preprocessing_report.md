# Stage 2: Target Construction and Data Preparation

## Dataset and event accounting
- Source: `data/extracted/Collision Avoidance Challenge - Dataset/kelvins_competition_data/train_data.csv`.
- Only the specified competition training CSV was used. `test_data.csv`, `test_data_private.csv`, and `raw_data_2015-2019.csv` were not loaded.
- Original events with a non-missing `event_id`: **13,154**.
- Rows with missing `event_id` (not groupable as events): **0**.
- Events with at least one CDM at `time_to_tca >= 2.0`: **11,942**.
- Events missing eligible warnings: **1,212**.
- Events whose actual final CDM itself meets the two-day cutoff and is withheld from inputs: **3,050**.
- Events with no eligible non-final CDM input after withholding the final CDM: **1,230**.
- Events missing a valid final risk: **0**.
- Events with tied minimum valid `time_to_tca` CDMs: **0**.
- Events retained for supervised training (eligible sequence and valid target): **11,924**.
- Unique events excluded from supervised data: **1,230**. An event is excluded if it has no eligible non-final input CDM or lacks a valid final target; reason counts may overlap.
- `event_targets.csv` contains one row per identifiable source event (13,154 rows); missing target values remain missing.

The final CDM was selected independently for each event using the smallest finite `time_to_tca`; its `risk` became `final_risk`. When a tie occurs, the first tied record in source order is selected and ties are reported above. The binary target is `1` when `final_risk >= -6` and `0` otherwise.

## Historical CDM risk feature
The row-level `risk` column is included as an input feature because the dataset documentation defines it as risk computed at that individual CDM's epoch. Earlier eligible CDMs therefore provide historical risk information available before the event outcome is finalized. In contrast, `final_risk` is taken from the event's actual final CDM and is the event-level outcome; that final CDM is excluded entirely from the input sequence, even if its `time_to_tca` happens to be at least two days. This prevents its risk from appearing as an input while retaining only non-final CDMs at or above the two-day cutoff.

## Target distributions
- High-risk labels among retained events: 0: 11,603, 1: 321.
- `final_risk` summary among retained events: count=11,924, missing=0, min=-30.000000, max=-1.684660, mean=-23.208975, median=-30.000000.

## Missing values after the eligibility filter
The table summarizes eligible non-final CDMs belonging to events retained for supervised training, before imputation. Missingness is descriptive only; imputer statistics were fitted on training split sequences only.

| feature | missing_count | missing_percentage |
| --- | --- | --- |
| c_rcs_estimate | 35432 | 32.54 |
| c_crdot_r | 5696 | 5.23 |
| c_cndot_n | 5696 | 5.23 |
| c_cndot_rdot | 5696 | 5.23 |
| c_cndot_tdot | 5696 | 5.23 |
| c_sigma_rdot | 5696 | 5.23 |
| c_sigma_ndot | 5696 | 5.23 |
| c_sigma_tdot | 5696 | 5.23 |
| c_cndot_t | 5696 | 5.23 |
| c_cndot_r | 5696 | 5.23 |
| c_crdot_t | 5696 | 5.23 |
| c_crdot_n | 5696 | 5.23 |
| c_ctdot_r | 5696 | 5.23 |
| c_ctdot_t | 5696 | 5.23 |
| c_ctdot_n | 5696 | 5.23 |
| c_ctdot_rdot | 5696 | 5.23 |
| t_crdot_r | 5685 | 5.22 |
| t_crdot_t | 5685 | 5.22 |
| t_sigma_ndot | 5685 | 5.22 |
| t_sigma_tdot | 5685 | 5.22 |

The complete per-feature counts and percentages, including zero-missing features, are in `data/processed/eligible_missing_values.csv`.

## Event-level train/validation split
- Split fraction: 80% training / 20% validation; random state: 42.
- Stratification by `high_risk`: used.
- Event-level counts and classes:

| split | events | non_high_risk | high_risk |
| --- | --- | --- | --- |
| Training | 9539 | 9282 | 257 |
| Validation | 2385 | 2321 | 64 |

No `event_id` occurs in both splits. The supplied test CSV was not used.

## Preprocessing
- Numeric features: median imputation fitted on eligible training-split CDMs.
- Categorical features: explicit missing-category imputation followed by one-hot encoding with unknown categories ignored.
- Feature names are available via the fitted transformer's `get_feature_names_out()` method.
- No scaling or normalization was applied. The fitted transformer is saved as `data/processed/preprocessor.joblib` for reuse; validation data was not used to fit it.

## Leakage checks and assumptions
- All retained input rows satisfy `time_to_tca >= 2.0`.
- Sequence order is descending `time_to_tca` (earliest warning to latest eligible non-final warning). The actual final CDM is withheld even when its `time_to_tca` is at least two days.
- Row-level `risk` from eligible non-final CDMs is an approved historical input. `event_id`, `final_risk`, and `high_risk` are not model input features.
- `time_to_tca` remains an input feature because it is known for each eligible CDM.
- Rows with missing `event_id` cannot be assigned an event target; they are counted separately and not grouped. Non-finite `time_to_tca` values cannot establish a final CDM or pass the input cutoff. Non-finite final risks are treated as missing targets, not assigned a class.
- No predictive model, scaling, or feature selection was performed.

## Approved model input feature columns
- `time_to_tca`
- `mission_id`
- `risk`
- `max_risk_estimate`
- `max_risk_scaling`
- `miss_distance`
- `relative_speed`
- `relative_position_r`
- `relative_position_t`
- `relative_position_n`
- `relative_velocity_r`
- `relative_velocity_t`
- `relative_velocity_n`
- `t_time_lastob_start`
- `t_time_lastob_end`
- `t_recommended_od_span`
- `t_actual_od_span`
- `t_obs_available`
- `t_obs_used`
- `t_residuals_accepted`
- `t_weighted_rms`
- `t_rcs_estimate`
- `t_cd_area_over_mass`
- `t_cr_area_over_mass`
- `t_sedr`
- `t_j2k_sma`
- `t_j2k_ecc`
- `t_j2k_inc`
- `t_ct_r`
- `t_cn_r`
- `t_cn_t`
- `t_crdot_r`
- `t_crdot_t`
- `t_crdot_n`
- `t_ctdot_r`
- `t_ctdot_t`
- `t_ctdot_n`
- `t_ctdot_rdot`
- `t_cndot_r`
- `t_cndot_t`
- `t_cndot_n`
- `t_cndot_rdot`
- `t_cndot_tdot`
- `c_object_type`
- `c_time_lastob_start`
- `c_time_lastob_end`
- `c_recommended_od_span`
- `c_actual_od_span`
- `c_obs_available`
- `c_obs_used`
- `c_residuals_accepted`
- `c_weighted_rms`
- `c_rcs_estimate`
- `c_cd_area_over_mass`
- `c_cr_area_over_mass`
- `c_sedr`
- `c_j2k_sma`
- `c_j2k_ecc`
- `c_j2k_inc`
- `c_ct_r`
- `c_cn_r`
- `c_cn_t`
- `c_crdot_r`
- `c_crdot_t`
- `c_crdot_n`
- `c_ctdot_r`
- `c_ctdot_t`
- `c_ctdot_n`
- `c_ctdot_rdot`
- `c_cndot_r`
- `c_cndot_t`
- `c_cndot_n`
- `c_cndot_rdot`
- `c_cndot_tdot`
- `t_span`
- `c_span`
- `t_h_apo`
- `t_h_per`
- `c_h_apo`
- `c_h_per`
- `geocentric_latitude`
- `azimuth`
- `elevation`
- `mahalanobis_distance`
- `t_position_covariance_det`
- `c_position_covariance_det`
- `t_sigma_r`
- `c_sigma_r`
- `t_sigma_t`
- `c_sigma_t`
- `t_sigma_n`
- `c_sigma_n`
- `t_sigma_rdot`
- `c_sigma_rdot`
- `t_sigma_tdot`
- `c_sigma_tdot`
- `t_sigma_ndot`
- `c_sigma_ndot`
- `F10`
- `F3M`
- `SSN`
- `AP`

## Processed files
- `data/processed/event_targets.csv`
- `data/processed/train_events.csv`
- `data/processed/validation_events.csv`
- `data/processed/train_sequences.pkl`
- `data/processed/validation_sequences.pkl`
- `data/processed/feature_columns.json`
- `data/processed/eligible_missing_values.csv`
- `data/processed/preprocessor.joblib`
