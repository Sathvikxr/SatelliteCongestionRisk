# Project Status Summary

**Audit date:** 5 November 2026

## Problem

Predict whether a conjunction event’s final CDM `risk` is at least `-6` (`high_risk=1`) using earlier CDMs from the same event. The implemented inputs are non-final CDMs with finite `time_to_tca >= 2` days; final CDM is explicitly excluded. This is a minimum lead-time filter, not a single fixed forecast time.

## Data

The project uses the ESA Collision Avoidance Challenge CDM dataset (provenance text is included; a Zenodo DOI is not recorded). Modeling uses `train_data.csv` only to create targets and features. It has 162,634 rows, 103 columns, and 13,154 events. Each row is a CDM, with orbital/relative-state, conjunction geometry, covariance/uncertainty, per-CDM risk, object/mission, orbit-determination and space-weather parameters. It is one structured CDM dataset, not independent sensor modalities.

Important holdout issue: every one of the 2,167 `test_data.csv` event IDs also appears in training. The raw 2015–2019 CSV also overlaps competition IDs. No final test evaluation has been done; do not treat the supplied competition test file as event-independent.

## Target and processing

For each event, choose the row with minimum finite `time_to_tca`; its `risk` becomes `final_risk`. Label 1 for `final_risk >= -6`, else 0. Keep eligible non-final CDMs at least two days before TCA; preserve their historical `risk` as an input. The 11,924 usable events were split by event ID into 9,539 train and 2,385 validation, stratified with seed 42. The positive class is 2.69% overall. Preprocessing fits on training only. Trees use temporal event aggregates; LSTMs use right-padded `(event, 17 CDMs, 124 features)` tensors with mask and packed sequences.

## Implemented models and current results

Random Forest, three XGBoost class-weight settings, two baseline LSTMs, and five LSTM/MLP optimization variants have saved checkpoints/pipelines, validation metrics and predictions. All reported metrics are validation results.

| Model | AP | Precision @0.5 | Recall @0.5 | F1 @0.5 |
|---|---:|---:|---:|---:|
| XGBoost unweighted | **0.7227** | 0.7600 | 0.5938 | 0.6667 |
| XGBoost square-root weighted | 0.6962 | 0.7273 | 0.6250 | **0.6723** |
| XGBoost ratio-weighted saved baseline | 0.7089 | 0.6452 | 0.6250 | 0.6349 |
| Random Forest | 0.6696 | **0.8750** | 0.3281 | 0.4773 |
| Latest-CDM MLP | 0.5361 | 0.7500 | 0.0938 | 0.1667 |
| Regularized LSTM | 0.3703 | 0.4706 | 0.1250 | 0.1975 |
| Unweighted baseline LSTM | 0.3175 | 0.7000 | 0.1094 | 0.1892 |
| Weighted baseline LSTM | 0.3112 | 0.1769 | **0.7188** | 0.2840 |

The best ranking variant by AP is unweighted XGBoost; best F1 is square-root weighted XGBoost; weighted LSTM finds more positives but produces many false alarms (214 at threshold 0.5). No single model is best for every operating objective.

## Main findings

- Tree models rank validation events better than the tested sequence models.
- Historical CDM `risk` is strongly predictive; latest historical risk alone has validation AP 0.4166. Independent value from orbital/covariance data remains untested.
- Regularization improved baseline LSTM AP, while reducing hidden size did not.
- Latest-CDM MLP outperformed the LSTMs on AP in this split; adding earliest CDM did not improve it. These are exploratory single-seed results.
- LSTM training histories are consistent with later overfitting; high-risk events have shorter validation histories on average.
- The 61 existing tests pass, including explicit leakage, split and preprocessing checks.

## Remaining work

First resolve event overlap and obtain an independent holdout; then freeze and justify the target/horizon. Prioritize repeated-seed robustness, historical-risk and feature-group ablations, and uncertainty-aware model comparison before any final held-out evaluation. Calibration, threshold selection, explainability and paper preparation follow if they support the research question. No experiments were started in this audit.

For full code, dataset, metrics, modality, leakage and experiment details, see [complete_project_audit.md](complete_project_audit.md).
