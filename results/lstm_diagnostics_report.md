# Stage 5 Part 3: LSTM Diagnostic Analysis

## Scope and evidence
This analysis uses existing LSTM training histories/checkpoints and saved validation predictions for Random Forest, XGBoost, and both LSTM experiments. It does not train a model, change an architecture, modify existing artifacts, or load any test/raw dataset. All classification diagnostics are event-level and use the existing validation split.
- Events: 9,539 training and 2,385 validation; validation positives: 64.
- Validation was used for early stopping and checkpoint selection, so these diagnostics do not represent an unbiased final generalization estimate.

## Training behavior
The training-history files contain training loss, validation loss, and validation PR-AUC by epoch, but do not contain per-epoch validation ROC-AUC or per-epoch checkpoints. Therefore, historical epoch ROC-AUC values cannot be recovered from the saved artifacts without retraining; this analysis reports ROC-AUC for each saved best checkpoint from its stored validation predictions instead.

### Unweighted LSTM
- Epochs saved: 22; checkpoint epoch: 10; checkpoint validation PR-AUC: 0.317545.
- Training loss: 0.215117 at epoch 1 to 0.032066 at the last epoch; minimum training loss 0.030421.
- Validation loss: 0.119826 at epoch 1 to 0.111224 at the last epoch; minimum validation loss 0.090386.
- Validation PR-AUC: 0.053462 at epoch 1, peak 0.317545 at epoch 10, then 0.308376 at the last epoch.
- Early stopping ended at epoch 22 after 12 successive epochs without exceeding the best PR-AUC (best epoch 10).

### Weighted LSTM
- Epochs saved: 22; checkpoint epoch: 10; checkpoint validation PR-AUC: 0.311151.
- Training loss: 1.179410 at epoch 1 to 0.261465 at the last epoch; minimum training loss 0.261465.
- Validation loss: 1.007018 at epoch 1 to 1.698903 at the last epoch; minimum validation loss 0.816944.
- Validation PR-AUC: 0.107365 at epoch 1, peak 0.311151 at epoch 10, then 0.257134 at the last epoch.
- Early stopping ended at epoch 22 after 12 successive epochs without exceeding the best PR-AUC (best epoch 10).

The strong reduction in training loss while validation loss rises after the early epochs is evidence consistent with overfitting, especially for the weighted model. It is not evidence that the recurrent code is incorrect. The best validation PR-AUC was reached at epoch 10 for both saved runs, so the selected checkpoints had converged enough to improve ranking over early epochs, while later optimization did not improve the selection metric. A single fixed split and seed do not establish that the architecture is inherently underfit or overfit.
- Saved-checkpoint validation ROC-AUC: unweighted **0.897431**; weighted **0.902366**. The original histories do not record epoch-by-epoch ROC-AUC.

![LSTM learning curves](figures/lstm_diagnostic_learning_curves.png)

## Probability distributions
Each row summarizes event-level probabilities by actual validation class. High-risk validation events are a small group (64), so their distribution statistics are sensitive to individual events.

| model           | actual_class  | event_count | minimum | maximum | mean   | median | q25    | q75    |
| --------------- | ------------- | ----------- | ------- | ------- | ------ | ------ | ------ | ------ |
| Unweighted LSTM | all           | 2385        | 0.0000  | 0.6638  | 0.0204 | 0.0004 | 0.0000 | 0.0123 |
| Unweighted LSTM | non_high_risk | 2321        | 0.0000  | 0.6289  | 0.0162 | 0.0003 | 0.0000 | 0.0109 |
| Unweighted LSTM | high_risk     | 64          | 0.0000  | 0.6638  | 0.1702 | 0.1036 | 0.0320 | 0.2429 |
| Weighted LSTM   | all           | 2385        | 0.0000  | 0.9928  | 0.1285 | 0.0025 | 0.0001 | 0.1469 |
| Weighted LSTM   | non_high_risk | 2321        | 0.0000  | 0.9925  | 0.1148 | 0.0020 | 0.0001 | 0.1288 |
| Weighted LSTM   | high_risk     | 64          | 0.0002  | 0.9928  | 0.6221 | 0.7076 | 0.4769 | 0.8838 |

![Probability histograms](figures/lstm_diagnostic_probability_histograms.png)

## Model comparison at threshold 0.50
| model           | accuracy | precision | recall | f1     | PR-AUC | ROC-AUC | true_positives | false_positives | true_negatives | false_negatives | threshold |
| --------------- | -------- | --------- | ------ | ------ | ------ | ------- | -------------- | --------------- | -------------- | --------------- | --------- |
| Random Forest   | 0.9807   | 0.8750    | 0.3281 | 0.4773 | 0.6696 | 0.9597  | 21             | 3               | 2318           | 43              | 0.5000    |
| XGBoost         | 0.9807   | 0.6452    | 0.6250 | 0.6349 | 0.7089 | 0.9638  | 40             | 22              | 2299           | 24              | 0.5000    |
| Unweighted LSTM | 0.9748   | 0.7000    | 0.1094 | 0.1892 | 0.3175 | 0.8974  | 7              | 3               | 2318           | 57              | 0.5000    |
| Weighted LSTM   | 0.9027   | 0.1769    | 0.7188 | 0.2840 | 0.3112 | 0.9024  | 46             | 214             | 2107           | 18              | 0.5000    |

![Model PR and ROC curves](figures/lstm_diagnostic_model_curves.png)

## Threshold analysis (0.05 to 0.95)
Threshold comparisons are descriptive and include precision, recall, F1 and all confusion counts. They do not designate an operational threshold.

| model           | threshold | precision | recall | f1     | true_positives | false_positives | true_negatives | false_negatives |
| --------------- | --------- | --------- | ------ | ------ | -------------- | --------------- | -------------- | --------------- |
| Random Forest   | 0.0500    | 0.2687    | 0.8438 | 0.4075 | 54             | 147             | 2174           | 10              |
| Random Forest   | 0.1000    | 0.3798    | 0.7656 | 0.5078 | 49             | 80              | 2241           | 15              |
| Random Forest   | 0.1500    | 0.4583    | 0.6875 | 0.5500 | 44             | 52              | 2269           | 20              |
| Random Forest   | 0.2000    | 0.5385    | 0.6562 | 0.5915 | 42             | 36              | 2285           | 22              |
| Random Forest   | 0.2500    | 0.6094    | 0.6094 | 0.6094 | 39             | 25              | 2296           | 25              |
| Random Forest   | 0.3000    | 0.7115    | 0.5781 | 0.6379 | 37             | 15              | 2306           | 27              |
| Random Forest   | 0.3500    | 0.7234    | 0.5312 | 0.6126 | 34             | 13              | 2308           | 30              |
| Random Forest   | 0.4000    | 0.8056    | 0.4531 | 0.5800 | 29             | 7               | 2314           | 35              |
| Random Forest   | 0.4500    | 0.8710    | 0.4219 | 0.5684 | 27             | 4               | 2317           | 37              |
| Random Forest   | 0.5000    | 0.8750    | 0.3281 | 0.4773 | 21             | 3               | 2318           | 43              |
| Random Forest   | 0.5500    | 0.9474    | 0.2812 | 0.4337 | 18             | 1               | 2320           | 46              |
| Random Forest   | 0.6000    | 0.9412    | 0.2500 | 0.3951 | 16             | 1               | 2320           | 48              |
| Random Forest   | 0.6500    | 1.0000    | 0.1875 | 0.3158 | 12             | 0               | 2321           | 52              |
| Random Forest   | 0.7000    | 1.0000    | 0.1250 | 0.2222 | 8              | 0               | 2321           | 56              |
| Random Forest   | 0.7500    | 1.0000    | 0.1094 | 0.1972 | 7              | 0               | 2321           | 57              |
| Random Forest   | 0.8000    | 1.0000    | 0.0625 | 0.1176 | 4              | 0               | 2321           | 60              |
| Random Forest   | 0.8500    | 1.0000    | 0.0156 | 0.0308 | 1              | 0               | 2321           | 63              |
| Random Forest   | 0.9000    | 0.0000    | 0.0000 | 0.0000 | 0              | 0               | 2321           | 64              |
| Random Forest   | 0.9500    | 0.0000    | 0.0000 | 0.0000 | 0              | 0               | 2321           | 64              |
| XGBoost         | 0.0500    | 0.3913    | 0.8438 | 0.5347 | 54             | 84              | 2237           | 10              |
| XGBoost         | 0.1000    | 0.4630    | 0.7812 | 0.5814 | 50             | 58              | 2263           | 14              |
| XGBoost         | 0.1500    | 0.5217    | 0.7500 | 0.6154 | 48             | 44              | 2277           | 16              |
| XGBoost         | 0.2000    | 0.5581    | 0.7500 | 0.6400 | 48             | 38              | 2283           | 16              |
| XGBoost         | 0.2500    | 0.5783    | 0.7500 | 0.6531 | 48             | 35              | 2286           | 16              |
| XGBoost         | 0.3000    | 0.6000    | 0.7031 | 0.6475 | 45             | 30              | 2291           | 19              |
| XGBoost         | 0.3500    | 0.5946    | 0.6875 | 0.6377 | 44             | 30              | 2291           | 20              |
| XGBoost         | 0.4000    | 0.6111    | 0.6875 | 0.6471 | 44             | 28              | 2293           | 20              |
| XGBoost         | 0.4500    | 0.6029    | 0.6406 | 0.6212 | 41             | 27              | 2294           | 23              |
| XGBoost         | 0.5000    | 0.6452    | 0.6250 | 0.6349 | 40             | 22              | 2299           | 24              |
| XGBoost         | 0.5500    | 0.6557    | 0.6250 | 0.6400 | 40             | 21              | 2300           | 24              |
| XGBoost         | 0.6000    | 0.6557    | 0.6250 | 0.6400 | 40             | 21              | 2300           | 24              |
| XGBoost         | 0.6500    | 0.6842    | 0.6094 | 0.6446 | 39             | 18              | 2303           | 25              |
| XGBoost         | 0.7000    | 0.6923    | 0.5625 | 0.6207 | 36             | 16              | 2305           | 28              |
| XGBoost         | 0.7500    | 0.7500    | 0.5625 | 0.6429 | 36             | 12              | 2309           | 28              |
| XGBoost         | 0.8000    | 0.8000    | 0.5625 | 0.6606 | 36             | 9               | 2312           | 28              |
| XGBoost         | 0.8500    | 0.7949    | 0.4844 | 0.6019 | 31             | 8               | 2313           | 33              |
| XGBoost         | 0.9000    | 0.8485    | 0.4375 | 0.5773 | 28             | 5               | 2316           | 36              |
| XGBoost         | 0.9500    | 0.8519    | 0.3594 | 0.5055 | 23             | 4               | 2317           | 41              |
| Unweighted LSTM | 0.0500    | 0.1634    | 0.6562 | 0.2617 | 42             | 215             | 2106           | 22              |
| Unweighted LSTM | 0.1000    | 0.2645    | 0.5000 | 0.3459 | 32             | 89              | 2232           | 32              |
| Unweighted LSTM | 0.1500    | 0.3415    | 0.4375 | 0.3836 | 28             | 54              | 2267           | 36              |
| Unweighted LSTM | 0.2000    | 0.4231    | 0.3438 | 0.3793 | 22             | 30              | 2291           | 42              |
| Unweighted LSTM | 0.2500    | 0.4706    | 0.2500 | 0.3265 | 16             | 18              | 2303           | 48              |
| Unweighted LSTM | 0.3000    | 0.4444    | 0.1875 | 0.2637 | 12             | 15              | 2306           | 52              |
| Unweighted LSTM | 0.3500    | 0.5882    | 0.1562 | 0.2469 | 10             | 7               | 2314           | 54              |
| Unweighted LSTM | 0.4000    | 0.6364    | 0.1094 | 0.1867 | 7              | 4               | 2317           | 57              |
| Unweighted LSTM | 0.4500    | 0.6364    | 0.1094 | 0.1867 | 7              | 4               | 2317           | 57              |
| Unweighted LSTM | 0.5000    | 0.7000    | 0.1094 | 0.1892 | 7              | 3               | 2318           | 57              |
| Unweighted LSTM | 0.5500    | 0.5714    | 0.0625 | 0.1127 | 4              | 3               | 2318           | 60              |
| Unweighted LSTM | 0.6000    | 0.5000    | 0.0469 | 0.0857 | 3              | 3               | 2318           | 61              |
| Unweighted LSTM | 0.6500    | 1.0000    | 0.0156 | 0.0308 | 1              | 0               | 2321           | 63              |
| Unweighted LSTM | 0.7000    | 0.0000    | 0.0000 | 0.0000 | 0              | 0               | 2321           | 64              |
| Unweighted LSTM | 0.7500    | 0.0000    | 0.0000 | 0.0000 | 0              | 0               | 2321           | 64              |
| Unweighted LSTM | 0.8000    | 0.0000    | 0.0000 | 0.0000 | 0              | 0               | 2321           | 64              |
| Unweighted LSTM | 0.8500    | 0.0000    | 0.0000 | 0.0000 | 0              | 0               | 2321           | 64              |
| Unweighted LSTM | 0.9000    | 0.0000    | 0.0000 | 0.0000 | 0              | 0               | 2321           | 64              |
| Unweighted LSTM | 0.9500    | 0.0000    | 0.0000 | 0.0000 | 0              | 0               | 2321           | 64              |
| Weighted LSTM   | 0.0500    | 0.0706    | 0.8750 | 0.1307 | 56             | 737             | 1584           | 8               |
| Weighted LSTM   | 0.1000    | 0.0784    | 0.8438 | 0.1434 | 54             | 635             | 1686           | 10              |
| Weighted LSTM   | 0.1500    | 0.0912    | 0.8438 | 0.1646 | 54             | 538             | 1783           | 10              |
| Weighted LSTM   | 0.2000    | 0.1074    | 0.8438 | 0.1905 | 54             | 449             | 1872           | 10              |
| Weighted LSTM   | 0.2500    | 0.1175    | 0.8281 | 0.2058 | 53             | 398             | 1923           | 11              |
| Weighted LSTM   | 0.3000    | 0.1333    | 0.8125 | 0.2291 | 52             | 338             | 1983           | 12              |
| Weighted LSTM   | 0.3500    | 0.1429    | 0.7969 | 0.2423 | 51             | 306             | 2015           | 13              |
| Weighted LSTM   | 0.4000    | 0.1567    | 0.7812 | 0.2611 | 50             | 269             | 2052           | 14              |
| Weighted LSTM   | 0.4500    | 0.1706    | 0.7812 | 0.2801 | 50             | 243             | 2078           | 14              |
| Weighted LSTM   | 0.5000    | 0.1769    | 0.7188 | 0.2840 | 46             | 214             | 2107           | 18              |
| Weighted LSTM   | 0.5500    | 0.1872    | 0.6406 | 0.2898 | 41             | 178             | 2143           | 23              |
| Weighted LSTM   | 0.6000    | 0.2111    | 0.5938 | 0.3115 | 38             | 142             | 2179           | 26              |
| Weighted LSTM   | 0.6500    | 0.2195    | 0.5625 | 0.3158 | 36             | 128             | 2193           | 28              |
| Weighted LSTM   | 0.7000    | 0.2578    | 0.5156 | 0.3438 | 33             | 95              | 2226           | 31              |
| Weighted LSTM   | 0.7500    | 0.3131    | 0.4844 | 0.3804 | 31             | 68              | 2253           | 33              |
| Weighted LSTM   | 0.8000    | 0.3636    | 0.3750 | 0.3692 | 24             | 42              | 2279           | 40              |
| Weighted LSTM   | 0.8500    | 0.4038    | 0.3281 | 0.3621 | 21             | 31              | 2290           | 43              |
| Weighted LSTM   | 0.9000    | 0.4571    | 0.2500 | 0.3232 | 16             | 19              | 2302           | 48              |
| Weighted LSTM   | 0.9500    | 0.5714    | 0.1250 | 0.2051 | 8              | 6               | 2315           | 56              |

![Threshold curves](figures/lstm_diagnostic_threshold_comparison.png)

At threshold 0.50, the unweighted LSTM is conservative (7/64 positives detected, 3 false positives) while the weighted LSTM is more sensitive (46/64 detected, 214 false positives). Lowering/raising a threshold changes this precision/recall tradeoff but does not close the gap in ranking quality: the LSTM AP values remain lower than the tree-model AP on these saved predictions. Threshold choice therefore changes the operating-point interpretation, not the ranking metric.

## Event-level error and sequence analysis
The error table contains one row per validation event per LSTM, joined to one event-level sequence summary. IDs are retained only as diagnostic keys and are never model inputs. Detailed per-event rows and all group summaries are saved as CSV.

| group                          | event_count | sequence_length_mean | sequence_length_median | latest_time_to_tca_median | median_cdm_gap_days_median | latest_historical_risk_median | minimum_historical_risk_median | maximum_historical_risk_median | input_missing_fraction_mean |
| ------------------------------ | ----------- | -------------------- | ---------------------- | ------------------------- | -------------------------- | ----------------------------- | ------------------------------ | ------------------------------ | --------------------------- |
| actual_non_high_risk           | 2321        | 9.1943               | 10.0000                | 2.2583                    | 0.3362                     | -21.2640                      | -28.8788                       | -8.8055                        | 0.0427                      |
| actual_high_risk               | 64          | 5.2500               | 3.5000                 | 4.2026                    | 0.3404                     | -5.6239                       | -5.7570                        | -5.3656                        | 0.0614                      |
| unweighted_lstm_true_positive  | 7           | 7.7143               | 9.0000                 | 3.4397                    | 0.3435                     | -5.3805                       | -5.4281                        | -5.1947                        | 0.0112                      |
| unweighted_lstm_false_positive | 3           | 5.6667               | 3.0000                 | 4.3874                    | 0.3021                     | -6.1586                       | -6.3753                        | -6.1586                        | 0.0033                      |
| unweighted_lstm_false_negative | 57          | 4.9474               | 3.0000                 | 4.4211                    | 0.3404                     | -5.7210                       | -5.7724                        | -5.4681                        | 0.0676                      |
| weighted_lstm_true_positive    | 46          | 4.6087               | 3.0000                 | 4.3689                    | 0.3379                     | -5.4335                       | -5.6887                        | -5.3938                        | 0.0588                      |
| weighted_lstm_false_positive   | 214         | 5.5187               | 4.0000                 | 3.8678                    | 0.3397                     | -8.2901                       | -8.5040                        | -7.1944                        | 0.0586                      |
| weighted_lstm_false_negative   | 18          | 6.8889               | 4.5000                 | 3.8509                    | 0.3484                     | -5.8885                       | -7.3750                        | -5.3432                        | 0.0681                      |

![Sequence properties](figures/lstm_diagnostic_sequence_properties.png)

The raw eligible sequences are aggregated once per event: sequence length, earliest/latest eligible TCA, inter-CDM gaps, latest/minimum/maximum historical risk, and missing fractions. Group differences are descriptive and do not establish causal effects.

- High-risk events have mean/median sequence length **5.25 / 3.5**, versus **9.19 / 10.0** for non-high-risk events.
- Median inter-CDM gaps are similar: **0.340 days** for high-risk and **0.336 days** for non-high-risk. Mean latest eligible time-to-TCA is **4.35 versus 2.95 days**, respectively. In this validation split, positive events tend to have shorter histories and their latest eligible warning is farther from TCA; this does not prove why they are missed.
- Mean per-event missing fraction is **0.0614** for high-risk versus **0.0427** for non-high-risk sequences. Historical risk itself has no missing values in these validation sequences.
- Latest historical risk alone has event-level AP **0.4166** and ROC-AUC **0.9393**; minimum historical risk has AP **0.4652**. This is a strong scalar ranking signal, but does not prove what the LSTM internally learns.

### Scalar historical-summary discrimination
| event_level_summary     | events_with_value | high_risk_events_with_value | average_precision | roc_auc | mean_high_risk | mean_non_high_risk |
| ----------------------- | ----------------- | --------------------------- | ----------------- | ------- | -------------- | ------------------ |
| sequence_length         | 2385              | 64                          | 0.0183            | 0.2931  | 5.2500         | 9.1943             |
| latest_time_to_tca      | 2385              | 64                          | 0.0889            | 0.7357  | 4.3486         | 2.9479             |
| latest_historical_risk  | 2385              | 64                          | 0.4166            | 0.9393  | -6.5972        | -20.1091           |
| minimum_historical_risk | 2385              | 64                          | 0.4652            | 0.9109  | -7.7847        | -21.3031           |
| maximum_historical_risk | 2385              | 64                          | 0.1471            | 0.8948  | -5.8932        | -10.5307           |

The historical risk summaries provide a direct event-level diagnostic for the information available to the sequence model. Their standalone scores do not prove which internal representation the LSTM learned. The sequence-length row uses longer-is-higher as its raw score; with the reverse direction (shorter-is-higher), its AP is **0.0498** and ROC-AUC is **0.7069**. This remains a univariate validation diagnostic, not model evidence.

### Missingness by outcome class
Per-feature missingness is calculated per event from eligible CDMs only, then summarized by event class. The full table is saved to `results/metrics/lstm_diagnostic_missingness_by_class.csv`; selected aggregate missingness is also in the event sequence summary.

## Complementarity with XGBoost
- High-risk events missed by XGBoost but detected by unweighted LSTM at 0.50: 1.
- High-risk events missed by XGBoost but detected by weighted LSTM at 0.50: 11.
- XGBoost missed 24 high-risk events at threshold 0.50; weighted LSTM detected 11 of those, and unweighted LSTM detected **1**.
- Mean probability correlation with XGBoost: unweighted 0.4904; weighted 0.4219.
These overlaps indicate whether individual predictions differ, not whether a combined model would improve. No stacking model was trained.

## Technical implementation findings
- **Mask and lengths:** the training implementation validates contiguous prefix masks, derives lengths from the Boolean mask, and uses `pack_padded_sequence`; padded suffix values do not enter the LSTM.
- **Ordering and cutoff:** the data pipeline checks non-increasing `time_to_tca` (earliest to latest), enforces `time_to_tca >= 2`, and pre-existing Stage 2 sequences exclude the actual final CDM.
- **Preprocessing:** the saved pipeline fits numeric median imputation, RobustScaler, nominal `mission_id` and `c_object_type` one-hot encoding only on training CDMs. The checkpoint stores that fitted preprocessor.
- **Class imbalance:** positive weight is calculated from training labels only (36.1167). Validation data is not used to calculate it.
- **Gradient stability:** the training history has no gradient norms, non-finite updates, or clipping telemetry. The finite loss histories do not show an observed numerical explosion, but gradient stability was not instrumented and cannot be concluded from loss alone.
- **Capacity/features:** the model has 64 hidden units for 9,539 events, but only 257 positive training events. The pipeline emits 124 transformed features; checkpoint input-gradient sensitivity is a local diagnostic, not causal feature importance.

### Local input-gradient sensitivity
- Unweighted LSTM: 0 / 124 transformed inputs had exactly zero mean absolute local logit gradient over validation valid timesteps.
  Top 10 by mean absolute local gradient:

| feature                            | mean_absolute_logit_gradient | valid_timestep_count |
| ---------------------------------- | ---------------------------- | -------------------- |
| numeric__risk                      | 0.0754                       | 21676                |
| numeric__max_risk_estimate         | 0.0747                       | 21676                |
| numeric__miss_distance             | 0.0397                       | 21676                |
| numeric__max_risk_scaling          | 0.0388                       | 21676                |
| numeric__mahalanobis_distance      | 0.0388                       | 21676                |
| categorical__mission_id_19         | 0.0387                       | 21676                |
| numeric__time_to_tca               | 0.0300                       | 21676                |
| categorical__c_object_type_UNKNOWN | 0.0275                       | 21676                |
| categorical__mission_id_23         | 0.0274                       | 21676                |
| categorical__mission_id_24         | 0.0265                       | 21676                |

- Weighted LSTM: 0 / 124 transformed inputs had exactly zero mean absolute local logit gradient over validation valid timesteps.
  Top 10 by mean absolute local gradient:

| feature                            | mean_absolute_logit_gradient | valid_timestep_count |
| ---------------------------------- | ---------------------------- | -------------------- |
| numeric__max_risk_scaling          | 0.0561                       | 21676                |
| numeric__risk                      | 0.0524                       | 21676                |
| numeric__max_risk_estimate         | 0.0456                       | 21676                |
| numeric__mahalanobis_distance      | 0.0419                       | 21676                |
| categorical__mission_id_19         | 0.0408                       | 21676                |
| categorical__mission_id_23         | 0.0289                       | 21676                |
| categorical__mission_id_7          | 0.0284                       | 21676                |
| numeric__miss_distance             | 0.0272                       | 21676                |
| categorical__mission_id_6          | 0.0254                       | 21676                |
| categorical__c_object_type_UNKNOWN | 0.0249                       | 21676                |

Gradient sensitivity measures local score response around these validation inputs. It does not show global importance, causation, or whether a feature is useful under retraining.

## Interpretation and recommendations
### Measured
- RF and XGBoost have higher validation AP (0.6696 and 0.7089) and ROC-AUC (0.9597 and 0.9638) than either LSTM (AP 0.3175/0.3112; ROC-AUC 0.8974/0.9024).
- Class weighting shifts the LSTM toward recall at threshold 0.50, raising recall from 0.1094 to 0.7188 while lowering precision from 0.7000 to 0.1769. It slightly reduces PR-AUC.
- Both training losses continue to fall while validation losses generally rise after the early epochs, consistent with overfitting under the selected training procedure.
- Sequence length/risk/missingness group summaries and scalar rankings are reported in the saved CSVs; they are associations, not causes.

### Hypotheses, not established conclusions
- The limited positive count, high feature dimensionality, class-weight calibration, and modest number of CDMs may make the neural model harder to fit robustly than tree ensembles on this dataset.
- The LSTM may not be extracting enough additional temporal signal to offset its optimization and sample-size burden; saved results alone cannot prove that sequence information is intrinsically useless.

### Recommended next step
For this project, prioritize the tree models as the strongest current validation baselines. If the sequence-model research objective remains, first improve the LSTM experiment with repeated seeds and controlled regularization/feature ablations, using a development protocol that does not repeatedly tune against the final test set. Do not move to a Transformer solely because this LSTM underperformed: the current evidence does not isolate architecture as the cause, and a Transformer would add capacity and data requirements. No model was trained in this diagnostic stage.

## Saved artifacts
- `results/metrics/lstm_diagnostic_probability_summary.csv`
- `results/metrics/lstm_diagnostic_threshold_comparison.csv`
- `results/metrics/lstm_diagnostic_model_comparison.csv`
- `results/metrics/lstm_diagnostic_sequence_features.csv`
- `results/metrics/lstm_diagnostic_error_events.csv`
- `results/metrics/lstm_diagnostic_sequence_group_summary.csv`
- `results/metrics/lstm_diagnostic_missingness_by_class.csv`
- `results/metrics/lstm_diagnostic_scalar_discrimination.csv`
- `results/metrics/lstm_diagnostic_feature_sensitivity_*.csv`
