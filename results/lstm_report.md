# Stage 5 Part 2: LSTM Classification Report

## Objective and data
Predict event-level `high_risk` (1 when actual final-CDM `final_risk >= -6`, otherwise 0). Both experiments use the existing Stage 2 event split and the Stage 5 sequence pipeline; no test or raw dataset files were loaded.
- Training events: 9,539 (class 0: 9,282; class 1: 257).
- Validation events: 2,385 (class 0: 2,321; class 1: 64).
- Prepared input shapes: training (9539, 17, 124); validation (2385, 17, 124); masks (9539, 17) and (2385, 17).
- Historical eligible CDM `risk` is retained. Event IDs and target columns are not model inputs. The pipeline enforces the two-day cutoff and excludes the actual final CDM.

## Architecture and training configuration
- PyTorch 2.14.1+cpu, CPU execution; hidden dimension 64; 1 LSTM layer; classifier-head dropout 0.2.
- Adam learning rate 0.001; batch size 64; maximum 100 epochs; early-stopping patience 12.
- The Boolean prefix mask provides true sequence lengths to `pack_padded_sequence`; post-padding is excluded from recurrent computation.
- Both experiments start from the same deterministic seed and architecture. The validation set is used for epoch metrics, checkpoint selection, and early stopping, but never for gradient updates or preprocessing fitting.
- Class-weighted experiment uses training-only pos_weight 36.116732.

## Validation metrics at threshold 0.50
Training performance is recorded as per-epoch training BCE loss; classification metrics below are validation-only, not training scores or an unbiased estimate of final generalization.

### Unweighted LSTM
- Epochs executed: 22; best checkpoint epoch: 10; best validation PR-AUC: 0.317545.
- Best checkpoint validation loss: 0.090470.
- Accuracy: 0.974843; precision: 0.700000; recall: 0.109375; F1: 0.189189; PR-AUC/AP: 0.317545; ROC-AUC: 0.897431.
- Confusion matrix `[[TN, FP], [FN, TP]]`: [[2318, 3], [57, 7]].
- Threshold table:

| threshold | true_positives | false_positives | true_negatives | false_negatives | precision | recall | f1     |
| --------- | -------------- | --------------- | -------------- | --------------- | --------- | ------ | ------ |
| 0.1000    | 32             | 89              | 2232           | 32              | 0.2645    | 0.5000 | 0.3459 |
| 0.2000    | 22             | 30              | 2291           | 42              | 0.4231    | 0.3438 | 0.3793 |
| 0.3000    | 12             | 15              | 2306           | 52              | 0.4444    | 0.1875 | 0.2637 |
| 0.4000    | 7              | 4               | 2317           | 57              | 0.6364    | 0.1094 | 0.1867 |
| 0.5000    | 7              | 3               | 2318           | 57              | 0.7000    | 0.1094 | 0.1892 |

Training/validation loss: `results/figures/lstm_unweighted_training_curves.png`; validation PR-AUC by epoch: `results/figures/lstm_unweighted_validation_pr_auc.png`.
Confusion, PR, ROC, and threshold plots are saved with the `lstm_unweighted_` prefix under `results/figures/`.

### Weighted LSTM
- Epochs executed: 22; best checkpoint epoch: 10; best validation PR-AUC: 0.311151.
- Best checkpoint validation loss: 1.122812.
- Accuracy: 0.902725; precision: 0.176923; recall: 0.718750; F1: 0.283951; PR-AUC/AP: 0.311151; ROC-AUC: 0.902366.
- Confusion matrix `[[TN, FP], [FN, TP]]`: [[2107, 214], [18, 46]].
- Threshold table:

| threshold | true_positives | false_positives | true_negatives | false_negatives | precision | recall | f1     |
| --------- | -------------- | --------------- | -------------- | --------------- | --------- | ------ | ------ |
| 0.1000    | 54             | 635             | 1686           | 10              | 0.0784    | 0.8438 | 0.1434 |
| 0.2000    | 54             | 449             | 1872           | 10              | 0.1074    | 0.8438 | 0.1905 |
| 0.3000    | 52             | 338             | 1983           | 12              | 0.1333    | 0.8125 | 0.2291 |
| 0.4000    | 50             | 269             | 2052           | 14              | 0.1567    | 0.7812 | 0.2611 |
| 0.5000    | 46             | 214             | 2107           | 18              | 0.1769    | 0.7188 | 0.2840 |

Training/validation loss: `results/figures/lstm_weighted_training_curves.png`; validation PR-AUC by epoch: `results/figures/lstm_weighted_validation_pr_auc.png`.
Confusion, PR, ROC, and threshold plots are saved with the `lstm_weighted_` prefix under `results/figures/`.

## Comparison with Random Forest and XGBoost
All models are compared on the same 2,385 Stage 2 validation events at threshold 0.50. RF/XGBoost values are loaded from their existing validation metrics; their event IDs and labels are checked against the LSTM validation split.

| model           | accuracy | precision | recall | f1     | PR-AUC | ROC-AUC | threshold |
| --------------- | -------- | --------- | ------ | ------ | ------ | ------- | --------- |
| Random Forest   | 0.9807   | 0.8750    | 0.3281 | 0.4773 | 0.6696 | 0.9597  | 0.5000    |
| XGBoost         | 0.9807   | 0.6452    | 0.6250 | 0.6349 | 0.7089 | 0.9638  | 0.5000    |
| Unweighted LSTM | 0.9748   | 0.7000    | 0.1094 | 0.1892 | 0.3175 | 0.8974  | 0.5000    |
| Weighted LSTM   | 0.9027   | 0.1769    | 0.7188 | 0.2840 | 0.3112 | 0.9024  | 0.5000    |

The two LSTM experiments are shown separately; performance differences are validation observations and do not establish which model will generalize better.

### Threshold-dependent comparison
Counts and high-risk precision/recall/F1 for all models on the same validation events, shown at each listed threshold:

| model           | threshold | true_positives | false_positives | true_negatives | false_negatives | precision | recall | f1     |
| --------------- | --------- | -------------- | --------------- | -------------- | --------------- | --------- | ------ | ------ |
| Random Forest   | 0.1000    | 49             | 80              | 2241           | 15              | 0.3798    | 0.7656 | 0.5078 |
| Random Forest   | 0.2000    | 42             | 36              | 2285           | 22              | 0.5385    | 0.6562 | 0.5915 |
| Random Forest   | 0.3000    | 37             | 15              | 2306           | 27              | 0.7115    | 0.5781 | 0.6379 |
| Random Forest   | 0.4000    | 29             | 7               | 2314           | 35              | 0.8056    | 0.4531 | 0.5800 |
| Random Forest   | 0.5000    | 21             | 3               | 2318           | 43              | 0.8750    | 0.3281 | 0.4773 |
| XGBoost         | 0.1000    | 50             | 58              | 2263           | 14              | 0.4630    | 0.7812 | 0.5814 |
| XGBoost         | 0.2000    | 48             | 38              | 2283           | 16              | 0.5581    | 0.7500 | 0.6400 |
| XGBoost         | 0.3000    | 45             | 30              | 2291           | 19              | 0.6000    | 0.7031 | 0.6475 |
| XGBoost         | 0.4000    | 44             | 28              | 2293           | 20              | 0.6111    | 0.6875 | 0.6471 |
| XGBoost         | 0.5000    | 40             | 22              | 2299           | 24              | 0.6452    | 0.6250 | 0.6349 |
| Unweighted LSTM | 0.1000    | 32             | 89              | 2232           | 32              | 0.2645    | 0.5000 | 0.3459 |
| Unweighted LSTM | 0.2000    | 22             | 30              | 2291           | 42              | 0.4231    | 0.3438 | 0.3793 |
| Unweighted LSTM | 0.3000    | 12             | 15              | 2306           | 52              | 0.4444    | 0.1875 | 0.2637 |
| Unweighted LSTM | 0.4000    | 7              | 4               | 2317           | 57              | 0.6364    | 0.1094 | 0.1867 |
| Unweighted LSTM | 0.5000    | 7              | 3               | 2318           | 57              | 0.7000    | 0.1094 | 0.1892 |
| Weighted LSTM   | 0.1000    | 54             | 635             | 1686           | 10              | 0.0784    | 0.8438 | 0.1434 |
| Weighted LSTM   | 0.2000    | 54             | 449             | 1872           | 10              | 0.1074    | 0.8438 | 0.1905 |
| Weighted LSTM   | 0.3000    | 52             | 338             | 1983           | 12              | 0.1333    | 0.8125 | 0.2291 |
| Weighted LSTM   | 0.4000    | 50             | 269             | 2052           | 14              | 0.1567    | 0.7812 | 0.2611 |
| Weighted LSTM   | 0.5000    | 46             | 214             | 2107           | 18              | 0.1769    | 0.7188 | 0.2840 |

## Limitations and next decisions
- There are only 64 high-risk events in validation, so threshold metrics can vary substantially with a small number of predictions.
- Validation was used repeatedly for early stopping and checkpoint selection; it is not an unbiased final test estimate.
- The current sequence pipeline rejects sequences longer than the training-derived maximum of 17 rather than truncating them.
- Decide whether the operational objective should emphasize high-risk recall, precision, or a constraint on false alarms before choosing an operating threshold. No threshold was selected using test data.
- The unweighted and weighted runs are single-seed baselines; repeated seeds, calibration, and broader architecture experiments remain future work.
