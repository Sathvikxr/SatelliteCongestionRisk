# Stage 5 Part 4: Controlled LSTM Optimization and Ablation

## Scope and protocol
Predict `high_risk = 1` when the event's `final_risk >= -6`, otherwise 0. Five controlled experiments reuse the existing Stage 2 train/validation event split and the Stage 5 preprocessing pipeline. No test dataset or raw 2015–2019 file was loaded. The validation data supplied metrics, early stopping, and checkpoint selection only; it was never included in gradient updates.
- Training events: 9,539 (positive: 257; negative: 9,282).
- Validation events: 2,385 (positive: 64; negative: 2,321).
- Sequence tensors: training (9539, 17, 124); validation (2385, 17, 124); feature count 124; training-derived maximum sequence length 17.
- The pipeline fits missing-value imputers, categorical encoders, and numeric scalers on training CDMs only. The fixed Stage 2 feature schema excludes event ID and target fields; historical risk remains included.
- Sequences retain earliest-to-latest ordering, enforce the two-day cutoff, and contain no actual final CDM. LSTMs use the existing Boolean prefix mask and packed sequences; no truncation was applied.
- All experiments use seed 42, batch size 64, learning rate 0.001, maximum 100 epochs, patience 12, and validation average precision for early stopping/checkpoint choice unless explicitly noted.

## Experiment configurations
| Experiment | Architecture | Optimizer | Regularization | Loss |
|---|---|---|---|---|
| A: Reduced capacity | 1-layer LSTM, 32 hidden, head dropout 0.2 | Adam | None beyond dropout | Unweighted BCEWithLogitsLoss |
| B: Regularized | 1-layer LSTM, 64 hidden, head dropout 0.5 | AdamW | weight_decay=0.01 | Unweighted BCEWithLogitsLoss |
| C: Latest CDM | MLP: 124 -> 64 -> ReLU -> dropout 0.3 -> logit | Adam | dropout 0.3 | Unweighted BCEWithLogitsLoss |
| D: First + latest | MLP: 248 -> 64 -> ReLU -> dropout 0.3 -> logit; concatenated earliest/latest vectors | Adam | dropout 0.3 | Unweighted BCEWithLogitsLoss |
| E: Full-sequence reproduction | Original 1-layer LSTM, 64 hidden, head dropout 0.2 | Adam | Original baseline configuration | Unweighted BCEWithLogitsLoss |

Experiments C/D select only valid positions using each event's Boolean mask length; padding is never selected. Experiment D uses timestep 0 (earliest eligible CDM) and timestep `length - 1` (latest eligible CDM), not the excluded final CDM.

## Training curves
![Training and validation loss](figures/lstm_optimization_learning_curves.png)

![Validation average precision by epoch](figures/lstm_optimization_validation_pr_auc.png)

## Validation results
PR-AUC is Average Precision and the primary ranking metric. Threshold metrics below use 0.50; all values are from the repeatedly inspected validation split and are not unbiased estimates of final generalization.

| experiment                      |   epochs |   best_epoch |   best_validation_AP |   validation_ROC_AUC |   precision@0.5 |   recall@0.5 |   F1@0.5 |   TP |   FP |   TN |   FN |
|:--------------------------------|---------:|-------------:|---------------------:|---------------------:|----------------:|-------------:|---------:|-----:|-----:|-----:|-----:|
| Reduced-capacity LSTM (32)      |       30 |           18 |               0.3051 |               0.8981 |          0.2857 |       0.0312 |   0.0563 |    2 |    5 | 2316 |   62 |
| Regularized LSTM (64)           |       29 |           17 |               0.3703 |               0.9117 |          0.4706 |       0.125  |   0.1975 |    8 |    9 | 2312 |   56 |
| Latest-CDM MLP                  |       40 |           28 |               0.5361 |               0.9499 |          0.75   |       0.0938 |   0.1667 |    6 |    2 | 2319 |   58 |
| First + latest CDM MLP          |       35 |           23 |               0.5185 |               0.9461 |          0.8571 |       0.0938 |   0.169  |    6 |    1 | 2320 |   58 |
| Full-sequence LSTM reproduction |       22 |           10 |               0.3175 |               0.8974 |          0.7    |       0.1094 |   0.1892 |    7 |    3 | 2318 |   57 |

Confusion matrices use `[[TN, FP], [FN, TP]]`; counts are included in the table above.

### Learning behavior
The table reports losses at the checkpoint-selected epoch and at the final early-stopping epoch. Falling training loss alongside rising validation loss/AP deterioration is consistent with validation divergence on this split; it does not establish a general property of the architecture.

| experiment                      |   best_epoch |   training_loss_at_best |   validation_loss_at_best |   final_training_loss |   final_validation_loss |   final_validation_AP |
|:--------------------------------|-------------:|------------------------:|--------------------------:|----------------------:|------------------------:|----------------------:|
| Reduced-capacity LSTM (32)      |           18 |                  0.0494 |                    0.0926 |                0.0324 |                  0.1152 |                0.2555 |
| Regularized LSTM (64)           |           17 |                  0.0495 |                    0.0867 |                0.0401 |                  0.1155 |                0.2218 |
| Latest-CDM MLP                  |           28 |                  0.0649 |                    0.0701 |                0.0583 |                  0.0758 |                0.5165 |
| First + latest CDM MLP          |           23 |                  0.1401 |                    0.0696 |                0.0565 |                  0.0738 |                0.4754 |
| Full-sequence LSTM reproduction |           10 |                  0.0551 |                    0.0905 |                0.0321 |                  0.1112 |                0.3084 |

### Threshold analysis
Threshold comparisons are descriptive; no operational threshold is selected here.

| model                           |   threshold |   precision |   recall |     f1 |   true_positives |   false_positives |   true_negatives |   false_negatives |
|:--------------------------------|------------:|------------:|---------:|-------:|-----------------:|------------------:|-----------------:|------------------:|
| Random Forest                   |         0.1 |      0.3798 |   0.7656 | 0.5078 |               49 |                80 |             2241 |                15 |
| Random Forest                   |         0.2 |      0.5385 |   0.6562 | 0.5915 |               42 |                36 |             2285 |                22 |
| Random Forest                   |         0.3 |      0.7115 |   0.5781 | 0.6379 |               37 |                15 |             2306 |                27 |
| Random Forest                   |         0.4 |      0.8056 |   0.4531 | 0.58   |               29 |                 7 |             2314 |                35 |
| Random Forest                   |         0.5 |      0.875  |   0.3281 | 0.4773 |               21 |                 3 |             2318 |                43 |
| XGBoost                         |         0.1 |      0.463  |   0.7812 | 0.5814 |               50 |                58 |             2263 |                14 |
| XGBoost                         |         0.2 |      0.5581 |   0.75   | 0.64   |               48 |                38 |             2283 |                16 |
| XGBoost                         |         0.3 |      0.6    |   0.7031 | 0.6475 |               45 |                30 |             2291 |                19 |
| XGBoost                         |         0.4 |      0.6111 |   0.6875 | 0.6471 |               44 |                28 |             2293 |                20 |
| XGBoost                         |         0.5 |      0.6452 |   0.625  | 0.6349 |               40 |                22 |             2299 |                24 |
| Original Unweighted LSTM        |         0.1 |      0.2645 |   0.5    | 0.3459 |               32 |                89 |             2232 |                32 |
| Original Unweighted LSTM        |         0.2 |      0.4231 |   0.3438 | 0.3793 |               22 |                30 |             2291 |                42 |
| Original Unweighted LSTM        |         0.3 |      0.4444 |   0.1875 | 0.2637 |               12 |                15 |             2306 |                52 |
| Original Unweighted LSTM        |         0.4 |      0.6364 |   0.1094 | 0.1867 |                7 |                 4 |             2317 |                57 |
| Original Unweighted LSTM        |         0.5 |      0.7    |   0.1094 | 0.1892 |                7 |                 3 |             2318 |                57 |
| Original Weighted LSTM          |         0.1 |      0.0784 |   0.8438 | 0.1434 |               54 |               635 |             1686 |                10 |
| Original Weighted LSTM          |         0.2 |      0.1074 |   0.8438 | 0.1905 |               54 |               449 |             1872 |                10 |
| Original Weighted LSTM          |         0.3 |      0.1333 |   0.8125 | 0.2291 |               52 |               338 |             1983 |                12 |
| Original Weighted LSTM          |         0.4 |      0.1567 |   0.7812 | 0.2611 |               50 |               269 |             2052 |                14 |
| Original Weighted LSTM          |         0.5 |      0.1769 |   0.7188 | 0.284  |               46 |               214 |             2107 |                18 |
| Reduced-capacity LSTM (32)      |         0.1 |      0.2925 |   0.4844 | 0.3647 |               31 |                75 |             2246 |                33 |
| Reduced-capacity LSTM (32)      |         0.2 |      0.3846 |   0.3125 | 0.3448 |               20 |                32 |             2289 |                44 |
| Reduced-capacity LSTM (32)      |         0.3 |      0.5217 |   0.1875 | 0.2759 |               12 |                11 |             2310 |                52 |
| Reduced-capacity LSTM (32)      |         0.4 |      0.5    |   0.0938 | 0.1579 |                6 |                 6 |             2315 |                58 |
| Reduced-capacity LSTM (32)      |         0.5 |      0.2857 |   0.0312 | 0.0563 |                2 |                 5 |             2316 |                62 |
| Regularized LSTM (64)           |         0.1 |      0.2721 |   0.5781 | 0.37   |               37 |                99 |             2222 |                27 |
| Regularized LSTM (64)           |         0.2 |      0.4459 |   0.5156 | 0.4783 |               33 |                41 |             2280 |                31 |
| Regularized LSTM (64)           |         0.3 |      0.48   |   0.375  | 0.4211 |               24 |                26 |             2295 |                40 |
| Regularized LSTM (64)           |         0.4 |      0.52   |   0.2031 | 0.2921 |               13 |                12 |             2309 |                51 |
| Regularized LSTM (64)           |         0.5 |      0.4706 |   0.125  | 0.1975 |                8 |                 9 |             2312 |                56 |
| Latest-CDM MLP                  |         0.1 |      0.3194 |   0.7188 | 0.4423 |               46 |                98 |             2223 |                18 |
| Latest-CDM MLP                  |         0.2 |      0.5075 |   0.5312 | 0.5191 |               34 |                33 |             2288 |                30 |
| Latest-CDM MLP                  |         0.3 |      0.7391 |   0.2656 | 0.3908 |               17 |                 6 |             2315 |                47 |
| Latest-CDM MLP                  |         0.4 |      0.75   |   0.1406 | 0.2368 |                9 |                 3 |             2318 |                55 |
| Latest-CDM MLP                  |         0.5 |      0.75   |   0.0938 | 0.1667 |                6 |                 2 |             2319 |                58 |
| First + latest CDM MLP          |         0.1 |      0.2907 |   0.7812 | 0.4237 |               50 |               122 |             2199 |                14 |
| First + latest CDM MLP          |         0.2 |      0.4507 |   0.5    | 0.4741 |               32 |                39 |             2282 |                32 |
| First + latest CDM MLP          |         0.3 |      0.6585 |   0.4219 | 0.5143 |               27 |                14 |             2307 |                37 |
| First + latest CDM MLP          |         0.4 |      0.8125 |   0.2031 | 0.325  |               13 |                 3 |             2318 |                51 |
| First + latest CDM MLP          |         0.5 |      0.8571 |   0.0938 | 0.169  |                6 |                 1 |             2320 |                58 |
| Full-sequence LSTM reproduction |         0.1 |      0.2645 |   0.5    | 0.3459 |               32 |                89 |             2232 |                32 |
| Full-sequence LSTM reproduction |         0.2 |      0.4231 |   0.3438 | 0.3793 |               22 |                30 |             2291 |                42 |
| Full-sequence LSTM reproduction |         0.3 |      0.4444 |   0.1875 | 0.2637 |               12 |                15 |             2306 |                52 |
| Full-sequence LSTM reproduction |         0.4 |      0.6364 |   0.1094 | 0.1867 |                7 |                 4 |             2317 |                57 |
| Full-sequence LSTM reproduction |         0.5 |      0.7    |   0.1094 | 0.1892 |                7 |                 3 |             2318 |                57 |

![Threshold metrics](figures/lstm_optimization_threshold_comparison.png)

## Comparison with previous models
All saved predictions were checked against the exact validation event ID set and labels, then re-scored consistently at threshold 0.50.

| model                           |   PR-AUC |   ROC-AUC |   precision |   recall |     f1 |   threshold |   true_positives |   false_positives |   true_negatives |   false_negatives |
|:--------------------------------|---------:|----------:|------------:|---------:|-------:|------------:|-----------------:|------------------:|-----------------:|------------------:|
| Random Forest                   |   0.6696 |    0.9597 |      0.875  |   0.3281 | 0.4773 |         0.5 |               21 |                 3 |             2318 |                43 |
| XGBoost                         |   0.7089 |    0.9638 |      0.6452 |   0.625  | 0.6349 |         0.5 |               40 |                22 |             2299 |                24 |
| Original Unweighted LSTM        |   0.3175 |    0.8974 |      0.7    |   0.1094 | 0.1892 |         0.5 |                7 |                 3 |             2318 |                57 |
| Original Weighted LSTM          |   0.3112 |    0.9024 |      0.1769 |   0.7188 | 0.284  |         0.5 |               46 |               214 |             2107 |                18 |
| Reduced-capacity LSTM (32)      |   0.3051 |    0.8981 |      0.2857 |   0.0312 | 0.0563 |         0.5 |                2 |                 5 |             2316 |                62 |
| Regularized LSTM (64)           |   0.3703 |    0.9117 |      0.4706 |   0.125  | 0.1975 |         0.5 |                8 |                 9 |             2312 |                56 |
| Latest-CDM MLP                  |   0.5361 |    0.9499 |      0.75   |   0.0938 | 0.1667 |         0.5 |                6 |                 2 |             2319 |                58 |
| First + latest CDM MLP          |   0.5185 |    0.9461 |      0.8571 |   0.0938 | 0.169  |         0.5 |                6 |                 1 |             2320 |                58 |
| Full-sequence LSTM reproduction |   0.3175 |    0.8974 |      0.7    |   0.1094 | 0.1892 |         0.5 |                7 |                 3 |             2318 |                57 |

![Validation PR-AUC comparison](figures/lstm_optimization_model_comparison.png)

## Controlled ablation interpretation
- Latest-CDM MLP AP: 0.536056; first+latest MLP AP: 0.518531; full-sequence reproduction AP: 0.317545. Adding the earliest vector did not improve AP over latest-only in this run (-0.017526); the full-sequence LSTM also ranked below the latest-only MLP. Since the latter comparison changes model architecture as well as input representation, it is not a pure causal test of temporal information.
- Reduced-capacity LSTM AP: 0.305098 (-0.012447 versus original); regularized LSTM AP: 0.370291 (+0.052746); original full-sequence AP: 0.317545.
- The latest-CDM MLP improved validation AP relative to full-sequence reproduction by +0.218511, but remains below Random Forest (0.669599) and XGBoost (0.708862). The regularized LSTM improved over the baseline AP, but its threshold-0.50 recall remains low.
- Full-sequence reproduction maximum absolute probability difference from the saved original unweighted LSTM predictions: 0.
- The reproduction is checked on event-aligned probabilities and metrics. Any difference can reflect runtime/library nondeterminism or changed code/environment; the measured difference, not an assumption of equality, is reported.
- Trying five configurations and selecting checkpoints by this same validation set introduces model-selection optimism. Differences should be treated as exploratory and confirmed using a pre-registered protocol or a genuinely untouched final test only at the final evaluation stage.

## Conclusions and recommended next step
Measured findings are the per-experiment validation results above. The reduced-capacity run did not improve AP; AdamW plus higher dropout improved AP versus the reproduced baseline, and the latest-CDM MLP had the highest AP among the new experiments. That result suggests the latest eligible observation carries useful signal in this validation split; it does not establish that temporal information is intrinsically unhelpful. Repeat the best configurations across seeds, keep the same event split and training-only preprocessing, and freeze the design before final evaluation. Current RF/XGBoost AP remains higher, so retain the tree models as primary baselines and do not move to a Transformer without further evidence.

### Artifacts
- Distinct checkpoints: `models/lstm_32.pt`, `models/lstm_regularized.pt`, `models/lstm_latest_cdm_mlp.pt`, `models/lstm_first_latest_mlp.pt`, `models/lstm_full_sequence_reproduction.pt`.
- Per-experiment predictions, metrics, threshold tables, confusion matrices, and histories are saved under `results/predictions/` and `results/metrics/` with matching experiment prefixes.
