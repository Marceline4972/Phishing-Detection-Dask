# Results summary (auto-generated)

## Task 1 - EDA
- Size: 100,077 rows x 20 columns, missing values: 0
- Labels: {'Legitimate': 63715, 'Phishing': 36362} (phishing 36.3%)
- Duplicates: 80.0% of rows; only 19,978 unique feature vectors
- Unique vectors by class: {'Legitimate': 6019, 'Phishing': 15872} (phishing share jumps to 72.5%; dup share {'Legitimate': 0.9055, 'Phishing': 0.5635})
- 1,913 vectors (9.6%) carry both labels, covering 61.5% of rows
- Theoretical accuracy ceiling (majority label of each vector): 92.3%

## Task 2 - Features
- Pipeline version: `v2_refined`, selection: `mi_redundancy_pruned`
- Number of features: {'raw': 19, 'engineered': 59, 'selected': 15}
- Train/test: 80,068/20,009; phishing ratio 0.363/0.363; groups shared between the two sets: 0

## Task 3 - Comparison on the test set (hold-out)
| feature_set   | model               |   fit_seconds |   test_precision |   test_recall |   test_f1 |   test_roc_auc |   test_pr_auc |   test_brier_score |   test_log_loss |
|:--------------|:--------------------|--------------:|-----------------:|--------------:|----------:|---------------:|--------------:|-------------------:|----------------:|
| raw           | logistic_regression |          0.42 |           0.8548 |        0.8017 |    0.8274 |         0.943  |        0.9105 |             0.0921 |          0.3292 |
| raw           | decision_tree       |          0.31 |           0.804  |        0.9133 |    0.8552 |         0.9592 |        0.9277 |             0.0785 |          0.2832 |
| raw           | random_forest       |          5.67 |           0.8111 |        0.9198 |    0.862  |         0.9639 |        0.9421 |             0.0762 |          0.2592 |
| raw           | xgboost_dask        |          2.7  |           0.8263 |        0.9089 |    0.8656 |         0.9663 |        0.9472 |             0.0721 |          0.235  |
| engineered    | logistic_regression |          1    |           0.8073 |        0.8986 |    0.8505 |         0.9591 |        0.9352 |             0.0791 |          0.2584 |
| engineered    | decision_tree       |          0.33 |           0.8157 |        0.9049 |    0.858  |         0.9561 |        0.9224 |             0.0784 |          0.2948 |
| engineered    | random_forest       |          4.23 |           0.817  |        0.9137 |    0.8626 |         0.9649 |        0.9448 |             0.0726 |          0.2371 |
| engineered    | xgboost_dask        |          5.71 |           0.8254 |        0.9125 |    0.8668 |         0.9661 |        0.9468 |             0.0724 |          0.2361 |
| selected      | logistic_regression |          0.15 |           0.8027 |        0.8848 |    0.8418 |         0.9505 |        0.9142 |             0.0855 |          0.283  |
| selected      | decision_tree       |          0.13 |           0.8112 |        0.8978 |    0.8523 |         0.9564 |        0.9229 |             0.0814 |          0.2817 |
| selected      | random_forest       |          2.45 |           0.8198 |        0.9    |    0.858  |         0.9598 |        0.934  |             0.0771 |          0.2529 |
| selected      | xgboost_dask        |          3.44 |           0.8139 |        0.9082 |    0.8585 |         0.9623 |        0.9399 |             0.0762 |          0.2478 |

## Task 4 - Cross-validation (5-fold, stratified + group, leak-free)
| feature_set   | model               |   val_f1_mean |   val_f1_std |   val_pr_auc_mean |   val_roc_auc_mean |   val_brier_score_mean |   overfit_gap_f1 |
|:--------------|:--------------------|--------------:|-------------:|------------------:|-------------------:|-----------------------:|-----------------:|
| engineered    | decision_tree       |        0.8326 |       0.0087 |            0.9021 |             0.9458 |                 0.092  |           0.0239 |
| engineered    | logistic_regression |        0.8361 |       0.0124 |            0.9146 |             0.9485 |                 0.0899 |           0.001  |
| engineered    | random_forest       |        0.8432 |       0.0111 |            0.9271 |             0.9548 |                 0.0844 |           0.0217 |
| engineered    | xgboost_dask        |        0.8447 |       0.0123 |            0.9303 |             0.9565 |                 0.0838 |           0.0211 |
| raw           | decision_tree       |        0.8364 |       0.01   |            0.9037 |             0.9453 |                 0.0912 |           0.0158 |
| raw           | logistic_regression |        0.7968 |       0.0164 |            0.8911 |             0.9322 |                 0.1045 |           0.0015 |
| raw           | random_forest       |        0.8423 |       0.0112 |            0.9222 |             0.9528 |                 0.0878 |           0.0089 |
| raw           | xgboost_dask        |        0.8434 |       0.0126 |            0.9292 |             0.9559 |                 0.0838 |           0.0161 |
| selected      | decision_tree       |        0.8316 |       0.0078 |            0.899  |             0.9423 |                 0.0937 |           0.0176 |
| selected      | logistic_regression |        0.8269 |       0.0075 |            0.8916 |             0.9393 |                 0.0971 |          -0.001  |
| selected      | random_forest       |        0.8274 |       0.0082 |            0.9114 |             0.946  |                 0.0926 |           0.0301 |
| selected      | xgboost_dask        |        0.8376 |       0.01   |            0.9206 |             0.951  |                 0.0887 |           0.0191 |

**Model selected by CV**: `xgboost_dask` / feature set `engineered`

Test (threshold 0.5): accuracy 0.8981, precision 0.8254, recall 0.9125, F1 0.8668, ROC-AUC 0.9661, PR-AUC 0.9468, Brier 0.0724, log-loss 0.2361

| operating_point   |   threshold |   precision |   recall |     f1 |   accuracy |
|:------------------|------------:|------------:|---------:|-------:|-----------:|
| default_0.5       |        0.5  |      0.8254 |   0.9125 | 0.8668 |     0.8981 |
| max_f1_oof        |        0.52 |      0.8333 |   0.9056 | 0.8679 |     0.8999 |
| recall>=0.95_oof  |        0.31 |      0.7602 |   0.9542 | 0.8462 |     0.8741 |

## Calibration & class-weighting ablation (test, thr=0.5)
| weighting   |   accuracy |   precision |   recall |     f1 |   roc_auc |   pr_auc |   brier_score |   log_loss |
|:------------|-----------:|------------:|---------:|-------:|----------:|---------:|--------------:|-----------:|
| balanced    |     0.8981 |      0.8254 |   0.9125 | 0.8668 |    0.9661 |   0.9468 |        0.0724 |     0.2361 |
| unweighted  |     0.903  |      0.8614 |   0.8734 | 0.8674 |    0.9661 |   0.9468 |        0.0682 |     0.2247 |

## Error decomposition (test set)
- Pure-label rows: 8,263 -> accuracy 0.9388
- Conflicting-label rows: 11,746 (58.7%) -> accuracy 0.8695 (ceiling 0.8886)
- Test overall Bayes ceiling: 0.9346
- Deduplicated majority-label (4,071 unique vectors): acc 0.8779, bal_acc 0.792, spec 0.6209

## Paired CV t-tests (5 folds)
| model               | comparison        | metric     |   mean_diff |   std_diff |   t_stat |   p_value |
|:--------------------|:------------------|:-----------|------------:|-----------:|---------:|----------:|
| xgboost_dask        | engineered_vs_raw | val_pr_auc |     0.00111 |    0.00099 |   2.5025 |   0.06659 |
| xgboost_dask        | engineered_vs_raw | val_f1     |     0.00133 |    0.00072 |   4.1206 |   0.01461 |
| xgboost_dask        | selected_vs_raw   | val_pr_auc |    -0.00862 |    0.00261 |  -7.3956 |   0.00178 |
| xgboost_dask        | selected_vs_raw   | val_f1     |    -0.00584 |    0.00282 |  -4.6344 |   0.00977 |
| logistic_regression | engineered_vs_raw | val_pr_auc |     0.0235  |    0.00236 |  22.2258 |   2e-05   |
| logistic_regression | engineered_vs_raw | val_f1     |     0.03929 |    0.00956 |   9.1871 |   0.00078 |
| logistic_regression | selected_vs_raw   | val_pr_auc |     0.00045 |    0.00795 |   0.1271 |   0.90502 |
| logistic_regression | selected_vs_raw   | val_f1     |     0.03013 |    0.01422 |   4.7383 |   0.00905 |

> Note: test F1 (0.8668) is 0.022 above the CV mean (0.845, std 0.012). With ~80% duplicate rows the test split has few distinct vectors, so it can be easier than average; treat the CV estimate as the more reliable figure.
