# Results summary (auto-generated)

## Task 1 - EDA
- Size: 100,077 rows x 20 columns, missing values: 0
- Labels: {'Legitimate': 63715, 'Phishing': 36362} (phishing 36.3%)
- Duplicates: 80.0% of rows; only 19,978 unique feature vectors
- 1,913 vectors (9.6%) carry both labels, covering 61.5% of rows
- Theoretical accuracy ceiling (majority label of each vector): 92.3%

## Task 2 - Features
- Number of features: {'raw': 19, 'engineered': 50, 'selected': 15}
- Train/test: 80,068/20,009; phishing ratio 0.363/0.363; groups shared between the two sets: 0

## Task 3 - Comparison on the test set (hold-out)
| feature_set   | model               |   fit_seconds |   test_precision |   test_recall |   test_f1 |   test_roc_auc |   test_pr_auc |
|:--------------|:--------------------|--------------:|-----------------:|--------------:|----------:|---------------:|--------------:|
| raw           | logistic_regression |          0.12 |           0.8548 |        0.8017 |    0.8274 |         0.943  |        0.9105 |
| raw           | decision_tree       |          0.13 |           0.8189 |        0.9034 |    0.8591 |         0.9572 |        0.9224 |
| raw           | random_forest       |          2.51 |           0.8153 |        0.9181 |    0.8637 |         0.9652 |        0.9447 |
| raw           | xgboost_dask        |          2.32 |           0.8306 |        0.9096 |    0.8683 |         0.9664 |        0.9471 |
| engineered    | logistic_regression |          0.34 |           0.8033 |        0.898  |    0.848  |         0.9569 |        0.932  |
| engineered    | decision_tree       |          0.38 |           0.8236 |        0.8961 |    0.8583 |         0.9555 |        0.9164 |
| engineered    | random_forest       |          4.36 |           0.8183 |        0.911  |    0.8622 |         0.9651 |        0.9446 |
| engineered    | xgboost_dask        |          2.63 |           0.8314 |        0.908  |    0.868  |         0.9662 |        0.9469 |
| selected      | logistic_regression |          0.13 |           0.7766 |        0.8932 |    0.8308 |         0.9483 |        0.9139 |
| selected      | decision_tree       |          0.2  |           0.8177 |        0.8881 |    0.8515 |         0.9509 |        0.9076 |
| selected      | random_forest       |          3.08 |           0.8203 |        0.8821 |    0.8501 |         0.9556 |        0.9239 |
| selected      | xgboost_dask        |          2.07 |           0.8122 |        0.8979 |    0.8529 |         0.9596 |        0.9351 |

## Task 4 - Cross-validation (5-fold, stratified + group)
| feature_set   | model               |   val_f1_mean |   val_f1_std |   val_pr_auc_mean |   val_roc_auc_mean |   overfit_gap_f1 |
|:--------------|:--------------------|--------------:|-------------:|------------------:|-------------------:|-----------------:|
| engineered    | decision_tree       |        0.835  |       0.0109 |            0.8847 |             0.9394 |           0.0251 |
| engineered    | logistic_regression |        0.8336 |       0.0113 |            0.9105 |             0.9456 |           0.0007 |
| engineered    | random_forest       |        0.8451 |       0.0118 |            0.9259 |             0.9544 |           0.0264 |
| engineered    | xgboost_dask        |        0.8452 |       0.0125 |            0.9298 |             0.9561 |           0.0246 |
| raw           | decision_tree       |        0.8376 |       0.0098 |            0.8959 |             0.9412 |           0.0194 |
| raw           | logistic_regression |        0.7965 |       0.0161 |            0.8911 |             0.9322 |           0.0017 |
| raw           | random_forest       |        0.8442 |       0.0119 |            0.9253 |             0.9544 |           0.014  |
| raw           | xgboost_dask        |        0.8449 |       0.0125 |            0.9297 |             0.9561 |           0.0173 |
| selected      | decision_tree       |        0.8222 |       0.0063 |            0.8809 |             0.9338 |           0.0294 |
| selected      | logistic_regression |        0.8197 |       0.0079 |            0.8907 |             0.9366 |           0.0003 |
| selected      | random_forest       |        0.8209 |       0.0074 |            0.8984 |             0.9384 |           0.0385 |
| selected      | xgboost_dask        |        0.8273 |       0.006  |            0.9136 |             0.9469 |           0.0296 |

**Model selected by CV**: `xgboost_dask` / feature set `engineered`

Test (threshold 0.5): accuracy 0.8997, precision 0.8314, recall 0.908, F1 0.868, ROC-AUC 0.9662, PR-AUC 0.9469

| operating_point   |   threshold |   precision |   recall |     f1 |   accuracy |
|:------------------|------------:|------------:|---------:|-------:|-----------:|
| default_0.5       |        0.5  |      0.8314 |   0.908  | 0.868  |     0.8997 |
| max_f1_oof        |        0.56 |      0.8459 |   0.891  | 0.8679 |     0.9014 |
| recall>=0.95_oof  |        0.31 |      0.7647 |   0.9539 | 0.8489 |     0.8767 |

> Note: test F1 (0.868) is 0.023 above the CV mean (0.845, std 0.012). With ~80% duplicate rows the test split has few distinct vectors, so it can be easier than average; treat the CV estimate as the more reliable figure.
