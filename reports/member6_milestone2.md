# Member 6 | Milestone 2 dimensionality reduction

## Question and method

Does compressing the booking features improve predictions for a fixed estimator? We compared logistic regression (default C=1, max_iter=2000) on original, PCA and LDA representations, and Ridge regression (alpha=1) on original and PCA representations. Other members compare and tune model families. These five runs isolate representation effects.

Member 2's shared full-record grouping with seed 42 produced 55,920 training, 12,054 validation and 11,356 test bookings. Each fitted pipeline imputes and standardizes numeric inputs and imputes and one-hot encodes categories. Each reducer and estimator sees only training data during fitting. All variants within each task see identical partitions. Exact cleaned duplicate records stay together. Identical predictor values with different outcomes can still span groups. The random split measures performance within this historical dataset. See the preprocessing leakage audit for assumptions about field availability at booking confirmation.

## Validation comparison

| Representation | Columns | Cancellation accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Original | 55 | .7344 | .6264 | .7782 |
| PCA | 21 | .7310 | .6180 | .7744 |
| LDA | 1 | .7179 | .6101 | .7596 |

| Representation | Columns | ADR MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| Original | 213 | 17.32 | 53.68 | .2477 |
| PCA | 28 | 20.87 | 56.00 | .1813 |

The regression inputs include the additional one-hot-encoded Country and DepositType fields. PCA chooses the smallest number of components exceeding 95% of training variance, providing a reproducible compression threshold. The retained shares were 95.33% for classification and 95.18% for regression. Preserving variance can discard directions useful for predicting price. LDA uses the training cancellation labels to project onto one discriminant direction, the maximum for two classes. Logistic regression then predicts cancellation from that score.

![Classification cumulative training variance](../outputs/member6_milestone2/classification_variance.png)

![Regression cumulative training variance](../outputs/member6_milestone2/regression_variance.png)

## Selection and final test

This release reruns the five pipelines on the current shared features at f11bd51 with pandas 2.2.3, NumPy 2.3.5 and scikit-learn 1.8.0. The older 58-column table on GitHub belongs to an earlier representation. The current classifier excludes DepositType and uses 55 encoded columns. The validation winners were chosen by maximum F1 and minimum RMSE respectively. Both use original features.

On 11,356 test rows, logistic regression reached F1 0.5782, accuracy 0.7274, precision 0.7215, recall 0.4824 and ROC-AUC 0.7651. Its TN, FP, FN and TP counts were 6,138, 819, 2,277 and 2,122. Ridge reached MAE 16.74, RMSE 23.30 and R² 0.6539. The Ridge comparison includes the validation ADR of 5,400, unlike the separate price model comparison. This rerun verifies the existing feature change and uses an already reviewed holdout.

Run `python main.py train` followed by `python main.py evaluate`. The deployed models remain the tuned Random Forest and XGBoost.
