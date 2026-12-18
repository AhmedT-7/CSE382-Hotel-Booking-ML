# Member 6 | Milestone 2 dimensionality reduction

## Question and method

Does compressing the booking features improve predictions for a fixed estimator? We compared logistic regression (default C=1, max_iter=2000) on original, PCA and LDA representations, and Ridge regression (alpha=1) on original and PCA representations. Other members compare and tune model families. These five runs isolate representation effects.

Member 2's shared full-record grouping with seed 42 produced 55,920 training, 12,054 validation and 11,356 test bookings. Each fitted pipeline imputes and standardizes numeric inputs and imputes and one-hot encodes categories. Each reducer and estimator sees only training data during fitting. All variants within each task see identical partitions. Exact cleaned duplicate records stay together. Identical predictor values with different outcomes can still span groups. The random split measures performance within this historical dataset. See the preprocessing leakage audit for assumptions about field availability at booking confirmation.

## Validation comparison

| Representation | Columns | Cancellation accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Original | 58 | .7724 | .6492 | .8199 |
| PCA | 21 | .7588 | .6321 | .8051 |
| LDA | 1 | .7628 | .6535 | .8084 |

| Representation | Columns | ADR MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| Original | 213 | 17.32 | 53.68 | .2477 |
| PCA | 28 | 20.87 | 56.00 | .1813 |

The regression inputs include the additional one-hot-encoded Country field. PCA chooses the smallest number of components exceeding 95% of training variance, providing a reproducible compression threshold. The retained shares were 95.07% for classification and 95.18% for regression. Preserving variance can discard directions useful for predicting price. LDA uses the training cancellation labels to project onto one discriminant direction, the maximum for two classes. Logistic regression then predicts cancellation from that score.

![Classification cumulative training variance](../outputs/member6_milestone2/classification_variance.png)

![Regression cumulative training variance](../outputs/member6_milestone2/regression_variance.png)

## Selection and final test

We followed the classification team's canceled-class F1 criterion and the regression team's RMSE objective. Highest validation F1 selected LDA by 0.0043 over original features. This is a small observed difference on one split. The original classifier had higher validation accuracy and ROC-AUC. Lowest validation RMSE selected original-feature Ridge. Both choices were frozen before Member 6 test scoring. We evaluated the saved training fits without refitting on validation.

On 11,356 held-out bookings, LDA plus logistic regression achieved F1 0.6053, accuracy 0.7565, precision 0.8135, recall 0.4819 and ROC-AUC 0.7899. It caught 2,120 cancellations, missed 2,279, and raised 486 false alarms. It correctly identified 6,471 bookings that went ahead. Original-feature Ridge achieved MAE 16.74, RMSE 23.30 and R² 0.6539. These are the selected pipelines within the Member 6 comparison. The team's wider tuned model comparison is a separate selection decision.

## Reproduction and live demonstration

From the root, use the commands in the README. Training writes five joblib files locally. The predict command loads the team's tuned Random Forest and XGBoost pipelines and uses the team's feature builder on a booking without either target. The validation CSV records fit time, input and retained widths, metrics and variance. The test JSON records the final evaluation.
